"""The Soundstage page's illustrated video: plan shots, check a pasted plan, draw, play and save.

The plan is saved in the shared project and beside its mix. Workshop plans use script anchors
that resolve against generated speech. Draw images draws the plan for the current Art direction and
Minimum shots with the Image tab's model settings and keeps the images as the mix's stills, which
the page slides along the mix. Save to Media renders the video from the stills, on request only,
beside the mix, where the newest one for the mix is found again.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
import json
import logging
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryFile
import time
from typing import Callable
from urllib.parse import quote
import uuid

from fastapi import Body, FastAPI, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from h3_app.soundstage import effect_enhancement, voice_looks
from h3_app.soundstage.geometry import layers as depth_layers
from h3_app.soundstage.hyperframes import (
    MODEL3D_LIGHTING_PRESETS,
    MODEL3D_MOTION_PRESETS,
    PLANNED_VIDEO_POLICIES,
    SHOT_MODE_LABELS,
    SHOT_MODES,
    STORY_PROFILES,
    VIDEO_LAYOUT_PRESETS,
    model3d_slot_is_planned,
    model3d_slot_is_ready,
    normalize_planned_video_policy,
    normalize_story_profile,
    template_catalog_payload,
    video_slot_is_planned,
    video_slot_is_ready,
)
from h3_app.soundstage.music_state import applied_music, music_mix_id
from h3_app.soundstage.results import planning_audio, result_settings
from h3_app.soundstage.visual_effects import CAMERA_IMPULSE_PRESETS, EFFECT_PRESETS, PRESET_ALIASES
from h3_app.soundstage.visual_plan import (check_plan_reply, edit_shot, edit_subject, full_plan_prompt, mentions,
                                       plan_shots, subjects)
from h3_app.soundstage.visual_timing import shot_speech_cues
from h3_app.errors import H3Error
from h3_app.hosted_image import API_IMAGE_ENGINES
from h3_gpu import is_cpu_only
from h3_models import (
    DEFAULT_SOUNDSTAGE_DEPTH_MODEL,
    DEFAULT_SOUNDSTAGE_NORMAL_MODEL,
    SOUNDSTAGE_DEPTH_MODEL_KEYS,
    SOUNDSTAGE_DEPTH_MODEL_LABELS,
    SOUNDSTAGE_NORMAL_MODEL_LABELS,
)

from ..job_bindings import owned_generation
from ..page_runs import Runs, guarded
from .effect_routes import EFFECT_RUNS, install_effect_routes
from .effects_export import EffectScene
from .hyperframe_routes import (
    HYPERFRAME_RUN,
    MODEL3D_SLOT_RUN,
    VIDEO_SLOT_RUN,
    hyperframe_url,
    install_hyperframe_routes,
    resolve_shot_model3d_concept_path,
    resolve_shot_model3d_path,
    resolve_shot_video_path,
    shot_model3d_concept_url,
    shot_model3d_url,
    shot_video_url,
    soundstage_h3_routing_payload,
)
from .page_common import (PageRun, apply_fields, file_response, file_version, found, not_found, run_job, timeline_payload,
                          value, writer_service)
from .page_music import mixed_audio
from .page_store import editing, project_lock
from .stage_video import latest_export
from . import effect_depth, effect_normal, effects_pass, visuals
from .project_visuals import planning_mix, project_mix, save_project_plan

VIDEO_FIELDS = {"video_engine": str, "video_model3d_engine": str, "video_depth_model": str, "video_normal_model": str, "video_style": str,
                "video_limit": int, "video_continuity": bool, "video_orientation": str, "video_subtitles": bool,
                "video_subtitle_size": int, "video_subtitle_style": str,
                "video_avatar_size": int, "video_avatar_hold": int, "video_dialogue_opacity": int,
                "video_subtitle_translation_language": str, "video_subtitle_translation_display": str,
                "video_subtitle_bilingual_order": str, "video_subtitle_secondary_size": int,
                "video_subtitle_auto_split": bool,
                "video_effects": bool,
                "video_effects_override_reduced_motion": bool, "video_export_resolution": str,
                "video_story_profile": str, "video_planned_policy": str,
                "video_enhance_prompt": bool}
_FULL_VIDEO_PATCH_FIELDS = frozenset({"video_engine", "video_depth_model", "video_normal_model", "video_limit"})
_PLAN_STATUS_PATCH_FIELDS = frozenset({"video_style", "video_orientation"})
from h3_app.rich_subtitles import (
    AVATAR_HOLD_RANGE,
    AVATAR_SIZES,
    BILINGUAL_ORDERS,
    DEFAULT_AVATAR_HOLD,
    DEFAULT_AVATAR_SIZE,
    DEFAULT_BILINGUAL_ORDER,
    DEFAULT_DIALOGUE_OPACITY,
    DEFAULT_SECONDARY_SIZE,
    DEFAULT_SOUNDSTAGE_SUBTITLE_STYLE as DEFAULT_SUBTITLE_STYLE,
    DEFAULT_TRANSLATION_DISPLAY,
    DIALOGUE_OPACITIES,
    SECONDARY_SIZES,
    SUBTITLE_SIZES,
    SUBTITLE_STYLES,
    SUBTITLE_STYLE_IDS,
    TRANSLATION_DISPLAY_MODES,
    normalize_bilingual_order,
    normalize_translation_display,
)

LIMITS = (1, 64)
VIDEO_RANGES = {
    "video_limit": LIMITS,
    "video_subtitle_size": SUBTITLE_SIZES,
    "video_avatar_size": AVATAR_SIZES,
    "video_avatar_hold": AVATAR_HOLD_RANGE,
    "video_dialogue_opacity": DIALOGUE_OPACITIES,
    "video_subtitle_secondary_size": SECONDARY_SIZES,
}
PLAN, DRAW, SAVE, PREVIEW, DEPTH, NORMAL = "plan", "draw", "save", "preview", "depth", "normal"
VideoRun = PageRun


@dataclass
class SaveRun(PageRun):
    started_at: float = field(default_factory=time.time)
    rendered_seconds: float = 0.0

    def public(self, scene_id):
        elapsed = (self.finished_at or time.time()) - self.started_at
        return {**super().public(scene_id), "elapsed_seconds": max(0.0, elapsed),
                "rendered_seconds": self.rendered_seconds}


class VideoRuns(Runs):
    """Video activity plus the synchronous illustration and 4B/4C VFX steps used by Auto."""

    def __init__(self, produce, *, produce_vfx_layers=None, **options):
        super().__init__(**options)
        self.produce = produce
        self.produce_vfx_layers = produce_vfx_layers


def drawing_job(export, run, owner, session, generate, input_names, values):
    """Share GPU admission and progress handling between Auto and manual drawing."""
    callback = owned_generation(generate, "drama3_visuals", input_names=(*input_names, *export.controller.fields))
    for update in run_job(run, owner, session, "drama3_visuals", values, callback):
        status = value(update[1]) if len(update) > 1 else None
        if isinstance(status, str) and status:
            run.status = status
        if isinstance(value(update[0]), str):
            run.revision += 1


def video_settings(data: dict, engines: list) -> dict:
    style = data.get("video_style")
    style = visuals.STYLE_PRESETS[visuals.DEFAULT_STYLE] if style is None else style
    engine_ids = [engine_id for _label, engine_id in engines]
    engine = data.get("video_engine")
    if engine not in engine_ids:
        engine = "gpt_image" if "gpt_image" in engine_ids else (engine_ids[0] if engine_ids else None)
    raw_m3d_engine = str(data.get("video_model3d_engine") or "").strip()
    model3d_engine = raw_m3d_engine if raw_m3d_engine in engine_ids else ""
    from h3_app.soundstage.visuals import resolution_of
    limit = int(data.get("video_limit") or 16)
    subtitle_style = str(data.get("video_subtitle_style") or DEFAULT_SUBTITLE_STYLE).strip().lower()
    if subtitle_style not in SUBTITLE_STYLE_IDS:
        subtitle_style = DEFAULT_SUBTITLE_STYLE
    avatar_size = data.get("video_avatar_size")
    dialogue_opacity = data.get("video_dialogue_opacity")
    return {"engine": engine, "model3d_engine": model3d_engine, "depth_model": effect_depth.normalize_depth_model(data.get("video_depth_model")),
            "normal_model": effect_normal.normalize_normal_model(data.get("video_normal_model")),
            "style": style, "preset": visuals.preset_for(style), "limit": limit,
            "orientation": visuals.orientation_of(data.get("video_orientation")),
            "export_resolution": resolution_of(data.get("video_export_resolution")),
            "continuity": data.get("video_continuity") is not False,
            "subtitles": data.get("video_subtitles") is not False,
            "effects_enabled": data.get("video_effects") is not False,
            "effects_override_reduced_motion": data.get("video_effects_override_reduced_motion") is True,
            "subtitle_size": int(data.get("video_subtitle_size") or 100),
            "subtitle_style": subtitle_style,
            "avatar_size": int(DEFAULT_AVATAR_SIZE if avatar_size is None else avatar_size),
            "avatar_hold": data.get("video_avatar_hold", DEFAULT_AVATAR_HOLD),
            "dialogue_opacity": int(DEFAULT_DIALOGUE_OPACITY if dialogue_opacity is None else dialogue_opacity),
            "subtitle_translation_language": str(data.get("video_subtitle_translation_language") or "").strip(),
            "subtitle_translation_display": normalize_translation_display(
                data.get("video_subtitle_translation_display"), default=DEFAULT_TRANSLATION_DISPLAY,
            ),
            "subtitle_bilingual_order": normalize_bilingual_order(
                data.get("video_subtitle_bilingual_order"), default=DEFAULT_BILINGUAL_ORDER,
            ),
            "subtitle_secondary_size": int(
                DEFAULT_SECONDARY_SIZE if data.get("video_subtitle_secondary_size") is None
                else data.get("video_subtitle_secondary_size")
            ),
            "subtitle_auto_split": data.get("video_subtitle_auto_split") is True,
            "story_profile": normalize_story_profile(data.get("video_story_profile")),
            "planned_video_policy": normalize_planned_video_policy(data.get("video_planned_policy")),
            "enhance_video_prompt": data.get("video_enhance_prompt") is not False}


_WARM_SOURCE_PRIORITY = {"fire": 0, "candle": 1, "lamp": 2}
_NARRATOR_LABELS = frozenset({"narrator", "旁白", "storyteller", "story teller"})
_region_center = effects_pass.region_center


def _refine_subject_meta(meta: dict | None, enhanced: dict | None) -> dict | None:
    """Anchor subject, warm practical light, and sky/window opening to detected SAM regions."""
    if meta is None:
        return None
    regions = (enhanced.get("regions") if enhanced else None) or ()
    if not regions:
        return meta

    person_labels = set(enhanced.get("person_labels", ("person", "woman", "man")))
    person_regions = [
        region for region in regions
        if (region.get("label") in person_labels or region.get("role") == "character")
        and region.get("depth_m") is not None
    ]
    if person_regions:
        primary = min(person_regions, key=lambda r: float(r["depth_m"]))
        person_z = float(primary["depth_m"])
        if 0.2 <= person_z <= 50.0:
            meta["subject_z"] = round(person_z, 3)
            center = _region_center(primary)
            if center is not None:
                meta["subject_uv"] = [center[0], center[1]]
    else:
        obj_regions = [
            region for region in regions
            if region.get("role") == "object" and region.get("depth_m") is not None
        ]
        if obj_regions:
            nearest_obj = min(obj_regions, key=lambda r: float(r["depth_m"]))
            obj_z = float(nearest_obj["depth_m"])
            cur_sz = float(meta.get("subject_z") or 0.0)
            if 0.2 <= obj_z <= 50.0 and (cur_sz <= 0.0 or cur_sz > obj_z * 2.0):
                meta["subject_z"] = round(obj_z, 3)
                center = _region_center(nearest_obj)
                if center is not None:
                    meta["subject_uv"] = [center[0], center[1]]

    warm_candidates = [
        region for region in regions
        if (
            region.get("label") in _WARM_SOURCE_PRIORITY
            or effects_pass.effect_regions.classify_region_role(region.get("label")) == "light_source"
        )
        and region.get("depth_m") is not None
        and _region_center(region) is not None
        and 0.15 <= float(region["depth_m"]) <= 60.0
    ]
    if warm_candidates:
        warm_best = min(
            warm_candidates,
            key=lambda r: (_WARM_SOURCE_PRIORITY.get(r["label"], 3), float(r["depth_m"])),
        )
        wu, wv = _region_center(warm_best)
        meta["warm_anchor"] = {
            "u": wu,
            "v": wv,
            "z": round(float(warm_best["depth_m"]), 3),
            "strength": 0.9,
        }

    if float(meta.get("sky_fraction") or 0.0) < 0.08:
        opening_candidates = [
            region for region in regions
            if (
                region.get("label") in ("window", "skylight", "door", "archway")
                or effects_pass.effect_regions.classify_region_role(region.get("label")) == "opening"
            )
            and _region_center(region) is not None
            and _region_center(region)[1] <= 0.62
        ]
        if opening_candidates:
            top_opening = min(opening_candidates, key=lambda r: _region_center(r)[1])
            box = top_opening["box"]
            ou = round((box[0] + box[2]) * 0.5, 4)
            ov = round(max(0.04, box[1] * 0.65 + box[3] * 0.35), 4)
            meta["sky_dir"] = {"u": ou, "v": ov}

    return meta


def _shot_focus_cues(shot: dict, enhanced: dict | None, timeline: dict | None) -> list[dict] | None:
    """Derive automatic speaker-turn optical focus pulls when >=2 depth-separated people speak."""
    if not enhanced or not timeline:
        return None
    person_regions = [
        region for region in (enhanced.get("regions") or ())
        if region.get("label") in enhanced.get("person_labels", ("person", "woman", "man"))
        and region.get("depth_m") is not None
        and _region_center(region) is not None
        and 0.2 <= float(region["depth_m"]) <= 50.0
    ]
    if len(person_regions) < 2:
        return None
    zs = [float(r["depth_m"]) for r in person_regions]
    if max(zs) - min(zs) < 0.8 or abs((1.0 / min(zs)) - (1.0 / max(zs))) < 0.08:
        return None

    start, end = float(shot["start"]), float(shot["end"])
    if end - start < 1.6:
        return None
    lines = [
        line for line in (timeline.get("lines") or ())
        if line.get("speaker")
        and str(line["speaker"]).strip().casefold() not in _NARRATOR_LABELS
        and float(line["end"]) > start + 0.15
        and float(line["start"]) < end - 0.35
    ]
    turns: list[tuple[str, float]] = []
    for line in lines:
        spk = str(line["speaker"]).strip()
        if not turns or turns[-1][0].casefold() != spk.casefold():
            turns.append((spk, max(start, float(line["start"]))))
    distinct_speakers = list(dict.fromkeys(spk.casefold() for spk, _ in turns))
    if len(distinct_speakers) < 2:
        return None

    speaker_pans = {
        str(item["name"]).casefold(): float(item["pan"])
        for item in (timeline.get("speakers") or ())
        if item.get("name") and isinstance(item.get("pan"), (int, float))
    }
    selected_regions = sorted(person_regions, key=lambda r: float(r["depth_m"]))[:len(distinct_speakers)]
    if (
        len(distinct_speakers) >= 2
        and all(spk in speaker_pans for spk in distinct_speakers[:len(selected_regions)])
        and abs(speaker_pans[distinct_speakers[0]] - speaker_pans[distinct_speakers[1]]) >= 0.1
    ):
        ordered_speakers = sorted(distinct_speakers[:len(selected_regions)], key=lambda s: speaker_pans[s])
        ordered_regions = sorted(selected_regions, key=lambda r: _region_center(r)[0])
        mapping = dict(zip(ordered_speakers, ordered_regions))
    else:
        mapping = dict(zip(distinct_speakers, selected_regions))

    cues = []
    last_target = None
    for index, (spk, turn_start) in enumerate(turns):
        region = mapping.get(spk.casefold())
        if region is None:
            continue
        rel_time = 0.0 if index == 0 else round(turn_start - start, 3)
        if index > 0 and not (0.55 <= rel_time <= (end - start) - 0.45):
            continue
        if last_target == region["id"]:
            continue
        last_target = region["id"]
        cu, cv = _region_center(region)
        cues.append({
            "time": rel_time,
            "z": round(float(region["depth_m"]), 3),
            "uv": [cu, cv],
        })
    return cues if len(cues) >= 2 else None


def _motion_shot_entry(row: dict, *, index: int, fps: float) -> dict:
    start = float(row.get("start") or 0.0)
    end = float(row.get("end") or start)
    trans_mode = str(row.get("transition_id") or "cut") if index > 0 else "cut"
    frames = max(1, round((end - start) * fps))
    fade_frames = visuals.TRANSITION_FADE_FRAMES.get(trans_mode, 12)
    fade = min(fade_frames, frames - 1) / fps if trans_mode != "cut" and frames > 1 else 0.0
    shot = {
        "start": start,
        "end": end,
        "fade": fade,
        "transition": trans_mode,
        "beat": row.get("beat") or "",
        "url": row.get("image") or None,
        "index": row.get("index", index),
        "effects": row.get("effects", []),
        "shot_id": row.get("shot_id"),
        "mode": row.get("mode") or "image",
    }
    if row.get("hyperframe"):
        shot["hyperframe"] = row["hyperframe"]
    if row.get("hyperframe_url"):
        shot["hyperframe_url"] = row["hyperframe_url"]
    if row.get("video"):
        shot["video"] = row["video"]
    if row.get("video_url"):
        shot["video_url"] = row["video_url"]
    if row.get("model3d"):
        shot["model3d"] = row["model3d"]
    if row.get("model3d_url"):
        shot["model3d_url"] = row["model3d_url"]
    return shot


def stills_payload(
    name: str,
    record: dict | None,
    rows=(),
    enhancement=(),
    *,
    folder=None,
    depth_model: str | None = None,
    normal_model: str | None = None,
    style_preset: str | None = None,
    timeline: dict | None = None,
    depth_names=None,
    normal_names=None,
    orientation: str | None = None,
) -> dict | None:
    """The stage timeline payload (stills, HyperFrames, and ready optional videos)."""
    if not record:
        # Pure HyperFrame plans (or mixed plans with at least one motion shot) can play without drawn stills.
        motion_rows = [row for row in rows if row.get("mode") == "motion"]
        if not motion_rows:
            return None
        fps = float(visuals.FPS)
        shots = [_motion_shot_entry(row, index=i, fps=fps) for i, row in enumerate(rows) if row.get("mode") == "motion"]
        rev_src = json.dumps(
            [(s.get("shot_id"), s.get("start"), s.get("end"), s.get("hyperframe"), s.get("video"), s.get("model3d")) for s in shots],
            sort_keys=True,
        )
        import hashlib as _hashlib

        return {
            "revision": "hf-" + _hashlib.sha256(rev_src.encode("utf-8")).hexdigest()[:12],
            "shots": shots,
            "orientation": visuals.orientation_of(orientation),
            "hyperframe_only": True,
        }
    fps = float(record.get("fps") or visuals.FPS)
    rows_by_time, rows_by_image, rows_by_id = {}, {}, {}
    for row in rows:
        if row.get("shot_id"):
            rows_by_id[row["shot_id"]] = row
        if row["image"]:
            rows_by_time[row["start"]] = row
            rows_by_image.setdefault(row["image"], row)
    by_id = {item["shot_id"]: item for item in enhancement}
    shots = []
    seen_shot_ids = set()
    for index, item in enumerate(sorted(record["shots"], key=lambda shot: int(shot["first_frame"]))):
        first, frames = int(item["first_frame"]), int(item["frames"])
        trans_mode = visuals.still_transition(item) if index > 0 else "cut"
        fade_frames = visuals.TRANSITION_FADE_FRAMES.get(trans_mode, 12)
        fade = min(fade_frames, frames - 1) / fps if trans_mode != "cut" and frames > 1 else 0.0
        url = still_url(name, item["image"])
        timed = rows_by_id.get(item.get("shot_id"), rows_by_time.get(round(first / fps, 3), {}))
        row = timed if (timed.get("image") == url or timed.get("shot_id") == item.get("shot_id")) else rows_by_image.get(url, {})
        shot_id = row.get("shot_id") or item.get("shot_id")
        if shot_id:
            seen_shot_ids.add(shot_id)
        shot = {"start": first / fps, "end": (first + frames) / fps, "fade": fade,
                "transition": trans_mode,
                "beat": item.get("beat") or "", "url": url, "index": row.get("index", index),
                "effects": row.get("effects", []), "shot_id": shot_id,
                "mode": row.get("mode") or "image"}
        if row.get("hyperframe"):
            shot["hyperframe"] = row["hyperframe"]
        if row.get("hyperframe_url"):
            shot["hyperframe_url"] = row["hyperframe_url"]
        if row.get("video"):
            shot["video"] = row["video"]
        if row.get("video_url"):
            shot["video_url"] = row["video_url"]
        if row.get("model3d"):
            shot["model3d"] = row["model3d"]
        if row.get("model3d_url"):
            shot["model3d_url"] = row["model3d_url"]
        enhanced = by_id.get(shot_id)
        if enhanced and enhanced["image"] == item["image"] and enhanced.get("regions"):
            shot["regions"] = effects_pass.describe_shot_regions(
                enhanced["regions"],
                enhanced.get("person_labels"),
                project=name,
                include_person_flag=True,
            )
        if enhanced and enhanced["image"] == item["image"] and enhanced["applied"] is not None:
            shot["effect_layers"] = effects_pass.layer_payload(name, enhanced, enhanced["applied"])
            derived_effects = []
            for layer in shot["effect_layers"]:
                derived_effects.append(layer["preset"])
                if layer.get("impulse") and layer["impulse"] not in derived_effects:
                    derived_effects.append(layer["impulse"])
            shot["effects"] = derived_effects
        if folder is not None:
            depth_png = None
            raw_meta = None
            if enhanced and enhanced["image"] == item["image"]:
                if enhanced.get("depth_file"):
                    depth_png = enhanced["depth_file"]
                    raw_meta = enhanced.get("depth_meta")
            else:
                depth_entry = effect_depth.read_depth(folder, item["image"], depth_model, dir_names=depth_names)
                if depth_entry is not None:
                    depth_png = depth_entry["png"]
                    raw_meta = depth_entry["meta"]
            if depth_png and raw_meta is not None:
                shot["depth_file"] = depth_png
                shot["depth_url"] = effect_depth.depth_url(name, depth_png)
                shot["depth_meta"] = effect_depth.effective_meta(
                    _refine_subject_meta(dict(raw_meta), enhanced), style_preset
                )
                focus_cues = _shot_focus_cues(shot, enhanced, timeline)
                if focus_cues:
                    shot["focus_cues"] = focus_cues
            normal_png = None
            if effect_normal.is_enabled(normal_model):
                if enhanced and enhanced["image"] == item["image"]:
                    normal_png = enhanced.get("normal_file")
                else:
                    normal_entry = effect_normal.read_normal(
                        folder, item["image"], normal_model, dir_names=normal_names
                    )
                    if normal_entry is not None:
                        normal_png = normal_entry["png"]
                if normal_png:
                    shot["normal_file"] = normal_png
                    shot["normal_url"] = effect_normal.normal_url(name, normal_png)
            if depth_png and raw_meta is not None:
                bg_regions = enhanced.get("regions") if enhanced and enhanced["image"] == item["image"] else None
                layer_info = depth_layers.inspect_layers(
                    folder,
                    item["image"],
                    depth_png,
                    regions=bg_regions,
                    dir_names=depth_names,
                )
                shot["depth_layers_status"] = layer_info["status"]
                if layer_info["reason"]:
                    shot["depth_layers_outdated_reason"] = layer_info["reason"]
                if layer_info["count"] >= 2 and layer_info.get("depth_file") and layer_info.get("layers"):
                    shot["depth_layers"] = {
                        "count": layer_info["count"],
                        "depth_file": layer_info["depth_file"],
                        "depth_url": depth_layers.layer_url(name, layer_info["depth_file"]),
                        "hero_z": layer_info.get("hero_z"),
                        "layers": [
                            {
                                "file": entry["file"],
                                "url": depth_layers.layer_url(name, entry["file"]),
                                "d_min": entry["d_min"],
                                "d_max": entry["d_max"],
                                "d_med": entry["d_med"],
                            }
                            for entry in layer_info["layers"]
                        ],
                    }
        shots.append(shot)
    # Merge any pure HyperFrame ("motion") shots from the plan that have no still image in record.
    extra_motion = [
        _motion_shot_entry(row, index=row.get("index", i), fps=fps)
        for i, row in enumerate(rows)
        if row.get("mode") == "motion" and row.get("shot_id") not in seen_shot_ids
    ]
    if extra_motion:
        shots = sorted([*shots, *extra_motion], key=lambda item: float(item["start"]))
    return {"revision": record["revision"], "shots": shots,
            "orientation": visuals.orientation_of(record.get("orientation"))}


_OPTICAL_TRANSITIONS = frozenset({"depth_dissolve", "rack_dissolve", "whip_pan"})


def _shot_needs_browser_stage(shot: dict) -> bool:
    return bool(
        shot.get("effects")
        or shot.get("focus_cues")
        or shot.get("transition") in _OPTICAL_TRANSITIONS
        or shot.get("mode") in ("motion", "hybrid")
        or (video_slot_is_ready(shot.get("video")) and shot.get("video_url"))
        or (model3d_slot_is_ready(shot.get("model3d")) and shot.get("model3d_url"))
    )


def dialogue_export_config(
    data: dict,
    settings: dict,
    mix_settings: dict | None,
    *,
    timeline: dict | None = None,
    include_tracks: bool = False,
    result: str | Path | None = None,
    takes_dir: Path | None = None,
    always_include: bool = False,
) -> dict | None:
    """Build the Virtual Host & styled game-dialogue export config for server-side stage parity."""
    subtitles_on = bool(settings.get("subtitles"))
    if not subtitles_on and not always_include:
        return None
    style = str(settings.get("subtitle_style") or DEFAULT_SUBTITLE_STYLE).strip().lower()
    speakers: list[dict] = []
    shown = min(int(data.get("shown_slots") or 1), 16)
    for slot in range(shown):
        avatar_id = str(data.get(f"voice_{slot}_avatar_id") or "").strip()
        avatar_enabled = data.get(f"voice_{slot}_avatar_enabled")
        save_name = str(data.get(f"voice_{slot}_save_name") or "").strip()
        preset = str(data.get(f"voice_{slot}_preset") or "").strip()
        saved_name = preset.split("/", 1)[-1].strip() if preset and "/" in preset else preset
        speakers.append({
            "slot": slot,
            "name": save_name or saved_name or f"Speaker {slot + 1}",
            "save_name": save_name,
            "saved_name": saved_name,
            "avatar": {
                "avatar_id": avatar_id,
                "enabled": True if avatar_enabled is None else bool(avatar_enabled),
                "flip_x": bool(data.get(f"voice_{slot}_avatar_flip")),
            },
        })
    if style == "classic" and not always_include and not any(
        sp["avatar"]["enabled"] and sp["avatar"]["avatar_id"] for sp in speakers
    ):
        return None
    resolved_timeline = timeline if timeline is not None else (timeline_payload(mix_settings) if mix_settings else {})
    raw_lines = list(resolved_timeline.get("lines") or [])
    from .page_subtitles import attach_translations, build_soundstage_rich_lines

    portrait = settings.get("orientation") == "portrait"
    lines = build_soundstage_rich_lines(raw_lines, data, settings, portrait=portrait)
    avatar_size = settings.get("avatar_size")
    dialogue_opacity = settings.get("dialogue_opacity")
    sec_size = settings.get("subtitle_secondary_size")
    config: dict = {
        "subtitles": subtitles_on,
        "subtitle_style": style,
        "subtitle_size": int(settings.get("subtitle_size") or 100),
        "avatar_size": int(DEFAULT_AVATAR_SIZE if avatar_size is None else avatar_size),
        "avatar_hold": settings.get("avatar_hold", DEFAULT_AVATAR_HOLD),
        "dialogue_opacity": int(DEFAULT_DIALOGUE_OPACITY if dialogue_opacity is None else dialogue_opacity),
        "secondary_size": int(DEFAULT_SECONDARY_SIZE if sec_size is None else sec_size),
        "translation_display": str(settings.get("subtitle_translation_display") or DEFAULT_TRANSLATION_DISPLAY),
        "bilingual_order": str(settings.get("subtitle_bilingual_order") or DEFAULT_BILINGUAL_ORDER),
        "auto_split": settings.get("subtitle_auto_split") is True,
        "translation_language": str(settings.get("subtitle_translation_language") or ""),
        "speakers": speakers,
        "lines": lines,
    }
    if always_include:
        config["raw_lines"] = attach_translations(raw_lines, data)
    if include_tracks and result is not None and any(s["avatar"]["avatar_id"] and s["avatar"]["enabled"] for s in speakers):
        try:
            from h3_app.soundstage.results import lossless_master_for
            from h3_app.virtual_hosts import store as virtual_host_store

            dry_audio = lossless_master_for(result) or Path(result)
            tracks = virtual_host_store.build_soundstage_avatar_tracks(
                dry_audio,
                lines,
                chunks=(mix_settings or {}).get("chunks"),
                takes_dir=takes_dir,
            )
            config["avatar_tracks"] = tracks
        except Exception:
            pass
    return config


def effect_scene(stills, mix_settings, *, timeline=None, dialogue=None):
    if stills and (dialogue is not None or any(_shot_needs_browser_stage(shot) for shot in stills["shots"])):
        sounds = timeline["sounds"] if timeline is not None else timeline_payload(mix_settings)["sounds"]
        return EffectScene(stills["revision"], stills["shots"], sounds, dialogue=dialogue)
    return None


def still_url(name: str, file: str) -> str:
    return f"/soundstage/api/video/still?name={quote(name)}&file={quote(file)}"


def _voice_for(key: str, anchor: str, voices: dict[str, str]) -> tuple[str, str] | None:
    """The Cast speaker a character is: by key ("old_tom" for "Old Tom") or the name its looks start with."""
    named = anchor.split(",", 1)[0].strip().casefold()
    for speaker, voice in voices.items():
        folded = speaker.casefold()
        if key.casefold() in (folded, folded.replace(" ", "_")) or named == folded:
            return speaker, voice
    return None


def plan_rows(name, current, duration, record, settings, *, root=None, audio=None):
    if not current or not duration:
        return []
    try:
        shots = visuals.plan_shots_for(current, duration, settings["style"], settings["orientation"])
    except H3Error:
        return []
    plan = current["plan"]
    keys = mentions(plan)
    folder = visuals.stills_dir(audio, root) if (root is not None and audio is not None) else None
    rows = []
    for index, (shot, still, row, mentioned) in enumerate(zip(shots, visuals.match_stills(shots, record),
                                                              plan["shots"], keys)):
        status = visuals.shot_status(shot, still)
        trans_mode = visuals.shot_transition(shot)
        shot_id = shot.id or f"shot_{index + 1}"
        hf = shot.hyperframe
        hf_url = (
            hyperframe_url(
                name,
                shot_id,
                revision=int(hf.get("revision") or 1),
                content_hash=str(hf.get("content_hash") or ""),
            )
            if shot.mode in ("motion", "hybrid") and hf
            else None
        )
        v_slot = shot.video
        v_url = None
        if video_slot_is_ready(v_slot) and folder is not None and root is not None:
            resolved = resolve_shot_video_path(
                v_slot["media_file"],
                v_slot.get("origin") or "project",
                stills_folder=folder,
                output_dir=root,
            )
            if resolved is not None:
                v_url = shot_video_url(name, v_slot["media_file"], v_slot.get("origin") or "project")
            else:
                v_slot = {**v_slot, "state": "planned"}
        m3d_slot = shot.model3d
        m3d_url = None
        m3d_concept_url = None
        if model3d_slot_is_ready(m3d_slot) and folder is not None and root is not None:
            resolved_m3d = resolve_shot_model3d_path(
                m3d_slot["media_file"],
                m3d_slot.get("origin") or "project",
                stills_folder=folder,
                output_dir=root,
            )
            if resolved_m3d is not None:
                m3d_url = shot_model3d_url(name, m3d_slot["media_file"], m3d_slot.get("origin") or "project")
            else:
                m3d_slot = {**m3d_slot, "state": "planned"}
        if isinstance(m3d_slot, dict) and m3d_slot.get("concept_image") and folder is not None:
            if resolve_shot_model3d_concept_path(m3d_slot["concept_image"], stills_folder=folder) is not None:
                m3d_concept_url = shot_model3d_concept_url(name, m3d_slot["concept_image"])
        rows.append({"index": index, "shot_id": shot_id,
                     "image_file": still["image"] if still else None, "start": round(shot.first / visuals.FPS, 3),
                     "end": round((shot.first + shot.frames) / visuals.FPS, 3),
                     "transition": visuals.TRANSITION_LABELS.get(trans_mode, "Cut"),
                     "transition_id": trans_mode,
                     "beat": shot.beat,
                     "prompt": row.get("prompt") or "", "subjects": list(mentioned), "status": status,
                     "effects": row.get("effects", []),
                     "image": still_url(name, still["image"]) if still else None,
                     "mode": shot.mode,
                     "hyperframe": hf,
                     "hyperframe_url": hf_url,
                     "video": v_slot,
                     "video_url": v_url,
                     "video_outdated": bool(v_url and row.get("video_inputs") and
                         row["video_inputs"] != [v_slot.get("description", ""), v_slot.get("match_style", True)]),
                     "model3d": m3d_slot,
                     "model3d_url": m3d_url,
                     "model3d_concept_url": m3d_concept_url,
                     **({"attribution": row["attribution"]} if isinstance(row.get("attribution"), dict) else {})})
    return rows


def plan_payload(name: str, current: dict | None, duration: float, record: dict | None, voices: dict[str, str],
                 root, audio, settings: dict, *, project_data: dict | None = None, runtime=None) -> dict:
    """The plan drawing would use, with the shot statuses and each subject's looks and Cast voice."""
    from h3_app.soundstage.visual_plan import character_references
    from h3_app.soundstage.visuals import style_matches_avatar

    rows = plan_rows(name, current, duration, record, settings, root=root, audio=audio)
    if not rows:
        return {"rows": [], "subjects": [], "art_style": "", "counts": {}}
    plan = current["plan"]
    portraits = visuals.kept_portraits(record, root, audio)
    current_keys = visuals.portrait_keys(current, settings["style"])
    explicit_refs = character_references(plan)
    raw_refs = plan.get("character_references") if isinstance(plan.get("character_references"), dict) else {}
    cast_avatars: dict[str, str] = {}
    if isinstance(project_data, dict):
        shown = int(project_data.get("shown_slots") or 0)
        for slot in range(max(shown, 16)):
            aid = str(project_data.get(f"voice_{slot}_avatar_id") or "").strip()
            sname = str(project_data.get(f"voice_{slot}_save_name") or "").strip()
            if aid and sname:
                cast_avatars[sname.casefold()] = aid
    avatar_styles: dict[str, str] = {}
    if runtime is not None and (explicit_refs or cast_avatars):
        try:
            from h3_app.virtual_hosts import store as vh_store

            for item in vh_store.VirtualHostStore.for_runtime(runtime).list_presets():
                avatar_styles[str(item.get("id") or "")] = str(item.get("style") or "")
        except Exception:
            pass
    found = []
    for key, (kind, anchor) in subjects(plan).items():
        entry = {"kind": kind, "key": key, "anchor": anchor,
                 "uses": sum(key in row["subjects"] for row in rows), "portrait": None}
        if kind == "characters":
            voice = _voice_for(key, anchor, voices)
            if voice:
                entry.update(speaker=voice[0], voice=voice[1], conflicts=voice_looks.conflicts(anchor, voice[1]))
            kept = portraits.get(key)
            if kept:
                entry.update(portrait=still_url(name, Path(kept[0]).name),
                             portrait_current=kept[1] in current_keys.get(key, ()))
            ref = explicit_refs.get(key) or {}
            raw_ref = raw_refs.get(key) if isinstance(raw_refs.get(key), dict) else {}
            explicit_aid = str(ref.get("avatar_id") or "").strip()
            cast_aid = cast_avatars.get(key.casefold()) or (cast_avatars.get(str(entry.get("speaker") or "").casefold()) if entry.get("speaker") else "")
            eff_aid = explicit_aid or cast_aid
            adapt_override = ref.get("adapt_style") if isinstance(ref.get("adapt_style"), bool) else (
                raw_ref.get("adapt_style") if isinstance(raw_ref.get("adapt_style"), bool) else None
            )
            eff_adapt = adapt_override if isinstance(adapt_override, bool) else (
                not style_matches_avatar(avatar_styles.get(eff_aid, ""), settings.get("style", ""))
                if eff_aid else True
            )
            entry.update(
                avatar_id=eff_aid,
                avatar_source="plan" if explicit_aid else ("cast" if cast_aid else ""),
                adapt_style=eff_adapt,
                adapt_style_explicit=isinstance(adapt_override, bool),
            )
        found.append(entry)
    counts = {status: sum(row["status"] == status for row in rows) for status in ("drawn", "changed", "todo")}
    mode_counts = {mode: sum(row.get("mode", "image") == mode for row in rows) for mode in SHOT_MODES}
    video_counts = {
        "ready": sum(1 for row in rows if video_slot_is_ready(row.get("video")) and row.get("video_url")),
        "planned": sum(1 for row in rows if video_slot_is_planned(row.get("video"))),
    }
    model3d_counts = {
        "ready": sum(1 for row in rows if model3d_slot_is_ready(row.get("model3d")) and row.get("model3d_url")),
        "planned": sum(1 for row in rows if model3d_slot_is_planned(row.get("model3d"))),
    }
    return {"rows": rows, "subjects": found, "counts": counts,
            "mode_counts": mode_counts, "video_counts": video_counts, "model3d_counts": model3d_counts,
            "art_style": str(plan.get("art_style") or plan.get("style") or "")}


def project_export(audio, data):
    mix_id = music_mix_id(applied_music(data))

    settings = {}

    def matches(path):
        nonlocal settings
        settings = result_settings(path)
        return music_mix_id(settings) == mix_id

    video = latest_export(audio, matches=matches)
    return video, settings if video else {}


def video_payload(name: str, data: dict, result, export, *, store=None, result_snapshot=None,
                  timeline=None, view: str = "full", owner: str = "local") -> dict:
    """The video settings, the shot plan drawing would use, the mix's stills and its newest saved video."""
    playback_only = str(view or "full").strip().lower() == "playback"
    settings = video_settings(data, export.engines)
    h3_backend = None if playback_only else soundstage_h3_routing_payload(owner, export)
    root = export.deps.runtime_config().output_dir
    plan = {"rows": [], "subjects": [], "art_style": "", "counts": {}, "stale": False, "saved": False, "saved_settings": None}
    latest = None
    stills = None
    scene = None
    enhancement = None
    depth_missing = 0
    normal_missing = 0
    if result or data.get("visual_plan"):
        try:
            started = time.perf_counter()
            view = project_mix(name, data, result, export, result_snapshot=result_snapshot)
            bound = time.perf_counter()
            audio, mix_settings = view.audio, view.settings
        except H3Error as exc:
            # A cleared script must remain editable even when it still has an old plan.
            return {**settings, "h3_backend": h3_backend, "timing_pending": not bool(result),
                    "plan": {**plan, "saved": bool(data.get("visual_plan")), "error": str(exc)},
                    "stills": None, "latest": None, "previews": {}, "depth_missing": 0, "normal_missing": 0}
        timing_error = mix_settings.get("visual_timing_error")
        saved = view.saved
        current = saved if saved is not None and visuals.plan_satisfies_limit(saved, settings["limit"]) else None
        duration = float(mix_settings.get("duration") or 0)
        record = visuals.read_stills(audio, root)
        if record and view.shots is not None:
            from h3_app.soundstage.visuals import project_stills
            record = project_stills(record, view.shots, view.previous_shots)
        voices = mix_settings["voices"] if current else {}
        stale = saved is not None and current is None
        plan = {**plan_payload(name, current, duration, record, voices, root, audio, settings,
                               project_data=data, runtime=export.deps.runtime_config()),
                "stale": stale, "saved": saved is not None,
                # The Minimum shots the saved plan was made for, so the page can set it back and show it again.
                "saved_settings": {"limit": saved.get("limit")} if stale else None}
        if timing_error:
            plan.update(rows=[], subjects=[], counts={}, error=timing_error)
        compiled = time.perf_counter()
        items = effects_pass.inventory(audio, root, plan["rows"], plan["subjects"], data,
                                       speech=shot_speech_cues(mix_settings) if plan["rows"] else (),
                                       depth_model=settings["depth_model"],
                                       normal_model=settings["normal_model"],
                                       read_only=True,
                                       include_enrichment=not playback_only)
        inventoried = time.perf_counter()
        mix_timeline = timeline
        if mix_timeline is None and (items or record):
            mix_timeline = timeline_payload(mix_settings)
        sounds = mix_timeline["sounds"] if (items and mix_timeline) else []
        enhancement = None if playback_only else effects_pass.public_pass(name, items, sounds, data)
        folder = visuals.stills_dir(audio, root)
        depth_names = None
        normal_names = None
        if record:
            from h3_app.soundstage.effect_cache import dir_file_names

            depth_names = dir_file_names(folder / effect_depth.DEPTH_FOLDER)
            known_depth_files = {
                item["image"]: item["depth_file"]
                for item in items
                if item.get("image") and item.get("depth_file")
            }
            images = [item["image"] for item in record["shots"] if item.get("image")]
            depth_missing = len(
                effect_depth.missing_stills(
                    folder,
                    images,
                    settings["depth_model"],
                    depth_names=depth_names,
                    known_depth_files=known_depth_files,
                )
            )
            if effect_normal.is_enabled(settings["normal_model"]):
                normal_names = dir_file_names(folder / effect_normal.NORMAL_FOLDER)
                known_normal_files = {
                    item["image"]: item["normal_file"]
                    for item in items
                    if item.get("image") and item.get("normal_file")
                }
                normal_missing = len(
                    effect_normal.missing_stills(
                        folder,
                        images,
                        settings["normal_model"],
                        normal_names=normal_names,
                        known_normal_files=known_normal_files,
                    )
                )
        stills = stills_payload(name, record, plan["rows"], items,
                                folder=folder,
                                depth_model=settings["depth_model"],
                                normal_model=settings["normal_model"],
                                style_preset=settings["preset"],
                                timeline=mix_timeline,
                                depth_names=depth_names,
                                normal_names=normal_names,
                                orientation=settings["orientation"])
        dialogue_cfg = dialogue_export_config(data, settings, mix_settings, timeline=mix_timeline)
        scene_stills = stills
        if not settings["effects_enabled"] and stills and stills.get("shots"):
            scene_stills = {
                **stills,
                "shots": [
                    {k: v for k, v in s.items() if k not in ("effects", "effect_layers", "focus_cues")}
                    for s in stills["shots"]
                ],
            }
        if (
            dialogue_cfg is None
            and settings["subtitles"]
            and scene_stills
            and any(_shot_needs_browser_stage(s) for s in scene_stills.get("shots") or ())
        ):
            dialogue_cfg = dialogue_export_config(
                data, settings, mix_settings, timeline=mix_timeline, always_include=True,
            )
        scene = effect_scene(scene_stills, mix_settings, timeline=mix_timeline, dialogue=dialogue_cfg)
        logging.getLogger(__name__).debug(
            "soundstage video bind_ms=%.2f plan_ms=%.2f inventory_ms=%.2f enrichment_ms=%.2f "
            "shots=%d items=%d projected=%s",
            (bound - started) * 1000, (compiled - bound) * 1000, (inventoried - compiled) * 1000,
            (time.perf_counter() - inventoried) * 1000, len(plan["rows"]), len(items), view.shots is not None)
        video, made = project_export(audio, data)
        if video is not None:
            if not settings["subtitles"]:
                dialogue_matches = True
            else:
                style_matches = (made.get("subtitle_style") or "classic") == settings["subtitle_style"]
                made_avatar = made.get("avatar_size")
                made_opacity = made.get("dialogue_opacity")
                dialogue_matches = style_matches and (
                    dialogue_cfg is None
                    or (
                        made.get("effects_revision") == (scene.revision if scene else None)
                        and made.get("avatar_hold", DEFAULT_AVATAR_HOLD) == settings.get("avatar_hold", DEFAULT_AVATAR_HOLD)
                        and int(DEFAULT_AVATAR_SIZE if made_avatar is None else made_avatar) == int(settings["avatar_size"])
                        and int(DEFAULT_DIALOGUE_OPACITY if made_opacity is None else made_opacity) == int(settings["dialogue_opacity"])
                    )
                )
            latest = {"url": f"/soundstage/api/video?name={quote(name)}&v={video.stat().st_mtime_ns}",
                      "file": video.name,
                      # The page also compares the selected subtitle size and effects revision.
                      "current": bool(record) and made.get("stills") == record["revision"] and dialogue_matches,
                      "subtitles": int(made.get("subtitles") or 0),
                      "subtitle_style": made.get("subtitle_style") or "classic",
                      "effects_revision": made.get("effects_revision")}
    previews = {preset: preview_url(settings["engine"], file)
                for preset, file in visuals.preview_images(root, settings["engine"]).items()}
    return {**settings, "h3_backend": h3_backend, "protected_shots": data.get("protected_shots", []), **({"timing_pending": True} if not result else {}), "plan": plan, "stills": stills,
            "latest": latest, "previews": previews, "depth_missing": depth_missing,
            "normal_missing": normal_missing,
            "effects_revision": scene.revision if scene else None,
            "effect_enhancement": enhancement}


def video_patch_payload(name: str, data: dict, result, export, fields: set[str]) -> dict:
    """Lightweight patch for video settings that don't change model previews, depth/normal inventories or plan limits."""
    settings = video_settings(data, export.engines)
    patch: dict = {**settings}
    if "video_style" in fields:
        preset = settings["preset"]
        if preset in effect_depth.FLAT_DEPTH_STYLES:
            patch["depth_style"] = {"flat": True, "parallax_scale": 0.0}
        else:
            patch["depth_style"] = {
                "flat": False,
                "parallax_scale": 0.65 if preset in effect_depth.STYLIZED_DEPTH_STYLES else 1.0,
            }
    if (fields & _PLAN_STATUS_PATCH_FIELDS) and (result or data.get("visual_plan")):
        root = export.deps.runtime_config().output_dir
        audio = Path(result) if result else planning_audio(name, root)
        record = visuals.read_stills(audio, root)
        if record:
            saved = visuals.read_plan(audio)
            if saved is not None and visuals.plan_satisfies_limit(saved, settings["limit"]):
                fps = float(record.get("fps") or visuals.FPS)
                duration = float(record.get("total_frames") or 0) / fps
                if duration <= 0 and result:
                    duration = float(result_settings(audio).get("duration") or 0)
                if duration > 0:
                    try:
                        shots = visuals.plan_shots_for(saved, duration, settings["style"], settings["orientation"])
                    except H3Error:
                        shots = None
                    if shots is not None:
                        statuses = [
                            visuals.shot_status(shot, still)
                            for shot, still in zip(shots, visuals.match_stills(shots, record))
                        ]
                        patch["row_statuses"] = statuses
                        patch["counts"] = {
                            status: sum(st == status for st in statuses)
                            for status in ("drawn", "changed", "todo")
                        }
                        if "video_style" in fields:
                            portraits = visuals.kept_portraits(record, root, audio)
                            current_keys = visuals.portrait_keys(saved, settings["style"])
                            patch["portrait_current"] = {
                                key: kept[1] in current_keys.get(key, ())
                                for key, kept in portraits.items()
                            }
    return {"name": name, "video_patch": patch}


def preview_url(engine: str, file: str) -> str:
    return f"/soundstage/api/video/preview?engine={quote(engine)}&file={quote(file)}"


def boot_payload(engines: list) -> dict:
    return {"engines": [{"id": engine_id, "label": label, "api": engine_id in API_IMAGE_ENGINES}
                        for label, engine_id in engines],
            "depth_models": [{"id": key, "label": SOUNDSTAGE_DEPTH_MODEL_LABELS[key]}
                             for key in SOUNDSTAGE_DEPTH_MODEL_KEYS],
            "default_depth_model": DEFAULT_SOUNDSTAGE_DEPTH_MODEL,
            "normal_models": [{"id": key, "label": label}
                              for key, label in SOUNDSTAGE_NORMAL_MODEL_LABELS.items()],
            "default_normal_model": DEFAULT_SOUNDSTAGE_NORMAL_MODEL,
            "effect_presets": EFFECT_PRESETS,
            "preset_aliases": PRESET_ALIASES,
            "camera_impulse_presets": sorted(CAMERA_IMPULSE_PRESETS),
            "transitions": [{"id": key, "label": label} for key, label in visuals.TRANSITION_LABELS.items()],
            "enhancement_presets": effect_enhancement.CATALOG,
            "enhancement_max_layers": effect_enhancement.MAX_LAYERS,
            "anchorable_presets": sorted(effect_enhancement.ANCHORABLE_PRESETS),
            "dynamic_light_presets": sorted(effect_enhancement.DYNAMIC_LIGHT_PRESETS),
            "light_colors": effect_enhancement.LIGHT_COLORS,
            "light_types": list(effect_enhancement.LIGHT_TYPES),
            "light_levels": list(effect_enhancement.LIGHT_LEVELS),
            "light_motions": list(effect_enhancement.LIGHT_MOTIONS),
            "focus_pull_modes": list(effect_enhancement.FOCUS_PULL_MODES),
            "styles": visuals.STYLE_PRESETS, "style_groups": visuals.STYLE_GROUPS,
            "style_uses": visuals.STYLE_USES, "default_style": visuals.DEFAULT_STYLE,
            "custom_style": visuals.CUSTOM_STYLE, "limits": list(LIMITS),
            "subtitle_sizes": list(SUBTITLE_SIZES),
            "avatar_sizes": list(AVATAR_SIZES),
            "dialogue_opacities": list(DIALOGUE_OPACITIES),
            "subtitle_styles": [{"id": key, "label": label} for key, label in SUBTITLE_STYLES],
            "default_subtitle_style": DEFAULT_SUBTITLE_STYLE,
            "default_avatar_size": DEFAULT_AVATAR_SIZE,
            "default_avatar_hold": DEFAULT_AVATAR_HOLD,
            "default_dialogue_opacity": DEFAULT_DIALOGUE_OPACITY,
            "secondary_sizes": list(SECONDARY_SIZES),
            "default_secondary_size": DEFAULT_SECONDARY_SIZE,
            "translation_display_modes": list(TRANSLATION_DISPLAY_MODES),
            "bilingual_orders": list(BILINGUAL_ORDERS),
            **(__import__("h3_ui.soundstage.page_subtitles", fromlist=["subtitle_boot_payload"]).subtitle_boot_payload()),
            "shot_modes": [{"id": mode, "label": SHOT_MODE_LABELS[mode]} for mode in SHOT_MODES],
            "story_profiles": list(STORY_PROFILES.values()),
            "planned_video_policies": list(PLANNED_VIDEO_POLICIES.values()),
            "video_layout_presets": list(VIDEO_LAYOUT_PRESETS.values()),
            "model3d_motion_presets": list(MODEL3D_MOTION_PRESETS.values()),
            "model3d_lighting_presets": list(MODEL3D_LIGHTING_PRESETS),
            "hyperframe_templates": template_catalog_payload(),
            "h3_backend_choices": [
                {"label": label, "value": val}
                for label, val in __import__("h3_app.tela_sidecar", fromlist=["H3_BACKEND_CHOICES"]).H3_BACKEND_CHOICES
            ],
            "tela_capabilities": {
                k: list(v)
                for k, v in __import__("h3_app.tela_sidecar", fromlist=["TELA_CAPABILITIES"]).TELA_CAPABILITIES.items()
            },
            "plan_timeout": visuals.PLAN_TIMEOUT}


def install_video_routes(app: FastAPI, export, *, api: str, store, owner_of, session_of, payload,
                         project: Callable[[str], tuple[dict, str | None]], gpu: bool, interrupt,
                         music_clips: Path, takes_dir: Callable[[], Path], blocked=None, admission_lock=None) -> Runs:
    """The video routes; ``export`` is the tab's :class:`visuals.VideoExport`. Returns the video runs."""
    busy = "This mix is already being planned, drawn or saved."
    # One run per mix, of any kind: drawing uses the plan and saving uses the stills.

    def check_available(owner, name, *, allow_planning=False):
        if blocked and (reason := blocked(owner, name)):
            raise H3Error(reason)
        active = runs.active(owner, name)
        if active and not (allow_planning and active.kind == PLAN):
            raise H3Error(busy)

    def read_mix(name: str):
        data, result = project(name)
        view = project_mix(name, data, result, export)
        return view.audio, view.settings, video_settings(data, export.engines), view.saved

    def mix_of(name: str, *, strict=False):
        data, result = project(name)
        audio, settings = planning_mix(name, data, result, export, strict=strict, store=store)
        return data, audio, settings, video_settings(data, export.engines)

    def has_gpu() -> bool:
        return bool(gpu and not is_cpu_only())

    def ensure_geometry_for_mix(run, owner, session, audio, depth_model, normal_model=None, *, target_images=None):
        if not has_gpu() or run.stop_requested:
            return 0, 0
        get_services = getattr(export.deps, "generation_services", None)
        services = get_services() if callable(get_services) else None
        if services is None:
            return 0, 0
        runtime = export.deps.runtime_config()
        record = visuals.read_stills(audio, runtime.output_dir)
        if not record:
            return 0, 0
        folder = visuals.stills_dir(audio, runtime.output_dir)
        images = [item["image"] for item in record["shots"] if item.get("image")]
        if target_images is not None:
            wanted = set(target_images)
            images = [img for img in images if img in wanted]
        missing_depth = effect_depth.missing_stills(folder, images, depth_model) if depth_model is not None else []
        missing_normal = (
            effect_normal.missing_stills(folder, images, normal_model)
            if (normal_model is not None and effect_normal.is_enabled(normal_model))
            else []
        )
        if not missing_depth and not missing_normal:
            return 0, 0
        previous_status = run.status
        depth_count = 0
        normal_count = 0
        depth_label = effect_depth.depth_model_label(depth_model)

        def generate_geometry():
            nonlocal depth_count, normal_count

            def on_depth_progress(index, total):
                run.status = f"Estimating depth for shot {index}/{total} with {depth_label}…"

            def on_normal_progress(index, total):
                run.status = f"Estimating normals for shot {index}/{total} with MoGe-3…"

            def on_joint_progress(index, total):
                run.status = f"Estimating depth & normals for shot {index}/{total} with MoGe-3…"

            depth_count, normal_count = effect_depth.ensure_stills_depth_and_normal(
                folder,
                missing_depth,
                missing_normal,
                depth_model,
                normal_model,
                services,
                runtime,
                on_depth_progress=on_depth_progress,
                on_normal_progress=on_normal_progress,
                on_joint_progress=on_joint_progress,
            )
            yield run.status

        callback = owned_generation(generate_geometry, "drama3_visuals")
        for _ in run_job(run, owner, session, "drama3_visuals", [], callback):
            pass
        if (depth_count or normal_count) and run.kind != SAVE:
            if depth_count and normal_count:
                ready = f"Depth & normal maps ready ({max(depth_count, normal_count)})."
            elif depth_count:
                ready = f"Depth maps ready ({depth_count})."
            else:
                ready = f"Normal maps ready ({normal_count})."
            if run.kind in (DEPTH, NORMAL):
                run.status = ready
            else:
                run.status = f"{previous_status} {ready}" if previous_status else ready
            run.revision += 1
        elif previous_status:
            run.status = previous_status
        return depth_count, normal_count

    def ensure_depth_for_mix(run, owner, session, audio, depth_model, *, target_images=None):
        depth_count, _ = ensure_geometry_for_mix(run, owner, session, audio, depth_model, None, target_images=target_images)
        return depth_count

    def ensure_normal_for_mix(run, owner, session, audio, normal_model, *, target_images=None):
        _, normal_count = ensure_geometry_for_mix(run, owner, session, audio, None, normal_model, target_images=target_images)
        return normal_count

    def produce(run, owner, name, session, body, *, cloud_settings=None):
        """Draw against a fixed source until Auto binds the stills to the new speech."""
        data, result = project(name)
        settings = cloud_settings or video_settings(data, export.engines)
        if cloud_settings is not None:
            if settings["engine"] not in API_IMAGE_ENGINES:
                raise H3Error("Only cloud image models can draw during speech generation.")
            # A previous take may contain different dialogue. Plan new shots
            # from the prepared script, retaining old clocks for existing art.
            if result and not data.get("visual_plan") and not visuals.read_plan(result):
                result = None
            run.source_result = result
        audio, mix_settings = planning_mix(name, data, result, export, strict=True, store=store)
        saved = visuals.read_plan(audio)
        if saved is None:
            run.stage, run.status, run.job_id = "plan", "Planning illustrations…", None
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-auto-shot-plan")
            future = pool.submit(plan_shots, mix_settings, settings["limit"], *writer_service(body),
                                 runtime=export.deps.runtime_config())
            pool.shutdown(wait=False)
            started = time.monotonic()
            while True:
                if run.stop_requested:
                    run.status = "Auto interrupted."
                    return
                try:
                    plan_data, _ = future.result(timeout=visuals.PLAN_TICK)
                    break
                except FuturesTimeout:
                    if time.monotonic() - started >= visuals.PLAN_TIMEOUT:
                        raise H3Error("The illustration planner timed out. Try another writer or paste a plan.")
            save_project_plan(store, name, audio, settings["style"], settings["limit"], plan_data,
                              runtime=export.deps.runtime_config)
        else:
            # An explicitly prepared plan wins over the default minimum in Auto.
            settings["limit"] = saved["limit"]
            with editing(store, name) as data:
                data["video_limit"] = saved["limit"]
        if run.stop_requested:
            run.status = "Auto interrupted."
            return
        current = video_payload(name, project(name)[0], result, export, store=store)
        rows = current["plan"]["rows"]
        protected = set(current["protected_shots"])
        if rows and not any(row["status"] in ("changed", "todo") and row["shot_id"] not in protected
                            for row in rows):
            return
        run.stage, run.status, run.job_id = "illustrate", "Drawing illustrations…", None
        values = [audio.name, settings["engine"], settings["style"], settings["limit"], settings["continuity"],
                  settings["orientation"], json.dumps("missing"), *export.values(owner)]
        def _bind_generate(fn, *, mix_arg=None, proj_data=None):
            import inspect

            kwargs = {}
            if mix_arg is not None:
                kwargs["mix"] = mix_arg
            if proj_data is not None:
                try:
                    params = inspect.signature(fn).parameters
                    if "project_data" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                        kwargs["project_data"] = proj_data
                except (TypeError, ValueError):
                    pass
            return partial(fn, **kwargs) if kwargs else fn

        proj_data = project(name)[0]
        generate = _bind_generate(
            export.generate,
            mix_arg=(audio, mix_settings) if settings["engine"] in API_IMAGE_ENGINES else None,
            proj_data=proj_data,
        )
        drawing_job(export, run, owner, session, generate, visuals.VIDEO_INPUT_NAMES, values)

    runs = VideoRuns(produce, busy=busy, lock=admission_lock,
                     blocked=lambda run: blocked(run.owner, run.storyboard_id) if blocked else None,
                     shared=True)

    run_vfx_and_layers = install_effect_routes(
        app, api=api, export=export, store=store, gpu=gpu, runs=runs,
        owner_of=owner_of, session_of=session_of, project=project, payload=payload,
        mix_of=mix_of, check_available=check_available, video_settings=video_settings,
        plan_payload=plan_payload,
    )

    def produce_vfx_layers(run, owner, name, session, body):
        """Run 4B (Depth + Normals overlapped with VLM grounding, then SAM 3.1) and 4C (2.5D depth layers)."""
        data, result = project(name)
        settings = video_settings(data, export.engines)
        root = export.deps.runtime_config().output_dir
        audio = Path(result) if result else planning_audio(name, root)
        stills = visuals.read_stills(audio, root)
        drawn = [s for s in (stills.get("shots") if stills else ()) if s.get("file")]
        if not drawn or run.stop_requested:
            return
        run_vfx_and_layers(
            run,
            owner,
            name,
            session,
            body,
            geometry_fn=lambda: ensure_geometry_for_mix(
                run, owner, session, audio, settings["depth_model"], settings["normal_model"]
            ),
        )

    runs.produce_vfx_layers = produce_vfx_layers

    @app.get(f"{api}/project/video/inspector", include_in_schema=False)
    @guarded
    def read_video_inspector(name: str, request: Request):
        """Lazy-load full VFX region inventory, grounding reports, and @subject audits."""
        owner_of(request)
        data, result = project(name)
        mix_settings = result_settings(result) if result else None
        video = video_payload(name, data, result, export, store=store, result_snapshot=mix_settings, view="full")
        return {
            "name": name,
            "enhancement": video.get("enhancement"),
            "stills": video.get("stills"),
            "depth_missing": video.get("depth_missing", 0),
            "normal_missing": video.get("normal_missing", 0),
        }

    @app.patch(f"{api}/project/video", include_in_schema=False)
    @guarded
    def save_video_settings(name: str, request: Request, body: dict = Body(...), patch: bool = False):
        from h3_app.soundstage.visuals import EXPORT_RESOLUTIONS
        owner = owner_of(request)
        with editing(store, name) as data:
            apply_fields(data, body, VIDEO_FIELDS, VIDEO_RANGES,
                         choices={"video_engine": [key for _, key in export.engines],
                                  "video_model3d_engine": ["", *[key for _, key in export.engines]],
                                  "video_depth_model": list(SOUNDSTAGE_DEPTH_MODEL_KEYS),
                                  "video_normal_model": list(SOUNDSTAGE_NORMAL_MODEL_LABELS),
                                  "video_orientation": list(visuals.ORIENTATIONS),
                                  "video_export_resolution": list(EXPORT_RESOLUTIONS),
                                  "video_subtitle_style": list(SUBTITLE_STYLE_IDS),
                                  "video_subtitle_translation_display": list(TRANSLATION_DISPLAY_MODES),
                                  "video_subtitle_bilingual_order": list(BILINGUAL_ORDERS)})
        data, result = project(name)
        fields = set(body)
        if patch and not (fields & _FULL_VIDEO_PATCH_FIELDS):
            return video_patch_payload(name, data, result, export, fields)
        mix_settings = result_settings(result) if result else None
        return {
            "name": name,
            "video": video_payload(name, data, result, export, store=store, result_snapshot=mix_settings, owner=owner),
        }

    def start_drawing(request: Request, owner: str, name: str, kind: str, generate, input_names, values,
                      *, depth_context=None, normal_context=None):
        """Run ``generate`` on the GPU job path as the mix's ``kind`` run, following its status."""
        session = session_of(request)
        def work(run):
            drawing_job(export, run, owner, session, generate, input_names, values)
            if run.stop_requested:
                return
            if depth_context is not None and normal_context is not None and depth_context[0] == normal_context[0]:
                ensure_geometry_for_mix(run, owner, session, depth_context[0], depth_context[1], normal_context[1])
            else:
                if depth_context is not None:
                    audio_path, depth_model = depth_context
                    ensure_depth_for_mix(run, owner, session, audio_path, depth_model)
                if normal_context is not None and not run.stop_requested:
                    audio_path, normal_model = normal_context
                    ensure_normal_for_mix(run, owner, session, audio_path, normal_model)

        run = VideoRun(owner, name, kind)
        run.status = "Waiting for image generation…"
        with runs.lock:
            check_available(owner, name)
            runs.start(run, work)
        return {"video_run": run.public(None)}

    def edit_plan(name: str, change):
        """Change the plan drawing would use, unless the mix is being planned, drawn or saved."""
        def apply(request: Request):
            owner = owner_of(request)
            with runs.lock:
                check_available(owner, name)
                _, audio, mix_settings, settings = mix_of(name, strict=True)
                saved = visuals.read_plan(audio, settings["limit"])
                if saved is None:
                    raise H3Error("Plan shots first: there is no shot plan for the current Minimum shots.")
                plan = change(saved["plan"])
                shots = visuals.plan_shots_for({**saved, "plan": plan}, float(mix_settings["duration"]),  # still valid
                                               settings["style"], settings["orientation"])
                save_project_plan(store, name, audio, saved["style"], saved["limit"], plan,
                                  runtime=export.deps.runtime_config)
                # A cut or dissolve applies to the drawn images straight away; a prompt waits for a redraw.
                visuals.retime_stills(audio, export.deps.runtime_config().output_dir, shots)
                return payload(owner, name)
        return apply

    from .production_tools import install_asset_tools, unlocked
    install_asset_tools(app, api, owner_of, store, runs, check_available, read_mix, edit_plan, export, payload)

    @app.patch(f"{api}/project/video/shot", include_in_schema=False)
    @guarded
    def edit_plan_shot(name: str, request: Request, body: dict = Body(...)):
        """Edit a shot; only image prompt changes require redrawing."""
        transition = body.get("transition")
        return edit_plan(name, lambda plan: edit_shot(
            plan, body.get("index"), prompt=body.get("prompt"),
            transition=str(transition).lower() if transition is not None else None,
            effects=body.get("effects"), effect_kind=body.get("effect_kind"), effect=body.get("effect"),
            mode=body.get("mode"), hyperframe=body.get("hyperframe"),
            video=body.get("video"), clear_video=bool(body.get("clear_video")),
            model3d=body.get("model3d"), clear_model3d=bool(body.get("clear_model3d")),
            attribution=body.get("attribution")))(request)

    @app.patch(f"{api}/project/video/subject", include_in_schema=False)
    @guarded
    def edit_plan_subject(name: str, request: Request, body: dict = Body(...)):
        """Change how a character, prop or place looks, or bind an existing avatar reference."""
        kwargs: dict[str, Any] = {}
        if "avatar_id" in body:
            kwargs["avatar_id"] = body.get("avatar_id")
        if "adapt_style" in body:
            kwargs["adapt_style"] = body.get("adapt_style")
        return edit_plan(name, lambda plan: edit_subject(
            plan,
            str(body.get("kind") or ""),
            str(body.get("key") or ""),
            body.get("anchor") if "anchor" in body else None,
            **kwargs,
        ))(request)

    @app.post(f"{api}/project/video/plan", include_in_schema=False)
    @guarded
    def plan(name: str, request: Request, body: dict = Body(default={})):
        """Plan shots with the writer in the background; the page follows its elapsed time."""
        owner = owner_of(request)
        _, audio, mix_settings, settings = mix_of(name)
        writer = writer_service(body)
        model = writer[4] if writer[2] == "OpenAI-compatible" else writer[0]
        run_id = None

        def save_reply(plan_data):
            return save_project_plan(store, name, audio, settings["style"], settings["limit"], plan_data, run=run_id,
                                     runtime=export.deps.runtime_config)

        def work(run):
            started = time.monotonic()
            # No ``with``: leaving it would wait for a writer that never answers.
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-shot-plan")
            future = pool.submit(plan_shots, mix_settings, settings["limit"], *writer,
                                 runtime=export.deps.runtime_config(),
                                 story_profile=settings["story_profile"],
                                 planned_video_policy=settings["planned_video_policy"])
            pool.shutdown(wait=False)
            while True:
                try:
                    plan_data, shots = future.result(timeout=visuals.PLAN_TICK)
                    break
                except FuturesTimeout:
                    elapsed = int(time.monotonic() - started)
                    if elapsed >= visuals.PLAN_TIMEOUT:
                        # A reply that still arrives later is saved, unless a newer plan was made by then.
                        future.add_done_callback(lambda done: done.exception() is None and save_reply(done.result()[0]))
                        raise H3Error(f"{model} hasn't returned a shot plan after {elapsed // 60} minutes, so "
                                      "planning stopped. Try again, pick another writer model, or copy the "
                                      "planner prompt into any chat model and paste its reply.") from None
                    run.status = f"Planning shots with {model}… {elapsed // 60}m{elapsed % 60:02d}s"
            if not save_reply(plan_data):
                raise H3Error("A newer shot plan was started or pasted while this one was planning, so this "
                              "reply was dropped.")
            run.status = f"Planned {len(shots)} shots in {int(time.monotonic() - started)}s."
            run.revision += 1

        run = VideoRun(owner, name, PLAN)
        run.status = f"Planning shots with {model}…"
        with runs.lock:
            check_available(owner, name)
            run_id = visuals.claim_plan(audio)
            runs.start(run, work)
        return {"video_run": run.public(None)}

    @app.post(f"{api}/project/video/prompt", include_in_schema=False)
    @guarded
    def planner_prompt(name: str, request: Request):
        owner_of(request)
        _, mix_settings, settings, _ = read_mix(name)
        return {"prompt": full_plan_prompt(
            mix_settings, settings["limit"], runtime=export.deps.runtime_config(),
            story_profile=settings["story_profile"], planned_video_policy=settings["planned_video_policy"],
        )}

    @app.post(f"{api}/project/video/reply", include_in_schema=False)
    @guarded
    def apply_reply(name: str, request: Request, body: dict = Body(...)):
        """Check a plan from another chat model like the built-in planner's, then save it with the mix."""
        reply = str(body.get("reply") or "")
        if not reply.strip():
            raise H3Error("Paste the chat model's JSON reply first.")
        with runs.lock:
            check_available(owner_of(request), name, allow_planning=True)
            _, audio, mix_settings, settings = mix_of(name)
            plan_data, shots = check_plan_reply(reply, mix_settings, settings["limit"])
            # Claiming a run drops the reply of any planning still running for this mix.
            save_project_plan(store, name, audio, settings["style"], settings["limit"], plan_data,
                              run=visuals.claim_plan(audio), runtime=export.deps.runtime_config)
        return {**payload(owner_of(request), name), "message": f"Applied the pasted {len(shots)}-shot plan."}

    @app.post(f"{api}/project/video/draw", include_in_schema=False)
    @guarded
    def draw(name: str, request: Request, body: dict = Body(default={})):
        """Draw the plan for the current settings and keep the images as the mix's stills, on the usual job path.

        ``only`` is ``all`` (the default), ``missing`` (shots not drawn from their current prompt) or
        a list of shot indexes; the other shots keep their images.
        """
        owner = owner_of(request)
        _, audio, _mix_settings, settings = mix_of(name, strict=True)
        data, result = project(name)
        if not result and settings["engine"] not in API_IMAGE_ENGINES:
            raise H3Error("Speak the project before drawing images.")
        if not has_gpu() and settings["engine"] not in API_IMAGE_ENGINES:
            raise H3Error("Choose an API image model to draw images in Workshop.")
        active_plan = visuals.read_plan(audio, settings["limit"])
        if active_plan is None:
            raise H3Error("This mix has no shot plan for the current Minimum shots yet. "
                          "Plan shots, or paste a plan from another chat model, then draw.")
        if not settings["engine"]:
            raise H3Error("No image model is available here.")
        only = body.get("only", "all")
        if not (only in ("all", "missing") or (isinstance(only, list) and only and all(type(i) is int for i in only))):
            raise H3Error("Draw all shots, the missing ones, or a list of shots.")
        if data.get("protected_shots") or body.get("shot_ids") is not None:
            rows = video_payload(name, data, result, export, store=store, view="playback")["plan"]["rows"]
            targets = only if isinstance(only, list) else [i for i, r in enumerate(rows)
                       if r["mode"] != "motion" and (only == "all" or r["status"] != "drawn")]
            only = unlocked(rows, data, targets, body.get("shot_ids"))
            if not only:
                raise H3Error("No unlocked shots need drawing.")
        values = [audio.name, settings["engine"], settings["style"], settings["limit"], settings["continuity"],
                  settings["orientation"], json.dumps(only), *export.values(owner)]
        import inspect

        gen_kwargs = {}
        if settings["engine"] in API_IMAGE_ENGINES:
            gen_kwargs["mix"] = (audio, _mix_settings)
        try:
            gen_params = inspect.signature(export.generate).parameters
            if "project_data" in gen_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_params.values()):
                gen_kwargs["project_data"] = data
        except (TypeError, ValueError):
            pass
        generate = partial(export.generate, **gen_kwargs) if gen_kwargs else export.generate
        return start_drawing(request, owner, name, DRAW, generate, visuals.VIDEO_INPUT_NAMES, values)

    @app.post(f"{api}/project/video/preview", include_in_schema=False)
    @guarded
    def draw_previews(name: str, request: Request, body: dict = Body(default={})):
        """Draw style previews with the project's image model and keep them for every project.

        ``presets`` is ``missing`` (the default: presets with no current preview for the model) or a
        list of preset names.
        """
        if export.preview is None:
            raise H3Error("Style previews aren't available here.")
        owner = owner_of(request)
        data, _result = project(name)
        settings = video_settings(data, export.engines)
        if not has_gpu() and settings["engine"] not in API_IMAGE_ENGINES:
            raise H3Error("Choose an API image model to draw style previews in Workshop.")
        if not settings["engine"]:
            raise H3Error("No image model is available here.")
        presets = body.get("presets", "missing")
        # Checked now, so a bad request or nothing to draw says so before waiting for the GPU.
        if not visuals.chosen_previews(export.deps.runtime_config().output_dir, settings["engine"], presets):
            raise H3Error("Every style preset already has a preview for this image model.")
        values = [settings["engine"], json.dumps(presets), *export.values(owner)]
        return start_drawing(request, owner, name, PREVIEW, export.preview, visuals.PREVIEW_INPUT_NAMES, values)

    @app.post(f"{api}/project/video/depth", include_in_schema=False)
    @guarded
    def generate_depth(name: str, request: Request, body: dict = Body(default={})):
        """Estimate missing depth (and joint MoGe-3 normals when selected) for drawn stills."""
        if not has_gpu():
            raise H3Error("Open Sound Stage on the GPU server to estimate depth.")
        get_services = getattr(export.deps, "generation_services", None)
        if not callable(get_services) or get_services() is None:
            raise H3Error("Depth estimation isn't available here.")
        owner = owner_of(request)
        session = session_of(request)
        root = export.deps.runtime_config().output_dir
        single_image = str(body.get("image") or "").strip() if isinstance(body, dict) else ""
        with runs.lock:
            check_available(owner, name)
            _, result, _, settings = mix_of(name)
            record = visuals.read_stills(result, root)
            if record is None or not record.get("shots"):
                raise H3Error("Draw the shots first: depth is estimated from the drawn images.")
            folder = visuals.stills_dir(result, root)
            images = [item["image"] for item in record["shots"] if item.get("image")]
            target_images = None
            if single_image:
                if single_image not in images:
                    raise H3Error("That shot image is not in the current stills.")
                images = [single_image]
                target_images = [single_image]
            depth_model = settings["depth_model"]
            normal_model = settings["normal_model"]
            shared_moge3 = effect_depth.is_moge3_model(depth_model) and depth_model == normal_model
            missing_depth = effect_depth.missing_stills(folder, images, depth_model)
            missing_normal = effect_normal.missing_stills(folder, images, normal_model) if shared_moge3 else []
            if not missing_depth and not missing_normal:
                msg = (
                    "Every drawn shot already has depth & normals for this model."
                    if shared_moge3
                    else "Every drawn shot already has depth for this model."
                )
                return {**payload(owner, name), "message": msg}
            run = VideoRun(owner, name, DEPTH)
            run.status = (
                "Estimating shot depth & normals with MoGe-3…"
                if shared_moge3
                else f"Estimating shot depth with {effect_depth.depth_model_label(depth_model)}…"
            )

            def work(run):
                if shared_moge3:
                    d_count, n_count = ensure_geometry_for_mix(
                        run, owner, session, result, depth_model, normal_model, target_images=target_images
                    )
                    count = d_count or n_count
                else:
                    count = ensure_depth_for_mix(run, owner, session, result, depth_model, target_images=target_images)
                if not count and not run.stop_requested:
                    run.status = "Every drawn shot already has depth for this model."

            runs.start(run, work)
        return {"video_run": run.public(None)}

    @app.post(f"{api}/project/video/normal", include_in_schema=False)
    @guarded
    def generate_normal(name: str, request: Request, body: dict = Body(default={})):
        """Estimate missing MoGe-3 surface normal maps for the mix's drawn stills using the selected Normal model."""
        if not has_gpu():
            raise H3Error("Open Sound Stage on the GPU server to estimate normals.")
        get_services = getattr(export.deps, "generation_services", None)
        if not callable(get_services) or get_services() is None:
            raise H3Error("Normal estimation isn't available here.")
        owner = owner_of(request)
        session = session_of(request)
        root = export.deps.runtime_config().output_dir
        single_image = str(body.get("image") or "").strip() if isinstance(body, dict) else ""
        with runs.lock:
            check_available(owner, name)
            _, result, _, settings = mix_of(name)
            if not effect_normal.is_enabled(settings["normal_model"]):
                raise H3Error("Choose a normal model before generating surface normal maps.")
            record = visuals.read_stills(result, root)
            if record is None or not record.get("shots"):
                raise H3Error("Draw the shots first: normals are estimated from the drawn images.")
            folder = visuals.stills_dir(result, root)
            images = [item["image"] for item in record["shots"] if item.get("image")]
            target_images = None
            if single_image:
                if single_image not in images:
                    raise H3Error("That shot image is not in the current stills.")
                images = [single_image]
                target_images = [single_image]
            missing = effect_normal.missing_stills(folder, images, settings["normal_model"])
            if not missing:
                return {**payload(owner, name), "message": "Every drawn shot already has normals for this model."}
            depth_model = settings["depth_model"]
            normal_model = settings["normal_model"]
            shared_moge3 = effect_depth.is_moge3_model(depth_model) and depth_model == normal_model
            run = VideoRun(owner, name, NORMAL)
            run.status = (
                "Estimating shot depth & normals with MoGe-3…"
                if shared_moge3
                else "Estimating shot normals with MoGe-3…"
            )

            def work(run):
                if shared_moge3:
                    _, count = ensure_geometry_for_mix(
                        run, owner, session, result, depth_model, normal_model, target_images=target_images
                    )
                else:
                    count = ensure_normal_for_mix(run, owner, session, result, normal_model, target_images=target_images)
                if not count and not run.stop_requested:
                    run.status = "Every drawn shot already has normals for this model."

            runs.start(run, work)
        return {"video_run": run.public(None)}

    @app.get(f"{api}/video/preview", include_in_schema=False)
    def preview_file(engine: str, file: str, request: Request):
        """A kept style preview; only files the model's previews record names."""
        owner_of(request)
        root = export.deps.runtime_config().output_dir
        path = visuals.preview_file_path(root, engine, file)
        if path is None:
            raise not_found()
        # Each preview gets a new name when drawn again, so a file never changes under its name.
        return file_response(path, request=request, media_type="image/jpeg", immutable=True)

    def website(name: str, request: Request, *, publishing=False):
        from .static_site import build_site

        owner = owner_of(request)
        check_available(owner, name)
        runtime = export.deps.runtime_config()
        with project_lock(name):
            data, result = project(name)
            if not result:
                raise H3Error("Speak the project before exporting a website.")
            site = store.soundstage_pages_site(name) if publishing else None
            settings = result_settings(result)
            timeline = timeline_payload(settings)
            soundtrack = applied_music(data)
            if music_mix_id(soundtrack) and timeline.get("duration"):
                timeline["music"] = {"start": 0, "end": timeline["duration"]}
            video = video_payload(name, data, result, export, store=store, result_snapshot=settings,
                                  timeline=timeline, view="playback")
            audio = mixed_audio(result, soundtrack, music_clips)
        dialogue = dialogue_export_config(
            data, video, settings, timeline=timeline, include_tracks=True, result=result,
            takes_dir=takes_dir(), always_include=True,
        ) or {"subtitles": bool(video["subtitles"]), "subtitle_style": str(video.get("subtitle_style") or "classic"),
              "subtitle_size": int(video["subtitle_size"]),
              "avatar_hold": video.get("avatar_hold", DEFAULT_AVATAR_HOLD),
              "avatar_size": int(video.get("avatar_size") or DEFAULT_AVATAR_SIZE),
              "dialogue_opacity": int(video["dialogue_opacity"]),
              "lines": list(timeline["lines"])}
        stream = TemporaryFile()
        try:
            build_site(stream, title=name, audio=audio, video=video, timeline=timeline, dialogue=dialogue,
                       folder=visuals.stills_dir(result, runtime.output_dir), runtime=runtime)
            size = stream.tell()
            stream.seek(0)
        except BaseException:
            stream.close()
            raise
        return stream, size, site

    @app.post(f"{api}/project/video/publish", include_in_schema=False)
    @guarded
    def publish_site(name: str, request: Request, body: dict = Body(default={})):
        from .cloudflare import credentials, publish_events

        if body.get("public") is not True or request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise H3Error("Confirm that you want to publish this project publicly.")
        account, token = credentials()

        def events():
            yield {"stage": "Packaging website"}
            stream, _, site = website(name, request, publishing=True)
            with stream:
                yield from publish_events(stream, site, account, token)

        if body.get("progress") is not True:
            for event in events():
                if "url" in event:
                    return event
            raise H3Error("Cloudflare did not return a site URL.")

        def lines():
            try:
                for event in events():
                    yield json.dumps(event) + "\n"
            except H3Error as exc:
                yield json.dumps({"error": str(exc)}) + "\n"
            except Exception as exc:
                logging.getLogger(__name__).error("Cloudflare publishing failed (%s)", type(exc).__name__)
                yield json.dumps({"error": "Website publishing failed. Check the server logs."}) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})

    @app.post(f"{api}/project/video/site", include_in_schema=False)
    @guarded
    def export_site(name: str, request: Request):
        """Download a standalone player without starting a video render."""
        stream, size, _ = website(name, request)
        return StreamingResponse(iter(lambda: stream.read(1024 * 1024), b""), media_type="application/zip",
                                 background=BackgroundTask(stream.close), headers={
                                     "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}-site.zip",
                                     "Content-Length": str(size), "Cache-Control": "private, no-store",
                                 })

    @app.post(f"{api}/project/video/save", include_in_schema=False)
    @guarded
    def save(name: str, request: Request, body: dict = Body(default={})):
        """Render the current stage, mix and chosen subtitles into a video in Media."""
        owner = owner_of(request)
        root = export.deps.runtime_config().output_dir
        run = SaveRun(owner, name, SAVE)
        run.status = "Rendering the video for Media…"

        def progress(frame, total):
            run.rendered_seconds = frame / visuals.FPS
            run.status = f"Rendering visual effects for Media… {frame * 100 // total}%"

        def on_status(message: str):
            if message:
                run.status = message

        def build_scene(current_plan, *, include_fx: bool = True, dialogue_cfg: dict | None = None):
            items = effects_pass.inventory(
                result, root, current_plan["rows"], current_plan["subjects"], data,
                speech=shot_speech_cues(mix_settings) if current_plan["rows"] else (),
                depth_model=settings["depth_model"],
                normal_model=settings["normal_model"],
            )
            mix_timeline = timeline_payload(mix_settings)
            stills_data = stills_payload(
                name, record, current_plan["rows"], items,
                folder=folder, depth_model=settings["depth_model"],
                normal_model=settings["normal_model"],
                style_preset=settings["preset"], timeline=mix_timeline,
                orientation=settings["orientation"],
            )
            if not include_fx and stills_data and stills_data.get("shots"):
                stills_data = {
                    **stills_data,
                    "shots": [
                        {k: v for k, v in s.items() if k not in ("effects", "effect_layers", "focus_cues")}
                        for s in stills_data["shots"]
                    ],
                }
            if (
                dialogue_cfg is None
                and settings["subtitles"]
                and stills_data
                and any(_shot_needs_browser_stage(s) for s in stills_data.get("shots") or ())
            ):
                dialogue_cfg = dialogue_export_config(
                    data, settings, mix_settings, timeline=mix_timeline, include_tracks=False, always_include=True,
                )
            return effect_scene(
                stills_data,
                mix_settings,
                timeline=mix_timeline,
                dialogue=dialogue_cfg,
            )

        def work(run):
            started = time.monotonic()
            mode_label = "stage" if scene is not None else "stills"
            print(
                f"[soundstage] Save to Media started for {name!r} "
                f"({settings['export_resolution']} {settings['orientation']}, {mode_label})",
                flush=True,
            )
            try:
                options = {}
                soundtrack = applied_music(data)
                if music_mix_id(soundtrack):
                    with project_lock(name):
                        options["soundtrack"] = mixed_audio(result, soundtrack, music_clips)
                    options["music"] = soundtrack
                effective_scene = scene
                if (effective_scene is not None
                        and isinstance(effective_scene.dialogue, dict)
                        and "avatar_tracks" not in effective_scene.dialogue):
                    speakers = effective_scene.dialogue.get("speakers") or []
                    if any((s.get("avatar") or {}).get("avatar_id") and (s.get("avatar") or {}).get("enabled") for s in speakers):
                        try:
                            from h3_app.soundstage.results import lossless_master_for
                            from h3_app.virtual_hosts import store as virtual_host_store

                            dry_audio = lossless_master_for(result) or Path(result)
                            tracks = virtual_host_store.build_soundstage_avatar_tracks(
                                dry_audio,
                                effective_scene.dialogue.get("lines") or [],
                                chunks=(mix_settings or {}).get("chunks"),
                                takes_dir=save_takes_dir,
                            )
                            effective_scene = EffectScene(
                                effective_scene.stills_revision,
                                effective_scene.shots,
                                effective_scene.sounds,
                                dialogue={**effective_scene.dialogue, "avatar_tracks": tracks},
                            )
                        except Exception:
                            pass
                video = visuals.render_stills(
                    result, root, subtitles=subtitles, scene=effective_scene, progress=progress,
                    status=on_status,
                    resolution=settings["export_resolution"], orientation=settings["orientation"],
                    duration=float((mix_settings or {}).get("duration") or 0),
                    stopped=lambda: run.stop_requested,
                    box_opacity=settings["dialogue_opacity"] / 100.0,
                    project_data=data,
                    video_cfg=settings,
                    **options,
                )
                print(
                    f"[soundstage] Save to Media finished for {name!r}: {video.name} "
                    f"({time.monotonic() - started:.1f}s)",
                    flush=True,
                )
                run.rendered_seconds = float((mix_settings or {}).get("duration") or run.rendered_seconds)
                run.status = f"Saved {video.name} to Media."
                run.revision += 1
            except Exception as exc:
                print(
                    f"[soundstage] Save to Media stopped for {name!r} after "
                    f"{time.monotonic() - started:.1f}s: {exc}",
                    flush=True,
                )
                raise

        with runs.lock:
            check_available(owner, name)
            data, result = project(name)
            if not result:
                raise H3Error("Speak the project first: the video is drawn from its mix.")
            settings = video_settings(data, export.engines)
            _, mix_settings = planning_mix(name, data, result, export, store=store)
            record = visuals.read_stills(result, root)
            subtitles = settings["subtitle_size"] if settings["subtitles"] else 0
            folder = visuals.stills_dir(result, root)
            plan = None
            scene = None
            save_takes_dir = None
            if mix_settings and not mix_settings.get("visual_timing_error"):
                saved = visuals.read_plan(result, settings["limit"])
                plan = plan_payload(name, saved, float(mix_settings.get("duration") or 0), record,
                                    mix_settings.get("voices", {}), root, result, settings)
                include_fx = settings["effects_enabled"] and body.get("include_effects") is not False
                has_dynamic_shots = any(
                    r.get("mode") in ("motion", "hybrid")
                    or (video_slot_is_ready(r.get("video")) and r.get("video_url"))
                    or (model3d_slot_is_ready(r.get("model3d")) and r.get("model3d_url"))
                    for r in plan["rows"]
                )
                try:
                    save_takes_dir = Path(export.deps.runtime_config().outputs_dir) / "drama3_takes"
                except Exception:
                    save_takes_dir = None
                dialogue_cfg = dialogue_export_config(
                    data, settings, mix_settings,
                    include_tracks=False,
                )
                if include_fx or has_dynamic_shots or dialogue_cfg is not None:
                    scene = build_scene(plan, include_fx=include_fx, dialogue_cfg=dialogue_cfg)
            if record is None and scene is None:
                raise H3Error("Draw the images first: the video is rendered from them.")
            runs.start(run, work)
        return {"video_run": run.public(None)}

    def _cached_still_thumb(folder: Path, file_name: str, source: Path) -> Path:
        thumbs_dir = folder / ".thumbs"
        target = thumbs_dir / f"{file_name}.thumb.jpg"
        if target.is_file():
            return target
        from PIL import Image

        tmp = thumbs_dir / f".{uuid.uuid4().hex}.jpg"
        try:
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(source) as image:
                image.draft("RGB", (256, 144))
                image.thumbnail((256, 144), Image.Resampling.LANCZOS)
                image.convert("RGB").save(tmp, "JPEG", quality=78)
            os.replace(tmp, target)
            return target
        except OSError:
            return source
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    @app.get(f"{api}/video/still", include_in_schema=False)
    def still(name: str, file: str, request: Request, thumb: bool = False):
        """One of the mix's stills; only images its stills record names."""
        with found():
            owner_of(request)
            _, result = project(name)
            audio = Path(result) if result else planning_audio(name, export.deps.runtime_config().output_dir)
        root = export.deps.runtime_config().output_dir
        record = visuals.read_stills(audio, root)
        names = {item["image"] for item in record["shots"]} | {
            item.get("image") for item in (record.get("portraits") or {}).values()} if record else set()
        if file not in names:
            raise not_found()
        # Each drawing names its images afresh, so a still never changes under its name.
        folder = visuals.stills_dir(audio, root)
        path = folder / file
        if thumb and path.is_file():
            return file_response(
                _cached_still_thumb(folder, file, path),
                request=request,
                media_type="image/jpeg",
                immutable=True,
            )
        media = "image/png" if file.endswith(".png") else "image/jpeg"
        return file_response(path, request=request, media_type=media, immutable=True)

    @app.post(f"{api}/project/video/interrupt", include_in_schema=False)
    @guarded
    def stop(name: str, request: Request):
        owner = owner_of(request)
        with runs.lock:
            run = runs.active(owner, name)
            if run is None:
                return {"message": "Nothing is being planned or drawn."}
            if run.kind == PLAN:
                return {"message": "Planning can't be stopped; its reply is dropped if you plan again or paste a plan."}
            run.stop_requested = True
            kind = run.kind
            job_id = run.job_id
            family = run.family
        if interrupt is not None and job_id is not None:
            return {"message": interrupt(session_of(request), family=("drama3_visuals" if kind == SAVE else family), job_id=job_id)}
        if kind == SAVE:
            return {"message": "Stopping video export…"}
        if kind == DEPTH:
            return {"message": "Stopping depth estimation."}
        if kind == NORMAL:
            return {"message": "Stopping normal estimation."}
        if kind == "background":
            return {"message": "Stopping AI background reconstruction…"}
        if kind in EFFECT_RUNS:
            return {"message": "Stopping effects enhancement."}
        if kind == VIDEO_SLOT_RUN:
            return {"message": "Stopping video generation…"}
        if kind == MODEL3D_SLOT_RUN:
            return {"message": "Stopping 3D object generation…"}
        if kind == HYPERFRAME_RUN:
            return {"message": "Stopping HyperFrame generation…"}
        return {"message": "The run is still starting. Try again in a moment."}

    @app.get(f"{api}/video", include_in_schema=False)
    def video_file(name: str, request: Request):
        """The newest illustrated video made from the project's mix."""
        with found():
            owner_of(request)
            data, result = project(name)
        video, _ = project_export(result, data) if result else (None, {})
        ver = str(video.stat().st_mtime_ns) if video and Path(video).is_file() else ""
        return file_response(
            video,
            request=request,
            media_type="video/mp4",
            version=ver,
            accepted_versions=(file_version(video),) if video else (),
        )

    install_hyperframe_routes(
        app,
        export,
        api=api,
        store=store,
        owner_of=owner_of,
        session_of=session_of,
        payload=payload,
        project=project,
        mix_of=mix_of,
        read_mix=read_mix,
        runs=runs,
        check_available=check_available,
        has_gpu=has_gpu,
        edit_plan=edit_plan,
    )

    return runs
