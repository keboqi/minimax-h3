"""Thin FastAPI route installer for workflow-specific Soundstage production tools (P2).

Exposes:
- Production: Frozen Cuts (list/freeze/promote) & Delivery Pre-Flight QC Gate
- Storytelling: Take Audition Shelf & Cross-Scene Continuity Inspector
- Documentary: B-Roll Slot Manager summary
- Education: Phrase-linked ``data-word-anchor`` HyperFrame & WebGPU spotlight trigger resolution
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import Body, FastAPI, Request

from h3_app.soundstage import visuals as app_visuals
from h3_app.soundstage.production_tools import (
    ACTIVE_CUT_KEY,
    audit_story_continuity,
    freeze_cut,
    list_frozen_cuts,
    list_take_candidates,
    promote_frozen_cut,
    record_take_candidate,
    resolve_word_anchor_triggers,
    run_preflight_qc,
    select_take_candidate,
    summarize_broll_slots,
)
from h3_app.soundstage.results import lossless_master_for, result_settings

from ..page_routes import owner_of
from ..page_runs import guarded
from .page_cast import cast_voices
from .page_common import timeline_payload
from .page_store import editing, project_lock
from .page_video import DEFAULT_SUBTITLE_STYLE, plan_payload, video_payload


def install_production_tool_routes(
    app: FastAPI,
    *,
    api: str,
    store,
    video_export,
    runtime_config: Callable[[], Any],
    project: Callable[[str], tuple[dict[str, Any], str | None]],
) -> None:
    """Install Soundstage's workflow-specific production tool routes."""

    @app.get(f"{api}/project/cuts", include_in_schema=False)
    @guarded
    def read_frozen_cuts(name: str, request: Request):
        owner_of(request)
        data, _ = project(name)
        return {
            "name": name,
            "active_cut_id": data.get(ACTIVE_CUT_KEY),
            "cuts": list_frozen_cuts(data),
        }

    @app.post(f"{api}/project/cuts/freeze", include_in_schema=False)
    @guarded
    def create_frozen_cut(name: str, request: Request, body: dict = Body(default={})):
        owner_of(request)
        with project_lock(name):
            data, result = project(name)
            stills_rev = None
            effects_rev = None
            if video_export is not None and (result or data.get("visual_plan")):
                vp = video_payload(name, data, result, video_export, view="playback")
                stills_rev = (vp.get("stills") or {}).get("revision")
                effects_rev = vp.get("effects_revision")
            with editing(store, name, bump=None) as cur:
                cut = freeze_cut(
                    cur,
                    label=str(body.get("label") or ""),
                    result_file=Path(result).name if result else None,
                    stills_revision=stills_rev,
                    effects_revision=effects_rev,
                    note=str(body.get("note") or ""),
                    activate=bool(body.get("activate", True)),
                )
        return {"name": name, "cut": cut, "active_cut_id": cur.get(ACTIVE_CUT_KEY), "cuts": list_frozen_cuts(cur)}

    @app.post(f"{api}/project/cuts/{{cut_id}}/promote", include_in_schema=False)
    @guarded
    def promote_cut_route(cut_id: str, name: str, request: Request):
        owner_of(request)
        with project_lock(name):
            with editing(store, name, bump=None) as cur:
                cut = promote_frozen_cut(cur, cut_id)
        return {"name": name, "cut": cut, "active_cut_id": cur.get(ACTIVE_CUT_KEY), "cuts": list_frozen_cuts(cur)}

    @app.get(f"{api}/project/preflight", include_in_schema=False)
    @guarded
    def preflight_qc(name: str, request: Request):
        """Read-only Delivery Pre-Flight QC Gate."""
        owner_of(request)
        data, result = project(name)
        mix_settings = result_settings(result) if result else {}
        root = runtime_config().output_dir
        record = app_visuals.read_stills(Path(result), root) if result else None
        saved_plan = None
        if result:
            raw_saved = app_visuals.read_plan(Path(result))
            saved_plan = raw_saved.get("plan") if isinstance(raw_saved, dict) else None
        elif isinstance(data.get("visual_plan"), dict):
            saved_plan = data["visual_plan"].get("plan")
        depth_missing = 0
        normal_missing = 0
        if video_export is not None and (result or data.get("visual_plan")):
            vp = video_payload(name, data, result, video_export, view="playback")
            depth_missing = int(vp.get("depth_missing") or 0)
            normal_missing = int(vp.get("normal_missing") or 0)
        master_wav = lossless_master_for(result) if result else None
        report = run_preflight_qc(
            data,
            result_path=master_wav or result,
            mix_settings=mix_settings,
            plan=saved_plan,
            record=record,
            depth_missing=depth_missing,
            normal_missing=normal_missing,
            dialogue_style=str(data.get("video_subtitle_style") or DEFAULT_SUBTITLE_STYLE),
            portrait=str(data.get("video_orientation") or "landscape") == "portrait",
        )
        return {"name": name, "preflight": report}

    @app.get(f"{api}/project/continuity", include_in_schema=False)
    @guarded
    def story_continuity(name: str, request: Request):
        """Read-only Storytelling Cross-Scene Continuity Inspector."""
        owner_of(request)
        data, result = project(name)
        saved_plan = None
        if result:
            raw_saved = app_visuals.read_plan(Path(result))
            saved_plan = raw_saved.get("plan") if isinstance(raw_saved, dict) else None
        elif isinstance(data.get("visual_plan"), dict):
            saved_plan = data["visual_plan"].get("plan")
        voices = cast_voices(data, runtime_config)
        report = audit_story_continuity(data, saved_plan, voices=voices)
        return {"name": name, "continuity": report}

    @app.get(f"{api}/project/takes/audition", include_in_schema=False)
    @guarded
    def read_take_audition(name: str, request: Request, line_index: int | None = None):
        owner_of(request)
        data, _ = project(name)
        return {"name": name, "shelf": list_take_candidates(data, line_index=line_index)}

    @app.post(f"{api}/project/takes/audition", include_in_schema=False)
    @guarded
    def update_take_audition(name: str, request: Request, body: dict = Body(...)):
        owner_of(request)
        action = str(body.get("action") or "record").strip().lower()
        line_index = int(body.get("line_index", 0))
        take_key = str(body.get("take_key") or "").strip()
        with project_lock(name):
            with editing(store, name, bump=None) as cur:
                if action == "select":
                    selected = select_take_candidate(cur, line_index, take_key)
                    return {"name": name, "selected": selected, "shelf": list_take_candidates(cur, line_index=line_index)}
                candidates = record_take_candidate(
                    cur,
                    line_index,
                    take_key,
                    score=body.get("score"),
                    note=str(body.get("note") or ""),
                )
        return {"name": name, "candidates": candidates, "shelf": list_take_candidates(cur, line_index=line_index)}

    @app.get(f"{api}/project/broll/slots", include_in_schema=False)
    @guarded
    def read_broll_slots(name: str, request: Request):
        """Read-only Documentary B-Roll Slot Manager summary."""
        owner_of(request)
        data, result = project(name)
        rows = []
        if video_export is not None and (result or data.get("visual_plan")):
            vp = video_payload(name, data, result, video_export, view="playback")
            rows = (vp.get("plan") or {}).get("rows") or []
        return {"name": name, "slots": summarize_broll_slots(rows)}

    @app.post(f"{api}/project/word-anchors", include_in_schema=False)
    @guarded
    def resolve_word_anchors(name: str, request: Request, body: dict = Body(...)):
        """Read-only Education phrase-linked ``data-word-anchor`` trigger resolver."""
        owner_of(request)
        _data, result = project(name)
        html_src = str(body.get("html") or "")
        shot_start = float(body.get("shot_start") or 0.0)
        shot_end = float(body["shot_end"]) if body.get("shot_end") is not None else None
        mix_settings = result_settings(result) if result else {}
        lines = timeline_payload(mix_settings)["lines"] if mix_settings else (body.get("lines") or [])
        triggers = resolve_word_anchor_triggers(html_src, lines, shot_start=shot_start, shot_end=shot_end)
        return {"name": name, "triggers": triggers}
