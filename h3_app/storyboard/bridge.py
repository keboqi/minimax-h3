"""Bridge Soundstage illustrated audio projects into mode-aware Storyboard specs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .model import CUT, FLOW, SCENE_SECONDS
from .writer import plan_scenes_with_modes


def _soundstage_cast(
    project_data: dict[str, Any],
    visual_plan: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Cast descriptions in billing order, with portrait paths when available."""
    descriptions: dict[str, str] = {}
    portraits: dict[str, str] = {}
    plan = (visual_plan or {}).get("plan") if isinstance(visual_plan, dict) else None
    if isinstance(plan, dict):
        for key, desc in (plan.get("characters") or {}).items():
            clean = str(key or "").strip()
            if clean and clean.casefold() != "narrator":
                descriptions[clean] = str(desc or "").strip()
        for key, raw_path in (plan.get("character_images") or {}).items():
            clean = str(key or "").strip()
            if clean and raw_path:
                portraits[clean] = str(raw_path)
    for slot in range(16):
        save_name = str(project_data.get(f"voice_{slot}_save_name") or "").strip()
        if not save_name or save_name.casefold() == "narrator":
            continue
        if save_name not in descriptions:
            descriptions[save_name] = str(project_data.get(f"voice_{slot}_description") or "").strip()
        portrait = str(project_data.get(f"voice_{slot}_image") or "").strip()
        if portrait and save_name not in portraits:
            portraits[save_name] = portrait
    return descriptions, portraits


def storyboard_spec_from_soundstage(
    name: str,
    project_data: dict[str, Any],
    *,
    visual_plan: dict[str, Any] | None = None,
    usual_seconds: int = 8,
    for_import: bool = False,
    include_metadata: bool = False,
) -> dict[str, Any]:
    """Promote a Soundstage project (cast + visual shot plan or script) into a Storyboard spec.

    With ``for_import=True``, returns a strict ``storyboard_import``-compatible spec: cast is
    filtered to characters with portrait files on disk and non-import metadata keys are omitted.
    """
    spec, _ = soundstage_plan(name, project_data, visual_plan=visual_plan, usual_seconds=usual_seconds,
                              for_import=for_import, include_metadata=include_metadata)
    return spec


def soundstage_plan(name: str, project_data: dict[str, Any], *, for_import: bool, usual_seconds: int = 8,
                    runtime=None, result=None,
                    visual_plan: dict[str, Any] | None = None,
                    include_metadata: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Build the scene spec and collect the local files its cast pictures refer to."""
    vplan = visual_plan if visual_plan is not None else project_data.get("visual_plan")
    cast_descs, cast_portraits = _soundstage_cast(project_data, vplan)
    plan = (vplan.get("plan") or {}) if isinstance(vplan, dict) else {}
    if plan.get("characters") and (runtime is not None or plan.get("character_references")):
        from h3_app.soundstage.visuals import resolve_character_seed_portraits
        refs = resolve_character_seed_portraits(vplan, vplan.get("style") or "", runtime, project_data=project_data)
        for key, ref in refs.items():
            cast_portraits[key] = str(ref["path"])
    duration = plan.get("duration")
    if result:
        from h3_app.soundstage.results import result_settings
        from h3_app.soundstage.visual_timing import bind_plan
        settings = result_settings(result)
        if settings.get("duration"):
            duration = settings["duration"]
            plan = bind_plan(plan, settings)
    shots = plan.get("shots") or []

    raw_scenes: list[dict[str, Any]] = []
    if shots:
        for idx, shot in enumerate(shots, 1):
            prompt = str(shot.get("prompt") or "").strip()
            if not prompt:
                continue
            transition = str(shot.get("transition") or "cut").strip().lower()
            start = shot.get("start")
            end = shots[idx].get("start") if idx < len(shots) else duration
            seconds = shot.get("seconds")
            if not seconds and isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start:
                seconds = round(end - start) or 1
            raw_scenes.append({
                "key": f"shot_{idx:02d}",
                "title": str(shot.get("beat") or f"Shot {idx}"),
                "prompt": prompt,
                "seconds": int(seconds or usual_seconds),
                "link": FLOW if raw_scenes and transition == "dissolve" else CUT,
            })
    else:
        script_text = str(project_data.get("text") or "").strip()
        if script_text:
            raw_scenes.append({
                "key": "shot_01",
                "title": str(project_data.get("title") or name),
                "prompt": script_text[:800],
                "seconds": min(max(int(usual_seconds), SCENE_SECONDS[0]), SCENE_SECONDS[-1]),
                "link": CUT,
            })

    portraits = {name: cast_portraits[name] for name in cast_descs
                 if cast_portraits.get(name) and Path(cast_portraits[name]).is_file()}
    active_cast_names = list(portraits if for_import else cast_descs)

    planned_scenes = plan_scenes_with_modes(
        raw_scenes,
        cast_names=active_cast_names,
        cast_descriptions=cast_descs,
        usual_seconds=usual_seconds,
    )
    if for_import and not include_metadata:
        for scene in planned_scenes:
            scene.pop("mode_rationale", None)

    cast_entries = []
    for character in active_cast_names:
        member = {"name": character}
        if character in portraits:
            member["image"] = Path(portraits[character]).name
        if not for_import or include_metadata:
            member["description"] = cast_descs[character]
        cast_entries.append(member)

    spec: dict[str, Any] = {
        "name": str(name or project_data.get("title") or "Soundstage Storyboard")[:120],
        "cast": cast_entries,
        "scenes": planned_scenes,
    }
    if not for_import or include_metadata:
        spec["source_soundstage"] = str(name)
    cast_files = list(portraits.values())
    if include_metadata:
        spec["cast_files"] = cast_files
        spec["unpictured_cast"] = [
            {"name": c, "description": description}
            for c, description in cast_descs.items() if c not in portraits
        ]
    return spec, cast_files
