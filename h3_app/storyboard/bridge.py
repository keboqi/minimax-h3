"""Bridge Soundstage illustrated audio projects into mode-aware Storyboard specs."""
from __future__ import annotations

from typing import Any

from .model import CUT, FLOW, SCENE_SECONDS
from .writer import plan_scenes_with_modes


def _soundstage_cast(
    project_data: dict[str, Any],
    visual_plan: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Extract canonical non-narrator cast names, descriptions, and optional portrait paths."""
    names: list[str] = []
    descriptions: dict[str, str] = {}
    portraits: dict[str, str] = {}
    plan = (visual_plan or {}).get("plan") if isinstance(visual_plan, dict) else None
    if isinstance(plan, dict):
        for key, desc in (plan.get("characters") or {}).items():
            clean = str(key or "").strip()
            if clean and clean.casefold() != "narrator":
                names.append(clean)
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
            names.append(save_name)
            descriptions[save_name] = str(project_data.get(f"voice_{slot}_description") or "").strip()
        portrait = str(project_data.get(f"voice_{slot}_image") or "").strip()
        if portrait and save_name not in portraits:
            portraits[save_name] = portrait
    return list(dict.fromkeys(names)), descriptions, portraits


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
    from pathlib import Path

    vplan = visual_plan if visual_plan is not None else project_data.get("visual_plan")
    cast_names, cast_descs, cast_portraits = _soundstage_cast(project_data, vplan)
    shots = (((vplan or {}).get("plan") or {}).get("shots") or []) if isinstance(vplan, dict) else []

    raw_scenes: list[dict[str, Any]] = []
    if shots:
        for idx, shot in enumerate(shots, 1):
            prompt = str(shot.get("prompt") or "").strip()
            if not prompt:
                continue
            transition = str(shot.get("transition") or "cut").strip().lower()
            raw_scenes.append({
                "key": f"shot_{idx:02d}",
                "title": str(shot.get("beat") or f"Shot {idx}"),
                "prompt": prompt,
                "seconds": min(max(int(shot.get("seconds") or usual_seconds), SCENE_SECONDS[0]), SCENE_SECONDS[-1]),
                "link": FLOW if idx > 1 and transition == "dissolve" else CUT,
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

    pictured_cast = [
        {"name": c, "image": Path(cast_portraits[c]).name, "_path": cast_portraits[c]}
        for c in cast_names
        if cast_portraits.get(c) and Path(cast_portraits[c]).is_file()
    ]
    pictured_names = [member["name"] for member in pictured_cast]
    active_cast_names = pictured_names if for_import else cast_names

    planned_scenes = plan_scenes_with_modes(
        raw_scenes,
        cast_names=active_cast_names,
        cast_descriptions=cast_descs,
        usual_seconds=usual_seconds,
    )
    if for_import and not include_metadata:
        for scene in planned_scenes:
            scene.pop("mode_rationale", None)

    if for_import:
        cast_entries = [
            ({"name": m["name"], "image": m["image"], "description": cast_descs.get(m["name"], "")}
             if include_metadata else {"name": m["name"], "image": m["image"]})
            for m in pictured_cast
        ]
    else:
        pictured_by_name = {m["name"]: m["image"] for m in pictured_cast}
        cast_entries = [
            {
                "name": c,
                "description": cast_descs.get(c, ""),
                **({"image": pictured_by_name[c]} if c in pictured_by_name else {}),
            }
            for c in cast_names
        ]

    spec: dict[str, Any] = {
        "name": str(name or project_data.get("title") or "Soundstage Storyboard")[:120],
        "cast": cast_entries,
        "scenes": planned_scenes,
    }
    if not for_import or include_metadata:
        spec["source_soundstage"] = str(name)
    if include_metadata:
        spec["cast_files"] = [m["_path"] for m in pictured_cast]
        spec["unpictured_cast"] = [
            {"name": c, "description": cast_descs.get(c, "")}
            for c in cast_names if c not in pictured_names
        ]
    return spec
