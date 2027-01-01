"""HyperFrames shot mode engine, templates, optional video slot schema, and bundle storage.

Soundstage shots support three visual modes:
- ``image``: Traditional illustrated still + WebGPU visual effects (default, 100% backward compatible).
- ``motion``: Full-frame deterministic HyperFrame (HTML/CSS/SVG + seekable timeline) composition.
- ``hybrid``: Illustrated still + WebGPU effects with a transparent ``alpha: true`` HyperFrame overlay.

Every shot may also carry an optional ``video`` slot with a description, screen placement (``rect``),
and in-shot time frame (``window``). Video slots may be pre-planned as placeholders (``state="planned"``)
and filled later via manual generation, Media Library selection, upload, or batch auto-generation.
When no actual video file is attached (``state != "ready"``), the slot hides cleanly at runtime and export.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import html as html_lib
import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from h3_app.catalog import (
    KANDINSKY3D_FACE_PRESETS,
    KANDINSKY3D_MAX_FACES,
    KANDINSKY3D_MIN_FACES,
)
from h3_app.errors import H3Error

SHOT_MODES = ("image", "motion", "hybrid")
SHOT_MODE_LABELS = {
    "image": "Image + VFX",
    "motion": "HyperFrame",
    "hybrid": "Hybrid",
}

STORY_PROFILES: dict[str, dict[str, Any]] = {
    "story": {
        "id": "story",
        "label": "Cinematic Story",
        "summary": "Mostly illustrated stills with subtle VFX; HyperFrame reserved for chapter titles.",
        "mix": "90% Image + VFX · 10% HyperFrame",
        "tools": ["take_audition_shelf", "continuity_inspector", "local_room_audition"],
        "planner_hint": (
            "Default to mode='image' for almost every shot. Use mode='motion' only if an opening "
            "title card or chapter transition genuinely benefits from kinetic typography."
        ),
    },
    "doc": {
        "id": "doc",
        "label": "Visual Documentary",
        "summary": "Mixes illustrated scenes, animated route maps, callout overlays, and planned B-roll video slots.",
        "mix": "45% Image · 35% HyperFrame · 20% Hybrid",
        "tools": ["source_attribution_cards", "broll_slot_manager", "beat_lock"],
        "planner_hint": (
            "Blend mode='image', mode='motion' (maps, charts, title cards), and mode='hybrid' "
            "(illustrated scenes with transparent callout/lower-third overlays). Attach pre-planned "
            "video placeholders where B-roll footage enriches the narration."
        ),
    },
    "explainer": {
        "id": "explainer",
        "label": "Explainer & Data",
        "summary": "Motion-first charts, timelines, kinetic quotes, and split-screen B-roll placeholders.",
        "mix": "25% Image · 60% HyperFrame · 15% Hybrid",
        "tools": ["word_anchor_triggers", "safe_band_wireframe", "progressive_reveal"],
        "planner_hint": (
            "Favor mode='motion' with templates like split_chart_video, timeline_strip, route_map, "
            "and kinetic_quote. Use mode='hybrid' for annotated diagrams over illustrations."
        ),
    },
    "podcast": {
        "id": "podcast",
        "label": "Podcast & Motion",
        "summary": "Clean animated quotes, chapter strips, and optional studio video insets.",
        "mix": "20% Image · 65% HyperFrame · 15% Hybrid",
        "tools": ["frozen_cuts", "dependency_graph", "preflight_qc_gate"],
        "planner_hint": (
            "Favor mode='motion' with kinetic_quote, timeline_strip, and full_video_title templates "
            "so spoken episodes feel dynamic without requiring heavy still illustration on every beat."
        ),
    },
}
DEFAULT_STORY_PROFILE = "story"

PLANNED_VIDEO_POLICIES: dict[str, dict[str, str]] = {
    "placeholders": {
        "id": "placeholders",
        "label": "Plan placeholders (hide if empty)",
        "description": "Planner may schedule video slots; fill them later via Generate or Media, or leave hidden.",
    },
    "auto_generate": {
        "id": "auto_generate",
        "label": "Plan & batch auto-generate",
        "description": "Planner schedules video slots and highlights Auto-generate videos for one-click rendering.",
    },
    "match_media": {
        "id": "match_media",
        "label": "Plan & pick from Media",
        "description": "Planner schedules video slots intended to be filled with existing Media Library clips.",
    },
    "off": {
        "id": "off",
        "label": "No planned video slots",
        "description": "Planner omits video slots unless you enable one manually on a shot.",
    },
}
DEFAULT_PLANNED_VIDEO_POLICY = "placeholders"

VIDEO_LAYOUT_PRESETS: dict[str, dict[str, Any]] = {
    "full": {"id": "full", "label": "Full frame", "x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0, "radius": 0, "fit": "cover"},
    "split": {"id": "split", "label": "Split right", "x": 50.0, "y": 10.0, "w": 46.0, "h": 54.0, "radius": 14, "fit": "cover"},
    "pip": {"id": "pip", "label": "Corner PiP", "x": 66.0, "y": 32.0, "w": 30.0, "h": 32.0, "radius": 14, "fit": "cover"},
    "inset": {"id": "inset", "label": "Upper inset", "x": 54.0, "y": 10.0, "w": 40.0, "h": 34.0, "radius": 14, "fit": "cover"},
}

MODEL3D_LAYOUT_PRESETS: dict[str, dict[str, Any]] = {
    k: {**v} for k, v in VIDEO_LAYOUT_PRESETS.items()
}

MODEL3D_MOTION_PRESETS: dict[str, dict[str, str]] = {
    "turntable": {"id": "turntable", "label": "360° Turntable", "description": "Steady deterministic 360° orbit synchronized to the shot timeline."},
    "hero_arc": {"id": "hero_arc", "label": "Hero Orbit Arc", "description": "Cinematic museum arc sweeping ±38° with gentle elevation lift."},
    "float_inspect": {"id": "float_inspect", "label": "Floating Inspect", "description": "Subtle weightless hover combined with smooth side-to-side yaw."},
    "reveal_zoom": {"id": "reveal_zoom", "label": "Reveal Dolly Zoom", "description": "Ease-out dolly zoom and reveal turn from 3/4 profile."},
    "static": {"id": "static", "label": "Static Pose", "description": "Fixed azimuth, elevation, and zoom angle throughout the slot window."},
}
DEFAULT_MODEL3D_MOTION = "turntable"
MODEL3D_LIGHTING_PRESETS = ("studio", "warm", "dramatic", "clay")

HYPERFRAME_TEMPLATES: dict[str, dict[str, Any]] = {
    "split_chart_video": {
        "id": "split_chart_video",
        "name": "Split-Screen Chart + Video",
        "description": "Animated metric bars on the left with an optional native video slot on the right. Expands cleanly when video is hidden.",
        "default_mode": "motion",
        "alpha": False,
        "video_preset": "split",
        "accent": "#2d6a78",
        "default_params": {
            "eyebrow": "KEY METRIC",
            "title": "Signal momentum across chapters",
            "subtitle": "Live breakdown synchronized to narration",
            "metric_value": "+64%",
            "metric_label": "Lift vs baseline",
            "bars": "28, 46, 62, 84, 94",
            "bar_labels": "Q1, Q2, Q3, Q4, Now",
            "accent": "#38bdf8",
            "bg": "#0c131d",
        },
    },
    "full_video_title": {
        "id": "full_video_title",
        "name": "Full-Bleed Video + Title Card",
        "description": "Cinematic chapter title and lower ribbon over an optional full-bleed video clip; falls back to an atmospheric graphic backdrop.",
        "default_mode": "motion",
        "alpha": False,
        "video_preset": "full",
        "accent": "#c06236",
        "default_params": {
            "eyebrow": "CHAPTER 01",
            "title": "Into the quiet frequency",
            "subtitle": "Where the broadcast first crossed the ridge",
            "tag": "FIELD RECORDING",
            "accent": "#f59e0b",
            "bg": "#111015",
        },
    },
    "route_map": {
        "id": "route_map",
        "name": "Route Map & Waypoints",
        "description": "Animated SVG route path drawing between three waypoints with telemetry badge and optional corner PiP video.",
        "default_mode": "motion",
        "alpha": False,
        "video_preset": "pip",
        "accent": "#2a8f7b",
        "default_params": {
            "eyebrow": "ROUTE TRACE",
            "title": "Northern Crossing",
            "point_a": "Harbor Gate",
            "point_b": "Signal Ridge",
            "point_c": "Observatory",
            "distance": "42.8 km · 1,140 m elev",
            "accent": "#34d399",
            "bg": "#0b1417",
        },
    },
    "callout_lower_third": {
        "id": "callout_lower_third",
        "name": "Callout Pin + Lower-Third",
        "description": "Transparent overlay (alpha: true) built for Hybrid shots: animated pointer pin plus lower-third nameplate over the illustrated still.",
        "default_mode": "hybrid",
        "alpha": True,
        "video_preset": "pip",
        "accent": "#d97706",
        "default_params": {
            "eyebrow": "DETAIL CALLOUT",
            "title": "Primary relay dish",
            "subtitle": "Aligned 14° northeast at dusk",
            "pin_x": "62",
            "pin_y": "38",
            "accent": "#f59e0b",
        },
    },
    "kinetic_quote": {
        "id": "kinetic_quote",
        "name": "Kinetic Quote Pull",
        "description": "Editorial typography with staggered word entrance, animated accent rule, and speaker attribution.",
        "default_mode": "motion",
        "alpha": False,
        "video_preset": "pip",
        "accent": "#7c5cbf",
        "default_params": {
            "eyebrow": "EXCERPT",
            "quote": "Every silent room still remembers the rhythm of the voice that left it.",
            "attribution": "Field Notes · Tape 04",
            "accent": "#a78bfa",
            "bg": "#110f1a",
        },
    },
    "timeline_strip": {
        "id": "timeline_strip",
        "name": "Timeline Chapter Strip",
        "description": "Animated multi-milestone progress track highlighting key dates or beats along the shot duration.",
        "default_mode": "motion",
        "alpha": False,
        "video_preset": "inset",
        "accent": "#3b82f6",
        "default_params": {
            "eyebrow": "TIMELINE",
            "title": "How the sequence unfolded",
            "steps": "1974|First relay, 1988|Storm outage, 2003|Archive found, 2026|Signal decoded",
            "accent": "#60a5fa",
            "bg": "#0d1320",
        },
    },
    "3d_artifact_showcase": {
        "id": "3d_artifact_showcase",
        "name": "3D Artifact Showcase",
        "description": "Editorial exhibit card on the left paired with an interactive/time-synced 3D GLB showcase stage on the right.",
        "default_mode": "motion",
        "alpha": False,
        "video_preset": "split",
        "accent": "#0ea5e9",
        "default_params": {
            "eyebrow": "3D ARTIFACT",
            "title": "Recovered field specimen",
            "subtitle": "Time-synced WebGL2 PBR turntable synchronized to narration",
            "spec_1": "PBR Textured GLB",
            "spec_2": "360° Turntable",
            "spec_3": "Offline WebGL2",
            "accent": "#38bdf8",
            "bg": "#0a111c",
        },
    },
}

DEFAULT_MOTION_TEMPLATE = "split_chart_video"
DEFAULT_HYBRID_TEMPLATE = "callout_lower_third"


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed != parsed:  # NaN
        return default
    return max(low, min(high, parsed))


def normalize_mode(mode: Any) -> str:
    text = str(mode or "image").strip().lower()
    if text in ("hyperframe", "hf", "code"):
        return "motion"
    return text if text in SHOT_MODES else "image"


def normalize_story_profile(profile: Any) -> str:
    text = str(profile or DEFAULT_STORY_PROFILE).strip().lower()
    return text if text in STORY_PROFILES else DEFAULT_STORY_PROFILE


def normalize_planned_video_policy(policy: Any) -> str:
    text = str(policy or DEFAULT_PLANNED_VIDEO_POLICY).strip().lower()
    return text if text in PLANNED_VIDEO_POLICIES else DEFAULT_PLANNED_VIDEO_POLICY


def normalize_video_rect(raw: Any, *, default_preset: str = "split") -> dict[str, Any]:
    preset_key = str((raw or {}).get("preset") or default_preset).strip().lower() if isinstance(raw, dict) else default_preset
    base = VIDEO_LAYOUT_PRESETS.get(preset_key) or VIDEO_LAYOUT_PRESETS["split"]
    if not isinstance(raw, dict):
        return {
            "preset": base["id"],
            "x": base["x"],
            "y": base["y"],
            "w": base["w"],
            "h": base["h"],
            "radius": base["radius"],
            "fit": base["fit"],
        }
    x = round(_clamp(raw.get("x"), 0.0, 95.0, base["x"]), 2)
    y = round(_clamp(raw.get("y"), 0.0, 95.0, base["y"]), 2)
    w = round(_clamp(raw.get("w"), 5.0, 100.0 - x, min(base["w"], 100.0 - x)), 2)
    h = round(_clamp(raw.get("h"), 5.0, 100.0 - y, min(base["h"], 100.0 - y)), 2)
    radius = int(round(_clamp(raw.get("radius"), 0.0, 48.0, float(base["radius"]))))
    fit = str(raw.get("fit") or base["fit"]).strip().lower()
    if fit not in ("cover", "contain"):
        fit = "cover"
    preset = preset_key if preset_key in VIDEO_LAYOUT_PRESETS else "custom"
    return {"preset": preset, "x": x, "y": y, "w": w, "h": h, "radius": radius, "fit": fit}


def normalize_video_window(raw: Any, *, shot_duration: float | None = None) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {
            "start": 0.0,
            "end": round(float(shot_duration), 3) if shot_duration and shot_duration > 0 else None,
            "trim_start": 0.0,
            "muted": True,
        }
    max_end = float(shot_duration) if shot_duration and shot_duration > 0 else 600.0
    start = round(_clamp(raw.get("start"), 0.0, max_end, 0.0), 3)
    raw_end = raw.get("end")
    end: float | None
    if raw_end is None or raw_end == "":
        end = round(float(shot_duration), 3) if shot_duration and shot_duration > 0 else None
    else:
        parsed_end = _clamp(raw_end, start + 0.1, max_end, max(start + 0.5, max_end))
        end = round(parsed_end, 3)
    if end is not None and end <= start:
        end = round(min(max_end, start + 0.25), 3)
    trim_start = round(_clamp(raw.get("trim_start"), 0.0, 3600.0, 0.0), 3)
    muted = True if raw.get("muted") is None else bool(raw.get("muted"))
    return {"start": start, "end": end, "trim_start": trim_start, "muted": muted}


def normalize_video_slot(raw: Any, *, shot_duration: float | None = None, default_preset: str = "split") -> dict[str, Any] | None:
    """Normalize an optional video slot on a shot.

    Returns ``None`` when the shot has no video slot configured.
    """
    if not isinstance(raw, dict):
        return None
    enabled = bool(raw.get("enabled", True))
    description = str(raw.get("description") or "").strip()
    media_file = str(raw.get("media_file") or "").strip()
    origin = str(raw.get("origin") or "").strip()
    source = str(raw.get("source") or ("media" if media_file and origin == "media" else "generate")).strip().lower()
    if source not in ("generate", "media", "upload"):
        source = "generate"
    if not enabled and not description and not media_file:
        return None
    state = "ready" if media_file and str(raw.get("state") or "ready").strip().lower() != "planned" else "planned"
    if not media_file:
        state = "planned"
    match_style = True if raw.get("match_style") is None else bool(raw.get("match_style"))
    backend_raw = str(raw.get("backend") or "").strip().lower()
    backend = backend_raw if backend_raw in ("tela", "comfyui") else ""
    out = {
        "enabled": enabled,
        "state": state,
        "description": description,
        "source": source,
        "media_file": media_file,
        "origin": origin,
        "match_style": match_style,
        "rect": normalize_video_rect(raw.get("rect"), default_preset=default_preset),
        "window": normalize_video_window(raw.get("window"), shot_duration=shot_duration),
    }
    if backend:
        out["backend"] = backend
    return out


def video_slot_is_ready(slot: Any) -> bool:
    return bool(
        isinstance(slot, dict)
        and slot.get("enabled")
        and slot.get("state") == "ready"
        and str(slot.get("media_file") or "").strip()
    )


def video_slot_is_planned(slot: Any) -> bool:
    return bool(isinstance(slot, dict) and slot.get("enabled") and not video_slot_is_ready(slot))


def normalize_model3d_motion(raw: Any) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    preset = str(src.get("preset") or DEFAULT_MODEL3D_MOTION).strip().lower()
    if preset not in MODEL3D_MOTION_PRESETS:
        preset = DEFAULT_MODEL3D_MOTION
    lighting = str(src.get("lighting") or "studio").strip().lower()
    if lighting not in MODEL3D_LIGHTING_PRESETS:
        lighting = "studio"
    return {
        "preset": preset,
        "speed": round(_clamp(src.get("speed"), 0.1, 4.0, 1.0), 2),
        "azimuth": round(_clamp(src.get("azimuth"), -360.0, 360.0, 25.0), 1),
        "elevation": round(_clamp(src.get("elevation"), -80.0, 80.0, 16.0), 1),
        "zoom": round(_clamp(src.get("zoom"), 0.4, 2.5, 1.0), 2),
        "lighting": lighting,
        "wireframe": bool(src.get("wireframe", False)),
        "transparent_bg": True if src.get("transparent_bg") is None else bool(src.get("transparent_bg")),
    }


def normalize_model3d_slot(
    raw: Any,
    *,
    shot_duration: float | None = None,
    default_preset: str = "split",
) -> dict[str, Any] | None:
    """Normalize an optional 3D GLB object slot on a shot (mirrors ``normalize_video_slot``)."""
    if not isinstance(raw, dict):
        return None
    enabled = bool(raw.get("enabled", True))
    description = str(raw.get("description") or "").strip()
    media_file = str(raw.get("media_file") or "").strip()
    origin = str(raw.get("origin") or "").strip()
    source = str(raw.get("source") or ("media" if media_file and origin == "media" else "generate")).strip().lower()
    if source not in ("generate", "media", "upload", "shot_still"):
        source = "generate"
    if not enabled and not description and not media_file:
        return None
    state = "ready" if media_file and str(raw.get("state") or "ready").strip().lower() != "planned" else "planned"
    if not media_file:
        state = "planned"
    match_style = True if raw.get("match_style") is None else bool(raw.get("match_style"))
    image_engine = str(raw.get("image_engine") or "").strip()
    out: dict[str, Any] = {
        "enabled": enabled,
        "state": state,
        "description": description,
        "source": source,
        "media_file": media_file,
        "origin": origin,
        "match_style": match_style,
        "with_texture": True if raw.get("with_texture") is None else bool(raw.get("with_texture")),
        "rect": normalize_video_rect(raw.get("rect"), default_preset=default_preset),
        "window": normalize_video_window(raw.get("window"), shot_duration=shot_duration),
        "motion": normalize_model3d_motion(raw.get("motion")),
    }
    if image_engine:
        out["image_engine"] = image_engine
    if raw.get("concept_image"):
        out["concept_image"] = str(raw.get("concept_image")).strip()
    if raw.get("source_image"):
        out["source_image"] = str(raw.get("source_image")).strip()
    raw_fp = str(raw.get("face_preset") or "").strip().lower()
    raw_mf = raw.get("max_faces")
    if raw_fp in KANDINSKY3D_FACE_PRESETS:
        out["face_preset"] = raw_fp
        out["max_faces"] = KANDINSKY3D_FACE_PRESETS[raw_fp]
    elif raw_fp == "custom" or raw_mf not in (None, ""):
        try:
            mf = max(KANDINSKY3D_MIN_FACES, min(KANDINSKY3D_MAX_FACES, int(raw_mf)))
        except (TypeError, ValueError):
            if raw_fp == "custom":
                out["face_preset"] = "custom"
        else:
            out["face_preset"] = "custom" if raw_fp == "custom" else next(
                (pid for pid, count in KANDINSKY3D_FACE_PRESETS.items() if count == mf),
                "custom",
            )
            out["max_faces"] = mf
    return out


def model3d_slot_is_ready(slot: Any) -> bool:
    return bool(
        isinstance(slot, dict)
        and slot.get("enabled")
        and slot.get("state") == "ready"
        and str(slot.get("media_file") or "").strip()
    )


def model3d_slot_is_planned(slot: Any) -> bool:
    return bool(isinstance(slot, dict) and slot.get("enabled") and not model3d_slot_is_ready(slot))


def normalize_hyperframe(raw: Any, *, mode: str = "image", beat: str = "", prompt: str = "") -> dict[str, Any] | None:
    """Normalize the ``hyperframe`` metadata stored on a shot."""
    resolved_mode = normalize_mode(mode)
    if resolved_mode == "image" and not isinstance(raw, dict):
        return None
    raw = raw if isinstance(raw, dict) else {}
    default_tpl = DEFAULT_HYBRID_TEMPLATE if resolved_mode == "hybrid" else DEFAULT_MOTION_TEMPLATE
    template_id = str(raw.get("template_id") or default_tpl).strip()
    if template_id not in HYPERFRAME_TEMPLATES and template_id != "custom":
        template_id = default_tpl
    tpl = HYPERFRAME_TEMPLATES.get(template_id) or HYPERFRAME_TEMPLATES[default_tpl]
    base_params = deepcopy(tpl["default_params"])
    if beat and not raw.get("params"):
        if "title" in base_params:
            base_params["title"] = beat[:88]
        elif "quote" in base_params:
            base_params["quote"] = beat[:160]
    if isinstance(raw.get("params"), dict):
        for key, val in raw["params"].items():
            if val is not None:
                base_params[str(key)] = str(val)
    alpha = bool(raw["alpha"]) if "alpha" in raw else (resolved_mode == "hybrid" or bool(tpl.get("alpha")))
    if resolved_mode == "hybrid":
        alpha = True
    brief = str(raw.get("brief") or "").strip() or str(beat or prompt or "").strip()
    try:
        revision = max(1, int(raw.get("revision") or 1))
    except (TypeError, ValueError):
        revision = 1
    return {
        "template_id": template_id,
        "brief": brief,
        "params": base_params,
        "alpha": alpha,
        "revision": revision,
        "custom": bool(raw.get("custom", False)),
        "content_hash": str(raw.get("content_hash") or ""),
    }


def default_video_preset_for(hyperframe: dict[str, Any] | None, mode: str) -> str:
    if isinstance(hyperframe, dict):
        tpl = HYPERFRAME_TEMPLATES.get(str(hyperframe.get("template_id") or ""))
        if tpl and tpl.get("video_preset") in VIDEO_LAYOUT_PRESETS:
            return str(tpl["video_preset"])
    return "pip" if normalize_mode(mode) == "image" else "split"


# ---------------------------------------------------------------------------
# Static contract validation for custom / AI-authored HyperFrame HTML
# ---------------------------------------------------------------------------

_EXTERNAL_URL_RE = re.compile(
    r"""(?:src|href)\s*=\s*["']\s*(?:https?:)?//(?!(?:soundstage-export\.invalid|127\.0\.0\.1|localhost)\b)""",
    re.IGNORECASE,
)
_NETWORK_CALL_RE = re.compile(
    r"""\b(?:fetch\s*\(|(?:XMLHttpRequest|EventSource|WebSocket|navigator\.sendBeacon)\b)""",
    re.IGNORECASE,
)
_COMPOSITION_RE = re.compile(r"""data-composition-id\s*=\s*["'][^"']+["']""", re.IGNORECASE)
_TIMELINE_RE = re.compile(r"""(?:__timelines|renderHyperframe)""")


def validate_hyperframe_html(source: str) -> dict[str, Any]:
    """Validate that a HyperFrame HTML bundle is offline-safe and seekable."""
    text = str(source or "").strip()
    errors: list[str] = []
    warnings: list[str] = []
    if not text:
        errors.append("HyperFrame HTML is empty.")
        return {"ok": False, "errors": errors, "warnings": warnings}
    if len(text) > 512_000:
        errors.append("HyperFrame HTML exceeds the 512 KB limit.")
    if _EXTERNAL_URL_RE.search(text):
        errors.append("External network URLs in src/href are not allowed; HyperFrames must run offline.")
    if _NETWORK_CALL_RE.search(text):
        errors.append("Network APIs (fetch, XMLHttpRequest, WebSocket) are not allowed inside a HyperFrame.")
    if not _COMPOSITION_RE.search(text):
        errors.append('Missing composition root attribute: add data-composition-id="..." on the stage element.')
    if not _TIMELINE_RE.search(text):
        errors.append("Missing seekable timeline hook: register window.__timelines[id] = { seek(t), duration() }.")
    if "Math.random(" in text:
        warnings.append("Math.random() found; use deterministic math for frame-accurate export.")
    if "Date.now(" in text or "performance.now(" in text:
        warnings.append("Wall-clock time found; drive animations from the seek(time) parameter instead.")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------------------
# Immutable bundle storage on disk
# ---------------------------------------------------------------------------

def _safe_shot_key(shot_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(shot_id or "shot").strip()).strip("-.")
    return cleaned[:64] or "shot"


def hyperframes_root(stills_folder: Path) -> Path:
    return Path(stills_folder) / "hyperframes"


def hyperframe_shot_dir(stills_folder: Path, shot_id: str) -> Path:
    return hyperframes_root(stills_folder) / _safe_shot_key(shot_id)


def _manifest_path(shot_dir: Path) -> Path:
    return shot_dir / "manifest.json"


def read_hyperframe_manifest(stills_folder: Path, shot_id: str) -> dict[str, Any]:
    path = _manifest_path(hyperframe_shot_dir(stills_folder, shot_id))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_hyperframe_bundle(
    stills_folder: Path,
    shot_id: str,
    html_source: str,
    *,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and save an immutable revision of a shot's HyperFrame HTML."""
    check = validate_hyperframe_html(html_source)
    if not check["ok"]:
        raise H3Error("Invalid HyperFrame HTML: " + " ".join(check["errors"]))
    shot_dir = hyperframe_shot_dir(stills_folder, shot_id)
    shot_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_hyperframe_manifest(stills_folder, shot_id)
    revisions = list(manifest.get("revisions") or [])
    next_rev = max((int(item.get("revision") or 0) for item in revisions), default=0) + 1
    rev_dir = shot_dir / f"rev-{next_rev}"
    rev_dir.mkdir(parents=True, exist_ok=True)
    html_path = rev_dir / "index.html"
    html_path.write_text(html_source, encoding="utf-8")
    digest = hashlib.sha256(html_source.encode("utf-8")).hexdigest()[:16]
    entry = {
        "revision": next_rev,
        "file": f"rev-{next_rev}/index.html",
        "content_hash": digest,
        "warnings": check["warnings"],
        **(meta or {}),
    }
    revisions.append(entry)
    manifest = {
        "shot_id": shot_id,
        "active_revision": next_rev,
        "revisions": revisions[-24:],
    }
    tmp = shot_dir / f".manifest-{uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(_manifest_path(shot_dir))
    return {
        "revision": next_rev,
        "content_hash": digest,
        "path": html_path,
        "warnings": check["warnings"],
        "revisions": manifest["revisions"],
    }


def read_hyperframe_bundle(
    stills_folder: Path,
    shot_id: str,
    revision: int | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Read a saved HyperFrame revision HTML and its manifest."""
    shot_dir = hyperframe_shot_dir(stills_folder, shot_id)
    manifest = read_hyperframe_manifest(stills_folder, shot_id)
    revisions = manifest.get("revisions") or []
    if not revisions:
        return None, manifest
    target = revision if revision is not None else manifest.get("active_revision")
    chosen = next((item for item in reversed(revisions) if item.get("revision") == target), None) or revisions[-1]
    html_path = shot_dir / str(chosen.get("file") or f"rev-{chosen['revision']}/index.html")
    if not html_path.is_file():
        return None, manifest
    try:
        return html_path.read_text(encoding="utf-8"), manifest
    except OSError:
        return None, manifest


# ---------------------------------------------------------------------------
# Offline deterministic HyperFrame template renderer
# ---------------------------------------------------------------------------

def _esc(value: Any) -> str:
    return html_lib.escape(str(value or ""), quote=True)


def _safe_color(value: Any, fallback: str) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{3,8}", text):
        return text
    return fallback


def _video_slot_markup(video: dict[str, Any] | None, *, video_url: str, duration: float) -> tuple[str, dict[str, Any]]:
    rect = normalize_video_rect((video or {}).get("rect") if isinstance(video, dict) else None)
    win = normalize_video_window((video or {}).get("window") if isinstance(video, dict) else None, shot_duration=duration)
    v_start = float(win["start"])
    v_end = float(win["end"]) if win.get("end") is not None else float(duration)
    v_dur = max(0.1, round(v_end - v_start, 3))
    v_trim = float(win.get("trim_start") or 0.0)
    desc = _esc((video or {}).get("description") or "Optional video slot")
    style = (
        f"left:{rect['x']}%;top:{rect['y']}%;width:{rect['w']}%;height:{rect['h']}%;"
        f"border-radius:{rect['radius']}px;object-fit:{rect['fit']};"
    )
    src_attr = f' src="{_esc(video_url)}"' if video_url else ""
    muted_attr = " muted" if win.get("muted", True) else ""
    is_full = "true" if (rect["w"] >= 90.0 and rect["h"] >= 90.0) else "false"
    markup = f"""
    <div class="hf-video-wrap" data-optional="true" data-full="{is_full}" data-start="{v_start}" data-duration="{v_dur}" data-trim="{v_trim}" style="{style}">
      <video class="hf-video" data-optional="true" data-start="{v_start}" data-duration="{v_dur}" data-trim="{v_trim}"{src_attr}{muted_attr} loop playsinline preload="auto" style="width:100%;height:100%;object-fit:{rect['fit']};border-radius:{rect['radius']}px;"></video>
      <div class="hf-video-placeholder" aria-hidden="true">
        <span class="hf-vp-tag">PLANNED VIDEO SLOT · HIDDEN AT RUNTIME</span>
        <strong class="hf-vp-desc">{desc}</strong>
        <span class="hf-vp-meta">{v_start:.1f}s – {v_end:.1f}s · {int(round(rect['w']))}% × {int(round(rect['h']))}%</span>
      </div>
    </div>
    """
    return markup, {"rect": rect, "start": v_start, "end": v_end, "duration": v_dur, "trim_start": v_trim}


def _model3d_slot_markup(
    model3d: dict[str, Any] | None,
    *,
    model3d_url: str,
    duration: float,
    always_emit: bool = False,
) -> tuple[str, dict[str, Any]]:
    if not always_emit and not (isinstance(model3d, dict) and model3d.get("enabled")) and not model3d_url:
        return "", {}
    rect = normalize_video_rect((model3d or {}).get("rect") if isinstance(model3d, dict) else None)
    win = normalize_video_window((model3d or {}).get("window") if isinstance(model3d, dict) else None, shot_duration=duration)
    motion = normalize_model3d_motion((model3d or {}).get("motion") if isinstance(model3d, dict) else None)
    m_start = float(win["start"])
    m_end = float(win["end"]) if win.get("end") is not None else float(duration)
    m_dur = max(0.1, round(m_end - m_start, 3))
    desc = _esc((model3d or {}).get("description") or "Optional 3D object slot")
    style = (
        f"left:{rect['x']}%;top:{rect['y']}%;width:{rect['w']}%;height:{rect['h']}%;"
        f"border-radius:{rect['radius']}px;"
    )
    src_attr = f' data-src="{_esc(model3d_url)}"' if model3d_url else ""
    is_full = "true" if (rect["w"] >= 90.0 and rect["h"] >= 90.0) else "false"
    is_trans = "true" if motion.get("transparent_bg", True) else "false"
    motion_json = _esc(json.dumps(motion, separators=(",", ":")))
    preset_label = MODEL3D_MOTION_PRESETS.get(motion["preset"], {}).get("label", motion["preset"])
    markup = f"""
    <div class="hf-model3d-wrap" data-optional="true" data-full="{is_full}" data-transparent="{is_trans}" data-start="{m_start}" data-duration="{m_dur}" data-motion="{motion_json}" style="{style}">
      <canvas class="hf-model3d-canvas" data-optional="true"{src_attr} style="width:100%;height:100%;border-radius:{rect['radius']}px;"></canvas>
      <div class="hf-model3d-placeholder" aria-hidden="true">
        <span class="hf-m3d-tag">PLANNED 3D OBJECT SLOT · HIDDEN AT RUNTIME</span>
        <strong class="hf-vp-desc">{desc}</strong>
        <span class="hf-vp-meta">{m_start:.1f}s – {m_end:.1f}s · {int(round(rect['w']))}% × {int(round(rect['h']))}% · {_esc(preset_label)}</span>
      </div>
    </div>
    """
    return markup, {"rect": rect, "start": m_start, "end": m_end, "duration": m_dur, "motion": motion}


_COMMON_STYLE = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root { color-scheme: light; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: transparent !important;
    color-scheme: light;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    color: #f8fafc;
    -webkit-font-smoothing: antialiased;
  }
  #stage {
    position: relative; width: 100%; height: 100%; overflow: hidden;
    background: var(--hf-bg, #0c131d);
  }
  #stage[data-alpha="true"] { background: transparent !important; }
  .hf-video-wrap {
    position: absolute; overflow: hidden; z-index: 4;
    box-shadow: 0 22px 60px rgba(0,0,0,0.45);
    border: 1px solid rgba(255,255,255,0.14);
    background: #06090e;
    transition: opacity 0.12s linear;
  }
  .hf-video { display: block; width: 100%; height: 100%; }
  .hf-video-placeholder { display: none; }
  /* Runtime & Export graceful-hide rule: unfilled optional video slots disappear completely. */
  #stage[data-has-video="false"][data-authoring="false"] .hf-video-wrap[data-optional="true"] {
    display: none !important;
  }
  /* Motion Studio authoring mode: show dashed placeholder guide when no clip is attached yet. */
  #stage[data-has-video="false"][data-authoring="true"] .hf-video-wrap[data-optional="true"] {
    display: flex !important;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    gap: 6px;
    padding: clamp(8px, 1.8vw, 18px);
    text-align: center;
    background: rgba(15, 20, 32, 0.72);
    border: 2px dashed rgba(245, 158, 11, 0.8);
    box-shadow: inset 0 0 0 9999px rgba(245, 158, 11, 0.08);
  }
  /* Full-bleed planned video slots show a sleek corner badge so they never collide with title/credits text. */
  #stage[data-has-video="false"][data-authoring="true"] .hf-video-wrap[data-optional="true"][data-full="true"] {
    justify-content: flex-start;
    align-items: flex-end;
    padding: 4% 4.5%;
    background: rgba(245, 158, 11, 0.04);
    box-shadow: none;
  }
  #stage[data-has-video="false"][data-authoring="true"] .hf-video-wrap[data-full="true"] .hf-video-placeholder {
    max-width: 42%;
    align-items: flex-end;
    text-align: right;
    padding: 8px 12px;
    border-radius: 10px;
    background: rgba(10, 14, 24, 0.84);
    border: 1px dashed rgba(245, 158, 11, 0.72);
  }
  #stage[data-has-video="false"][data-authoring="true"] .hf-video { display: none; }
  #stage[data-has-video="false"][data-authoring="true"] .hf-video-placeholder {
    display: flex; flex-direction: column; align-items: center; gap: 5px;
    max-width: 100%; overflow: hidden;
  }
  .hf-vp-tag {
    font-size: clamp(8px, 0.85vw, 11px); font-weight: 700; letter-spacing: 0.07em;
    color: #fbbf24; background: rgba(15, 23, 42, 0.84);
    padding: 3px 8px; border-radius: 999px; white-space: nowrap;
  }
  .hf-vp-desc {
    font-size: clamp(10px, 1.15vw, 14px); font-weight: 600; color: #fffbeb;
    max-width: 96%; line-height: 1.3;
    display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden;
  }
  .hf-vp-meta {
    font-size: clamp(9px, 0.9vw, 12px); color: rgba(254, 243, 199, 0.82);
    font-variant-numeric: tabular-nums;
  }
  .hf-model3d-wrap {
    position: absolute; overflow: hidden; z-index: 5;
    box-shadow: 0 22px 60px rgba(0,0,0,0.42);
    border: 1px solid rgba(56, 189, 248, 0.24);
    background: radial-gradient(circle at 50% 38%, rgba(22, 33, 50, 0.86) 0%, rgba(8, 12, 20, 0.92) 100%);
    transition: opacity 0.12s linear;
  }
  #stage[data-has-model3d="true"] .hf-model3d-wrap[data-transparent="true"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
  }
  .hf-model3d-canvas { display: block; width: 100%; height: 100%; }
  .hf-model3d-placeholder { display: none; }
  /* Runtime & Export graceful-hide rule for unfilled 3D object slots (mirrors video slot). */
  #stage:not([data-has-model3d="true"])[data-authoring="false"] .hf-model3d-wrap[data-optional="true"] {
    display: none !important;
  }
  #stage:not([data-has-model3d="true"])[data-authoring="true"] .hf-model3d-wrap[data-optional="true"] {
    display: flex !important;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    gap: 6px;
    padding: clamp(8px, 1.8vw, 18px);
    text-align: center;
    background: rgba(10, 22, 34, 0.72);
    border: 2px dashed rgba(56, 189, 248, 0.85);
    box-shadow: inset 0 0 0 9999px rgba(56, 189, 248, 0.08);
  }
  #stage:not([data-has-model3d="true"])[data-authoring="true"] .hf-model3d-wrap[data-optional="true"][data-full="true"] {
    justify-content: flex-start;
    align-items: flex-end;
    padding: 4% 4.5%;
    background: rgba(56, 189, 248, 0.04);
    box-shadow: none;
  }
  #stage:not([data-has-model3d="true"])[data-authoring="true"] .hf-model3d-wrap[data-full="true"] .hf-model3d-placeholder {
    max-width: 42%;
    align-items: flex-end;
    text-align: right;
    padding: 8px 12px;
    border-radius: 10px;
    background: rgba(10, 18, 28, 0.84);
    border: 1px dashed rgba(56, 189, 248, 0.76);
  }
  #stage:not([data-has-model3d="true"])[data-authoring="true"] .hf-model3d-canvas { display: none; }
  #stage:not([data-has-model3d="true"])[data-authoring="true"] .hf-model3d-placeholder {
    display: flex; flex-direction: column; align-items: center; gap: 5px;
    max-width: 100%; overflow: hidden;
  }
  .hf-m3d-tag {
    font-size: clamp(8px, 0.85vw, 11px); font-weight: 700; letter-spacing: 0.07em;
    color: #38bdf8; background: rgba(15, 23, 42, 0.86);
    padding: 3px 8px; border-radius: 999px; white-space: nowrap;
  }
  .hf-eyebrow {
    font-size: clamp(11px, 1.2vw, 15px);
    letter-spacing: 0.16em;
    text-transform: uppercase;
    font-weight: 700;
    color: var(--hf-accent, #38bdf8);
  }
"""

_COMMON_RUNTIME_SCRIPT = """
  (function() {
    const stage = document.getElementById("stage");
    const compId = stage.dataset.compositionId || "shot";
    const totalDuration = Math.max(0.2, Number(stage.dataset.duration) || 4);
    const clamp01 = (v) => Math.max(0, Math.min(1, v));
    const easeOutCubic = (x) => 1 - Math.pow(1 - clamp01(x), 3);
    const easeOutQuart = (x) => 1 - Math.pow(1 - clamp01(x), 4);

    function syncOptionalVideo(localTime, opts) {
      const wrap = stage.querySelector(".hf-video-wrap");
      const video = stage.querySelector("video.hf-video");
      if (!wrap || !video) return Promise.resolve();
      const hasVideo = stage.dataset.hasVideo === "true" && Boolean(video.getAttribute("src"));
      const authoring = stage.dataset.authoring === "true";
      const start = Number(wrap.dataset.start) || 0;
      const dur = Math.max(0.1, Number(wrap.dataset.duration) || totalDuration);
      const trim = Math.max(0, Number(wrap.dataset.trim) || 0);
      const inWindow = localTime >= start - 0.001 && localTime <= start + dur + 0.001;

      if (!hasVideo) {
        if (!video.paused) video.pause();
        wrap.style.opacity = authoring ? (inWindow ? "1" : "0.42") : "0";
        return Promise.resolve();
      }
      wrap.style.opacity = inWindow ? "1" : "0";
      wrap.style.visibility = inWindow ? "visible" : "hidden";
      if (!inWindow) {
        if (!video.paused) video.pause();
        return Promise.resolve();
      }
      let target = Math.max(0, localTime - start + trim);
      const vDur = Number.isFinite(video.duration) && video.duration > 0.2 ? video.duration : 0;
      if (vDur > 0 && target > vDur - 0.05) {
        target = video.loop ? (target % Math.max(0.2, vDur - 0.05)) : Math.max(0, vDur - 0.05);
      }
      if (opts && opts.externalVideo) return Promise.resolve();
      const exact = Boolean(opts && opts.exact);
      if (exact) {
        if (!video.paused) video.pause();
        const waitReady = video.readyState >= 2
          ? Promise.resolve()
          : new Promise((resolve) => {
              let done = false;
              const finish = () => { if (!done) { done = true; resolve(); } };
              video.addEventListener("loadeddata", finish, {once: true});
              video.addEventListener("canplay", finish, {once: true});
              setTimeout(finish, 3000);
              if (video.networkState === 0) { try { video.load(); } catch {} }
            });
        return waitReady.then(() => {
          let tSeek = Math.max(0, localTime - start + trim);
          const d = Number.isFinite(video.duration) && video.duration > 0.2 ? video.duration : 0;
          if (d > 0 && tSeek > d - 0.05) {
            tSeek = video.loop ? (tSeek % Math.max(0.2, d - 0.05)) : Math.max(0, d - 0.05);
          }
          if (Math.abs((video.currentTime || 0) - tSeek) <= 0.012) return;
          return new Promise((resolve) => {
            let done = false;
            const finish = () => { if (!done) { done = true; resolve(); } };
            video.addEventListener("seeked", finish, {once: true});
            setTimeout(finish, 450);
            try { video.currentTime = tSeek; } catch { finish(); }
          });
        });
      }
      if (opts && opts.playing) {
        if (Math.abs((video.currentTime || 0) - target) > 0.25 && video.readyState >= 1) {
          try { video.currentTime = target; } catch {}
        }
        if (video.paused && video.readyState >= 2) {
          video.play().catch(() => {});
        }
      } else {
        if (!video.paused) video.pause();
        if (Math.abs((video.currentTime || 0) - target) > 0.03 && video.readyState >= 1) {
          try { video.currentTime = target; } catch {}
        }
      }
      return Promise.resolve();
    }

    let m3dViewer = null;
    let m3dLoadedUrl = "";
    let m3dLoadPromise = Promise.resolve();

    function parseModel3dMotion(wrap) {
      try {
        const raw = wrap.dataset.motion;
        return raw ? JSON.parse(raw) : {};
      } catch {
        return {};
      }
    }

    function ensureModel3dLoaded(canvas, url) {
      if (!url || !window.H3GlbViewer) return Promise.resolve();
      if (!m3dViewer) {
        try {
          m3dViewer = window.H3GlbViewer.createViewer(canvas, {
            interactive: false,
            autoRotate: false,
            background: "transparent",
          });
        } catch {
          return Promise.resolve();
        }
      }
      if (m3dLoadedUrl !== url) {
        m3dLoadedUrl = url;
        m3dLoadPromise = m3dViewer.loadUrl(url).catch(() => {});
      }
      return m3dLoadPromise;
    }

    function syncOptionalModel3d(localTime, opts) {
      const wrap = stage.querySelector(".hf-model3d-wrap");
      const canvas = stage.querySelector("canvas.hf-model3d-canvas");
      if (!wrap || !canvas) return Promise.resolve();
      const url = canvas.dataset.src || "";
      const hasModel3d = stage.dataset.hasModel3d === "true" && Boolean(url);
      const authoring = stage.dataset.authoring === "true";
      const start = Number(wrap.dataset.start) || 0;
      const dur = Math.max(0.1, Number(wrap.dataset.duration) || totalDuration);
      const inWindow = localTime >= start - 0.001 && localTime <= start + dur + 0.001;

      if (!hasModel3d) {
        wrap.style.opacity = authoring ? (inWindow ? "1" : "0.42") : "0";
        return Promise.resolve();
      }
      wrap.style.opacity = inWindow ? "1" : "0";
      wrap.style.visibility = inWindow ? "visible" : "hidden";
      if (!inWindow) return Promise.resolve();

      const motion = parseModel3dMotion(wrap);
      const relTime = Math.max(0, Math.min(dur, localTime - start));
      const readyP = ensureModel3dLoaded(canvas, url);
      const applyPose = () => {
        if (m3dViewer) m3dViewer.setTimelinePose(relTime, dur, motion);
      };
      if (opts && opts.exact) {
        return readyP.then(applyPose);
      }
      applyPose();
      readyP.then(applyPose);
      return Promise.resolve();
    }

    let lastTime = 0;
    function applyTime(time, opts) {
      const t = Math.max(0, Math.min(totalDuration, Number(time) || 0));
      lastTime = t;
      if (typeof window.__hfRenderFrame === "function") {
        window.__hfRenderFrame(t, totalDuration, {clamp01, easeOutCubic, easeOutQuart, stage});
      }
      return Promise.all([syncOptionalVideo(t, opts), syncOptionalModel3d(t, opts)]).then(() => undefined);
    }

    const timeline = {
      seek(t, opts) { return applyTime(t, opts); },
      pause() {
        const video = stage.querySelector("video.hf-video");
        if (video && !video.paused) video.pause();
      },
      duration() { return totalDuration; },
      time() { return lastTime; },
    };
    window.__timelines = window.__timelines || {};
    window.__timelines[compId] = timeline;
    window.renderHyperframe = (t, opts) => applyTime(t, opts);

    window.addEventListener("message", (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "hf:config") {
        if (typeof msg.authoring === "boolean") stage.dataset.authoring = msg.authoring ? "true" : "false";
        if (typeof msg.hasVideo === "boolean") stage.dataset.hasVideo = msg.hasVideo ? "true" : "false";
        if (typeof msg.hasModel3d === "boolean") stage.dataset.hasModel3d = msg.hasModel3d ? "true" : "false";
        const wrap = stage.querySelector(".hf-video-wrap");
        const video = stage.querySelector("video.hf-video");
        if (wrap && msg.rect) {
          wrap.style.left = msg.rect.x + "%";
          wrap.style.top = msg.rect.y + "%";
          wrap.style.width = msg.rect.w + "%";
          wrap.style.height = msg.rect.h + "%";
          wrap.dataset.full = (Number(msg.rect.w) >= 90 && Number(msg.rect.h) >= 90) ? "true" : "false";
          wrap.style.borderRadius = (msg.rect.radius ?? 0) + "px";
          if (video) {
            video.style.objectFit = msg.rect.fit || "cover";
            video.style.borderRadius = (msg.rect.radius ?? 0) + "px";
          }
        }
        if (wrap && msg.window) {
          wrap.dataset.start = String(msg.window.start ?? 0);
          const end = msg.window.end != null ? Number(msg.window.end) : totalDuration;
          wrap.dataset.duration = String(Math.max(0.1, end - Number(msg.window.start ?? 0)));
          wrap.dataset.trim = String(msg.window.trim_start ?? 0);
        }
        if (video && typeof msg.videoUrl === "string") {
          if (msg.videoUrl) {
            if (video.getAttribute("src") !== msg.videoUrl) video.setAttribute("src", msg.videoUrl);
          } else {
            video.removeAttribute("src");
            video.load();
          }
        }
        const mWrap = stage.querySelector(".hf-model3d-wrap");
        const mCanvas = stage.querySelector("canvas.hf-model3d-canvas");
        if (mWrap && msg.model3dRect) {
          mWrap.style.left = msg.model3dRect.x + "%";
          mWrap.style.top = msg.model3dRect.y + "%";
          mWrap.style.width = msg.model3dRect.w + "%";
          mWrap.style.height = msg.model3dRect.h + "%";
          mWrap.dataset.full = (Number(msg.model3dRect.w) >= 90 && Number(msg.model3dRect.h) >= 90) ? "true" : "false";
          mWrap.style.borderRadius = (msg.model3dRect.radius ?? 0) + "px";
          if (mCanvas) mCanvas.style.borderRadius = (msg.model3dRect.radius ?? 0) + "px";
        }
        if (mWrap && msg.model3dWindow) {
          mWrap.dataset.start = String(msg.model3dWindow.start ?? 0);
          const mEnd = msg.model3dWindow.end != null ? Number(msg.model3dWindow.end) : totalDuration;
          mWrap.dataset.duration = String(Math.max(0.1, mEnd - Number(msg.model3dWindow.start ?? 0)));
        }
        if (mWrap && msg.model3dMotion) {
          mWrap.dataset.motion = JSON.stringify(msg.model3dMotion);
          mWrap.dataset.transparent = msg.model3dMotion.transparent_bg === false ? "false" : "true";
        }
        if (mCanvas && typeof msg.model3dUrl === "string") {
          mCanvas.dataset.src = msg.model3dUrl;
        }
        applyTime(lastTime, {playing: false});
      } else if (msg.type === "hf:seek") {
        applyTime(msg.time, {playing: Boolean(msg.playing), exact: Boolean(msg.exact)});
      } else if (msg.type === "hf:pause") {
        timeline.pause();
      }
    });

    applyTime(0, {playing: false});
  })();
"""


def _render_split_chart_video(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#38bdf8")
    bg = _safe_color(params.get("bg"), "#0c131d")
    eyebrow = _esc(params.get("eyebrow") or "KEY METRIC")
    title = _esc(params.get("title") or "Signal momentum")
    subtitle = _esc(params.get("subtitle") or "")
    metric_value = _esc(params.get("metric_value") or "+64%")
    metric_label = _esc(params.get("metric_label") or "vs baseline")
    raw_bars = [s.strip() for s in str(params.get("bars") or "28,46,62,84,94").split(",") if s.strip()]
    bars: list[float] = []
    for item in raw_bars[:8]:
        try:
            bars.append(max(5.0, min(100.0, float(item))))
        except ValueError:
            pass
    if not bars:
        bars = [28.0, 46.0, 62.0, 84.0, 94.0]
    raw_labels = [s.strip() for s in str(params.get("bar_labels") or "").split(",")]
    labels = [(raw_labels[i] if i < len(raw_labels) and raw_labels[i] else f"P{i + 1}") for i in range(len(bars))]
    bars_html = "\n".join(
        f'''<div class="bar-col">
              <div class="bar-val" data-bar-val="{i}">{int(round(val))}</div>
              <div class="bar-track"><div class="bar-fill" data-bar="{i}" data-target="{val}"></div></div>
              <div class="bar-lbl">{_esc(lbl)}</div>
            </div>'''
        for i, (val, lbl) in enumerate(zip(bars, labels))
    )
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{
    --hf-bg: {bg};
    --hf-accent: {accent};
    background: radial-gradient(circle at 18% 18%, rgba(56,189,248,0.16), transparent 55%),
                linear-gradient(145deg, {bg} 0%, #070b12 100%);
  }}
  .grid-bg {{
    position: absolute; inset: 0; opacity: 0.14;
    background-image: linear-gradient(rgba(255,255,255,0.16) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(255,255,255,0.16) 1px, transparent 1px);
    background-size: 48px 48px;
  }}
  .panel {{
    position: absolute; left: 4.5%; top: 10%; bottom: 36%; width: 42%;
    display: flex; flex-direction: column; justify-content: space-between;
    gap: clamp(6px, 1.4vh, 14px);
    padding: clamp(12px, 2.8%, 28px) clamp(12px, 2.6%, 26px); border-radius: 20px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(255,255,255,0.11);
    backdrop-filter: blur(12px);
    overflow: hidden;
    z-index: 2;
  }}
  /* Graceful layout expansion when video is hidden at runtime/export (re-splits if a 3D object is active) */
  #stage[data-has-video="false"][data-authoring="false"] .panel {{
    width: 91%;
  }}
  #stage[data-has-model3d="true"] .panel {{
    width: 42%;
  }}
  .head {{ display: flex; flex-direction: column; gap: 10px; }}
  .title {{ font-size: clamp(22px, 3.1vw, 44px); font-weight: 800; line-height: 1.08; letter-spacing: -0.02em; }}
  .subtitle {{ font-size: clamp(13px, 1.35vw, 19px); color: rgba(226,232,240,0.74); }}
  .kpi {{
    display: inline-flex; align-items: baseline; gap: 12px; margin-top: 6px;
    padding: 8px 14px; border-radius: 12px; background: rgba(255,255,255,0.06);
    width: fit-content; border: 1px solid rgba(255,255,255,0.1);
  }}
  .kpi strong {{ font-size: clamp(22px, 2.8vw, 38px); color: var(--hf-accent); font-variant-numeric: tabular-nums; }}
  .kpi span {{ font-size: clamp(12px, 1.15vw, 15px); color: rgba(226,232,240,0.75); }}
  .bars {{
    display: grid; grid-template-columns: repeat({len(bars)}, 1fr);
    gap: 14px; align-items: end; height: 46%; padding-top: 16px;
  }}
  .bar-col {{ display: flex; flex-direction: column; align-items: center; height: 100%; gap: 8px; }}
  .bar-val {{ font-size: clamp(11px, 1.1vw, 15px); font-weight: 700; color: #e2e8f0; font-variant-numeric: tabular-nums; }}
  .bar-track {{
    flex: 1; width: 100%; border-radius: 10px; background: rgba(255,255,255,0.07);
    display: flex; align-items: flex-end; overflow: hidden; padding: 3px;
  }}
  .bar-fill {{
    width: 100%; height: 0%; border-radius: 7px;
    background: linear-gradient(180deg, var(--hf-accent) 0%, rgba(56,189,248,0.45) 100%);
  }}
  .bar-lbl {{ font-size: clamp(11px, 1.05vw, 14px); color: rgba(203,213,225,0.76); }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="false" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    <div class="grid-bg"></div>
    <section class="panel" id="panel">
      <div class="head" id="head">
        <span class="hf-eyebrow">{eyebrow}</span>
        <h1 class="title">{title}</h1>
        <p class="subtitle">{subtitle}</p>
        <div class="kpi" id="kpi"><strong>{metric_value}</strong><span>{metric_label}</span></div>
      </div>
      <div class="bars">{bars_html}</div>
    </section>
    {video_html}
    {model3d_html}
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const head = document.getElementById("head");
    const kpi = document.getElementById("kpi");
    const pHead = api.easeOutCubic(t / 0.65);
    head.style.opacity = String(pHead);
    head.style.transform = "translateY(" + ((1 - pHead) * 18).toFixed(2) + "px)";
    const pKpi = api.easeOutCubic((t - 0.25) / 0.55);
    kpi.style.opacity = String(pKpi);
    kpi.style.transform = "scale(" + (0.94 + 0.06 * pKpi).toFixed(3) + ")";
    const fills = document.querySelectorAll(".bar-fill");
    fills.forEach((el, idx) => {{
      const target = Number(el.dataset.target) || 50;
      const p = api.easeOutQuart((t - 0.25 - idx * 0.11) / 0.85);
      el.style.height = (target * p).toFixed(2) + "%";
      const valEl = document.querySelector('[data-bar-val="' + idx + '"]');
      if (valEl) valEl.textContent = String(Math.round(target * p));
    }});
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


def _render_full_video_title(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#f59e0b")
    bg = _safe_color(params.get("bg"), "#111015")
    eyebrow = _esc(params.get("eyebrow") or "CHAPTER 01")
    title = _esc(params.get("title") or "Opening Sequence")
    subtitle = _esc(params.get("subtitle") or "")
    tag = _esc(params.get("tag") or "FEATURED")
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{
    --hf-bg: {bg};
    --hf-accent: {accent};
    background: radial-gradient(circle at 75% 25%, rgba(245,158,11,0.22), transparent 50%),
                radial-gradient(circle at 20% 80%, rgba(56,189,248,0.14), transparent 55%),
                linear-gradient(135deg, {bg} 0%, #09090d 100%);
  }}
  .hf-video-wrap {{ z-index: 1; border: none; box-shadow: none; }}
  .scrim {{
    position: absolute; inset: 0; z-index: 2; pointer-events: none;
    background: linear-gradient(180deg, rgba(8,10,16,0.22) 0%, rgba(8,10,16,0.38) 55%, rgba(8,10,16,0.86) 100%);
  }}
  .card {{
    position: absolute; left: 6%; right: 6%; bottom: 32%; z-index: 5;
    display: flex; flex-direction: column; gap: 12px;
  }}
  .rule {{ height: 3px; width: 0px; background: var(--hf-accent); border-radius: 99px; }}
  .title {{ font-size: clamp(28px, 4.8vw, 68px); font-weight: 800; line-height: 1.04; letter-spacing: -0.025em; max-width: 86%; text-shadow: 0 8px 32px rgba(0,0,0,0.45); }}
  .sub {{ font-size: clamp(14px, 1.6vw, 23px); color: rgba(241,245,249,0.84); max-width: 72%; }}
  .pill {{
    position: absolute; top: 10%; left: 6%; z-index: 5;
    font-size: clamp(11px, 1.05vw, 14px); font-weight: 700; letter-spacing: 0.14em;
    padding: 6px 14px; border-radius: 999px;
    background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(255,255,255,0.18);
    color: #f8fafc;
  }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="false" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    {video_html}
    {model3d_html}
    <div class="scrim"></div>
    <div class="pill" id="pill">{tag}</div>
    <div class="card" id="card">
      <span class="hf-eyebrow">{eyebrow}</span>
      <div class="rule" id="rule"></div>
      <h1 class="title">{title}</h1>
      <p class="sub">{subtitle}</p>
    </div>
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const p1 = api.easeOutCubic(t / 0.7);
    const p2 = api.easeOutQuart((t - 0.12) / 0.8);
    const card = document.getElementById("card");
    const rule = document.getElementById("rule");
    const pill = document.getElementById("pill");
    card.style.opacity = String(p1);
    card.style.transform = "translateY(" + ((1 - p1) * 28).toFixed(2) + "px)";
    rule.style.width = (p2 * 110).toFixed(1) + "px";
    pill.style.opacity = String(api.easeOutCubic((t - 0.2) / 0.5));
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


def _render_route_map(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#34d399")
    bg = _safe_color(params.get("bg"), "#0b1417")
    eyebrow = _esc(params.get("eyebrow") or "ROUTE TRACE")
    title = _esc(params.get("title") or "Northern Crossing")
    p_a = _esc(params.get("point_a") or "Start")
    p_b = _esc(params.get("point_b") or "Midpoint")
    p_c = _esc(params.get("point_c") or "Destination")
    distance = _esc(params.get("distance") or "42.8 km")
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{
    --hf-bg: {bg};
    --hf-accent: {accent};
    background: radial-gradient(circle at 50% 45%, rgba(52,211,153,0.12), transparent 62%), {bg};
  }}
  .map-svg {{ position: absolute; inset: 0; width: 100%; height: 100%; z-index: 1; }}
  .hud {{
    position: absolute; left: 5%; top: 10%; z-index: 3;
    display: flex; flex-direction: column; gap: 6px;
    padding: 14px 18px; border-radius: 14px;
    background: rgba(11, 20, 23, 0.78); border: 1px solid rgba(255,255,255,0.12);
  }}
  .hud h1 {{ font-size: clamp(20px, 2.5vw, 34px); font-weight: 800; }}
  .hud .dist {{ font-size: clamp(12px, 1.15vw, 15px); color: rgba(209,250,229,0.82); font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="false" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    <svg class="map-svg" viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid slice">
      <defs>
        <pattern id="topo" width="80" height="80" patternUnits="userSpaceOnUse">
          <path d="M 80 0 L 0 0 0 80" fill="none" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>
        </pattern>
      </defs>
      <rect width="1280" height="720" fill="url(#topo)"/>
      <path d="M 160 445 C 320 400, 410 250, 620 290 S 920 220, 1080 165" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="6" stroke-dasharray="10 10"/>
      <path id="route-line" d="M 160 445 C 320 400, 410 250, 620 290 S 920 220, 1080 165" fill="none" stroke="{accent}" stroke-width="7" stroke-linecap="round" stroke-dasharray="1200" stroke-dashoffset="1200"/>
      <g id="wp-0" opacity="0"><circle cx="160" cy="445" r="11" fill="{accent}"/><circle cx="160" cy="445" r="22" fill="none" stroke="{accent}" stroke-opacity="0.45" stroke-width="2"/><text x="160" y="484" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">{p_a}</text></g>
      <g id="wp-1" opacity="0"><circle cx="620" cy="290" r="11" fill="{accent}"/><circle cx="620" cy="290" r="22" fill="none" stroke="{accent}" stroke-opacity="0.45" stroke-width="2"/><text x="620" y="254" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">{p_b}</text></g>
      <g id="wp-2" opacity="0"><circle cx="1080" cy="165" r="13" fill="#fff" stroke="{accent}" stroke-width="5"/><text x="1080" y="128" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">{p_c}</text></g>
    </svg>
    <div class="hud" id="hud">
      <span class="hf-eyebrow">{eyebrow}</span>
      <h1>{title}</h1>
      <span class="dist">{distance}</span>
    </div>
    {video_html}
    {model3d_html}
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const line = document.getElementById("route-line");
    const len = line.getTotalLength ? line.getTotalLength() : 1200;
    line.setAttribute("stroke-dasharray", String(len));
    const drawP = api.easeOutCubic((t - 0.15) / Math.max(0.8, dur * 0.62));
    line.setAttribute("stroke-dashoffset", String(len * (1 - drawP)));
    document.getElementById("wp-0").setAttribute("opacity", String(api.easeOutCubic(t / 0.35)));
    document.getElementById("wp-1").setAttribute("opacity", String(api.easeOutCubic((drawP - 0.42) / 0.2)));
    document.getElementById("wp-2").setAttribute("opacity", String(api.easeOutCubic((drawP - 0.85) / 0.15)));
    const hud = document.getElementById("hud");
    const hP = api.easeOutCubic(t / 0.45);
    hud.style.opacity = String(hP);
    hud.style.transform = "translateY(" + ((1 - hP) * -14).toFixed(1) + "px)";
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


def _render_callout_lower_third(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#f59e0b")
    eyebrow = _esc(params.get("eyebrow") or "DETAIL CALLOUT")
    title = _esc(params.get("title") or "Subject highlight")
    subtitle = _esc(params.get("subtitle") or "")
    pin_x = _clamp(params.get("pin_x"), 10.0, 90.0, 62.0)
    pin_y = _clamp(params.get("pin_y"), 10.0, 64.0, 34.0)
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{ --hf-accent: {accent}; background: transparent; }}
  .pin {{
    position: absolute; left: {pin_x}%; top: {pin_y}%;
    transform: translate(-50%, -50%);
    z-index: 3; display: flex; align-items: center; gap: 10px;
  }}
  .pin-dot {{
    width: 18px; height: 18px; border-radius: 50%;
    background: var(--hf-accent); border: 3px solid #fff;
    box-shadow: 0 0 0 8px rgba(245,158,11,0.28);
  }}
  .pin-tag {{
    padding: 6px 12px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.82); border: 1px solid rgba(255,255,255,0.22);
    font-size: clamp(12px, 1.2vw, 16px); font-weight: 700; white-space: nowrap;
  }}
  .lower-third {{
    position: absolute; left: 5%; bottom: 32%; z-index: 5;
    display: flex; align-items: stretch; gap: 14px;
    padding: 14px 20px; border-radius: 14px;
    background: rgba(10, 14, 22, 0.82);
    border: 1px solid rgba(255,255,255,0.16);
    backdrop-filter: blur(10px);
    max-width: 56%;
  }}
  .lt-bar {{ width: 4px; border-radius: 99px; background: var(--hf-accent); }}
  .lt-body {{ display: flex; flex-direction: column; gap: 4px; }}
  .lt-title {{ font-size: clamp(18px, 2.2vw, 30px); font-weight: 800; line-height: 1.1; }}
  .lt-sub {{ font-size: clamp(12px, 1.2vw, 16px); color: rgba(226,232,240,0.82); }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="true" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    <div class="pin" id="pin">
      <span class="pin-dot"></span>
      <span class="pin-tag">{title}</span>
    </div>
    <div class="lower-third" id="lt">
      <div class="lt-bar"></div>
      <div class="lt-body">
        <span class="hf-eyebrow">{eyebrow}</span>
        <strong class="lt-title">{title}</strong>
        <span class="lt-sub">{subtitle}</span>
      </div>
    </div>
    {video_html}
    {model3d_html}
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const fadeOut = dur > 1.0 ? (1 - api.clamp01((t - (dur - 0.35)) / 0.35)) : 1;
    const pPin = api.easeOutCubic((t - 0.15) / 0.45) * fadeOut;
    const pin = document.getElementById("pin");
    pin.style.opacity = String(pPin);
    pin.style.transform = "translate(-50%, -50%) scale(" + (0.85 + 0.15 * pPin).toFixed(3) + ")";
    const pLt = api.easeOutQuart(t / 0.55) * fadeOut;
    const lt = document.getElementById("lt");
    lt.style.opacity = String(pLt);
    lt.style.transform = "translateX(" + ((1 - pLt) * -28).toFixed(1) + "px)";
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


def _render_kinetic_quote(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#a78bfa")
    bg = _safe_color(params.get("bg"), "#110f1a")
    eyebrow = _esc(params.get("eyebrow") or "EXCERPT")
    quote_text = str(params.get("quote") or params.get("title") or "A resonant moment.").strip()
    attribution = _esc(params.get("attribution") or "")
    words = quote_text.split()
    words_html = " ".join(f'<span class="q-word" data-w="{i}">{_esc(word)}</span>' for i, word in enumerate(words))
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{
    --hf-bg: {bg};
    --hf-accent: {accent};
    background: radial-gradient(circle at 25% 25%, rgba(167,139,250,0.18), transparent 55%),
                linear-gradient(160deg, {bg} 0%, #09080f 100%);
  }}
  .wrap {{
    position: absolute; top: 10%; left: 8%; right: 8%; bottom: 32%; z-index: 2;
    display: flex; flex-direction: column; justify-content: center; gap: 22px;
    max-width: 56%;
  }}
  #stage[data-has-video="false"][data-authoring="false"] .wrap {{ max-width: 82%; }}
  #stage[data-has-model3d="true"] .wrap {{ max-width: 56%; }}
  .mark {{ font-size: clamp(44px, 6vw, 88px); line-height: 0.6; color: var(--hf-accent); font-family: Georgia, serif; opacity: 0.7; }}
  .quote {{ font-size: clamp(24px, 3.6vw, 52px); font-weight: 700; line-height: 1.24; letter-spacing: -0.015em; }}
  .q-word {{ display: inline-block; opacity: 0; transform: translateY(14px); }}
  .attr {{ font-size: clamp(13px, 1.35vw, 19px); color: rgba(226,232,240,0.75); letter-spacing: 0.04em; }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="false" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    <div class="wrap">
      <span class="hf-eyebrow">{eyebrow}</span>
      <div class="mark">“</div>
      <blockquote class="quote">{words_html}</blockquote>
      <div class="attr" id="attr">— {attribution}</div>
    </div>
    {video_html}
    {model3d_html}
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const words = document.querySelectorAll(".q-word");
    const span = Math.max(0.6, dur * 0.62);
    const step = span / Math.max(1, words.length);
    words.forEach((el, idx) => {{
      const p = api.easeOutCubic((t - idx * step) / 0.32);
      el.style.opacity = String(p);
      el.style.transform = "translateY(" + ((1 - p) * 14).toFixed(2) + "px)";
    }});
    const attr = document.getElementById("attr");
    attr.style.opacity = String(api.easeOutCubic((t - span * 0.7) / 0.45));
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


def _render_timeline_strip(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#60a5fa")
    bg = _safe_color(params.get("bg"), "#0d1320")
    eyebrow = _esc(params.get("eyebrow") or "TIMELINE")
    title = _esc(params.get("title") or "How the sequence unfolded")
    raw_steps = [item.strip() for item in str(params.get("steps") or "").split(",") if item.strip()]
    milestones = []
    for item in raw_steps[:6]:
        if "|" in item:
            year, label = item.split("|", 1)
            milestones.append((year.strip(), label.strip()))
        else:
            milestones.append((f"0{len(milestones) + 1}", item))
    if not milestones:
        milestones = [("01", "Setup"), ("02", "Turning point"), ("03", "Resolution")]
    nodes_html = "\n".join(
        f'''<div class="ms" data-ms="{i}">
              <div class="ms-dot"></div>
              <strong class="ms-year">{_esc(yr)}</strong>
              <span class="ms-lbl">{_esc(lbl)}</span>
            </div>'''
        for i, (yr, lbl) in enumerate(milestones)
    )
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{
    --hf-bg: {bg};
    --hf-accent: {accent};
    background: radial-gradient(circle at 80% 20%, rgba(96,165,250,0.16), transparent 52%), {bg};
  }}
  .top {{ position: absolute; left: 6%; top: 10%; max-width: 45%; z-index: 2; display: flex; flex-direction: column; gap: 8px; }}
  #stage[data-has-video="false"][data-authoring="false"] .top {{ max-width: 86%; }}
  #stage[data-has-model3d="true"] .top {{ max-width: 45%; }}
  .top h1 {{ font-size: clamp(20px, 2.9vw, 42px); font-weight: 800; line-height: 1.08; }}
  .strip {{
    position: absolute; left: 6%; right: 6%; bottom: 32%; z-index: 2;
    padding-top: 26px;
  }}
  .rail {{ position: absolute; left: 0; right: 0; top: 34px; height: 4px; background: rgba(255,255,255,0.14); border-radius: 99px; overflow: hidden; }}
  .rail-fill {{ height: 100%; width: 0%; background: var(--hf-accent); }}
  .nodes {{ display: grid; grid-template-columns: repeat({len(milestones)}, 1fr); gap: 16px; position: relative; }}
  .ms {{ display: flex; flex-direction: column; gap: 8px; opacity: 0.35; }}
  .ms-dot {{ width: 18px; height: 18px; border-radius: 50%; background: #1e293b; border: 3px solid var(--hf-accent); }}
  .ms-year {{ font-size: clamp(16px, 2vw, 26px); font-weight: 800; color: var(--hf-accent); font-variant-numeric: tabular-nums; }}
  .ms-lbl {{ font-size: clamp(12px, 1.2vw, 17px); color: #e2e8f0; }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="false" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    <div class="top" id="top">
      <span class="hf-eyebrow">{eyebrow}</span>
      <h1>{title}</h1>
    </div>
    <div class="strip">
      <div class="rail"><div class="rail-fill" id="rail-fill"></div></div>
      <div class="nodes">{nodes_html}</div>
    </div>
    {video_html}
    {model3d_html}
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const p = api.easeOutCubic(t / Math.max(0.8, dur * 0.78));
    document.getElementById("rail-fill").style.width = (p * 100).toFixed(2) + "%";
    const items = document.querySelectorAll(".ms");
    items.forEach((el, idx) => {{
      const threshold = idx / Math.max(1, items.length - 1) * 0.85;
      const lit = api.easeOutCubic((p - threshold) / 0.18);
      el.style.opacity = String(0.32 + 0.68 * lit);
      el.style.transform = "translateY(" + ((1 - lit) * 8).toFixed(1) + "px)";
    }});
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


def _render_3d_artifact_showcase(comp_id: str, duration: float, params: dict[str, Any], video: dict[str, Any] | None, *, video_url: str, has_video: bool, authoring: bool, model3d: dict[str, Any] | None = None, model3d_url: str = "", has_model3d: bool = False) -> str:
    accent = _safe_color(params.get("accent"), "#38bdf8")
    bg = _safe_color(params.get("bg"), "#0a111c")
    eyebrow = _esc(params.get("eyebrow") or "3D ARTIFACT")
    title = _esc(params.get("title") or "Recovered field specimen")
    subtitle = _esc(params.get("subtitle") or "")
    specs = [
        _esc(params.get("spec_1") or ""),
        _esc(params.get("spec_2") or ""),
        _esc(params.get("spec_3") or ""),
    ]
    specs_html = "".join(
        f'<span class="spec-chip" data-spec="{i}">{s}</span>' for i, s in enumerate(specs) if s
    )
    video_html, _ = _video_slot_markup(video, video_url=video_url, duration=duration)
    model3d_html, _ = _model3d_slot_markup(model3d, model3d_url=model3d_url, duration=duration, always_emit=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
{_COMMON_STYLE}
  #stage {{
    --hf-bg: {bg};
    --hf-accent: {accent};
    background: radial-gradient(circle at 72% 40%, rgba(56,189,248,0.18), transparent 48%),
                linear-gradient(145deg, {bg} 0%, #05080f 100%);
  }}
  .pedestal-glow {{
    position: absolute; right: 12%; top: 44%; width: 34%; height: 22%;
    border-radius: 50%;
    background: radial-gradient(ellipse at center, rgba(56,189,248,0.22) 0%, transparent 70%);
    filter: blur(18px); pointer-events: none; z-index: 1;
  }}
  .exhibit-card {{
    position: absolute; left: 5%; top: 12%; bottom: 36%; width: 41%;
    display: flex; flex-direction: column; justify-content: center; gap: 14px;
    padding: clamp(14px, 2.8%, 30px); border-radius: 20px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(255,255,255,0.12);
    backdrop-filter: blur(12px);
    z-index: 2;
  }}
  #stage[data-has-video="false"][data-authoring="false"] .exhibit-card {{
    width: 90%;
  }}
  #stage[data-has-model3d="true"] .exhibit-card {{
    width: 41%;
  }}
  .exhibit-title {{ font-size: clamp(24px, 3.4vw, 48px); font-weight: 800; line-height: 1.06; letter-spacing: -0.02em; }}
  .exhibit-sub {{ font-size: clamp(13px, 1.35vw, 19px); color: rgba(226,232,240,0.78); line-height: 1.35; }}
  .spec-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }}
  .spec-chip {{
    font-size: clamp(11px, 1.05vw, 14px); font-weight: 600;
    padding: 5px 12px; border-radius: 999px;
    background: rgba(56,189,248,0.14); border: 1px solid rgba(56,189,248,0.34);
    color: #e0f2fe; opacity: 0;
  }}
</style>
</head>
<body>
  <div id="stage" data-composition-id="{_esc(comp_id)}" data-duration="{duration:.3f}" data-alpha="false" data-has-video="{'true' if has_video else 'false'}" data-authoring="{'true' if authoring else 'false'}"{' data-has-model3d="true"' if has_model3d else ''}>
    <div class="pedestal-glow"></div>
    <section class="exhibit-card" id="exhibit">
      <span class="hf-eyebrow">{eyebrow}</span>
      <h1 class="exhibit-title">{title}</h1>
      <p class="exhibit-sub">{subtitle}</p>
      <div class="spec-row">{specs_html}</div>
    </section>
    {video_html}
    {model3d_html}
  </div>
<script src="/page-common/glb_viewer.js"></script>
<script>
  window.__hfRenderFrame = function(t, dur, api) {{
    const card = document.getElementById("exhibit");
    const p = api.easeOutCubic(t / 0.6);
    card.style.opacity = String(p);
    card.style.transform = "translateY(" + ((1 - p) * 20).toFixed(2) + "px)";
    document.querySelectorAll(".spec-chip").forEach((el, idx) => {{
      const sp = api.easeOutQuart((t - 0.25 - idx * 0.12) / 0.45);
      el.style.opacity = String(sp);
      el.style.transform = "translateY(" + ((1 - sp) * 10).toFixed(2) + "px)";
    }});
  }};
{_COMMON_RUNTIME_SCRIPT}
</script>
</body>
</html>"""


_TEMPLATE_RENDERERS = {
    "split_chart_video": _render_split_chart_video,
    "full_video_title": _render_full_video_title,
    "route_map": _render_route_map,
    "callout_lower_third": _render_callout_lower_third,
    "kinetic_quote": _render_kinetic_quote,
    "timeline_strip": _render_timeline_strip,
    "3d_artifact_showcase": _render_3d_artifact_showcase,
}


def render_hyperframe_template(
    template_id: str,
    *,
    comp_id: str,
    duration: float,
    params: dict[str, Any] | None = None,
    video: dict[str, Any] | None = None,
    video_url: str = "",
    has_video: bool = False,
    model3d: dict[str, Any] | None = None,
    model3d_url: str = "",
    has_model3d: bool = False,
    authoring: bool = False,
) -> str:
    """Render one of the built-in offline deterministic HyperFrame templates."""
    key = template_id if template_id in _TEMPLATE_RENDERERS else DEFAULT_MOTION_TEMPLATE
    tpl = HYPERFRAME_TEMPLATES[key]
    merged = {**tpl["default_params"], **(params or {})}
    return _TEMPLATE_RENDERERS[key](
        comp_id,
        max(0.2, float(duration or 4.0)),
        merged,
        video,
        video_url=video_url if has_video else "",
        has_video=bool(has_video and video_url),
        model3d=model3d,
        model3d_url=model3d_url if has_model3d else "",
        has_model3d=bool(has_model3d and model3d_url),
        authoring=bool(authoring),
    )


def inject_runtime_video_state(
    html_source: str,
    *,
    duration: float,
    has_video: bool,
    video_url: str = "",
    video: dict[str, Any] | None = None,
    has_model3d: bool = False,
    model3d_url: str = "",
    model3d: dict[str, Any] | None = None,
    authoring: bool = False,
) -> str:
    """Patch runtime flags (data-has-video, data-has-model3d, data-authoring, media URLs) onto a saved HyperFrame HTML."""
    out = str(html_source)
    # Match the host <iframe> color-scheme: light so Chromium keeps alpha HyperFrames transparent even in dark mode.
    if "color-scheme:" not in out:
        out = re.sub(
            r"(<head[^>]*>)",
            r'\1<meta name="color-scheme" content="light"><style>:root,html,body{color-scheme:light;background:transparent!important;}</style>',
            out,
            count=1,
            flags=re.IGNORECASE,
        )
    # Let the export host decode the clip once, including for previously saved templates.
    if "function syncOptionalVideo(" in out and "opts.externalVideo" not in out:
        out = out.replace(
            "const exact = Boolean(opts && opts.exact);",
            "if (opts && opts.externalVideo) return Promise.resolve();\n      const exact = Boolean(opts && opts.exact);",
            1,
        )
    has_val = "true" if (has_video and video_url) else "false"
    has_m3d_val = "true" if (has_model3d and model3d_url) else "false"
    auth_val = "true" if authoring else "false"
    dur_val = f"{max(0.2, float(duration or 4.0)):.3f}"

    def _patch_stage_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        if 'data-has-video="' in tag:
            tag = re.sub(r'data-has-video="(?:true|false)"', f'data-has-video="{has_val}"', tag, count=1)
        else:
            tag = tag[:-1] + f' data-has-video="{has_val}">'
        if 'data-has-model3d="' in tag:
            if has_m3d_val == "true":
                tag = re.sub(r'data-has-model3d="(?:true|false)"', 'data-has-model3d="true"', tag, count=1)
            else:
                tag = re.sub(r'\s*data-has-model3d="(?:true|false)"', "", tag, count=1)
        elif has_m3d_val == "true":
            tag = tag[:-1] + ' data-has-model3d="true">'
        if 'data-authoring="' in tag:
            tag = re.sub(r'data-authoring="(?:true|false)"', f'data-authoring="{auth_val}"', tag, count=1)
        else:
            tag = tag[:-1] + f' data-authoring="{auth_val}">'
        if 'data-duration="' in tag:
            tag = re.sub(r'data-duration="[0-9.]+"', f'data-duration="{dur_val}"', tag, count=1)
        return tag

    # Patch ONLY the opening #stage / data-composition-id tag so CSS selectors inside <style> are never mutated.
    out = re.sub(r'<div\b[^>]*\b(?:id="stage"|data-composition-id="[^"]+")[^>]*>', _patch_stage_tag, out, count=1)
    if has_video and video_url:
        escaped_url = _esc(video_url)
        if 'class="hf-video"' in out:
            if re.search(r'<video[^>]*class="hf-video"[^>]*\bsrc="[^"]*"', out):
                out = re.sub(
                    r'(<video[^>]*class="hf-video"[^>]*\bsrc=")[^"]*(")',
                    rf"\g<1>{escaped_url}\2",
                    out,
                    count=1,
                )
            else:
                out = re.sub(
                    r'(<video[^>]*class="hf-video")',
                    rf'\1 src="{escaped_url}"',
                    out,
                    count=1,
                )
    else:
        out = re.sub(r'(<video[^>]*class="hf-video"[^>]*)\s+src="[^"]*"', r"\1", out)
    if isinstance(video, dict) and isinstance(video.get("rect"), dict) and "hf-video-wrap" in out:
        rect = normalize_video_rect(video.get("rect"))
        win = normalize_video_window(video.get("window"), shot_duration=duration)
        v_start = float(win["start"])
        v_end = float(win["end"]) if win.get("end") is not None else float(duration)
        v_dur = max(0.1, round(v_end - v_start, 3))
        v_trim = float(win.get("trim_start") or 0.0)
        new_style = (
            f"left:{rect['x']}%;top:{rect['y']}%;width:{rect['w']}%;height:{rect['h']}%;"
            f"border-radius:{rect['radius']}px;object-fit:{rect['fit']};"
        )
        is_full = "true" if (rect["w"] >= 90.0 and rect["h"] >= 90.0) else "false"
        out = re.sub(
            r'(<div class="hf-video-wrap"[^>]*style=")[^"]*(")',
            rf"\g<1>{new_style}\2",
            out,
            count=1,
        )
        if 'data-full="' in out:
            out = re.sub(r'(<div class="hf-video-wrap"[^>]*data-full=")(?:true|false)(")', rf"\g<1>{is_full}\2", out, count=1)
        else:
            out = re.sub(r'(<div class="hf-video-wrap")', rf'\1 data-full="{is_full}"', out, count=1)
        out = re.sub(r'(<div class="hf-video-wrap"[^>]*data-start=")[^"]*(")', rf"\g<1>{v_start}\2", out, count=1)
        out = re.sub(r'(<div class="hf-video-wrap"[^>]*data-duration=")[^"]*(")', rf"\g<1>{v_dur}\2", out, count=1)
        out = re.sub(r'(<div class="hf-video-wrap"[^>]*data-trim=")[^"]*(")', rf"\g<1>{v_trim}\2", out, count=1)

    # Patch or inject 3D object slot state on custom HyperFrame HTML.
    if (has_model3d and model3d_url) or (isinstance(model3d, dict) and model3d.get("enabled")):
        if "/page-common/glb_viewer.js" not in out and "glb_viewer.js" not in out:
            out = re.sub(
                r"(</head>)",
                r'<script src="/page-common/glb_viewer.js"></script>\1',
                out,
                count=1,
                flags=re.IGNORECASE,
            )
    if "hf-model3d-wrap" in out:
        if has_model3d and model3d_url:
            escaped_m3d = _esc(model3d_url)
            if re.search(r'<canvas[^>]*class="hf-model3d-canvas"[^>]*\bdata-src="[^"]*"', out):
                out = re.sub(
                    r'(<canvas[^>]*class="hf-model3d-canvas"[^>]*\bdata-src=")[^"]*(")',
                    rf"\g<1>{escaped_m3d}\2",
                    out,
                    count=1,
                )
            else:
                out = re.sub(
                    r'(<canvas[^>]*class="hf-model3d-canvas")',
                    rf'\1 data-src="{escaped_m3d}"',
                    out,
                    count=1,
                )
        else:
            out = re.sub(r'(<canvas[^>]*class="hf-model3d-canvas"[^>]*)\s+data-src="[^"]*"', r"\1", out)
        if isinstance(model3d, dict):
            m_rect = normalize_video_rect(model3d.get("rect"))
            m_win = normalize_video_window(model3d.get("window"), shot_duration=duration)
            m_motion = normalize_model3d_motion(model3d.get("motion"))
            m_start = float(m_win["start"])
            m_end = float(m_win["end"]) if m_win.get("end") is not None else float(duration)
            m_dur = max(0.1, round(m_end - m_start, 3))
            m_style = (
                f"left:{m_rect['x']}%;top:{m_rect['y']}%;width:{m_rect['w']}%;height:{m_rect['h']}%;"
                f"border-radius:{m_rect['radius']}px;"
            )
            m_full = "true" if (m_rect["w"] >= 90.0 and m_rect["h"] >= 90.0) else "false"
            m_trans = "true" if m_motion.get("transparent_bg", True) else "false"
            m_motion_esc = _esc(json.dumps(m_motion, separators=(",", ":")))
            out = re.sub(
                r'(<div class="hf-model3d-wrap"[^>]*style=")[^"]*(")',
                rf"\g<1>{m_style}\2",
                out,
                count=1,
            )
            out = re.sub(
                r'(<div class="hf-model3d-wrap"[^>]*data-full=")(?:true|false)(")',
                rf"\g<1>{m_full}\2",
                out,
                count=1,
            )
            out = re.sub(
                r'(<div class="hf-model3d-wrap"[^>]*data-transparent=")(?:true|false)(")',
                rf"\g<1>{m_trans}\2",
                out,
                count=1,
            )
            out = re.sub(
                r'(<div class="hf-model3d-wrap"[^>]*data-start=")[^"]*(")',
                rf"\g<1>{m_start}\2",
                out,
                count=1,
            )
            out = re.sub(
                r'(<div class="hf-model3d-wrap"[^>]*data-duration=")[^"]*(")',
                rf"\g<1>{m_dur}\2",
                out,
                count=1,
            )
            out = re.sub(
                r'(<div class="hf-model3d-wrap"[^>]*data-motion=")[^"]*(")',
                rf"\g<1>{m_motion_esc}\2",
                out,
                count=1,
            )
    return out


def resolve_hyperframe_html(
    shot_id: str,
    hyperframe: dict[str, Any] | None,
    *,
    stills_folder: Path | None = None,
    duration: float = 4.0,
    video: dict[str, Any] | None = None,
    video_url: str = "",
    model3d: dict[str, Any] | None = None,
    model3d_url: str = "",
    authoring: bool = False,
    revision: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return executable HyperFrame HTML for a shot (saved custom bundle if present, else template)."""
    hf = normalize_hyperframe(hyperframe, mode="motion")
    has_video = bool(video_slot_is_ready(video) and video_url)
    has_model3d = bool(model3d_slot_is_ready(model3d) and model3d_url)
    saved_html = None
    manifest: dict[str, Any] = {}
    if stills_folder is not None and shot_id and (hf.get("custom") or revision is not None):
        saved_html, manifest = read_hyperframe_bundle(stills_folder, shot_id, revision=revision)
    if saved_html:
        patched = inject_runtime_video_state(
            saved_html,
            duration=duration,
            has_video=has_video,
            video_url=video_url,
            video=video,
            has_model3d=has_model3d,
            model3d_url=model3d_url,
            model3d=model3d,
            authoring=authoring,
        )
        return patched, manifest
    rendered = render_hyperframe_template(
        hf["template_id"],
        comp_id=shot_id or "shot",
        duration=duration,
        params=hf.get("params"),
        video=video,
        video_url=video_url,
        has_video=has_video,
        model3d=model3d,
        model3d_url=model3d_url,
        has_model3d=has_model3d,
        authoring=authoring,
    )
    return rendered, manifest


def hyperframe_prompt_path(runtime=None) -> Path:
    """Resolve ``prompts/prompt_soundstage_hyperframe.txt`` from runtime or repo root."""
    if runtime is not None:
        systems = getattr(runtime, "prompt_systems", {}) or {}
        if "Sound Stage HyperFrame" in systems:
            return Path(systems["Sound Stage HyperFrame"])
        script_dir = getattr(runtime, "script_dir", None)
        if script_dir is not None:
            return Path(script_dir) / "prompts" / "prompt_soundstage_hyperframe.txt"
    return Path(__file__).resolve().parents[2] / "prompts" / "prompt_soundstage_hyperframe.txt"


def hyperframe_ai_prompt(
    *,
    shot_id: str,
    beat: str,
    brief: str,
    duration: float,
    alpha: bool,
    video: dict[str, Any] | None = None,
    model3d: dict[str, Any] | None = None,
    existing_html: str | None = None,
    orientation: str = "landscape",
    story_profile: str = "",
    speech: list[dict[str, Any]] | None = None,
) -> str:
    """Build the per-shot HyperFrame user request paired with ``prompt_soundstage_hyperframe.txt``."""
    dur = max(0.2, float(duration or 4.0))
    video_note = "No optional video slot."
    if isinstance(video, dict) and video.get("enabled"):
        rect = normalize_video_rect(video.get("rect"))
        win = normalize_video_window(video.get("window"), shot_duration=dur)
        v_end = float(win["end"]) if win.get("end") is not None else dur
        v_dur = max(0.1, round(v_end - float(win["start"]), 3))
        is_full = "true" if (rect["w"] >= 90.0 and rect["h"] >= 90.0) else "false"
        video_note = (
            f'Attach optional video slot (`data-full="{is_full}"`, '
            f'data-start="{win["start"]}", data-duration="{v_dur:.2f}", data-trim="{win["trim_start"]}", '
            f'rect: left={rect["x"]}%, top={rect["y"]}%, width={rect["w"]}%, height={rect["h"]}%, '
            f'radius={rect["radius"]}px, fit={rect["fit"]}). '
            f'Video description: {video.get("description") or "B-roll footage"}.'
        )
    model3d_note = "No optional 3D object slot."
    if isinstance(model3d, dict) and model3d.get("enabled"):
        m_rect = normalize_video_rect(model3d.get("rect"))
        m_win = normalize_video_window(model3d.get("window"), shot_duration=dur)
        m_motion = normalize_model3d_motion(model3d.get("motion"))
        m_end = float(m_win["end"]) if m_win.get("end") is not None else dur
        m_dur = max(0.1, round(m_end - float(m_win["start"]), 3))
        model3d_note = (
            f'Attach optional 3D object slot (`class="hf-model3d-wrap"`, `<canvas class="hf-model3d-canvas">`, '
            f'include `<script src="/page-common/glb_viewer.js"></script>`, '
            f'data-start="{m_win["start"]}", data-duration="{m_dur:.2f}", '
            f'rect: left={m_rect["x"]}%, top={m_rect["y"]}%, width={m_rect["w"]}%, height={m_rect["h"]}%, '
            f'motion={m_motion["preset"]}, transparent={m_motion["transparent_bg"]}). '
            f'3D object description: {model3d.get("description") or "3D artifact"}.'
        )
    parts = [
        f'Target shot: shot_id="{shot_id}", duration={dur:.2f}s, mode="{"hybrid" if alpha else "motion"}", '
        f'alpha={"true" if alpha else "false"}, orientation="{orientation}"'
        + (f', story_profile="{story_profile}"' if story_profile else "")
        + ".",
        f"Shot beat: {beat or '(none)'}",
        f"Creative direction: {brief or beat or 'Clean animated storytelling card'}",
        f"Video slot: {video_note}",
        f"3D object slot: {model3d_note}",
    ]
    if speech:
        cue_lines = [
            f'- [{float(c.get("start_s", 0)):.2f}s–{float(c.get("end_s", dur)):.2f}s] '
            f'{c.get("speaker") or "speaker"}: {str(c.get("text") or "").strip()}'
            for c in speech[:12]
            if str(c.get("text") or "").strip()
        ]
        if cue_lines:
            parts.append("Spoken lines in this shot (context & optional data-word-anchor phrases):\n" + "\n".join(cue_lines))
    if existing_html:
        parts.append("Existing HyperFrame HTML to revise:\n" + existing_html[:16000])
    return "\n".join(parts)


def extract_html_document(reply: str) -> str:
    """Strip markdown code fences around a returned HTML document."""
    text = str(reply or "").strip()
    fence = re.search(r"```(?:html)?\s*(<!doctype html[\s\S]*?</html>|<html[\s\S]*?</html>)\s*```", text, re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    raw = re.search(r"(<!doctype html[\s\S]*?</html>|<html[\s\S]*?</html>)", text, re.IGNORECASE)
    if raw:
        return raw.group(1).strip()
    return text


def template_catalog_payload() -> list[dict[str, Any]]:
    return [
        {
            "id": tpl["id"],
            "name": tpl["name"],
            "description": tpl["description"],
            "default_mode": tpl["default_mode"],
            "alpha": bool(tpl["alpha"]),
            "video_preset": tpl["video_preset"],
            "accent": tpl["accent"],
            "default_params": dict(tpl["default_params"]),
        }
        for tpl in HYPERFRAME_TEMPLATES.values()
    ]
