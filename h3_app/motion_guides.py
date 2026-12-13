"""Three.js 3D Motion Guide generation, prompt auto-adaptation, and shared script library.

MiniMax H3 follows character poses, blocking trajectories, and camera moves reliably even from
rough low-polygon prototype videos with flat color-coded subjects. This module provides:
- Prompt format auto-detection (Plain language vs. MiniMax H3 structured multimodal format)
  and format-preserving `<Video N>` motion-follow prompt adaptation.
- Built-in LLM Three.js script generation (via ``h3_app.llm.client.complete``) and matching
  external copy/paste meta-prompt construction.
- A thread-safe persistent script library shared across MiniMax H3 and Storyboard.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

from h3_app.errors import H3Error
from h3_app.llm import client as llm_client
from h3_app.llm import repair_json, strip_code_fence


_H3_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(integrated_multimodal_description|detailed_description|retention_analysis|subject_definitions|overall_soundscape|non_diegetic_music)\s*:",
    re.IGNORECASE,
)
_DETAILED_DESC_RE = re.compile(
    r"(?:^|\n)\s*(detailed_description|integrated_multimodal_description)\s*:",
    re.IGNORECASE,
)
_RETENTION_SECTION_RE = re.compile(
    r"(?:^|\n)\s*retention_analysis\s*:",
    re.IGNORECASE,
)
_NEXT_SECTION_RE = re.compile(
    r"\n\s*(?:detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music|summary|subject_definitions)\s*:",
    re.IGNORECASE,
)
_SHOT_TAG_RE = re.compile(r"\[Shot\s+1\]", re.IGNORECASE)
_AUDIO_SECTION_RE = re.compile(r"(?im)^[ \t]*(?:overall_soundscape|non_diegetic_music)\s*:")


DEFAULT_COLOR_MAP: list[dict[str, str]] = [
    {"name": "Primary Subject", "color": "#0ea5e9", "label": "Cyan"},
    {"name": "Secondary Subject", "color": "#f97316", "label": "Coral"},
    {"name": "Key Prop", "color": "#eab308", "label": "Amber"},
    {"name": "Environment / Ground", "color": "#475569", "label": "Slate"},
]

STARTER_SCRIPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "starter-rooftop-leap",
        "title": "Rooftop Parkour Leap",
        "filename": "rooftop_leap_blocking.js",
        "category": "action",
        "duration": 6.0,
        "aspect": "16:9",
        "origin": "template",
        "llm_source": "Built-in Starter",
        "tags": ["parkour", "dolly", "drone"],
        "starred": True,
        "summary": "Cyan runner sprints and leaps across two rooftop decks over an amber HVAC crate while a coral drone tracks from upper-left.",
        "raw_prompt": (
            "A parkour runner in a neon rain jacket sprints across a wet concrete rooftop, "
            "leaps across a narrow alley gap over an amber HVAC unit, and lands in a roll "
            "while a small pursuit drone tracks overhead. Smooth side-dolly camera."
        ),
        "color_map": [
            {"name": "Parkour Runner", "color": "#0ea5e9", "label": "Cyan"},
            {"name": "Pursuit Drone", "color": "#f97316", "label": "Coral"},
            {"name": "HVAC Crate", "color": "#eab308", "label": "Amber"},
            {"name": "Rooftop Decks", "color": "#475569", "label": "Slate"},
        ],
        "prompt_directive": (
            "Follow the character poses, leap timing, and side-dolly camera motion in {VIDEO_TAG} "
            "(cyan figure = parkour runner, coral rig = pursuit drone, amber block = rooftop HVAC)."
        ),
        "script": """function buildScene({ THREE, scene, camera, duration, helpers }) {
  scene.background = new THREE.Color(0x15201d);
  scene.add(helpers.createGroundGrid(28, 0x263b35));

  const roofMat = new THREE.MeshLambertMaterial({ color: 0x475569 });
  const leftRoof = new THREE.Mesh(new THREE.BoxGeometry(7.5, 2.2, 5.5), roofMat);
  leftRoof.position.set(-5.2, -1.1, 0);
  const rightRoof = new THREE.Mesh(new THREE.BoxGeometry(7.5, 2.2, 5.5), roofMat);
  rightRoof.position.set(5.2, -1.1, 0);
  scene.add(leftRoof, rightRoof);

  const crate = helpers.createBoxProp(1.4, 0.9, 1.2, 0xeab308);
  crate.position.set(3.2, 0.45, -0.3);
  scene.add(crate);

  const runner = helpers.createHumanoid(0x0ea5e9, 1.0);
  const drone = helpers.createBoxProp(0.7, 0.25, 0.7, 0xf97316);
  scene.add(runner, drone);

  return function update(t, p) {
    const x = -6.2 + p * 12.2;
    let y = 0;
    let lean = 0.22;
    if (p > 0.34 && p < 0.72) {
      const lp = (p - 0.34) / 0.38;
      y = Math.sin(lp * Math.PI) * 2.2;
      lean = 0.45 - lp * 0.2;
    }
    runner.position.set(x, y, 0);
    runner.rotation.y = Math.PI / 2;
    runner.rotation.z = -lean;
    if (runner.userData.leftLeg) {
      const stride = Math.sin(t * 11) * (y > 0.1 ? 0.65 : 0.8);
      runner.userData.leftLeg.rotation.x = stride;
      runner.userData.rightLeg.rotation.x = -stride;
      runner.userData.leftArm.rotation.x = -stride * 0.85;
      runner.userData.rightArm.rotation.x = stride * 0.85;
    }

    drone.position.set(x - 1.5, 3.1 + Math.sin(t * 4.5) * 0.18, -1.3);
    drone.rotation.y = t * 2.2;

    camera.position.set(x * 0.72, 2.35, 8.8);
    camera.lookAt(x + 0.4, 1.15 + y * 0.25, 0);
  };
}""",
    },
    {
        "id": "starter-cafe-twoshot",
        "title": "Cafe Over-Shoulder Two-Shot",
        "filename": "cafe_twoshot_pan.js",
        "category": "dialogue",
        "duration": 6.0,
        "aspect": "16:9",
        "origin": "template",
        "llm_source": "Built-in Starter",
        "tags": ["dialogue", "arc", "table"],
        "starred": False,
        "summary": "Two seated color-coded figures face each other across a wooden table as the camera executes a smooth 22° push-in arc.",
        "raw_prompt": (
            "Two detectives sit across a cafe table. The speaker on the left leans forward "
            "and slides an amber folder across the table as the camera slowly arcs around the listener."
        ),
        "color_map": [
            {"name": "Speaker A (Left)", "color": "#0ea5e9", "label": "Cyan"},
            {"name": "Listener B (Right)", "color": "#a855f7", "label": "Violet"},
            {"name": "Table & Folder", "color": "#eab308", "label": "Amber"},
            {"name": "Cafe Floor", "color": "#475569", "label": "Slate"},
        ],
        "prompt_directive": (
            "Follow the seated poses, lean-in gesture, folder slide, and slow arc camera move in {VIDEO_TAG} "
            "(cyan = speaker on left, violet = listener on right, amber = table folder)."
        ),
        "script": """function buildScene({ THREE, scene, camera, duration, helpers }) {
  scene.background = new THREE.Color(0x161f1d);
  scene.add(helpers.createGroundGrid(20, 0x263b35));

  const table = helpers.createBoxProp(2.2, 0.85, 1.4, 0x64748b);
  table.position.set(0, 0.425, 0);
  const folder = helpers.createBoxProp(0.45, 0.04, 0.32, 0xeab308);
  folder.position.set(-0.55, 0.88, 0);
  scene.add(table, folder);

  const speaker = helpers.createHumanoid(0x0ea5e9, 0.95);
  speaker.position.set(-1.35, -0.35, 0);
  speaker.rotation.y = Math.PI / 2;

  const listener = helpers.createHumanoid(0xa855f7, 0.95);
  listener.position.set(1.35, -0.35, 0);
  listener.rotation.y = -Math.PI / 2;
  scene.add(speaker, listener);

  return function update(t, p) {
    const ease = helpers.easeInOut(p);
    speaker.position.x = -1.35 + ease * 0.25;
    if (speaker.userData.rightArm) {
      speaker.userData.rightArm.rotation.x = -0.35 - ease * 0.65;
    }
    folder.position.x = -0.55 + ease * 0.95;

    const angle = -0.45 + ease * 0.42;
    const radius = 5.4 - ease * 1.1;
    camera.position.set(Math.sin(angle) * radius + 0.6, 1.85, Math.cos(angle) * radius);
    camera.lookAt(-0.2, 1.15, 0);
  };
}""",
    },
    {
        "id": "starter-hero-orbit",
        "title": "360° Turntable Hero Orbit",
        "filename": "hero_orbit_360.js",
        "category": "camera",
        "duration": 5.0,
        "aspect": "1:1",
        "origin": "template",
        "llm_source": "Built-in Starter",
        "tags": ["orbit", "product", "turntable"],
        "starred": True,
        "summary": "Smooth 360-degree elevated camera orbit around a centered hero prop on a plinth with rising rim-light sweep.",
        "raw_prompt": (
            "Commercial product showcase of a sculpted hero object centered on a stone plinth. "
            "Smooth 360-degree elevated camera orbit with gentle vertical rise."
        ),
        "color_map": [
            {"name": "Hero Object", "color": "#14b8a6", "label": "Teal"},
            {"name": "Accent Marker", "color": "#f97316", "label": "Coral"},
            {"name": "Display Plinth", "color": "#64748b", "label": "Slate"},
        ],
        "prompt_directive": (
            "Follow the smooth 360-degree elevated turntable camera orbit and centered framing in {VIDEO_TAG} "
            "(teal volume = hero product on slate plinth)."
        ),
        "script": """function buildScene({ THREE, scene, camera, duration, helpers }) {
  scene.background = new THREE.Color(0x131c1a);
  scene.add(helpers.createGroundGrid(18, 0x263b35));

  const plinth = new THREE.Mesh(
    new THREE.CylinderGeometry(1.5, 1.7, 0.8, 24),
    new THREE.MeshLambertMaterial({ color: 0x64748b })
  );
  plinth.position.set(0, 0.4, 0);
  const hero = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.95, 0),
    new THREE.MeshLambertMaterial({ color: 0x14b8a6 })
  );
  hero.position.set(0, 1.75, 0);
  const marker = helpers.createBoxProp(0.28, 0.28, 0.28, 0xf97316);
  marker.position.set(0.85, 1.75, 0);
  scene.add(plinth, hero, marker);

  return function update(t, p) {
    const theta = p * Math.PI * 2;
    const radius = 5.2;
    camera.position.set(Math.cos(theta) * radius, 2.2 + Math.sin(p * Math.PI) * 0.9, Math.sin(theta) * radius);
    camera.lookAt(0, 1.5, 0);
  };
}""",
    },
)


def detect_prompt_format(prompt: str | None) -> str:
    """Return ``'h3'`` when ``prompt`` uses MiniMax H3 structured multimodal fields, else ``'plain'``."""
    text = str(prompt or "").strip()
    if not text:
        return "plain"
    if _H3_HEADER_RE.search(text):
        return "h3"
    if _SHOT_TAG_RE.search(text) and ("overall_soundscape" in text.lower() or "non_diegetic_music" in text.lower()):
        return "h3"
    return "plain"


def normalize_video_tag(video_tag: str | None, *, fallback_slot: int = 1) -> str:
    """Normalize a video reference tag to ``<Video N>`` where N is 1..3."""
    raw = str(video_tag or "").strip()
    match = re.search(r"(\d+)", raw)
    index = int(match.group(1)) if match else int(fallback_slot or 1)
    index = max(1, min(3, index))
    return f"<Video {index}>"


def format_color_legend(color_map: list[dict[str, Any]] | None) -> str:
    parts: list[str] = []
    for entry in color_map or ():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        label = str(entry.get("label") or entry.get("color") or "").strip()
        if name and label:
            parts.append(f"{label.lower()} = {name}")
        elif name:
            parts.append(name)
    return ", ".join(parts[:6])


def build_motion_directive(
    video_tag: str,
    *,
    directive: str = "",
    color_map: list[dict[str, Any]] | None = None,
) -> str:
    """Build a concise motion-follow instruction referencing ``video_tag``."""
    tag = normalize_video_tag(video_tag)
    cleaned = str(directive or "").strip()
    if cleaned:
        cleaned = re.sub(r"\{VIDEO_TAG\}|<Video\s+\d+>", tag, cleaned, flags=re.IGNORECASE)
        if tag not in cleaned:
            cleaned = f"Follow the character poses, movement trajectories, and camera motion in {tag}. {cleaned}"
        if not cleaned.endswith((".", "!", "?")):
            cleaned += "."
        return cleaned
    legend = format_color_legend(color_map)
    if legend:
        return f"Follow the character poses, movement trajectories, and camera motion in {tag} ({legend})."
    return f"Follow the character poses, movement trajectories, and camera motion in {tag}."


def adapt_prompt_for_guide(
    raw_prompt: str | None,
    video_tag: str = "<Video 1>",
    *,
    directive: str = "",
    color_map: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Merge a 3D motion-guide directive into ``raw_prompt`` while preserving plain or H3 format."""
    tag = normalize_video_tag(video_tag)
    text = str(raw_prompt or "").strip()
    prompt_format = detect_prompt_format(text)
    line = build_motion_directive(tag, directive=directive, color_map=color_map)

    # Audio sections and quoted user directions must survive repeated guide edits.
    audio = _AUDIO_SECTION_RE.search(text)
    visual = text[:audio.start()].rstrip() if audio else text
    suffix = "\n" + text[audio.start():] if audio else ""
    standard = f"Follow the character poses, movement trajectories, and camera motion in {tag}"
    if line in visual:
        visual = visual.replace(line, "", 1)
    else:
        visual = re.sub(re.escape(standard) + r"(?: \([^\n]*?\))?\.", "", visual, count=1, flags=re.I)
    # Remove any prior auto-added `<Video N>: motion_and_camera_reference ...` line in retention_analysis.
    visual = re.sub(
        rf"(?:^|\n){re.escape(tag)}\s*:\s*motion_and_camera_reference[^\n]*",
        "",
        visual,
        flags=re.I,
    )
    visual = visual.strip()

    # In H3 reference-generation prompts, add a clean `<Video N>:` retention entry if retention_analysis exists.
    if prompt_format == "h3":
        ret_match = _RETENTION_SECTION_RE.search(visual)
        if ret_match:
            next_sec = _NEXT_SECTION_RE.search(visual, ret_match.end())
            ret_end = next_sec.start() if next_sec else len(visual)
            ret_block = visual[ret_match.end():ret_end]
            if not re.search(rf"(?:^|\n)\s*{re.escape(tag)}\s*:", ret_block, re.I):
                ret_line = (
                    f"{tag}: motion_and_camera_reference - follow the camera trajectory, framing, timing, "
                    "and character blocking poses while replacing the low-poly color-coded blockout with "
                    "the target visual style and subjects."
                )
                before_ret = visual[:ret_end].rstrip()
                after_ret = visual[ret_end:]
                visual = f"{before_ret}\n{ret_line}{after_ret}"

    anchor = None
    if prompt_format == "h3":
        # Prefer `[Shot 1]` inside `detailed_description:` / `integrated_multimodal_description:` so we never
        # inject into `(appears in [Shot 1])` inside `retention_analysis:`.
        desc = _DETAILED_DESC_RE.search(visual)
        if desc:
            anchor = _SHOT_TAG_RE.search(visual, desc.end()) or desc
        else:
            anchor = _SHOT_TAG_RE.search(visual)
    cut = anchor.end() if anchor else 0
    if anchor and visual[cut:cut + 1] == "\n":
        updated = f"{visual[:cut]}\n{line} {visual[cut:].lstrip()}".rstrip()
    else:
        updated = " ".join(part for part in (visual[:cut], line, visual[cut:].lstrip()) if part)
    return {"prompt": updated + suffix, "format": prompt_format, "video_tag": tag, "directive": line}


def build_meta_prompt(
    raw_prompt: str,
    *,
    duration: float = 6.0,
    aspect: str = "16:9",
    video_tag: str = "<Video 1>",
    prompt_format: str | None = None,
) -> str:
    """Build the structured LLM prompt used both by built-in LLMs and external Copy/Paste."""
    cleaned = str(raw_prompt or "").strip() or "A figure walks across a minimalist stage while the camera pans smoothly."
    detected = prompt_format or detect_prompt_format(cleaned)
    tag = normalize_video_tag(video_tag)
    sec = max(1.0, min(60.0, float(duration or 6.0)))
    return f"""You are a 3D pre-visualization director creating a Three.js low-polygon blocking script for MiniMax H3 video generation.

MiniMax H3 excels at following character poses, blocking trajectories, spatial layout, and camera movement from a rough low-poly color-coded prototype video ({tag}).

Input prompt format detected: {detected.upper()}
Target duration: {sec:.1f} seconds
Target aspect ratio: {aspect}
Target reference slot: {tag}

Source scene prompt:
\"\"\"
{cleaned}
\"\"\"

Requirements for the Three.js script:
1. Define a single plain JavaScript function with this exact signature (NO import/export statements, NO external textures or network calls):
   function buildScene({{ THREE, scene, camera, duration, helpers }}) {{
     // build scene ...
     return function update(t, p) {{
       // t is elapsed seconds in [0, duration], p = t / duration in [0, 1]
     }};
   }}
2. Available helpers passed in `helpers`:
   - `helpers.createHumanoid(hexColor, scale)` -> THREE.Group with `.userData.head`, `.leftArm`, `.rightArm`, `.leftLeg`, `.rightLeg` so you can animate walking, running, waving, jumping, or leaning poses cleanly.
   - `helpers.createBoxProp(w, h, d, hexColor)` -> THREE.Mesh
   - `helpers.createGroundGrid(size, hexColor)` -> THREE.GridHelper
   - `helpers.lerp(a, b, t)` and `helpers.easeInOut(t)`
3. Use DISTINCT, high-contrast flat/lambert colors for each actor, prop, and environment surface (e.g. Cyan 0x0ea5e9, Coral 0xf97316, Amber 0xeab308, Violet 0xa855f7, Slate 0x475569) on a dark studio background (0x141f1c).
4. If the source prompt is in MiniMax H3 format with `[Shot 1]`, `[Shot 2] At 00:03.500`, etc., match the shot timing and camera cuts/moves inside `update(t, p)`. Ignore audio-only descriptions (`overall_soundscape`, `non_diegetic_music`).
5. Respect locked cameras, pauses, screen direction, and subject identity. Frame the key action for camera.aspect, including portrait crops. Keep feet grounded, show anticipation, contact and recovery. Avoid unintended occlusion.
6. Make update seekable. Compute absolute transforms from t or p on every call, including camera position and lookAt. Never accumulate transforms, use random motion, create geometry per frame, or start a render loop. Build all objects once.
7. Use only the supplied scene, camera, helpers and THREE. No DOM, storage, timers, renderer, imports or network. Use only the target video tag in prompt_directive. Describe motion and framing only, preserving the original subject appearance and style.

Return ONLY valid JSON with this exact schema (no markdown fences outside the JSON):
{{
  "title": "Short 2-5 word title",
  "summary": "1-sentence description of the 3D blocking and camera move",
  "category": "action" | "camera" | "dialogue" | "product",
  "tags": ["tag1", "tag2", "tag3"],
  "color_map": [
    {{"name": "Actor or prop name", "color": "#0ea5e9", "label": "Cyan"}}
  ],
  "prompt_directive": "One concise sentence instructing MiniMax H3 to follow poses, trajectories, and camera motion in {tag}, mapping each color back to the real subject.",
  "script": "function buildScene({{ THREE, scene, camera, duration, helpers }}) {{ ... }}"
}}"""


def _extract_js_fallback(raw_text: str) -> str:
    text = strip_code_fence(raw_text or "").strip()
    if not text.startswith(("{", "[")) and "buildScene" in text:
        return text
    return ""


def _slugify_filename(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(title or "motion_guide").lower()).strip("_")
    return f"{slug or 'motion_guide'}.js"


def generate_motion_guide_script(
    raw_prompt: str,
    *,
    duration: float = 6.0,
    aspect: str = "16:9",
    video_tag: str = "<Video 1>",
    backend: str | None = None,
    gemini_model: str | None = None,
    openai_model: str | None = None,
    runtime: Any = None,
) -> dict[str, Any]:
    """Generate a Three.js blocking script and adapted prompt via the selected built-in LLM."""
    cleaned_prompt = str(raw_prompt or "").strip()
    if not cleaned_prompt:
        raise H3Error("Enter a scene prompt before generating a 3D motion guide script.")

    tag = normalize_video_tag(video_tag)
    detected_format = detect_prompt_format(cleaned_prompt)
    meta_prompt = build_meta_prompt(
        cleaned_prompt,
        duration=duration,
        aspect=aspect,
        video_tag=tag,
        prompt_format=detected_format,
    )
    system_prompt = (
        "You generate clean, deterministic Three.js low-poly blocking scripts for video motion guidance. "
        "Always output valid JSON matching the requested schema."
    )
    response_text, completed_model = llm_client.complete(
        system_prompt=system_prompt,
        user_text=meta_prompt,
        backend=backend,
        gemini_model=gemini_model,
        openai_model=openai_model,
        runtime=runtime,
    )
    target = llm_client.resolve_target(
        backend=backend,
        gemini_model=gemini_model,
        openai_model=openai_model,
    )

    parsed: dict[str, Any] = {}
    cleaned_resp = strip_code_fence(response_text or "").strip()
    try:
        candidate = json.loads(cleaned_resp)
        if isinstance(candidate, dict):
            parsed = candidate
    except Exception:
        try:
            repaired = repair_json(cleaned_resp)
            candidate = repaired if isinstance(repaired, dict) else json.loads(str(repaired))
            if isinstance(candidate, dict):
                parsed = candidate
        except Exception:
            parsed = {}

    script_code = str(parsed.get("script") or "").strip()
    if not script_code:
        script_code = _extract_js_fallback(response_text)
    if not re.search(r"\b(?:function\s+buildScene\s*\(|(?:const|let|var)\s+buildScene\s*=)", script_code):
        raise H3Error("The LLM did not return a valid Three.js buildScene() script. Try again or use Copy / Paste.")

    # Strip any accidental markdown fences inside the script field.
    script_code = strip_code_fence(script_code).strip()
    title = str(parsed.get("title") or "Generated 3D Blocking").strip()[:80]
    summary = str(parsed.get("summary") or "Low-poly 3D blocking prototype generated from prompt.").strip()[:240]
    category = str(parsed.get("category") or "action").strip().lower()
    if category not in {"action", "camera", "dialogue", "product"}:
        category = "action"
    raw_tags = parsed.get("tags")
    tags = [str(t).strip().lstrip("#")[:24] for t in raw_tags if str(t).strip()][:5] if isinstance(raw_tags, list) else []
    raw_colors = parsed.get("color_map")
    color_map = (
        [
            {
                "name": str(item.get("name") or "Subject").strip()[:48],
                "color": str(item.get("color") or "#0ea5e9").strip()[:20],
                "label": str(item.get("label") or "").strip()[:24],
            }
            for item in raw_colors
            if isinstance(item, dict) and item.get("name")
        ][:8]
        if isinstance(raw_colors, list) and raw_colors
        else []
    )
    directive = str(parsed.get("prompt_directive") or "").strip()
    adapted = adapt_prompt_for_guide(
        cleaned_prompt,
        tag,
        directive=directive,
        color_map=color_map,
    )

    return {
        "title": title,
        "filename": _slugify_filename(title),
        "summary": summary,
        "category": category,
        "tags": tags,
        "color_map": color_map,
        "prompt_directive": adapted["directive"],
        "script": script_code,
        "raw_prompt": cleaned_prompt,
        "prompt_format": detected_format,
        "adapted_prompt": adapted["prompt"],
        "video_tag": tag,
        "duration": float(duration or 6.0),
        "aspect": str(aspect or "16:9"),
        "llm_source": f"{target.provider} · {completed_model or target.model_label}",
    }


def _media_link_key(name_or_path: str) -> str:
    """Normalize an uploaded video filename/path (stripping any 12-hex upload prefix) into a lookup key."""
    base = re.split(r"[\\/]", str(name_or_path or "").strip())[-1]
    base = re.sub(r"^[0-9a-f]{12}-", "", base, flags=re.IGNORECASE)
    return base.lower()


def apply_script_edits(current_script: str, edits: list[dict[str, Any]]) -> tuple[str, int, list[str]]:
    """Apply surgical search-and-replace edits to a Three.js script.

    Each edit item supports ``find``/``replace`` (or ``target``/``replacement`` / ``old``/``new``).
    Falls back to line-trimmed matching when indentation differs slightly.
    """
    updated = str(current_script or "").replace("\r\n", "\n")
    applied = 0
    failed: list[str] = []

    for edit in edits:
        if not isinstance(edit, dict):
            continue
        find = edit.get("find")
        if find is None:
            find = edit.get("target") if edit.get("target") is not None else edit.get("old")
        replace = edit.get("replace")
        if replace is None:
            replace = edit.get("replacement") if edit.get("replacement") is not None else edit.get("new")
        if not isinstance(find, str) or not find or not isinstance(replace, str):
            continue
        find_norm = find.replace("\r\n", "\n")
        replace_norm = replace.replace("\r\n", "\n")

        if find_norm in updated:
            updated = updated.replace(find_norm, replace_norm, 1)
            applied += 1
            continue

        # Whitespace-tolerant line-block fallback (handles slight indentation drift from LLMs).
        find_lines = [ln.strip() for ln in find_norm.strip("\n").split("\n")]
        if find_lines and any(find_lines):
            src_lines = updated.split("\n")
            n = len(find_lines)
            matched_idx = -1
            for idx in range(len(src_lines) - n + 1):
                if all(src_lines[idx + j].strip() == find_lines[j] for j in range(n)):
                    matched_idx = idx
                    break
            if matched_idx >= 0:
                indent = re.match(r"^[ \t]*", src_lines[matched_idx]).group(0)
                rep_raw_lines = replace_norm.strip("\n").split("\n")
                min_rep_indent = min(
                    (len(re.match(r"^[ \t]*", ln).group(0)) for ln in rep_raw_lines if ln.strip()),
                    default=0,
                )
                reindented = [
                    (indent + ln[min_rep_indent:]) if ln.strip() else ""
                    for ln in rep_raw_lines
                ]
                src_lines[matched_idx : matched_idx + n] = reindented
                updated = "\n".join(src_lines)
                applied += 1
                continue

        failed.append(find_norm[:80])

    return updated, applied, failed


def build_finetune_prompt(
    current_script: str,
    instruction: str,
    *,
    raw_prompt: str = "",
    duration: float = 6.0,
    aspect: str = "16:9",
    video_tag: str = "<Video 1>",
    color_map: list[dict[str, Any]] | None = None,
) -> str:
    """Build a compact coding-agent style patch prompt for surgical Three.js script finetuning."""
    sec = max(1.0, min(60.0, float(duration or 6.0)))
    tag = normalize_video_tag(video_tag)
    color_summary = json.dumps(color_map or [], ensure_ascii=False)
    scene_context = f"\nOriginal scene prompt:\n\"\"\"\n{raw_prompt.strip()}\n\"\"\"\n" if str(raw_prompt or "").strip() else ""
    return f"""You are a precise Three.js pre-visualization editor applying a small, targeted change to an existing low-poly blocking script for MiniMax H3 ({tag}, {sec:.1f}s, {aspect}).

User tweak request:
\"\"\"
{instruction.strip()}
\"\"\"
{scene_context}
Current color_map: {color_summary}

Current Three.js script:
```javascript
{current_script.strip()}
```

Editing rules (CRITICAL):
1. Do NOT rewrite or restyle the whole script. Preserve the existing scene, actors, helpers, colors, and shot structure unless the user explicitly asked to change them.
2. Output minimal surgical search-and-replace edits in `edits`. Each `find` string MUST be copied VERBATIM from the current script above with enough surrounding context (1-4 lines) to match uniquely.
3. Keep `replace` valid plain JavaScript (no imports/exports, no external URLs/textures).
4. Only include `color_map` or `prompt_directive` if the tweak changed actor colors, added/removed subjects, or changed the main blocking/camera description.

Return ONLY valid JSON with this exact schema (no markdown fences outside the JSON):
{{
  "summary": "1 concise sentence describing what changed",
  "edits": [
    {{
      "find": "exact verbatim lines from current script",
      "replace": "updated lines"
    }}
  ],
  "color_map": null,
  "prompt_directive": null
}}"""


def finetune_motion_guide_script(
    current_script: str,
    instruction: str,
    *,
    raw_prompt: str = "",
    duration: float = 6.0,
    aspect: str = "16:9",
    video_tag: str = "<Video 1>",
    color_map: list[dict[str, Any]] | None = None,
    prompt_directive: str = "",
    backend: str | None = None,
    gemini_model: str | None = None,
    openai_model: str | None = None,
    runtime: Any = None,
) -> dict[str, Any]:
    """Apply a natural-language tweak to an existing Three.js script via surgical LLM search-and-replace edits."""
    base_script = str(current_script or "").strip()
    if not base_script:
        raise H3Error("Load or generate a Three.js script before finetuning.")
    tweak = str(instruction or "").strip()
    if not tweak:
        raise H3Error("Describe what you want to adjust in the 3D script.")

    tag = normalize_video_tag(video_tag)
    meta_prompt = build_finetune_prompt(
        base_script,
        tweak,
        raw_prompt=raw_prompt,
        duration=duration,
        aspect=aspect,
        video_tag=tag,
        color_map=color_map,
    )
    system_prompt = (
        "You are a surgical code editor for Three.js pre-visualization scripts. "
        "Make minimal, exact search-and-replace edits in valid JSON without rewriting untouched parts."
    )
    response_text, completed_model = llm_client.complete(
        system_prompt=system_prompt,
        user_text=meta_prompt,
        backend=backend,
        gemini_model=gemini_model,
        openai_model=openai_model,
        runtime=runtime,
    )
    target = llm_client.resolve_target(
        backend=backend,
        gemini_model=gemini_model,
        openai_model=openai_model,
    )

    parsed: dict[str, Any] = {}
    cleaned_resp = strip_code_fence(response_text or "").strip()
    try:
        candidate = json.loads(cleaned_resp)
        if isinstance(candidate, dict):
            parsed = candidate
    except Exception:
        try:
            repaired = repair_json(cleaned_resp)
            candidate = repaired if isinstance(repaired, dict) else json.loads(str(repaired))
            if isinstance(candidate, dict):
                parsed = candidate
        except Exception:
            parsed = {}

    raw_edits = parsed.get("edits")
    edits_total = len(raw_edits) if isinstance(raw_edits, list) else 0
    edits_applied = 0
    failed_edits: list[str] = []
    patch_mode = "diff"
    updated_script = ""

    if isinstance(raw_edits, list) and raw_edits:
        updated_script, edits_applied, failed_edits = apply_script_edits(base_script, raw_edits)

    if edits_applied == 0:
        fallback_full = str(parsed.get("script") or "").strip()
        if not fallback_full:
            fallback_full = _extract_js_fallback(response_text)
        if fallback_full:
            updated_script = strip_code_fence(fallback_full).strip()
            patch_mode = "full"
        else:
            raise H3Error(
                "Could not match the LLM's patch against the current script. "
                "Try rephrasing the tweak or being slightly more specific."
            )

    raw_colors = parsed.get("color_map")
    next_colors = (
        [
            {
                "name": str(item.get("name") or "Subject").strip()[:48],
                "color": str(item.get("color") or "#0ea5e9").strip()[:20],
                "label": str(item.get("label") or "").strip()[:24],
            }
            for item in raw_colors
            if isinstance(item, dict) and item.get("name")
        ][:8]
        if isinstance(raw_colors, list) and raw_colors
        else list(color_map or DEFAULT_COLOR_MAP)
    )
    next_directive = str(parsed.get("prompt_directive") or prompt_directive or "").strip()
    adapted = adapt_prompt_for_guide(
        raw_prompt,
        tag,
        directive=next_directive,
        color_map=next_colors,
    )
    summary = str(parsed.get("summary") or f"Applied tweak: {tweak}").strip()[:240]

    return {
        "script": updated_script,
        "summary": summary,
        "patch_mode": patch_mode,
        "edits_applied": edits_applied,
        "edits_total": edits_total,
        "failed_edits": failed_edits,
        "color_map": next_colors,
        "prompt_directive": next_directive,
        "adapted_prompt": adapted["prompt"],
        "video_tag": tag,
        "llm_source": f"{target.provider} · {completed_model or target.model_label}",
    }


@dataclass
class MotionGuideScript:
    id: str
    title: str
    filename: str
    script: str
    raw_prompt: str = ""
    prompt_format: str = "plain"
    summary: str = ""
    category: str = "action"
    duration: float = 6.0
    aspect: str = "16:9"
    color_map: list[dict[str, str]] = field(default_factory=lambda: list(DEFAULT_COLOR_MAP))
    prompt_directive: str = ""
    tags: list[str] = field(default_factory=list)
    origin: str = "h3"
    llm_source: str = "Manual"
    starred: bool = False
    uses: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MotionGuideStore:
    """Thread-safe JSON persistence for reusable Three.js motion-guide scripts."""

    # API handlers construct a store per request. Serialize read-modify-write across instances.
    _lock = threading.Lock()

    def __init__(self, root: Path):
        self.root = Path(root)
        self.file_path = self.root / "scripts.json"
        self.links_path = self.root / "media_links.json"

    def _load_unlocked(self) -> list[dict[str, Any]]:
        if not self.file_path.is_file():
            now = time.time()
            seeded = [
                {
                    **item,
                    "prompt_format": detect_prompt_format(item.get("raw_prompt", "")),
                    "uses": 0,
                    "created_at": now - (idx * 60),
                    "updated_at": now - (idx * 60),
                }
                for idx, item in enumerate(STARTER_SCRIPTS)
            ]
            self._save_unlocked(seeded)
            return seeded
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict) and item.get("id")]
        except (OSError, json.JSONDecodeError) as exc:
            raise H3Error("Cannot read the motion guide library. Check scripts.json before saving.") from exc
        raise H3Error("Invalid motion guide library. Expected a list in scripts.json.")

    def _save_unlocked(self, items: list[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.file_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.file_path)

    def list_scripts(self) -> list[dict[str, Any]]:
        with self._lock:
            items = self._load_unlocked()
        starters = {item["id"]: item["script"] for item in STARTER_SCRIPTS}
        for item in items:
            item["builtin"] = item["id"] in starters and item.get("script") == starters[item["id"]]
        return sorted(items, key=lambda x: float(x.get("updated_at") or 0), reverse=True)

    def get_script(self, script_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._load_unlocked():
                if item.get("id") == script_id:
                    return dict(item)
        return None

    def save_script(self, payload: dict[str, Any]) -> dict[str, Any]:
        script_code = str(payload.get("script") or "").strip()
        if not script_code:
            raise H3Error("Three.js script code cannot be empty.")
        title = str(payload.get("title") or "Untitled 3D Guide").strip()[:100]
        raw_prompt = str(payload.get("raw_prompt") or "").strip()
        now = time.time()
        raw_tags = payload.get("tags")
        if isinstance(raw_tags, str):
            tags = [t.strip().lstrip("#")[:24] for t in re.split(r"[,\s]+", raw_tags) if t.strip()][:6]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip().lstrip("#")[:24] for t in raw_tags if str(t).strip()][:6]
        else:
            tags = []

        raw_colors = payload.get("color_map")
        color_map = (
            [item for item in raw_colors if isinstance(item, dict) and item.get("name")][:8]
            if isinstance(raw_colors, list) else []
        )

        category = str(payload.get("category") or "action").strip().lower()
        if category not in {"action", "camera", "dialogue", "product"}:
            category = "action"

        with self._lock:
            items = self._load_unlocked()
            req_id = str(payload.get("id") or "").strip()
            existing = next((x for x in items if x.get("id") == req_id), None) if req_id else None
            if existing is not None:
                existing.update(
                    {
                        "title": title,
                        "filename": str(payload.get("filename") or existing.get("filename") or _slugify_filename(title)),
                        "script": script_code,
                        "raw_prompt": raw_prompt,
                        "prompt_format": detect_prompt_format(raw_prompt),
                        "summary": str(payload.get("summary") or existing.get("summary") or "").strip()[:240],
                        "category": category,
                        "duration": max(1.0, min(60.0, float(payload.get("duration") or existing.get("duration") or 6.0))),
                        "aspect": str(payload.get("aspect") or existing.get("aspect") or "16:9"),
                        "color_map": color_map,
                        "prompt_directive": str(payload.get("prompt_directive", existing.get("prompt_directive")) or "").strip(),
                        "tags": tags,
                        "origin": str(payload.get("origin") or existing.get("origin") or "h3"),
                        "llm_source": str(payload.get("llm_source") or existing.get("llm_source") or "Manual"),
                        "starred": bool(payload.get("starred")) if "starred" in payload else bool(existing.get("starred")),
                        "updated_at": now,
                    }
                )
                saved = dict(existing)
            else:
                record = MotionGuideScript(
                    id=f"mg-{uuid.uuid4().hex[:10]}",
                    title=title,
                    filename=str(payload.get("filename") or _slugify_filename(title)),
                    script=script_code,
                    raw_prompt=raw_prompt,
                    prompt_format=detect_prompt_format(raw_prompt),
                    summary=str(payload.get("summary") or "").strip()[:240],
                    category=category,
                    duration=max(1.0, min(60.0, float(payload.get("duration") or 6.0))),
                    aspect=str(payload.get("aspect") or "16:9"),
                    color_map=color_map,
                    prompt_directive=str(payload.get("prompt_directive") or "").strip(),
                    tags=tags,
                    origin=str(payload.get("origin") or "h3"),
                    llm_source=str(payload.get("llm_source") or "Manual"),
                    starred=bool(payload.get("starred", False)),
                    uses=int(payload.get("uses") or 0),
                    created_at=now,
                    updated_at=now,
                ).to_dict()
                items.insert(0, record)
                saved = dict(record)
            self._save_unlocked(items)
            return saved

    def duplicate_script(self, script_id: str) -> dict[str, Any]:
        with self._lock:
            items = self._load_unlocked()
            source = next((x for x in items if x.get("id") == script_id), None)
            if source is None:
                raise H3Error("Saved script not found.")
            now = time.time()
            copy = dict(source)
            copy["id"] = f"mg-{uuid.uuid4().hex[:10]}"
            copy["title"] = f"{source.get('title', 'Script')} (Copy)"[:100]
            copy["filename"] = _slugify_filename(copy["title"])
            copy["uses"] = 0
            copy["created_at"] = now
            copy["updated_at"] = now
            items.insert(0, copy)
            self._save_unlocked(items)
            return dict(copy)

    def toggle_star(self, script_id: str) -> dict[str, Any]:
        with self._lock:
            items = self._load_unlocked()
            target = next((x for x in items if x.get("id") == script_id), None)
            if target is None:
                raise H3Error("Saved script not found.")
            target["starred"] = not bool(target.get("starred"))
            target["updated_at"] = time.time()
            self._save_unlocked(items)
            return dict(target)

    def record_use(self, script_id: str) -> dict[str, Any] | None:
        with self._lock:
            items = self._load_unlocked()
            target = next((x for x in items if x.get("id") == script_id), None)
            if target is None:
                return None
            target["uses"] = int(target.get("uses") or 0) + 1
            target["updated_at"] = time.time()
            self._save_unlocked(items)
            return dict(target)

    def delete_script(self, script_id: str) -> bool:
        with self._lock:
            items = self._load_unlocked()
            next_items = [x for x in items if x.get("id") != script_id]
            if len(next_items) == len(items):
                return False
            self._save_unlocked(next_items)
            return True

    def _load_links_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.links_path.is_file():
            return {}
        try:
            data = json.loads(self.links_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): v for k, v in data.items() if isinstance(v, dict)}
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_links_unlocked(self, links: dict[str, dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        # Keep the 200 most recently updated links so media_links.json stays compact.
        if len(links) > 200:
            ordered = sorted(links.items(), key=lambda kv: float(kv[1].get("updated_at") or 0), reverse=True)[:200]
            links = dict(ordered)
        tmp = self.links_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(links, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.links_path)

    def link_media(self, media_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        key = _media_link_key(media_name)
        if not key:
            raise H3Error("Media filename is required to link a 3D script.")
        script_code = str(payload.get("script") or "").strip()
        script_id = str(payload.get("script_id") or payload.get("id") or "").strip() or None
        if not script_code and not script_id:
            raise H3Error("Provide script code or a script_id to link.")
        now = time.time()
        raw_tags = payload.get("tags")
        tags = (
            [str(t).strip().lstrip("#")[:24] for t in raw_tags if str(t).strip()][:6]
            if isinstance(raw_tags, list)
            else []
        )
        color_map = payload.get("color_map")
        if not isinstance(color_map, list):
            color_map = []
        record: dict[str, Any] = {
            "media_key": key,
            "id": script_id,
            "script_id": script_id,
            "title": str(payload.get("title") or "3D Motion Guide").strip()[:100],
            "filename": str(payload.get("filename") or _slugify_filename(str(payload.get("title") or "motion_guide"))),
            "script": script_code,
            "raw_prompt": str(payload.get("raw_prompt") or "").strip(),
            "summary": str(payload.get("summary") or "").strip()[:240],
            "category": str(payload.get("category") or "action").strip().lower(),
            "duration": max(1.0, min(60.0, float(payload.get("duration") or 6.0))),
            "aspect": str(payload.get("aspect") or "16:9"),
            "color_map": color_map,
            "prompt_directive": str(payload.get("prompt_directive") or "").strip(),
            "directive": str(payload.get("directive") or payload.get("prompt_directive") or "").strip(),
            "tags": tags,
            "origin": str(payload.get("origin") or "h3"),
            "llm_source": str(payload.get("llm_source") or "Studio"),
            "builtin": bool(payload.get("builtin", False)),
            "updated_at": now,
        }
        with self._lock:
            links = self._load_links_unlocked()
            links[key] = record
            self._save_links_unlocked(links)
        return dict(record)

    def list_media_links(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            links = self._load_links_unlocked()
        return {
            key: {
                "script_id": rec.get("script_id") or rec.get("id"),
                "title": rec.get("title") or "3D Motion Guide",
                "directive": rec.get("directive") or rec.get("prompt_directive") or "",
                "updated_at": rec.get("updated_at") or 0,
            }
            for key, rec in links.items()
        }

    def get_media_link(self, media_name: str) -> dict[str, Any] | None:
        key = _media_link_key(media_name)
        if not key:
            return None
        with self._lock:
            links = self._load_links_unlocked()
            record = links.get(key)
        if not record:
            return None
        result = dict(record)
        if not result.get("script") and result.get("script_id"):
            saved = self.get_script(str(result["script_id"]))
            if saved:
                result = {**saved, **result, "script": saved.get("script", "")}
        return result
