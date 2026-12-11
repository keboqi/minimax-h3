"""Text contract for enhancing the effects of already drawn Sound Stage shots."""

from hashlib import sha256
import json
import logging
from math import isfinite
import re

from h3_app.errors import H3Error
from h3_app.prompt_writers.common import read_system_prompt, write_prompt
from .visual_effects import CAMERA_IMPULSE_PRESETS, EFFECT_PRESETS, PRESET_ALIASES, check_effects
from .visual_plan import _reply_json

_LOG = logging.getLogger(__name__)

MAX_LAYERS = 16
MAX_NEW_REGIONS = 6
VALID_ROLES = frozenset({"character", "light_source", "opening", "shelter", "surface", "display", "object"})
MAX_LIGHT_TRACK_POINTS = 8
MAX_LIGHT_REGIONS = 6
MIN_INCLUDE_POINTS = 2
MAX_REGION_POINTS = 8
FULL_FRAME = "full_frame"
EMIT = "emit"
EMITTER_PRESETS = frozenset({"light_3d", "warm_glow", "flicker", "spotlight", "env_light", "cold_tint", "lightning"})
MODES = {
    FULL_FRAME: "Apply to the whole shot.",
    EMIT: "Radiate 3D light from the selected object's position and metric depth across the surrounding scene with normal-map shading and cast shadows.",
    "inside": "Apply inside the selected silhouette.",
    "outside": "Apply everywhere outside the selected silhouette.",
    "behind": "Show the effect behind the selected foreground or midground silhouette using its metric depth so closer objects occlude it.",
}
CATALOG = {
    key: {**preset, "modes": [FULL_FRAME] + (
        ["inside", "outside", "behind"] if preset["kind"] == "atmosphere" else
        ([EMIT, "inside", "outside"] if key in EMITTER_PRESETS else ["inside", "outside"]) if preset["kind"] == "lighting" else []
    )}
    for key, preset in EFFECT_PRESETS.items()
}
ANCHORABLE_PRESETS = frozenset({"light_3d", "env_light", "warm_glow", "flicker", "spotlight", "cold_tint", "sunbeams", "lightning"})
DYNAMIC_LIGHT_PRESETS = frozenset({
    "light_3d", "env_light", "warm_glow", "flicker", "spotlight", "cold_tint", "lightning", "flash", "dream_bloom",
    "memory_grade",
})
LIGHT_COLORS = {
    "warm": "#ffbe73",
    "amber": "#ffa84c",
    "gold": "#ffe29a",
    "white": "#f5f8ff",
    "daylight": "#fff6e5",
    "golden_hour": "#ffad5c",
    "dawn": "#ffbfa3",
    "dusk": "#7a88d8",
    "night": "#4d74b8",
    "overcast": "#b8c8dc",
    "cool": "#8ec0ff",
    "moonlight": "#94bfff",
    "cyan": "#5ce1ff",
    "fire": "#ff7b36",
    "crimson": "#ff4d4d",
    "emerald": "#4be8b0",
    "violet": "#c58bff",
}
LIGHT_TYPES = ("point", "spot", "area", "directional", "outdoor", "indoor")
LIGHT_LEVELS = ("subtle", "balanced", "dramatic", "bright")
LIGHT_MOTIONS = (
    "steady", "breathe", "flicker", "sweep", "orbit", "swell", "fade", "pulse", "storm",
    "clouds", "day_to_night", "night_to_day",
)
FOCUS_PULL_MODES = ("near_to_far", "far_to_near", "rack_in", "subject_shift", "shallow")
CAMERA_IMPULSE_MODES = tuple(sorted(CAMERA_IMPULSE_PRESETS))
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
LAYER_FIELDS = {
    "preset_or_presets": "single preset ID (`preset`) or ordered list (`presets`) sharing the same mode, target, intensity, and feather",
    "mode": "full_frame, emit (radiate 3D light from object), inside, outside, or behind",
    "region_id_or_region_ids": "required when mode != full_frame; single ID (`region_id`) or list of IDs (`region_ids`) combined into one mask",
    "intensity": "optional 0–1 for non-camera presets",
    "feather": "optional 0–32 pixels for masked non-camera presets (not used by full_frame or emit)",
    "anchor": "optional normalized `[x, y]` origin in 0–1 for positional presets (`light_3d`, `env_light`, `warm_glow`, `flicker`, `spotlight`, `cold_tint`, `sunbeams`, `lightning`)",
    "anchor_z": "optional metric depth in meters (0.15–150) for 3D positional lights",
    "light_track": "optional ordered list of 2–8 `[x, y]` or `[x, y, z]` waypoints (`x, y` in 0–1, optional `z` in 0.15–150 m) defining a smooth 3D moving light path across the shot (acts like moving the manual 3D light)",
    "light_regions": "optional ordered list of 2–6 `region_id`s on the same shot chaining the 3D light smoothly from object to object using each region's 3D centroid and metric depth",
    "color": f"optional light color for lighting presets: one of {', '.join(LIGHT_COLORS)} or `#RRGGBB` hex",
    "light_type": f"optional physical light source type for lighting presets: {' | '.join(LIGHT_TYPES)}",
    "light_level": f"optional lighting contrast/exposure level for lighting presets: {' | '.join(LIGHT_LEVELS)}",
    "light_motion": f"optional dynamic 3D light evolution for lighting presets: {' | '.join(LIGHT_MOTIONS)}",
    "focus_pull": f"optional optical depth-of-field / focus-switch mode for camera presets: {' | '.join(FOCUS_PULL_MODES)}",
    "focus_regions": "optional 1 or 2 `region_id`s on the same shot for camera presets to lock focus onto (`[r0]`) or pull optical focus & 3D parallax pivot between (`[r0, r1]`)",
    "impulse": f"optional orthogonal camera impulse modifier composed over a camera move: {' | '.join(CAMERA_IMPULSE_MODES)}",
}
NEW_REGION_FIELDS = {
    "id": "temporary ID such as `new_1` referenced by region_id, region_ids, focus_regions or light_regions in effects",
    "role": "optional physical role from " + ", ".join(sorted(VALID_ROLES)),
    "label": "short display label using clear physical object nouns (for example `brass lantern`, `red umbrella`, `stone pillar`)",
    "prompt": "concise ASCII English visual noun phrase (1–3 words, common object noun, never proper names) for SAM 3.1 text detection",
    "box": "normalized `[x0, y0, x1, y1]` bounding box in 0–1 coordinates tightly framing the complete object in <Shot Image>",
    "include": "required 2–4 (up to 8) distinct normalized `[x, y]` interior points spread across structurally distinct parts of the object in <Shot Image> so SAM 3.1 segments the full silhouette",
    "exclude": "optional normalized `[x, y]` points just outside the silhouette on adjacent background or occluders for razor-sharp SAM 3.1 edges",
    "merge": "optional boolean (`true` only when combining multiple matching instances into one mask)",
}


def _normalize_text(value, limit):
    return " ".join(str(value or "").split())[:limit]


def revision(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def base_stack(effects):
    if not effects:
        return []
    out = []
    for entry in effects:
        if isinstance(entry, dict):
            out.append({"mode": FULL_FRAME, **entry})
        else:
            out.append({"preset": entry, "mode": FULL_FRAME})
    return out


def canonicalize_layer(layer: dict) -> dict:
    """Resolve legacy preset aliases onto their canonical parameterized engine with overridable defaults."""
    preset = layer.get("preset")
    alias = PRESET_ALIASES.get(preset)
    if not alias:
        return dict(layer)
    resolved = dict(alias.get("defaults") or {})
    resolved.update(layer)
    resolved["preset"] = alias["canonical"]
    resolved["alias_of"] = preset
    return resolved


def normalize_effect_layers(value, regions=None, *, resolve_aliases: bool = False) -> list[dict]:
    """Unified validator/normalizer accepting either legacy preset string lists or layer dict stacks."""
    if not value:
        return []
    if not isinstance(value, list):
        raise H3Error(f"Use an ordered list of up to {MAX_LAYERS} effect layers.")
    if all(isinstance(item, str) for item in value):
        checked_ids = check_effects(value)
        layers = base_stack(checked_ids)
    else:
        allowed_regions = set(regions) if regions is not None else set()
        layers = check_stack(value, allowed_regions)
    if resolve_aliases:
        return [canonicalize_layer(layer) for layer in layers]
    return layers


def layer_region_ids(layer):
    if isinstance(layer.get("region_ids"), list):
        return [rid for rid in layer["region_ids"] if isinstance(rid, str)]
    if isinstance(layer.get("region_id"), str):
        return [layer["region_id"]]
    return []


def layer_focus_region_ids(layer):
    raw = layer.get("focus_regions")
    if isinstance(raw, list):
        return [rid for rid in raw if isinstance(rid, str)]
    return []


def layer_all_region_ids(layer):
    chain = layer.get("light_regions")
    light_ids = [rid for rid in chain if isinstance(rid, str)] if isinstance(chain, list) else []
    return list(dict.fromkeys([*layer_region_ids(layer), *layer_focus_region_ids(layer), *light_ids]))


def _check_light_color(value):
    if not isinstance(value, str):
        raise H3Error("Effect color must be a named light color or #RRGGBB hex string.")
    cleaned = value.strip().lower()
    if cleaned in LIGHT_COLORS or _HEX_COLOR_RE.match(cleaned):
        return cleaned
    raise H3Error(f"Unsupported light color: {value}.")


def _check_choice(value, allowed, field_name):
    if not isinstance(value, str) or value not in allowed:
        raise H3Error(f"Effect {field_name} must be one of {', '.join(allowed)}.")
    return value


def _check_focus_regions(raw, regions):
    if not isinstance(raw, list) or not 1 <= len(raw) <= 2 or any(
        not isinstance(rid, str) or rid not in regions for rid in raw
    ):
        raise H3Error("Camera focus_regions must list 1 or 2 valid region IDs from this shot.")
    return list(dict.fromkeys(raw))


def _check_light_track(raw):
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_LIGHT_TRACK_POINTS:
        raise H3Error(f"Light track must list between 2 and {MAX_LIGHT_TRACK_POINTS} [x, y] or [x, y, z] waypoints.")
    points = []
    for item in raw:
        if not isinstance(item, list) or len(item) not in (2, 3):
            raise H3Error("Each light_track waypoint must be [x, y] or [x, y, z].")
        x = _unit_number(item[0], "Light track coordinates must be between 0 and 1.")
        y = _unit_number(item[1], "Light track coordinates must be between 0 and 1.")
        if len(item) == 3:
            z = item[2]
            if type(z) not in (int, float) or not isfinite(z) or not 0.15 <= z <= 150:
                raise H3Error("Light track z depth must be between 0.15 and 150 meters.")
            points.append([x, y, round(float(z), 3)])
        else:
            points.append([x, y])
    return points


def _check_light_regions(raw, regions):
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_LIGHT_REGIONS or any(
        not isinstance(rid, str) or rid not in regions for rid in raw
    ):
        raise H3Error(f"Light chain light_regions must list 2 to {MAX_LIGHT_REGIONS} valid region IDs from this shot.")
    return list(raw)


def _layer_region_target(layer, mode, regions):
    if mode == FULL_FRAME:
        return {}
    if "region_id" in layer and "region_ids" in layer:
        raise H3Error("Specify either region_id or region_ids for an effect layer.")
    if "region_ids" in layer:
        raw_ids = layer.get("region_ids")
        if not isinstance(raw_ids, list) or not raw_ids or any(
            not isinstance(rid, str) or rid not in regions for rid in raw_ids
        ):
            raise H3Error("An effect targets a region outside this shot.")
        ids = list(dict.fromkeys(raw_ids))
    else:
        region = layer.get("region_id")
        if not isinstance(region, str) or region not in regions:
            raise H3Error("An effect targets a region outside this shot.")
        ids = [region]
    return {"region_id": ids[0]} if len(ids) == 1 else {"region_ids": ids}


def check_stack(value, regions):
    if not isinstance(value, list):
        raise H3Error(f"Use an ordered list of up to {MAX_LAYERS} effect layers.")
    stack = []
    camera_base = False
    camera_impulse = False
    for layer in value:
        if not isinstance(layer, dict):
            raise H3Error("Each effect layer must be an object.")
        if "preset" in layer and "presets" in layer:
            raise H3Error("Specify either preset or presets for an effect layer.")
        if "presets" in layer:
            raw_presets = layer.get("presets")
            if not isinstance(raw_presets, list) or not raw_presets:
                raise H3Error("An effect uses an unknown preset or unsupported application mode.")
            preset_list = raw_presets
        else:
            preset_list = [layer.get("preset")]
        mode = layer.get("mode")
        for preset in preset_list:
            if not isinstance(preset, str) or preset not in CATALOG or mode not in CATALOG[preset]["modes"]:
                raise H3Error("An effect uses an unknown preset or unsupported application mode.")
        target = _layer_region_target(layer, mode, regions)
        for preset in preset_list:
            spec = CATALOG[preset]
            if spec["kind"] == "camera":
                if preset in CAMERA_IMPULSE_PRESETS:
                    if camera_impulse:
                        raise H3Error("Use one camera move per shot.")
                    camera_impulse = True
                else:
                    if camera_base:
                        raise H3Error("Use one camera move per shot.")
                    camera_base = True
            clean = {"preset": preset, "mode": mode, **target}
            if spec["kind"] == "camera":
                if "focus_pull" in layer and layer["focus_pull"] is not None:
                    clean["focus_pull"] = _check_choice(layer["focus_pull"], FOCUS_PULL_MODES, "focus_pull")
                if "focus_regions" in layer and layer["focus_regions"] is not None:
                    clean["focus_regions"] = _check_focus_regions(layer["focus_regions"], regions)
                if "impulse" in layer and layer["impulse"] is not None:
                    impulse = _check_choice(layer["impulse"], CAMERA_IMPULSE_MODES, "impulse")
                    if preset in CAMERA_IMPULSE_PRESETS or camera_impulse:
                        raise H3Error("Use one camera move per shot.")
                    camera_impulse = True
                    clean["impulse"] = impulse
            else:
                limits = (("intensity", 1), ("feather", 32)) if mode not in (FULL_FRAME, EMIT) else (("intensity", 1),)
                for key, maximum in limits:
                    if key not in layer:
                        continue
                    number = layer[key]
                    if type(number) not in (int, float) or not 0 <= number <= maximum or not isfinite(number):
                        raise H3Error(f"Effect {key} must be between 0 and {maximum}.")
                    clean[key] = number
                if "anchor" in layer and layer["anchor"] is not None and preset in ANCHORABLE_PRESETS:
                    raw_anchor = layer["anchor"]
                    if not isinstance(raw_anchor, list) or len(raw_anchor) != 2:
                        raise H3Error("Effect anchor must be an [x, y] coordinate between 0 and 1.")
                    clean["anchor"] = [
                        _unit_number(raw_anchor[0], "Effect anchor coordinates must be between 0 and 1."),
                        _unit_number(raw_anchor[1], "Effect anchor coordinates must be between 0 and 1."),
                    ]
                if "anchor_z" in layer and layer["anchor_z"] is not None and preset in ANCHORABLE_PRESETS:
                    az = layer["anchor_z"]
                    if type(az) not in (int, float) or not isfinite(az) or not 0.15 <= az <= 150:
                        raise H3Error("Effect anchor_z must be between 0.15 and 150 meters.")
                    clean["anchor_z"] = round(float(az), 3)
                if "light_track" in layer and layer["light_track"] is not None and preset in ANCHORABLE_PRESETS:
                    clean["light_track"] = _check_light_track(layer["light_track"])
                if "light_regions" in layer and layer["light_regions"] is not None and preset in ANCHORABLE_PRESETS:
                    clean["light_regions"] = _check_light_regions(layer["light_regions"], regions)
                if preset in DYNAMIC_LIGHT_PRESETS:
                    if "color" in layer and layer["color"] is not None:
                        clean["color"] = _check_light_color(layer["color"])
                    if "light_type" in layer and layer["light_type"] is not None:
                        clean["light_type"] = _check_choice(layer["light_type"], LIGHT_TYPES, "light_type")
                    if "light_level" in layer and layer["light_level"] is not None:
                        clean["light_level"] = _check_choice(layer["light_level"], LIGHT_LEVELS, "light_level")
                    if "light_motion" in layer and layer["light_motion"] is not None:
                        clean["light_motion"] = _check_choice(layer["light_motion"], LIGHT_MOTIONS, "light_motion")
            stack.append(clean)
            if len(stack) > MAX_LAYERS:
                raise H3Error(f"Use an ordered list of up to {MAX_LAYERS} effect layers.")
    return stack


def request_text(shots, token):
    return json.dumps({
        "revision": token,
        "max_layers_per_shot": MAX_LAYERS,
        "application_modes": MODES,
        "presets": CATALOG,
        "layer_fields": LAYER_FIELDS,
        "shots": shots,
    }, ensure_ascii=False)


def _prompt_path(runtime, system_key, filename):
    systems = getattr(runtime, "prompt_systems", {})
    if system_key in systems:
        return systems[system_key]
    return runtime.script_dir / "prompts" / filename


def prompt_path(runtime):
    return _prompt_path(runtime, "Sound Stage effects", "prompt_soundstage_effects.txt")


def shot_prompt_path(runtime):
    return _prompt_path(runtime, "Sound Stage shot effects", "prompt_soundstage_shot_effects.txt")


def copy_prompt(shots, token, runtime):
    return f"{read_system_prompt(prompt_path(runtime), 'Sound Stage effects')}\n\n{request_text(shots, token)}"


def audit_effect_stack_with_decision(image_path, stack, *, shot_prompt="", api_key=""):
    """Optionally audit a validated effect stack against the still image via Gemini Decision."""
    from h3_app.soundstage import visual_decision

    return visual_decision.audit_effect_stack(
        image_path,
        stack,
        shot_prompt=shot_prompt,
        api_key=api_key,
    )


def shot_request_text(shot, token, *, can_add_regions=True, user_direction=""):
    direction = _normalize_text(user_direction, 400)
    payload = {
        "revision": token,
        "max_layers_per_shot": MAX_LAYERS,
        "can_add_regions": bool(can_add_regions),
        **({"max_new_regions": MAX_NEW_REGIONS, "new_region_fields": NEW_REGION_FIELDS} if can_add_regions else {}),
        "application_modes": MODES,
        "presets": CATALOG,
        "layer_fields": LAYER_FIELDS,
        **({"user_direction": direction} if direction else {}),
        "shot": shot,
    }
    return json.dumps(payload, ensure_ascii=False)


def copy_shot_prompt(shot, token, runtime, *, can_add_regions=True, user_direction=""):
    body = shot_request_text(shot, token, can_add_regions=can_add_regions, user_direction=user_direction)
    return f"{read_system_prompt(shot_prompt_path(runtime), 'Sound Stage shot effects')}\n\n{body}"


def _invoke_writer(
    request,
    writer,
    system_path,
    target,
    *,
    media_values=(),
    context="",
    max_rate_limit_retries: int = 4,
    on_status=None,
    should_stop=None,
):
    from h3_app.soundstage.region_grounding import _rate_limit_wait_seconds, _sleep_cancellable

    model, gemini_key, backend, openai_key, openai_model, openai_url = writer
    retries = max(0, int(max_rate_limit_retries))
    for attempt in range(retries + 1):
        if should_stop is not None and should_stop():
            return ""
        reply, status = write_prompt(
            prompt=request, request_text=request, model=model, temporary_api_key=gemini_key,
            backend=backend, openai_api_key=openai_key, openai_model=openai_model,
            openai_base_url=openai_url, target=target, system_path=system_path,
            media_values=list(media_values), context=context, temperature=0.3,
            json_output=True,
        )
        if not status.startswith("Prompt enhancement failed"):
            return reply
        wait_s = _rate_limit_wait_seconds(status, attempt)
        if wait_s is None or attempt >= retries:
            _LOG.warning("%s failed: %s", target, status)
            raise H3Error(status)
        msg = f"Rate limited (429) — waiting {int(round(wait_s))}s before retry {attempt + 1}/{retries}…"
        _LOG.warning("%s rate-limited (%s); waiting %.1fs (attempt %d/%d)", target, status, wait_s, attempt + 1, retries)
        if on_status is not None:
            on_status(msg)
        _sleep_cancellable(wait_s, should_stop=should_stop)
    raise H3Error(status)


def generate_reply(shots, token, writer, runtime, *, media_values=(), context="", on_status=None, should_stop=None):
    return _invoke_writer(
        request_text(shots, token),
        writer,
        prompt_path(runtime),
        "Sound Stage effects",
        media_values=media_values,
        context=context,
        on_status=on_status,
        should_stop=should_stop,
    )


def generate_shot_reply(
    shot, token, writer, runtime, *, media_values=(), can_add_regions=True, user_direction="", context="",
    on_status=None, should_stop=None,
):
    request = shot_request_text(shot, token, can_add_regions=can_add_regions, user_direction=user_direction)
    return _invoke_writer(
        request, writer, shot_prompt_path(runtime), "Sound Stage shot effects",
        media_values=media_values, context=context, on_status=on_status, should_stop=should_stop,
    )


def _unit_number(value, message):
    if type(value) not in (int, float) or not isfinite(value) or not 0.0 <= float(value) <= 1.0:
        raise H3Error(message)
    return round(float(value), 4)


def _check_points(raw, field_name):
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_REGION_POINTS:
        raise H3Error(f"New region {field_name} must list up to {MAX_REGION_POINTS} [x, y] points.")
    points = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            raise H3Error(f"New region {field_name} points must be [x, y] coordinates in 0–1.")
        points.append([
            _unit_number(item[0], f"New region {field_name} coordinates must be between 0 and 1."),
            _unit_number(item[1], f"New region {field_name} coordinates must be between 0 and 1."),
        ])
    return points


def _check_box(raw):
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != 4:
        raise H3Error("New region box must be [x0, y0, x1, y1] in 0–1 coordinates.")
    x0, y0, x1, y1 = (_unit_number(v, "New region box coordinates must be between 0 and 1.") for v in raw)
    if x1 - x0 < 0.01 or y1 - y0 < 0.01:
        raise H3Error("New region box must have positive width and height.")
    return [x0, y0, x1, y1]


def check_new_regions(value, existing_ids, *, max_new=MAX_NEW_REGIONS):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > max_new:
        raise H3Error(f"A shot enhancement can propose at most {max_new} new regions.")
    seen = set(existing_ids)
    cleaned = []
    for entry in value:
        if not isinstance(entry, dict):
            raise H3Error("Each new region must be an object.")
        rid = entry.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise H3Error("Each new region requires a non-empty string id.")
        rid = rid.strip()
        if rid in seen:
            raise H3Error(f"Duplicate or conflicting region id: {rid}.")
        seen.add(rid)

        raw_label = entry.get("label")
        if raw_label is not None and not isinstance(raw_label, str):
            raise H3Error("New region label must be text.")
        raw_prompt = entry.get("prompt")
        if raw_prompt is not None and not isinstance(raw_prompt, str):
            raise H3Error("New region prompt must be text.")

        label_clean = _normalize_text(raw_label, 48)
        prompt_clean = _normalize_text(raw_prompt, 64)
        if not prompt_clean and label_clean.isascii():
            prompt_clean = label_clean
        box = _check_box(entry.get("box"))
        raw_include = _check_points(entry.get("include"), "include")
        include = [list(pt) for pt in dict.fromkeys((u, v) for u, v in raw_include)]
        exclude = _check_points(entry.get("exclude"), "exclude")
        if len(include) < MIN_INCLUDE_POINTS:
            raise H3Error(
                f"New region {rid} must include at least {MIN_INCLUDE_POINTS} distinct [x, y] points spread across the object."
            )
        if prompt_clean and not prompt_clean.isascii():
            prompt_clean = ""
        merge = entry.get("merge", False)
        if not isinstance(merge, bool):
            raise H3Error("New region merge must be true or false.")
        spec = {
            "id": rid,
            "label": label_clean or prompt_clean or rid,
            "prompt": prompt_clean.lower(),
            "include": include,
            "exclude": exclude,
            "merge": merge,
        }
        if "role" in entry:
            if not isinstance(entry["role"], str) or entry["role"] not in VALID_ROLES:
                raise H3Error("Unknown new region role.")
            spec["role"] = entry["role"]
        if box is not None:
            spec["box"] = box
        cleaned.append(spec)
    return cleaned


def check_shot_reply(reply, shot, token, *, verify_revision=True):
    parsed = _reply_json(reply)
    if not isinstance(parsed, dict):
        raise H3Error("The shot effects reply must be a JSON object.")
    if verify_revision and parsed.get("revision") != token:
        raise H3Error("This reply is for an older effects prompt. Copy the current prompt and try again.")
    shot_id = shot["shot_id"]
    if isinstance(parsed.get("shots"), list):
        matches = [
            entry for entry in parsed["shots"]
            if isinstance(entry, dict) and entry.get("shot_id") == shot_id
        ]
        if len(matches) != 1:
            raise H3Error("Missing or duplicate decision for this shot.")
        item = matches[0]
    else:
        reply_shot = parsed.get("shot_id")
        if reply_shot is not None and reply_shot != shot_id:
            raise H3Error("This reply is for a different shot.")
        item = parsed

    raw_summary = item.get("summary")
    summary = _normalize_text(raw_summary, 240) if isinstance(raw_summary, str) else ""
    action = item.get("action")
    if action == "keep":
        return {
            "shot_id": shot_id,
            "action": "keep",
            "summary": summary,
            "new_regions": [],
            "effects": list(shot["effects"]),
        }
    if action != "replace":
        raise H3Error("Expected a keep or replace decision.")

    existing_ids = {region["id"] for region in shot["regions"]}
    new_regions = check_new_regions(item.get("new_regions"), existing_ids)
    allowed_ids = existing_ids | {region["id"] for region in new_regions}
    stack = check_stack(item.get("effects"), allowed_ids)
    referenced = {rid for layer in stack for rid in layer_all_region_ids(layer)}
    used_new_regions = [region for region in new_regions if region["id"] in referenced]
    return {
        "shot_id": shot_id,
        "action": "replace",
        "summary": summary,
        "new_regions": used_new_regions,
        "effects": stack,
    }


def _resolved_decision(shot_id, action, *, summary="", effects=None, added_regions=(), warnings=()):
    result = {
        "shot_id": shot_id,
        "action": action,
        "summary": summary,
        "added_regions": list(added_regions),
        "warnings": list(warnings),
    }
    if effects is not None:
        result["effects"] = effects
    return result


def resolve_shot_stack(decision, shot, region_id_map=None, *, extra_warnings=()):
    shot_id = shot["shot_id"]
    summary = decision.get("summary", "")
    warnings = [w for w in extra_warnings if w]
    if decision["action"] == "keep":
        return _resolved_decision(shot_id, "keep", summary=summary, warnings=warnings)
    existing_ids = {region["id"] for region in shot["regions"]}
    mapping = dict(region_id_map or {})
    labels_by_new = {r["id"]: r["label"] for r in decision.get("new_regions", ())}
    remapped = []
    dropped_labels = []

    def resolve_ids(ids, *, allow_revisits=False):
        resolved = []
        for rid in ids:
            if rid in existing_ids:
                resolved.append(rid)
            elif rid in mapping:
                resolved.append(mapping[rid])
            else:
                label = labels_by_new.get(rid, rid)
                if label not in dropped_labels:
                    dropped_labels.append(label)
        return resolved if allow_revisits else list(dict.fromkeys(resolved))

    for layer in decision["effects"]:
        item = dict(layer)
        if "light_regions" in item:
            chain = resolve_ids(item["light_regions"], allow_revisits=True)
            # Preserve A -> B -> A. A failed chain must never become a
            # full-frame light at an unrelated default position.
            if len(set(chain)) < 2:
                warnings.append("Skipped a moving light with fewer than two distinct targets.")
                continue
            item["light_regions"] = chain
        if "focus_regions" in item:
            resolved_focus = resolve_ids(layer_focus_region_ids(item))
            if resolved_focus:
                item["focus_regions"] = resolved_focus
            else:
                item.pop("focus_regions", None)
        if item.get("mode", FULL_FRAME) == FULL_FRAME:
            remapped.append(item)
            continue
        resolved_ids = resolve_ids(layer_region_ids(item))
        if not resolved_ids:
            continue
        target = {"region_id": resolved_ids[0]} if len(resolved_ids) == 1 else {"region_ids": resolved_ids}
        remapped.append({k: v for k, v in item.items() if k not in ("region_id", "region_ids")} | target)

    if dropped_labels and not extra_warnings:
        warnings.append(f"Skipped unsegmented target(s): {', '.join(dropped_labels)}.")
    if decision["effects"] and not remapped:
        return _resolved_decision(shot_id, "keep", summary=summary, warnings=warnings)
    clean_stack = check_stack(remapped, existing_ids | set(mapping.values()))
    added_regions = list(dict.fromkeys(
        target_id for target_id in mapping.values() if target_id not in existing_ids
    ))
    if clean_stack == shot["effects"] and not added_regions:
        return _resolved_decision(shot_id, "keep", summary=summary, warnings=warnings)
    return _resolved_decision(
        shot_id, "replace", summary=summary, effects=clean_stack, added_regions=added_regions, warnings=warnings
    )


def check_reply(reply, shots, token, *, verify_revision=True):
    parsed = _reply_json(reply)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("shots"), list):
        raise H3Error("The effects reply must be a JSON object with a shots list.")
    if verify_revision and parsed.get("revision") != token:
        raise H3Error("This reply is for an older effects prompt. Copy the current prompt and try again.")
    by_id = {}
    for item in parsed["shots"]:
        if isinstance(item, dict) and isinstance(item.get("shot_id"), str):
            by_id.setdefault(item["shot_id"], []).append(item)
    decisions = []
    for shot in shots:
        shot_id = shot["shot_id"]
        entries = by_id.get(shot_id, [])
        try:
            if len(entries) != 1:
                raise H3Error("Missing or duplicate shot decision.")
            item = entries[0]
            if item.get("action") == "keep":
                decisions.append({"shot_id": shot_id, "action": "keep"})
                continue
            if item.get("action") != "replace":
                raise H3Error("Expected a keep or replace decision.")
            stack = check_stack(item.get("effects"), {region["id"] for region in shot["regions"]})
            if "effects" in shot and stack == shot["effects"]:
                decisions.append({"shot_id": shot_id, "action": "keep"})
            else:
                decisions.append({"shot_id": shot_id, "action": "replace", "effects": stack})
        except H3Error as exc:
            decisions.append({"shot_id": shot_id, "action": "skip", "reason": str(exc)})
    return decisions
