"""Plan visual beats with the Sound Stage writer and bind them to the mix clock."""

import json
import re
from itertools import pairwise
from math import ceil, isfinite

from h3_app.errors import H3Error
from h3_app.llm import repair_json
from h3_app.prompt_writers.common import read_system_prompt, write_prompt
from .visuals import FPS, TRANSITIONS, Shot, normalize_transition
from .visual_effects import CAMERA_IMPULSE_PRESETS, EFFECT_PRESETS, check_effects
from .hyperframes import (
    HYPERFRAME_TEMPLATES,
    PLANNED_VIDEO_POLICIES,
    STORY_PROFILES,
    VIDEO_LAYOUT_PRESETS,
    default_video_preset_for,
    normalize_hyperframe,
    normalize_mode,
    normalize_model3d_slot,
    normalize_planned_video_policy,
    normalize_story_profile,
    normalize_video_slot,
)


# The planner selects bare preset IDs before any masks or light tracks exist.
# Keep the richer editor descriptions available to post-draw enhancement.
_PLAN_DESCRIPTIONS = {
    "light_3d": "Relight a subject in depth. Show a dominant fixture or opening and nearby surfaces that receive its light.",
    "env_light": "Relight the whole setting. Establish a clear sky direction outdoors or a window and bounce surfaces indoors.",
    "rain": "Depth-layered rain across the shot. Show exposed wet ground and clear shelter edges.",
    "snow": "Drifting snow across the shot. Show exposed surfaces, contrasting silhouettes and shelter boundaries.",
    "scanlines": "Apply scanlines across the whole image only for a view through a display.",
    "water_reflection": "Add moving reflections to a broad lower water plane with a visible shoreline or subject above it.",
}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _frame_boundaries(rows, duration):
    total = ceil(duration * FPS)
    starts = []
    for i, row in enumerate(rows, 1):
        start = row.get("start") if isinstance(row, dict) else None
        if type(start) not in (int, float) or not 0 <= start < duration:
            raise H3Error(f"Shot {i} needs a start time within the mix.")
        frame = round(start * FPS)
        if (i == 1 and start != 0) or (starts and frame <= starts[-1]) or frame >= total:
            raise H3Error("Shot boundaries must start at zero and advance by at least one frame.")
        starts.append(frame)
    return [*starts, total]


# The frame each shot is drawn in. The plan itself is written for either, so it can change later.
ORIENTATIONS = ("landscape", "portrait")
FRAME_LINES = {
    "landscape": "Single widescreen 16:9 illustration of one moment, composed for a wide frame. ",
    "portrait": "Single vertical 9:16 illustration of one moment, composed for a tall frame. ",
}
NO_TEXT = "No text, captions, speech bubbles or lettering."
SHOT_LINE = FRAME_LINES["landscape"] + NO_TEXT


def frame_line(orientation="landscape"):
    """The line every shot prompt opens with: one moment in a wide or tall frame, without text."""
    return FRAME_LINES.get(orientation, FRAME_LINES["landscape"]) + NO_TEXT


def plan_art_style(plan):
    """An older plan's production style, which the planner wrote for one art direction; new plans
    leave style out so it can change after planning."""
    value = plan.get("art_style") or plan.get("style") if isinstance(plan, dict) else None
    return value.strip() if _text(value) else None
# The kinds of recurring subjects, each drawn as a reference sheet before any scene.
KINDS = ("characters", "props", "locations")


def subjects(plan):
    """Recurring subjects as ``{key: (kind, anchor)}``; a legacy ``continuity`` entry is a character."""
    found = {}
    groups = [(kind, plan.get(kind)) for kind in KINDS]
    if all(group is None for _, group in groups) and "continuity" in plan:
        groups = [("characters", plan.get("continuity"))]
    for kind, group in groups:
        if group is None:
            continue
        if not isinstance(group, dict) or not all(_text(k) and _text(v) for k, v in group.items()):
            raise H3Error(f"The visual planner returned an invalid {kind} dictionary.")
        for key, anchor in group.items():
            found.setdefault(key.strip(), (kind, anchor.strip()))
    return found


def _mentions(keys):
    """A pattern for ``@key`` or ``@key(current state)``, longest keys first so prefixes never win."""
    names = "|".join(re.escape(key) for key in sorted(keys, key=len, reverse=True))
    return re.compile(rf"@({names})(?!\w)") if names else None


def parenthesis_end(text, start):
    """Index after the matching closing parenthesis, or None for an incomplete state."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] in "(\uff08":
            depth += 1
        elif text[i] in ")\uff09":
            depth -= 1
            if depth == 0:
                return i + 1
    return None



_SLOT = re.compile(r"⟦([^⟦⟧]+)⟧")


def fill_tags(text, tags):
    """Put each subject's reference tag in its slot after the name; drop the slots of the rest."""
    return _SLOT.sub(lambda match: f" {tags[match.group(1)]}" if match.group(1) in tags else "", text)


def expand_prompt(prompt, known, slots=False):
    """Inline each subject's anchor where the shot mentions it, keeping the shot's current state.

    With ``slots``, each name is followed by ⟦key⟧ for ``fill_tags``. Returns the expanded text and
    the mentioned keys in order of first mention.
    """
    pattern = _mentions(known)
    mentioned = []
    if pattern is None:
        return prompt.replace("@", ""), ()

    def expand(text):
        parts = []
        pos = 0
        while match := pattern.search(text, pos):
            parts.append(text[pos:match.start()])
            key = match.group(1)
            mentioned.append(key)
            pos = match.end()
            state = ""
            opening = re.match(r"\s*[(\uff08]", text[pos:])
            if opening:
                start = pos + opening.end() - 1
                end = parenthesis_end(text, start)
                if end is not None:
                    state = expand(text[start + 1:end - 1].strip())
                    pos = end
            anchor = known[key][1]
            name = f"{key}\u27e6{key}\u27e7" if slots else key
            parts.append(f"{name} ({anchor}; {state})" if state else f"{name} ({anchor})")
        parts.append(text[pos:])
        return "".join(parts)

    text = expand(prompt)
    # An @word the bible never defined is ordinary text.
    return re.sub(r"@(?=\w)", "", text), tuple(dict.fromkeys(mentioned))


def sheet_prompt(kind, key, anchor, art_style, art_direction):
    """A reference image for one recurring subject.

    A character gets one centered portrait, never a multi-view sheet: an edit model pastes extra
    views into the scene it is asked to match.
    """
    body = {
        "characters": f"Portrait of {key}: {anchor}. One single figure from the waist up, facing the viewer, "
                      "centered, calm expression. Only this one view of this one person.",
        "props": f"Prop reference sheet of {key}: {anchor}. The object alone, centered, shown from the front "
                 "and at a three-quarter angle.",
        "locations": f"Location reference of {key}: {anchor}. An empty wide establishing view that shows its "
                     "layout and landmarks, no people.",
    }[kind]
    backdrop = "" if kind == "locations" else " Plain light grey background, even soft lighting."
    return "\n".join(filter(None, [
        f"Art style: {art_style}" if art_style else None, art_direction,
        f"{body}{backdrop} No text, labels or captions."]))


def adapt_character_prompt(key, anchor, art_style, art_direction, *, ref_tag="the reference image"):
    """Re-render an existing character's identity (Virtual Host or prior portrait) into a new story's style & wardrobe."""
    body = (
        f"Redraw the exact same person from {ref_tag} as a waist-up portrait of {key}: {anchor}. "
        "Preserve their facial identity, eye color, hairstyle, and recognizable features while adapting "
        "the rendering style, lighting, and wardrobe to match this description and art direction. "
        "One single figure from the waist up, facing the viewer, centered, calm expression. "
        "Only this one view of this one person. Plain light grey background, even soft lighting. "
        "No text, labels or captions."
    )
    return "\n".join(filter(None, [
        f"Art style: {art_style}" if art_style else None,
        art_direction,
        body,
    ]))


def character_references(plan):
    """Optional existing-character portrait bindings: ``{character_key: {avatar_id, image, adapt_style}}``."""
    raw = plan.get("character_references") if isinstance(plan, dict) else None
    if not isinstance(raw, dict):
        return {}
    known_chars = {k for k, (kind, _) in subjects(plan).items() if kind == "characters"}
    out = {}
    for key, val in raw.items():
        clean_key = str(key or "").strip()
        if not clean_key or clean_key not in known_chars:
            continue
        if isinstance(val, str):
            val = {"avatar_id": val.strip()} if val.strip() else {}
        if not isinstance(val, dict):
            continue
        avatar_id = str(val.get("avatar_id") or "").strip()
        image = str(val.get("image") or "").strip()
        adapt_style = val.get("adapt_style")
        if avatar_id or image:
            out[clean_key] = {
                "avatar_id": avatar_id,
                "image": image,
                "adapt_style": adapt_style if isinstance(adapt_style, bool) else None,
            }
    return out


def compile_plan(plan, duration, art_direction, limit, *, orientation="landscape", art_style=None):
    """The plan's shots on the mix clock, each prompt in the given frame and style.

    The plan holds only what each shot shows; ``art_direction`` (and an older plan's ``art_style``,
    passed only while its art direction is still the one chosen) and the frame are added here.
    """
    if not isinstance(plan, dict):
        raise H3Error("The visual planner did not return a JSON object.")
    known = subjects(plan)
    rows = plan.get("shots")
    if plan.get("script_cues") and isinstance(rows, list):
        limit = max(limit, min(MAX_SHOTS, len(rows)))
    if not isinstance(rows, list) or not 1 <= len(rows) <= limit:
        raise H3Error(f"The visual planner must return between 1 and {limit} shots.")
    intervals = pairwise(_frame_boundaries(rows, duration))
    shots = []
    for i, (row, (first, end)) in enumerate(zip(rows, intervals, strict=True), 1):
        raw_effects = row.get("effects")
        check_effects([] if raw_effects is None else raw_effects)
        mode = normalize_mode(row.get("mode"))
        if not _text(row.get("beat")):
            raise H3Error(f"Shot {i} is missing its beat or image prompt.")
        raw_prompt = str(row.get("prompt") or "").strip()
        if not raw_prompt:
            if mode == "motion":
                hf_raw = row.get("hyperframe") if isinstance(row.get("hyperframe"), dict) else {}
                raw_prompt = str(hf_raw.get("brief") or row["beat"]).strip()
            else:
                raise H3Error(f"Shot {i} is missing its beat or image prompt.")
        transition = normalize_transition(row.get("transition"))
        if transition is None:
            raise H3Error(f"Shot {i} has an unknown transition.")
        scene, mentioned = expand_prompt(raw_prompt, known)
        # Older plans listed references separately instead of mentioning them.
        listed = row.get("references") or []
        if not isinstance(listed, list):
            raise H3Error(f"Shot {i} has an invalid references list.")
        references = tuple(dict.fromkeys([*mentioned, *(k for k in listed if isinstance(k, str) and k in known)]))
        tagged, _ = expand_prompt(raw_prompt, known, slots=True)
        if not mentioned:
            scene = "\n".join([scene, *(f"{key} ({known[key][1]})" for key in references)])
            tagged = "\n".join([tagged, *(f"{key}⟦{key}⟧ ({known[key][1]})" for key in references)])
        # Establish the depiction before material-rich scene text, and use the same rendering
        # direction for the whole frame rather than treating style as a trailing qualifier.
        prompt = "\n".join(filter(None, [frame_line(orientation),
                                          f"Art style: {art_style}" if art_style else None, art_direction,
                                          scene]))
        frames = end - first
        shot_dur = frames / FPS
        dissolve = first > 0 and frames > 1 and transition != "cut"
        eff_transition = transition if dissolve else "cut"
        hyperframe = normalize_hyperframe(row.get("hyperframe"), mode=mode, beat=row["beat"], prompt=raw_prompt)
        video = normalize_video_slot(
            row.get("video"),
            shot_duration=shot_dur,
            default_preset=default_video_preset_for(hyperframe, mode),
        )
        model3d = normalize_model3d_slot(
            row.get("model3d"),
            shot_duration=shot_dur,
            default_preset=default_video_preset_for(hyperframe, mode),
        )
        shots.append(Shot(
            first, frames, dissolve, prompt, row["beat"], references, tagged,
            row.get("id", ""), eff_transition, mode=mode, hyperframe=hyperframe, video=video, model3d=model3d,
        ))
    return shots


def edit_shot(
    plan,
    index,
    *,
    prompt=None,
    transition=None,
    effects=None,
    effect_kind=None,
    effect=None,
    mode=None,
    hyperframe=None,
    video=None,
    clear_video=False,
    model3d=None,
    clear_model3d=False,
    attribution=None,
):
    """Copy a plan with one shot's prompt, transition, effects, mode, hyperframe or video slot changed."""
    rows = plan.get("shots") if isinstance(plan, dict) else None
    if not isinstance(rows, list) or not isinstance(index, int) or not 0 <= index < len(rows):
        raise H3Error("That shot is not in the current shot plan. Reload the page and try again.")
    row = dict(rows[index])
    if effects is not None:
        row["effects"] = check_effects(effects)
    if effect_kind is not None or effect is not None:
        if (effects is not None or effect_kind not in ("camera", "impulse", "atmosphere", "lighting")
                or not isinstance(effect, str)):
            raise H3Error("Choose a visual effect from the selected category.")
        if effect_kind == "impulse":
            if effect and effect not in CAMERA_IMPULSE_PRESETS:
                raise H3Error("Choose a visual effect from the selected category.")
        elif effect and EFFECT_PRESETS.get(effect, {}).get("kind") != effect_kind:
            raise H3Error("Choose a visual effect from the selected category.")
        current = list(row.get("effects", []))
        base_by_kind = {
            EFFECT_PRESETS[item]["kind"]: item
            for item in current
            if item in EFFECT_PRESETS and item not in CAMERA_IMPULSE_PRESETS
        }
        impulse_item = next((item for item in current if item in CAMERA_IMPULSE_PRESETS), "")
        if effect_kind == "impulse":
            impulse_item = effect
        elif effect_kind == "camera":
            if effect in CAMERA_IMPULSE_PRESETS:
                impulse_item = effect
            else:
                base_by_kind["camera"] = effect
                if not effect:
                    impulse_item = ""
        else:
            base_by_kind[effect_kind] = effect
        ordered = []
        if base_by_kind.get("camera"):
            ordered.append(base_by_kind["camera"])
        if impulse_item:
            ordered.append(impulse_item)
        for kind in ("atmosphere", "lighting"):
            if base_by_kind.get(kind):
                ordered.append(base_by_kind[kind])
        row["effects"] = ordered
    if prompt is not None:
        if not _text(prompt):
            raise H3Error("A shot needs an image prompt.")
        row["prompt"] = " ".join(prompt.split())
    if transition is not None:
        norm_transition = normalize_transition(transition)
        if norm_transition is None:
            raise H3Error("A shot comes in with a cut or a dissolve (dissolve, depth_dissolve, rack_dissolve, or whip_pan).")
        row["transition"] = norm_transition
    if mode is not None:
        next_mode = normalize_mode(mode)
        row["mode"] = next_mode
        if next_mode in ("motion", "hybrid"):
            existing_hf = row.get("hyperframe") if isinstance(row.get("hyperframe"), dict) else {}
            merged_hf = {**existing_hf, **(hyperframe if isinstance(hyperframe, dict) else {})}
            row["hyperframe"] = normalize_hyperframe(
                merged_hf, mode=next_mode, beat=str(row.get("beat") or ""), prompt=str(row.get("prompt") or "")
            )
    elif hyperframe is not None:
        cur_mode = normalize_mode(row.get("mode"))
        if isinstance(hyperframe, dict):
            existing_hf = row.get("hyperframe") if isinstance(row.get("hyperframe"), dict) else {}
            merged = {**existing_hf, **hyperframe}
            if isinstance(existing_hf.get("params"), dict) and isinstance(hyperframe.get("params"), dict):
                merged["params"] = {**existing_hf["params"], **hyperframe["params"]}
            row["hyperframe"] = normalize_hyperframe(
                merged, mode=cur_mode if cur_mode != "image" else "motion",
                beat=str(row.get("beat") or ""), prompt=str(row.get("prompt") or ""),
            )
    if clear_video:
        row.pop("video", None)
    elif video is not None:
        if video is False or video == {}:
            row.pop("video", None)
        elif isinstance(video, dict):
            existing_v = row.get("video") if isinstance(row.get("video"), dict) else {}
            merged_v = {**existing_v, **video}
            if isinstance(existing_v.get("rect"), dict) and isinstance(video.get("rect"), dict):
                merged_v["rect"] = {**existing_v["rect"], **video["rect"]}
            if isinstance(existing_v.get("window"), dict) and isinstance(video.get("window"), dict):
                merged_v["window"] = {**existing_v["window"], **video["window"]}
            cur_mode = normalize_mode(row.get("mode"))
            preset = default_video_preset_for(row.get("hyperframe"), cur_mode)
            normalized_v = normalize_video_slot(merged_v, default_preset=preset)
            if normalized_v is None:
                row.pop("video", None)
            else:
                row["video"] = normalized_v
    if clear_model3d:
        row.pop("model3d", None)
    elif model3d is not None:
        if model3d is False or model3d == {}:
            row.pop("model3d", None)
        elif isinstance(model3d, dict):
            existing_m = row.get("model3d") if isinstance(row.get("model3d"), dict) else {}
            merged_m = {**existing_m, **model3d}
            if isinstance(existing_m.get("rect"), dict) and isinstance(model3d.get("rect"), dict):
                merged_m["rect"] = {**existing_m["rect"], **model3d["rect"]}
            if isinstance(existing_m.get("window"), dict) and isinstance(model3d.get("window"), dict):
                merged_m["window"] = {**existing_m["window"], **model3d["window"]}
            if isinstance(existing_m.get("motion"), dict) and isinstance(model3d.get("motion"), dict):
                merged_m["motion"] = {**existing_m["motion"], **model3d["motion"]}
            cur_mode = normalize_mode(row.get("mode"))
            preset = default_video_preset_for(row.get("hyperframe"), cur_mode)
            normalized_m = normalize_model3d_slot(merged_m, default_preset=preset)
            if normalized_m is None:
                row.pop("model3d", None)
            else:
                row["model3d"] = normalized_m
    # A generated clip remains playable after a prompt change. Keep the original
    # inputs so undoing the change clears the warning without generating again.
    if clear_video or video is not None:
        slot = row.get("video") or {}
        if not slot.get("media_file") or slot.get("source") != "generate":
            row.pop("video_inputs", None)
        elif isinstance(video, dict):
            previous = rows[index].get("video") or {}
            if "media_file" in video:
                row["video_inputs"] = [slot.get("description", ""), slot.get("match_style", True)]
            elif "description" in video or "match_style" in video:
                row.setdefault("video_inputs", [previous.get("description", ""), previous.get("match_style", True)])
    if attribution is not None:
        from h3_app.soundstage.production_tools import normalize_attribution

        norm_attr = normalize_attribution(attribution)
        if norm_attr is None:
            row.pop("attribution", None)
        else:
            row["attribution"] = norm_attr
    return {**plan, "shots": [*rows[:index], row, *rows[index + 1:]]}


_UNSET = object()


def edit_subject(plan, kind, key, anchor=None, *, avatar_id=_UNSET, adapt_style=_UNSET):
    """A copy of ``plan`` with one character's, prop's or place's looks or existing-avatar reference changed."""
    if kind == "characters" and all(plan.get(name) is None for name in KINDS) and "continuity" in plan:
        kind = "continuity"  # a legacy plan keeps its characters there
    group = plan.get(kind) if kind in (*KINDS, "continuity") else None
    if not isinstance(group, dict) or key not in group:
        raise H3Error("That character, prop or place is not in the current shot plan. Reload the page.")
    updated = dict(plan)
    if anchor is not None:
        if not _text(anchor):
            raise H3Error("Describe how it looks.")
        updated[kind] = {**group, key: " ".join(anchor.split())}
    if kind in ("characters", "continuity") and (avatar_id is not _UNSET or adapt_style is not _UNSET):
        refs = dict(plan.get("character_references") or {}) if isinstance(plan.get("character_references"), dict) else {}
        cur = refs.get(key)
        cur_dict = {"avatar_id": cur.strip()} if isinstance(cur, str) and cur.strip() else (dict(cur) if isinstance(cur, dict) else {})
        if avatar_id is not _UNSET:
            clean_aid = str(avatar_id or "").strip()
            if not clean_aid:
                cur_dict.pop("avatar_id", None)
            else:
                cur_dict["avatar_id"] = clean_aid
        if adapt_style is not _UNSET:
            if isinstance(adapt_style, bool):
                cur_dict["adapt_style"] = adapt_style
            elif adapt_style is None:
                cur_dict.pop("adapt_style", None)
        if cur_dict.get("avatar_id") or cur_dict.get("image"):
            refs[key] = cur_dict
        elif isinstance(cur_dict.get("adapt_style"), bool):
            # Allow storing adapt_style override even when avatar comes from Cast binding
            refs[key] = cur_dict
        else:
            refs.pop(key, None)
        if refs:
            updated["character_references"] = refs
        else:
            updated.pop("character_references", None)
    elif anchor is None:
        raise H3Error("Describe how it looks.")
    return updated


def mentions(plan):
    """The subject keys each shot of ``plan`` shows, in order of first mention."""
    known = subjects(plan)
    found = []
    for row in plan.get("shots") or []:
        _, keys = expand_prompt(str(row.get("prompt") or ""), known)
        listed = [key for key in row.get("references") or [] if isinstance(key, str) and key in known]
        found.append(tuple(dict.fromkeys([*keys, *listed])))
    return found


MAX_SHOTS = 200


def shot_cap(duration, minimum):
    """The most shots a plan may use: one per 2 seconds of mix, never below the requested minimum."""
    return max(int(minimum), min(MAX_SHOTS, ceil(float(duration) / 2)))


def _duration(settings):
    duration = float(settings.get("duration") or 0)
    if not isfinite(duration) or duration <= 0:
        raise H3Error("Generate a timed Sound Stage mix first.")
    return duration


def _speakers(settings, cues):
    """The voice description of each speaker with a line in the mix, from the Cast (``voices``)."""
    voices = {name.casefold(): text.strip() for name, text in (settings.get("voices") or {}).items() if _text(text)}
    names = dict.fromkeys(cue["speaker"] for cue in cues if _text(cue.get("speaker")))
    return [dict(name=name, voice=voices[name.casefold()]) for name in names if name.casefold() in voices]


def plan_request(settings, minimum, *, story_profile=None, planned_video_policy=None):
    """The JSON request the planner answers: the timed mix, its speakers' voices and the shot range.
    The art direction and frame stay out, so they can change without planning again."""
    duration = _duration(settings)
    from .visual_timing import mix_cues
    cues = mix_cues(settings)
    if not cues:
        raise H3Error("This mix has no timed dialogue. Generate a mix before planning.")
    speakers = _speakers(settings, cues)
    presets = {
        name: {**spec, "description": _PLAN_DESCRIPTIONS.get(name, spec["description"])}
        for name, spec in EFFECT_PRESETS.items()
    }
    profile_key = normalize_story_profile(story_profile or settings.get("video_story_profile"))
    policy_key = normalize_planned_video_policy(planned_video_policy or settings.get("video_planned_policy"))
    extra = {}
    if profile_key != "story" or policy_key != "off":
        extra["story_profile"] = {
            "id": profile_key,
            "label": STORY_PROFILES[profile_key]["label"],
            "guidance": STORY_PROFILES[profile_key]["planner_hint"],
        }
        extra["planned_video_policy"] = {
            "id": policy_key,
            "description": PLANNED_VIDEO_POLICIES[policy_key]["description"],
        }
        if policy_key != "off":
            extra["video_layout_presets"] = {
                pid: {"x": p["x"], "y": p["y"], "w": p["w"], "h": p["h"]}
                for pid, p in VIDEO_LAYOUT_PRESETS.items()
            }
        if profile_key != "story":
            extra["hyperframe_templates"] = [
                {
                    "id": tid,
                    "name": t["name"],
                    "default_mode": t["default_mode"],
                    "alpha": t["alpha"],
                    "video_preset": t["video_preset"],
                    "param_keys": list(t["default_params"]),
                    "description": t["description"],
                }
                for tid, t in HYPERFRAME_TEMPLATES.items()
            ]
    return json.dumps(dict(title=settings.get("title"), duration=None if settings.get("untimed") else duration,
                           timing="untimed" if settings.get("untimed") else "anchored", script=settings.get("script", ""),
                           anchor_format="cue (zero-based dialogue index), offset (fraction 0 <= offset < 1)",
                           min_shots=int(minimum), max_shots=MAX_SHOTS if settings.get("untimed") else shot_cap(duration, minimum),
                           **({"speakers": speakers} if speakers else {}), cues=cues,
                           sounds=settings.get("sounds") or [], effect_presets=presets, **extra), ensure_ascii=False)


def full_plan_prompt(settings, minimum, *, runtime, story_profile=None, planned_video_policy=None):
    """The exact system prompt and request the built-in planner sends, for use in another chat model."""
    system_path = runtime.prompt_systems["Sound Stage visuals"]
    system_prompt = read_system_prompt(system_path, "Sound Stage shot plan")
    return f"{system_prompt}\n\n----- USER REQUEST -----\n\n{plan_request(settings, minimum, story_profile=story_profile, planned_video_policy=planned_video_policy)}\n"


def _reply_json(reply):
    """The JSON object in a reply, allowing a code fence or a sentence of chat around it."""
    text = str(reply or "").strip()
    fenced = re.search(r"```[A-Za-z0-9_-]*\s*(.*?)\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    if "{" in text and "}" in text:
        try:
            return json.loads(text[text.index("{"):text.rindex("}") + 1])
        except ValueError:
            pass
    return repair_json(text)


def check_plan_reply(reply, settings, minimum):
    """Validate a planner reply, from the built-in writer or pasted from another chat model."""
    duration = _duration(settings)
    plan = _reply_json(reply)
    if plan is None:
        raise H3Error("The shot plan was cut off or isn't valid JSON. "
                      "Plan again, or lower Minimum shots for a long mix.")
    from .visual_timing import anchor_plan, bind_plan
    if not isinstance(plan, dict):
        raise H3Error("The visual planner did not return a JSON object.")
    # Older pasted timestamp replies remain usable, but are stored as anchors too.
    plan = anchor_plan({**plan, "script_cues": None}, settings)
    compiled = bind_plan(plan, settings)
    shots = compile_plan(compiled, duration, "", shot_cap(duration, minimum))
    # A mix shorter than the minimum at one frame per shot can't hold that many.
    if len(shots) < min(int(minimum), ceil(duration * FPS)):
        raise H3Error(f"The plan has {len(shots)} shots, fewer than the minimum of {int(minimum)}. "
                      "Plan again, or lower Minimum shots.")
    return plan, shots


def plan_shots(settings, minimum, model, temporary_api_key, backend, openai_api_key, openai_model,
               openai_base_url, *, runtime, story_profile=None, planned_video_policy=None):
    """Plan at least ``minimum`` shots; the writer adds more wherever the story needs them."""
    request = plan_request(settings, minimum, story_profile=story_profile, planned_video_policy=planned_video_policy)
    context = ""
    for attempt in range(2):
        reply, status = write_prompt(prompt=request, request_text=request, model=model,
                                     temporary_api_key=temporary_api_key, backend=backend,
                                     openai_api_key=openai_api_key, openai_model=openai_model,
                                     openai_base_url=openai_base_url, target="Sound Stage shot plan",
                                     system_path=runtime.prompt_systems["Sound Stage visuals"], media_values=[],
                                     context=context, temperature=0.3, json_output=True)
        if status.startswith("Prompt enhancement failed"):
            raise H3Error(status)
        try:
            return check_plan_reply(reply, settings, minimum)
        except H3Error as exc:
            if attempt > 0:
                raise
            context = (
                f"Your previous JSON shot plan failed validation: {exc}\n"
                "Return one complete, valid JSON object fixing this error."
            )
