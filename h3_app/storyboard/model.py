"""Storyboard documents and the rules that read them; no I/O.

A storyboard is plain JSON: a frozen H3 settings profile, a cast, ordered scenes
and every take. A scene's state is computed from what its take in use was made
from, never stored, so it stays right after edits, reorders and restarts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from h3_app.catalog import DEFAULT_SILENT_ACTING, DEFAULT_SILENT_ACTING_STRENGTH, SILENT_ACTING_STRENGTH_RANGE
from h3_app.contracts import GENERATION_FIELDS
from h3_app.policy import h3_latent_upscale_dimensions
from h3_app.settings import H3_MAX_DURATION_SECONDS
from h3_gpu import default_stage_model_offload, migrate_h3_gpu_values

# Whole seconds per scene; scenes over 15 s use sequential context windows inside H3.
SCENE_SECONDS = tuple(range(5, H3_MAX_DURATION_SECONDS + 1))
OVERLAP_FRAMES = (22, 39, 56)
DEFAULT_OVERLAP = 39
MAX_TAKES_PER_RUN = 4
MAX_CAST = 9
FPS = 24
FLOW, CUT = "flow", "cut"
TEXT, FRAMES, REFERENCES = "Text to video", "First / last frame", "Reference media"
MODES = (TEXT, FRAMES, REFERENCES)
MAX_REFERENCE_IMAGES, MAX_REFERENCE_VIDEOS, MAX_REFERENCE_AUDIOS = 9, 3, 3
# A scene's own conditioning media, like the MiniMax H3 composer's. ``ref_audios`` are the
# scene's voices in either mode: Reference media audio, or the FL2VA voices of a frames scene.
MEDIA_FIELDS = ("first_image", "last_image", "ref_images", "ref_videos", "ref_audios")
DONE, OUTDATED, DRAFT = "done", "outdated", "draft"
READY, WAITING, BLOCKED, NEEDS_INPUT = "ready", "waiting", "blocked", "needs_input"
STATE_NAMES = {DONE: "Done", OUTDATED: "Out of date", DRAFT: "Not generated"}
# A scene that is a video from Media rather than a generated clip. Scenes without ``kind`` are generated.
MEDIA = "media"
VIDEO_FROM_MEDIA = "Video from Media"
RESIZE, CROP = "resize", "crop"
FITS = (RESIZE, CROP)
# The frames of a Media scene that the next scene's graph encodes and continues from (5 + 17 * 4).
TAIL_FRAMES = 73
VIDEO_FIELDS = ("video_in", "video_out", "fit")
MANUAL_TAKE_SOURCES = ("upload", "library", "h3_edit")
# What a scene waiting for the scene before it says; it is not the scene's own problem.
WAITING_PREFIXES = ("Generate scene", "Prepare scene")

# Each scene supplies these; everything else in an H3 request is the profile.
SCENE_FIELDS = frozenset({
    "mode", "prompt", "first_image", "last_image", "duration", "seed",
    "result_format", "image_frames", "fl2va_audio_1", "fl2va_audio_2", "fl2va_audio_3",
    "silent_acting", "silent_acting_strength",
    *(f"ref_image_{index}" for index in range(1, 10)),
    *(f"ref_video_{index}" for index in range(1, 4)),
    *(f"ref_audio_{index}" for index in range(1, 4)),
})
PROFILE_FIELDS = tuple(name for name in GENERATION_FIELDS if name not in SCENE_FIELDS)
# A take's playable video must be the raw H3 output its latent decodes to.
PROFILE_OVERRIDES = {"postprocess": "None", "face_refine": False}
# Finishing and reference-size settings that Storyboard takes from the request defaults.
DEFAULTED_FIELDS = frozenset({
    "postprocess", "upscale_force_offload", "upscale_resolution", "seedvr2_model", "ltx25_model",
    "ref_image_size", "face_refine", "face_refine_strength",
})


def request_defaults() -> dict[str, Any]:
    """Every H3 generate value from the app's defaults, without importing the GPU application.

    The Workshop (CPU) creates storyboards from these; the GPU endpoint layers the
    MiniMax H3 tab's current settings on top.
    """
    from h3_app.catalog import DEFAULT_UPSCALE_RESOLUTION, UI_DEFAULTS
    from h3_models import DEFAULT_LTX25_MODEL

    values = {name: None for name in GENERATION_FIELDS}
    values.update(UI_DEFAULTS)
    values.update(sol_step_off=0.0, sol_sink_tokens=0, ltx25_model=DEFAULT_LTX25_MODEL,
                  upscale_resolution=DEFAULT_UPSCALE_RESOLUTION, prompt="")
    return values


def new_id() -> str:
    return uuid.uuid4().hex


def make_profile(values: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """The H3 settings a storyboard keeps; finishing settings come from ``defaults``."""
    merged = {**{name: defaults[name] for name in DEFAULTED_FIELDS if name in defaults}, **values}
    missing = [name for name in PROFILE_FIELDS if name not in merged]
    if missing:
        raise ValueError("The MiniMax H3 settings are incomplete: " + ", ".join(missing[:5]))
    profile = {name: merged[name] for name in PROFILE_FIELDS}
    profile.update(PROFILE_OVERRIDES)
    return profile


def profile_digest(profile: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(profile, sort_keys=True, default=str).encode()).hexdigest()[:16]


def profile_summary(profile: dict[str, Any]) -> str:
    parts = [
        str(profile.get("model_profile", "")),
        f"{profile.get('width')}×{profile.get('height')}",
        str(profile.get("turbo_variant", "")) if profile.get("generation_mode") == "Turbo" else "Normal",
        "latent upscale on" if profile.get("latent_upscale") else "",
    ]
    return " · ".join(part for part in parts if part and part != "None")


def new_scene(title="New scene", prompt="", seconds=5, link=FLOW, cast=(), mode=TEXT,
              silent_acting=DEFAULT_SILENT_ACTING,
              silent_acting_strength=DEFAULT_SILENT_ACTING_STRENGTH) -> dict[str, Any]:
    return {
        "id": new_id(), "title": title, "prompt": prompt, "seconds": int(seconds),
        "link": link, "cast": list(cast), "overlap": DEFAULT_OVERLAP, "seed": -1,
        "takes_per_run": 1, "takes": [], "in_use": None, "mode": mode,
        "silent_acting": bool(silent_acting),
        "silent_acting_strength": round(float(silent_acting_strength), 2),
        "first_image": None, "last_image": None, "ref_images": [], "ref_videos": [], "ref_audios": [],
    }


def new_media_scene(title="Video from Media") -> dict[str, Any]:
    """A scene that plays a video from Media; the scene after it can continue it."""
    return {**new_scene(title, link=CUT), "kind": MEDIA, "video": None, "video_info": None,
            "video_in": 0.0, "video_out": None, "fit": RESIZE}


def is_media(scene: dict[str, Any]) -> bool:
    return scene.get("kind") == MEDIA


def active_take(board: dict[str, Any], scene: dict[str, Any]) -> dict[str, Any] | None:
    """The take currently selected for ``scene``, or None."""
    return board["takes"].get(scene["in_use"]) if scene.get("in_use") else None


def is_imported_take(take: dict[str, Any] | None) -> bool:
    """Whether ``take`` is an uploaded or Media library clip rather than a generated take."""
    return bool(take and take.get("source") in MANUAL_TAKE_SOURCES and not take.get("latent"))


def video_range(scene: dict[str, Any]) -> tuple[float, float]:
    """The In and Out points, in seconds of the video; Out defaults to its end."""
    length = float((scene.get("video_info") or {}).get("seconds") or 0.0)
    start = max(0.0, float(scene.get("video_in") or 0.0))
    end = scene.get("video_out")
    return start, length if end is None else min(float(end), length)


def video_frames(scene: dict[str, Any]) -> int:
    start, end = video_range(scene)
    return max(0, int(round((end - start) * FPS)))


def on_grid(value: float) -> int:
    """The nearest H3 size step: a multiple of 32, at least 32."""
    return max(32, int(round(float(value) / 32)) * 32)


def canvas(profile: dict[str, Any]) -> tuple[int, int]:
    """The storyboard's output size on the H3 grid, as ``(width, height)``."""
    return on_grid(profile["width"]), on_grid(profile["height"])


def generation_canvas(profile: dict[str, Any]) -> tuple[int, int]:
    """The actual target size of an H3 take, including latent upscale alignment."""
    if profile.get("latent_upscale"):
        _, _, width, height = h3_latent_upscale_dimensions(profile["width"], profile["height"])
        return width, height
    return canvas(profile)


def shaped_like(profile: dict[str, Any], width: int, height: int) -> tuple[int, int]:
    """The storyboard's size reshaped to ``width`` x ``height``, keeping about its pixel count."""
    area = float(profile["width"]) * float(profile["height"])
    new_width = (area * width / height) ** 0.5
    return on_grid(new_width), on_grid(area / new_width)


def generated_takes(board: dict[str, Any]) -> bool:
    """Whether any generated scene has a take, which a new size would no longer match."""
    return any(scene["takes"] for scene in board["scenes"] if not is_media(scene))


def scene_media(scene: dict[str, Any]) -> dict[str, Any]:
    """The scene's mode and media; scenes saved before per-scene media read as text to video."""
    return {
        "mode": scene.get("mode", TEXT),
        "first_image": scene.get("first_image"),
        "last_image": scene.get("last_image"),
        "ref_images": list(scene.get("ref_images", [])),
        "ref_videos": list(scene.get("ref_videos", [])),
        "ref_audios": list(scene.get("ref_audios", [])),
    }


def title_from(text: str, words: int = 6) -> str:
    """A short scene title from the start of its description."""
    parts = text.split()
    title = " ".join(parts[:words]).rstrip(".,;:")
    return title + ("…" if len(parts) > words else "")


def new_storyboard(name: str, profile: dict[str, Any], scenes=(), cast=()) -> dict[str, Any]:
    return {
        "name": (name.strip() or "Untitled storyboard")[:120],
        "profile": profile,
        "cast": list(cast),
        "scenes": list(scenes) or [new_scene("Opening scene")],
        "takes": {},
        "versions": [],
        "queue": [],
    }


def validate_scene(scene: dict[str, Any]) -> None:
    if is_media(scene):
        if scene.get("fit", RESIZE) not in FITS:
            raise ValueError("Fit is resize or crop.")
        start, end = video_range(scene)
        if scene.get("video_info") and end <= start:
            raise ValueError("Out must come after In.")
        return
    if scene["seconds"] not in SCENE_SECONDS:
        raise ValueError(f"A scene is {SCENE_SECONDS[0]} to {SCENE_SECONDS[-1]} whole seconds long.")
    if scene["link"] not in (FLOW, CUT):
        raise ValueError("A scene either flows on or cuts to a new shot.")
    if int(scene["overlap"]) not in OVERLAP_FRAMES:
        raise ValueError("Overlap is 22, 39 or 56 frames.")
    if not 1 <= int(scene["takes_per_run"]) <= MAX_TAKES_PER_RUN:
        raise ValueError(f"Takes per run is 1 to {MAX_TAKES_PER_RUN}.")
    media = scene_media(scene)
    if media["mode"] not in MODES:
        raise ValueError(f"Unknown scene mode {media['mode']!r}.")
    if len(media["ref_images"]) > MAX_REFERENCE_IMAGES:
        raise ValueError(f"A scene has at most {MAX_REFERENCE_IMAGES} reference pictures.")
    if len(media["ref_videos"]) > MAX_REFERENCE_VIDEOS or len(media["ref_audios"]) > MAX_REFERENCE_AUDIOS:
        raise ValueError("A scene has at most 3 reference videos and 3 reference audio clips.")
    if "silent_acting_strength" in scene and scene["silent_acting_strength"] is not None:
        strength = scene["silent_acting_strength"]
        low, high = SILENT_ACTING_STRENGTH_RANGE
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not (low <= float(strength) <= high):
            raise ValueError(f"Silent Acting strength must be between {low:g} and {high:g}.")


def flows_from_previous(board: dict[str, Any], index: int) -> bool:
    """A video from Media is always its own shot; any other scene may continue the one before it."""
    scene = board["scenes"][index]
    return index > 0 and scene["link"] == FLOW and not is_media(scene)


def scene_inputs(board: dict[str, Any], index: int, *, digest: str | None = None) -> dict[str, Any]:
    """What a take of this scene must have been made from to be current."""
    scene = board["scenes"][index]
    if is_media(scene):
        start, end = video_range(scene)
        return {"kind": MEDIA, "video": Path(scene["video"]).name if scene.get("video") else None,
                "in": round(start, 3), "out": round(end, 3), "fit": scene.get("fit", RESIZE),
                "size": list(canvas(board["profile"])), "flow": False, "source_take": None}
    flow = flows_from_previous(board, index)
    inputs = {
        "prompt": scene["prompt"].strip(),
        "seconds": int(scene["seconds"]),
        # Stored cast filenames identify immutable pictures across branches and restores.
        "cast": [[name, Path(image).name] for name, image in selected_cast(board, scene)]
                if scene.get("mode") == REFERENCES else sorted(scene["cast"]),
        "profile": digest or profile_digest(board["profile"]),
        "flow": flow,
        "overlap": int(scene["overlap"]) if flow else None,
        "source_take": board["scenes"][index - 1]["in_use"] if flow else None,
        **scene_media(scene),
    }
    if bool(scene.get("silent_acting", False)):
        inputs["silent_acting"] = True
        inputs["silent_acting_strength"] = round(
            float(scene.get("silent_acting_strength", DEFAULT_SILENT_ACTING_STRENGTH)), 2
        )
    return inputs


def scene_states(board: dict[str, Any]) -> list[str]:
    """Done, outdated or draft per scene. A flow scene follows its predecessor."""
    states = []
    digest = None
    for index, scene in enumerate(board["scenes"]):
        take = active_take(board, scene)
        if take is None:
            states.append(DRAFT)
            continue
        if digest is None and not is_media(scene):
            digest = profile_digest(board["profile"])
        if take["inputs"] != scene_inputs(board, index, digest=digest) or (
            flows_from_previous(board, index) and states[index - 1] != DONE
        ):
            states.append(OUTDATED)
        else:
            states.append(DONE)
    return states


def affected_by(board: dict[str, Any], index: int) -> list[int]:
    """Later scenes that continue, through unbroken flows, from scene ``index``."""
    affected = []
    for later in range(index + 1, len(board["scenes"])):
        if not flows_from_previous(board, later):
            break
        affected.append(later)
    return affected


def outdated_reasons(board: dict[str, Any], index: int, states: list[str] | None = None) -> list[str]:
    """Human-readable list of what changed since this scene's active take was generated."""
    scene = board["scenes"][index]
    take = active_take(board, scene)
    if take is None:
        return []
    st = states if states is not None else scene_states(board)
    if st[index] != OUTDATED:
        return []
    old = take.get("inputs") or {}
    cur = scene_inputs(board, index)
    reasons: list[str] = []
    if is_media(scene):
        if old.get("video") != cur.get("video"):
            reasons.append("Source video clip changed")
        if old.get("in") != cur.get("in") or old.get("out") != cur.get("out"):
            reasons.append(f"Trim range changed (was {old.get('in')}s–{old.get('out')}s, now {cur.get('in')}s–{cur.get('out')}s)")
        if old.get("fit") != cur.get("fit"):
            reasons.append(f"Fit mode changed (was {old.get('fit')}, now {cur.get('fit')})")
        if old.get("size") != cur.get("size"):
            reasons.append("Storyboard resolution changed")
        return reasons or ["Clip settings changed since preparation"]
    if old.get("prompt") != cur.get("prompt"):
        reasons.append("Prompt text changed")
    if old.get("seconds") != cur.get("seconds"):
        reasons.append(f"Duration changed (was {old.get('seconds')}s, now {cur.get('seconds')}s)")
    if old.get("mode") != cur.get("mode"):
        reasons.append(f"Conditioning mode changed (was {old.get('mode')}, now {cur.get('mode')})")
    if old.get("cast") != cur.get("cast"):
        reasons.append("Cast selection or portrait changed")
    if old.get("first_image") != cur.get("first_image") or old.get("last_image") != cur.get("last_image"):
        reasons.append("First or last frame image changed")
    if old.get("ref_images") != cur.get("ref_images"):
        reasons.append("Reference images changed")
    if old.get("ref_videos") != cur.get("ref_videos") or old.get("ref_audios") != cur.get("ref_audios"):
        reasons.append("Reference video or audio changed")
    if bool(old.get("silent_acting")) != bool(cur.get("silent_acting")) or (
        bool(cur.get("silent_acting")) and old.get("silent_acting_strength") != cur.get("silent_acting_strength")
    ):
        reasons.append("Silent acting setting changed")
    if old.get("flow") != cur.get("flow") or old.get("overlap") != cur.get("overlap"):
        reasons.append("Scene link (flow/cut) or overlap changed")
    if old.get("source_take") != cur.get("source_take"):
        reasons.append(f"Previous scene (Scene {index}) active take changed")
    elif flows_from_previous(board, index) and st[index - 1] != DONE:
        reasons.append(f"Previous scene (Scene {index}) is not up to date")
    if old.get("profile") != cur.get("profile"):
        reasons.append("Storyboard H3 settings or resolution changed")
    return reasons or ["Scene inputs changed since this take was generated"]


def overlap_seconds(frames: int) -> float:
    return int(frames) / FPS


def new_seconds(board: dict[str, Any], index: int) -> float:
    """Footage this scene adds to the full video; a flow scene repeats its overlap."""
    scene = board["scenes"][index]
    if is_media(scene):
        start, end = video_range(scene)
        return max(0.0, end - start)
    flow = flows_from_previous(board, index)
    take = active_take(board, scene)
    if is_imported_take(take) and take.get("duration") is not None:
        overlap = overlap_seconds(take.get("prefix_frames", 0)) if flow else 0.0
        return max(0.0, float(take["duration"]) - overlap)
    seconds = float(scene["seconds"])
    if flow:
        seconds -= overlap_seconds(scene["overlap"])
    return seconds


def total_seconds(board: dict[str, Any]) -> float:
    return sum(new_seconds(board, index) for index in range(len(board["scenes"])))


def pending_scenes(board: dict[str, Any]) -> list[int]:
    states = scene_states(board)
    return [index for index, state in enumerate(states) if state != DONE]


def next_runnable(board: dict[str, Any], queue: list[str]) -> int | None:
    """First queued scene whose source is ready: cuts can run ahead of a waiting flow."""
    states = scene_states(board)
    positions = {scene["id"]: index for index, scene in enumerate(board["scenes"])}
    for scene_id in queue:
        index = positions.get(scene_id)
        if index is None:
            continue
        if not flows_from_previous(board, index) or states[index - 1] == DONE:
            return index
    return None


def selected_cast(board, scene) -> list[tuple[str, str]]:
    pictures = {member["name"]: member["image"] for member in board["cast"]}
    return [(name, pictures[name]) for name in scene["cast"] if name in pictures][:MAX_CAST]


def cast_prompt(board: dict[str, Any], scene: dict[str, Any]) -> tuple[str, list[str]]:
    """The scene prompt with cast picture tags, and the pictures in tag order."""
    members = selected_cast(board, scene)
    prompt = scene["prompt"].strip()
    if not members:
        return prompt, []
    images = [image for _, image in members]
    # Avoid double-binding when a mode-planned prompt already declares subject_definitions.
    if prompt.startswith("subject_definitions:"):
        return prompt, images
    tags = " ".join(f"{name} is <Picture {number}>." for number, (name, _) in enumerate(members, 1))
    return f"{tags} {prompt}", images


def runs_as(board: dict[str, Any], index: int) -> str:
    """The mode as the scene editor names it."""
    if is_media(board["scenes"][index]):
        return VIDEO_FROM_MEDIA
    mode = scene_media(board["scenes"][index])["mode"]
    if mode == FRAMES and flows_from_previous(board, index):
        return "Last frame"
    return mode


def picture_tags(board: dict[str, Any], scene: dict[str, Any]) -> list[str]:
    """Which ``<Picture n>`` each cast member and scene image becomes, in order."""
    members = selected_cast(board, scene)
    tags = [f"{name} = <Picture {number}>" for number, (name, _) in enumerate(members, 1)]
    tags += [f"image {number} = <Picture {len(members) + number}>"
             for number in range(1, len(scene_media(scene)["ref_images"]) + 1)]
    return tags


def cast_count(board: dict[str, Any], scene: dict[str, Any]) -> int:
    return len(selected_cast(board, scene))


def scene_issues(board: dict[str, Any], index: int, states: list[str] | None = None, *,
                 include_waiting: bool = True) -> list[str]:
    """What the scene still needs before it can be generated, in plain words.

    A continuing scene opens on the previous take, so its first frame is never
    used; its frames mode needs a last frame instead.
    """
    scene = board["scenes"][index]
    if is_media(scene):
        return video_issues(board, index)
    media = scene_media(scene)
    flow = flows_from_previous(board, index)
    issues = []
    if not scene["prompt"].strip():
        issues.append("Write a prompt")
    if media["mode"] == FRAMES:
        if flow and not media["last_image"]:
            issues.append("Add the last-frame picture")
        if not flow and not media["first_image"] and not media["last_image"]:
            issues.append("Add a first or last frame")
    if media["mode"] == REFERENCES:
        pictures = cast_count(board, scene) + len(media["ref_images"])
        if pictures > MAX_REFERENCE_IMAGES:
            issues.append(f"Use at most {MAX_REFERENCE_IMAGES} pictures (cast plus images); there are {pictures}")
        if not pictures and not media["ref_videos"] and not media["ref_audios"]:
            issues.append("Pick at least one reference")
    if flow and (states if states is not None else scene_states(board))[index - 1] != DONE:
        if not include_waiting:
            return issues
        if is_media(board["scenes"][index - 1]):
            issues.append(f"Prepare scene {index} first: this scene continues its video")
        else:
            issues.append(f"Generate scene {index} first: this scene continues from it")
    elif flow:
        prev_scene = board["scenes"][index - 1]
        prev_take = active_take(board, prev_scene)
        if (
            isinstance(prev_take, dict)
            and not prev_take.get("latent")
            and not prev_take.get("tail")
        ):
            if prev_take.get("omitted"):
                issues.append(
                    f"Scene {index}'s take wasn't transferred: regenerate scene {index} or re-import with takes in use"
                )
            elif not is_media(prev_scene):
                issues.append(
                    f"Scene {index}'s take is too short to continue from (needs at least {TAIL_FRAMES / FPS:.1f} s): "
                    f"switch takes, upload a longer clip, or set this scene to Start fresh"
                )
    return issues


def video_issues(board: dict[str, Any], index: int) -> list[str]:
    """What a scene from Media still needs: a video, and enough of it for a scene that continues it."""
    scene = board["scenes"][index]
    if not scene.get("video"):
        return ["Choose a video from Media or upload one"]
    issues = []
    following = index + 1 < len(board["scenes"]) and flows_from_previous(board, index + 1)
    if following and video_frames(scene) < TAIL_FRAMES:
        issues.append(f"Use at least {TAIL_FRAMES / FPS:.1f} s of the video: scene {index + 2} continues "
                      f"from its last {TAIL_FRAMES} frames")
    return issues


def is_waiting(issue: str) -> bool:
    return issue.startswith(WAITING_PREFIXES)


def own_issues(board: dict[str, Any], index: int, states: list[str] | None = None) -> list[str]:
    """What the scene itself still needs, leaving out waiting for the scene it continues from."""
    return scene_issues(board, index, states, include_waiting=False)


def scene_readiness(board: dict[str, Any]) -> list[str]:
    """Scheduling status in scene order. Waiting scenes can run later in this batch."""
    states = scene_states(board)
    readiness = []
    for index, state in enumerate(states):
        if state == DONE:
            status = DONE
        elif own_issues(board, index, states):
            status = NEEDS_INPUT
        elif flows_from_previous(board, index) and states[index - 1] != DONE:
            status = BLOCKED if readiness[-1] in (NEEDS_INPUT, BLOCKED) else WAITING
        else:
            status = READY
        readiness.append(status)
    return readiness


def runnable_scenes(board: dict[str, Any]) -> list[int]:
    return [index for index, status in enumerate(scene_readiness(board)) if status in (READY, WAITING)]


def check_scene(board: dict[str, Any], index: int) -> None:
    """Refuse a take whose scene isn't ready, before it reaches the GPU."""
    issues = scene_issues(board, index)
    if issues:
        raise ValueError(f"Scene {index + 1}: " + "; ".join(issues) + ".")


def scene_request_values(
    board: dict[str, Any], index: int, defaults: dict[str, Any], seed: int, *, profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Every H3 generate value for one take of this scene."""
    scene = board["scenes"][index]
    if is_media(scene):
        raise ValueError(f"Scene {index + 1} plays a video from Media; it isn't generated.")
    media = scene_media(scene)
    mode = media["mode"]
    flow = flows_from_previous(board, index)
    prompt, pictures = cast_prompt(board, scene) if mode == REFERENCES else (scene["prompt"].strip(), [])
    values = dict(defaults)
    values.update(board["profile"] if profile is None else profile)
    migrate_h3_gpu_values(values)
    if default_stage_model_offload():
        values["stage_model_offload"] = True
    values.update(
        mode=mode,
        prompt=prompt,
        first_image=media["first_image"] if mode == FRAMES and not flow else None,
        last_image=media["last_image"] if mode == FRAMES else None,
        duration=float(scene["seconds"]),
        seed=int(seed),
        result_format="Video",
        silent_acting=bool(scene.get("silent_acting", DEFAULT_SILENT_ACTING)),
        silent_acting_strength=round(
            float(scene.get("silent_acting_strength", DEFAULT_SILENT_ACTING_STRENGTH)), 2
        ),
        **{f"ref_image_{number}": None for number in range(1, 10)},
        **{f"ref_video_{number}": None for number in range(1, 4)},
        **{f"ref_audio_{number}": None for number in range(1, 4)},
        **{f"fl2va_audio_{number}": None for number in range(1, 4)},
    )
    if mode == REFERENCES:
        for number, picture in enumerate([*pictures, *media["ref_images"]][:MAX_REFERENCE_IMAGES], 1):
            values[f"ref_image_{number}"] = picture
        for number, video in enumerate(media["ref_videos"], 1):
            values[f"ref_video_{number}"] = video
        for number, audio in enumerate(media["ref_audios"], 1):
            values[f"ref_audio_{number}"] = audio
    elif mode == FRAMES:
        # FL2VA voices; a continuing scene keeps them with its last frame.
        for number, audio in enumerate(media["ref_audios"], 1):
            values[f"fl2va_audio_{number}"] = audio
    return values


def media_paths(scene: dict[str, Any]) -> list[str]:
    media = scene_media(scene)
    return [path for path in (media["first_image"], media["last_image"], *media["ref_images"],
                              *media["ref_videos"], *media["ref_audios"], scene.get("video")) if path]


def snapshot(board: dict[str, Any]) -> dict[str, Any]:
    """What a saved version keeps: scene order, scene fields and each take in use."""
    return {"scenes": copy.deepcopy(board["scenes"]), "cast": copy.deepcopy(board["cast"])}
