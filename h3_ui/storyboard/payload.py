"""The storyboard as JSON for the page: everything a scene needs to show without asking again."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from h3_app import media_review, storyboard as sb, take_review
from h3_app.config import RuntimeConfig
from h3_app.generation.construct_graph import StoryboardGraph
from h3_app.generation.requests import H3Request
from h3_app.settings import DEFAULT_SILENT_ACTING_STRENGTH
from h3_app.http_cache import file_version
from h3_app.storyboard import subtitles
from h3_app.tela_sidecar import (
    H3_BACKEND_CHOICES,
    TELA_CAPABILITIES,
    describe_h3_backend_routing,
    get_h3_backend_mode,
    tela_hardware_available,
)

MODE_NAMES = {sb.TEXT: "text only", sb.FRAMES: "picture frames", sb.REFERENCES: "references"}
TAKE_NOTE = "Every take is kept. Generate again, upload a clip, or pick one from Media, then choose which one to use."


def seconds_label(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".") + " s"


def clock(value: float) -> str:
    total = int(round(value))
    return f"{total // 60}:{total % 60:02d}"


def file_url(storyboard_id: str, path: str, **extra) -> str:
    params = {"path": path, **extra}
    if "v" not in params:
        ver = file_version(path)
        if ver:
            params["v"] = ver
    return f"/storyboard/api/boards/{storyboard_id}/file?" + urlencode(params)


def thumb_url(storyboard_id: str, path: str) -> str:
    params = {"path": path}
    ver = file_version(path)
    if ver:
        params["v"] = ver
    return f"/storyboard/api/boards/{storyboard_id}/thumb?" + urlencode(params)


def poster_url(path: str) -> str:
    params = {"path": path}
    ver = file_version(path)
    if ver:
        params["v"] = ver
    return "/video-posters?" + urlencode(params)


def referenced_paths(board: dict[str, Any]) -> set[str]:
    """Every file this storyboard shows; the page's file routes serve nothing else."""
    paths = {member["image"] for member in board["cast"]}
    paths |= {take["video"] for take in board["takes"].values() if take.get("video")}
    for scene in board["scenes"]:
        paths |= set(sb.model.media_paths(scene))
    return paths


def _media(storyboard_id: str, path: str, *, picture=False) -> dict[str, Any]:
    item = {"path": path, "name": Path(path).name, "url": file_url(storyboard_id, path)}
    if picture:
        item["thumb"] = thumb_url(storyboard_id, path)
    return item


def still_url(storyboard_id: str, scene: dict[str, Any], which: str) -> str:
    """A first or last frame of a Media scene's In–Out range; the URL changes with the range."""
    start, end = sb.video_range(scene)
    return (f"/storyboard/api/boards/{storyboard_id}/scenes/{scene['id']}/still?"
            + urlencode({"which": which, "start": f"{start:.3f}", "end": f"{end:.3f}",
                         "video": Path(scene["video"]).name}))


def scene_summary(board: dict, index: int) -> str:
    if sb.is_media(board["scenes"][index]):
        return ("Opening" if index == 0 else "Fresh start") + " · video from Media"
    start = "Opening" if index == 0 else f"Continues scene {index}" if sb.flows_from_previous(board, index) \
        else "Fresh start"
    mode = sb.scene_media(board["scenes"][index])["mode"]
    name = "last frame" if mode == sb.FRAMES and sb.flows_from_previous(board, index) else MODE_NAMES[mode]
    extra = " · silent acting" if board["scenes"][index].get("silent_acting") else ""
    return f"{start} · {name}{extra}"


def _context(board, index, flow) -> str:
    if sb.is_media(board["scenes"][index]):
        return ("Plays a video from Media as it is. "
                + ("" if index + 1 == len(board["scenes"]) else f"Scene {index + 2} can continue from its last frames."))
    if index == 0:
        return "This is the opening scene."
    title = board["scenes"][index - 1]["title"]
    if flow:
        return f"Comes after scene {index} “{title}” and continues from its last frames."
    return f"Comes after scene {index} “{title}” as a fresh start (a new shot)."


def _prompt_hint(index, scene, media, flow) -> str:
    if media["mode"] == sb.REFERENCES:
        return "Refer to references by name or tag, for example " + (
            f"“{scene['cast'][0]}” or <Picture 1>." if scene["cast"] else "<Picture 1>.")
    if flow:
        return f"Describe what happens after the hand-over from scene {index}."
    return "Describe the action, the camera and the sound."


def _added(board, index, scene, flow) -> str:
    added = sb.new_seconds(board, index)
    if sb.is_media(scene):
        return f"Adds {seconds_label(added)} of the video."
    take = sb.active_take(board, scene)
    if sb.is_imported_take(take) and take.get("duration") is not None:
        prefix = int(take.get("prefix_frames", 0))
        if flow and prefix > 0:
            return (f"Uses imported take: adds {seconds_label(added)} "
                    f"(skips {seconds_label(sb.model.overlap_seconds(prefix))} overlap).")
        return f"Uses imported take: adds {seconds_label(added)}."
    if flow:
        return (f"Adds about {seconds_label(added)} of new footage; the first "
                f"{seconds_label(scene['seconds'] - added)} repeats scene {index}.")
    return f"Adds {seconds_label(added)}."


def _thumb(storyboard_id, board, scene, media) -> str | None:
    """A scene's filmstrip picture: its take in use, else its own pictures."""
    take = sb.active_take(board, scene)
    if take is not None and take.get("video"):
        return poster_url(take["video"])
    if scene.get("video"):
        return poster_url(scene["video"])
    pictures = [media["first_image"], media["last_image"], *media["ref_images"]]
    picture = next((path for path in pictures if path), None)
    return thumb_url(storyboard_id, picture) if picture else None


def _previous_ending_url(storyboard_id: str, scene_id: str, prev_take_id: str) -> str:
    return (f"/storyboard/api/boards/{storyboard_id}/scenes/{scene_id}/thumb-previous-ending?"
            + urlencode({"take": prev_take_id}))


def _scene_backend_routing(board: dict[str, Any], index: int, runtime: Any) -> dict[str, Any] | None:
    scene = board["scenes"][index]
    if sb.is_media(scene):
        return None
    try:
        values = sb.scene_request_values(board, index, sb.model.request_defaults(), int(scene.get("seed", -1)))
        req = H3Request.from_values(values)
        flow = sb.flows_from_previous(board, index)
        preview_graph = StoryboardGraph(
            output_prefix="storyboard/preview",
            continuation_source="previous" if flow else None,
            continuation_frames=int(scene.get("overlap", sb.model.DEFAULT_OVERLAP)),
            tela_continuation_video="preview.mp4" if flow else None,
        )
        rt = runtime if runtime is not None else RuntimeConfig.from_environment(Path(__file__).resolve().parents[2])
        info = describe_h3_backend_routing(req, rt, requested_values=values, storyboard=preview_graph)
        return {
            "mode": info["mode"],
            "active_backend": info["active_backend"],
            "blocked": info["blocked"],
            "headline": info["headline"],
            "reason": info["reason"],
            "adaptations": info["adaptations"],
        }
    except Exception:
        return None


def _scene(storyboard_id, board, index, states, continuations, *, start_seconds: float, added_raw: float,
           can_reshape: bool, diagnostics: list[dict[str, Any]] | None = None, runtime: Any = None) -> dict[str, Any]:
    scene = board["scenes"][index]
    media = sb.scene_media(scene)
    flow = sb.flows_from_previous(board, index)
    state = states[index]
    issues = sb.scene_issues(board, index, states)
    own = [issue for issue in issues if not sb.is_waiting(issue)]
    spec = sb.effective_scene_spec(board, index)
    takes = []
    for number, take_id in enumerate(scene["takes"], 1):
        take = board["takes"].get(take_id)
        if take is None:
            continue
        video = take.get("video")
        has_video = bool(video) and Path(video).is_file()
        takes.append({
            "id": take_id,
            "number": number,
            "seed": take.get("seed"),
            "h3_settings": take.get("profile_override") is not None,
            "source": take.get("source"),
            "source_name": take.get("source_name"),
            "backend": take.get("backend") or ("comfyui" if take.get("latent") else None),
            "duration": take.get("duration"),
            "frames": take.get("frames"),
            "prefix_frames": int(take.get("prefix_frames", 0)),
            "video": file_url(storyboard_id, video) if video else None,
            "preview_start": sb.model.overlap_seconds(take["prefix_frames"]) if flow else 0,
            "poster": poster_url(video) if video else None,
            **_subtitle_tracks(storyboard_id, take),
            "subtitle_error": take.get("subtitle_error"),
            "missing": not has_video,
            "omitted": bool(take.get("omitted")),
            "continued_by": continuations.get(take_id, []),
            "ref_count": take_review.storyboard_take_ref_count(board, scene, take),
            "review": media_review.public(video) if has_video else None,
            "llm_review": media_review.public_llm(video) if has_video else None,
        })
    tags = sb.picture_tags(board, scene)
    pictures = []
    if media["mode"] == sb.REFERENCES:
        _, cast_images = sb.model.cast_prompt(board, scene)
        pictures = [{"tag": tag, **_media(storyboard_id, path, picture=True)}
                    for path, tag in zip([*cast_images, *media["ref_images"]], tags)]
    previous_ending = None
    previous_video = None
    if index > 0:
        prev_scene = board["scenes"][index - 1]
        prev_take = sb.active_take(board, prev_scene)
        prev_path = prev_take.get("video") if isinstance(prev_take, dict) else None
        if prev_take and prev_path and Path(prev_path).is_file():
            previous_ending = _previous_ending_url(storyboard_id, scene["id"], prev_take["id"])
            previous_video = file_url(storyboard_id, prev_path)
    return {
        "id": scene["id"], "number": index + 1, "title": scene["title"], "prompt": scene["prompt"],
        "seconds": round(added_raw, 1) if sb.is_media(scene) else scene["seconds"],
        "link": scene["link"], "flow": flow, "overlap": int(scene["overlap"]),
        "seed": int(scene["seed"]), "takes_per_run": int(scene["takes_per_run"]), "cast": list(scene["cast"]),
        "silent_acting": bool(scene.get("silent_acting", False)),
        "silent_acting_strength": round(float(scene.get("silent_acting_strength", DEFAULT_SILENT_ACTING_STRENGTH)), 2),
        "mode": media["mode"], "runs_as": sb.runs_as(board, index), "effective_mode": spec["h3_mode"], "state": state,
        "backend_routing": _scene_backend_routing(board, index, runtime),
        "state_label": "Needs input" if state == sb.DRAFT and own else sb.STATE_NAMES[state],
        "previous_done": (not flow) or states[index - 1] == sb.DONE,
        "summary": scene_summary(board, index), "context": _context(board, index, flow),
        "issues": issues, "diagnostics": list(diagnostics or ()), "hint": _prompt_hint(index, scene, media, flow), "added": _added(board, index, scene, flow),
        "added_seconds": max(added_raw, 0.5),
        "start_seconds": round(start_seconds, 2),
        "end_seconds": round(start_seconds + added_raw, 2),
        "previous_ending": previous_ending,
        "previous_video": previous_video,
        "tags": tags, "pictures": pictures,
        "first_image": _media(storyboard_id, media["first_image"], picture=True) if media["first_image"] else None,
        "last_image": _media(storyboard_id, media["last_image"], picture=True) if media["last_image"] else None,
        "ref_images": [_media(storyboard_id, path, picture=True) for path in media["ref_images"]],
        "ref_videos": [{**_media(storyboard_id, path), "poster": poster_url(path)} for path in media["ref_videos"]],
        "ref_audios": [_media(storyboard_id, path) for path in media["ref_audios"]],
        "takes": takes, "in_use": scene["in_use"],
        "approved_take": scene.get("approved_take"),
        "approved": bool(scene.get("approved_take") and scene.get("approved_take") == scene.get("in_use")),
        "outdated_reasons": sb.outdated_reasons(board, index, states) if state == sb.OUTDATED else [],
        "thumb": _thumb(storyboard_id, board, scene, media),
        "kind": sb.MEDIA if sb.is_media(scene) else "generated", "video": _video(storyboard_id, board, index, can_reshape),
    }


def translation_track_url(storyboard_id, take, language, texts):
    revision = f"{take.get('subtitle_revision', 0)}-{subtitles.translation_revision(texts)}"
    return (f"/storyboard/api/boards/{storyboard_id}/takes/{take['id']}/subtitles.vtt?"
            + urlencode({"translation": language, "v": revision}))


def _subtitle_tracks(storyboard_id, take):
    lines = subtitles.take_lines(take)
    source_kind = subtitles.subtitle_source(take)
    analyzed = "subtitles" in take
    if not lines:
        return {
            "subtitles": None,
            "subtitle_translations": {},
            "subtitle_source": source_kind,
            "subtitle_count": 0,
            "subtitle_analyzed": analyzed,
        }
    track = (f"/storyboard/api/boards/{storyboard_id}/takes/{take['id']}/subtitles.vtt"
             f"?v={take.get('subtitle_revision', 0)}")
    source = subtitles.source_digest(lines)
    translations = {
        language: translation_track_url(storyboard_id, take, language, record["texts"])
        for language, record in take.get("subtitle_translations", {}).items()
        if record["source"] == source
    }
    return {
        "subtitles": track,
        "subtitle_translations": translations,
        "subtitle_source": source_kind,
        "subtitle_count": len(lines),
        "subtitle_analyzed": analyzed,
    }


def _video(storyboard_id, board, index, can_reshape) -> dict[str, Any] | None:
    """A scene from Media: its clip, range, fit, the canvas it fits and its Fit preview frames."""
    scene = board["scenes"][index]
    if not sb.is_media(scene):
        return None
    width, height = sb.canvas(board["profile"])
    start, end = sb.video_range(scene)
    info = scene.get("video_info") or {}
    following = index + 1 < len(board["scenes"]) and sb.flows_from_previous(board, index + 1)
    item = {"fit": scene.get("fit", sb.RESIZE), "canvas": [width, height], "in": start, "out": end,
            "tail_frames": sb.TAIL_FRAMES, "min_seconds": round(sb.TAIL_FRAMES / sb.model.FPS, 3),
            "continued": following, "clip": None, "can_reshape": can_reshape}
    if scene.get("video"):
        item["clip"] = {**_media(storyboard_id, scene["video"]), "poster": poster_url(scene["video"]),
                        "width": info.get("width"), "height": info.get("height"),
                        "seconds": info.get("seconds"), "audio": bool(info.get("audio"))}
        if info.get("width") and info.get("height"):
            item["grid_size"] = [sb.model.on_grid(info["width"]), sb.model.on_grid(info["height"])]
        item["stills"] = {"first": still_url(storyboard_id, scene, "first"),
                          "last": still_url(storyboard_id, scene, "last")}
    return item


def board_payload(storyboard_id: str, board: dict[str, Any], *, runtime: Any = None) -> dict[str, Any]:
    rt = runtime if runtime is not None else RuntimeConfig.from_environment(Path(__file__).resolve().parents[2])
    states = sb.scene_states(board)
    validation = sb.validate_board(board, allow_draft_prompts=True, include_media_review=False, check_files=False)
    by_scene = validation["by_scene"]
    continuations: dict[str, list[int]] = {}
    for number, scene in enumerate(board["scenes"], 1):
        source = board["takes"].get(scene["in_use"], {}).get("inputs", {}).get("source_take")
        if source is not None:
            continuations.setdefault(source, []).append(number)
    scenes = []
    elapsed = 0.0
    can_reshape = not sb.model.generated_takes(board)
    for index in range(len(board["scenes"])):
        added = max(0.0, sb.new_seconds(board, index))
        sid = board["scenes"][index]["id"]
        scenes.append(_scene(storyboard_id, board, index, states, continuations,
                             start_seconds=elapsed, added_raw=added, can_reshape=can_reshape,
                             diagnostics=by_scene.get(sid, ()), runtime=rt))
        elapsed += added
    done = states.count(sb.DONE)
    tela_avail, tela_hw_reason = tela_hardware_available(rt)
    return {
        "id": storyboard_id, "name": board["name"], "settings": sb.profile_summary(board["profile"]),
        "h3_backend": {
            "mode": get_h3_backend_mode(rt),
            "choices": [{"label": label, "value": val} for label, val in H3_BACKEND_CHOICES],
            "tela_available": tela_avail,
            "hardware_note": tela_hw_reason,
            "tela_scenes": sum(
                1 for sc in scenes
                if (sc.get("backend_routing") or {}).get("active_backend") == "tela"
                and not (sc.get("backend_routing") or {}).get("blocked")
            ),
            "comfy_scenes": sum(
                1 for sc in scenes
                if (sc.get("backend_routing") or {}).get("active_backend") == "comfyui"
            ),
            "blocked_scenes": sum(
                1 for sc in scenes
                if (sc.get("backend_routing") or {}).get("blocked")
            ),
            "fallback_reasons": list(dict.fromkeys(
                str((sc.get("backend_routing") or {}).get("reason") or "").strip()
                for sc in scenes
                if (sc.get("backend_routing") or {}).get("active_backend") == "comfyui"
                and (sc.get("backend_routing") or {}).get("reason")
            )),
            "capabilities": {k: list(v) for k, v in TELA_CAPABILITIES.items()},
        },
        "canvas": sb.canvas(board["profile"]),
        "auto_subtitles": board.get("auto_subtitles", False),
        "auto_score": bool(board.get("auto_score", False)),
        "subtitle_language": board.get("subtitle_language", subtitles.TARGET_LANGUAGES[0]),
        "subtitle_options": subtitles.SubtitleExportOptions.from_request(board.get("subtitle_options")).to_dict(),
        "total": clock(elapsed), "done": done, "pending": len(states) - done,
        "approved_count": sum(1 for sc in scenes if sc.get("approved")),
        "preflight": {
            "ok": validation["ok"],
            "summary": validation["summary"],
            "diagnostics": validation["diagnostics"],
        },
        "queue": list(board["queue"]), "scenes": scenes, "generated": bool(board["takes"]),
        "cast": [{**_media(storyboard_id, member["image"], picture=True), "name": member["name"]}
                 for member in board["cast"]],
        "versions": [
            {
                "id": version["id"],
                "label": version["label"],
                "created": version.get("created"),
                "scenes": len(version.get("scenes") or ()),
            }
            for version in reversed(board["versions"])
        ],
        "take_note": TAKE_NOTE,
    }
