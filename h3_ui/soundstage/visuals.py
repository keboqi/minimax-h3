"""The illustrated video from a Soundstage mix: plan shots, draw them, then play or render them.

Drawing keeps a web copy of each image with its time on the mix (the *stills*), which the page
slides along the mix as it plays. The video itself is rendered from those stills only when it is
saved to Media, since encoding takes a while and the file is large to load.
"""

from dataclasses import dataclass, field
import hashlib
import inspect
from typing import Any, Callable
import json
import re
from collections import OrderedDict
from itertools import count
from pathlib import Path
from math import ceil
from shutil import copyfile, which
from threading import Lock
from uuid import uuid4

import gradio as gr

from h3_app.capabilities import engines_for_task
from h3_app.hosted_image import API_IMAGE_ENGINES, HOSTED_IMAGE_PROVIDERS
from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL, QWEN_EDIT_SIZE_MATCH
from h3_app.burned_subtitles import Line, ass_subtitles, word_pieces
from h3_app.soundstage.visual_plan import (ORIENTATIONS, adapt_character_prompt, compile_plan, parenthesis_end,
                                      plan_art_style, sheet_prompt, shot_cap, subjects)
from h3_app.soundstage.visuals import (
    TRANSITIONS,
    TRANSITION_FADE_FRAMES,
    TRANSITION_LABELS,
    shot_transition,
    still_transition,
    FPS,
    STILLS_QUALITY,
    STILLS_RECORD,
    STILL_METADATA_FIELDS,
    VIDEO_SIZES,
    Shot,
    carry_shot_assets,
    chosen_shots,
    claim_plan,
    keep_stills,
    kept_portraits,
    legacy_art_style,
    match_stills,
    orientation_of,
    plan_path,
    plan_satisfies_limit,
    plan_shots_for,
    portrait_keys,
    portrait_prompts,
    portrait_version,
    prompt_key,
    read_plan,
    resolve_character_seed_portraits,
    read_stills,
    rebind_stills,
    render_video,
    retime_stills,
    save_plan,
    shot_status,
    still_metadata,
    stills_dir,
    stills_shots,
    write_plan,
)
from h3_app.errors import H3Error
from h3_app.provenance import read_snapshot, write_snapshot
from h3_ui.soundstage.effects_export import EffectScene, capture_frames, render_stage_video
from h3_ui.soundstage.result_view import timeline_data
from h3_ui.soundstage.stage_video import ILLUSTRATED_FAMILY
from h3_ui.soundstage.visual_styles import (CUSTOM_STYLE, DEFAULT_STYLE, PRESETS, SETTING_DETAIL, SLIDE_STYLES,
                                       STYLE_GROUPS, STYLE_PRESETS, STYLE_PREVIEWS, STYLE_USES,
                                       preset_for, reference_direction)
from h3_ui.image_controller import GENERATION_OPTIONS, reference_limit, reference_tag

_PRESETS = PRESETS
_still_metadata = still_metadata


# Images finished by an export that failed or was stopped, by export fingerprint:
# {"portraits": {key: path}, "shots": [path, ...]}. A retry with the same mix, plan, model
# and settings resumes after them.
_FINISHED: OrderedDict[str, dict] = OrderedDict()
_FINISHED_LOCK = Lock()
_FINISHED_LIMIT = 8
PLAN_TICK = 3  # Seconds between planning status updates.
PLAN_TIMEOUT = 300  # Seconds before planning gives up on the writer.
# Widescreen sizes on each model's grid, so stills fill the 1280x720 video without bars.
_WIDESCREEN = {"qwen": (1664, 928), "h3": (1664, 928), "flux3": (1344, 768),
               "moss_image": (1344, 768), "fibo2": (1344, 768), "ming_image": (1344, 768),
               "nemotron_image": (1360, 768), "ideogram46": (1344, 768), "gpt_image": (1920, 1088)}


PORTRAIT_SIZE = 1024


def export_key(result_name, plan, engine, use_references, captured):
    data = json.dumps([result_name, plan, engine, bool(use_references), captured],
                      sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def finished_images(key):
    with _FINISHED_LOCK:
        images = _FINISHED.setdefault(key, {"portraits": {}, "shots": []})
        _FINISHED.move_to_end(key)
        while len(_FINISHED) > _FINISHED_LIMIT:
            _FINISHED.popitem(last=False)
        return images


def _size(engine, captured, width, height):
    """Draw at exactly this size; edits too, instead of following a reference's shape."""
    if engine == "h3":
        captured.update(image__width=width, image__height=height, image__edit_size=QWEN_EDIT_SIZE_MANUAL)
    elif engine == "gpt_image":
        gpt_width, gpt_height = (1088, 1920) if height > width else (1920, 1088)
        captured.update(gpt_image__width=gpt_width, gpt_image__height=gpt_height)
    elif engine in HOSTED_IMAGE_PROVIDERS:
        ratio = "1:1" if width == height else ("9:16" if height > width else "16:9")
        captured[f"{engine}__aspect_ratio"] = ratio
        captured[f"{engine}__match_first_aspect"] = False
    else:
        captured.update({f"{engine}__width": width, f"{engine}__height": height})
        if engine in ("qwen", "flux3", "ideogram46"):
            captured[f"{engine}__edit_size"] = QWEN_EDIT_SIZE_MANUAL


def widescreen(engine, captured, orientation="landscape"):
    """One image per request at a 16:9 size (9:16 for ``portrait``), whatever the Image tab is set to."""
    captured.update(qwen__batch_count=1, qwen__batch_edit_inputs=False, moss_image__layout="", flux3__layout="",
                    qwen__output_resolution_1k=None, qwen__output_resolution_2k=None, gpt_image__batch_count=1,
                    ideogram46__batch_count=1,
                    **{f"{name}__batch_count": 1 for name in HOSTED_IMAGE_PROVIDERS})
    if engine == "nano_banana":
        captured.update(nano_banana__task="standard", nano_banana__background="auto")
    width, height = _WIDESCREEN.get(engine, (1344, 768))
    _size(engine, captured, *((height, width) if orientation == "portrait" else (width, height)))


_OCCLUDED_FACE_STATE = re.compile(
    r"\b(?:silhouette(?:d)?|in\s+silhouette|from\s+behind|seen\s+from\s+behind|back\s+turned|"
    r"back\s+to\s+(?:the\s+)?(?:camera|viewer)|facing\s+away|hands?\s+only|"
    r"only\s+(?:his|her|their)\s+hands?|feet\s+only|shadow\s+only|cast\s+shadow)\b"
    r"|(?:背影|剪影|背对(?:镜头|画面|观众)?|仅见双手|双手特写|只见双手|只见手|仅有影子)",
    flags=re.IGNORECASE,
)


def visible_face_references(shot):
    """Keep portrait matching only for characters whose shot state does not explicitly hide their face."""
    tagged = shot.tagged or ""
    if not tagged:
        return shot.references
    kept = []
    for key in shot.references:
        states = []
        for match in re.finditer(rf"{re.escape(key)}\u27e6{re.escape(key)}\u27e7\s*\(", tagged):
            end = parenthesis_end(tagged, match.end() - 1)
            state = ""
            if end is not None:
                body = tagged[match.end():end - 1]
                pos = 0
                while pos < len(body):
                    if body[pos] == ";":
                        state = body[pos + 1:]
                        break
                    if body[pos] in "(\uff08":
                        pos = parenthesis_end(body, pos) or len(body)
                    else:
                        pos += 1
                # A nested subject's state describes that subject's face.
                while nested := re.search(r"\u27e7\s*\(", state):
                    stop = parenthesis_end(state, nested.end() - 1)
                    if stop is None:
                        break
                    state = state[:nested.start()] + state[stop:]
            states.append(state)
        if states and all(_OCCLUDED_FACE_STATE.search(state) for state in states):
            continue
        kept.append(key)
    return tuple(kept)


def character_match_request(engine, scene, portraits, shot, captured):
    """A bounded identity edit, without re-captioning the scene or asking for a style render.

    Qwen's matching canvas must track the first reference, including its latent dimensions.
    A native enhancer is useful for an open-ended draft, but must not expand this local edit.
    Other sampling settings remain exactly those selected on the Image page.
    """
    count = len(portraits) + 1
    scene_tag = reference_tag(engine, 1, count) or "the first image"
    lines = [f"In {scene_tag}, change only the depicted characters' facial identity, hairstyle and outfit "
             "design to match the following portrait references. Keep each person's current pose, "
             "expression, gaze and position."]
    for position, key in enumerate(portraits, 2):
        tag = reference_tag(engine, position, count) or f"(reference image {position})"
        # Use only this person's anchor to identify the edit target. Full shot text also describes
        # walls, rain, light and materials, turning preservation into a second scene-generation brief.
        anchor = re.search(rf"{re.escape(key)}⟦{re.escape(key)}⟧\s*\(([^;)]+)", shot.tagged or "")
        target = anchor.group(1).strip() if anchor else key
        lines.append(f"For {target}, use {tag} for facial identity, hairstyle and outfit design only.")
    lines += [f"Preserve {scene_tag}'s background, objects, composition, lighting, colors, rendering style "
              "and level of surface detail unchanged. Render the adjusted characters in that same style "
              "and lighting; do not copy the portraits' background or shading.",
              "Keep the existing number of people. No added figures, panels or insets."]
    options = dict(captured)
    if engine == "qwen":
        options.update(qwen__edit_size=QWEN_EDIT_SIZE_MATCH, qwen__reference_resolution=0,
                       qwen__output_resolution_1k=None, qwen__output_resolution_2k=None,
                       qwen__prompt_enhancer="Off")
    elif engine == "gpt_image":
        options["gpt_image__match_first_aspect"] = True
    elif engine in HOSTED_IMAGE_PROVIDERS:
        options[f"{engine}__match_first_aspect"] = True
    return "\n".join(lines), [scene, *portraits.values()], options


def match_characters(controller, engine, scene, portraits, shot, captured, *, record=None):
    """Repaint a finished scene's characters from their portraits, keeping everything else.

    The scene is the first input, so an edit model that leans toward its input keeps the scene's
    composition; the portraits only steer faces, hair and outfits. Each portrait's tag (<image2>,
    <Picture 2>...) is bound to its character's anchor, without re-describing the rest of the scene.
    """
    prompt, references, options = character_match_request(engine, scene, portraits, shot, captured)
    if record is not None:
        option_names = (
            ("models", "endpoints", "use_failback", "quality", "width", "height", "seed", "match_first_aspect")
            if engine == "gpt_image"
            else tuple(name for name, _ in GENERATION_OPTIONS.get(engine, ()))
        )
        record.update(
            prompt=prompt,
            references=[Path(path).name for path in references],
            settings={name: options[f"{engine}__{name}"] for name in option_names if f"{engine}__{name}" in options},
        )
    return controller.generate(engine, "Image edit", prompt, references, options)


def _stream(updates, label):
    """Relay one image request's progress; return the image path it produced."""
    path, message = None, "No image returned."
    for result, message in updates:
        if message.startswith("Error:"):
            raise H3Error(f"{label} failed. {message}")
        yield gr.skip(), f"{label} · {message}"
        if result:
            path = result[0] if isinstance(result, list) else result
    if not path or not Path(path).is_file():
        raise H3Error(f"{label} failed. {message}")
    return path


def _parallel_images(tasks, captured, engine="gpt_image"):
    """Stream independent API jobs; publish results only on the calling thread."""
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from queue import Queue, Empty
    from threading import Event
    from h3_app.gpt_image import (DEFAULT_GPT_IMAGE_MODELS, gpt_image_credentials,
                                  gpt_image_max_concurrency, normalize_gpt_image_models)
    from h3_app.jobs import check_cancelled

    if engine == "gpt_image":
        models = normalize_gpt_image_models(captured.get("gpt_image__models") or DEFAULT_GPT_IMAGE_MODELS)
        endpoints = captured.get("gpt_image__endpoints")
        if endpoints is None:
            endpoints = bool(captured.get("gpt_image__use_failback"))
        workers = gpt_image_max_concurrency(models, endpoints,
                                            credentials=gpt_image_credentials())
    else:
        models = ()
        workers = HOSTED_IMAGE_PROVIDERS[engine].requests_per_minute
    events, stop = Queue(), Event()

    def run(index, task):
        iterator = None
        try:
            if engine == "gpt_image":
                options = {**captured, "gpt_image__models": (models[index % len(models)],),
                           "gpt_image__batch_count": 1}
            else:
                options = {**captured, f"{engine}__batch_count": 1}
            iterator = task(options)
            while not stop.is_set():
                check_cancelled()
                try:
                    update = next(iterator)
                except StopIteration as done:
                    events.put((index, True, done.value))
                    return
                events.put((index, False, update))
        except BaseException as exc:
            events.put((index, True, exc))
        finally:
            if iterator is not None:
                iterator.close()

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="soundstage-image")
    try:
        for index, task in enumerate(tasks):
            pool.submit(copy_context().run, run, index, task)
        pending, errors = len(tasks), []
        while pending:
            check_cancelled()
            try:
                index, done, value = events.get(timeout=0.25)
            except Empty:
                continue
            if isinstance(value, BaseException):
                errors.append(value)
                pending -= 1
                continue
            if done:
                pending -= 1
            yield index, done, value
        if errors:
            raise errors[0]
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _generate_character_portrait(controller, engine, key, prompt, seed_spec, square, label):
    """Generate or adapt a character portrait, conditioning on an existing character image when available."""
    if isinstance(seed_spec, dict) and seed_spec.get("path") and Path(seed_spec["path"]).is_file():
        seed_path = str(seed_spec["path"])
        if not seed_spec.get("adapt_style", True):
            yield gr.skip(), f"{label} · Reused existing character"
            return seed_path
        ref_tag = reference_tag(engine, 1, 1) or "the reference image"
        adapt_prompt = adapt_character_prompt(
            key,
            seed_spec.get("anchor") or key,
            seed_spec.get("art_style"),
            seed_spec.get("direction") or "",
            ref_tag=ref_tag,
        )
        return (yield from _stream(
            controller.generate(engine, "Image edit", adapt_prompt, [seed_path], square),
            f"{label} · Adapting existing character",
        ))
    return (yield from _stream(controller.generate(engine, "Text to image", prompt, [], square), label))


def illustrate_shots(controller, engine, shots, captured, use_references, finished=None, portraits=None,
                     orientation="landscape", *, on_shot=None, seed_portraits=None):
    if engine not in API_IMAGE_ENGINES:
        return (yield from _illustrate_shots_serial(controller, engine, shots, captured, use_references,
                                                    finished, portraits, orientation, on_shot=on_shot,
                                                    seed_portraits=seed_portraits))
    finished = {"portraits": {}, "shots": []} if finished is None else finished
    drawn = finished.setdefault("portraits", {})
    details = finished.setdefault("shot_details", {})
    done = finished.setdefault("shots", [])
    portraits = portraits or {}
    seed_portraits = seed_portraits or {}
    options = dict(captured)
    widescreen(engine, options, orientation)
    limit = reference_limit(engine, options.get("qwen__turbo_variant", "Off")) if use_references else 0
    slots = max(0, limit - 1)
    cast = list(dict.fromkeys(key for shot in shots for key in visible_face_references(shot) if key in portraits)) if slots else []
    missing = [key for key in cast if not drawn.get(key) or not Path(drawn[key]).is_file()]

    def portrait_task(key):
        def task(values):
            _size(engine, values, PORTRAIT_SIZE, PORTRAIT_SIZE)
            return (yield from _generate_character_portrait(
                controller, engine, key, portraits[key], seed_portraits.get(key), values, f"Portrait · {key}",
            ))
        return task

    if missing:
        for index, complete, value in _parallel_images([portrait_task(key) for key in missing], options, engine=engine):
            if complete:
                drawn[missing[index]] = value
            else:
                yield value

    def shot_task(index):
        def task(values):
            local = {"portraits": dict(drawn), "shots": [], "shot_details": {}}
            if index < len(done) and done[index] and Path(done[index]).is_file():
                local["shots"] = [done[index]]
                local["shot_details"] = {0: details.get(index, {})}
            return (yield from _illustrate_shots_serial(controller, engine, [shots[index]], values,
                                                        use_references, local, portraits, orientation))
        return task

    images, records = [None] * len(shots), [None] * len(shots)
    for index, complete, value in _parallel_images([shot_task(i) for i in range(len(shots))], options, engine=engine):
        if not complete:
            yield value[0], str(value[1]).replace("Shot 1 of 1", f"Shot {index + 1} of {len(shots)}")
            continue
        paths, shot_records, _ = value
        images[index], records[index] = paths[0], shot_records[0]
        while len(done) <= index:
            done.append(None)
        done[index] = paths[0]
        details[index] = {key: item for key, item in records[index].items() if key in STILL_METADATA_FIELDS}
        if on_shot is not None:
            record = on_shot(index, paths[0], records[index])
            yield str(record), f"Shot {index + 1} of {len(shots)} · Ready"
    return images, records, {key: Path(drawn[key]).name for key in cast}


def _illustrate_shots_serial(controller, engine, shots, captured, use_references, finished=None, portraits=None,
                     orientation="landscape", *, on_shot=None, seed_portraits=None):
    """Draw every scene from its text, then match its characters to their portraits.

    ``portraits`` maps character keys to portrait prompts; only characters some shot shows are drawn,
    once, before any scene. Locations and props stay in the scene text: an edit model handed a location
    or a multi-view sheet as a starting point copies it instead of composing a new scene.
    ``finished`` holds images from an earlier attempt at the same export; existing files are reused,
    and each new image is recorded so a later retry can resume after it.
    ``on_shot`` publishes each completed shot before drawing the next, returning its record path.
    """
    finished = {"portraits": {}, "shots": []} if finished is None else finished
    finished.setdefault("portraits", {})
    shot_details = finished.setdefault("shot_details", {})
    widescreen(engine, captured, orientation)
    limit = reference_limit(engine, captured.get("qwen__turbo_variant", "Off")) if use_references else 0
    slots = max(0, limit - 1)  # The scene itself takes the first input.
    portraits = portraits or {}
    seed_portraits = seed_portraits or {}
    cast = list(dict.fromkeys(key for shot in shots for key in visible_face_references(shot) if key in portraits))
    drawn = {}
    if slots:
        square = {**captured}
        _size(engine, square, PORTRAIT_SIZE, PORTRAIT_SIZE)
        for number, key in enumerate(cast, 1):
            label = f"Portrait {number} of {len(cast)} · {key}"
            saved = finished["portraits"].get(key)
            if saved and Path(saved).is_file():
                drawn[key] = saved
                yield gr.skip(), f"{label} · Reused"
                continue
            yield gr.skip(), label
            drawn[key] = yield from _generate_character_portrait(
                controller, engine, key, portraits[key], seed_portraits.get(key), square, label,
            )
            finished["portraits"][key] = drawn[key]
    shot_records = []
    versions = {name: portrait_version(path) for name, path in drawn.items()}
    images = []
    done = finished["shots"]
    for index, shot in enumerate(shots):
        who = {key: drawn[key] for key in visible_face_references(shot) if key in drawn}
        who = dict(list(who.items())[:slots])
        label = f"Shot {index + 1} of {len(shots)}"
        details = {}
        if index < len(done) and done[index] and Path(done[index]).is_file():
            path = done[index]
            details = shot_details.get(index, {})
            yield gr.skip(), f"{label} · Reused from the interrupted export"
        else:
            shot_details.pop(index, None)
            yield gr.skip(), label
            path = yield from _stream(controller.generate(engine, "Text to image", shot.prompt, [], captured), label)
            if who:
                draft, label = path, f"{label} · Matching " + ", ".join(who)
                details = {"draft": str(draft), "matching": {}}
                path = yield from _stream(
                    match_characters(controller, engine, draft, who, shot, captured,
                                     record=details["matching"]), label)
                details["matching"]["output"] = Path(path).name
                try:
                    from h3_app.soundstage import visual_decision

                    qc = visual_decision.verify_character_matches(draft, path, who)
                    if qc is not None:
                        details["matching"]["decision_qc"] = qc
                except Exception:
                    pass
                snapshot = read_snapshot(path) if engine == "qwen" else None
                if snapshot:
                    details["matching"].update(job_id=snapshot.get("job_id"),
                                               effective_settings=snapshot.get("settings", {}))
            while len(done) <= index:
                done.append(None)
            done[index] = path
            shot_details[index] = details
        images.append(path)
        shot_records.append({"first_frame": shot.first, "frames": shot.frames, "dissolve": shot.dissolve,
                             "image": Path(path).name, "draft": None, "characters": list(who),
                             "portrait_versions": {name: versions[name] for name in who}, **details})
        if on_shot is not None:
            record = on_shot(index, path, shot_records[-1])
            yield str(record), f"Shot {index + 1} of {len(shots)} · Ready"
    portrait_records = {key: Path(path).name for key, path in drawn.items()}
    return images, shot_records, portrait_records


def load_mix(deps, result_name):
    """A Sound Stage mix by its file name, and its settings snapshot."""
    if not result_name:
        raise H3Error("Generate speech before exporting an illustrated video.")
    audio = Path(deps.resolve_result(Path(result_name).name))
    snapshot = read_snapshot(audio) or {}
    if snapshot.get("family") != SOUNDSTAGE_FAMILY or not audio.is_file():
        raise H3Error("The saved Sound Stage mix could not be found.")
    return audio, snapshot["settings"]


def burned_subtitles(audio, size, orientation="landscape", resolution="720p", *,
                     box_opacity: float | None = None,
                     project_data: dict | None = None,
                     video_cfg: dict | None = None) -> str | None:
    """The mix's lines as an ASS script at ``size`` percent, as the page's video preview shows them,
    each aligned word lighting up as it is spoken; None when the mix has no timed lines."""
    from h3_app.soundstage.visuals import video_size_for

    width, height = video_size_for(orientation, resolution)
    mix_settings = (read_snapshot(Path(audio)) or {}).get("settings") or {}
    if project_data is not None:
        from .page_common import timeline_payload
        from .page_subtitles import build_soundstage_rich_lines

        tl = timeline_payload(mix_settings)
        cfg = video_cfg or {}
        rich_lines = build_soundstage_rich_lines(tl.get("lines") or [], project_data, cfg, portrait=height > width)
        if not rich_lines:
            return None

        def _to_pieces(text: str, words_obj):
            if not words_obj:
                return None
            if isinstance(words_obj, dict) and isinstance(words_obj.get("items"), list):
                return (
                    str(words_obj.get("lead") or ""),
                    [(str(w["text"]), float(w["start"]), float(w["end"])) for w in words_obj["items"]],
                )
            return word_pieces(text, words_obj)

        lines = [
            Line(item.get("speaker"), item["text"], float(item["start"]), float(item["end"]),
                 _to_pieces(item["text"], item.get("words")))
            for item in rich_lines
        ]
        below_items = [item["secondary"] for item in rich_lines if isinstance(item.get("secondary"), dict) and item["secondary"].get("text")]
        below = (
            [
                Line(None, sec["text"], float(sec["start"]), float(sec["end"]),
                     _to_pieces(sec["text"], sec.get("words")))
                for sec in below_items
            ]
            if below_items else None
        )
        sec_size = int(cfg.get("subtitle_secondary_size") or 78)
        return ass_subtitles(
            lines, width=width, height=height, size=size, below=below,
            box_opacity=box_opacity, secondary_scale=sec_size / 100.0,
        )

    entries, words, _tones, _sounds = timeline_data(mix_settings)
    lines = [Line(speaker, text, start, end, word_pieces(text, line_words))
             for (speaker, text, start, end), line_words in zip(entries, words)]
    return ass_subtitles(lines, width=width, height=height, size=size, box_opacity=box_opacity) if lines else None


def render_stills(audio, root, subtitles: int = 0, *, scene: EffectScene | None = None, progress=None,
                  status=None, soundtrack=None, music=None, resolution: str = "720p", orientation: str = "landscape",
                  duration: float = 0.0, stopped=None, box_opacity: float | None = None,
                  project_data: dict | None = None, video_cfg: dict | None = None):
    """Render the video from the mix's stills / HyperFrames, beside the mix, and record it so it shows in Media.

    ``subtitles`` is the burned-in subtitles' size in percent, or 0 for none. ``scene`` provides
    the player's stills, HyperFrames, optional videos, and cues when browser-stage rendering is needed.
    """
    from h3_app.soundstage.results import lossless_master_for
    from h3_app.soundstage.visuals import EXPORT_STOPPED, resolution_of, video_size_for

    audio = Path(audio)
    record = read_stills(audio, root)
    if record is None and scene is None:
        raise H3Error("Draw the images first: the video is rendered from them.")
    if record is not None and scene is not None and scene.stills_revision != record["revision"]:
        raise H3Error("The stills changed while preparing the video. Save to Media again.")
    if which("ffmpeg") is None:
        raise H3Error("Install FFmpeg to render an illustrated video.")
    folder = stills_dir(audio, root)
    if record is not None:
        shots, names = stills_shots(record)
        resolved_orientation = orientation_of(record.get("orientation"))
        images_by_name = {name: folder / name for name in names}
        images = [folder / name for name in names]
        total_frames = sum(shot.frames for shot in shots)
    else:
        resolved_orientation = orientation_of(orientation)
        shots = []
        for idx, item in enumerate(scene.shots):
            start_f = round(float(item["start"]) * FPS)
            end_f = round(float(item["end"]) * FPS)
            shots.append(Shot(start_f, max(1, end_f - start_f), idx > 0 and item.get("transition") != "cut",
                              "", item.get("beat") or "", id=item.get("shot_id") or "",
                              transition=str(item.get("transition") or "cut"), mode=str(item.get("mode") or "motion")))
        images_by_name = {}
        images = []
        total_frames = max(sum(shot.frames for shot in shots), ceil(float(duration or 0) * FPS))
    resolved_res = resolution_of(resolution)
    dialogue_rendered_on_stage = bool(
        scene is not None
        and isinstance(scene.dialogue, dict)
        and scene.dialogue.get("subtitles")
    )
    script = (
        None
        if dialogue_rendered_on_stage
        else (
            burned_subtitles(
                audio, subtitles, resolved_orientation, resolved_res,
                box_opacity=box_opacity, project_data=project_data, video_cfg=video_cfg,
            )
            if subtitles else None
        )
    )
    size = video_size_for(resolved_orientation, resolved_res)
    options = {}
    effective_soundtrack = soundtrack or lossless_master_for(audio)
    if effective_soundtrack:
        options["soundtrack"] = effective_soundtrack
    if scene is not None:
        # Map each scene shot to its still image path (or None for pure HyperFrame motion shots).
        scene_images = []
        still_idx = 0
        for s in scene.shots:
            url = str(s.get("url") or "")
            fname = None
            if "file=" in url:
                from urllib.parse import parse_qs, urlsplit
                fname = (parse_qs(urlsplit(url).query).get("file") or [None])[0]
            if fname and fname in images_by_name:
                scene_images.append(images_by_name[fname])
            elif s.get("mode") == "motion" or not url:
                scene_images.append(None)
            elif still_idx < len(images):
                scene_images.append(images[still_idx])
                still_idx += 1
            else:
                scene_images.append(None)

        def encoded_stage_video(workspace):
            return render_stage_video(
                workspace, scene.shots, scene.sounds, scene_images, size,
                total_frames, progress, stopped=stopped,
                stills_folder=folder, output_dir=Path(root),
                dialogue=scene.dialogue, status=status,
            )

        def frame_batches(workspace):
            return capture_frames(
                workspace, scene.shots, scene.sounds, scene_images, size,
                total_frames, progress, stopped=stopped,
                stills_folder=folder, output_dir=Path(root),
                dialogue=scene.dialogue,
                stream_bytes=True, status=status,
            )

        options["encoded_video"] = encoded_stage_video
        options["frame_batches"] = frame_batches
    token = EXPORT_STOPPED.set(stopped)
    try:
        video = render_video(audio, shots, images, audio.parent, subtitles=script, size=size, **options)
    finally:
        EXPORT_STOPPED.reset(token)
    dialogue_meta = {}
    if scene is not None and isinstance(scene.dialogue, dict):
        avatar_size = scene.dialogue.get("avatar_size")
        dialogue_opacity = scene.dialogue.get("dialogue_opacity")
        dialogue_meta = {
            "subtitle_style": scene.dialogue.get("subtitle_style") or "cinema",
            "avatar_hold": scene.dialogue.get("avatar_hold", 18),
            "avatar_size": int(50 if avatar_size is None else avatar_size),
            "dialogue_opacity": int(30 if dialogue_opacity is None else dialogue_opacity),
        }
    write_snapshot(video, {"family": ILLUSTRATED_FAMILY, "settings": {
        **((record or {}).get("details") or {}), "source": audio.name,
        "stills": record["revision"] if record else (scene.stills_revision if scene else None),
        "subtitles": subtitles, "effects_revision": scene.revision if scene else None,
        "export_resolution": resolved_res,
        **dialogue_meta,
        **(music or {})}})
    return video


def draw_stills(controller, deps, result_name, engine, style, limit, use_references, orientation, *values,
                only=None, mix=None, project_data=None):
    """Draw a mix's saved shot plan in ``style`` and ``orientation`` and keep the images as its stills;
    yields (record or skip, status).

    ``only`` limits the drawing to some shots (see ``chosen_shots``). The others keep the image
    already drawn for their time on the mix, and kept portraits drawn from the same prompt are
    reused, so a redrawn shot's characters match the rest.
    """
    audio, settings = mix if mix is not None else load_mix(deps, result_name)
    saved = read_plan(audio, limit)
    if saved is None:
        raise H3Error("This mix has no shot plan for the current Minimum shots yet. "
                      "Click Plan shots, or paste a plan from another chat model, then draw.")
    orientation = orientation_of(orientation)
    duration = settings["duration"]
    root = deps.runtime_config().output_dir
    shots = plan_shots_for(saved, duration, style, orientation)
    record = read_stills(audio, root)
    stills = match_stills(shots, record)
    picked = chosen_shots(shots, stills, only)
    protected = set((project_data or {}).get("protected_shots") or [])
    if protected:
        picked = [i for i in picked if (shots[i].id or f"shot_{i + 1}") not in protected]
        if not picked:
            raise H3Error("No unlocked shots need drawing.")
        only = picked  # Preserve previously drawn portraits during an otherwise full redraw.
    if not picked:
        raise H3Error("Every shot is already drawn from its current prompt.")
    captured = dict(zip(controller.fields, values, strict=True))
    key = export_key(result_name, [saved["plan"], style, orientation], engine, use_references, captured) + ":" \
        + ",".join(map(str, picked))
    prompts = portrait_prompts(saved, style)
    current = portrait_keys(saved, style)
    finished = finished_images(key)
    # Drawing some shots matches their characters to the kept portraits (drawn from the same looks);
    # drawing them all starts afresh, portraits too.
    previous_portraits = kept_portraits(record, root, audio)
    previous_versions = {name: portrait_version(path) for name, (path, _) in previous_portraits.items()}
    kept = {} if only in (None, "all") else dict(previous_portraits)
    for name, (path, _fingerprint) in kept.items():
        if _fingerprint in current.get(name, ()):
            finished["portraits"].setdefault(name, str(path))
    folder = stills_dir(audio, root)

    def publish(index, image, details):
        # Read the latest checkpoint: earlier publishes can replace the images' record, and
        # untouched shots must retain both their original prompt and their immutable files.
        current = match_stills(shots, read_stills(audio, root))
        selected = picked[index]
        kept_shots, kept_images, extras = [], [], []
        for position, (shot, still) in enumerate(zip(shots, current)):
            if position == selected:
                path = image
                extra = _still_metadata(details)
            elif still is not None:
                path = folder / still["image"]
                extra = _still_metadata(still, previous_versions=previous_versions)
                shot = Shot(shot.first, shot.frames, shot.dissolve, still.get("prompt") or "", shot.beat, id=shot.id)
            else:
                continue
            kept_shots.append(shot)
            kept_images.append(path)
            extras.append(extra)
        for name, path in finished["portraits"].items():
            if name in prompts and Path(path).is_file():
                # A reused legacy portrait keeps its fingerprint and file name: later
                # shots in this run still reference that same path.
                if name not in kept or Path(kept[name][0]) != Path(path):
                    kept[name] = (path, prompt_key(prompts[name]))
        return keep_stills(audio, root, kept_shots, kept_images, {
            "model": engine, "art_direction": style, "orientation": orientation, "visual_plan": saved["plan"],
            "keep_characters_consistent": use_references,
            "portraits": {name: Path(path).name for name, path in finished["portraits"].items()}},
            extras=extras, total_frames=ceil(duration * FPS), portraits=kept, orientation=orientation)

    seed_portraits = resolve_character_seed_portraits(
        saved, style, deps.runtime_config(), project_data=project_data,
    )
    yield from illustrate_shots(controller, engine, [shots[i] for i in picked], captured, use_references,
                                finished, prompts, orientation, on_shot=publish, seed_portraits=seed_portraits)
    stills_record = folder / STILLS_RECORD
    with _FINISHED_LOCK:
        _FINISHED.pop(key, None)  # A fresh drawing of the same settings draws new illustrations.
    drew = f"{len(picked)} image{'s' if len(picked) != 1 else ''}"
    yield str(stills_record), f"Drew {drew}. They play with the mix here; Save to Media renders the video."


VIDEO_INPUT_NAMES = ("result_name", "engine", "style", "max_shots", "use_visual_references", "orientation",
                     "only_shots")
# Previews keep the frame they were first drawn in, so changing a shot's frame line never redraws them.
PREVIEW_LINE = "Single widescreen 16:9 illustration of one moment. No text, captions, speech bubbles or lettering."
PREVIEW_INPUT_NAMES = ("engine", "presets")
PREVIEWS_RECORD = "previews.json"
_PREVIEWS_LOCK = Lock()


BUNDLED_PREVIEWS_ROOT = Path(__file__).resolve().parent / "style_previews"


def preview_prompt(name):
    """What a style preview draws: the preset's own scene in the preset's rendering."""
    return "\n".join([PREVIEW_LINE, STYLE_PRESETS[name], STYLE_PREVIEWS[name]])


def _validate_preview_engine(engine):
    if not re.fullmatch(r"[A-Za-z0-9_]+", str(engine or "")):
        raise H3Error("Unknown image model.")
    return str(engine)


def previews_dir(root, engine):
    """Where an image model's style previews are kept, shared by every project."""
    return Path(root) / ".soundstage" / "style_previews" / _validate_preview_engine(engine)


def bundled_previews_dir(engine):
    """Repository-bundled style previews for an image model, reused on fresh deployments."""
    return BUNDLED_PREVIEWS_ROOT / _validate_preview_engine(engine)


def _read_previews(folder):
    try:
        record = json.loads((folder / PREVIEWS_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _valid_previews(folder):
    from h3_app.soundstage.effect_cache import dir_file_names

    record = _read_previews(folder)
    if not record:
        return {}
    existing = dir_file_names(folder)
    found = {}
    for name, item in record.items():
        if (name in STYLE_PRESETS and isinstance(item, dict) and item.get("prompt") == prompt_key(preview_prompt(name))
                and str(item.get("image") or "") in existing):
            found[name] = item["image"]
    return found


def preview_images(root, engine):
    """The image model's preview file for each preset, while drawn from the preset's current prompt."""
    try:
        bundled = bundled_previews_dir(engine)
        folder = previews_dir(root, engine)
    except H3Error:
        return {}
    found = _valid_previews(bundled)
    found.update(_valid_previews(folder))
    return found


def preview_file_path(root, engine, file):
    """Resolve a kept or bundled style preview file when the model's current record names it."""
    if not file:
        return None
    try:
        folder = previews_dir(root, engine)
        bundled = bundled_previews_dir(engine)
    except H3Error:
        return None
    runtime = _valid_previews(folder)
    merged = {**_valid_previews(bundled), **runtime}
    if file not in merged.values():
        return None
    if file in runtime.values():
        return folder / file
    return bundled / file


def keep_preview(root, engine, name, image, *, folder=None):
    """Keep a web copy of a drawn preview for the model, replacing the preset's earlier one."""
    from PIL import Image

    folder = previews_dir(root, engine) if folder is None else Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file = f"{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')}-{uuid4().hex[:8]}.jpg"
    with Image.open(image) as picture:
        picture.convert("RGB").save(folder / file, "JPEG", quality=STILLS_QUALITY, optimize=True)
    with _PREVIEWS_LOCK:  # Previews for one model can be drawn from several projects.
        record = _read_previews(folder)
        old = record.get(name)
        record[name] = {"image": file, "prompt": prompt_key(preview_prompt(name))}
        temporary = folder / f".{uuid4().hex[:8]}.tmp"
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(folder / PREVIEWS_RECORD)
    if isinstance(old, dict) and old.get("image"):
        (folder / str(old["image"])).unlink(missing_ok=True)
    return file


def chosen_previews(root, engine, presets):
    """The presets a preview drawing draws: ``missing`` (no current preview for the model) or a list of names."""
    if presets == "missing":
        drawn = preview_images(root, engine)
        return [name for name in STYLE_PRESETS if name not in drawn]
    if not isinstance(presets, list) or not presets or not all(name in STYLE_PRESETS for name in presets):
        raise H3Error("Pick style presets to preview.")
    return list(dict.fromkeys(presets))


def draw_previews(controller, deps, engine, presets, *values):
    """Draw a preview of each chosen preset with the model and keep it for later; yields (file or skip, status).

    Each preview is kept as soon as it is drawn, so an interrupted run keeps the ones it finished.
    """
    root = deps.runtime_config().output_dir
    names = chosen_previews(root, engine, presets)
    if not names:
        raise H3Error("Every style preset already has a preview for this image model.")
    captured = dict(zip(controller.fields, values, strict=True))
    widescreen(engine, captured)
    file = None
    if engine in API_IMAGE_ENGINES:
        completed = 0
        def task(name):
            def draw(options):
                return (yield from _stream(controller.generate(
                    engine, "Text to image", preview_prompt(name), [], options), f"Preview · {name}"))
            return draw

        for index, complete, value in _parallel_images([task(name) for name in names], captured, engine=engine):
            if complete:
                completed += 1
                file = keep_preview(root, engine, names[index], value)
                yield file, f"Previews {completed}/{len(names)} · {names[index]} · Kept"
            else:
                yield value[0], f"Previews {completed}/{len(names)} · {value[1]}"
        yield file, f"Drew {len(names)} style previews."
        return
    for number, name in enumerate(names, 1):
        label = f"Preview {number} of {len(names)} · {name}"
        yield gr.skip(), label
        path = yield from _stream(controller.generate(engine, "Text to image", preview_prompt(name), [], captured), label)
        file = keep_preview(root, engine, name, path)
        yield file, f"{label} · Kept"
    yield file, f"Drew {len(names)} style preview{'s' if len(names) != 1 else ''}."


@dataclass
class VideoExport:
    """What the Soundstage page needs to draw an illustrated video's images.

    ``settings`` holds each owner's Image tab values, captured when the studio loads or switches
    task; an owner the studio hasn't shown yet gets the Image tab's defaults.
    """

    controller: Any
    deps: Any
    generate: Callable
    engines: list
    settings: dict = field(default_factory=dict)
    preview: Callable | None = None  # Draws style previews: (engine, presets JSON, *Image tab values).
    h3_settings: Callable[[str], dict[str, Any]] | None = None  # Live MiniMax H3 tab settings per owner.
    h3_writer: Callable[[str], dict[str, Any]] | None = None  # Live MiniMax H3 prompt-writer settings per owner.

    def values(self, owner):
        captured = self.settings.get(owner) or {}
        return [captured.get(name, getattr(component, "value", None))
                for name, component in self.controller.fields.items()]


def video_export(controller, deps, triggers=()):
    """The drawing the Soundstage page runs for an illustrated video, with the Image tab's settings.

    ``triggers`` are the studio events (opening it, switching task) on which each owner's Image
    tab values are handed to the export, as Remake and Storyboard take the MiniMax H3 settings.
    """
    def generate(result_name, engine, style, limit, use_references, orientation, only, *values, mix=None, project_data=None):
        try:
            yield from draw_stills(controller, deps, result_name, engine, style, limit, use_references, orientation,
                                   *values, only=json.loads(only) if only else None, mix=mix, project_data=project_data)
        except H3Error as exc:
            raise gr.Error(str(exc)) from exc

    def preview(engine, presets, *values):
        try:
            yield from draw_previews(controller, deps, engine, json.loads(presets) if presets else "missing", *values)
        except H3Error as exc:
            raise gr.Error(str(exc)) from exc

    export = VideoExport(controller, deps, generate, [(item.label, item.id) for item in engines_for_task("Image")],
                         preview=preview)
    if triggers:
        names = list(controller.fields)

        def capture(*args):
            *values, request = args
            from h3_ui.job_admission import require_owner

            export.settings[require_owner(request)] = dict(zip(names, values, strict=True))

        capture.__signature__ = inspect.Signature([
            *(inspect.Parameter(f"value_{index}", inspect.Parameter.POSITIONAL_OR_KEYWORD) for index in range(len(names))),
            inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=gr.Request, default=None)])
        # Gradio injects the request from annotations; without this it passes None.
        capture.__annotations__ = {"request": gr.Request}
        gr.on(triggers=list(triggers), fn=capture, inputs=list(controller.fields.values()), outputs=None,
              queue=False, api_name=False, show_progress="hidden")
    return export
