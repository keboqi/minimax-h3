"""Shared Storyboard & MiniMax H3 production validation engine.

Used by both the Storyboard web editor (preflight + live prompt diagnostics) and
the ``storyboard-workshop`` CLI (``storyboard_sync.py validate``) so both surfaces
share one authoritative set of rules and structured diagnostics.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

from . import model as sb_model
from .text import SEPARATOR_LINE

BASE_FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
REF_FIELDS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)

_I2VA_HEADER_RE = re.compile(
    r"^For the target video,\s*at 0?0\.00 seconds into the target video,\s*"
    r"<Picture 1>\s*\(from \[Shot 1\]\)\s*is fully referenced\.$"
)
_FL2VA_HEADER_RE = re.compile(
    r"^How the reference pictures align with the target video\s*[—-]\s*"
    r"<?Picture 1>?\s*\(from \[?Shot 1\]?\)\s*aligns with the 0?0\.00-second mark of the target video;\s*"
    r"<?Picture 2>?\s*\(from \[?Shot (\d+)\]?\)\s*aligns with the (\d{1,2}\.\d{2})-second mark of the target video\.$"
)
_L2VA_HEADER_RE = re.compile(
    r"^How the reference pictures align with the target video\s*[—-]\s*"
    r"<?Picture 1>?\s*\(from \[?Shot (\d+)\]?\)\s*aligns with the (\d{1,2}\.\d{2})-second mark of the target video\.$"
)

_ABSTRACT_TERMS = (
    "内心感到痛苦", "十分开心", "满心欢喜", "烘托气氛", "烘托悲伤", "充满希望", "情绪激动", "内心百感交集",
    "feeling ecstatic", "deep emotional sorrow", "in high spirits",
    "creates a romantic atmosphere", "creates a tense atmosphere",
    "feels happy", "feels sad", "feeling depressed",
)
_UI_TEXT_TERMS = (
    "with english subtitles", "with subtitles", "add subtitles", "subtitle overlay",
    "带中英双语字幕", "带字幕", "底部字幕", "生成字幕", "ui overlay", "hud overlay", "watermark", "带水印",
)
_META_SPEECH_TERMS = (
    "not sample playback", "new source words", "after the last syllable",
    "delivered once", "no further speech", "no captions or unrequested lettering",
)
_KINETIC_DIALOGUE_TERMS = (
    "掐诀", "双手结印", "结印", "双手掐诀", "挥舞巨剑", "挥刀", "凌空翻滚", "暴射而出",
    "forming hand seals", "weaving mudras", "mudra seals", "sword swing",
    "violent somersault", "slashing blade",
)

_OFFSCREEN_VOICE_RE = re.compile(
    r"\b(?:off[\s-]?screen|off[\s-]?camera|voice[\s-]?over|narrat(?:or|ion|es|ing)|"
    r"inner\s+monologue|internal\s+monologue)\b|画外音|旁白|内心独白",
    re.I,
)
_ONSTAGE_CHARACTER_RE = re.compile(
    r"<Subject\s+\d+>|"
    r"\b(?:lips?|mouth|face|faces|eyes|gaze|character|characters|person|people|figure|figures|"
    r"man|woman|boy|girl|child|keeper|detective|soldier|pilot|doctor|actor|actress|"
    r"he|she|his|her|him|himself|herself)\b",
    re.I,
)


def _normalize_alnum(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or "").casefold())


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, max(0, pos)) + 1


def dialogue_entries(prompt: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    end = 0
    for match in re.finditer(r"<d>(?:\[([^\]]+)\])?(.*?)</d>", prompt, re.S):
        prefix = prompt[end : match.start()]
        speakers = re.findall(r"\(\s*(S[0-9]+)\s*\)", prefix)
        entries.append(
            {
                "text": match.group(2).strip(),
                "language": match.group(1) or "",
                "speaker": speakers[-1] if speakers else None,
                "prefix": prefix,
                "start": match.start(),
            }
        )
        end = match.end()
    return entries


def should_auto_enable_silent_acting(prompt: str, cast: list[str] | tuple[str, ...] = ()) -> bool:
    """True when every <d> line is off-screen/voiceover while character(s) are on stage."""
    entries = dialogue_entries(prompt)
    if not entries:
        return False
    for entry in entries:
        prefix = str(entry.get("prefix") or "")
        shot_split = re.split(r"\[Shot\s+\d+\]", prefix)
        cue = shot_split[-1][-320:] if shot_split else prefix[-320:]
        if not _OFFSCREEN_VOICE_RE.search(cue):
            return False
    if any(str(c).strip() for c in (cast or ())):
        return True
    visual_only = re.split(r"(?im)^\s*overall_soundscape\s*:", prompt, maxsplit=1)[0]
    visual_only = re.sub(
        r"[^.!?。！？\n]*\(\s*S\d+\s*\)[^.!?。！？\n]*?<d>.*?</d>",
        " ",
        visual_only,
        flags=re.S,
    )
    visual_only = re.sub(r"<d>.*?</d>", " ", visual_only, flags=re.S)
    return bool(_ONSTAGE_CHARACTER_RE.search(visual_only))


def estimate_speech_seconds(entries: list[dict[str, Any]]) -> tuple[float, float]:
    """Return ``(speech_plus_switches_s, total_with_buffers_s)``."""
    if not entries:
        return 0.0, 0.0
    speech = 0.0
    switches = 0.0
    prev_speaker = None
    for entry in entries:
        text = entry["text"]
        cjk = re.findall(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", text)
        rem = re.sub(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", " ", text)
        words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*", rem, re.UNICODE)
        speech += len(cjk) / 5.0 + len(words) / 2.8
        speech += len(re.findall(r"[,.;:!?，。；：！？…]+", text)) * 0.10
        if prev_speaker is not None and entry["speaker"] != prev_speaker:
            switches += 0.25
        prev_speaker = entry["speaker"]
    return speech + switches, speech + switches + 0.70


def positive_ui_request(prompt: str, term: str) -> bool:
    visual = re.sub(r"<d>.*?</d>", "", prompt, flags=re.S)
    for match in re.finditer(re.escape(term), visual, re.I):
        prefix = re.split(
            r"[.!?。！？;；\n]|\b(?:but|however|then)\b|但是|但|然后|随后",
            visual[: match.start()],
            flags=re.I,
        )[-1]
        negatives = list(
            re.finditer(r"\b(no|without|avoid|exclude|never|not|don't|do not)\b|不要|禁止|不得|无|不加", prefix, re.I)
        )
        negated = False
        if negatives:
            tail = prefix[negatives[-1].end() :].strip().lower()
            allowed = {
                "on", "screen", "subtitles", "captions", "burned", "in", "text", "or", "and",
                "any", "visible", "english", "chinese", "ui", "hud", "overlay", "overlays",
                "watermark", "watermarks", "with", "add", "added", "generate", "include", "logo", "logos",
            }
            words = re.findall(r"[a-z]+", tail)
            negated = all(w in allowed for w in words) and not re.search(r"[\u3400-\u9fff]", tail)
        if not negated:
            return True
    return False


def effective_scene_spec(board: dict[str, Any], index: int) -> dict[str, Any]:
    """Resolve the real Storyboard execution mode and active media slot counts for scene ``index``."""
    scene = board["scenes"][index]
    if sb_model.is_media(scene):
        return {
            "kind": "media",
            "h3_mode": "MEDIA",
            "flow": False,
            "pictures": 0,
            "videos": 0,
            "audios": 0,
            "cast_count": 0,
            "redundant_first": False,
        }
    media = sb_model.scene_media(scene)
    mode = media["mode"]
    flow = sb_model.flows_from_previous(board, index)
    if mode == sb_model.REFERENCES:
        cast_cnt = len(sb_model.selected_cast(board, scene))
        pics = min(sb_model.MAX_REFERENCE_IMAGES, cast_cnt + len(media["ref_images"]))
        return {
            "kind": "generated",
            "h3_mode": "Ref2VA",
            "flow": flow,
            "pictures": pics,
            "videos": len(media["ref_videos"]),
            "audios": len(media["ref_audios"]),
            "cast_count": cast_cnt,
            "redundant_first": False,
        }
    if mode == sb_model.FRAMES:
        has_first = bool(media["first_image"]) and not flow
        has_last = bool(media["last_image"])
        if has_first and has_last:
            h3_mode, pics = "FL2VA", 2
        elif has_first:
            h3_mode, pics = "I2VA", 1
        elif has_last:
            h3_mode, pics = "L2VA", 1
        else:
            h3_mode, pics = ("L2VA" if flow else "I2VA"), 0
        return {
            "kind": "generated",
            "h3_mode": h3_mode,
            "flow": flow,
            "pictures": pics,
            "videos": 0,
            "audios": len(media["ref_audios"]),
            "cast_count": 0,
            "redundant_first": bool(flow and media["first_image"]),
        }
    return {
        "kind": "generated",
        "h3_mode": "T2VA",
        "flow": flow,
        "pictures": 0,
        "videos": 0,
        "audios": 0,
        "cast_count": 0,
        "redundant_first": False,
    }


def _resolve_path(raw: Any, output_dir: Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    if p.is_absolute():
        return p
    return (output_dir / p) if output_dir is not None else p


def _diag(
    code: str,
    severity: str,
    category: str,
    message: str,
    *,
    scene_id: str | None = None,
    scene_number: int | None = None,
    field: str | None = None,
    tab: str | None = None,
    line: int | None = None,
    suggested_action: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "category": category,
        "scene_id": scene_id,
        "scene_number": scene_number,
        "field": field,
        "tab": tab,
        "line": line,
        "message": message,
        "suggested_action": suggested_action,
        "cli_message": f"{label}: {message}" if label else message,
    }


def _own_issue_meta(issue: str) -> tuple[str, str, str, str]:
    low = issue.lower()
    if "prompt" in low:
        return "PROMPT_EMPTY", "input", "prompt", "open_prompt"
    if "last-frame" in low or "first or last" in low or "reference" in low or "pictures" in low or "video" in low:
        return "MEDIA_MISSING", "media", "media", "open_media"
    if "too short" in low or "continue from" in low:
        return "DEPENDENCY_INVALID", "dependency", "timing", "open_timing"
    return "SCENE_INPUT_INVALID", "input", "prompt", "open_prompt"


def validate_board(
    board: dict[str, Any],
    *,
    output_dir: Path | None = None,
    allow_draft_prompts: bool = False,
    include_media_review: bool = False,
    check_files: bool = True,
) -> dict[str, Any]:
    """Validate a storyboard and return structured diagnostics + summary."""
    diagnostics: list[dict[str, Any]] = []
    by_scene: dict[str, list[dict[str, Any]]] = {}

    def add(item: dict[str, Any]) -> None:
        diagnostics.append(item)
        sid = item.get("scene_id")
        if sid:
            by_scene.setdefault(sid, []).append(item)

    scenes = board.get("scenes") or []
    if not scenes:
        add(_diag("BOARD_EMPTY", "error", "input", "Storyboard has 0 scenes.", field="board", tab="settings"))
        return _finalize(board, diagnostics, by_scene, [], [])

    profile = board.get("profile") or {}
    if not profile.get("width") or not profile.get("height"):
        add(_diag("PROFILE_SIZE_MISSING", "error", "input", "Storyboard profile is missing width/height.",
                  field="profile", tab="settings", suggested_action="open_settings"))

    cast = board.get("cast") or []
    if len(cast) > sb_model.MAX_CAST:
        add(_diag("CAST_LIMIT_EXCEEDED", "error", "input",
                  f"Storyboard has {len(cast)} cast members (max {sb_model.MAX_CAST}).",
                  field="cast", tab="cast", suggested_action="open_cast"))
    seen_cast: set[str] = set()
    for member in cast:
        cname = str(member.get("name") or "").strip()
        cimg = str(member.get("image") or "").strip()
        if not cname:
            add(_diag("CAST_NAME_EMPTY", "error", "input", "Cast entry has an empty name.",
                      field="cast", tab="cast", suggested_action="open_cast"))
            continue
        if cname in seen_cast:
            add(_diag("CAST_NAME_DUPLICATE", "error", "input", f"Duplicate cast member name: {cname!r}.",
                      field="cast", tab="cast", suggested_action="open_cast"))
        seen_cast.add(cname)
        if check_files:
            img_path = _resolve_path(cimg, output_dir)
            if img_path is None or not img_path.is_file():
                add(_diag("CAST_IMAGE_MISSING", "error", "media",
                          f"Cast member {cname!r} portrait file missing on disk: {cimg}",
                          field="cast", tab="cast", suggested_action="open_cast"))

    states = sb_model.scene_states(board)
    readiness = sb_model.scene_readiness(board)
    takes_map = board.get("takes") or {}
    generated_count = 0
    t2va_count = 0
    has_dialogue_any = False
    flow_run = 0
    max_flow_run = 0
    outdated_nums: list[int] = []

    media_review_mod = None
    if include_media_review:
        try:
            from h3_app import media_review as _mr
            media_review_mod = _mr
        except Exception:
            media_review_mod = None

    for idx, scene in enumerate(scenes):
        snum = idx + 1
        sid = scene["id"]
        label = f"Scene {snum} ({scene.get('key') or scene.get('title') or sid[:8]})"

        # 2. Core model validation
        try:
            sb_model.validate_scene(scene)
        except Exception as exc:
            add(_diag("SCENE_MODEL_INVALID", "error", "input", f"model.validate_scene failed: {exc}",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))
            continue

        # Scene own issues + waiting dependency issues
        all_scene_issues = sb_model.scene_issues(board, idx, states, include_waiting=True)
        for issue in all_scene_issues:
            if sb_model.is_waiting(issue):
                add(_diag("WAITING_UPSTREAM", "dependency", "dependency", issue,
                          scene_id=sid, scene_number=snum, field="link", tab="timing",
                          suggested_action="open_timing", label=label))
            elif "wasn't transferred" in issue:
                add(_diag("UPSTREAM_TAKE_OMITTED", "warning", "dependency",
                          f"{issue} (expected after partial pull; preserved on remote overwrite)",
                          scene_id=sid, scene_number=snum, field="link", tab="timing",
                          suggested_action="open_timing", label=label))
            else:
                code, category, tab, action = _own_issue_meta(issue)
                add(_diag(code, "error", category, issue,
                          scene_id=sid, scene_number=snum, field=tab, tab=tab,
                          suggested_action=action, label=label))

        # 3. Referenced media files on disk
        if check_files:
            for media_path in sb_model.media_paths(scene):
                resolved = _resolve_path(media_path, output_dir)
                if resolved is None or not resolved.is_file():
                    add(_diag("MEDIA_FILE_MISSING", "error", "media",
                              f"referenced media file missing on disk: {media_path}",
                              scene_id=sid, scene_number=snum, field="media", tab="media",
                              suggested_action="open_media", label=label))

        # 4. Active take integrity & health
        in_use_id = scene.get("in_use")
        if in_use_id:
            take = takes_map.get(in_use_id)
            if take is None:
                add(_diag("ACTIVE_TAKE_MISSING", "error", "media",
                          f"active take {in_use_id!r} missing from board['takes'].",
                          scene_id=sid, scene_number=snum, field="take", tab="review",
                          suggested_action="open_review", label=label))
            else:
                if take.get("omitted"):
                    add(_diag("ACTIVE_TAKE_OMITTED", "warning", "media",
                              f"active take {in_use_id[:8]} is omitted (from partial pull).",
                              scene_id=sid, scene_number=snum, field="take", tab="review",
                              suggested_action="open_review", label=label))
                elif check_files:
                    vid_path = _resolve_path(take.get("video"), output_dir)
                    if vid_path is None or not vid_path.is_file():
                        add(_diag("ACTIVE_TAKE_VIDEO_MISSING", "error", "media",
                                  f"active take video missing on disk: {take.get('video')}",
                                  scene_id=sid, scene_number=snum, field="take", tab="review",
                                  suggested_action="open_review", label=label))
                    elif media_review_mod is not None:
                        rev = media_review_mod.public(str(vid_path))
                        if rev and rev.get("status") == media_review_mod.DONE:
                            score = rev.get("score")
                            if isinstance(score, (int, float)) and score < 65:
                                add(_diag("LOW_TAKE_SCORE", "warning", "prompt",
                                          f"active take has low Gemini Decision score ({score}/100).",
                                          scene_id=sid, scene_number=snum, field="take", tab="review",
                                          suggested_action="open_review", label=label))
                if take.get("subtitle_error"):
                    add(_diag("SUBTITLE_ERROR", "warning", "infra",
                              f"active take has subtitle error: {take['subtitle_error']}",
                              scene_id=sid, scene_number=snum, field="take", tab="review",
                              suggested_action="open_subtitles", label=label))

        if states[idx] == sb_model.OUTDATED:
            outdated_nums.append(snum)

        spec = effective_scene_spec(board, idx)
        if spec["kind"] == "media":
            flow_run = 0
            continue

        generated_count += 1
        h3_mode = spec["h3_mode"]
        if h3_mode == "T2VA":
            t2va_count += 1

        if idx == 0 and scene.get("link") == sb_model.FLOW:
            add(_diag("OPENING_SCENE_FLOW", "warning", "dependency",
                      "link is 'flow' on Scene 1 (opening scene has nothing to continue).",
                      scene_id=sid, scene_number=snum, field="link", tab="timing",
                      suggested_action="open_timing", label=label))
        if spec["flow"]:
            flow_run += 1
            max_flow_run = max(max_flow_run, flow_run)
        else:
            flow_run = 0

        if spec["redundant_first"]:
            add(_diag("REDUNDANT_FIRST_IMAGE", "warning", "media",
                      "continuing First/last frame scene has first_image set, but Storyboard ignores "
                      "first_image on 'flow' scenes (runs as Last frame / L2VA).",
                      scene_id=sid, scene_number=snum, field="first_image", tab="media",
                      suggested_action="open_media", label=label))

        seconds = int(scene["seconds"])
        if seconds > 15:
            add(_diag("MULTI_WINDOW_DURATION", "warning", "prompt",
                      f"duration is {seconds}s (> 15s single H3 window; uses sequential context windows).",
                      scene_id=sid, scene_number=snum, field="seconds", tab="timing",
                      suggested_action="open_timing", label=label))

        prompt = str(scene.get("prompt") or "").strip()
        if not prompt:
            continue

        if SEPARATOR_LINE.search(prompt):
            add(_diag("PROMPT_SEPARATOR_LINE", "warning", "prompt",
                      "prompt contains a standalone '---' separator line.",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))

        # Unbalanced <d> dialogue tags
        open_d = len(re.findall(r"<d>", prompt))
        close_d = len(re.findall(r"</d>", prompt))
        if open_d != close_d:
            add(_diag("UNBALANCED_DIALOGUE_TAG", "error", "prompt",
                      f"unbalanced dialogue tags ({open_d} '<d>' vs {close_d} '</d>').",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))

        # 5. Reference slot bounds (<Picture N>, <Video N>, <Audio N>)
        counts = {"Picture": spec["pictures"], "Video": spec["videos"], "Audio": spec["audios"]}
        for m in re.finditer(r"<(Picture|Video|Audio)\s+(\d+)>", prompt):
            kind_tok, num_str = m.group(1), m.group(2)
            num = int(num_str)
            if not 1 <= num <= counts[kind_tok]:
                add(_diag("REFERENCE_SLOT_MISSING", "error", "media",
                          f"prompt cites <{kind_tok} {num}> but effective {h3_mode} scene only has {counts[kind_tok]} {kind_tok.lower()} slot(s).",
                          scene_id=sid, scene_number=snum, field="prompt", tab="media",
                          line=_line_of(prompt, m.start()), suggested_action="open_media", label=label))

        # 6. Parse structured H3 fields
        masked_prompt = re.sub(r"<d>.*?</d>", "<d></d>", prompt, flags=re.S)
        field_matches = list(re.finditer(r"(?m)^([a-z][a-z_]*):", masked_prompt))
        field_names = tuple(m.group(1) for m in field_matches)
        raw_field_matches = list(re.finditer(r"(?m)^([a-z][a-z_]*):", prompt))
        raw_values = {
            m.group(1): prompt[m.end() : raw_field_matches[i + 1].start() if i + 1 < len(raw_field_matches) else len(prompt)].strip()
            for i, m in enumerate(raw_field_matches)
        }
        expected_fields = REF_FIELDS if h3_mode == "Ref2VA" else BASE_FIELDS
        visual_field = "detailed_description" if h3_mode == "Ref2VA" else "integrated_multimodal_description"

        if not allow_draft_prompts:
            if field_names != expected_fields:
                add(_diag("H3_SCHEMA_MISMATCH", "error", "prompt",
                          f"{h3_mode} requires exact fields {list(expected_fields)}; found {list(field_names) or ['none']} "
                          "(pass --allow-draft-prompts only for rough unenhanced drafts).",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
            else:
                for fname, fval in raw_values.items():
                    if not fval:
                        add(_diag("H3_FIELD_EMPTY", "error", "prompt", f"empty prompt field '{fname}:'.",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                                  suggested_action="open_prompt", label=label))

        # 7. Visual timeline [Shot N] & timestamp validation
        visual_text = raw_values.get(visual_field, prompt)
        visual_masked = re.sub(r"<d>.*?</d>", "<d></d>", visual_text, flags=re.S)
        raw_markers = list(re.finditer(r"\[Shot (\d+)\]", visual_masked))
        markers = [
            m
            for m in raw_markers
            if not re.search(r"\b(?:with|from|in|of|to)\s+$", visual_masked[: m.start()], re.I)
        ]
        shot_nums = [int(m.group(1)) for m in markers]
        if not allow_draft_prompts and (not shot_nums or shot_nums != list(range(1, len(shot_nums) + 1))):
            add(_diag("SHOT_SEQUENCE_INVALID", "error", "prompt",
                      "visual description must use sequential [Shot 1], [Shot 2], ... markers.",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))
        elif shot_nums and shot_nums != list(range(1, len(shot_nums) + 1)):
            add(_diag("SHOT_SEQUENCE_INVALID", "error", "prompt",
                      f"non-sequential [Shot N] markers: {shot_nums}.",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))

        if markers:
            if re.match(r"\s+At \d{2}:\d{2}\.\d{3},", visual_masked[markers[0].end() :]):
                add(_diag("SHOT_1_TIMESTAMP", "error", "prompt",
                          "[Shot 1] starts at 0.00s and must not carry an 'At MM:SS.mmm,' cut timestamp.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
            prev_t = 0.0
            for marker in markers[1:]:
                tm = re.match(r"\s+At (\d{2}):(\d{2})\.(\d{3}),", visual_masked[marker.end() :])
                if not tm:
                    add(_diag("SHOT_TIMESTAMP_MISSING", "error", "prompt",
                              f"[Shot {marker.group(1)}] must start with 'At MM:SS.mmm,' timestamp.",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))
                    continue
                mm, ss, ms = int(tm.group(1)), int(tm.group(2)), int(tm.group(3))
                moment = mm * 60 + ss + ms / 1000.0
                if ss >= 60 or not (prev_t < moment < seconds):
                    add(_diag("SHOT_TIMESTAMP_RANGE", "error", "prompt",
                              f"[Shot {marker.group(1)}] timestamp {mm:02d}:{ss:02d}.{ms:03d} "
                              f"must strictly increase and precede scene end ({seconds}s).",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_timing", label=label))
                prev_t = moment
            if len(markers) > 1:
                later_text = visual_masked[markers[1].start() :]
                if not re.search(r"consistent|continuity|same face|same outfit|same character|remain", later_text, re.I):
                    add(_diag("MULTISHOT_CONTINUITY_CLAUSE", "warning", "prompt",
                              f"multi-shot clip ({len(markers)} internal shots) has no explicit cross-cut visual continuity clause.",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))

        # 8. Alignment header checks for base modes (I2VA / FL2VA / L2VA / T2VA)
        last_shot = shot_nums[-1] if shot_nums else 1
        if field_matches and not allow_draft_prompts:
            prefix = masked_prompt[: field_matches[0].start()].strip()
            if h3_mode == "T2VA" and prefix:
                add(_diag("ALIGNMENT_HEADER_INVALID", "error", "prompt",
                          "T2VA must start directly with 'integrated_multimodal_description:' (found unexpected header).",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
            elif h3_mode == "I2VA":
                if not _I2VA_HEADER_RE.match(prefix):
                    add(_diag("ALIGNMENT_HEADER_INVALID", "error", "prompt",
                              "I2VA must start with exact header: "
                              "'For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.'",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))
            elif h3_mode == "FL2VA":
                m_fl = _FL2VA_HEADER_RE.match(prefix)
                if not m_fl:
                    add(_diag("ALIGNMENT_HEADER_INVALID", "error", "prompt",
                              f"FL2VA alignment header missing or malformed (expected Shot {last_shot} at {seconds:05.2f}s).",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))
                else:
                    hdr_shot, hdr_sec = int(m_fl.group(1)), float(m_fl.group(2))
                    if hdr_shot != last_shot:
                        add(_diag("ALIGNMENT_HEADER_SHOT_MISMATCH", "error", "prompt",
                                  f"FL2VA header names Shot {hdr_shot} but final shot is [Shot {last_shot}].",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                                  suggested_action="open_prompt", label=label))
                    if abs(hdr_sec - float(seconds)) > 0.01:
                        add(_diag("ALIGNMENT_HEADER_DURATION_MISMATCH", "error", "prompt",
                                  f"FL2VA header duration {hdr_sec:.2f}s does not match scene duration {seconds:.2f}s.",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="timing",
                                  suggested_action="open_timing", label=label))
            elif h3_mode == "L2VA":
                m_l2 = _L2VA_HEADER_RE.match(prefix)
                if not m_l2:
                    add(_diag("ALIGNMENT_HEADER_INVALID", "error", "prompt",
                              f"L2VA (Last frame) alignment header missing or malformed "
                              f"(expected <Picture 1> from [Shot {last_shot}] at {seconds:05.2f}s).",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))
                else:
                    hdr_shot, hdr_sec = int(m_l2.group(1)), float(m_l2.group(2))
                    if hdr_shot != last_shot:
                        add(_diag("ALIGNMENT_HEADER_SHOT_MISMATCH", "error", "prompt",
                                  f"L2VA header names [Shot {hdr_shot}] but final shot is [Shot {last_shot}].",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                                  suggested_action="open_prompt", label=label))
                    if abs(hdr_sec - float(seconds)) > 0.01:
                        add(_diag("ALIGNMENT_HEADER_DURATION_MISMATCH", "error", "prompt",
                                  f"L2VA header duration {hdr_sec:.2f}s does not match scene duration {seconds:.2f}s.",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="timing",
                                  suggested_action="open_timing", label=label))

        # 9. Ref2VA subject/audio definition & retention checks
        if h3_mode == "Ref2VA" and "subject_definitions" in raw_values:
            sub_defs = raw_values["subject_definitions"]
            defined_subjects = {int(n) for n in re.findall(r"<Subject\s+(\d+)>", sub_defs)}
            used_subjects = {int(n) for n in re.findall(r"<Subject\s+(\d+)>", raw_values.get("detailed_description", ""))}
            undef_subj = sorted(used_subjects - defined_subjects)
            if undef_subj:
                add(_diag("UNDEFINED_SUBJECT", "error", "prompt",
                          f"detailed_description cites undefined <Subject {undef_subj}>.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
            for a_idx in range(1, spec["audios"] + 1):
                if f"<Audio {a_idx}>" not in sub_defs:
                    add(_diag("AUDIO_UNBOUND_IN_SUBJECT_DEFS", "warning", "prompt",
                              f"Ref2VA binds <Audio {a_idx}> but subject_definitions does not define <Audio {a_idx}>.",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))
            if re.search(r"\(\s*S\d+\s*\)", raw_values.get("retention_analysis", "")):
                add(_diag("SPEAKER_ID_IN_RETENTION", "warning", "prompt",
                          "retention_analysis should not contain (S#) speaker IDs.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
            if spec["pictures"] >= 3 and not re.search(
                r"scene|room|street|hall|interior|exterior|location|environment|background|setting", sub_defs, re.I
            ):
                add(_diag("MISSING_ENV_ANCHOR", "warning", "prompt",
                          f"Ref2VA uses {spec['pictures']} pictures with no obvious scene/environment anchor in subject_definitions.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))

        # 10. Speech separation, speaker definitions, audio dual-binding & speech budget
        for fname, fval in raw_values.items():
            if fname != visual_field and "<d>" in fval:
                add(_diag("DIALOGUE_OUTSIDE_VISUAL_FIELD", "error", "prompt",
                          f"spoken <d> dialogue must only appear in '{visual_field}:', not '{fname}:'.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))

        summary_val = re.sub(r"^\[[^\]\n]+\]\s*", "", raw_values.get("summary", "").strip())
        norm_summary = _normalize_alnum(summary_val)
        norm_title = _normalize_alnum(str(scene.get("title") or ""))
        if norm_summary and norm_title and norm_summary == norm_title:
            add(_diag("SUMMARY_COPIES_TITLE", "error", "prompt",
                      "editorial scene title copied verbatim into 'summary:' (risk of spoken title leakage).",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))

        entries = dialogue_entries(prompt)
        if entries:
            has_dialogue_any = True
            for entry in entries:
                if norm_summary and norm_summary == _normalize_alnum(entry["text"]):
                    add(_diag("SUMMARY_DUPLICATES_DIALOGUE", "error", "prompt",
                              "dialogue duplicated verbatim inside 'summary:'.",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              suggested_action="open_prompt", label=label))
                    break
            if spec["audios"] > 0:
                for a_idx in range(1, spec["audios"] + 1):
                    if f"<Audio {a_idx}>" not in prompt:
                        add(_diag("AUDIO_REFERENCE_UNCITED", "error", "prompt",
                                  f"scene binds {spec['audios']} audio reference(s) with dialogue, but prompt never cites '<Audio {a_idx}>'.",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="media",
                                  suggested_action="open_prompt", label=label))
            for entry in entries:
                snippet = prompt[: entry["start"]][-120:]
                for bm in re.finditer(
                    r"(?:^|[\s,;:\"\'(\[])((?:(?:\w+[-–]?\w*)\s+){0,4}(?:speaker|speakers|voice))\s*\(\s*(S\d+)\s*\)",
                    snippet,
                    re.I,
                ):
                    words = bm.group(1).strip().lower().split()
                    generic = {
                        "the", "a", "an", "off-screen", "offscreen", "on-screen", "onscreen",
                        "speaker", "speakers", "voice", "dialogue",
                    }
                    if set(words).issubset(generic):
                        add(_diag("BARE_SPEAKER_TOKEN", "error", "prompt",
                                  f"bare speaker token '{bm.group(0).strip()}' lacks character/role/timbre description.",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                                  line=_line_of(prompt, entry["start"]), suggested_action="open_prompt", label=label))
            speech_s, total_req_s = estimate_speech_seconds(entries)
            avail_s = max(0.1, seconds - 0.70)
            if speech_s > avail_s * 1.25:
                add(_diag("SPEECH_OVERFLOW", "error", "prompt",
                          f"estimated speech ({speech_s:.1f}s) far exceeds available {avail_s:.1f}s in {seconds}s scene (extend or split).",
                          scene_id=sid, scene_number=snum, field="seconds", tab="timing",
                          suggested_action="open_timing", label=label))
            elif speech_s > avail_s:
                add(_diag("SPEECH_TIGHT", "warning", "prompt",
                          f"estimated speech ({speech_s:.1f}s) is tight for {seconds}s scene (recommend >= {math.ceil(total_req_s)}s).",
                          scene_id=sid, scene_number=snum, field="seconds", tab="timing",
                          suggested_action="open_timing", label=label))
            elif avail_s - speech_s > 2.2:
                add(_diag("SPEECH_DEAD_AIR", "warning", "prompt",
                          f"{avail_s - speech_s:.1f}s unused dialogue time in {seconds}s clip (review for dead-air repetition risk).",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
            for entry in entries:
                txt = entry["text"].strip()
                if not txt:
                    continue
                if re.search(r"[,，、;；:：—\-]+\s*$|\b(?:and|or|but|because|so|then|if|when|although)\s*$", txt, re.I):
                    add(_diag("DIALOGUE_TRAILING_CONJUNCTION", "warning", "prompt",
                              f"dialogue ends on a trailing comma/conjunction ('{txt[-16:]}').",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              line=_line_of(prompt, entry["start"]), suggested_action="open_prompt", label=label))
                elif len(txt) > 4 and not re.search(r"[。！？.!?…]+[\"”']?\s*$", txt) and "<scenetrans>" not in txt and "<cutoff>" not in txt:
                    add(_diag("DIALOGUE_NO_TERMINAL_PUNCTUATION", "warning", "prompt",
                              f"dialogue lacks terminal punctuation ('{txt[-16:]}').",
                              scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                              line=_line_of(prompt, entry["start"]), suggested_action="open_prompt", label=label))
            for entry in entries:
                clause = re.split(r"[.!?。！？\n]", prompt[: entry["start"]])[-1].lower()
                for kp in _KINETIC_DIALOGUE_TERMS:
                    if kp in clause:
                        add(_diag("KINETIC_DIALOGUE_COLLISION", "warning", "prompt",
                                  f"heavy kinetic action ('{kp}') scheduled in the same clause as dialogue (decouple speech and action).",
                                  scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                                  line=_line_of(prompt, entry["start"]), suggested_action="open_prompt", label=label))
                        break

        # 11. Voiceover closed-lips rule & soundscape cleanliness
        if "(S0)" in prompt:
            add(_diag("ZERO_BASED_SPEAKER_ID", "warning", "prompt",
                      "uses '(S0)'; official MiniMax H3 syntax uses 1-based '(S1)', '(S2)', ... speaker IDs.",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))
        has_vo = bool(entries) and any(k in prompt.lower() for k in ("off-screen", "voiceover", "画外音", "旁白"))
        if has_vo:
            if not re.search(r"</d>\s*[^.\n]{0,140}\b(?:lips?|mouth|beak)\b[^.\n]{0,60}\b(?:closed|shut)\b", visual_text, re.I):
                add(_diag("VOICEOVER_MISSING_CLOSED_LIPS", "warning", "prompt",
                          f"off-screen voiceover missing official post-</d> closed-lips clause in '{visual_field}:'.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
        if should_auto_enable_silent_acting(prompt, scene.get("cast") or ()) and not scene.get("silent_acting"):
            add(_diag("VOICEOVER_SILENT_ACTING_OFF", "warning", "prompt",
                      "off-screen-only voiceover with on-stage character(s) has 'silent_acting' off "
                      "(enable 'silent_acting: true' or re-import with import-spec to suppress unintended lip sync).",
                      scene_id=sid, scene_number=snum, field="silent_acting", tab="timing",
                      suggested_action="open_timing", label=label))
        soundscape = raw_values.get("overall_soundscape", "")
        if soundscape and re.search(r"\blips?\s+(?:remain|stay)\s+closed|mouth\s+closed|silent lips", soundscape, re.I):
            add(_diag("LIP_CLOSURE_IN_SOUNDSCAPE", "warning", "prompt",
                      f"lip-closure direction found inside 'overall_soundscape:' (move immediately after </d> in '{visual_field}:').",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))

        # 12. Meta-speech leakage, abstract emotions, and positive UI requests
        lower_prompt = prompt.lower()
        for meta in _META_SPEECH_TERMS:
            if meta in lower_prompt:
                add(_diag("META_SPEECH_LEAKAGE", "warning", "prompt",
                          f"contains meta-speech phrase {meta!r} that H3 may speak aloud; use physical closure instead.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))
        bad_abs = [t for t in _ABSTRACT_TERMS if t in lower_prompt or t in prompt]
        if bad_abs:
            add(_diag("ABSTRACT_MOOD_PHRASE", "warning", "prompt",
                      f"abstract mood phrase(s) {bad_abs[:3]}; replace with observable physical cues.",
                      scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                      suggested_action="open_prompt", label=label))
        for ui_term in _UI_TEXT_TERMS:
            if positive_ui_request(prompt, ui_term):
                add(_diag("POSITIVE_UI_TEXT_REQUEST", "warning", "prompt",
                          f"prompt requests in-video '{ui_term}'; use Storyboard subtitles instead unless intentional.",
                          scene_id=sid, scene_number=snum, field="prompt", tab="prompt",
                          suggested_action="open_prompt", label=label))

    # Board-wide advisories
    if generated_count >= 2 and t2va_count == generated_count and (has_dialogue_any or len(cast) > 0):
        add(_diag("ALL_T2VA_WITH_CAST_OR_DIALOGUE", "warning", "media",
                  f"All {generated_count} generated scenes are Text to video (T2VA) despite dialogue/cast; "
                  "recurring characters should use Reference media (Ref2VA) or First / last frame (I2VA/FL2VA).",
                  field="board", tab="cast", suggested_action="open_cast"))
    if max_flow_run >= 4:
        add(_diag("LONG_FLOW_CHAIN", "warning", "dependency",
                  f"Storyboard has a long unbroken flow chain ({max_flow_run} consecutive continuing scenes); "
                  "long chains compound drift and cascade 'outdated' invalidations.",
                  field="board", tab="timing", suggested_action="open_timing"))
    if outdated_nums:
        add(_diag("OUTDATED_SCENES", "warning", "outdated",
                  f"Outdated scene(s) needing re-render on GPU Studio: {outdated_nums}.",
                  field="board", tab="review", suggested_action="regenerate_outdated"))
    if isinstance(board.get("_partial_takes"), dict):
        omitted = board["_partial_takes"].get("omitted_takes") or []
        add(_diag("PARTIAL_TAKES_LOCAL", "warning", "media",
                  f"Local board holds partial takes (mode={board['_partial_takes'].get('mode')}, omitted_takes={len(omitted)}). "
                  "Pushing with conflict=overwrite preserves omitted remote takes automatically.",
                  field="board", tab="versions"))

    return _finalize(board, diagnostics, by_scene, states, readiness)


def _finalize(
    board: dict[str, Any],
    diagnostics: list[dict[str, Any]],
    by_scene: dict[str, list[dict[str, Any]]],
    states: list[str],
    readiness: list[str],
) -> dict[str, Any]:
    errors = [d["cli_message"] for d in diagnostics if d["severity"] == "error"]
    warnings = [d["cli_message"] for d in diagnostics if d["severity"] == "warning"]
    dependencies = [d for d in diagnostics if d["severity"] == "dependency"]
    scenes = board.get("scenes") or []
    ready_count = sum(1 for r in readiness if r == sb_model.READY)
    waiting_count = sum(1 for r in readiness if r == sb_model.WAITING)
    blocked_count = sum(1 for r in readiness if r in (sb_model.NEEDS_INPUT, sb_model.BLOCKED))
    done_count = sum(1 for s in states if s == sb_model.DONE)
    outdated_count = sum(1 for s in states if s == sb_model.OUTDATED)
    return {
        "ok": not errors,
        "summary": {
            "total_scenes": len(scenes),
            "done": done_count,
            "ready": ready_count,
            "waiting": waiting_count,
            "blocked": blocked_count,
            "outdated": outdated_count,
            "errors": len(errors),
            "warnings": len(warnings),
            "dependencies": len(dependencies),
        },
        "diagnostics": diagnostics,
        "by_scene": by_scene,
        "errors": errors,
        "warnings": warnings,
    }
