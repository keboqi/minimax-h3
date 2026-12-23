"""Reusable CLI for Prism Storyboard ↔ Persistent Workshop sync, media prep, validation, QA, render & local review.

Subcommands:
  list         List storyboards on a remote Workshop/Studio (or in a local workspace).
  pull         Pull a storyboard (by ID or name) from a remote Workshop into a local workspace.
  inspect      Summarize a local storyboard (scenes, takes, scores, subtitles) and render contact sheets.
  validate     Mandatory pre-push gate: Storyboard schema, media/slot bindings, and MiniMax H3 prompt rules.
  gen-images   Generate/edit conditioning images in parallel (default: GPT Image 2.5 flare+sunburst on primary+failback; or Nano Banana 3).
  gen-voices   Generate master voice cards via MODAL_TTS_URL, automatically falling back to local RTX GPU Qwen3-TTS VoiceDesign.
  export-spec  Export a local storyboard into an editable spec.json + prompts/*.txt + media folder.
  import-spec  Create or update a local storyboard from spec.json (or promote a Soundstage project).
  review       Run CPU-side Gemini take scoring, multimodal review, comparative ranking, or continuity audit.
  render       Prepare Video from Media scenes and join active takes into a local MP4 (+ subtitles) on CPU.
  serve        Start a local CPU Prism Workshop over a local workspace (auto-loading .env).
  push         Validate and push a local storyboard back to a remote Workshop (with optional live HTTP verify).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sys
from tempfile import TemporaryDirectory
from typing import Any

# Ensure repo root and sibling helper modules are importable even when invoked directly by path.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[3]
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Workspace, runtime, env & auth helpers
# ---------------------------------------------------------------------------

def _load_dotenv_into_env() -> dict[str, str]:
    from h3_app.gpt_image import read_dotenv

    loaded = read_dotenv()
    for k, v in loaded.items():
        if v and k not in os.environ:
            os.environ[k] = v
    return loaded


def _env_or_dotenv(name: str) -> str:
    from h3_app.gpt_image import gpt_image_env

    return gpt_image_env(name)


def _is_shared_local_workspace(workspace: Path | str | None) -> bool:
    if workspace is None:
        return True
    raw = str(workspace).strip()
    if not raw or raw.lower() in {"local", "studio", "workshop", "shared", "default"}:
        return True
    resolved = Path(raw).expanduser().resolve()
    repo_root = _REPO_ROOT.resolve()
    return resolved == repo_root or resolved == (repo_root / "h3").resolve()


def _workspace_label(workspace: Path | str | None, runtime: Any) -> str:
    if _is_shared_local_workspace(workspace):
        return f"shared local storage ({runtime.outputs_dir})"
    return str(Path(workspace).expanduser().resolve())


def _make_workspace_dirs(workspace: Path) -> tuple[Path, Path, Path, Path]:
    root = workspace.resolve()
    outputs_dir = root / "outputs"
    output_dir = outputs_dir / "h3"
    state_dir = root / "state"
    input_dir = root / "input"
    for folder in (outputs_dir, output_dir, state_dir, input_dir):
        folder.mkdir(parents=True, exist_ok=True)
    return root, outputs_dir, output_dir, state_dir


def _make_runtime(workspace: Path | str | None = None) -> tuple[Any, Any, Any]:
    from h3_app import storyboard as sb
    from h3_app.config import RuntimeConfig
    from h3_app.workspace_store import WorkspaceStore, default_store

    if _is_shared_local_workspace(workspace):
        if not os.getenv("MODAL_ENVIRONMENT"):
            from h3_runtime import apply_standalone_dotenv

            apply_standalone_dotenv(_REPO_ROOT)
        runtime = RuntimeConfig.from_environment(_REPO_ROOT)
        for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        store = default_store(runtime.outputs_dir)
        service = sb.StoryboardService(store, lambda: runtime)
        return store, runtime, service

    root, outputs_dir, output_dir, state_dir = _make_workspace_dirs(Path(workspace))
    store = WorkspaceStore(state_dir)
    runtime = replace(
        RuntimeConfig.from_environment(_REPO_ROOT),
        input_root=root / "input",
        output_root=output_dir,
        outputs_dir=outputs_dir,
    )
    service = sb.StoryboardService(store, lambda: runtime)
    return store, runtime, service


def _auth_headers(api_key: str = "", modal_key: str = "", modal_secret: str = "") -> dict[str, str]:
    from h3_app.project_transfer.constants import build_auth_headers

    headers: dict[str, str] = {}
    cleaned_key = str(api_key or "").strip()
    if cleaned_key:
        headers["Authorization"] = f"Bearer {cleaned_key}"
        headers["X-H3-API-Key"] = cleaned_key
    mk = str(modal_key or "").strip()
    ms = str(modal_secret or "").strip()
    if mk or ms:
        headers.update(build_auth_headers(mk, ms))
    return headers


def _require_url(args: argparse.Namespace) -> str:
    url = str(getattr(args, "url", "") or "").strip() or _env_or_dotenv("H3_WORKSHOP_URL")
    if not url:
        raise SystemExit("Provide --url <WORKSHOP_URL> or set H3_WORKSHOP_URL in .env / environment.")
    return url


def _resolve_local_board(store: Any, selector: str) -> tuple[str, str, dict[str, Any]]:
    """Resolve a storyboard in local WorkspaceStore by exact ID, exact name, or unambiguous case-insensitive name."""
    query = str(selector or "").strip()
    if not query:
        raise SystemExit("Specify --project <STORYBOARD_ID_OR_NAME>.")
    rows = store.storyboards()
    by_id = [r for r in rows if str(r["id"]) == query]
    if by_id:
        row = by_id[0]
        return str(row["id"]), str(row["name"]), store.storyboard(None, str(row["id"]))
    by_name = [r for r in rows if str(r["name"]) == query]
    if len(by_name) == 1:
        row = by_name[0]
        return str(row["id"]), str(row["name"]), store.storyboard(None, str(row["id"]))
    if len(by_name) > 1:
        ids = ", ".join(f"{r['id']} ({r['name']})" for r in by_name)
        raise SystemExit(f"Multiple local storyboards are named {query!r}; pass the ID instead: {ids}")
    ci = [r for r in rows if str(r["name"]).casefold() == query.casefold()]
    if len(ci) == 1:
        row = ci[0]
        return str(row["id"]), str(row["name"]), store.storyboard(None, str(row["id"]))
    if len(ci) > 1:
        ids = ", ".join(f"{r['id']} ({r['name']})" for r in ci)
        raise SystemExit(f"Multiple local storyboards match {query!r}; pass the ID instead: {ids}")
    avail = ", ".join(f"{r['name']} ({r['id']})" for r in rows[:10]) or "(none)"
    raise SystemExit(f"Local storyboard {query!r} not found. Available: {avail}")


def _resolve_remote_board(
    url: str, selector: str, *, headers: dict[str, str]
) -> tuple[str, str]:
    from h3_app.project_transfer.remote import fetch_remote_projects

    query = str(selector or "").strip()
    data = fetch_remote_projects(url, headers=headers)
    boards = [it for it in (data.get("projects") or []) if it.get("kind") == "storyboard"]
    by_id = [it for it in boards if str(it.get("id") or "") == query]
    if by_id:
        return str(by_id[0]["id"]), str(by_id[0].get("name") or by_id[0]["id"])
    by_name = [it for it in boards if str(it.get("name") or "") == query]
    if len(by_name) == 1:
        return str(by_name[0]["id"]), str(by_name[0].get("name") or by_name[0]["id"])
    if len(by_name) > 1:
        ids = ", ".join(f"{it['id']} ({it.get('name')})" for it in by_name)
        raise SystemExit(f"Multiple remote storyboards are named {query!r}; pass the ID instead: {ids}")
    ci = [it for it in boards if str(it.get("name") or "").casefold() == query.casefold()]
    if len(ci) == 1:
        return str(ci[0]["id"]), str(ci[0].get("name") or ci[0]["id"])
    if len(ci) > 1:
        ids = ", ".join(f"{it['id']} ({it.get('name')})" for it in ci)
        raise SystemExit(f"Multiple remote storyboards match {query!r}; pass the ID instead: {ids}")
    avail = ", ".join(f"{it.get('name')} ({it.get('id')})" for it in boards[:10]) or "(none)"
    raise SystemExit(f"Remote storyboard {query!r} not found on {url}. Available storyboards: {avail}")


def _resolve_output_or_abs(raw: Any, output_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    return p if p.is_absolute() else (output_dir / p)


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


# ---------------------------------------------------------------------------
# MiniMax H3 Prompt & Storyboard Validator
# ---------------------------------------------------------------------------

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


def _normalize_alnum(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or "").casefold())


def _dialogue_entries(prompt: str) -> list[dict[str, Any]]:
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


def _should_auto_enable_silent_acting(prompt: str, cast: list[str] | tuple[str, ...] = ()) -> bool:
    """True when every <d> line is off-screen/voiceover while character(s) are on stage."""
    entries = _dialogue_entries(prompt)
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
    # Strip audio-only sections and the off-screen speaker-intro + <d>...</d> clauses
    # before checking whether any visible character is actually on stage.
    visual_only = re.split(r"(?im)^\s*overall_soundscape\s*:", prompt, maxsplit=1)[0]
    visual_only = re.sub(
        r"[^.!?。！？\n]*\(\s*S\d+\s*\)[^.!?。！？\n]*?<d>.*?</d>",
        " ",
        visual_only,
        flags=re.S,
    )
    visual_only = re.sub(r"<d>.*?</d>", " ", visual_only, flags=re.S)
    return bool(_ONSTAGE_CHARACTER_RE.search(visual_only))


def _estimate_speech_seconds(entries: list[dict[str, Any]]) -> tuple[float, float]:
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


def _positive_ui_request(prompt: str, term: str) -> bool:
    visual = re.sub(r"<d>.*?</d>", "", prompt, flags=re.S)
    for match in re.finditer(re.escape(term), visual, re.I):
        prefix = re.split(r"[.!?。！？;；\n]|\b(?:but|however|then)\b|但是|但|然后|随后", visual[: match.start()], flags=re.I)[-1]
        negatives = list(re.finditer(r"\b(no|without|avoid|exclude|never|not|don't|do not)\b|不要|禁止|不得|无|不加", prefix, re.I))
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


def _effective_scene_spec(board: dict[str, Any], index: int) -> dict[str, Any]:
    """Resolve the real Storyboard execution mode and active media slot counts for scene ``index``."""
    from h3_app import storyboard as sb

    scene = board["scenes"][index]
    if sb.is_media(scene):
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
    media = sb.scene_media(scene)
    mode = media["mode"]
    flow = sb.flows_from_previous(board, index)
    if mode == sb.REFERENCES:
        cast_cnt = len(sb.model.selected_cast(board, scene))
        pics = min(sb.MAX_REFERENCE_IMAGES, cast_cnt + len(media["ref_images"]))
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
    if mode == sb.FRAMES:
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


def _validate_storyboard(
    workspace: Path,
    selector: str,
    *,
    allow_draft_prompts: bool = False,
) -> tuple[str, str, list[str], list[str]]:
    """Run real Storyboard model, file, slot-binding, and MiniMax H3 prompt validators."""
    from h3_app import media_review, storyboard as sb
    from h3_app.storyboard.text import SEPARATOR_LINE

    store, runtime, _service = _make_runtime(workspace)
    board_id, board_name, board = _resolve_local_board(store, selector)
    errors: list[str] = []
    warnings: list[str] = []

    scenes = board.get("scenes") or []
    if not scenes:
        errors.append("Storyboard has 0 scenes.")
        return board_id, board_name, errors, warnings

    # 1. Board profile & cast checks
    profile = board.get("profile") or {}
    if not profile.get("width") or not profile.get("height"):
        errors.append("Storyboard profile is missing width/height.")

    cast = board.get("cast") or []
    if len(cast) > sb.model.MAX_CAST:
        errors.append(f"Storyboard has {len(cast)} cast members (max {sb.model.MAX_CAST}).")
    seen_cast: set[str] = set()
    for member in cast:
        cname = str(member.get("name") or "").strip()
        cimg = str(member.get("image") or "").strip()
        if not cname:
            errors.append("Cast entry has an empty name.")
            continue
        if cname in seen_cast:
            errors.append(f"Duplicate cast member name: {cname!r}.")
        seen_cast.add(cname)
        img_path = _resolve_output_or_abs(cimg, runtime.output_dir)
        if img_path is None or not img_path.is_file():
            errors.append(f"Cast member {cname!r} portrait file missing on disk: {cimg}")

    states = sb.scene_states(board)
    takes_map = board.get("takes") or {}
    generated_count = 0
    t2va_count = 0
    has_dialogue_any = False
    flow_run = 0
    max_flow_run = 0
    outdated_nums: list[int] = []

    for idx, scene in enumerate(scenes):
        snum = idx + 1
        label = f"Scene {snum} ({scene.get('key') or scene.get('title') or scene['id'][:8]})"

        # 2. Core model validation
        try:
            sb.model.validate_scene(scene)
        except Exception as exc:
            errors.append(f"{label}: model.validate_scene failed: {exc}")
            continue

        for own_issue in sb.own_issues(board, idx, states):
            if "wasn't transferred" in own_issue:
                warnings.append(f"{label}: {own_issue} (expected after partial pull; preserved on remote overwrite)")
            else:
                errors.append(f"{label}: {own_issue}")

        # 3. Referenced media files on disk
        for media_path in sb.media_paths(scene):
            resolved = _resolve_output_or_abs(media_path, runtime.output_dir)
            if resolved is None or not resolved.is_file():
                errors.append(f"{label}: referenced media file missing on disk: {media_path}")

        # 4. Active take integrity & health
        in_use_id = scene.get("in_use")
        if in_use_id:
            take = takes_map.get(in_use_id)
            if take is None:
                errors.append(f"{label}: active take {in_use_id!r} missing from board['takes'].")
            else:
                if take.get("omitted"):
                    warnings.append(f"{label}: active take {in_use_id[:8]} is omitted (from partial pull).")
                else:
                    vid_path = _resolve_output_or_abs(take.get("video"), runtime.output_dir)
                    if vid_path is None or not vid_path.is_file():
                        errors.append(f"{label}: active take video missing on disk: {take.get('video')}")
                    else:
                        rev = media_review.public(str(vid_path))
                        if rev and rev.get("status") == media_review.DONE:
                            score = rev.get("score")
                            if isinstance(score, (int, float)) and score < 65:
                                warnings.append(f"{label}: active take has low Gemini Decision score ({score}/100).")
                if take.get("subtitle_error"):
                    warnings.append(f"{label}: active take has subtitle error: {take['subtitle_error']}")

        if states[idx] == sb.OUTDATED:
            outdated_nums.append(snum)

        spec = _effective_scene_spec(board, idx)
        if spec["kind"] == "media":
            flow_run = 0
            continue

        generated_count += 1
        h3_mode = spec["h3_mode"]
        if h3_mode == "T2VA":
            t2va_count += 1

        if idx == 0 and scene.get("link") == sb.FLOW:
            warnings.append(f"{label}: link is 'flow' on Scene 1 (opening scene has nothing to continue).")
        if spec["flow"]:
            flow_run += 1
            max_flow_run = max(max_flow_run, flow_run)
        else:
            flow_run = 0

        if spec["redundant_first"]:
            warnings.append(
                f"{label}: continuing First/last frame scene has first_image set, but Storyboard ignores "
                "first_image on 'flow' scenes (runs as Last frame / L2VA)."
            )

        seconds = int(scene["seconds"])
        if seconds > 15:
            warnings.append(
                f"{label}: duration is {seconds}s (> 15s single H3 window; uses sequential context windows)."
            )

        prompt = str(scene.get("prompt") or "").strip()
        if not prompt:
            continue

        if SEPARATOR_LINE.search(prompt):
            warnings.append(f"{label}: prompt contains a standalone '---' separator line.")

        # 5. Reference slot bounds (<Picture N>, <Video N>, <Audio N>)
        counts = {"Picture": spec["pictures"], "Video": spec["videos"], "Audio": spec["audios"]}
        for kind_tok, num_str in re.findall(r"<(Picture|Video|Audio)\s+(\d+)>", prompt):
            num = int(num_str)
            if not 1 <= num <= counts[kind_tok]:
                errors.append(
                    f"{label}: prompt cites <{kind_tok} {num}> but effective {h3_mode} scene only has {counts[kind_tok]} {kind_tok.lower()} slot(s)."
                )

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
                errors.append(
                    f"{label}: {h3_mode} requires exact fields {list(expected_fields)}; found {list(field_names) or ['none']} "
                    "(pass --allow-draft-prompts only for rough unenhanced drafts)."
                )
            else:
                for fname, fval in raw_values.items():
                    if not fval:
                        errors.append(f"{label}: empty prompt field '{fname}:'.")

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
            errors.append(f"{label}: visual description must use sequential [Shot 1], [Shot 2], ... markers.")
        elif shot_nums and shot_nums != list(range(1, len(shot_nums) + 1)):
            errors.append(f"{label}: non-sequential [Shot N] markers: {shot_nums}.")

        if markers:
            if re.match(r"\s+At \d{2}:\d{2}\.\d{3},", visual_masked[markers[0].end() :]):
                errors.append(f"{label}: [Shot 1] starts at 0.00s and must not carry an 'At MM:SS.mmm,' cut timestamp.")
            prev_t = 0.0
            for marker in markers[1:]:
                tm = re.match(r"\s+At (\d{2}):(\d{2})\.(\d{3}),", visual_masked[marker.end() :])
                if not tm:
                    errors.append(f"{label}: [Shot {marker.group(1)}] must start with 'At MM:SS.mmm,' timestamp.")
                    continue
                mm, ss, ms = int(tm.group(1)), int(tm.group(2)), int(tm.group(3))
                moment = mm * 60 + ss + ms / 1000.0
                if ss >= 60 or not (prev_t < moment < seconds):
                    errors.append(
                        f"{label}: [Shot {marker.group(1)}] timestamp {mm:02d}:{ss:02d}.{ms:03d} "
                        f"must strictly increase and precede scene end ({seconds}s)."
                    )
                prev_t = moment
            if len(markers) > 1:
                later_text = visual_masked[markers[1].start() :]
                if not re.search(r"consistent|continuity|same face|same outfit|same character|remain", later_text, re.I):
                    warnings.append(
                        f"{label}: multi-shot clip ({len(markers)} internal shots) has no explicit cross-cut visual continuity clause."
                    )

        # 8. Alignment header checks for base modes (I2VA / FL2VA / L2VA / T2VA)
        last_shot = shot_nums[-1] if shot_nums else 1
        if field_matches and not allow_draft_prompts:
            prefix = masked_prompt[: field_matches[0].start()].strip()
            if h3_mode == "T2VA" and prefix:
                errors.append(f"{label}: T2VA must start directly with 'integrated_multimodal_description:' (found unexpected header).")
            elif h3_mode == "I2VA":
                if not _I2VA_HEADER_RE.match(prefix):
                    errors.append(
                        f"{label}: I2VA must start with exact header: "
                        "'For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.'"
                    )
            elif h3_mode == "FL2VA":
                m_fl = _FL2VA_HEADER_RE.match(prefix)
                if not m_fl:
                    errors.append(
                        f"{label}: FL2VA alignment header missing or malformed "
                        f"(expected Shot {last_shot} at {seconds:05.2f}s)."
                    )
                else:
                    hdr_shot, hdr_sec = int(m_fl.group(1)), float(m_fl.group(2))
                    if hdr_shot != last_shot:
                        errors.append(f"{label}: FL2VA header names Shot {hdr_shot} but final shot is [Shot {last_shot}].")
                    if abs(hdr_sec - float(seconds)) > 0.01:
                        errors.append(f"{label}: FL2VA header duration {hdr_sec:.2f}s does not match scene duration {seconds:.2f}s.")
            elif h3_mode == "L2VA":
                m_l2 = _L2VA_HEADER_RE.match(prefix)
                if not m_l2:
                    errors.append(
                        f"{label}: L2VA (Last frame) alignment header missing or malformed "
                        f"(expected <Picture 1> from [Shot {last_shot}] at {seconds:05.2f}s)."
                    )
                else:
                    hdr_shot, hdr_sec = int(m_l2.group(1)), float(m_l2.group(2))
                    if hdr_shot != last_shot:
                        errors.append(f"{label}: L2VA header names [Shot {hdr_shot}] but final shot is [Shot {last_shot}].")
                    if abs(hdr_sec - float(seconds)) > 0.01:
                        errors.append(f"{label}: L2VA header duration {hdr_sec:.2f}s does not match scene duration {seconds:.2f}s.")

        # 9. Ref2VA subject/audio definition & retention checks
        if h3_mode == "Ref2VA" and "subject_definitions" in raw_values:
            sub_defs = raw_values["subject_definitions"]
            defined_subjects = {int(n) for n in re.findall(r"<Subject\s+(\d+)>", sub_defs)}
            used_subjects = {int(n) for n in re.findall(r"<Subject\s+(\d+)>", raw_values.get("detailed_description", ""))}
            undef_subj = sorted(used_subjects - defined_subjects)
            if undef_subj:
                errors.append(f"{label}: detailed_description cites undefined <Subject {undef_subj}>.")
            for a_idx in range(1, spec["audios"] + 1):
                if f"<Audio {a_idx}>" not in sub_defs:
                    warnings.append(
                        f"{label}: Ref2VA binds <Audio {a_idx}> but subject_definitions does not define <Audio {a_idx}>."
                    )
            if re.search(r"\(\s*S\d+\s*\)", raw_values.get("retention_analysis", "")):
                warnings.append(f"{label}: retention_analysis should not contain (S#) speaker IDs.")
            if spec["pictures"] >= 3 and not re.search(r"scene|room|street|hall|interior|exterior|location|environment|background|setting", sub_defs, re.I):
                warnings.append(
                    f"{label}: Ref2VA uses {spec['pictures']} pictures with no obvious scene/environment anchor in subject_definitions."
                )

        # 10. Speech separation, speaker definitions, audio dual-binding & speech budget
        for fname, fval in raw_values.items():
            if fname != visual_field and "<d>" in fval:
                errors.append(f"{label}: spoken <d> dialogue must only appear in '{visual_field}:', not '{fname}:'.")

        summary_val = re.sub(r"^\[[^\]\n]+\]\s*", "", raw_values.get("summary", "").strip())
        norm_summary = _normalize_alnum(summary_val)
        norm_title = _normalize_alnum(str(scene.get("title") or ""))
        if norm_summary and norm_title and norm_summary == norm_title:
            errors.append(f"{label}: editorial scene title copied verbatim into 'summary:' (risk of spoken title leakage).")

        entries = _dialogue_entries(prompt)
        if entries:
            has_dialogue_any = True
            for entry in entries:
                if norm_summary and norm_summary == _normalize_alnum(entry["text"]):
                    errors.append(f"{label}: dialogue duplicated verbatim inside 'summary:'.")
                    break
            # Dual-binding check for configured voice references
            if spec["audios"] > 0:
                for a_idx in range(1, spec["audios"] + 1):
                    if f"<Audio {a_idx}>" not in prompt:
                        errors.append(
                            f"{label}: scene binds {spec['audios']} audio reference(s) with dialogue, but prompt never cites '<Audio {a_idx}>'."
                        )
            # Bare speaker token check
            for entry in entries:
                snippet = prompt[: entry["start"]][-120:]
                for bm in re.finditer(
                    r"(?:^|[\s,;:\"\'(\[])((?:(?:\w+[-–]?\w*)\s+){0,4}(?:speaker|speakers|voice))\s*\(\s*(S\d+)\s*\)",
                    snippet,
                    re.I,
                ):
                    words = bm.group(1).strip().lower().split()
                    generic = {"the", "a", "an", "off-screen", "offscreen", "on-screen", "onscreen", "speaker", "speakers", "voice", "dialogue"}
                    if set(words).issubset(generic):
                        errors.append(
                            f"{label}: bare speaker token '{bm.group(0).strip()}' lacks character/role/timbre description."
                        )
            # Speech timing budget & dead air
            speech_s, total_req_s = _estimate_speech_seconds(entries)
            avail_s = max(0.1, seconds - 0.70)
            if speech_s > avail_s * 1.25:
                errors.append(
                    f"{label}: estimated speech ({speech_s:.1f}s) far exceeds available {avail_s:.1f}s in {seconds}s scene (extend or split)."
                )
            elif speech_s > avail_s:
                warnings.append(
                    f"{label}: estimated speech ({speech_s:.1f}s) is tight for {seconds}s scene (recommend >= {math.ceil(total_req_s)}s)."
                )
            elif avail_s - speech_s > 2.2:
                warnings.append(
                    f"{label}: {avail_s - speech_s:.1f}s unused dialogue time in {seconds}s clip (review for dead-air repetition risk)."
                )
            # Sentence atomicity
            for entry in entries:
                txt = entry["text"].strip()
                if not txt:
                    continue
                if re.search(r"[,，、;；:：—\-]+\s*$|\b(?:and|or|but|because|so|then|if|when|although)\s*$", txt, re.I):
                    warnings.append(f"{label}: dialogue ends on a trailing comma/conjunction ('{txt[-16:]}').")
                elif len(txt) > 4 and not re.search(r"[。！？.!?…]+[\"”']?\s*$", txt) and "<scenetrans>" not in txt and "<cutoff>" not in txt:
                    warnings.append(f"{label}: dialogue lacks terminal punctuation ('{txt[-16:]}').")
            # Kinetic-dialogue collision
            for entry in entries:
                clause = re.split(r"[.!?。！？\n]", prompt[: entry["start"]])[-1].lower()
                for kp in _KINETIC_DIALOGUE_TERMS:
                    if kp in clause:
                        warnings.append(
                            f"{label}: heavy kinetic action ('{kp}') scheduled in the same clause as dialogue (decouple speech and action)."
                        )
                        break

        # 11. Voiceover closed-lips rule & soundscape cleanliness
        if "(S0)" in prompt:
            warnings.append(f"{label}: uses '(S0)'; official MiniMax H3 syntax uses 1-based '(S1)', '(S2)', ... speaker IDs.")
        has_vo = bool(entries) and any(k in prompt.lower() for k in ("off-screen", "voiceover", "画外音", "旁白"))
        if has_vo:
            if not re.search(r"</d>\s*[^.\n]{0,140}\b(?:lips?|mouth|beak)\b[^.\n]{0,60}\b(?:closed|shut)\b", visual_text, re.I):
                warnings.append(
                    f"{label}: off-screen voiceover missing official post-</d> closed-lips clause in '{visual_field}:'."
                )
        if _should_auto_enable_silent_acting(prompt, scene.get("cast") or ()) and not scene.get("silent_acting"):
            warnings.append(
                f"{label}: off-screen-only voiceover with on-stage character(s) has 'silent_acting' off "
                "(enable 'silent_acting: true' or re-import with import-spec to suppress unintended lip sync)."
            )
        soundscape = raw_values.get("overall_soundscape", "")
        if soundscape and re.search(r"\blips?\s+(?:remain|stay)\s+closed|mouth\s+closed|silent lips", soundscape, re.I):
            warnings.append(
                f"{label}: lip-closure direction found inside 'overall_soundscape:' (move immediately after </d> in '{visual_field}:')."
            )

        # 12. Meta-speech leakage, abstract emotions, and positive UI requests
        lower_prompt = prompt.lower()
        for meta in _META_SPEECH_TERMS:
            if meta in lower_prompt:
                warnings.append(f"{label}: contains meta-speech phrase {meta!r} that H3 may speak aloud; use physical closure instead.")
        bad_abs = [t for t in _ABSTRACT_TERMS if t in lower_prompt or t in prompt]
        if bad_abs:
            warnings.append(f"{label}: abstract mood phrase(s) {bad_abs[:3]}; replace with observable physical cues.")
        for ui_term in _UI_TEXT_TERMS:
            if _positive_ui_request(prompt, ui_term):
                warnings.append(f"{label}: prompt requests in-video '{ui_term}'; use Storyboard subtitles instead unless intentional.")

    # Board-wide advisories
    if generated_count >= 2 and t2va_count == generated_count and (has_dialogue_any or len(cast) > 0):
        warnings.append(
            f"All {generated_count} generated scenes are Text to video (T2VA) despite dialogue/cast; "
            "recurring characters should use Reference media (Ref2VA) or First / last frame (I2VA/FL2VA)."
        )
    if max_flow_run >= 4:
        warnings.append(
            f"Storyboard has a long unbroken flow chain ({max_flow_run} consecutive continuing scenes); "
            "long chains compound drift and cascade 'outdated' invalidations."
        )
    if outdated_nums:
        warnings.append(f"Outdated scene(s) needing re-render on GPU Studio: {outdated_nums}.")
    if isinstance(board.get("_partial_takes"), dict):
        omitted = board["_partial_takes"].get("omitted_takes") or []
        warnings.append(
            f"Local board holds partial takes (mode={board['_partial_takes'].get('mode')}, omitted_takes={len(omitted)}). "
            "Pushing with conflict=overwrite preserves omitted remote takes automatically."
        )

    return board_id, board_name, errors, warnings


# ---------------------------------------------------------------------------
# Subcommand: list
# ---------------------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> int:
    _load_dotenv_into_env()
    has_remote_url = bool(str(getattr(args, "url", "") or "").strip() or _env_or_dotenv("H3_WORKSHOP_URL"))
    use_local = bool(getattr(args, "local", False)) or (bool(args.workspace) and not args.url) or not has_remote_url
    if use_local:
        store, runtime, _service = _make_runtime(args.workspace)
        from h3_app.project_transfer.catalog import list_local_projects

        items = list_local_projects(store, runtime)
        if not args.all_kinds:
            items = [it for it in items if it.get("kind") == "storyboard"]
        print(f"Local workspace: {_workspace_label(args.workspace, runtime)} ({len(items)} item(s))")
        for it in items:
            print(f"  [{it.get('kind', '?'):12s}] {it.get('name')} (id={it.get('id')}, {it.get('summary', '')})")
        return 0

    url = _require_url(args)
    from h3_app.project_transfer.remote import fetch_remote_projects

    headers = _auth_headers(args.api_key, args.modal_key, args.modal_secret)
    data = fetch_remote_projects(url, headers=headers)
    items = data.get("projects") or []
    if not args.all_kinds:
        items = [it for it in items if it.get("kind") == "storyboard"]
    print(f"Remote Workshop: {url} ({len(items)} item(s))")
    for it in items:
        kind = it.get("kind") or "?"
        pid = it.get("id") or ""
        name = it.get("name") or pid
        summary = it.get("summary") or ""
        size_bytes = int(it.get("size_bytes") or 0)
        bits = [f"id={pid}"]
        if summary:
            bits.append(summary)
        if size_bytes > 0:
            bits.append(f"~{_format_mb(size_bytes)}")
        print(f"  [{kind:12s}] {name} ({', '.join(bits)})")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: pull
# ---------------------------------------------------------------------------

def cmd_pull(args: argparse.Namespace) -> int:
    _load_dotenv_into_env()
    url = _require_url(args)
    from h3_app.project_transfer.remote import import_remote_projects

    headers = _auth_headers(args.api_key, args.modal_key, args.modal_secret)
    remote_id, remote_name = _resolve_remote_board(url, args.project, headers=headers)
    store, runtime, _service = _make_runtime(args.workspace)

    print(
        f"Pulling storyboard '{remote_name}' (id={remote_id}, takes={args.takes}, conflict={args.conflict}) "
        f"from {url} -> {_workspace_label(args.workspace, runtime)} ..."
    )
    results = import_remote_projects(
        url,
        [("storyboard", remote_id, remote_name)],
        store=store,
        runtime=runtime,
        conflict=args.conflict,
        headers=headers,
        storyboard_takes=args.takes,
        progress=lambda frac, msg: print(f"  [pull {int(round(frac * 100)):3d}%] {msg}", flush=True),
    )
    print("Pull result:", json.dumps(results, indent=2, ensure_ascii=False))
    bad = [r for r in results if r.get("status") not in ("imported", "overwritten", "renamed", "up_to_date", "skipped")]
    if bad:
        raise SystemExit(f"Pull failed: {bad}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: inspect (+ conditioning & take contact sheets)
# ---------------------------------------------------------------------------

def _render_conditioning_sheets(
    board: dict[str, Any], out_dir: Path, output_dir: Path
) -> list[Path]:
    from PIL import Image, ImageDraw, ImageOps
    from h3_app import storyboard as sb

    tiles: list[tuple[str, Path]] = []
    for member in board.get("cast") or []:
        p = _resolve_output_or_abs(member.get("image"), output_dir)
        if p and p.is_file():
            tiles.append((f"CAST · {member.get('name')}", p))

    for idx, scene in enumerate(board.get("scenes") or [], 1):
        if sb.is_media(scene):
            continue
        media = sb.scene_media(scene)
        flow = sb.flows_from_previous(board, idx - 1)
        if media["mode"] == sb.FRAMES:
            if media["first_image"]:
                p = _resolve_output_or_abs(media["first_image"], output_dir)
                if p and p.is_file():
                    tag = f"S{idx:02d} FIRST (IGNORED:flow)" if flow else f"S{idx:02d} <Pic 1> FIRST"
                    tiles.append((tag, p))
            if media["last_image"]:
                p = _resolve_output_or_abs(media["last_image"], output_dir)
                if p and p.is_file():
                    pic_n = 1 if (flow or not media["first_image"]) else 2
                    tiles.append((f"S{idx:02d} <Pic {pic_n}> LAST", p))
        elif media["mode"] == sb.REFERENCES:
            cast_cnt = len(sb.model.selected_cast(board, scene))
            for r_i, raw in enumerate(media["ref_images"], 1):
                p = _resolve_output_or_abs(raw, output_dir)
                if p and p.is_file():
                    tiles.append((f"S{idx:02d} <Pic {cast_cnt + r_i}> REF", p))

    if not tiles:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    per_sheet = 9
    cols, tw, th, pad, lh = 3, 520, 300, 14, 30
    for page in range(0, len(tiles), per_sheet):
        chunk = tiles[page : page + per_sheet]
        nrows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * (tw + pad) + pad, nrows * (th + lh + pad) + pad), (15, 20, 29))
        cdraw = ImageDraw.Draw(canvas)
        for i, (caption, path) in enumerate(chunk):
            r_i, c_i = divmod(i, cols)
            x = pad + c_i * (tw + pad)
            y = pad + r_i * (th + lh + pad)
            dims = "?"
            try:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    dims = f"{im.width}x{im.height}"
                    im.thumbnail((tw, th))
                    ox = x + (tw - im.width) // 2
                    oy = y + (th - im.height) // 2
                    cdraw.rectangle([x, y, x + tw, y + th], fill=(8, 11, 18))
                    canvas.paste(im, (ox, oy))
            except Exception:
                cdraw.rectangle([x, y, x + tw, y + th], fill=(45, 20, 24))
            cdraw.rectangle([x, y + th, x + tw, y + th + lh], fill=(24, 32, 48))
            cdraw.text((x + 8, y + th + 7), f"{caption} · {dims}", fill=(241, 245, 249))
        sheet_path = out_dir / f"conditioning_sheet_{(page // per_sheet) + 1}.jpg"
        canvas.save(sheet_path, "JPEG", quality=88)
        saved.append(sheet_path)
    return saved


def _render_takes_sheets(
    board: dict[str, Any], out_dir: Path, output_dir: Path
) -> list[Path]:
    from PIL import Image, ImageDraw
    from h3_app import media_review, storyboard as sb
    from h3_app.storyboard import clip

    if shutil.which("ffmpeg") is None:
        print("  [sheets] ffmpeg not found; skipping take triptych contact sheets.")
        return []

    states = sb.scene_states(board)
    rows_to_draw: list[tuple[int, dict[str, Any], Path, str, str]] = []
    for idx, scene in enumerate(board.get("scenes") or []):
        take = sb.active_take(board, scene)
        raw_vid = (take.get("video") if take else None) or (scene.get("video") if sb.is_media(scene) else None)
        vpath = _resolve_output_or_abs(raw_vid, output_dir)
        if vpath is None or not vpath.is_file():
            continue
        link_lbl = "OPEN" if idx == 0 else ("FLOW" if sb.flows_from_previous(board, idx) else "CUT")
        rev = media_review.public(str(vpath))
        score_str = f"score={rev['score']}/100" if (rev and rev.get("score") is not None) else ""
        header = (
            f"S{idx + 1:02d} [{link_lbl}] {scene.get('title', '')[:34]} · {sb.runs_as(board, idx)} · "
            f"{states[idx].upper()} · {sb.new_seconds(board, idx):.1f}s"
            + (f" · {score_str}" if score_str else "")
        )
        rows_to_draw.append((idx, scene, vpath, header, states[idx]))

    if not rows_to_draw:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    per_sheet = 6
    tw, th, pad, lh = 420, 236, 12, 28
    strip_w = 3 * tw + 2 * pad
    with TemporaryDirectory(prefix="sb-sheets-") as tmp:
        tmp_dir = Path(tmp)
        for page in range(0, len(rows_to_draw), per_sheet):
            chunk = rows_to_draw[page : page + per_sheet]
            canvas_h = pad + len(chunk) * (th + lh + pad)
            canvas = Image.new("RGB", (strip_w + 2 * pad, canvas_h), (13, 17, 25))
            cdraw = ImageDraw.Draw(canvas)
            for row_i, (idx, scene, vpath, header, state) in enumerate(chunk):
                y0 = pad + row_i * (th + lh + pad)
                bar_col = (24, 52, 42) if state == sb.DONE else (68, 44, 22)
                cdraw.rectangle([pad, y0, pad + strip_w, y0 + lh], fill=bar_col)
                cdraw.text((pad + 10, y0 + 7), header, fill=(241, 245, 249))
                try:
                    info = clip.probe(vpath)
                    dur = float(info.get("seconds") or 1.0)
                except Exception:
                    dur = float(scene.get("seconds") or 5.0)
                stamps: list[tuple[str, float | None]] = [
                    ("START", 0.05),
                    ("MID", max(0.1, dur * 0.5)),
                    ("END", None),
                ]
                for col_i, (lbl, sec) in enumerate(stamps):
                    x = pad + col_i * (tw + pad)
                    y = y0 + lh
                    frame_path = tmp_dir / f"s{idx}_{col_i}.jpg"
                    cdraw.rectangle([x, y, x + tw, y + th], fill=(8, 11, 18))
                    try:
                        clip.still(vpath, sec, frame_path, width=tw)
                        with Image.open(frame_path) as im:
                            im = im.convert("RGB")
                            im.thumbnail((tw, th))
                            canvas.paste(im, (x + (tw - im.width) // 2, y + (th - im.height) // 2))
                    except Exception:
                        cdraw.text((x + 12, y + th // 2), f"{lbl}: unavailable", fill=(248, 113, 113))
                    cdraw.rectangle([x + 4, y + 4, x + 64, y + 22], fill=(10, 14, 22))
                    cdraw.text((x + 8, y + 6), lbl, fill=(56, 189, 248))
            sheet_path = out_dir / f"takes_sheet_{(page // per_sheet) + 1}.jpg"
            canvas.save(sheet_path, "JPEG", quality=88)
            saved.append(sheet_path)
    return saved


def cmd_inspect(args: argparse.Namespace) -> int:
    from h3_app import media_review, storyboard as sb
    from h3_app.storyboard import subtitles

    store, runtime, service = _make_runtime(args.workspace)
    board_id, board_name, board = _resolve_local_board(store, args.project)
    states = sb.scene_states(board)
    w, h = sb.canvas(board["profile"])
    usage = service.disk_usage(board)
    done_cnt = states.count(sb.DONE)
    outdated_cnt = states.count(sb.OUTDATED)
    draft_cnt = states.count(sb.DRAFT)

    print(f"Storyboard: {board_name} (id={board_id})")
    print(f"  Profile:   {sb.profile_summary(board['profile'])} | Canvas: {w}x{h} | Total: {sb.total_seconds(board):.1f}s")
    print(
        f"  Scenes:    {len(board['scenes'])} total (done={done_cnt}, outdated={outdated_cnt}, draft={draft_cnt}) | "
        f"Versions: {len(board.get('versions') or [])}"
    )
    print(
        f"  Settings:  auto_subtitles={board.get('auto_subtitles', False)} "
        f"subtitle_language={board.get('subtitle_language', subtitles.TARGET_LANGUAGES[0])} "
        f"auto_score={bool(board.get('auto_score', False))}"
    )
    print(
        f"  Storage:   {_format_mb(usage['total_bytes'])} total "
        f"(takes={_format_mb(usage['take_bytes'])}, unused={_format_mb(usage['unused_take_bytes'])}, "
        f"media={_format_mb(usage['media_bytes'])}, cast={_format_mb(usage['cast_bytes'])})"
    )
    if isinstance(board.get("_partial_takes"), dict):
        pt = board["_partial_takes"]
        print(
            f"  Partial:   mode={pt.get('mode')} omitted_takes={len(pt.get('omitted_takes') or [])} "
            f"omitted_versions={bool(pt.get('omitted_versions'))}"
        )
    cast = board.get("cast") or []
    if cast:
        cast_desc = ", ".join(
            f"{m['name']} ({'ok' if (_resolve_output_or_abs(m.get('image'), runtime.output_dir) or Path()).is_file() else 'MISSING'})"
            for m in cast
        )
        print(f"  Cast ({len(cast)}):  {cast_desc}")
    else:
        print("  Cast (0):  none")

    print("\nScenes:")
    for idx, scene in enumerate(board["scenes"]):
        snum = idx + 1
        key = scene.get("key") or scene["id"][:8]
        link_lbl = "open" if idx == 0 else ("flow" if sb.flows_from_previous(board, idx) else "cut")
        runs = sb.runs_as(board, idx)
        added = sb.new_seconds(board, idx)
        state = states[idx]
        spec = _effective_scene_spec(board, idx)
        media_tag = (
            f"clip={Path(str(scene.get('video') or '-')).name}"
            if sb.is_media(scene)
            else f"pic={spec['pictures']} vid={spec['videos']} aud={spec['audios']}"
            + (
                f" silent={float(scene.get('silent_acting_strength', 0.5)):g}"
                if scene.get("silent_acting")
                else ""
            )
        )
        take = sb.active_take(board, scene)
        take_bits = f"takes={len(scene.get('takes') or [])}"
        score_bits = ""
        sub_bits = ""
        if take is not None:
            t_idx = (scene["takes"].index(scene["in_use"]) + 1) if scene.get("in_use") in (scene.get("takes") or []) else 0
            src = take.get("source") or f"seed={take.get('seed')}"
            if take.get("omitted"):
                take_bits += f" active=#{t_idx}(OMITTED)"
            else:
                vpath = _resolve_output_or_abs(take.get("video"), runtime.output_dir)
                exists = bool(vpath and vpath.is_file())
                take_bits += f" active=#{t_idx}({src}{'' if exists else ',MISSING'})"
                if exists:
                    rev = media_review.public(str(vpath))
                    if rev and rev.get("status") == media_review.DONE:
                        sc = rev.get("score")
                        aspects = rev.get("scores") or {}
                        weak = sorted(
                            ((k, v) for k, v in aspects.items() if isinstance(v, (int, float))),
                            key=lambda kv: kv[1],
                        )
                        weak_str = f" low:{weak[0][0]}={weak[0][1]}" if weak and weak[0][1] < 75 else ""
                        if sc is not None:
                            score_bits = f" | score={sc}{weak_str}"
                    llm_rev = media_review.public_llm(str(vpath))
                    if llm_rev and llm_rev.get("status") == "done":
                        n_iss = len(llm_rev.get("issues") or [])
                        score_bits += f" llm_issues={n_iss}"
            sub_src = subtitles.subtitle_source(take)
            sub_cnt = len(subtitles.take_lines(take))
            if sub_cnt:
                langs = list((take.get("subtitle_translations") or {}).keys())
                sub_bits = f" | subs={sub_src}({sub_cnt}" + (f",{','.join(langs)}" if langs else "") + ")"
        issues = sb.scene_issues(board, idx, states)
        iss_str = f" | issues={'; '.join(issues)}" if issues else ""
        print(
            f"  #{snum:02d} [{key:10s}] {state:8s} {link_lbl:4s} {runs:15s} "
            f"{scene['seconds']:2d}s(+{added:4.1f}s) | {media_tag:17s} | {take_bits}{score_bits}{sub_bits}{iss_str}"
        )

    if args.sheets:
        out_dir = Path(args.sheets)
        c_sheets = _render_conditioning_sheets(board, out_dir, runtime.output_dir)
        t_sheets = _render_takes_sheets(board, out_dir, runtime.output_dir)
        for p in (*c_sheets, *t_sheets):
            print(f"Saved contact sheet: {p}")
        if not c_sheets and not t_sheets:
            print("No conditioning images or active take videos found to render contact sheets.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: validate
# ---------------------------------------------------------------------------

def cmd_validate(args: argparse.Namespace) -> int:
    board_id, board_name, errors, warnings = _validate_storyboard(
        args.workspace,
        args.project,
        allow_draft_prompts=args.allow_draft_prompts,
    )
    print(
        f"Validation for Storyboard '{board_name}' (id={board_id}): "
        f"{len(errors)} error(s), {len(warnings)} warning(s)"
    )
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    if errors or (args.strict and warnings):
        raise SystemExit(1)
    print("VALIDATION PASSED!")
    return 0


# ---------------------------------------------------------------------------
# Subcommands: gen-images & gen-voices (local conditioning media prep)
# ---------------------------------------------------------------------------

def cmd_gen_images(args: argparse.Namespace) -> int:
    import conditioning_media as cm

    cm.load_dotenv_into_env()
    size_str = args.size or cm.env_or_dotenv("IMAGE_SIZE") or "1920x1088"
    width, height = cm._parse_size(size_str)
    quality = args.quality or cm.env_or_dotenv("IMAGE_QUALITY") or "low"
    models = tuple(m.strip() for m in args.models.split(",") if m.strip()) if args.models else None
    endpoints = tuple(e.strip() for e in args.endpoints.split(",") if e.strip()) if args.endpoints else None

    if args.spec:
        results = cm.generate_images_from_spec(
            Path(args.spec),
            out_dir=Path(args.out_dir) if args.out_dir else None,
            stage=args.stage,
            assets=args.asset or None,
            engine=args.engine,
            fallback_engine=args.fallback_engine,
            models=models,
            endpoints=endpoints,
            quality=quality,
            width=width,
            height=height,
            workers=int(args.workers),
            force=args.force,
            dry_run=args.dry_run,
            nb_model=args.nb_model,
            nb_resolution=args.resolution,
            nb_aspect_ratio=args.aspect_ratio,
            nb_thinking=args.thinking,
        )
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0

    if not args.prompt or not args.out:
        raise SystemExit("Provide either --spec <REF_ASSETS_SPEC_JSON> or both --prompt and --out.")
    if args.dry_run:
        print(
            f"[dry-run] Would generate {args.out} via engine={args.engine} "
            f"(models={models or cm.default_gpt_image_models()}, endpoints={endpoints or 'primary+failback'}, "
            f"size={width}x{height}, quality={quality}, refs={len(args.ref or [])})"
        )
        return 0
    results = cm.generate_one_image(
        args.prompt,
        Path(args.out),
        references=[Path(r) for r in (args.ref or [])],
        engine=args.engine,
        fallback_engine=args.fallback_engine,
        models=models,
        endpoints=endpoints,
        quality=quality,
        width=width,
        height=height,
        variants=int(args.variants),
        nb_model=args.nb_model,
        nb_resolution=args.resolution,
        nb_aspect_ratio=args.aspect_ratio,
        nb_thinking=args.thinking,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def cmd_gen_voices(args: argparse.Namespace) -> int:
    import conditioning_media as cm

    cm.load_dotenv_into_env()
    if args.spec:
        items = cm.parse_voice_profiles_spec(
            Path(args.spec),
            out_dir=Path(args.out_dir) if args.out_dir else None,
            speakers_filter=args.speaker or None,
        )
    else:
        if not args.description or not args.text or not args.out:
            raise SystemExit("Provide either --spec <VOICE_PROFILES_JSON> or --description, --text, and --out.")
        items = [
            {
                "id": Path(args.out).stem,
                "description": args.description,
                "text": args.text,
                "language": args.language,
                "out_path": Path(args.out),
            }
        ]
    results = cm.generate_voices(
        items,
        backend=args.backend,
        voice_url=args.voice_url,
        timeout=args.timeout,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# Subcommands: export-spec & import-spec
# ---------------------------------------------------------------------------

def _slug(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text or "").strip()).strip("_")
    return (cleaned[:40] or fallback)


def cmd_export_spec(args: argparse.Namespace) -> int:
    from h3_app import storyboard as sb

    store, runtime, _service = _make_runtime(args.workspace)
    board_id, board_name, board = _resolve_local_board(store, args.project)
    out_dir = Path(args.out).resolve()
    prompts_dir = out_dir / "prompts"
    cast_out = out_dir / "cast"
    media_out = out_dir / "media"
    for d in (out_dir, prompts_dir, cast_out, media_out):
        d.mkdir(parents=True, exist_ok=True)

    copied_media: dict[Path, str] = {}
    used_names: dict[str, set[str]] = {"cast": set(), "media": set()}

    def export_asset(raw: Any, subdir: str, target_dir: Path) -> str | None:
        src = _resolve_output_or_abs(raw, runtime.output_dir)
        if src is None or not src.is_file():
            return None
        resolved = src.resolve()
        if resolved in copied_media:
            return copied_media[resolved]
        name = src.name
        n = 2
        while name in used_names[subdir]:
            name = f"{src.stem}_{n}{src.suffix}"
            n += 1
        used_names[subdir].add(name)
        shutil.copy2(resolved, target_dir / name)
        rel = f"{subdir}/{name}"
        copied_media[resolved] = rel
        return rel

    cast_entries = []
    for member in board.get("cast") or []:
        rel = export_asset(member.get("image"), "cast", cast_out)
        if rel:
            cast_entries.append({"name": member["name"], "image": rel})

    scene_entries = []
    for idx, scene in enumerate(board.get("scenes") or [], 1):
        key = str(scene.get("key") or scene["id"])
        if sb.is_media(scene):
            entry: dict[str, Any] = {
                "key": key,
                "kind": sb.MEDIA,
                "title": scene.get("title") or sb.VIDEO_FROM_MEDIA,
                "fit": scene.get("fit", sb.RESIZE),
                "video_in": scene.get("video_in", 0.0),
                "video_out": scene.get("video_out"),
            }
            if scene.get("video"):
                rel_v = export_asset(scene["video"], "media", media_out)
                if rel_v:
                    entry["video"] = rel_v
            scene_entries.append(entry)
            continue

        media = sb.scene_media(scene)
        prompt_fname = f"{idx:02d}_{_slug(scene.get('key') or scene.get('title'), f'scene_{idx:02d}')}.txt"
        (prompts_dir / prompt_fname).write_text(str(scene.get("prompt") or ""), encoding="utf-8")
        entry = {
            "key": key,
            "title": scene.get("title") or f"Scene {idx}",
            "prompt_file": f"prompts/{prompt_fname}",
            "seconds": int(scene["seconds"]),
            "link": scene.get("link", sb.FLOW),
            "mode": media["mode"],
            "cast": list(scene.get("cast") or []),
            "overlap": int(scene.get("overlap", sb.model.DEFAULT_OVERLAP)),
            "seed": int(scene.get("seed", -1)),
            "takes_per_run": int(scene.get("takes_per_run", 1)),
        }
        if scene.get("silent_acting"):
            entry["silent_acting"] = True
            entry["silent_acting_strength"] = round(float(scene.get("silent_acting_strength", 0.5)), 2)
        if media["first_image"]:
            rel = export_asset(media["first_image"], "media", media_out)
            if rel:
                entry["first_image"] = rel
        if media["last_image"]:
            rel = export_asset(media["last_image"], "media", media_out)
            if rel:
                entry["last_image"] = rel
        for list_field in ("ref_images", "ref_videos", "ref_audios"):
            rels = [export_asset(p, "media", media_out) for p in media[list_field]]
            rels = [r for r in rels if r]
            if rels:
                entry[list_field] = rels
        scene_entries.append(entry)

    spec = {
        "storyboard_id": board_id,
        "name": board_name,
        "settings": dict(board.get("profile") or {}),
        "cast": cast_entries,
        "scenes": scene_entries,
    }
    spec_path = out_dir / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Exported Storyboard '{board_name}' (id={board_id}) -> {out_dir}\n"
        f"  spec: {spec_path} ({len(scene_entries)} scenes, {len(cast_entries)} cast, {len(copied_media)} media files)"
    )
    return 0


def _adapt_continuing_frame_prompt(prompt: str, *, runs_as: str, seconds: int) -> str:
    """Adapt an I2VA/FL2VA prompt when a scene runs as a continuing Last frame (L2VA) or T2VA."""
    body = re.sub(
        r"^(?:For the target video,[^\n]*|How the reference pictures align with the target video[^\n]*)\n+",
        "",
        str(prompt or "").strip(),
    ).strip()
    shots = [int(n) for n in re.findall(r"\[Shot (\d+)\]", body)]
    last_shot = max(shots, default=1)
    if runs_as == "Last frame":
        body = re.sub(r"<Picture\s+1>", "the continuing opening frame", body)
        body = re.sub(r"<Picture\s+2>", "<Picture 1>", body)
        if not body.startswith("integrated_multimodal_description:"):
            body = f"integrated_multimodal_description: {body}"
        hdr = (
            f"How the reference pictures align with the target video — <Picture 1> (from [Shot {last_shot}]) "
            f"aligns with the {float(seconds):05.2f}-second mark of the target video."
        )
        return f"{hdr}\n\n{body}"
    if runs_as == "Text to video":
        body = re.sub(r"<Picture\s+1>", "the continuing opening frame", body)
        body = re.sub(r"<Picture\s+2>", "the ending composition", body)
        if not body.startswith("integrated_multimodal_description:"):
            body = f"integrated_multimodal_description: {body}"
        return body
    return str(prompt or "").strip()


def cmd_import_spec(args: argparse.Namespace) -> int:
    from h3_app import storyboard as sb
    from h3_app.storyboard.bridge import soundstage_plan

    store, runtime, service = _make_runtime(args.workspace)

    if args.from_soundstage:
        ss_name = str(args.from_soundstage).strip()
        project_data, _ = store.soundstage_project(ss_name)
        spec, cast_files = soundstage_plan(
            ss_name, project_data, for_import=True, usual_seconds=int(args.usual_seconds)
        )
        if not spec.get("scenes"):
            raise SystemExit(f"Soundstage project {ss_name!r} has no visual shots or script text.")
        cast_by_name = {Path(p).name: p for p in cast_files}
        for member in spec.get("cast") or []:
            if member.get("image") in cast_by_name:
                member["image"] = cast_by_name[member["image"]]
        spec_dir = runtime.outputs_dir if _is_shared_local_workspace(args.workspace) else Path(args.workspace).resolve()
    else:
        if not args.spec:
            raise SystemExit("Provide --spec <SPEC_JSON> or --from-soundstage <SOUNDSTAGE_NAME>.")
        spec_path = Path(args.spec).resolve()
        if not spec_path.is_file():
            raise SystemExit(f"Spec file not found: {spec_path}")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec_dir = spec_path.parent

    if not isinstance(spec, dict) or not spec.get("scenes"):
        raise SystemExit("Spec must be a JSON object with a non-empty 'scenes' list.")

    search_roots = [spec_dir]
    if args.media_dir:
        search_roots.insert(0, Path(args.media_dir).resolve())

    def resolve_media(raw: Any, label: str) -> str:
        s = str(raw or "").strip()
        if not s:
            raise SystemExit(f"Empty media path for {label}.")
        p = Path(s)
        if p.is_absolute() and p.is_file():
            return str(p)
        for root in search_roots:
            cand = root / s
            if cand.is_file():
                return str(cand.resolve())
            cand_name = root / p.name
            if cand_name.is_file():
                return str(cand_name.resolve())
        raise SystemExit(f"Missing media file for {label}: {s} (searched {[str(r) for r in search_roots]})")

    existing_id: str | None = None
    existing_board: dict[str, Any] | None = None
    target_selector = args.project or (None if args.new else spec.get("storyboard_id"))
    if target_selector and not args.new:
        try:
            existing_id, _, existing_board = _resolve_local_board(store, str(target_selector))
        except SystemExit:
            if args.project:
                raise
            existing_id, existing_board = None, None

    defaults = sb.request_defaults()
    settings_in = spec.get("settings")
    if settings_in is not None:
        if not isinstance(settings_in, dict):
            raise SystemExit("'settings' in spec must be a JSON object.")
        unknown_s = sorted(set(settings_in) - set(sb.PROFILE_FIELDS))
        if unknown_s:
            raise SystemExit(f"Unknown H3 profile setting(s) in spec: {unknown_s}")
        base_profile = dict(existing_board["profile"]) if existing_board is not None else dict(defaults)
        profile = sb.make_profile({**base_profile, **settings_in}, defaults)
    elif existing_board is None:
        profile = sb.make_profile(defaults, defaults)
    else:
        profile = None

    cast_in = spec.get("cast")
    cast_pairs: list[tuple[str, str]] | None = None
    if cast_in is not None:
        cast_pairs = []
        for idx, member in enumerate(cast_in, 1):
            cname = str(member.get("name") or "").strip()
            cimg = resolve_media(member.get("image"), f"cast #{idx} ({cname})")
            cast_pairs.append((cname, cimg))
        cast_names = {n for n, _ in cast_pairs}
    elif existing_board is not None:
        cast_names = {str(m["name"]) for m in existing_board.get("cast") or []}
    else:
        cast_names = set()

    planned_scenes: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for idx, item in enumerate(spec["scenes"], 1):
        key = item.get("key")
        if key is not None:
            key = str(key).strip()
            if key in seen_keys:
                raise SystemExit(f"Scene {idx}: duplicate key {key!r}.")
            seen_keys.add(key)
        kind = item.get("kind")
        if kind == sb.MEDIA:
            planned: dict[str, Any] = {"kind": sb.MEDIA}
            if item.get("title"):
                planned["title"] = str(item["title"])[:120]
            for f in ("video_in", "video_out"):
                if f in item:
                    planned[f] = None if item[f] is None else float(item[f])
            if "fit" in item:
                planned["fit"] = str(item["fit"])
            if key:
                planned["key"] = key
            planned["media"] = {"video": resolve_media(item["video"], f"scene {idx} video")} if item.get("video") else {}
            planned_scenes.append(planned)
            continue

        if item.get("prompt_file"):
            pf = Path(resolve_media(item["prompt_file"], f"scene {idx} prompt_file"))
            prompt = pf.read_text(encoding="utf-8").strip()
        else:
            prompt = str(item.get("prompt") or "").strip()

        mode = str(item.get("mode") or sb.TEXT)
        link = str(item.get("link") or (sb.CUT if idx == 1 else sb.FLOW))
        seconds = int(item.get("seconds", 5))
        sc_cast = [str(c) for c in (item.get("cast") or ())]
        missing_cast = sorted(set(sc_cast) - cast_names)
        if missing_cast:
            raise SystemExit(f"Scene {idx} references cast member(s) not in board cast: {missing_cast}")

        media: dict[str, Any] = {}
        for single_f in ("first_image", "last_image"):
            if item.get(single_f):
                media[single_f] = resolve_media(item[single_f], f"scene {idx} {single_f}")
        for list_f in ("ref_images", "ref_videos", "ref_audios"):
            raw_list = item.get(list_f)
            if raw_list:
                items_list = raw_list if isinstance(raw_list, list) else [raw_list]
                media[list_f] = [resolve_media(x, f"scene {idx} {list_f}") for x in items_list]

        flow = idx > 1 and link == sb.FLOW
        if flow and mode == sb.FRAMES and item.get("auto_adapt_continuing"):
            media.pop("first_image", None)
            if media.get("last_image"):
                prompt = _adapt_continuing_frame_prompt(prompt, runs_as="Last frame", seconds=seconds)
            else:
                mode = sb.TEXT
                prompt = _adapt_continuing_frame_prompt(prompt, runs_as="Text to video", seconds=seconds)

        planned = {
            "prompt": prompt,
            "seconds": seconds,
            "link": link,
            "mode": mode,
            "cast": sc_cast,
            "media": media,
        }
        if item.get("title"):
            planned["title"] = str(item["title"])[:120]
        if key:
            planned["key"] = key
        for int_f in ("overlap", "seed", "takes_per_run"):
            if item.get(int_f) is not None:
                planned[int_f] = int(item[int_f])
        if "silent_acting" in item and item["silent_acting"] is not None:
            planned["silent_acting"] = bool(item["silent_acting"])
            if item.get("silent_acting_strength") is not None:
                planned["silent_acting_strength"] = round(float(item["silent_acting_strength"]), 2)
        elif _should_auto_enable_silent_acting(prompt, sc_cast):
            from h3_app.catalog import DEFAULT_SILENT_ACTING_STRENGTH
            planned["silent_acting"] = True
            planned["silent_acting_strength"] = (
                round(float(item["silent_acting_strength"]), 2)
                if item.get("silent_acting_strength") is not None
                else DEFAULT_SILENT_ACTING_STRENGTH
            )
            print(
                f"  Auto-enabled Silent Acting ({planned['silent_acting_strength']:g}) on scene #{idx} "
                f"'{planned.get('title', key or idx)}' (off-screen-only voiceover with on-stage character)."
            )
        planned_scenes.append(planned)

    board_name = str(args.name or spec.get("name") or (existing_board["name"] if existing_board else "Untitled storyboard"))[:120]
    owner = "local"

    if existing_id is None:
        assert profile is not None
        board_id = service.create(owner, board_name, profile)
        try:
            changes = service.sync(owner, board_id, planned_scenes, name=board_name, cast=cast_pairs or [])
        except Exception:
            service.delete(owner, board_id)
            raise
        action = "Created"
    else:
        # Backfill scene["key"] = scene["id"] on UI-created boards when incoming keys match existing scene IDs,
        # so StoryboardService.sync preserves every existing take and DONE state!
        incoming_keys = {s.get("key") for s in planned_scenes if s.get("key")}

        def backfill_keys(b: dict[str, Any]) -> bool:
            changed = False
            for sc in b.get("scenes") or []:
                if not sc.get("key") and sc.get("id") in incoming_keys:
                    sc["key"] = sc["id"]
                    changed = True
            return changed

        service.change(owner, existing_id, backfill_keys)
        board_id = existing_id
        changes = service.sync(
            owner,
            board_id,
            planned_scenes,
            name=board_name,
            profile=profile,
            cast=cast_pairs,
        )
        action = "Updated"

    final_board = service.load(owner, board_id)
    states = sb.scene_states(final_board)
    print(f"{action} Storyboard '{final_board['name']}' (id={board_id})")
    print("  Changes:", json.dumps(changes, ensure_ascii=False))
    for i, (sc, st) in enumerate(zip(final_board["scenes"], states), 1):
        sa_tag = f" · silent={float(sc.get('silent_acting_strength', 0.5)):g}" if sc.get("silent_acting") else ""
        print(f"  #{i:02d} [{sc.get('key') or sc['id'][:8]}] {st:8s} · {sb.runs_as(final_board, i - 1)}{sa_tag} · {sc['title']}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: review (Gemini Decision score, multimodal review, rank, continuity)
# ---------------------------------------------------------------------------

def _select_scene_indices(board: dict[str, Any], selector: str | None) -> list[int]:
    scenes = board.get("scenes") or []
    if not selector:
        return list(range(len(scenes)))
    q = str(selector).strip()
    if q.isdigit():
        idx = int(q) - 1
        if 0 <= idx < len(scenes):
            return [idx]
        raise SystemExit(f"Scene number {q} out of range (1..{len(scenes)}).")
    for idx, sc in enumerate(scenes):
        if sc.get("id") == q or sc.get("key") == q or str(sc.get("title") or "").casefold() == q.casefold():
            return [idx]
    raise SystemExit(f"Scene {q!r} not found.")


def cmd_review(args: argparse.Namespace) -> int:
    _load_dotenv_into_env()
    from h3_app import storyboard as sb, take_review

    store, runtime, service = _make_runtime(args.workspace)
    board_id, board_name, board = _resolve_local_board(store, args.project)
    api_key = str(args.gemini_api_key or _env_or_dotenv("GEMINI_API_KEY") or "").strip()

    if args.action == "continuity":
        shot_entries: list[tuple[int, str, Path]] = []
        context_lines = [f"Storyboard: {board_name}"]
        for idx, sc in enumerate(board.get("scenes") or []):
            take = sb.active_take(board, sc)
            vpath = _resolve_output_or_abs(take.get("video") if take else None, runtime.output_dir)
            if vpath and vpath.is_file():
                shot_entries.append((idx + 1, str(sc.get("title") or ""), vpath))
                prompt_head = " ".join(str(sc.get("prompt") or "").split())[:140]
                context_lines.append(f"Shot {len(shot_entries)} (Scene {idx + 1} - {sc.get('title', '')}): {prompt_head}")
        if len(shot_entries) < 2:
            print("Need at least 2 scenes with active take videos on disk to run continuity audit.")
            return 0
        # audit_storyboard_continuity checks up to 6 clips per call; slide overlapping windows for longer boards.
        all_pairs: list[dict[str, Any]] = []
        all_issues: list[str] = []
        step = 5
        for start in range(0, len(shot_entries) - 1, step):
            window = shot_entries[start : start + 6]
            if len(window) < 2:
                break
            win_ctx = "\n".join([context_lines[0], *context_lines[1 + start : 1 + start + len(window)]])
            res = take_review.audit_storyboard_continuity(
                [p for _, _, p in window],
                scene_context=win_ctx,
                api_key=api_key,
            )
            for pair in res.get("pairs") or []:
                f_idx = start + int(pair["from_shot"]) - 1
                t_idx = start + int(pair["to_shot"]) - 1
                mapped = {
                    **pair,
                    "from_scene": window[int(pair["from_shot"]) - 1][0],
                    "to_scene": window[int(pair["to_shot"]) - 1][0],
                }
                all_pairs.append(mapped)
                if not mapped.get("ok"):
                    all_issues.append(
                        f"Scene {mapped['from_scene']} -> Scene {mapped['to_scene']}: {', '.join(mapped.get('issues') or [])}"
                    )
        print(json.dumps({"storyboard": board_name, "overall_ok": not all_issues, "issues": all_issues, "pairs": all_pairs}, indent=2, ensure_ascii=False))
        return 0

    indices = _select_scene_indices(board, args.scene)
    for idx in indices:
        scene = board["scenes"][idx]
        if sb.is_media(scene):
            continue
        if args.action == "rank":
            valid_ids = [
                tid
                for tid in (scene.get("takes") or [])
                if (_resolve_output_or_abs((board["takes"].get(tid) or {}).get("video"), runtime.output_dir) or Path()).is_file()
            ]
            if len(valid_ids) < 2:
                if args.scene:
                    print(f"Scene {idx + 1}: only {len(valid_ids)} valid take(s) on disk; need >= 2 to rank.")
                continue
            take_input, _ = take_review.storyboard_take_input(
                board, idx, valid_ids[0], cast_dir=service.cast_dir(board_id)
            )
            paths = [
                _resolve_output_or_abs(board["takes"][tid]["video"], runtime.output_dir)
                for tid in valid_ids
            ]
            ranked = take_review.rank_takes_comparative(
                [p for p in paths if p is not None],
                prompt=str(scene.get("prompt") or take_input.prompt or ""),
                references=list(take_input.references)[:4],
                api_key=api_key,
            )
            win_idx = max(0, min(len(valid_ids) - 1, int(ranked.get("winner_index") or 0)))
            winner_id = valid_ids[win_idx]
            print(f"Scene {idx + 1} ({scene['title']}): winner=Take #{win_idx + 1} ({winner_id[:8]})", json.dumps(ranked, ensure_ascii=False))
            if args.apply and scene.get("in_use") != winner_id:
                board = service.use_take("local", board_id, scene["id"], winner_id)
                print(f"  -> Applied: switched Scene {idx + 1} in_use to {winner_id}")
            continue

        # score or review on one take
        tid = scene.get("in_use")
        if args.take:
            if args.take.isdigit():
                tnum = int(args.take) - 1
                takes_list = scene.get("takes") or []
                if not (0 <= tnum < len(takes_list)):
                    raise SystemExit(f"Scene {idx + 1}: take #{args.take} out of range.")
                tid = takes_list[tnum]
            else:
                tid = args.take
        if not tid:
            continue
        take = board["takes"].get(tid)
        vpath = _resolve_output_or_abs(take.get("video") if take else None, runtime.output_dir)
        if not vpath or not vpath.is_file():
            continue
        take_input, cast_names = take_review.storyboard_take_input(
            board, idx, tid, cast_dir=service.cast_dir(board_id), advice=args.advice
        )
        if args.action == "score":
            scored = take_review.score_take(take_input, api_key=api_key, save=True)
            print(f"Scene {idx + 1} ({scene['title']}) take={tid[:8]}:")
            print(json.dumps(scored, indent=2, ensure_ascii=False))
        elif args.action == "review":
            reviewed = take_review.review_take_with_gemini(
                take_input,
                model=args.model,
                api_key=api_key,
                runtime=runtime,
                save=True,
                transform_prompt=(lambda p: take_review.strip_cast_tags(p, cast_names)) if cast_names else None,
            )
            print(f"Scene {idx + 1} ({scene['title']}) take={tid[:8]}:")
            print(json.dumps(reviewed, indent=2, ensure_ascii=False))
            if args.apply and reviewed.get("finetuned_prompt"):
                board = service.update_scene("local", board_id, scene["id"], prompt=reviewed["finetuned_prompt"])
                print(f"  -> Applied finetuned_prompt to Scene {idx + 1} (scene is now marked outdated for Studio re-render).")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: render (CPU Media prep + FFmpeg join / subtitle burn)
# ---------------------------------------------------------------------------

def cmd_render(args: argparse.Namespace) -> int:
    _load_dotenv_into_env()
    from h3_app import storyboard as sb
    from h3_app.storyboard import subtitles

    store, _runtime, service = _make_runtime(args.workspace)
    board_id, board_name, board = _resolve_local_board(store, args.project)

    if args.prepare_media:
        states = sb.scene_states(board)
        for idx, (sc, st) in enumerate(zip(board["scenes"], states)):
            if sb.is_media(sc) and st != sb.DONE:
                print(f"Preparing Video from Media scene #{idx + 1} ({sc['title']}) on CPU...")
                board = service.prepare_media_scene("local", board_id, sc["id"])

    translations = None
    trans_lang = str(args.translation or "").strip()
    if trans_lang:
        active_takes = [
            board["takes"][sc["in_use"]]
            for sc in board["scenes"]
            if sc.get("in_use") and sc["in_use"] in board["takes"]
        ]
        if args.translate:
            trans_cfg = subtitles.Translation.from_request(
                {"language": trans_lang, "translator": args.translator},
                gpu_available=False,
            )
            translations = service.translate_subtitles("local", board_id, active_takes, trans_cfg)
            board = service.load("local", board_id)
        else:
            translations = {}
            for tk in active_takes:
                lines = subtitles.take_lines(tk)
                cached = subtitles.cached_translation(tk, trans_lang, lines) if lines else None
                if cached:
                    translations[tk["id"]] = cached

    sub_opts = subtitles.SubtitleExportOptions(
        layout=args.layout,
        size=int(args.size),
        karaoke=not args.no_karaoke,
        backdrop=not args.no_backdrop,
    )
    if args.out:
        dest = Path(args.out).resolve()
        preview_vtt = dest.with_suffix(".vtt") if args.vtt else None
    elif args.export:
        dest = service.export_path(board, burn_subtitles=args.burn_subtitles)
        preview_vtt = None
    else:
        dest = service.preview_path(board_id)
        preview_vtt = dest.with_suffix(".vtt")

    print(f"Rendering Storyboard '{board_name}' -> {dest} (burn_subtitles={args.burn_subtitles})...")
    out_path = service.render(
        board,
        dest,
        include_outdated=not args.strict_current,
        subtitle_preview=preview_vtt,
        burn_subtitles=args.burn_subtitles,
        translations=translations,
        translation_language=trans_lang,
        subtitle_options=sub_opts,
        fast_preview=args.fast,
    )
    captions = service.board_captions(board, translation_language=trans_lang)
    print(f"Rendered: {out_path} ({_format_mb(out_path.stat().st_size)}, {len(captions)} subtitle cue(s))")
    if preview_vtt and preview_vtt.is_file():
        print(f"Subtitles VTT: {preview_vtt}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: push (+ mandatory validate & optional live HTTP verify)
# ---------------------------------------------------------------------------

def cmd_push(args: argparse.Namespace) -> int:
    _load_dotenv_into_env()
    import httpx
    from h3_app.project_transfer.remote import push_remote_projects

    url = _require_url(args)
    ws = args.workspace
    if not args.skip_validate:
        board_id, board_name, errors, warnings = _validate_storyboard(
            ws, args.project, allow_draft_prompts=args.allow_draft_prompts
        )
        for w in warnings:
            print(f"  [WARN]  {w}")
        if errors:
            for e in errors:
                print(f"  [ERROR] {e}")
            raise SystemExit(
                f"Refusing to push invalid Storyboard '{board_name}' ({len(errors)} error(s)). "
                "Fix errors or pass --skip-validate / --allow-draft-prompts."
            )
        if args.strict and warnings:
            raise SystemExit(f"Refusing to push with {len(warnings)} warning(s) under --strict.")
    else:
        store_tmp, _, _ = _make_runtime(ws)
        board_id, board_name, _ = _resolve_local_board(store_tmp, args.project)

    store, runtime, _service = _make_runtime(ws)
    board = store.storyboard(None, board_id)
    if isinstance(board.get("_partial_takes"), dict) and args.conflict == "overwrite":
        print(
            f"Note: local board has _partial_takes ({board['_partial_takes'].get('mode')}); "
            "remote overwrite will preserve omitted remote takes and saved versions."
        )

    headers = _auth_headers(args.api_key, args.modal_key, args.modal_secret)
    print(
        f"Pushing storyboard '{board_name}' (id={board_id}, takes={args.takes}, conflict={args.conflict}) "
        f"-> {url} ..."
    )
    results = push_remote_projects(
        url,
        [("storyboard", board_id, board_name)],
        store=store,
        runtime=runtime,
        conflict=args.conflict,
        headers=headers,
        storyboard_takes=args.takes,
        progress=lambda msg: print(f"  [push] {msg}", flush=True),
    )
    print("Push results:", json.dumps(results, indent=2, ensure_ascii=False))
    bad = [r for r in results if r.get("status") not in ("imported", "overwritten", "renamed", "up_to_date")]
    if bad:
        raise SystemExit(f"Push failed for: {bad}")

    if args.verify:
        target_id = str(results[0].get("target_id") or board_id)
        base = url.rstrip("/")
        print(f"\nVerifying Storyboard (id={target_id}) live on Workshop...")
        with httpx.Client(timeout=45.0, headers=headers) as client:
            resp = client.get(f"{base}/storyboard/api/boards/{target_id}")
            resp.raise_for_status()
            remote = resp.json()
            r_scenes = remote.get("scenes") or []
            r_cast = remote.get("cast") or []

            cast_ok = 0
            for member in r_cast:
                if member.get("url"):
                    rc = client.get(f"{base}{member['url']}")
                    if rc.status_code != 200:
                        raise SystemExit(f"Cast image HTTP {rc.status_code}: {member['url']}")
                    cast_ok += 1

            media_urls: list[str] = []
            vid_ok = 0
            sub_ok = 0
            for sc in r_scenes:
                for key in ("first_image", "last_image"):
                    item = sc.get(key)
                    if isinstance(item, dict) and item.get("url"):
                        media_urls.append(item["url"])
                for key in ("ref_images", "ref_videos", "ref_audios"):
                    for item in sc.get(key) or []:
                        if isinstance(item, dict) and item.get("url"):
                            media_urls.append(item["url"])
                in_use = sc.get("in_use")
                if in_use:
                    tk = next((t for t in (sc.get("takes") or []) if t.get("id") == in_use), None)
                    if tk and tk.get("video") and not tk.get("omitted") and not tk.get("missing"):
                        rv = client.get(f"{base}{tk['video']}", headers={"Range": "bytes=0-31"})
                        if rv.status_code not in (200, 206):
                            raise SystemExit(f"Active take video HTTP {rv.status_code}: {tk['video']}")
                        vid_ok += 1
                    if tk and tk.get("subtitles"):
                        rs = client.get(f"{base}{tk['subtitles']}")
                        if rs.status_code != 200 or not rs.text.lstrip().startswith("WEBVTT"):
                            raise SystemExit(f"Subtitle VTT invalid ({rs.status_code}): {tk['subtitles']}")
                        sub_ok += 1

            sampled_media = list(dict.fromkeys(media_urls))[:16]
            for m_url in sampled_media:
                rm = client.get(f"{base}{m_url}", headers={"Range": "bytes=0-31"})
                if rm.status_code not in (200, 206):
                    raise SystemExit(f"Scene media HTTP {rm.status_code}: {m_url}")

            print(
                f"VERIFIED LIVE: '{remote.get('name')}' (id={target_id}) | "
                f"{len(r_scenes)} scenes (done={remote.get('done', 0)}, pending={remote.get('pending', 0)}) | "
                f"cast={cast_ok} HTTP 200 | media={len(media_urls)} (sampled {len(sampled_media)} OK) | "
                f"active takes={vid_ok} HTTP 206 | VTT tracks={sub_ok} OK"
            )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: serve (Local CPU Prism Workshop)
# ---------------------------------------------------------------------------

def cmd_serve(args: argparse.Namespace) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex((args.host, args.port)) == 0:
            raise SystemExit(
                f"Port {args.host}:{args.port} is already in use. Stop the existing server or pass --port <other>."
            )

    os.environ["H3_CPU_ONLY"] = "1"
    os.environ.setdefault("H3_LOCAL_GPU", "auto")
    os.environ["ENABLE_CLOUDFLARE_TUNNEL"] = "false"
    os.environ["GRADIO_SHARE"] = "false"
    _load_dotenv_into_env()

    from h3_gpu import local_gpu_summary

    gpu_info = local_gpu_summary()
    if gpu_info["workshop_assist"]:
        label = f"{gpu_info['gpu_name']} ({gpu_info['vram_mib']} MiB)" if gpu_info["gpu_name"] else "forced"
        print(
            f"[local-workshop] Local GPU assist enabled: {label} — "
            "VoiceDesign, Stable Audio, Dub/ASR tools, Kandinsky ImageSR Flash",
            flush=True,
        )

    import h3_workshop

    store, runtime, _service = _make_runtime(args.workspace)
    ui = h3_workshop.build_ui(None, (runtime, store))
    h3_workshop._start_private_project_transfer(runtime, store)
    server = h3_workshop._server(ui, runtime, host=args.host, port=args.port)
    print(
        f"[local-workshop] Storage: {_workspace_label(args.workspace, runtime)}",
        flush=True,
    )
    print(
        f"[local-workshop] Storyboard ready at http://{args.host}:{args.port}/storyboard/ "
        f"(full UI at http://{args.host}:{args.port})",
        flush=True,
    )
    server.run()
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _add_remote_args(parser: argparse.ArgumentParser, *, url_required: bool = False) -> None:
    parser.add_argument("--url", default="", help="Remote Workshop/Studio URL (defaults to H3_WORKSHOP_URL).")
    parser.add_argument("--api-key", default=os.getenv("H3_WORKSHOP_API_KEY", ""), help="Optional API key header.")
    parser.add_argument("--modal-key", default=os.getenv("MODAL_KEY", ""), help="Optional Modal-Key header.")
    parser.add_argument("--modal-secret", default=os.getenv("MODAL_SECRET", ""), help="Optional Modal-Secret header.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prism Storyboard ↔ Persistent Workshop two-way sync, validation, QA, render & local review CLI."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    ws_help = "Local workspace directory (default: shared local Studio/Workshop storage under h3/)."

    p_list = sub.add_parser("list", help="List storyboards on a remote Workshop or in local Studio/Workshop storage.")
    _add_remote_args(p_list)
    p_list.add_argument("--workspace", default="", help=ws_help)
    p_list.add_argument("--local", action="store_true", help="List local storage even if H3_WORKSHOP_URL is set.")
    p_list.add_argument("--all-kinds", action="store_true", help="Include non-storyboard project kinds.")
    p_list.set_defaults(func=cmd_list)

    p_pull = sub.add_parser("pull", help="Pull a storyboard from a remote Workshop into a local workspace.")
    _add_remote_args(p_pull)
    p_pull.add_argument("--project", required=True, help="Storyboard ID or exact name.")
    p_pull.add_argument("--workspace", default="", help=ws_help)
    p_pull.add_argument("--takes", default="all", choices=("all", "in_use", "none"), help="Take transfer policy (default: all).")
    p_pull.add_argument("--conflict", default="overwrite", choices=("overwrite", "rename", "skip"))
    p_pull.set_defaults(func=cmd_pull)

    p_ins = sub.add_parser("inspect", help="Inspect a local storyboard and optionally render visual contact sheets.")
    p_ins.add_argument("--workspace", default="", help=ws_help)
    p_ins.add_argument("--project", required=True, help="Storyboard ID or name.")
    p_ins.add_argument("--sheets", default="", help="Optional output folder for conditioning & take triptych sheets.")
    p_ins.set_defaults(func=cmd_inspect)

    p_val = sub.add_parser("validate", help="Validate a local storyboard against repo schema & MiniMax H3 rules.")
    p_val.add_argument("--workspace", default="", help=ws_help)
    p_val.add_argument("--project", required=True, help="Storyboard ID or name.")
    p_val.add_argument("--allow-draft-prompts", action="store_true", help="Skip strict H3 header/section checks on rough drafts.")
    p_val.add_argument("--strict", action="store_true", help="Treat warnings as errors.")
    p_val.set_defaults(func=cmd_validate)

    p_img = sub.add_parser(
        "gen-images",
        help="Generate/edit conditioning images in parallel (default: GPT Image 2.5 flare+sunburst on primary+failback).",
    )
    p_img.add_argument("--spec", default="", help="Path to ref_assets_spec.json for dependency-ordered parallel waves.")
    p_img.add_argument("--out-dir", default="", help="Optional base output folder for --spec assets.")
    p_img.add_argument("--stage", default="all", choices=("anchor", "refs", "derived", "keyframes", "all"))
    p_img.add_argument("--asset", action="append", default=[], help="Select specific asset ID(s) from --spec (repeatable).")
    p_img.add_argument("--prompt", default="", help="Single-image prompt (when not using --spec).")
    p_img.add_argument("--out", default="", help="Single-image output path (when not using --spec).")
    p_img.add_argument("--ref", action="append", default=[], help="Reference/edit input image(s) for single-image mode (repeatable).")
    p_img.add_argument("--engine", default="gpt_image", choices=("gpt_image", "nano_banana", "mai_image"))
    p_img.add_argument("--fallback-engine", default="none", choices=("none", "nano_banana", "gpt_image", "mai_image"))
    p_img.add_argument("--models", default="", help="Comma-separated GPT Image models (default: gpt-image-2.5-flare,gpt-image-2.5-sunburst).")
    p_img.add_argument("--endpoints", default="", help="Comma-separated GPT Image endpoints (default: primary,failback when both exist).")
    p_img.add_argument("--size", default="", help="GPT Image canvas size: 1920x1088 or 1088x1920 (default: IMAGE_SIZE or 1920x1088).")
    p_img.add_argument("--quality", default="", choices=("", "low", "medium"), help="GPT Image quality (default: IMAGE_QUALITY or low).")
    p_img.add_argument("--variants", type=int, default=1, help="Number of parallel variants in single-image mode (1..8).")
    p_img.add_argument("--workers", type=int, default=8, help="Max parallel workers per dependency wave (default: 8).")
    p_img.add_argument("--nb-model", default="gemini-nano-banana-3", help="Nano Banana model (default: gemini-nano-banana-3).")
    p_img.add_argument("--resolution", default="2K", choices=("1K", "2K", "4K", "8K"), help="Nano Banana / MAI resolution tier.")
    p_img.add_argument("--aspect-ratio", default="", help="Nano Banana / MAI aspect ratio override (default inferred from --size).")
    p_img.add_argument("--thinking", default="medium", choices=("minimal", "medium", "high"), help="Nano Banana 3 thinking level.")
    p_img.add_argument("--force", action="store_true", help="Overwrite existing output images.")
    p_img.add_argument("--dry-run", action="store_true", help="Print planned generation waves without calling APIs.")
    p_img.set_defaults(func=cmd_gen_images)

    p_voc = sub.add_parser(
        "gen-voices",
        help="Generate master voice cards via MODAL_TTS_URL with automatic local CUDA GPU Qwen3-TTS VoiceDesign fallback.",
    )
    p_voc.add_argument("--spec", default="", help="Path to voice_profiles.json for batch voice generation.")
    p_voc.add_argument("--out-dir", default="", help="Optional output folder for --spec audio files.")
    p_voc.add_argument("--speaker", action="append", default=[], help="Generate only specified speaker ID(s) from --spec (repeatable).")
    p_voc.add_argument("--description", default="", help="Voice description (single-voice mode; must specify sex, age, timbre, pacing).")
    p_voc.add_argument("--text", default="", help="Preview spoken sentence(s) (single-voice mode, no tags).")
    p_voc.add_argument("--out", default="", help="Single-voice output path (.wav or .mp3).")
    p_voc.add_argument("--language", default="Auto", help="Language hint for local Qwen3-TTS fallback (default: Auto).")
    p_voc.add_argument("--backend", default="auto", choices=("auto", "remote", "local"), help="auto: MODAL_TTS_URL then local RTX GPU fallback.")
    p_voc.add_argument("--voice-url", default="", help="Override MODAL_TTS_URL.")
    p_voc.add_argument("--timeout", type=float, default=None, help="Remote voice endpoint read timeout in seconds.")
    p_voc.add_argument("--force", action="store_true", help="Overwrite existing voice files.")
    p_voc.add_argument("--dry-run", action="store_true", help="Print planned voice generations without running synthesis.")
    p_voc.set_defaults(func=cmd_gen_voices)

    p_exp = sub.add_parser("export-spec", help="Export a local storyboard into an editable spec.json + prompts/*.txt folder.")
    p_exp.add_argument("--workspace", default="", help=ws_help)
    p_exp.add_argument("--project", required=True, help="Storyboard ID or name.")
    p_exp.add_argument("--out", required=True, help="Output folder for spec.json, prompts/, cast/, media/.")
    p_exp.set_defaults(func=cmd_export_spec)

    p_imp = sub.add_parser("import-spec", help="Create or update a local storyboard from spec.json (or a Soundstage project).")
    p_imp.add_argument("--workspace", default="", help=ws_help)
    p_imp.add_argument("--spec", default="", help="Path to spec.json.")
    p_imp.add_argument("--from-soundstage", default="", help="Promote a saved Soundstage project in --workspace instead of --spec.")
    p_imp.add_argument("--usual-seconds", type=int, default=8, help="Default scene length when using --from-soundstage.")
    p_imp.add_argument("--project", default="", help="Existing local storyboard ID/name to update in place (preserves unchanged takes).")
    p_imp.add_argument("--name", default="", help="Optional storyboard name override.")
    p_imp.add_argument("--media-dir", default="", help="Optional extra folder for resolving relative media paths.")
    p_imp.add_argument("--new", action="store_true", help="Always create a new storyboard even if spec contains storyboard_id.")
    p_imp.set_defaults(func=cmd_import_spec)

    p_rev = sub.add_parser("review", help="Run CPU-side Gemini take scoring, review, comparative ranking, or continuity audit.")
    p_rev.add_argument("--workspace", default="", help=ws_help)
    p_rev.add_argument("--project", required=True, help="Storyboard ID or name.")
    p_rev.add_argument("--action", required=True, choices=("score", "review", "rank", "continuity"))
    p_rev.add_argument("--scene", default="", help="Target scene number (1-based), key, ID, or title (default: all).")
    p_rev.add_argument("--take", default="", help="Target take number (1-based) or take ID (default: active in_use take).")
    p_rev.add_argument("--advice", default="", help="Optional director note for score/review.")
    p_rev.add_argument("--model", default="", help="Optional Gemini review model override.")
    p_rev.add_argument("--gemini-api-key", default="", help="Optional Gemini API key (defaults to GEMINI_API_KEY in .env).")
    p_rev.add_argument("--apply", action="store_true", help="Apply finetuned_prompt (review) or switch in_use to winner (rank).")
    p_rev.set_defaults(func=cmd_review)

    p_ren = sub.add_parser("render", help="Prepare Media scenes and join active takes into a local MP4 on CPU.")
    p_ren.add_argument("--workspace", default="", help=ws_help)
    p_ren.add_argument("--project", required=True, help="Storyboard ID or name.")
    p_ren.add_argument("--out", default="", help="Output MP4 path (default: preview.mp4 or export path with --export).")
    p_ren.add_argument("--export", action="store_true", help="Write to timestamped Storyboard export filename.")
    p_ren.add_argument("--prepare-media", action="store_true", help="Conform pending Video from Media scenes first.")
    p_ren.add_argument("--strict-current", action="store_true", help="Refuse outdated scenes instead of including them.")
    p_ren.add_argument("--burn-subtitles", action="store_true", help="Burn styled ASS subtitles into the video.")
    p_ren.add_argument("--translation", default="", help="Optional translation language name (e.g. 'Chinese (Simplified)').")
    p_ren.add_argument("--translate", action="store_true", help="Translate missing/stale captions via Gemini/Global LLM before rendering.")
    p_ren.add_argument("--translator", default="gemini", choices=("gemini", "llm"))
    p_ren.add_argument("--layout", default="bilingual", choices=("original", "bilingual", "translated"))
    p_ren.add_argument("--size", type=int, default=100, help="Burned subtitle size percentage (50..180).")
    p_ren.add_argument("--no-karaoke", action="store_true", help="Disable word-level karaoke highlight in burned ASS.")
    p_ren.add_argument("--no-backdrop", action="store_true", help="Disable semi-transparent backdrop box in burned ASS.")
    p_ren.add_argument("--fast", action="store_true", help="Use fast preview x264 preset.")
    p_ren.add_argument("--vtt", action="store_true", help="Also write a matching .vtt sidecar beside --out.")
    p_ren.set_defaults(func=cmd_render)

    p_push = sub.add_parser("push", help="Validate and push a local storyboard back to a remote Workshop.")
    _add_remote_args(p_push)
    p_push.add_argument("--project", required=True, help="Local storyboard ID or name.")
    p_push.add_argument("--workspace", default="", help=ws_help)
    p_push.add_argument("--takes", default="all", choices=("all", "in_use", "none"), help="Take transfer policy (default: all).")
    p_push.add_argument("--conflict", default="overwrite", choices=("overwrite", "rename", "skip"))
    p_push.add_argument("--verify", action="store_true", help="Run live HTTP verification after pushing.")
    p_push.add_argument("--skip-validate", action="store_true", help="Bypass pre-push Storyboard validation.")
    p_push.add_argument("--allow-draft-prompts", action="store_true", help="Skip strict H3 prompt schema checks.")
    p_push.add_argument("--strict", action="store_true", help="Treat validation warnings as errors.")
    p_push.set_defaults(func=cmd_push)

    p_srv = sub.add_parser("serve", help="Run a local CPU Prism Workshop over local Studio/Workshop storage (or an explicit --workspace).")
    p_srv.add_argument("--workspace", default="", help=ws_help)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7862)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
