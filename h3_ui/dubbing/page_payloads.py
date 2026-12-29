"""Constants, run records, and JSON payload builders for the Dubbing standalone page."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from html import unescape
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import quote

from h3_app.catalog import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from h3_app.dubbing import pipeline, review_checks, session as sessions
from h3_app.dubbing.lip_sync import (
    REPORT_FILE,
    TAKE_ORIGINAL,
    load_lip_sync_plan,
    load_lip_sync_takes,
    load_manual_overrides,
)
from h3_app.dubbing.results import TRACKS, load_player, load_result, player_folder
from h3_app.dubbing.tools import FAMILY_ANALYZE, FAMILY_DUB, FAMILY_LINES, FAMILY_WORDS

from ..page_routes import SKIP, PageRun, value
from . import presenters
from .handlers import DubbingHandlers

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {name: "application/javascript"
                for name in ("app.js", "api.js", "source.js", "review.js", "review_tools.js", "dub.js",
                             "lipsync.js", "lipsync_model.js", "lipsync_views.js", "result.js", "ui.js", "batch.js")}
ROUTE = "/dubbing"
API = f"{ROUTE}/api"
UPLOAD_SUFFIXES = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | {".m4v"}
DEFAULT_SEPARATOR = "Balanced (BS-Roformer)"
UPLOAD_DAYS = 14
# Never kept with a project: API keys. Edited lines and speaker voices live in the session itself.
PROJECT_KEYS = ("source_language", "target_language", "style", "notes", "pipeline", "moss_backend", "moss_model",
                "cohere_transcript_mode", "cohere_vad", "diarize_speakers", "diarization_backend",
                "separate_overlaps", "match_voices", "voice_group", "identity_scope", "min_speakers", "max_speakers",
                "translate", "translator",
                "gemini_model", "gemini_transcribe_tier", "separate", "separator_model", "reuse", "aligner", "merge_gap",
                "refine_timestamps", "translation_context", "voice_mode", "preset", "timing", "max_speed",
                "speech_volume", "background_volume", "keep_original", "regenerate", "parallel", "speech_takes", "word_timing",
                "fill_empty_with_original", "denoise_references", "tts_engine", "rewrite", "rewrite_style", "rewrite_by_hand",
                "shorten_lines", "readings", "drama3_tags", "enhance_target", "enhance_refine")
TRANSCRIPTIONS = (
    (pipeline.PIPELINE_LOCAL, "Qwen3-ASR", "Word timing + Nemotron 3 speaker diarization."),
    (pipeline.PIPELINE_COHERE, "Cohere Transcribe 2.0", "14 languages, 10 ms timing + Nemotron 3 diarization."),
    (pipeline.PIPELINE_ZONOS3, "ZONOS3-Small", "Speaker separation + Qwen3 word timing (local GPU)."),
    (pipeline.PIPELINE_MOSS, "MOSS", "Speakers take turns. Up to 90 minutes."),
    (pipeline.PIPELINE_NEMOTRON, "Nemotron", "Overlapping speakers, with word timing. Up to 60 minutes."),
    (pipeline.PIPELINE_GEMINI, "Gemini (cloud)", "Uploads the vocals. Needs an API key."),
    (pipeline.PIPELINE_GEMINI_TRANSCRIBE, "Gemini Transcribe 1", "Google cloud ASR. Speakers & word timing. Free (1h) / Paid (8h)."),
    (pipeline.PIPELINE_MAI, "MAI Transcribe 2.5", "Azure cloud. Speakers & word timing. Up to 2 hours."),
    (pipeline.PIPELINE_MANUAL, "Gemini by hand", "Paste a chat model's reply. No key."),
)
TIMINGS = (
    (pipeline.TIMING_SMART, "Smart timing", "Uses nearby silence and shorter pauses before speeding up."),
    (pipeline.TIMING_MATCH, "Match the original", "Starts and ends with each line. Best for lip-sync."),
    (pipeline.TIMING_NATURAL, "Natural pace", "Keeps each take's own pace; long takes may overlap."),
)
ANALYZE, LINES, DUB, WORDS, EXPORT, AUTO, REMIX = "analyze", "lines", "dub", "words", "export", "auto", "remix"
LIP_SYNC, LIP_SYNC_DETECT = "lip-sync", "lip-sync-detect"
FAMILIES = {ANALYZE: FAMILY_ANALYZE, LINES: FAMILY_LINES, DUB: FAMILY_DUB, WORDS: FAMILY_WORDS,
            LIP_SYNC: "dubbing_lip_sync", LIP_SYNC_DETECT: "dubbing_lip_sync_detect"}
BUSY = {ANALYZE: "An analysis is already running.", LINES: "A line action is already running.",
        DUB: "This session is already dubbing.", WORDS: "Words are already being aligned.",
        EXPORT: "An export is already running.", AUTO: "Auto mode is already running.",
        REMIX: "This dub is already being remixed.",
        LIP_SYNC: "This project is already running lip sync.",
        LIP_SYNC_DETECT: "Face and speaker detection is already running."}
# Analysis has no session until it finishes: one runs per browser at a time.
SOURCE_KEY = "source"
STUDIO_ONLY = "Open this project in Studio to {} on the GPU."


@dataclass
class DubRun(PageRun):
    """A step of the page: what it is doing, and what it left for the page to fetch."""

    task: str = ""
    session: str | None = None
    step: str | None = None
    audio: bytes | None = None
    file: str | None = None
    batch: bool = False
    dub_video: str | None = None
    shot_progress: dict[str, dict[str, str]] | None = None
    progress: float | None = None

    def public(self, scene_id=None) -> dict[str, Any]:
        return {**super().public(scene_id), "task": self.task, "session": self.session, "step": self.step,
                "audio": self.audio is not None, "file": Path(self.file).name if self.file else None,
                "batch": self.batch, "dub_video": self.dub_video, "shot_progress": self.shot_progress,
                "progress": self.progress}


_PROGRESS_PCT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%")
_PROGRESS_RANGE_OF_RE = re.compile(r"\b(\d+)\s*[–\-]\s*(\d+)\s+of\s+(\d+)\b", re.I)
_PROGRESS_FRAC_RE = re.compile(r"\b(\d+)\s*(?:/|of)\s*(\d+)\b", re.I)


def _progress_from_status(status: str) -> float | None:
    """Extract a determinate 0.0..1.0 progress ratio from a status message when present."""
    text = str(status or "").strip()
    if not text:
        return None
    m_pct = _PROGRESS_PCT_RE.search(text)
    if m_pct:
        val = float(m_pct.group(1))
        if 0.0 <= val <= 100.0:
            return round(val / 100.0, 3)
    m_rng = _PROGRESS_RANGE_OF_RE.search(text)
    if m_rng:
        end_n, total_n = int(m_rng.group(2)), int(m_rng.group(3))
        if total_n > 0 and 0 <= end_n <= total_n:
            return round(end_n / total_n, 3)
    m_frac = _PROGRESS_FRAC_RE.search(text)
    if m_frac:
        cur_n, total_n = int(m_frac.group(1)), int(m_frac.group(2))
        if total_n > 1 and 0 <= cur_n <= total_n:
            return round(cur_n / total_n, 3)
    return None


def _plain(text: str) -> str:
    return unescape(str(text or ""))


def _error(status) -> str | None:
    """A handler's status line when it says nothing was done."""
    text = status if isinstance(status, str) else ""
    for prefix in ("**Error:**", "**Not saved:**", "**Not shared:**", "**Not deleted:**"):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return None


def _status(status) -> str:
    text = value(status)
    return "" if text is SKIP or not isinstance(text, str) else text


@lru_cache(maxsize=128)
def _source_duration(source: Path, _size: int, _modified: int, _changed: int) -> float:
    from h3_app.media_tools import probe_audio_seconds

    duration = probe_audio_seconds(source)
    if duration is None:
        raise ValueError("Source duration unavailable.")
    return duration


def source_info(path) -> dict | None:
    """The picked file: its name, kind, size and length."""
    if not path:
        return None
    source = Path(path)
    info = {"path": str(source), "name": source.name, "kind": "Video" if pipeline.is_video(source) else "Audio",
            "size": None, "seconds": None}
    try:
        stat = source.stat()
    except OSError:
        return info
    info["size"] = stat.st_size
    info["version"] = f"{stat.st_mtime_ns}-{stat.st_size}"
    try:
        info["seconds"] = _source_duration(source, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except Exception:
        pass
    return info


def lines_payload(session: sessions.Session) -> dict:
    """The board's lines with their flags, as plain text for the page to show."""
    return presenters.board_value(session, plain_text=True)


def readiness_payload(session: sessions.Session) -> dict:
    lines = session.segments
    return {
        "voiced": sum(bool(s["translation"]) and s.get("dub", True) for s in lines),
        "kept": sum(not s.get("dub", True) for s in lines),
        "untranslated": sum(not s["translation"] and s.get("dub", True) for s in lines),
        "speakers": len({s["speaker"] for s in lines}),
        "drama3_enhanced": sum(bool(s.get("drama3_text")) and s.get("dub", True) for s in lines),
        "voice_overrides": sum(bool(s.get("voice")) and s.get("dub", True) for s in lines),
        "failed": sorted(pipeline.take_problems(session)),
        "rushed": sorted(pipeline.timing_problems(session)),
        "long": pipeline.long_lines(lines),
        "issues": presenters.translation_flags(session),
    }


def _version(path) -> str:
    try:
        return str(Path(path).stat().st_mtime_ns)
    except OSError:
        return "0"


def _result_player_html(session_id, output, player) -> str:
    if player is None:
        return ""
    from . import page as _page

    urls = {getattr(player, track): f"{API}/track?session={session_id}&name={track}&v={_version(getattr(player, track))}"
            for track in TRACKS if getattr(player, track)}
    return _page.player_html(player, key=Path(output).stem, url=urls.__getitem__)


def _lip_sync_payload(sid: str, output_path: str, video: Path | None, out: Path | None) -> dict | None:
    """Lip-sync availability, latest output, and any uncertain shots for optional review."""
    if video is None and out is None:
        return None
    folder = player_folder(output_path)
    ready = video is not None and (folder / "alignment.json").is_file() and (folder / "alignment.npz").is_file()
    output = None
    if out is not None:
        ver = _version(out)
        output = {
            "name": out.name,
            "size": out.stat().st_size,
            "url": f"{API}/output?session={sid}&name={quote(out.name)}&v={ver}",
            "inline_url": f"{API}/output?session={sid}&name={quote(out.name)}&inline=true&v={ver}",
        }
    report = None
    report_path = folder / REPORT_FILE
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = None
    return {
        "video": video.name if video else None,
        "video_version": _version(video) if video else None,
        "ready": ready,
        "output": output,
        "report": {
            "total_windows": report.get("total_windows", 0),
            "cached_windows": report.get("cached_windows", 0),
            "rendered_windows": report.get("rendered_windows", 0),
            "skipped_windows": report.get("skipped_windows", 0),
            "failed_windows": list(report.get("failed_windows") or ()),
            "uncertain_count": report.get("uncertain_count", 0),
            "backend": report.get("backend", "none"),
            "engine": report.get("engine", "h3"),
        } if isinstance(report, dict) else None,
    }


def result_payload(session: sessions.Session, *, include_player: bool = True) -> dict | None:
    """The latest finished dub: its player, files and what can still be done to it."""
    from h3_app.provenance import read_snapshot

    output = session.data.get("last_output")
    result = load_result(output) if output else None
    if result is None:
        return None
    sid = session.id
    files = []
    for kind, path in (("video", result.video), ("audio", result.audio),
                       *(("subtitles", path) for path in result.subtitles)):
        if path is None:
            continue
        files.append({"kind": kind, "name": path.name, "size": path.stat().st_size,
                      "label": "Original subtitles" if path.name.endswith(".original.srt") else
                      {"video": "Dubbed video", "audio": "Dub mix", "subtitles": "Subtitles"}[kind],
                      "url": f"{API}/output?session={sid}&name={quote(path.name)}&v={_version(path)}"})
    player = result.player
    html = _result_player_html(sid, output, player) if include_player or player is None else None
    cues, timed, failed = 0, 0, []
    cue_lines: list[int] = []
    if player is not None:
        cues = len(player.lines)
        timed = sum(bool(cue.get("translation_words")) for cue in player.lines)
        failed = [cue.get("line_number") for cue in player.lines if cue.get("take_problem")]
        segs = session.segments
        by_start_src: dict[tuple[float, str], int] = {}
        for idx, seg in enumerate(segs):
            by_start_src.setdefault((round(float(seg["start"]), 3), str(seg.get("source") or "").strip()), idx)
        for idx, cue in enumerate(player.lines):
            ln_num = cue.get("line_number")
            if isinstance(ln_num, int) and 1 <= ln_num <= len(segs):
                cue_lines.append(ln_num - 1)
                continue
            matched = by_start_src.get((round(float(cue.get("start") or 0.0), 3), str(cue.get("source") or "").strip()))
            cue_lines.append(matched if matched is not None else min(idx, max(0, len(segs) - 1)))
    snapshot = read_snapshot(result.audio or result.video or result.lip_sync) or {}
    settings = snapshot.get("settings") or {}
    latest_file = Path(output) if Path(output).is_file() else result.lip_sync
    folder = player_folder(output)
    vocals = session.path("vocals")
    backing = session.path("backing")
    separated = getattr(player, "music", None) is not None
    alignment_ok = (folder / "alignment.json").is_file() and (folder / "alignment.npz").is_file()
    can_fill_gaps = bool(
        separated
        and player is not None
        and alignment_ok
        and vocals is not None and vocals.is_file()
        and backing is not None and backing.is_file()
    )
    vocal_stem_url = (
        f"{API}/vocal-stem?session={sid}&v={_version(folder / 'alignment.npz')}"
        if alignment_ok else None
    )
    speech_vol = round(float(settings.get("speech_volume", 100.0)))
    bg_vol = round(float(settings.get("background_volume", 100.0)))
    fill_empty = bool(settings.get("fill_empty_with_original", getattr(player, "fill_empty_with_original", False)))
    return {"html": html, "files": files, "label": getattr(player, "target_language", "") or "",
            "when": time.strftime("%b %d, %H:%M", time.localtime(latest_file.stat().st_mtime)) if latest_file else "",
            "duration": getattr(player, "duration", 0.0), "separated": separated,
            "word_timing": bool(getattr(player, "word_timing", False)), "cues": cues, "timed": timed,
            "failed": failed, "export": bool(result.video and result.translated_subtitles),
            "lip_sync": _lip_sync_payload(sid, output, result.video, result.lip_sync),
            "has_video_player": bool(player and player.video),
            "fill_empty_with_original": fill_empty,
            "can_fill_gaps": can_fill_gaps,
            "can_remix_mix": can_fill_gaps,
            "speech_volume": speech_vol,
            "background_volume": bg_vol,
            "vocal_stem_url": vocal_stem_url,
            "cue_lines": cue_lines,
            "settings": {key: settings.get(key) for key in (
                "timing", "preset", "voice_mode", "word_timing", "fill_empty_with_original", "denoise_references",
                "speech_volume", "background_volume",
            )}}


def plan_steps(handlers: DubbingHandlers, body: dict) -> list[dict]:
    """The analysis steps for these settings, as the Analyze card lists them."""
    target = str(body.get("target_language") or "").strip()
    same = target == pipeline.SAME_LANGUAGE
    translate = bool(body.get("translate", True))
    steps = handlers._plan_steps(bool(body.get("separate", True)), body.get("separator_model") or DEFAULT_SEPARATOR,
                                 bool(body.get("reuse", True)), body.get("pipeline") or pipeline.DEFAULT_TRANSCRIPTION,
                                 translate and not same, body.get("translator") or pipeline.TRANSLATOR_HYMT, target,
                                 drama3_tags=bool(body.get("drama3_tags", True)),
                                 diarize_speakers=bool(body.get("diarize_speakers", True)),
                                 diarization_backend=str(body.get("diarization_backend") or "nemotron"),
                                 separate_overlaps=bool(body.get("separate_overlaps", False)),
                                 match_voices=bool(body.get("match_voices", False)))
    if same:
        rewriter = "Gemini" if body.get("translator") == pipeline.TRANSLATOR_GEMINI else "Hy-MT2 (experimental)"
        steps.append((presenters.TRANSLATION,
                      f"Rewrite for {body.get('rewrite_style') or pipeline.DEFAULT_REWRITE_STYLE}"
                      if body.get("rewrite") else "Copy the lines as said",
                      rewriter if body.get("rewrite") else "No translation"))
    return [{"key": key, "title": title, "detail": detail} for key, title, detail in steps]


def _step(status: str) -> str | None:
    text = status.lower()
    if "rewrit" in text or "copying the lines" in text:
        return presenters.TRANSLATION
    return presenters.step_for_status(status)
