"""Gemini Decision (`gemini-decision-1`) quality gates across the Podcast Studio workflow.

Leverages ``h3_app.llm.decisions`` to run calibrated, batched multimodal checks in single
requests across all four creative/generative stages:

1. **Step 1 · Script & Haru Card Readiness** (`evaluate_script_chapters`)
   Scores beat progression, host chemistry/contrast, Haru cue readiness, and Voice Design
   preview prose across every chapter in one batched Decision call.
2. **Step 2 · Multi-Candidate Voice Design Picker** (`pick_best_voice_candidate`)
   Auditions multiple synthetic voice candidates against the voice description and preview
   text and picks the cleanest, most faithful studio voice.
3. **Step 3 · Multimodal Chapter Take QC & Smart Auto-Retry** (`evaluate_chapter_take`)
   Listens to a compact stereo preview of the rendered Host A + Host B stems (alongside
   short host reference clips and planned beats), scores Beat Coverage, Conversational Flow,
   Voice Fidelity, and Ending Cleanliness, and detects repetition loops, language drift,
   monologue imbalance, or audio artifacts. Guides one automatic retry when a take fails QC
   and keeps whichever take scored higher.
4. **Step 4 · Track 3 SFX Placement Filter & Audio Take Picker** (`filter_sfx_cues`,
   `pick_best_sfx_take`)
   Prunes noisy/distracting LLM-proposed SFX cues and selects the cleanest speech-free
   Stable Audio take when multiple variations are generated.

All automated gates are gracefully optional: when ``H3_DECISION=0`` or no Gemini API key is
configured, every pipeline stage falls back cleanly to local deterministic checks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import contextvars
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from h3_app.audio import decision_qc
from h3_app.errors import H3Error
from h3_app.llm import decisions

from .schema import (
    DEFAULT_GUIDANCE_SCALE,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    MUTUAL_PAD_FRAMES,
    PODCAST_LANGUAGE_LABELS,
    SAMPLE_RATE_NATIVE,
    clamp,
    resolve_project_file,
    resolve_scene_index,
)
from .speakers import (
    detect_language_code,
    equal_power_gains,
    load_mono_24k,
    resolve_scene_language,
)
from . import sfx_policy

DECISION_PASS_SCORE = 65
DECISION_RETRY_SCORE = 55
DEFECT_HARD_THRESHOLD = 0.72
DEFECT_WARN_THRESHOLD = 0.55
SFX_CUE_MIN_FIT = 0.45
VOICE_CANDIDATE_COUNT = 2
SFX_CANDIDATE_COUNT = 2
REF_SNIPPET_SECONDS = 8.0
VOICE_RMS_THRESHOLD = 0.012
MAX_SILENCE_GAP_HARD_S = 5.5
MAX_LEAD_SILENCE_HARD_S = 5.0
MAX_DEAD_AIR_RATIO_HARD = 0.48

TAKE_LABELS = ("Poor take", "Weak take", "Fair take", "Good take", "Strong take")
SCRIPT_LABELS = ("Needs work", "Weak brief", "Usable brief", "Strong brief", "Ready to record")

# ---------------------------------------------------------------------------
# Calibrated rubrics (lowest level first, matching h3_app.media_review)
# ---------------------------------------------------------------------------

SCRIPT_BEATS_LEVELS = (
    "Empty or generic: vague filler lines with no concrete facts, examples, or progression.",
    "Weak arc: repetitive agreement or disconnected points with few specific details.",
    "Passable outline: covers the topic, but several beats lack punch or concrete grounding.",
    "Strong beat sheet: concrete facts, clear setup-to-payoff arc, and engaging questions.",
    "Broadcast-ready arc: tight, vivid beats where every turn adds a fresh angle, fact, or twist.",
)

VOICE_MATCH_LEVELS = decision_qc.VOICE_MATCH_LEVELS
VOICE_SPEECH_LEVELS = decision_qc.VOICE_SPEECH_LEVELS

CHAPTER_BEATS_LEVELS = (
    "Off-topic: ignores the planned chapter beats and concrete facts entirely.",
    "Weak coverage: mentions the broad topic superficially while missing most planned beats.",
    "Partial coverage: lands roughly half the planned beats or drifts into filler.",
    "Good coverage: hits most planned beats and concrete facts in a logical flow.",
    "Complete coverage: naturally lands all planned beats and key facts without sounding scripted.",
)

CHAPTER_FLOW_LEVELS = (
    "Broken dialogue: dead air, one-sided monologue, awkward stalls, or stuck repetition loop.",
    "Stiff flow: unnatural pacing, robotic turn handoffs, or repetitive polite agreement.",
    "Passable banter: intelligible two-way conversation, though pacing or chemistry is uneven.",
    "Good flow: lively, natural conversational rhythm, responsive reactions, and balanced turns.",
    "Great podcast chemistry: effortless, engaging full-duplex banter with natural timing and energy.",
)

CHAPTER_VOICE_LEVELS = (
    "Broken voices: severe audio distortion, unintelligible codec glitches, or wrong/swapped voices.",
    "Weak voices: noticeable timbre drift from references, muffled speech, or distracting artifacts.",
    "Acceptable voices: clear enough to follow with minor timbre drift or roughness.",
    "Good voices: clean, distinct hosts staying close to their reference voices and personas.",
    "Broadcast voices: crystal-clear, expressive, unmistakably distinct hosts matching references.",
)

CHAPTER_ENDING_LEVELS = (
    "Abrupt cutoff: hard cut right in the middle of a word, unfinished sentence, or unanswered question.",
    "Awkward ending: stops suddenly mid-discussion or trails off mid-thought without wrapping up the chapter.",
    "Passable ending: finishes a complete sentence, though the closing beat feels slightly rushed.",
    "Clean ending: wraps up the chapter's thought cleanly on a complete statement and natural pause.",
    "Polished landing: lands the final beat or chapter bridge naturally and resolves into a clean studio pause.",
)

CHAPTER_OVERALL_LEVELS = (
    "Unusable chapter: severe repetition loop, wrong language, silence, or broken audio; must retake.",
    "Weak chapter: major drift from beats, monologue imbalance, or distracting flaws; retake advised.",
    "Usable draft: listenable and mostly on-topic, with noticeable room for tighter delivery.",
    "Good chapter: natural two-host conversation, clean audio, and faithful beat coverage.",
    "Broadcast-ready chapter: natural chemistry, crisp voices, complete beat arc, and clean finish.",
)

SFX_MATCH_LEVELS = decision_qc.SFX_MATCH_LEVELS

_RETAKE_HINTS: dict[str, dict[str, str]] = {
    "en": {
        "repetition_loop": "Do not repeat phrases, examples, or polite agreements—advance straight to a new point on every turn.",
        "language_drift": "Speak strictly in natural English for every sentence; never switch to another language.",
        "monologue_imbalance": "Keep each turn crisp (1–3 sentences) so both hosts share the mic evenly with lively back-and-forth.",
        "audio_artifacts": "Speak clearly and steadily in a clean studio tone without trailing murmurs or long dead air.",
        "dead_air": "Keep brisk, responsive back-and-forth with zero long silences—pick up immediately whenever the other host finishes.",
        "low_beats": "Hit each ordered beat and concrete fact in sequence instead of drifting into generic small talk.",
        "rough_ending": "Wrap up cleanly on the final beat with a complete declarative takeaway or bridge—never end on an open question or mid-thought—then pause quietly.",
    },
    "zh": {
        "repetition_loop": "严禁重复刚才说过的观点、例子或附和套话，每次接话必须推进到新的事实或角度。",
        "language_drift": "全程严格使用自然流畅的中文对谈，不要切换到英文或其他语言。",
        "monologue_imbalance": "每次发言控制在 1–3 句以内，两位主播轮流自然接话互动，避免单人长篇独白。",
        "audio_artifacts": "保持清晰稳定的棚内播音状态，吐字清楚，不要出现长时间空白或含糊杂音。",
        "dead_air": "保持紧凑自然的接话节奏，杜绝长时间冷场和空白，对方话音刚落立刻接上推进下一节拍。",
        "low_beats": "紧扣本章节的顺序节拍与具体事实逐条展开，不要偏题闲聊。",
        "rough_ending": "平稳落在最后一个节拍上，用一句完整自然的总结或过渡收束本章——不要留开放问题或说到一半停住——说完自然停顿留白。",
    },
}


def available(api_key: str = "") -> bool:
    """True when Gemini Decision is enabled (`H3_DECISION!=0`) and a Gemini API key is configured."""
    return decisions.key_or_none(api_key) is not None


def _require_key(api_key: str = "", *, action: str = "Gemini Decision check") -> str:
    if not decisions.enabled():
        raise H3Error(f"{action} is disabled because H3_DECISION=0.")
    key = decisions.key_or_none(api_key)
    if key is None:
        raise H3Error(
            f"{action} uses Gemini Decision (gemini-decision-1): configure GEMINI_API_KEY (or GEMINI_FREE_API_KEY) "
            "on the server or enter a Gemini API key in System / AI Planner settings."
        )
    return key


def _score_pct(answer: Mapping[str, Any] | None) -> int | None:
    return decisions.score_pct(answer)


def _label_for(score_pct: int, labels: tuple[str, ...] = TAKE_LABELS) -> str:
    frac = clamp(float(score_pct) / 100.0, 0.0, 1.0)
    idx = min(len(labels) - 1, int(round(frac * (len(labels) - 1))))
    return labels[idx]


def _lang_display(lang_code: str) -> str:
    return PODCAST_LANGUAGE_LABELS.get(lang_code, lang_code or "the target language")


def _hint_text(lang: str, key: str) -> str:
    table = _RETAKE_HINTS.get(lang) or _RETAKE_HINTS["en"]
    return table.get(key) or _RETAKE_HINTS["en"].get(key) or ""


def _write_compact_audio(samples: np.ndarray, sample_rate: int, target_dir: Path, stem: str) -> Path:
    """Write audio compactly (48k/96k MP3 via ffmpeg if available, else 16 kHz PCM16 WAV) for Decision upload."""
    return decision_qc.encode_compact_array(samples, sample_rate, target_dir, stem)


def prepare_speaker_ref_snippets(
    preset_a_path: Path | None,
    preset_b_path: Path | None,
    target_dir: Path,
) -> tuple[Path | None, Path | None]:
    """Pre-encode short compact Host A / Host B reference snippets once for multi-chapter reviews."""
    out: list[Path | None] = [None, None]
    for idx, (src_preset, stem_name) in enumerate(((preset_a_path, "ref_a"), (preset_b_path, "ref_b"))):
        if src_preset is None or not Path(src_preset).is_file():
            continue
        try:
            clip = load_mono_24k(src_preset)
            max_len = int(round(REF_SNIPPET_SECONDS * SAMPLE_RATE_NATIVE))
            if len(clip) > max_len:
                clip = clip[:max_len]
            if len(clip) >= int(SAMPLE_RATE_NATIVE * 0.5):
                out[idx] = _write_compact_audio(clip, SAMPLE_RATE_NATIVE, target_dir, stem_name)
        except Exception:
            out[idx] = None
    return out[0], out[1]


def _reference_snippet_block(preset_path: Path | None, label: str, tmp_dir: Path, stem: str) -> list[dict[str, Any]]:
    if preset_path is None or not Path(preset_path).is_file():
        return []
    try:
        clip = load_mono_24k(preset_path)
        max_len = int(round(REF_SNIPPET_SECONDS * SAMPLE_RATE_NATIVE))
        if len(clip) > max_len:
            clip = clip[:max_len]
        if len(clip) < int(SAMPLE_RATE_NATIVE * 0.5):
            return []
        encoded = _write_compact_audio(clip, SAMPLE_RATE_NATIVE, tmp_dir, stem)
        return [decisions.text(label), decisions.media_spec(encoded)]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Gate 1: Step 1 Script & Haru Card Readiness
# ---------------------------------------------------------------------------

def evaluate_script_chapters(
    project: Mapping[str, Any],
    *,
    api_key: str = "",
    require_key: bool = False,
) -> dict[str, Any] | None:
    """Evaluate every planned chapter and speaker voice preview in one batched Gemini Decision call."""
    key = _require_key(api_key, action="Script readiness check") if require_key else decisions.key_or_none(api_key)
    if key is None:
        return None

    scenes = list(project.get("scenes") or [])
    if not scenes:
        raise H3Error("Plan at least one chapter before running the script readiness check.")

    spk_a = (project.get("speakers") or {}).get("host_a") or {}
    spk_b = (project.get("speakers") or {}).get("host_b") or {}
    name_a = str(spk_a.get("name") or "Host A")
    name_b = str(spk_b.get("name") or "Host B")

    context_lines = [
        f"Podcast Episode: {project.get('title') or 'Untitled Podcast'}",
        f"Host A ({name_a}): {str(spk_a.get('speaking_style') or '')[:450]}",
        f"Host A voice preview text: {str(spk_a.get('preview_text') or '')[:350]}",
        f"Host B ({name_b}): {str(spk_b.get('speaking_style') or '')[:450]}",
        f"Host B voice preview text: {str(spk_b.get('preview_text') or '')[:350]}",
        "",
    ]

    questions: dict[str, dict[str, Any]] = {}
    if str(spk_a.get("preview_text") or "").strip():
        questions["preview_a"] = decisions.yes_no(
            f"Is Host A ({name_a})'s voice preview text clean, calm spoken prose (roughly 2-4 sentences) "
            "with no stage directions, speaker labels, brackets, or shouting?",
            yes="Clean calm spoken sentences suitable for Voice Design synthesis.",
            no="Contains stage directions, labels, brackets, shouting, or is too brief/unnatural.",
        )
    if str(spk_b.get("preview_text") or "").strip():
        questions["preview_b"] = decisions.yes_no(
            f"Is Host B ({name_b})'s voice preview text clean, calm spoken prose (roughly 2-4 sentences) "
            "with no stage directions, speaker labels, brackets, or shouting?",
            yes="Clean calm spoken sentences suitable for Voice Design synthesis.",
            no="Contains stage directions, labels, brackets, shouting, or is too brief/unnatural.",
        )

    total_scenes = len(scenes)
    for idx, sc in enumerate(scenes):
        sid = str(sc.get("scene_id") or f"sc_{idx + 1:02d}")
        lang_code = resolve_scene_language(dict(project), sc)
        lang_label = _lang_display(lang_code)
        pos = "OPENING" if idx == 0 else ("CLOSING" if idx == total_scenes - 1 else "MIDDLE")
        cues = sc.get("haru_cues") or {}
        beats = sc.get("display_script") or []

        context_lines.append(
            f"## Chapter {sid} ({pos} · {idx + 1}/{total_scenes} · lang={lang_label} · window={sc.get('target_duration_s', 60)}s · first={sc.get('first_speaker', 'host_a')}): {sc.get('title') or sid}"
        )
        for b_i, b in enumerate(beats, start=1):
            who = name_b if b.get("speaker") == "host_b" else name_a
            cue_tag = f" [{b['cue']}]" if b.get("cue") else ""
            context_lines.append(f"  {b_i}. {who}{cue_tag}: {b.get('text', '')}")
        if str(cues.get("background") or "").strip():
            context_lines.append(f"  background: {str(cues['background'])[:750]}")
        context_lines.append(f"  situation_a: {str(cues.get('situation_a') or '')[:750]}")
        context_lines.append(f"  situation_b: {str(cues.get('situation_b') or '')[:750]}")
        context_lines.append("")

        dur_s = int(sc.get("target_duration_s") or 60)
        questions[f"beats_{sid}"] = decisions.score(
            f"For chapter {sid} ({dur_s}s window, {len(beats)} beats; target ~2 beats per 60s / ~30s per beat), how strong, concrete, well-paced for the {dur_s}s window "
            "(not overcrowded with too many beats), and progressively structured is the ordered beat sheet "
            "(setup -> pushback/evidence -> payoff without filler agreement)?",
            SCRIPT_BEATS_LEVELS,
        )
        questions[f"contrast_{sid}"] = decisions.yes_no(
            f"In chapter {sid}, do {name_a} and {name_b} bring distinct perspectives, curiosity, or playful tension "
            "rather than politely echoing each other?",
            yes="Distinct viewpoints, follow-up questions, or engaging tension between the two hosts.",
            no="Generic polite agreement or indistinguishable voices.",
        )
        continuity_clause = (
            "opens the show warmly with an immediate hook and wraps cleanly on the final beat into Chapter 2"
            if pos == "OPENING"
            else (
                "continues smoothly and closes with a complete warm sign-off"
                if pos == "CLOSING"
                else "picks up mid-episode WITHOUT re-introducing the show or saying 'welcome back', and lands on a resolved closing beat"
            )
        )
        questions[f"haru_ready_lang_{sid}"] = decisions.yes_no(
            f"In chapter {sid}, are situation_a and situation_b written cleanly in {lang_label} without awkward untranslated phrasing?",
            yes=f"Natural {lang_label} throughout.",
            no=f"Wrong language or broken phrasing outside {lang_label}.",
        )
        questions[f"haru_ready_facts_{sid}"] = decisions.yes_no(
            f"In chapter {sid}, are situation_a and situation_b grounded in concrete shared facts/examples rather than vague filler?",
            yes="Grounded concrete facts, numbers, or examples matching beats.",
            no="Generic filler or missing factual grounding.",
        )
        questions[f"haru_ready_continuity_{sid}"] = decisions.yes_no(
            f"In chapter {sid}, do situation_a and situation_b satisfy {pos.lower()} chapter continuity ({continuity_clause})?",
            yes="Proper chapter transition/entry continuity.",
            no="Awkward show re-introduction mid-episode or unfinished closing.",
        )

    answers = decisions.decide(questions, decisions.text("\n".join(context_lines)), key=key, timeout=90)
    now = int(time.time())
    chapters_out: dict[str, dict[str, Any]] = {}
    flagged: list[str] = []

    for idx, sc in enumerate(scenes):
        sid = str(sc.get("scene_id") or f"sc_{idx + 1:02d}")
        lang_label = _lang_display(resolve_scene_language(dict(project), sc))
        beats_pct = _score_pct(answers.get(f"beats_{sid}"))
        contrast_p = decisions.yes_probability(answers.get(f"contrast_{sid}"))
        legacy_ready_p = decisions.yes_probability(answers.get(f"haru_ready_{sid}"))
        ready_lang_p = decisions.yes_probability(answers.get(f"haru_ready_lang_{sid}"))
        ready_facts_p = decisions.yes_probability(answers.get(f"haru_ready_facts_{sid}"))
        ready_cont_p = decisions.yes_probability(answers.get(f"haru_ready_continuity_{sid}"))
        sub_ready = [p for p in (ready_lang_p, ready_facts_p, ready_cont_p) if p is not None]
        if sub_ready:
            ready_p = min(sub_ready)
        else:
            ready_p = legacy_ready_p

        parts = [v for v in (
            beats_pct,
            round(contrast_p * 100) if contrast_p is not None else None,
            round(ready_p * 100) if ready_p is not None else None,
        ) if v is not None]
        score = int(round(sum(parts) / len(parts))) if parts else 75
        issues: list[str] = []
        if beats_pct is not None and beats_pct < 60:
            issues.append("Weak beat progression / add concrete facts or examples")
        if contrast_p is not None and contrast_p < 0.5:
            issues.append("Low host contrast (hosts agree too politely)")
        if ready_lang_p is not None and ready_lang_p < 0.55:
            issues.append(f"Haru situation brief language mismatch (expected {lang_label})")
        if ready_facts_p is not None and ready_facts_p < 0.55:
            issues.append("Haru situation brief needs concrete shared facts")
        if ready_cont_p is not None and ready_cont_p < 0.55:
            issues.append("Haru situation brief needs smoother chapter continuity")
        if not sub_ready and ready_p is not None and ready_p < 0.55:
            issues.append("Haru situation brief needs tighter language/continuity grounding")
        passed = score >= DECISION_PASS_SCORE and not issues
        if not passed:
            flagged.append(sid)
        chapters_out[sid] = {
            "status": "done",
            "model": decisions.MODEL,
            "score": score,
            "label": _label_for(score, SCRIPT_LABELS),
            "pass": passed,
            "beats": beats_pct,
            "contrast": round(contrast_p * 100) if contrast_p is not None else None,
            "haru_ready": round(ready_p * 100) if ready_p is not None else None,
            "issues": issues,
            "finished": now,
        }

    preview_warnings: list[str] = []
    for role, key_name, host_name in (("host_a", "preview_a", name_a), ("host_b", "preview_b", name_b)):
        p = decisions.yes_probability(answers.get(key_name))
        if p is not None and p < 0.5:
            preview_warnings.append(
                f"{host_name}'s voice preview text may hurt Voice Design quality ({round(p * 100)}% clean prose)."
            )

    avg_score = int(round(sum(c["score"] for c in chapters_out.values()) / max(1, len(chapters_out))))
    return {
        "model": decisions.MODEL,
        "average_score": avg_score,
        "chapters": chapters_out,
        "flagged_chapters": flagged,
        "preview_warnings": preview_warnings,
    }


# ---------------------------------------------------------------------------
# Gate 2: Step 2 Multi-Candidate Voice Design Picker
# ---------------------------------------------------------------------------

def pick_best_voice_candidate(
    candidates: Sequence[Any],
    *,
    description: str,
    preview_text: str,
    language: str = "",
    api_key: str = "",
) -> tuple[Any, dict[str, Any] | None]:
    """Select the cleanest, most brief-faithful Voice Design candidate via Gemini Decision."""
    return decision_qc.pick_best_voice_candidate(
        candidates,
        description=description,
        preview_text=preview_text,
        language=language,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Gate 3: Step 3 Chapter Audio Take QC (Local + Multimodal Gemini Decision)
# ---------------------------------------------------------------------------

def _split_utterances_for_loop_check(transcript_a: str, transcript_b: str) -> list[tuple[str, str]]:
    """Split chapter transcripts into interleaved sentence chunks so both hosts and echoes are checked."""
    from itertools import zip_longest

    splitter = re.compile(r"[.!?。！？\n]+")
    chunks_a = [("host_a", c.strip()) for c in splitter.split(str(transcript_a or "")) if len(c.strip()) >= 8]
    chunks_b = [("host_b", c.strip()) for c in splitter.split(str(transcript_b or "")) if len(c.strip()) >= 8]
    out: list[tuple[str, str]] = []
    for item_a, item_b in zip_longest(chunks_a, chunks_b):
        if item_a is not None:
            out.append(item_a)
        if item_b is not None:
            out.append(item_b)
    return out


def _detect_chapter_repetition_loop(transcript_a: str, transcript_b: str) -> str | None:
    """Check Host A alone, Host B alone, and interleaved A/B turns so neither host is masked by the other."""
    from .live import detect_repetition_loop

    splitter = re.compile(r"[.!?。！？\n]+")
    chunks_a = [("host_a", c.strip()) for c in splitter.split(str(transcript_a or "")) if len(c.strip()) >= 8]
    chunks_b = [("host_b", c.strip()) for c in splitter.split(str(transcript_b or "")) if len(c.strip()) >= 8]
    for seq in (chunks_a, chunks_b, _split_utterances_for_loop_check(transcript_a, transcript_b)):
        hit = detect_repetition_loop(seq)
        if hit:
            return hit
    return None


def local_chapter_qc(
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    *,
    transcript_a: str = "",
    transcript_b: str = "",
    expected_lang: str = "",
    hit_hard_cap: bool = False,
    dead_air_stall: bool = False,
) -> dict[str, Any]:
    """Zero-GPU acoustic & transcript sanity check for a rendered dual-stem chapter."""
    a = np.asarray(stem_a, dtype=np.float32).reshape(-1)
    b = np.asarray(stem_b, dtype=np.float32).reshape(-1)
    n = max(len(a), len(b), 1)
    total_s = n / float(SAMPLE_RATE_NATIVE)
    frame_sec = FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)

    def _frame_rms(arr: np.ndarray, target_frames: int) -> np.ndarray:
        if target_frames <= 0:
            return np.zeros(0, dtype=np.float32)
        needed = target_frames * FRAME_SAMPLES
        if len(arr) < needed:
            arr = np.pad(arr, (0, needed - len(arr)))
        reshaped = arr[:needed].reshape(target_frames, FRAME_SAMPLES)
        return np.sqrt(np.mean(reshaped ** 2, axis=1))

    n_frames = n // FRAME_SAMPLES
    rms_a = _frame_rms(a, n_frames)
    rms_b = _frame_rms(b, n_frames)
    active_a = rms_a >= VOICE_RMS_THRESHOLD
    active_b = rms_b >= VOICE_RMS_THRESHOLD
    active_any = active_a | active_b

    voiced_a_s = int(np.sum(active_a)) * frame_sec
    voiced_b_s = int(np.sum(active_b)) * frame_sec
    voiced_total = voiced_a_s + voiced_b_s

    # Measure leading silence, longest continuous mutual-silence gap, and dead-air ratio.
    lead_silence_frames = 0
    max_gap_frames = 0
    if n_frames > 0:
        active_indices = np.flatnonzero(active_any)
        if len(active_indices) == 0:
            lead_silence_frames = n_frames
            max_gap_frames = n_frames
        else:
            first_active = int(active_indices[0])
            lead_silence_frames = first_active
            run = 0
            for is_active in active_any[first_active:]:
                if is_active:
                    run = 0
                else:
                    run += 1
                    if run > max_gap_frames:
                        max_gap_frames = run

    lead_silence_s = lead_silence_frames * frame_sec
    max_gap_s = max_gap_frames * frame_sec
    # Ignore up to normal boundary tail pad (MUTUAL_PAD_FRAMES) when computing dead-air ratio.
    silent_frames = int(np.sum(~active_any)) if n_frames > 0 else 0
    eff_silent = max(0, silent_frames - MUTUAL_PAD_FRAMES)
    eff_total = max(1, n_frames - MUTUAL_PAD_FRAMES)
    dead_air_ratio = (eff_silent / float(eff_total)) if n_frames > MUTUAL_PAD_FRAMES else 0.0

    flags: list[str] = []
    hard_fail = False
    defect_keys: list[str] = []

    if dead_air_stall:
        hard_fail = True
        flags.append(f"Dead-air stall aborted early (max gap {max_gap_s:.1f}s)")
        defect_keys.append("dead_air")

    if voiced_total < 1.5:
        hard_fail = True
        flags.append("Nearly silent chapter take")
        defect_keys.append("dead_air")
    elif total_s >= 15.0 and min(voiced_a_s, voiced_b_s) < 0.8:
        hard_fail = True
        quiet_who = "Host A" if voiced_a_s < voiced_b_s else "Host B"
        flags.append(f"{quiet_who} stayed almost completely silent ({min(voiced_a_s, voiced_b_s):.1f}s)")
        defect_keys.append("monologue_imbalance")

    if not dead_air_stall and voiced_total >= 1.5:
        if max_gap_s >= MAX_SILENCE_GAP_HARD_S:
            hard_fail = True
            flags.append(f"Long dead-air silence gap ({max_gap_s:.1f}s)")
            defect_keys.append("dead_air")
        elif lead_silence_s >= MAX_LEAD_SILENCE_HARD_S:
            hard_fail = True
            flags.append(f"Long leading silence ({lead_silence_s:.1f}s)")
            defect_keys.append("dead_air")
        elif total_s >= 15.0 and dead_air_ratio >= MAX_DEAD_AIR_RATIO_HARD:
            hard_fail = True
            flags.append(f"Excessive silence ({round(dead_air_ratio * 100)}% dead air)")
            defect_keys.append("dead_air")

    # Reuse Live Studio's repetition detector on Host A, Host B, and interleaved turns.
    combined_tx = f"{transcript_a} {transcript_b}".strip()
    if combined_tx:
        loop_sample = _detect_chapter_repetition_loop(transcript_a, transcript_b)
        if loop_sample:
            hard_fail = True
            flags.append(f"Repetition loop detected ({loop_sample[:48]}…)")
            defect_keys.append("repetition_loop")

        # Non-Latin vs Latin language-switch check (zero-cost script check).
        if expected_lang in {"zh", "ja", "ko", "ru", "en"} and len(combined_tx) >= 24:
            detected = detect_language_code(combined_tx)
            if detected != expected_lang and not (expected_lang == "en" and detected == "en"):
                if expected_lang in {"zh", "ja", "ko", "ru"} or detected in {"zh", "ja", "ko", "ru"}:
                    hard_fail = True
                    flags.append(f"Language drift detected (expected {expected_lang}, heard {detected})")
                    defect_keys.append("language_drift")

    if hit_hard_cap:
        hard_fail = True
        flags.append("Hit hard duration cap (mid-sentence cutoff)")
        defect_keys.append("rough_ending")

    return {
        "hard_fail": hard_fail,
        "flags": flags,
        "defect_keys": list(dict.fromkeys(defect_keys)),
        "metrics": {
            "duration_s": round(total_s, 2),
            "voiced_a_s": round(voiced_a_s, 2),
            "voiced_b_s": round(voiced_b_s, 2),
            "lead_silence_s": round(lead_silence_s, 2),
            "max_gap_s": round(max_gap_s, 2),
            "dead_air_ratio": round(dead_air_ratio, 3),
            "dead_air_stall": bool(dead_air_stall),
            "hit_hard_cap": bool(hit_hard_cap),
        },
    }


def _mix_preview_stereo(stem_a: np.ndarray, stem_b: np.ndarray) -> np.ndarray:
    a = np.asarray(stem_a, dtype=np.float32).reshape(-1)
    b = np.asarray(stem_b, dtype=np.float32).reshape(-1)
    n = max(len(a), len(b))
    if len(a) < n:
        a = np.pad(a, (0, n - len(a)))
    if len(b) < n:
        b = np.pad(b, (0, n - len(b)))
    la, ra = equal_power_gains(-0.35)
    lb, rb = equal_power_gains(0.35)
    left = np.clip(a * la + b * lb, -0.98, 0.98)
    right = np.clip(a * ra + b * rb, -0.98, 0.98)
    return np.stack([left, right], axis=1).astype(np.float32)


def _compose_retake_hint(lang: str, defect_keys: Sequence[str]) -> str:
    hints: list[str] = []
    for k in defect_keys:
        txt = _hint_text(lang, k)
        if txt and txt not in hints:
            hints.append(txt)
    return " ".join(hints[:2])[:420]


def evaluate_chapter_take(
    project: Mapping[str, Any],
    project_dir: Path,
    scene_index: int,
    *,
    stem_a: np.ndarray | None = None,
    stem_b: np.ndarray | None = None,
    transcript: Mapping[str, str] | None = None,
    hit_hard_cap: bool = False,
    dead_air_stall: bool = False,
    preset_a_path: Path | None = None,
    preset_b_path: Path | None = None,
    preencoded_refs: tuple[Path | None, Path | None] | None = None,
    api_key: str = "",
    require_key: bool = False,
) -> dict[str, Any]:
    """Evaluate a rendered podcast chapter with local QC + multimodal Gemini Decision audio review."""
    scene = resolve_scene_index(dict(project), scene_index)
    sid = str(scene["scene_id"])
    lang = resolve_scene_language(dict(project), scene)
    lang_label = _lang_display(lang)

    if stem_a is None:
        wav_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
        if not wav_a.is_file():
            raise H3Error(f"Render stems for {sid} before running Decision review.")
        stem_a = load_mono_24k(wav_a)
    if stem_b is None:
        wav_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
        if not wav_b.is_file():
            raise H3Error(f"Render stems for {sid} before running Decision review.")
        stem_b = load_mono_24k(wav_b)

    tx = dict(transcript) if isinstance(transcript, Mapping) else dict(scene.get("render_transcript") or {})
    tx_a = str(tx.get("host_a") or "").strip()
    tx_b = str(tx.get("host_b") or "").strip()

    local = local_chapter_qc(
        stem_a,
        stem_b,
        transcript_a=tx_a,
        transcript_b=tx_b,
        expected_lang=lang,
        hit_hard_cap=hit_hard_cap,
        dead_air_stall=dead_air_stall,
    )

    key = _require_key(api_key, action="Chapter Decision review") if require_key else decisions.key_or_none(api_key)
    now = int(time.time())
    unrecoverable_local = bool(local["hard_fail"]) and bool(
        {"dead_air", "monologue_imbalance"} & set(local["defect_keys"])
    )
    if key is None or (not require_key and unrecoverable_local):
        local_score = 35 if local["hard_fail"] else (72 if local["flags"] else 82)
        return {
            "status": "done",
            "model": "local-qc",
            "score": local_score,
            "label": _label_for(local_score),
            "pass": not local["hard_fail"] and not local["flags"],
            "should_retry": bool(local["hard_fail"]),
            "scores": {},
            "defects": {},
            "flags": list(local["flags"]),
            "defect_keys": list(local["defect_keys"]),
            "retake_hint": _compose_retake_hint(lang, local["defect_keys"]),
            "local_metrics": local["metrics"],
            "finished": now,
        }

    spk_a = (project.get("speakers") or {}).get("host_a") or {}
    spk_b = (project.get("speakers") or {}).get("host_b") or {}
    name_a = str(spk_a.get("name") or "Host A")
    name_b = str(spk_b.get("name") or "Host B")
    beats = scene.get("display_script") or []
    beat_lines = [
        f"{i}. {name_b if b.get('speaker') == 'host_b' else name_a}"
        + (f" ({b['cue']})" if b.get("cue") else "")
        + f": {b.get('text', '')}"
        for i, b in enumerate(beats, start=1)
        if str(b.get("text") or "").strip()
    ]
    cues = scene.get("haru_cues") or {}
    tweak = str(scene.get("director_tweak") or "").strip()

    brief_lines = [
        f"Podcast Chapter {sid}: {scene.get('title') or sid}",
        f"Target spoken language: {lang_label} ({lang})",
        f"Host A (left channel): {name_a} — {str(spk_a.get('speaking_style') or '')[:500]}",
        f"Host B (right channel): {name_b} — {str(spk_b.get('speaking_style') or '')[:500]}",
        f"Expected opening speaker: {name_b if scene.get('first_speaker') == 'host_b' else name_a}",
    ]
    if beat_lines:
        brief_lines.append("Planned beats:\n" + "\n".join(beat_lines[:10]))
    if str(cues.get("background") or "").strip():
        brief_lines.append(f"Shared background facts: {str(cues['background'])[:900]}")
    if str(cues.get("situation_a") or "").strip():
        brief_lines.append(f"Host A brief: {str(cues['situation_a'])[:900]}")
    if str(cues.get("situation_b") or "").strip():
        brief_lines.append(f"Host B brief: {str(cues['situation_b'])[:900]}")
    if tweak:
        brief_lines.append(f"Director tweak: {tweak[:400]}")
    if tx_a or tx_b:
        def _head_tail(s: str, limit: int = 1500) -> str:
            if len(s) <= limit:
                return s
            half = limit // 2 - 10
            return f"{s[:half]} ... {s[-half:]}"

        brief_lines.append(
            f"Captured live transcript preview:\n- {name_a}: {_head_tail(tx_a)}\n- {name_b}: {_head_tail(tx_b)}"
        )

    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pod-dec-ch-")))
            stereo = _mix_preview_stereo(stem_a, stem_b)
            chapter_audio = _write_compact_audio(stereo, SAMPLE_RATE_NATIVE, tmp_dir, f"{sid}_stereo")

            raw_items: list[Any] = [decisions.text("\n".join(brief_lines))]
            has_refs = False
            if preencoded_refs is not None:
                enc_a, enc_b = preencoded_refs
                ref_a_blocks = [decisions.text(f"Reference voice for Host A ({name_a}):"), decisions.media_spec(enc_a)] if (enc_a and Path(enc_a).is_file()) else []
                ref_b_blocks = [decisions.text(f"Reference voice for Host B ({name_b}):"), decisions.media_spec(enc_b)] if (enc_b and Path(enc_b).is_file()) else []
            else:
                ref_a_blocks = _reference_snippet_block(preset_a_path, f"Reference voice for Host A ({name_a}):", tmp_dir, "ref_a")
                ref_b_blocks = _reference_snippet_block(preset_b_path, f"Reference voice for Host B ({name_b}):", tmp_dir, "ref_b")
            if ref_a_blocks or ref_b_blocks:
                has_refs = True
                raw_items.extend(ref_a_blocks)
                raw_items.extend(ref_b_blocks)
            raw_items.append(
                decisions.text(
                    f"Generated podcast chapter stereo audio ({name_a} slightly left, {name_b} slightly right):"
                )
            )
            raw_items.append(decisions.media_spec(chapter_audio))
            blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack)

            voice_q = (
                "How clear, natural, distinct, and faithful to the attached host reference voices are the two speakers?"
                if has_refs
                else "How clear, natural, distinct, and free of distortion or codec glitches are the two hosts' voices?"
            )
            questions: dict[str, dict[str, Any]] = {
                "beat_coverage": decisions.score(
                    "How faithfully do the two hosts cover the planned chapter beats, concrete facts, and director tweak?",
                    CHAPTER_BEATS_LEVELS,
                ),
                "natural_flow": decisions.score(
                    "How natural, balanced, and engaging is the two-host conversational flow, chemistry, and turn-taking?",
                    CHAPTER_FLOW_LEVELS,
                ),
                "voice_fidelity": decisions.score(voice_q, CHAPTER_VOICE_LEVELS),
                "ending_clean": decisions.score(
                    "Does the chapter end cleanly on a complete closing thought and natural pause "
                    "(rather than cutting off mid-sentence, stopping abruptly mid-discussion, or ending on an unanswered question)?",
                    CHAPTER_ENDING_LEVELS,
                ),
                "overall": decisions.score(
                    "Rate the overall broadcast quality of this generated podcast chapter.",
                    CHAPTER_OVERALL_LEVELS,
                ),
                "repetition_loop": decisions.yes_no(
                    "Does either host get stuck in a repetition loop, repeating the same phrase, point, or polite agreement over and over?",
                    yes="Clear repetitive loop or stalled echo spiral.",
                    no="Normal natural progression without looping.",
                ),
                "language_drift": decisions.yes_no(
                    f"Does either host switch away from {lang_label} into a different language (beyond isolated technical terms or proper nouns)?",
                    yes="Switches sentences or phrases into the wrong language.",
                    no=f"Stays naturally in {lang_label} throughout.",
                ),
                "monologue_imbalance": decisions.yes_no(
                    "Does one host dominate almost the entire chapter in a monologue while the other host barely speaks?",
                    yes="Severely one-sided monologue or one silent host.",
                    no="Healthy two-way exchange where both hosts contribute meaningfully.",
                ),
                "audio_artifacts": decisions.yes_no(
                    "Are there severe audio defects (garbled/unintelligible speech, loud static, harsh clipping, or long unnatural dead air)?",
                    yes="Severe audio artifacts, garbling, or dead air.",
                    no="Clean, intelligible studio speech throughout.",
                ),
            }

            answers = decisions.decide(questions, blocks, key=key, timeout=120)
    except Exception as exc:
        if require_key:
            raise
        print(f"[podcast:decision] Chapter {sid} Decision review skipped ({exc})", flush=True)
        local_score = 35 if local["hard_fail"] else (72 if local["flags"] else 82)
        return {
            "status": "done",
            "model": "local-qc",
            "score": local_score,
            "label": _label_for(local_score),
            "pass": not local["hard_fail"] and not local["flags"],
            "should_retry": bool(local["hard_fail"]),
            "scores": {},
            "defects": {},
            "flags": list(local["flags"]),
            "defect_keys": list(local["defect_keys"]),
            "retake_hint": _compose_retake_hint(lang, local["defect_keys"]),
            "local_metrics": local["metrics"],
            "error": str(exc),
            "finished": now,
        }

    beats_pct = _score_pct(answers.get("beat_coverage"))
    flow_pct = _score_pct(answers.get("natural_flow"))
    voice_pct = _score_pct(answers.get("voice_fidelity"))
    ending_pct = _score_pct(answers.get("ending_clean"))
    overall_pct = _score_pct(answers.get("overall"))

    aspect_scores = {
        k: v
        for k, v in (
            ("beats", beats_pct),
            ("flow", flow_pct),
            ("voice", voice_pct),
            ("ending", ending_pct),
        )
        if v is not None
    }
    if overall_pct is None:
        overall_pct = int(round(sum(aspect_scores.values()) / len(aspect_scores))) if aspect_scores else 70

    defects: dict[str, float] = {}
    for dkey in ("repetition_loop", "language_drift", "monologue_imbalance", "audio_artifacts"):
        p = decisions.yes_probability(answers.get(dkey))
        if p is not None:
            defects[dkey] = round(p, 3)

    flags = list(local["flags"])
    defect_keys = list(local["defect_keys"])
    hard_defect = bool(local["hard_fail"])

    defect_labels = {
        "repetition_loop": "Repetition loop",
        "language_drift": f"Language drift (expected {lang.upper()})",
        "monologue_imbalance": "One-sided monologue",
        "audio_artifacts": "Audio glitches / dead air",
    }
    for dkey, prob in defects.items():
        if prob >= DEFECT_WARN_THRESHOLD:
            label = f"{defect_labels[dkey]} ({round(prob * 100)}%)"
            if label not in flags:
                flags.append(label)
            if dkey not in defect_keys:
                defect_keys.append(dkey)
        if prob >= DEFECT_HARD_THRESHOLD:
            hard_defect = True

    if beats_pct is not None and beats_pct < 50:
        flags.append(f"Missed planned beats ({beats_pct}/100)")
        if "low_beats" not in defect_keys:
            defect_keys.append("low_beats")
    if ending_pct is not None and ending_pct <= 25:
        flags.append(f"Abrupt cutoff / unfinished ending ({ending_pct}/100)")
        if "rough_ending" not in defect_keys:
            defect_keys.append("rough_ending")
        hard_defect = True
    elif ending_pct is not None and ending_pct < 45:
        flags.append(f"Abrupt ending ({ending_pct}/100)")
        if "rough_ending" not in defect_keys:
            defect_keys.append("rough_ending")

    # Clamp overall score downward if hard acoustic failure or high-probability defect occurred.
    effective_score = int(overall_pct)
    if local["hard_fail"]:
        effective_score = min(effective_score, 40)
    elif hard_defect:
        effective_score = min(effective_score, 52)

    should_retry = hard_defect or effective_score < DECISION_RETRY_SCORE
    passed = (
        (not hard_defect)
        and effective_score >= DECISION_PASS_SCORE
        and (ending_pct is None or ending_pct >= 45)
        and not any(prob >= DEFECT_WARN_THRESHOLD for prob in defects.values())
    )

    return {
        "status": "done",
        "model": decisions.MODEL,
        "score": effective_score,
        "label": _label_for(effective_score),
        "pass": passed,
        "should_retry": should_retry,
        "scores": aspect_scores,
        "defects": defects,
        "flags": flags,
        "defect_keys": defect_keys,
        "retake_hint": _compose_retake_hint(lang, defect_keys),
        "local_metrics": local["metrics"],
        "finished": now,
    }


def build_retry_controls(
    verdict: Mapping[str, Any],
    *,
    base_guidance: float = DEFAULT_GUIDANCE_SCALE,
    base_tweak: str = "",
    lang: str = "en",
) -> dict[str, Any]:
    """Derive acoustic, logit, and continuity controls for a failed chapter QC retry.

    Preserves only the user's existing `base_tweak` without auto-injecting retake
    text rules into Haru's card; instead adjusts `guidance_scale`, `temperature_delta`,
    per-host `eop_bias`, `backchannel_level`, and `chain_prev_scene`.
    """
    _ = lang
    defect_keys = list(verdict.get("defect_keys") or [])
    scores = verdict.get("scores") if isinstance(verdict.get("scores"), Mapping) else {}
    metrics = verdict.get("local_metrics") if isinstance(verdict.get("local_metrics"), Mapping) else {}
    guidance = float(base_guidance)
    temperature_delta = 0.0
    eop_bias_a: float | None = None
    eop_bias_b: float | None = None
    backchannel_level_a = ""
    backchannel_level_b = ""
    chain_prev_scene = True

    # Check dead-air / repetition stalls BEFORE low_beats: a stalled take always has low
    # beat coverage, and tightening guidance on a stall makes dead air / stiffness worse.
    if "repetition_loop" in defect_keys:
        guidance -= 0.05
        temperature_delta = 0.06
    elif "dead_air" in defect_keys:
        guidance -= 0.05
        eop_bias_a = 0.15
        eop_bias_b = 0.15
    elif "language_drift" in defect_keys:
        guidance += 0.08
        chain_prev_scene = False
    elif "low_beats" in defect_keys or (isinstance(scores.get("beats"), (int, float)) and scores["beats"] < 55):
        guidance += 0.10
        temperature_delta = -0.04
    elif "rough_ending" in defect_keys:
        guidance += 0.05
    elif "flat_delivery" in defect_keys or "energy" in defect_keys:
        guidance += 0.04
        temperature_delta += 0.05

    if "pacing" in defect_keys:
        temperature_delta += 0.03
    if "crosstalk" in defect_keys:
        backchannel_level_a = backchannel_level_a or "low"
        backchannel_level_b = backchannel_level_b or "low"
    if "cut_off" in defect_keys:
        if eop_bias_a is None:
            eop_bias_a = -0.10
        if eop_bias_b is None:
            eop_bias_b = -0.10

    if "monologue_imbalance" in defect_keys:
        voiced_a = float(metrics.get("voiced_a_s") or 0.0)
        voiced_b = float(metrics.get("voiced_b_s") or 0.0)
        if voiced_a < voiced_b:
            eop_bias_a = 0.18
            eop_bias_b = -0.08
            backchannel_level_a = "high"
        elif voiced_b < voiced_a:
            eop_bias_a = -0.08
            eop_bias_b = 0.18
            backchannel_level_b = "high"

    guidance = round(clamp(guidance, *GUIDANCE_RANGE), 2)
    existing = str(base_tweak or "").strip()[:500]
    return {
        "director_tweak": existing,
        "guidance_scale": guidance,
        "temperature_delta": round(temperature_delta, 2),
        "eop_bias_a": eop_bias_a,
        "eop_bias_b": eop_bias_b,
        "backchannel_level_a": backchannel_level_a,
        "backchannel_level_b": backchannel_level_b,
        "chain_prev_scene": chain_prev_scene,
    }


def build_retry_plan(
    verdict: Mapping[str, Any],
    *,
    base_guidance: float = DEFAULT_GUIDANCE_SCALE,
    base_tweak: str = "",
    lang: str = "en",
) -> tuple[str, float]:
    """Derive `(retry_tweak, retry_guidance_scale)` from a failed chapter QC verdict."""
    controls = build_retry_controls(
        verdict,
        base_guidance=base_guidance,
        base_tweak=base_tweak,
        lang=lang,
    )
    return str(controls["director_tweak"]), float(controls["guidance_scale"])


_DEFAULT_EVALUATE_CHAPTER_TAKE = evaluate_chapter_take


def _local_only_chapter_verdict(local: Mapping[str, Any], lang: str, now: int, *, error_msg: str = "") -> dict[str, Any]:
    local_score = 35 if local["hard_fail"] else (72 if local["flags"] else 82)
    out: dict[str, Any] = {
        "status": "done",
        "model": "local-qc",
        "score": local_score,
        "label": _label_for(local_score),
        "pass": not local["hard_fail"] and not local["flags"],
        "should_retry": bool(local["hard_fail"]),
        "scores": {},
        "defects": {},
        "flags": list(local["flags"]),
        "defect_keys": list(local["defect_keys"]),
        "retake_hint": _compose_retake_hint(lang, local["defect_keys"]),
        "local_metrics": local["metrics"],
        "finished": now,
    }
    if error_msg:
        out["error"] = error_msg
    return out


def _verdict_from_chapter_answers(
    answers: Mapping[str, Any],
    *,
    suffix: str,
    local: Mapping[str, Any],
    lang: str,
    now: int,
) -> dict[str, Any]:
    beats_pct = _score_pct(answers.get(f"beat_coverage{suffix}"))
    flow_pct = _score_pct(answers.get(f"natural_flow{suffix}"))
    voice_pct = _score_pct(answers.get(f"voice_fidelity{suffix}"))
    ending_pct = _score_pct(answers.get(f"ending_clean{suffix}"))
    overall_pct = _score_pct(answers.get(f"overall{suffix}"))

    aspect_scores = {
        k: v
        for k, v in (
            ("beats", beats_pct),
            ("flow", flow_pct),
            ("voice", voice_pct),
            ("ending", ending_pct),
        )
        if v is not None
    }
    if overall_pct is None:
        overall_pct = int(round(sum(aspect_scores.values()) / len(aspect_scores))) if aspect_scores else 70

    defects: dict[str, float] = {}
    for dkey in ("repetition_loop", "language_drift", "monologue_imbalance", "audio_artifacts"):
        p = decisions.yes_probability(answers.get(f"{dkey}{suffix}"))
        if p is not None:
            defects[dkey] = round(p, 3)

    flags = list(local["flags"])
    defect_keys = list(local["defect_keys"])
    hard_defect = bool(local["hard_fail"])

    defect_labels = {
        "repetition_loop": "Repetition loop",
        "language_drift": f"Language drift (expected {lang.upper()})",
        "monologue_imbalance": "One-sided monologue",
        "audio_artifacts": "Audio glitches / dead air",
    }
    for dkey, prob in defects.items():
        if prob >= DEFECT_WARN_THRESHOLD:
            label = f"{defect_labels[dkey]} ({round(prob * 100)}%)"
            if label not in flags:
                flags.append(label)
            if dkey not in defect_keys:
                defect_keys.append(dkey)
        if prob >= DEFECT_HARD_THRESHOLD:
            hard_defect = True

    if beats_pct is not None and beats_pct < 50:
        flags.append(f"Missed planned beats ({beats_pct}/100)")
        if "low_beats" not in defect_keys:
            defect_keys.append("low_beats")
    if ending_pct is not None and ending_pct <= 25:
        flags.append(f"Abrupt cutoff / unfinished ending ({ending_pct}/100)")
        if "rough_ending" not in defect_keys:
            defect_keys.append("rough_ending")
        hard_defect = True
    elif ending_pct is not None and ending_pct < 45:
        flags.append(f"Abrupt ending ({ending_pct}/100)")
        if "rough_ending" not in defect_keys:
            defect_keys.append("rough_ending")

    effective_score = int(overall_pct)
    if local["hard_fail"]:
        effective_score = min(effective_score, 40)
    elif hard_defect:
        effective_score = min(effective_score, 52)

    should_retry = hard_defect or effective_score < DECISION_RETRY_SCORE
    passed = (
        (not hard_defect)
        and effective_score >= DECISION_PASS_SCORE
        and (ending_pct is None or ending_pct >= 45)
        and not any(prob >= DEFECT_WARN_THRESHOLD for prob in defects.values())
    )
    return {
        "status": "done",
        "model": decisions.MODEL,
        "score": effective_score,
        "label": _label_for(effective_score),
        "pass": passed,
        "should_retry": should_retry,
        "scores": aspect_scores,
        "defects": defects,
        "flags": flags,
        "defect_keys": defect_keys,
        "retake_hint": _compose_retake_hint(lang, defect_keys),
        "local_metrics": local["metrics"],
        "finished": now,
    }


def evaluate_chapter_takes_batch(
    project: Mapping[str, Any],
    project_dir: Path,
    scene_index: int,
    candidates: Sequence[dict[str, Any]],
    *,
    preset_a_path: Path | None = None,
    preset_b_path: Path | None = None,
    api_key: str = "",
) -> tuple[dict[int, dict[str, Any]], tuple[str | None, float, float]]:
    """Evaluate 2+ parallel podcast chapter takes + pairwise tie-break in ONE Gemini Decision call."""
    from h3_app.jobs import check_cancelled

    scene = resolve_scene_index(dict(project), scene_index)
    sid = str(scene["scene_id"])
    lang = resolve_scene_language(dict(project), scene)
    lang_label = _lang_display(lang)
    key = decisions.key_or_none(api_key)
    now = int(time.time())

    verdicts: dict[int, dict[str, Any]] = {}
    surviving: list[tuple[dict[str, Any], dict[str, Any], str, str]] = []
    for cand in candidates:
        check_cancelled()
        t_num = int(cand["take_num"])
        tx = dict(cand.get("tx") or {}) if isinstance(cand.get("tx"), Mapping) else {}
        tx_a = str(tx.get("host_a") or "").strip()
        tx_b = str(tx.get("host_b") or "").strip()
        local = local_chapter_qc(
            cand["stem_a"],
            cand["stem_b"],
            transcript_a=tx_a,
            transcript_b=tx_b,
            expected_lang=lang,
            hit_hard_cap=bool((cand.get("meta") or {}).get("hit_hard_cap")),
            dead_air_stall=bool((cand.get("meta") or {}).get("dead_air_stall")),
        )
        unrecoverable = bool(local["hard_fail"]) and bool({"dead_air", "monologue_imbalance"} & set(local["defect_keys"]))
        if key is None or unrecoverable:
            verdicts[t_num] = _local_only_chapter_verdict(local, lang, now)
        else:
            surviving.append((cand, local, tx_a, tx_b))

    if key is None or not surviving:
        return verdicts, (None, 0.0, 0.0)
    if len(surviving) == 1:
        only_cand = surviving[0][0]
        verdicts[int(only_cand["take_num"])] = evaluate_chapter_take(
            project,
            project_dir,
            scene_index,
            stem_a=only_cand["stem_a"],
            stem_b=only_cand["stem_b"],
            transcript=only_cand.get("tx"),
            hit_hard_cap=bool((only_cand.get("meta") or {}).get("hit_hard_cap")),
            dead_air_stall=bool((only_cand.get("meta") or {}).get("dead_air_stall")),
            preset_a_path=preset_a_path,
            preset_b_path=preset_b_path,
            api_key=key,
        )
        return verdicts, (None, 0.0, 0.0)

    spk_a = (project.get("speakers") or {}).get("host_a") or {}
    spk_b = (project.get("speakers") or {}).get("host_b") or {}
    name_a = str(spk_a.get("name") or "Host A")
    name_b = str(spk_b.get("name") or "Host B")
    beats = scene.get("display_script") or []
    beat_lines = [
        f"{i}. {name_b if b.get('speaker') == 'host_b' else name_a}"
        + (f" ({b['cue']})" if b.get("cue") else "")
        + f": {b.get('text', '')}"
        for i, b in enumerate(beats, start=1)
        if str(b.get("text") or "").strip()
    ]
    cues = scene.get("haru_cues") or {}
    tweak = str(scene.get("director_tweak") or "").strip()
    brief_lines = [
        f"Evaluate {len(surviving)} candidate takes for Podcast Chapter {sid}: {scene.get('title') or sid}",
        f"Target spoken language: {lang_label} ({lang})",
        f"Host A (left channel): {name_a} — {str(spk_a.get('speaking_style') or '')[:500]}",
        f"Host B (right channel): {name_b} — {str(spk_b.get('speaking_style') or '')[:500]}",
        f"Expected opening speaker: {name_b if scene.get('first_speaker') == 'host_b' else name_a}",
    ]
    if beat_lines:
        brief_lines.append("Planned beats:\n" + "\n".join(beat_lines[:10]))
    if str(cues.get("background") or "").strip():
        brief_lines.append(f"Shared background facts: {str(cues['background'])[:900]}")
    if str(cues.get("situation_a") or "").strip():
        brief_lines.append(f"Host A brief: {str(cues['situation_a'])[:900]}")
    if str(cues.get("situation_b") or "").strip():
        brief_lines.append(f"Host B brief: {str(cues['situation_b'])[:900]}")
    if tweak:
        brief_lines.append(f"Director tweak: {tweak[:400]}")

    def _head_tail(s: str, limit: int = 900) -> str:
        if len(s) <= limit:
            return s
        half = limit // 2 - 8
        return f"{s[:half]} ... {s[-half:]}"

    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pod-dec-batch-")))
            raw_items: list[Any] = [decisions.text("\n".join(brief_lines))]
            ref_a_blocks = _reference_snippet_block(preset_a_path, f"Reference voice for Host A ({name_a}):", tmp_dir, "ref_a")
            ref_b_blocks = _reference_snippet_block(preset_b_path, f"Reference voice for Host B ({name_b}):", tmp_dir, "ref_b")
            has_refs = bool(ref_a_blocks or ref_b_blocks)
            raw_items.extend(ref_a_blocks)
            raw_items.extend(ref_b_blocks)

            questions: dict[str, dict[str, Any]] = {}
            choice_opts: dict[str, str] = {}
            for cand, _local, tx_a, tx_b in surviving:
                t_num = int(cand["take_num"])
                sfx = f"_{t_num}"
                stereo = _mix_preview_stereo(cand["stem_a"], cand["stem_b"])
                dur_s = float(len(stereo)) / float(SAMPLE_RATE_NATIVE) if len(stereo) else 1.0
                chapter_audio = _write_compact_audio(stereo, SAMPLE_RATE_NATIVE, tmp_dir, f"{sid}_t{t_num}")
                tx_note = (
                    f"\nCaptured transcript (Take {t_num}): {name_a}: {_head_tail(tx_a)} | {name_b}: {_head_tail(tx_b)}"
                    if (tx_a or tx_b)
                    else ""
                )
                raw_items.append(
                    decisions.text(
                        f"Take {t_num} stereo audio ({name_a} slightly left, {name_b} slightly right):{tx_note}"
                    )
                )
                raw_items.append(decisions.media_spec(chapter_audio, duration_s=dur_s))
                voice_q = (
                    f"In Take {t_num}, how clear, natural, distinct, and faithful to the attached host reference voices are the two speakers?"
                    if has_refs
                    else f"In Take {t_num}, how clear, natural, distinct, and free of distortion or codec glitches are the two hosts' voices?"
                )
                questions[f"beat_coverage{sfx}"] = decisions.score(
                    f"In Take {t_num}, how faithfully do the two hosts cover the planned chapter beats, concrete facts, and director tweak?",
                    CHAPTER_BEATS_LEVELS,
                )
                questions[f"natural_flow{sfx}"] = decisions.score(
                    f"In Take {t_num}, how natural, balanced, and engaging is the two-host conversational flow, chemistry, and turn-taking?",
                    CHAPTER_FLOW_LEVELS,
                )
                questions[f"voice_fidelity{sfx}"] = decisions.score(voice_q, CHAPTER_VOICE_LEVELS)
                questions[f"ending_clean{sfx}"] = decisions.score(
                    f"Does Take {t_num} end cleanly on a complete closing thought and natural pause?",
                    CHAPTER_ENDING_LEVELS,
                )
                questions[f"overall{sfx}"] = decisions.score(
                    f"Rate the overall broadcast quality of Take {t_num}.",
                    CHAPTER_OVERALL_LEVELS,
                )
                questions[f"repetition_loop{sfx}"] = decisions.yes_no(
                    f"In Take {t_num}, does either host get stuck in a repetition loop?",
                    yes="Clear repetitive loop or stalled echo spiral.",
                    no="Normal natural progression without looping.",
                )
                questions[f"language_drift{sfx}"] = decisions.yes_no(
                    f"In Take {t_num}, does either host switch away from {lang_label} into a different language?",
                    yes="Switches sentences or phrases into the wrong language.",
                    no=f"Stays naturally in {lang_label} throughout.",
                )
                questions[f"monologue_imbalance{sfx}"] = decisions.yes_no(
                    f"In Take {t_num}, does one host dominate almost the entire chapter in a monologue?",
                    yes="Severely one-sided monologue or one silent host.",
                    no="Healthy two-way exchange where both hosts contribute meaningfully.",
                )
                questions[f"audio_artifacts{sfx}"] = decisions.yes_no(
                    f"In Take {t_num}, are there severe audio defects (garbled speech, loud static, harsh clipping, or dead air)?",
                    yes="Severe audio artifacts, garbling, or dead air.",
                    no="Clean, intelligible studio speech throughout.",
                )
                choice_opts[f"take_{t_num}"] = f"Take {t_num} is the strongest, cleanest, best-paced chapter performance."
            choice_opts["tie"] = "Top candidate takes are roughly equal."
            questions["winner"] = decisions.choice(
                f"Across the candidate takes for chapter {sid}, which take is best overall?",
                choice_opts,
            )

            blocks = decisions.prepare_input_blocks(
                raw_items, key=key, stack=stack, question_count=len(questions),
            )
            answers = decisions.decide(questions, blocks, key=key, timeout=150)

        for cand, local, _tx_a, _tx_b in surviving:
            t_num = int(cand["take_num"])
            verdicts[t_num] = _verdict_from_chapter_answers(
                answers, suffix=f"_{t_num}", local=local, lang=lang, now=now,
            )
        picked, _prob, margin, conf = decisions.choice_result(answers.get("winner"))
        return verdicts, (picked, margin, conf)
    except Exception as exc:
        print(f"[podcast:decision] Batched chapter {sid} Decision review skipped ({exc})", flush=True)
        for cand, local, _tx_a, _tx_b in surviving:
            verdicts[int(cand["take_num"])] = _local_only_chapter_verdict(local, lang, now, error_msg=str(exc))
        return verdicts, (None, 0.0, 0.0)


def score_chapter_takes(
    project: Mapping[str, Any],
    project_dir: Path,
    scene_index: int,
    candidates: Sequence[dict[str, Any]],
    *,
    preset_a_path: Path | None = None,
    preset_b_path: Path | None = None,
    api_key: str = "",
    max_parallel: int = 3,
) -> list[dict[str, Any]]:
    """Score multiple parallel chapter takes in ONE batched Gemini Decision call + inline tie-breaker."""
    from h3_app.jobs import check_cancelled

    if not candidates:
        return []

    # Default path: evaluate all candidate takes + pairwise tie-break in a single shared-input Decision request.
    if len(candidates) >= 2 and evaluate_chapter_take is _DEFAULT_EVALUATE_CHAPTER_TAKE:
        verdicts_by_num, (picked_winner, win_margin, win_conf) = evaluate_chapter_takes_batch(
            project,
            project_dir,
            scene_index,
            candidates,
            preset_a_path=preset_a_path,
            preset_b_path=preset_b_path,
            api_key=api_key,
        )
        for cand in candidates:
            cand["decision"] = verdicts_by_num.get(int(cand["take_num"]))
        ranked = sorted(
            candidates,
            key=lambda c: (
                bool((c.get("decision") or {}).get("pass", False)),
                int((c.get("decision") or {}).get("score") or 0),
                -int(c["take_num"]),
            ),
            reverse=True,
        )
        if (
            len(ranked) >= 2
            and picked_winner
            and picked_winner.startswith("take_")
            and (win_margin >= 0.12 or win_conf >= 0.65)
            and isinstance(ranked[0].get("decision"), dict)
            and isinstance(ranked[1].get("decision"), dict)
            and bool(ranked[0]["decision"].get("pass")) == bool(ranked[1]["decision"].get("pass"))
            and abs(int(ranked[0]["decision"].get("score") or 0) - int(ranked[1]["decision"].get("score") or 0)) <= 6
        ):
            if picked_winner == f"take_{int(ranked[1]['take_num'])}":
                ranked[0], ranked[1] = ranked[1], ranked[0]
        return ranked

    def _score_one(cand: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        check_cancelled()
        verdict = evaluate_chapter_take(
            project,
            project_dir,
            scene_index,
            stem_a=cand["stem_a"],
            stem_b=cand["stem_b"],
            transcript=cand["tx"],
            hit_hard_cap=bool(cand["meta"].get("hit_hard_cap")),
            dead_air_stall=bool(cand["meta"].get("dead_air_stall")),
            preset_a_path=preset_a_path,
            preset_b_path=preset_b_path,
            api_key=api_key,
        )
        return int(cand["take_num"]), verdict

    tier = decisions.load_decision_settings().tier
    workers = 1 if tier == decisions.TIER_FREE else max(1, min(len(candidates), int(max_parallel)))
    verdicts_by_num = {}
    if workers <= 1:
        for cand in candidates:
            t_num, verdict = _score_one(cand)
            verdicts_by_num[t_num] = verdict
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="haru-qc") as qc_pool:
            qc_futs = {
                qc_pool.submit(contextvars.copy_context().run, _score_one, cand): int(cand["take_num"])
                for cand in candidates
            }
            for qc_fut in as_completed(qc_futs):
                t_num, verdict = qc_fut.result()
                verdicts_by_num[t_num] = verdict

    for cand in candidates:
        cand["decision"] = verdicts_by_num.get(int(cand["take_num"]))

    ranked = sorted(
        candidates,
        key=lambda c: (
            bool((c.get("decision") or {}).get("pass", False)),
            int((c.get("decision") or {}).get("score") or 0),
            -int(c["take_num"]),
        ),
        reverse=True,
    )

    resolved_key = decisions.key_or_none(api_key)
    if (
        len(ranked) >= 2
        and resolved_key is not None
        and isinstance(ranked[0].get("decision"), dict)
        and isinstance(ranked[1].get("decision"), dict)
        and bool(ranked[0]["decision"].get("pass")) == bool(ranked[1]["decision"].get("pass"))
        and abs(int(ranked[0]["decision"].get("score") or 0) - int(ranked[1]["decision"].get("score") or 0)) <= 6
    ):
        try:
            scene = resolve_scene_index(project, scene_index)
            sid = str(scene.get("scene_id") or f"sc_{scene_index + 1:02d}")
            with ExitStack() as stack:
                tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pod-dec-tie-")))
                aud_a = _write_compact_audio(_mix_preview_stereo(ranked[0]["stem_a"], ranked[0]["stem_b"]), SAMPLE_RATE_NATIVE, tmp_dir, f"{sid}_a")
                aud_b = _write_compact_audio(_mix_preview_stereo(ranked[1]["stem_a"], ranked[1]["stem_b"]), SAMPLE_RATE_NATIVE, tmp_dir, f"{sid}_b")
                raw_items = [
                    decisions.text(f"Compare two parallel takes for podcast chapter {sid}. Pick the cleaner, better-acted, better-paced conversation."),
                    decisions.text("Take A:"),
                    decisions.media_spec(aud_a),
                    decisions.text("Take B:"),
                    decisions.media_spec(aud_b),
                ]
                blocks = decisions.prepare_input_blocks(raw_items, key=resolved_key, stack=stack)
                ans = decisions.decide(
                    {
                        "winner": decisions.choice(
                            "Which take is better overall?",
                            {"take_a": "Take A is stronger.", "take_b": "Take B is stronger.", "tie": "Equal quality."},
                        )
                    },
                    blocks,
                    key=resolved_key,
                    timeout=60,
                )
            picked, _prob, margin, conf = decisions.choice_result(ans.get("winner"))
            if picked == "take_b" and (margin >= 0.12 or conf >= 0.65):
                ranked[0], ranked[1] = ranked[1], ranked[0]
        except Exception:
            pass
    return ranked


# ---------------------------------------------------------------------------
# Gate 4: Step 4 Track 3 SFX Cue Placement Filter & Audio Take Picker
# ---------------------------------------------------------------------------

def filter_sfx_cues(
    project: Mapping[str, Any],
    by_scene: Mapping[str, list[dict[str, Any]]],
    *,
    compact_transcript: str = "",
    profile: str | None = None,
    level: str | None = None,
    api_key: str = "",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None]:
    """Filter LLM-proposed Track 3 SFX cues in one Gemini Decision batch using content-adaptive style & level rules."""
    key = decisions.key_or_none(api_key)
    all_items: list[tuple[str, dict[str, Any]]] = [
        (sid, cue) for sid, cues in by_scene.items() for cue in (cues or [])
    ]
    if key is None or not all_items:
        return {sid: list(cues) for sid, cues in by_scene.items()}, None

    resolved = sfx_policy.resolve_sfx_settings(project, profile_override=profile, level_override=level)
    prof_spec = sfx_policy.SFX_PROFILE_SPECS[resolved["profile"]]
    lvl_spec = sfx_policy.SFX_LEVEL_SPECS[resolved["level"]]
    min_fit = float(resolved.get("decision_min_fit") or SFX_CUE_MIN_FIT)
    rubric = prof_spec["decision_rubric"]

    questions: dict[str, dict[str, Any]] = {}
    cue_lines: list[str] = []
    for sid, cue in all_items:
        cid = str(cue.get("cue_id") or "")
        qkey = f"fit_{sid}_{cid}"
        role = str(cue.get("role") or "accent")
        anchor = str(cue.get("anchor_word_id") or "")
        offset_ms = int(cue.get("offset_ms") or 0)
        prompt = str(cue.get("prompt") or "")
        reason = str(cue.get("reason") or "")
        motif = str(cue.get("motif_id") or "")
        motif_note = f" motif={motif}" if motif else ""
        cue_lines.append(
            f"- {sid}/{cid} [{role}{motif_note} @ {anchor} {offset_ms:+d}ms, {cue.get('duration_s', 2.0)}s, {cue.get('gain_db', -10.5)} dB]: {prompt}"
            + (f" (reason: {reason})" if reason else "")
        )
        questions[qkey] = decisions.yes_no(
            f"For this {prof_spec['label']} podcast at {lvl_spec['label']} SFX density, should cue {sid}/{cid} "
            f"({role}: '{prompt[:160]}') be kept at {anchor} ({offset_ms:+d}ms)? "
            f"{rubric}",
            yes=f"Fits the {prof_spec['short_label']} show style and {lvl_spec['short_label']} SFX level cleanly without muddying dialogue.",
            no="Off-tone for this show style, distracting clutter/foley (desk taps/laugh tracks/vocals), or awkward placement.",
        )

    context = (
        f"Episode: {project.get('title') or 'Untitled Podcast'}\n"
        f"Resolved Style Profile: {prof_spec['label']} (Audience: {prof_spec['audience']})\n"
        f"SFX Density Level: {lvl_spec['label']} ({lvl_spec['description']})\n"
        f"Sonic Palette: {prof_spec['instrument_palette']}\n\n"
        + (f"Transcript:\n{compact_transcript[:5000]}\n\n" if compact_transcript else "")
        + "Proposed SFX cues:\n"
        + "\n".join(cue_lines)
    )

    try:
        answers = decisions.decide(questions, decisions.text(context), key=key, timeout=60)
    except Exception as exc:
        print(f"[podcast:decision] SFX cue filter skipped ({exc})", flush=True)
        return {sid: list(cues) for sid, cues in by_scene.items()}, None

    filtered: dict[str, list[dict[str, Any]]] = {}
    kept_n = 0
    dropped_n = 0
    for sid, cues in by_scene.items():
        kept_scene: list[dict[str, Any]] = []
        for cue in cues or []:
            cid = str(cue.get("cue_id") or "")
            prob = decisions.yes_probability(answers.get(f"fit_{sid}_{cid}"))
            if prob is not None and prob < min_fit:
                dropped_n += 1
                continue
            updated = dict(cue)
            if prob is not None:
                updated["decision_fit"] = int(round(prob * 100))
            kept_scene.append(updated)
            kept_n += 1
        filtered[sid] = kept_scene

    return filtered, {
        "model": decisions.MODEL,
        "profile": resolved["profile"],
        "level": resolved["level"],
        "min_fit": min_fit,
        "kept": kept_n,
        "dropped": dropped_n,
    }


def pick_best_sfx_take(
    takes: Sequence[Any],
    *,
    prompt: str,
    role: str = "",
    profile: str = "",
    api_key: str = "",
) -> tuple[Any, dict[str, Any] | None]:
    """Select the cleanest, speech-free Stable Audio SFX take via Gemini Decision."""
    r_spec = sfx_policy.role_spec(role)
    if r_spec["is_bed"]:
        role_note = "Must be a smooth, steady, loopable music/atmosphere bed without sudden harsh spikes and ZERO speech or vocals."
    elif role == "comic_sting":
        role_note = "Must be a crisp, punchy, well-timed comedic sound accent with clean decay and ZERO speech or vocals."
    elif role == "story_foley":
        role_note = "Must be a vivid, clean, non-harsh illustrative sound effect fitting the story moment with ZERO speech or vocals."
    else:
        role_note = "Must be clean, musical, dry studio audio with smooth decay and ZERO speech or vocals."
    prof_label = (
        sfx_policy.SFX_PROFILE_SPECS[profile]["label"]
        if profile in sfx_policy.SFX_PROFILE_SPECS
        else ""
    )
    ctx_lines = ["Podcast Track 3 SFX audition (Stable Audio 3 Medium)."]
    if prof_label:
        ctx_lines.append(f"Show style: {prof_label}")
    if role:
        ctx_lines.append(f"Cue role: {role}")
    return decision_qc.pick_best_sfx_take(
        takes,
        prompt=prompt,
        context="\n".join(ctx_lines),
        role_note=role_note,
        api_key=api_key,
    )


def confirm_live_loop(
    utterances: Sequence[tuple[str, str]],
    *,
    topic: str = "",
    api_key: str = "",
) -> bool | None:
    """Confirm via Gemini Decision whether recent Live Studio turns are genuinely stuck in a loop.

    Returns ``True`` (stuck loop -> nudge), ``False`` (normal progression -> do NOT interrupt),
    or ``None`` when Decision is unavailable or unreachable.
    """
    key = decisions.key_or_none(api_key)
    if key is None or len(utterances) < 3:
        return None
    recent = list(utterances)[-8:]
    transcript = "\n".join(f"{who}: {txt}" for who, txt in recent)
    context = (
        (f"Live podcast topic: {topic[:300]}\n\n" if topic else "")
        + "Most recent live dialogue turns (chronological):\n"
        + transcript
    )
    questions = {
        "is_loop": decisions.yes_no(
            "Are the two live podcast hosts genuinely stuck in a repetitive loop—repeating the same "
            "point, phrase, or hollow agreement without adding new ideas—such that an automatic "
            "fresh-angle nudge is needed? Answer NO if they are naturally developing the topic, "
            "telling a story, or merely reusing normal topic keywords.",
            yes="Genuinely stuck repeating the same phrase or circular agreement with no forward motion.",
            no="Normal conversation progression, storytelling, or healthy back-and-forth.",
        )
    }
    try:
        answers = decisions.decide(questions, decisions.text(context), key=key, timeout=15)
        prob = decisions.yes_probability(answers.get("is_loop"))
        if prob is None:
            return None
        return prob >= 0.65
    except Exception:
        return None


def evaluate_live_health(
    utterances: Sequence[tuple[str, str]],
    *,
    topic: str = "",
    stem_a: np.ndarray | None = None,
    stem_b: np.ndarray | None = None,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Assess live studio dialogue health (looping, off-topic drift, flat energy, dead air)."""
    key = decisions.key_or_none(api_key)
    dead_air = False
    for stem in (stem_a, stem_b):
        if stem is not None and isinstance(stem, np.ndarray) and stem.size > 0:
            rms = float(np.sqrt(np.mean(np.square(stem.astype(np.float32)))))
            if rms < VOICE_RMS_THRESHOLD * 0.5:
                dead_air = True
    if key is None or len(utterances) < 3:
        if dead_air:
            return {"is_loop": False, "off_topic": False, "flat_energy": False, "dead_air": True, "nudge_needed": True}
        return None
    recent = list(utterances)[-8:]
    transcript = "\n".join(f"{who}: {txt}" for who, txt in recent)
    context = (
        (f"Live podcast topic: {topic[:300]}\n\n" if topic else "")
        + "Recent live dialogue turns (chronological):\n"
        + transcript
    )
    questions = {
        "is_loop": decisions.yes_no(
            "Are the two hosts stuck in a repetitive loop without advancing ideas?",
            yes="Repetitive loop or empty circular agreement.",
            no="Normal conversation or healthy progression.",
        ),
        "off_topic": decisions.yes_no(
            "Have the hosts drifted completely off-topic away from the podcast subject?",
            yes="Unrelated tangent far from the episode topic.",
            no="On topic or natural contextual digression.",
        ),
        "flat_energy": decisions.yes_no(
            "Is the conversation losing momentum with dry, passive, or stalled back-and-forth?",
            yes="Stalled or low-energy exchange needing a gentle prompt.",
            no="Engaged, lively conversation.",
        ),
    }
    try:
        answers = decisions.decide(questions, decisions.text(context), key=key, timeout=15)
        loop_p = decisions.yes_probability(answers.get("is_loop"))
        off_p = decisions.yes_probability(answers.get("off_topic"))
        flat_p = decisions.yes_probability(answers.get("flat_energy"))
        is_loop = loop_p is not None and loop_p >= 0.65
        off_topic = off_p is not None and off_p >= 0.65
        flat_energy = flat_p is not None and flat_p >= 0.65
        return {
            "is_loop": is_loop,
            "off_topic": off_topic,
            "flat_energy": flat_energy,
            "dead_air": dead_air,
            "loop_prob": round(loop_p, 3) if loop_p is not None else None,
            "off_topic_prob": round(off_p, 3) if off_p is not None else None,
            "flat_energy_prob": round(flat_p, 3) if flat_p is not None else None,
            "nudge_needed": bool(is_loop or off_topic or dead_air),
        }
    except Exception:
        return None
