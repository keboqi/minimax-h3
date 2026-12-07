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

import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from h3_app.audio import pcm
from h3_app.errors import H3Error
from h3_app.llm import decisions
from h3_app.media_tools import run_media_process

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

VOICE_MATCH_LEVELS = (
    "Wrong voice: mismatches requested gender, age, register, or sounds completely off-brief.",
    "Weak match: barely resembles the requested vocal timbre, energy, or studio character.",
    "Partial match: right gender and rough register, but tone or pacing drifts from the brief.",
    "Good match: clearly matches the requested pitch, warmth, rhythm, and studio presence.",
    "Spot-on match: nails gender, age, timbre, articulation, and baseline temperament.",
)

VOICE_SPEECH_LEVELS = (
    "Unusable audio: garbled words, cut-off speech, heavy noise, background music, or silence.",
    "Weak speech: noticeable mispronunciations, robotic artifacts, or distracting static.",
    "Acceptable speech: intelligible overall, with minor unnatural cadence or slight artifacts.",
    "Good speech: clear, natural, dry studio pronunciation across the preview text.",
    "Studio-grade speech: crisp, effortless, clean dry vocal delivery with zero artifacts.",
)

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

SFX_MATCH_LEVELS = (
    "Unusable SFX: contains unwanted speech/vocals, harsh noise, or ignores the prompt completely.",
    "Weak SFX: barely fits the requested timbre/mood or ends abruptly with clicks.",
    "Acceptable SFX: recognizable sound matching the prompt, with minor roughness.",
    "Good SFX: clean, tasteful studio timbre with smooth envelope fitting the prompt.",
    "Broadcast-ready SFX: polished, musical, cleanly decayed studio cue matching the prompt.",
)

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
            f"{action} uses Gemini Decision (gemini-decision-1): configure GEMINI_API_KEY "
            "on the server or enter a Gemini API key in System / AI Planner settings."
        )
    return key


def _score_pct(answer: Mapping[str, Any] | None) -> int | None:
    frac = decisions.score_fraction(answer)
    return int(round(frac * 100)) if frac is not None else None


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
    """Write audio compactly (96k/128k MP3 via ffmpeg if available, else 16 kHz PCM16 WAV) for inline Decision upload."""
    arr = np.asarray(samples, dtype=np.float32)
    wav_path = target_dir / f"{stem}.wav"
    if shutil.which("ffmpeg"):
        pcm.write_wav(arr, sample_rate, wav_path)
        mp3_path = target_dir / f"{stem}.mp3"
        bitrate = "128k" if arr.ndim == 2 else "96k"
        proc = run_media_process(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(wav_path),
                "-c:a", "libmp3lame", "-b:a", bitrate,
                "-f", "mp3", str(mp3_path),
            ],
            partial_outputs=(mp3_path,),
        )
        if proc.returncode == 0 and mp3_path.is_file() and mp3_path.stat().st_size > 0:
            wav_path.unlink(missing_ok=True)
            return mp3_path
        mp3_path.unlink(missing_ok=True)

    # Fallback without ffmpeg: downsample to 16 kHz PCM16 WAV (~1.9 MB/min mono, ~3.8 MB/min stereo).
    target_sr = 16000
    if sample_rate != target_sr:
        if arr.ndim == 2:
            left = pcm.resample_audio(arr[:, 0], sample_rate, target_sr)
            right = pcm.resample_audio(arr[:, 1], sample_rate, target_sr)
            m = min(len(left), len(right))
            arr = np.stack([left[:m], right[:m]], axis=1).astype(np.float32)
        else:
            arr = pcm.resample_audio(arr, sample_rate, target_sr)
    return pcm.write_wav(arr, target_sr, wav_path)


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
        return [decisions.text(label), decisions.media(encoded)]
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
        questions[f"haru_ready_{sid}"] = decisions.yes_no(
            f"In chapter {sid}, are situation_a and situation_b written in {lang_label} with concrete shared facts "
            f"and proper {pos.lower()} chapter continuity ({continuity_clause})?",
            yes="Exact target language, grounded concrete facts, and proper chapter continuity.",
            no="Wrong language, vague filler without facts, or awkward show re-introduction mid-episode.",
        )

    answers = decisions.decide(questions, decisions.text("\n".join(context_lines)), key=key, timeout=90)
    now = int(time.time())
    chapters_out: dict[str, dict[str, Any]] = {}
    flagged: list[str] = []

    for idx, sc in enumerate(scenes):
        sid = str(sc.get("scene_id") or f"sc_{idx + 1:02d}")
        beats_pct = _score_pct(answers.get(f"beats_{sid}"))
        contrast_p = decisions.yes_probability(answers.get(f"contrast_{sid}"))
        ready_p = decisions.yes_probability(answers.get(f"haru_ready_{sid}"))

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
        if ready_p is not None and ready_p < 0.55:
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
    valid = [c for c in candidates if getattr(c, "audio_path", None) is not None and Path(c.audio_path).is_file()]
    if not valid:
        raise H3Error("Voice Design returned no valid audio candidate.")
    if len(valid) == 1:
        return valid[0], None

    key = decisions.key_or_none(api_key)
    if key is None:
        return valid[0], None

    try:
        with tempfile.TemporaryDirectory(prefix="pod-dec-vd-") as tmp:
            tmp_dir = Path(tmp)
            blocks: list[dict[str, Any]] = [
                decisions.text(
                    "Podcast Voice Design audition: evaluate synthetic voice candidates for a podcast host.\n"
                    f"Target voice description: {description[:800]}\n"
                    f"Preview text spoken: {preview_text[:500]}\n"
                    + (f"Target language: {language}\n" if language and language.lower() != "auto" else "")
                )
            ]
            questions: dict[str, dict[str, Any]] = {}
            choice_opts: dict[str, str] = {}
            for i, cand in enumerate(valid, start=1):
                clip = load_mono_24k(cand.audio_path)
                encoded = _write_compact_audio(clip, SAMPLE_RATE_NATIVE, tmp_dir, f"cand_{i}")
                blocks.append(decisions.text(f"Candidate {i} audio:"))
                blocks.append(decisions.media(encoded))
                questions[f"match_{i}"] = decisions.score(
                    f"How faithfully does Candidate {i} match the target voice description (gender, age, pitch, timbre, energy)?",
                    VOICE_MATCH_LEVELS,
                )
                questions[f"speech_{i}"] = decisions.score(
                    f"How clean, natural, and artifact-free is Candidate {i}'s spoken delivery of the preview text?",
                    VOICE_SPEECH_LEVELS,
                )
                questions[f"clean_{i}"] = decisions.yes_no(
                    f"Is Candidate {i} clean dry studio speech in the target language with no background noise, music, garbling, or cutoff?",
                    yes="Clean dry studio speech matching language and text.",
                    no="Noisy, clipped, garbled, wrong language, or contains music/cutoff.",
                )
                choice_opts[f"candidate_{i}"] = f"Candidate {i} is the cleanest and best match for the podcast host."

            questions["best"] = decisions.choice(
                "Which candidate is the overall best studio voice reference for this podcast host?",
                choice_opts,
            )

            answers = decisions.decide(questions, blocks, key=key, timeout=90)
            best_choice = (answers.get("best") or {}).get("choice")

            scored: list[tuple[float, int, dict[str, Any]]] = []
            for idx, cand in enumerate(valid):
                i = idx + 1
                m_pct = _score_pct(answers.get(f"match_{i}"))
                s_pct = _score_pct(answers.get(f"speech_{i}"))
                clean_p = decisions.yes_probability(answers.get(f"clean_{i}"))
                m_val = float(m_pct) if m_pct is not None else 50.0
                s_val = float(s_pct) if s_pct is not None else 50.0
                c_val = float(clean_p * 100.0) if clean_p is not None else 50.0
                bonus = 6.0 if best_choice == f"candidate_{i}" else 0.0
                total = 0.40 * m_val + 0.40 * s_val + 0.20 * c_val + bonus
                meta = {
                    "candidate_index": i,
                    "score": int(round(min(100.0, total))),
                    "match": m_pct,
                    "speech": s_pct,
                    "clean": round(clean_p * 100) if clean_p is not None else None,
                    "chosen_best": best_choice == f"candidate_{i}",
                }
                scored.append((total, idx, meta))

            scored.sort(key=lambda item: item[0], reverse=True)
            _, win_idx, win_meta = scored[0]
            return valid[win_idx], {
                "model": decisions.MODEL,
                "candidates_evaluated": len(valid),
                "winner": win_meta,
                "all": [m for _, _, m in scored],
            }
    except Exception as exc:
        print(f"[podcast:decision] Voice Design candidate picker skipped ({exc})", flush=True)
        return valid[0], None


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
    if key is None:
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
        with tempfile.TemporaryDirectory(prefix="pod-dec-ch-") as tmp:
            tmp_dir = Path(tmp)
            stereo = _mix_preview_stereo(stem_a, stem_b)
            chapter_audio = _write_compact_audio(stereo, SAMPLE_RATE_NATIVE, tmp_dir, f"{sid}_stereo")

            blocks: list[dict[str, Any]] = [decisions.text("\n".join(brief_lines))]
            has_refs = False
            ref_a_blocks = _reference_snippet_block(preset_a_path, f"Reference voice for Host A ({name_a}):", tmp_dir, "ref_a")
            ref_b_blocks = _reference_snippet_block(preset_b_path, f"Reference voice for Host B ({name_b}):", tmp_dir, "ref_b")
            if ref_a_blocks or ref_b_blocks:
                has_refs = True
                blocks.extend(ref_a_blocks)
                blocks.extend(ref_b_blocks)
            blocks.append(
                decisions.text(
                    f"Generated podcast chapter stereo audio ({name_a} slightly left, {name_b} slightly right):"
                )
            )
            blocks.append(decisions.media(chapter_audio))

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
    valid = [t for t in takes if getattr(t, "audio_path", None) is not None and Path(t.audio_path).is_file()]
    if not valid:
        raise H3Error("SFX generation returned no valid audio file.")
    if len(valid) == 1:
        return valid[0], None

    key = decisions.key_or_none(api_key)
    if key is None:
        return valid[0], None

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

    try:
        with tempfile.TemporaryDirectory(prefix="pod-dec-sfx-") as tmp:
            tmp_dir = Path(tmp)
            blocks: list[dict[str, Any]] = [
                decisions.text(
                    "Podcast Track 3 SFX audition (Stable Audio 3 Medium).\n"
                    + (f"Show style: {prof_label}\n" if prof_label else "")
                    + (f"Cue role: {role}\n" if role else "")
                    + f"Target SFX prompt: {prompt[:600]}\n"
                    + role_note
                )
            ]
            questions: dict[str, dict[str, Any]] = {}
            choice_opts: dict[str, str] = {}
            for i, take in enumerate(valid, start=1):
                clip = load_mono_24k(take.audio_path)
                encoded = _write_compact_audio(clip, SAMPLE_RATE_NATIVE, tmp_dir, f"sfx_{i}")
                blocks.append(decisions.text(f"SFX Variation {i}:"))
                blocks.append(decisions.media(encoded))
                questions[f"match_{i}"] = decisions.score(
                    f"How cleanly and accurately does SFX Variation {i} match the target podcast SFX prompt?",
                    SFX_MATCH_LEVELS,
                )
                questions[f"no_vocals_{i}"] = decisions.yes_no(
                    f"Is SFX Variation {i} completely free of unwanted speech, singing/vocals, harsh noise, or abrupt clipping?",
                    yes="Clean instrumental/tonal SFX with zero speech, vocals, or harsh artifacts.",
                    no="Contains unwanted speech, vocalization, static, or harsh clipping.",
                )
                choice_opts[f"var_{i}"] = f"SFX Variation {i} is cleaner and better suited for a podcast mix."

            questions["best"] = decisions.choice(
                "Which SFX variation is cleanest and best suited for a broadcast podcast?",
                choice_opts,
            )

            answers = decisions.decide(questions, blocks, key=key, timeout=60)
            best_choice = (answers.get("best") or {}).get("choice")

            scored: list[tuple[float, int, dict[str, Any]]] = []
            for idx, _take in enumerate(valid):
                i = idx + 1
                m_pct = _score_pct(answers.get(f"match_{i}"))
                clean_p = decisions.yes_probability(answers.get(f"no_vocals_{i}"))
                m_val = float(m_pct) if m_pct is not None else 50.0
                c_val = float(clean_p * 100.0) if clean_p is not None else 50.0
                # Strongly penalize unwanted speech/vocals in Track 3 SFX.
                vocal_penalty = -35.0 if (clean_p is not None and clean_p < 0.5) else 0.0
                bonus = 6.0 if best_choice == f"var_{i}" else 0.0
                total = 0.55 * m_val + 0.45 * c_val + bonus + vocal_penalty
                scored.append((
                    total,
                    idx,
                    {
                        "variation": i,
                        "score": int(round(clamp(total, 0.0, 100.0))),
                        "match": m_pct,
                        "clean": round(clean_p * 100) if clean_p is not None else None,
                    },
                ))

            scored.sort(key=lambda item: item[0], reverse=True)
            _, win_idx, win_meta = scored[0]
            return valid[win_idx], {
                "model": decisions.MODEL,
                "variations_evaluated": len(valid),
                "winner": win_meta,
            }
    except Exception as exc:
        print(f"[podcast:decision] SFX take picker skipped ({exc})", flush=True)
        return valid[0], None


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
