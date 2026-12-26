"""Shared Gemini Decision audio quality-control helpers for Audio Studio, Sound Stage, Podcast & Music.

All functions in this module are gracefully optional: when ``H3_DECISION=0`` or no Gemini API
key is active, pickers return the first valid candidate and audit helpers return ``None``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import contextvars
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from h3_app.audio import pcm
from h3_app.errors import H3Error
from h3_app.llm import decisions
from h3_app.media_tools import run_media_process

COMPACT_THRESHOLD_BYTES = 150 * 1024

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
    "Acceptable speech: intelligible, with mild unnatural cadence or subtle acoustic roughness.",
    "Natural studio speech: clear pronunciation, steady rhythm, and expressive delivery.",
    "Crisp broadcast speech: indistinguishable from a studio recording of the target script.",
)

SFX_MATCH_LEVELS = (
    "Wrong or silent: does not match the prompt or contains broken harsh noise.",
    "Weak match: faint resemblance with distracting hiss, clicks, or abrupt unnatural cuts.",
    "Passable SFX: conveys the general idea, but textures feel thin or slightly artificial.",
    "Good SFX: clear, clean, believable audio cue fitting the requested prompt and role.",
    "Studio SFX: vivid, dynamic, natural sound texture with clean attack and decay.",
)

BGM_MOOD_LEVELS = (
    "Clashes strongly: wrong genre, mood, or energy for the brief.",
    "Weak fit: only loosely related to the requested style or pacing.",
    "Acceptable fit: generally fits the brief though instrumentation feels generic.",
    "Good fit: captures the intended genre, warmth, tempo, and underscore feel.",
    "Ideal fit: tailored instrumentation, mood, and mix supporting spoken voice cleanly.",
)

BGM_MIX_LEVELS = (
    "Broken audio: heavy clipping, severe distortion, or unmusical noise.",
    "Rough mix: muddy low-end, harsh highs, or distracting sudden volume jumps.",
    "Passable mix: usable bed with minor balance or loop seam rough spots.",
    "Clean mix: balanced frequencies, steady dynamics, and smooth phrasing.",
    "Studio mix: polished mastering ready to sit cleanly underneath voice.",
)

TTS_FIDELITY_LEVELS = (
    "Garbled or wrong words: skipped, repeated, or unintelligible phrasing.",
    "Noticeable text errors: multiple slurred or misread words.",
    "Acceptable delivery: mostly accurate words with minor phrasing stumbles.",
    "Accurate delivery: crisp, intelligible reading matching the script closely.",
    "Flawless delivery: every word articulated naturally and clearly on cue.",
)

TTS_EXPRESSION_LEVELS = (
    "Flat or contradictory: wrong emotion, robotic cadence, or bizarre pauses.",
    "Stiff delivery: barely reflects direction cues or natural human phrasing.",
    "Adequate delivery: conveys baseline intent but lacks subtle nuance.",
    "Expressive delivery: believable acting and natural pacing matching the direction.",
    "Compelling performance: natural breath, emotion, emphasis, and rhythm.",
)


IDENTITY_LEVELS = (
    "Clearly different speakers.", "Frequent changes in vocal identity.",
    "Recognizable but with obvious drift.", "Consistent identity with slight drift.",
    "One unmistakably consistent speaker, even when delivery changes.",
)
TRANSCRIPTION_LEVELS = (
    "Wrong or mostly missing words.", "Many omissions, substitutions or invented words.",
    "Several errors change the meaning.", "Only a minor discrepancy.",
    "All words, names and numbers spoken accurately in order, without repetitions or additions.",
)
TIMING_LEVELS = (
    "Event missing or cut off.", "Bad onset, long dead air or abrupt cutoff.",
    "Usable but awkwardly timed.", "Good onset and mostly natural decay.",
    "Precise onset, event pacing and complete decay for the requested cue.",
)
LOOP_LEVELS = (
    "Severe break or click.", "Obvious rhythmic, tonal or level discontinuity.",
    "Noticeable seam.", "Minor change but smooth enough to repeat.",
    "Continuous beat, harmony, ambience and level with no audible seam.",
)


def _delivery_questions(questions, index, label, *, reference, script):
    target = "match the supplied reference speaker and remain consistent" if reference else "remain consistent throughout"
    questions[f"identity_{index}"] = decisions.score(
        f"Does the speaker in {label} {target}? Judge timbre, accent and vocal identity independently of emotion.",
        IDENTITY_LEVELS)
    if script:
        questions[f"transcription_{index}"] = decisions.score(
            f"Transcribe {label} by ear and compare word for word to the requested spoken text. "
            "Ignore punctuation and unspoken stage directions. Check names, numbers, omissions and extra words.",
            TRANSCRIPTION_LEVELS)


def _weighted(metrics, bonus, penalty=0):
    """Normalize available measurements and retain the inputs used to compute the total."""
    available = [(label, value, weight) for label, value, weight in metrics if value is not None]
    weight_sum = sum(weight for _, _, weight in available)
    parts = [{"label": label, "score": round(value, 1), "weight": round(100 * weight / weight_sum, 1)}
             for label, value, weight in available]
    total = sum(value * weight for _, value, weight in available) / weight_sum if weight_sum else 0
    return total + bonus + penalty, {"metrics": parts, "bonus": round(bonus, 1), "penalty": penalty}


def _cue_measurements(path, *, music, seconds, folder, index, items, samples=None):
    """Measure the uncompressed length and present an actual end-to-start join for loops."""
    if not music and not seconds:
        return None
    try:
        rate = 24000
        if samples is None:
            samples = pcm.load_audio_file(path, rate)
        if not len(samples):
            return None
        if music:
            edge = min(len(samples), rate * 4)
            seam = pcm.write_wav(np.concatenate((samples[-edge:], samples[:edge])), rate, folder / f"join_{index}.wav")
            items.extend([decisions.text(f"Variation {index} loop join, boundary at the midpoint:"),
                          decisions.media_spec(seam)])
        elif float(seconds) > 0:
            error = abs(len(samples) / rate - float(seconds)) / float(seconds)
            return round(100 * max(0, 1 - error))
    except (H3Error, OSError, ValueError, RuntimeError):
        pass
    return None


def _score_pct(answer: Mapping[str, Any] | None) -> int | None:
    return decisions.score_pct(answer)


def _media_path_of(item: Any) -> Path | None:
    if isinstance(item, (str, Path)):
        p = Path(item)
        return p if p.is_file() else None
    if isinstance(item, Mapping):
        raw = item.get("audio_path") or item.get("audio") or item.get("path")
        return Path(raw) if raw and Path(raw).is_file() else None
    raw = getattr(item, "audio_path", None) or getattr(item, "audio", None) or getattr(item, "path", None)
    return Path(raw) if raw and Path(raw).is_file() else None


def write_compact_audio(
    src: Path,
    dst: Path | None = None,
    *,
    max_seconds: float | None = None,
    bitrate: str = "48k",
) -> Path:
    """Transcode audio > 150 KB to compact mono 24 kHz MP3 for Decision tokens, falling back safely."""
    source = Path(src)
    if not source.is_file():
        return source
    if max_seconds is None and source.stat().st_size <= COMPACT_THRESHOLD_BYTES and source.suffix.lower() in (".mp3", ".ogg", ".wav"):
        return source
    if not shutil.which("ffmpeg"):
        return source
    target = Path(dst) if dst is not None else source.with_name(f"{source.stem}.compact.mp3")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source)]
    if max_seconds is not None and max_seconds > 0:
        cmd.extend(["-t", f"{float(max_seconds):.2f}"])
    cmd.extend(["-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", bitrate, "-f", "mp3", str(target)])
    proc = run_media_process(cmd, partial_outputs=(target,))
    if proc.returncode == 0 and target.is_file() and target.stat().st_size > 0:
        return target
    target.unlink(missing_ok=True)
    return source


def encode_compact_array(
    samples: np.ndarray,
    sample_rate: int,
    target_dir: Path,
    stem: str,
    *,
    bitrate: str | None = None,
) -> Path:
    """Write a float waveform compactly (MP3 via ffmpeg when available, else 16 kHz PCM16 WAV)."""
    arr = np.asarray(samples, dtype=np.float32)
    wav_path = target_dir / f"{stem}.wav"
    if shutil.which("ffmpeg"):
        pcm.write_wav(arr, sample_rate, wav_path)
        mp3_path = target_dir / f"{stem}.mp3"
        br = bitrate or ("96k" if arr.ndim == 2 else "48k")
        proc = run_media_process(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(wav_path),
                "-c:a", "libmp3lame", "-b:a", br,
                "-f", "mp3", str(mp3_path),
            ],
            partial_outputs=(mp3_path,),
        )
        if proc.returncode == 0 and mp3_path.is_file() and mp3_path.stat().st_size > 0:
            wav_path.unlink(missing_ok=True)
            return mp3_path
        mp3_path.unlink(missing_ok=True)

    target_sr = 16000
    if sample_rate != target_sr and arr.size > 0:
        if arr.ndim == 2:
            left = pcm.resample_audio(arr[:, 0], sample_rate, target_sr)
            right = pcm.resample_audio(arr[:, 1], sample_rate, target_sr)
            m = min(len(left), len(right))
            arr = np.stack([left[:m], right[:m]], axis=1).astype(np.float32)
        else:
            arr = pcm.resample_audio(arr, sample_rate, target_sr)
    return pcm.write_wav(arr, target_sr, wav_path)


def _cast_preview(path, dest, *, voice=False, measure=False):
    """Decode once for the preview and the duration or loop check. Keep original takes intact."""
    if measure or path.suffix.lower() == ".wav":
        try:
            samples = pcm.load_audio_file(path, 24000)
            if len(samples):
                preview = _audio_preview(samples, 24000, dest, bit_rate=96000 if voice else 48000)
                return preview, samples
        except (ValueError, H3Error, RuntimeError, OSError):
            pass
    if voice:
        return write_compact_audio(path, dest, bitrate="96k"), None
    return write_compact_audio(path, dest), None


def pick_best_voice_candidate(
    candidates: Sequence[Any],
    *,
    description: str,
    preview_text: str = "",
    language: str = "",
    score_single: bool = False,
    api_key: str = "",
    key: str = "",
) -> tuple[Any, dict[str, Any] | None]:
    """Select the cleanest, most brief-faithful Voice Design candidate via Gemini Decision."""
    valid = [c for c in candidates if _media_path_of(c) is not None]
    if not valid:
        raise H3Error("Voice Design returned no valid audio candidate.")
    if len(valid) == 1 and not score_single:
        return valid[0], None

    resolved_key = decisions.key_or_none(key or api_key)
    if resolved_key is None:
        return valid[0], None

    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-audio-vd-")))
            raw_items: list[Any] = [
                decisions.text(
                    "Voice Design audition: evaluate dry, close-miked, full-bandwidth studio voice reference candidates.\n"
                    "IMPORTANT: Every reference MUST be clean, direct, unfiltered, full-bandwidth close-mic studio speech "
                    "with steady vocal projection across the entire clip. Reject muffled, narrow-band, radio/telephone-"
                    "filtered, reverberant, noisy, or fading-volume takes even if the character role is a dispatch officer, "
                    "sailor, or AI (spatial and device effects are applied later in mixing).\n"
                    f"Target voice description: {description[:800]}\n"
                    + (f"Preview text spoken: {preview_text[:500]}\n" if preview_text else "")
                    + (f"Target language: {language}\n" if language and language.lower() != "auto" else "")
                )
            ]
            questions: dict[str, dict[str, Any]] = {}
            choice_opts: dict[str, str] = {}
            for i, cand in enumerate(valid, start=1):
                src_path = _media_path_of(cand)
                assert src_path is not None
                compact, _ = _cast_preview(src_path, tmp_dir / f"cand_{i}.mp3", voice=True)
                raw_items.append(decisions.text(f"Candidate {i} audio:"))
                raw_items.append(decisions.media_spec(compact))
                questions[f"match_{i}"] = decisions.score(
                    f"How faithfully does Candidate {i} match the target voice description (gender, age, pitch, timbre, energy)?",
                    VOICE_MATCH_LEVELS,
                )
                _delivery_questions(questions, i, f"Candidate {i}", reference=False, script=preview_text)
                questions[f"speech_{i}"] = decisions.score(
                    f"How clear, crisp, full-bandwidth, steady-volume, and artifact-free is Candidate {i}'s studio delivery?",
                    VOICE_SPEECH_LEVELS,
                )
                questions[f"clean_{i}"] = decisions.yes_no(
                    f"Is Candidate {i} crisp, unfiltered, close-miked dry studio speech in the target language with steady volume and no muffled/radio filtering, noise, music, reverb, garbling, or cutoff?",
                    yes="Crisp full-bandwidth dry studio speech with steady volume matching language and text.",
                    no="Muffled, narrow-band/radio-filtered, fluctuating volume, noisy, reverberant, garbled, or contains music/cutoff.",
                )
                choice_opts[f"candidate_{i}"] = f"Candidate {i} is the clearest, steadiest studio reference and best match."

            if len(valid) > 1:
                questions["best"] = decisions.choice(
                    "Which candidate is the overall best studio voice reference?",
                    choice_opts,
                )

            blocks = decisions.prepare_input_blocks(raw_items, key=resolved_key, stack=stack)
            answers = decisions.decide(questions, blocks, key=resolved_key, timeout=90)
            return _voice_verdict(valid, answers)
    except Exception as exc:
        print(f"[audio:decision_qc] Voice Design candidate picker skipped ({exc})", flush=True)
        return valid[0], None


def _voice_verdict(valid, answers):
    best_choice, best_prob, _margin, _conf = decisions.choice_result(answers.get("best"))

    local_qs: list[float | None] = []
    for cand in valid:
        raw_q = cand.get("quality_score") if isinstance(cand, Mapping) else getattr(cand, "quality_score", None)
        local_qs.append(float(raw_q) if raw_q is not None else None)
    best_local_q = max((q for q in local_qs if q is not None), default=None)

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, _cand in enumerate(valid):
        i = idx + 1
        m_pct = _score_pct(answers.get(f"match_{i}"))
        s_pct = _score_pct(answers.get(f"speech_{i}"))
        clean_p = decisions.yes_probability(answers.get(f"clean_{i}"))
        bonus = (6.0 + 4.0 * max(0.0, best_prob - 0.5)) if best_choice == f"candidate_{i}" else 0.0
        identity = _score_pct(answers.get(f"identity_{i}"))
        transcription = _score_pct(answers.get(f"transcription_{i}"))
        gemini_total, breakdown = _weighted([
            ("Voice match", m_pct, 25), ("Voice identity consistency", identity, 20),
            ("Transcription accuracy", transcription, 15), ("Delivery", s_pct, 25),
            ("Cleanliness", clean_p * 100 if clean_p is not None else None, 15)], bonus)
        local_q = local_qs[idx]
        if local_q is not None:
            local_pct = max(0.0, min(100.0, local_q * 100.0))
            # Penalize candidates that failed local full-bandwidth / SNR / Heard-as ASR checks
            defect_penalty = 18.0 if (best_local_q is not None and best_local_q - local_q > 0.18) else 0.0
            total = 0.74 * gemini_total + 0.26 * local_pct - defect_penalty
        else:
            total = gemini_total
        meta = {
            "candidate_index": i, "breakdown": breakdown,
            "identity": identity, "transcription": transcription,
            "score": int(round(max(0.0, min(100.0, total)))),
            "match": m_pct,
            "speech": s_pct,
            "clean": round(clean_p * 100) if clean_p is not None else None,
            "chosen_best": best_choice == f"candidate_{i}",
            **({"local_quality": round(local_q, 4)} if local_q is not None else {}),
        }
        scored.append((total, idx, meta))

    scored.sort(key=lambda item: item[0], reverse=True)
    _, win_idx, win_meta = scored[0]
    needs_reroll = all(m["score"] < 50 for _, _, m in scored)
    return valid[win_idx], {
        "model": decisions.MODEL,
        "candidates_evaluated": len(valid),
        "winner": win_meta,
        "needs_reroll": needs_reroll,
        "all": [m for _, _, m in scored],
    }


def pick_best_sfx_take(
    takes: Sequence[Any],
    *,
    prompt: str = "",
    description: str = "",
    context: str = "",
    role_note: str = "",
    music: bool = False,
    duration_seconds: float | None = None,
    score_single: bool = False,
    api_key: str = "",
    key: str = "",
) -> tuple[Any, dict[str, Any] | None]:
    """Select the cleanest, speech-free Stable Audio SFX take via Gemini Decision."""
    valid = [t for t in takes if _media_path_of(t) is not None]
    if not valid:
        raise H3Error("SFX generation returned no valid audio file.")
    if len(valid) == 1 and not score_single:
        return valid[0], None

    resolved_key = decisions.key_or_none(key or api_key)
    if resolved_key is None:
        return valid[0], None

    brief = (prompt or description).strip()
    label = "background music" if music else "SFX"
    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-audio-sfx-")))
            header_parts = [f"Audition the generated {label} takes."]
            if context:
                header_parts.append(context.strip())
            if brief:
                header_parts.append(f"Target {label} prompt: {brief[:600]}")
            if role_note:
                header_parts.append(role_note.strip())
            else:
                header_parts.append("Must cleanly match the prompt with ZERO unwanted speech or vocals.")
            raw_items: list[Any] = [decisions.text("\n".join(header_parts))]
            questions: dict[str, dict[str, Any]] = {}
            choice_opts: dict[str, str] = {}
            durations = {}

            def prepare(i, take):
                src_path = _media_path_of(take)
                assert src_path is not None
                compact, samples = _cast_preview(src_path, tmp_dir / f"sfx_{i}.mp3",
                                                 measure=bool(music or duration_seconds))
                items = [decisions.text(f"{label} Variation {i}:"), decisions.media_spec(compact)]
                duration = _cue_measurements(src_path, music=music, seconds=duration_seconds,
                                             folder=tmp_dir, index=i, items=items, samples=samples)
                return items, duration

            if music and len(valid) > 1:
                # Prepare full tracks and loop joins concurrently but always label them in take order.
                with ThreadPoolExecutor(max_workers=min(3, len(valid)), thread_name_prefix="music-preview") as pool:
                    tasks = [pool.submit(contextvars.copy_context().run, prepare, i, take)
                             for i, take in enumerate(valid, 1)]
                    previews = [task.result() for task in tasks]
            else:
                previews = [prepare(i, take) for i, take in enumerate(valid, 1)]
            for i, (items, duration) in enumerate(previews, 1):
                raw_items.extend(items)
                durations[i] = duration
                if music:
                    questions[f"loop_{i}"] = decisions.score(
                        f"How smoothly does Variation {i} repeat from its end back to its beginning?", LOOP_LEVELS)
                elif duration_seconds:
                    questions[f"timing_{i}"] = decisions.score(
                        f"Does Variation {i} time its onset, events and decay well within {duration_seconds} seconds? "
                        "Respect intentional pauses in the prompt.", TIMING_LEVELS)
                questions[f"match_{i}"] = decisions.score(
                    f"How cleanly and accurately does {label} Variation {i} match the target {label} prompt?",
                    BGM_MOOD_LEVELS if music else SFX_MATCH_LEVELS,
                )
                questions[f"no_vocals_{i}"] = decisions.yes_no(
                    f"Is {label} Variation {i} completely free of unwanted speech, singing/vocals, harsh noise, or abrupt clipping?",
                    yes=f"Clean instrumental/tonal {label} with zero speech, vocals, or harsh artifacts.",
                    no="Contains unwanted speech, vocalization, static, or harsh clipping.",
                )
                choice_opts[f"var_{i}"] = f"{label} Variation {i} is cleaner and best suited to the brief."

            if len(valid) > 1:
                questions["best"] = decisions.choice(
                    f"Which {label} variation is cleanest and best matches the target cue?",
                    choice_opts,
                )

            blocks = decisions.prepare_input_blocks(raw_items, key=resolved_key, stack=stack)
            answers = decisions.decide(questions, blocks, key=resolved_key, timeout=60)
            return _sfx_verdict(valid, answers, music, duration_seconds, durations)
    except Exception as exc:
        print(f"[audio:decision_qc] SFX take picker skipped ({exc})", flush=True)
        return valid[0], None


def _sfx_verdict(valid, answers, music, duration_seconds, durations):
    best_choice, best_prob, _margin, _conf = decisions.choice_result(answers.get("best"))

    scored: list[tuple[float, int, dict[str, Any]]] = []
    no_vocal_probs: list[float | None] = []
    for idx, _take in enumerate(valid):
        i = idx + 1
        m_pct = _score_pct(answers.get(f"match_{i}"))
        clean_p = decisions.yes_probability(answers.get(f"no_vocals_{i}"))
        no_vocal_probs.append(clean_p)
        vocal_penalty = -35.0 if (clean_p is not None and clean_p < 0.5) else 0.0
        bonus = (6.0 + 4.0 * max(0.0, best_prob - 0.5)) if best_choice == f"var_{i}" else 0.0
        timing = _score_pct(answers.get(f"timing_{i}"))
        loop = _score_pct(answers.get(f"loop_{i}"))
        metrics = [("Musical fit" if music else "Prompt match", m_pct, 45),
                   ("Cleanliness", clean_p * 100 if clean_p is not None else None, 25)]
        if music:
            metrics.append(("Loop seamlessness", loop, 30))
        elif duration_seconds:
            metrics.extend([("Duration fit", durations[i], 10), ("Cue timing", timing, 20)])
        else:
            metrics = [("Prompt match", m_pct, 55), ("Cleanliness", clean_p * 100 if clean_p is not None else None, 45)]
        total, breakdown = _weighted(metrics, bonus, vocal_penalty)
        scored.append((
            total,
            idx,
            {
                "variation": i, "breakdown": breakdown,
                "duration_fit": durations[i], "timing": timing, "loop": loop,
                "score": int(round(max(0.0, min(100.0, total)))),
                "match": m_pct,
                "clean": round(clean_p * 100) if clean_p is not None else None,
            },
        ))

    scored.sort(key=lambda item: item[0], reverse=True)
    _, win_idx, win_meta = scored[0]
    usable_probs = [p for p in no_vocal_probs if p is not None]
    needs_reroll = bool(usable_probs) and all(p < 0.5 for p in usable_probs)
    return valid[win_idx], {
        "model": decisions.MODEL,
        "variations_evaluated": len(valid),
        "winner": win_meta,
        "needs_reroll": needs_reroll,
        "all": [m for _, _, m in scored],
    }


def evaluate_cast_slots(slots, *, voice):
    """Compare independent briefs in one request. Slot and take numbers are local to this batch."""
    fallback = [(paths[0], None) for paths, _ in slots]
    key = decisions.key_or_none("")
    if not key:
        return fallback
    rubrics = {
        "match": ("Voice match", VOICE_MATCH_LEVELS),
        "identity": ("Voice identity consistency", IDENTITY_LEVELS),
        "transcription": ("Word accuracy", TRANSCRIPTION_LEVELS),
        "speech": ("Studio delivery", VOICE_SPEECH_LEVELS),
    } if voice else {
        "match": ("Prompt match", SFX_MATCH_LEVELS),
        "timing": ("Cue timing", TIMING_LEVELS),
    }
    header = ["Each slot has its own brief. Judge and rank takes only within their slot.",
              "Use these levels from 1 to 5 for each score."]
    if voice:
        header.extend([
            "Require dry close-miked studio speech with steady volume, even for characters using a radio.",
            "Judge identity throughout each take independently of emotion. Each speaker may sound different.",
            "Transcribe by ear and check names, numbers, omissions and additions against the preview. "
            "Ignore punctuation and unspoken stage directions.",
        ])
    for name, levels in rubrics.values():
        header.append(name + ": " + " ".join(f"{j}. {level}" for j, level in enumerate(levels, 1)))
    items = [decisions.text("\n".join(header))]
    questions, durations = {}, {}
    try:
        with ExitStack() as stack:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-cast-score-")))
            for n, (paths, brief) in enumerate(slots):
                slot = f"Slot {n + 1}"
                target = f"{slot}: {brief['description'][:800]}"
                if voice:
                    target += f"\nLanguage: {brief['language']}\nPreview: {brief['preview'][:500]}"
                else:
                    target += f"\nDuration: {brief['duration']} seconds. Respect intentional pauses."
                items.append(decisions.text(target))
                choices = {}
                durations[n] = {}
                for i, path in enumerate(paths, 1):
                    label = f"{slot} take {i}"
                    preview, samples = _cast_preview(Path(path), folder / f"{n}_{i}.mp3",
                                                     voice=voice, measure=not voice)
                    seconds = len(samples) / 24000 if samples is not None else None
                    items.extend([decisions.text(label), decisions.media_spec(preview, duration_s=seconds)])
                    for metric, (name, levels) in rubrics.items():
                        if metric == "transcription" and not brief["preview"]:
                            continue
                        questions[f"s{n}_{metric}_{i}"] = decisions.score(
                            f"{label}: {name} level?", [str(j + 1) for j in range(len(levels))])
                    if voice:
                        questions[f"s{n}_clean_{i}"] = decisions.yes_no(
                            f"Is {label} clean full-bandwidth speech in the target language with no filtering, "
                            "fading, noise, reverb, music, garbling or cutoff?")
                        choices[f"candidate_{i}"] = label
                    else:
                        durations[n][i] = _cue_measurements(Path(path), music=False, seconds=brief["duration"],
                                                           folder=folder, index=i, items=items, samples=samples)
                        questions[f"s{n}_no_vocals_{i}"] = decisions.yes_no(
                            f"Is {label} free of unwanted speech, vocals, harsh noise and clipping?")
                        choices[f"var_{i}"] = label
                if len(choices) > 1:
                    questions[f"s{n}_best"] = decisions.choice(
                        f"Which take of {slot} is cleanest and best matches its brief?", choices)
            blocks = decisions.prepare_input_blocks(items, key=key, stack=stack)
            answers = decisions.decide(questions, blocks, key=key, timeout=90)
            for n, (paths, brief) in enumerate(slots):
                prefix = f"s{n}_"
                local = {k[len(prefix):]: v for k, v in answers.items() if k.startswith(prefix)}
                if local:
                    fallback[n] = (_voice_verdict(paths, local) if voice else
                                   _sfx_verdict(paths, local, False, brief["duration"], durations[n]))
    except Exception as exc:
        print(f"[audio:decision_qc] Cast group QC skipped ({exc})", flush=True)
    return fallback


def audit_sfx_clips(
    clips: Sequence[tuple[str, Path, str]],
    *,
    api_key: str = "",
    key: str = "",
) -> dict[str, Any] | None:
    """Batch-audit resolved/generated Sound Stage SFX clips in ONE Gemini Decision call."""
    resolved_key = decisions.key_or_none(key or api_key)
    valid = [(str(name), Path(p), str(desc or "").strip()) for name, p, desc in clips if p and Path(p).is_file()]
    if resolved_key is None or not valid:
        return None

    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-sfx-audit-")))
            raw_items: list[Any] = [
                decisions.text("Audit each Sound Stage sound cue against its description and check for artifacts or stray vocals.")
            ]
            questions: dict[str, dict[str, Any]] = {}
            for i, (cue_name, clip_path, desc) in enumerate(valid[:16]):
                compact = write_compact_audio(clip_path, tmp_dir / f"cue_{i}.mp3", max_seconds=12.0)
                raw_items.append(decisions.text(f"Cue [{i}] {cue_name}: {desc or '(sound effect)'}"))
                raw_items.append(decisions.media_spec(compact))
                questions[f"fit_{i}"] = decisions.score(
                    f"How accurately does Cue [{i}] match its described sound?",
                    SFX_MATCH_LEVELS,
                )
                questions[f"clean_{i}"] = decisions.yes_no(
                    f"Is Cue [{i}] free of unwanted speech/vocals, clipping, or harsh static?",
                    yes="Clean, usable sound effect.",
                    no="Stray speech, clipping, or harsh distortion.",
                )
            blocks = decisions.prepare_input_blocks(raw_items, key=resolved_key, stack=stack)
            answers = decisions.decide(questions, blocks, key=resolved_key, timeout=90)

        results: list[dict[str, Any]] = []
        flagged: list[str] = []
        for i, (cue_name, _clip_path, _desc) in enumerate(valid[:16]):
            fit_pct = _score_pct(answers.get(f"fit_{i}"))
            clean_p = decisions.yes_probability(answers.get(f"clean_{i}"))
            ok = (fit_pct is None or fit_pct >= 50) and (clean_p is None or clean_p >= 0.5)
            if not ok:
                flagged.append(cue_name)
            results.append({
                "key": cue_name,
                "fit": fit_pct,
                "clean": round(clean_p * 100) if clean_p is not None else None,
                "pass": ok,
            })
        return {"model": decisions.MODEL, "items": results, "flagged": flagged, "pass": not flagged}
    except Exception as exc:
        print(f"[audio:decision_qc] SFX batch audit skipped ({exc})", flush=True)
        return None


def evaluate_background_music(
    path: str | Path,
    *,
    brief: str = "",
    instrumental: bool = True,
    api_key: str = "",
    key: str = "",
) -> dict[str, Any] | None:
    """Evaluate a generated background music clip on mood fit, mix balance, loopability & vocal discipline."""
    resolved_key = decisions.key_or_none(key or api_key)
    clip = Path(path)
    if resolved_key is None or not clip.is_file():
        return None

    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-bgm-qc-")))
            compact = write_compact_audio(clip, tmp_dir / "bgm.mp3", max_seconds=45.0)
            header = ["Evaluate this background music track."]
            if brief.strip():
                header.append(f"Music brief: {' '.join(brief.split())[:1200]}")
            raw_items: list[Any] = [decisions.text("\n".join(header)), decisions.media_spec(compact)]
            questions: dict[str, dict[str, Any]] = {
                "mood_fit": decisions.score("How well does the track match the music brief's mood, genre, and energy?", BGM_MOOD_LEVELS),
                "mix_balance": decisions.score("How clean, balanced, and studio-ready is the audio mix?", BGM_MIX_LEVELS),
                "loop_friendly": decisions.yes_no(
                    "Is the track steady enough to loop or underscore cleanly underneath speech?",
                    yes="Smooth dynamics suited for underscoring/looping.",
                    no="Erratic jumps or jarring abrupt stops.",
                ),
            }
            if instrumental:
                questions["instrumental_clean"] = decisions.yes_no(
                    "Is this track strictly instrumental with NO singing, rapping, or spoken vocals?",
                    yes="Purely instrumental.",
                    no="Contains audible singing, choir words, or spoken vocals.",
                )
            blocks = decisions.prepare_input_blocks(raw_items, key=resolved_key, stack=stack)
            answers = decisions.decide(questions, blocks, key=resolved_key, timeout=60)

        mood_pct = _score_pct(answers.get("mood_fit"))
        mix_pct = _score_pct(answers.get("mix_balance"))
        loop_p = decisions.yes_probability(answers.get("loop_friendly"))
        inst_p = decisions.yes_probability(answers.get("instrumental_clean")) if instrumental else None
        unwanted_vocals = inst_p is not None and inst_p < 0.5
        vals = [v for v in (mood_pct, mix_pct, round(loop_p * 100) if loop_p is not None else None) if v is not None]
        score = int(round(sum(vals) / len(vals))) if vals else 75
        if unwanted_vocals:
            score = min(score, 45)
        return {
            "model": decisions.MODEL,
            "score": score,
            "pass": (score >= 60) and not unwanted_vocals,
            "unwanted_vocals": unwanted_vocals,
            "scores": {
                "mood_fit": mood_pct,
                "mix_balance": mix_pct,
                "loop_friendly": round(loop_p * 100) if loop_p is not None else None,
                **({"instrumental_clean": round(inst_p * 100)} if inst_p is not None else {}),
            },
        }
    except Exception as exc:
        print(f"[audio:decision_qc] BGM evaluation skipped ({exc})", flush=True)
        return None


def evaluate_speech_takes_batch(
    takes: Sequence[Any],
    *,
    text: str,
    score_single: bool = False,
    target_seconds: float | None = None,
    direction: str = "",
    voice_ref: str | Path | None = None,
    api_key: str = "",
    key: str = "",
) -> dict[str, Any] | None:
    """Score speech synthesis takes in one Decision call for text fidelity, expression & clean audio."""
    def _is_waveform_tuple(item: Any) -> bool:
        return (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], np.ndarray)
            and isinstance(item[1], (int, float))
            and int(item[1]) > 0
            and item[0].size > 0
        )

    resolved_key = decisions.key_or_none(key or api_key)
    valid: list[tuple[int, Any, Path | None]] = []
    for idx, item in enumerate(takes):
        if _is_waveform_tuple(item):
            valid.append((idx, item, None))
        else:
            p = _media_path_of(item)
            if p is not None:
                valid.append((idx, item, p))
    if resolved_key is None or len(valid) < (1 if score_single else 2):
        return None

    try:
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-tts-batch-")))
            header = [f"Rank {len(valid)} candidate speech synthesis takes."]
            header.append(f"Script text: {' '.join(str(text or '').split())[:1000]}")
            if direction.strip():
                header.append(f"Direction / style cues: {' '.join(direction.split())[:600]}")
            raw_items: list[Any] = [decisions.text("\n".join(header))]
            if voice_ref and Path(voice_ref).is_file():
                ref_compact = write_compact_audio(Path(voice_ref), tmp_dir / "voice_ref.mp3", max_seconds=10.0)
                raw_items.append(decisions.text("Target speaker voice reference:"))
                raw_items.append(decisions.media_spec(ref_compact))

            questions: dict[str, dict[str, Any]] = {}
            choice_opts: dict[str, str] = {}
            resolved_paths: list[str] = []
            for pos, (_orig_idx, item, p) in enumerate(valid):
                if p is None:
                    samples, sr = item
                    max_samples = int(45.0 * float(sr))
                    clipped = samples[:max_samples] if len(samples) > max_samples else samples
                    compact = encode_compact_array(clipped, int(sr), tmp_dir, f"take_{pos}")
                    resolved_paths.append("")
                else:
                    compact = write_compact_audio(p, tmp_dir / f"take_{pos}.mp3", max_seconds=45.0)
                    resolved_paths.append(str(p))
                raw_items.append(decisions.text(f"Take {pos + 1}:"))
                raw_items.append(decisions.media_spec(compact))
                _delivery_questions(questions, pos, f"Take {pos + 1}",
                                    reference=bool(voice_ref and Path(voice_ref).is_file()), script=text)
                questions[f"text_{pos}"] = decisions.score(
                    f"How clear and intelligible is the articulation of Take {pos + 1}, independent of word choice?",
                    VOICE_SPEECH_LEVELS,
                )
                questions[f"expr_{pos}"] = decisions.score(
                    f"How natural, expressive, and faithful to the acting direction is Take {pos + 1}?",
                    TTS_EXPRESSION_LEVELS,
                )
                questions[f"clean_{pos}"] = decisions.yes_no(
                    f"Is Take {pos + 1} free of glitches, clipping, dead air, or abrupt cutoffs?",
                    yes="Clean complete speech take.",
                    no="Garbled, clipped, noisy, or cut off.",
                )
                choice_opts[f"take_{pos}"] = f"Take {pos + 1} is the strongest overall performance."

            if len(valid) > 1:
                questions["best"] = decisions.choice("Which TTS take is best overall?", choice_opts)
            blocks = decisions.prepare_input_blocks(raw_items, key=resolved_key, stack=stack)
            answers = decisions.decide(questions, blocks, key=resolved_key, timeout=90)
            return _speech_verdict(valid, resolved_paths, answers, target_seconds)
    except Exception as exc:
        print(f"[audio:decision_qc] Speech take batch QC skipped ({exc})", flush=True)
        return None


def _speech_verdict(valid, resolved_paths, answers, target_seconds=None):
    best_choice, best_prob, _margin, _conf = decisions.choice_result(answers.get("best"))

    scored: list[tuple[float, int, int, dict[str, Any]]] = []
    for pos, (orig_idx, _item, p) in enumerate(valid):
        t_pct = _score_pct(answers.get(f"text_{pos}"))
        e_pct = _score_pct(answers.get(f"expr_{pos}"))
        clean_p = decisions.yes_probability(answers.get(f"clean_{pos}"))
        bonus = (6.0 + 4.0 * max(0.0, best_prob - 0.5)) if best_choice == f"take_{pos}" else 0.0
        identity = _score_pct(answers.get(f"identity_{pos}"))
        transcription = _score_pct(answers.get(f"transcription_{pos}"))
        metrics = [("Transcription accuracy", transcription, 30), ("Voice identity consistency", identity, 25),
                   ("Expression", e_pct, 20), ("Intelligibility", t_pct, 10),
                   ("Cleanliness", clean_p * 100 if clean_p is not None else None, 15)]
        if target_seconds and target_seconds > 0 and p is None:
            seconds = len(_item[0]) / _item[1]
            metrics.append(("Dub timing fit", 100 * max(0, 1 - abs(seconds / target_seconds - 1)), 15))
        total, breakdown = _weighted(metrics, bonus)
        scored.append((
            total,
            orig_idx,
            pos,
            {
                "take_index": orig_idx, "breakdown": breakdown,
                "identity": identity, "transcription": transcription,
                "path": resolved_paths[pos],
                "score": int(round(min(100.0, total))),
                "text_fidelity": t_pct,
                "expression": e_pct,
                "clean": round(clean_p * 100) if clean_p is not None else None,
            },
        ))
    scored.sort(key=lambda row: row[0], reverse=True)
    _, win_orig_idx, _win_pos, win_meta = scored[0]
    return {
        "model": decisions.MODEL,
        "winner_index": win_orig_idx,
        "winner_path": win_meta["path"],
        "winner": win_meta,
        "all": [m for _, _, _, m in scored],
    }


def _audio_preview(samples, rate, path, *, bit_rate=48000):
    """Encode short mono previews in-process, retaining WAV if PyAV lacks the MP3 encoder."""
    try:
        import av

        with av.open(str(path), mode="w", format="mp3") as output:
            stream = output.add_stream("libmp3lame", rate=24000)
            stream.layout = "mono"
            stream.bit_rate = bit_rate
            frame = av.AudioFrame.from_ndarray(np.asarray(samples, dtype=np.float32).reshape(1, -1),
                                               format="fltp", layout="mono")
            frame.sample_rate = rate
            output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
        return path
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
        return pcm.write_wav(samples, rate, path.with_suffix(".wav"))


def evaluate_speech_lines(lines, *, voice_ref=None, dub_targets=None):
    """Score a small same-speaker group, returning a separate verdict per line in input order."""
    targets = dub_targets if dub_targets is not None else [(voice_ref, None)] * len(lines)
    if len(lines) == 1:
        takes, text, direction = lines[0]
        return [evaluate_speech_takes_batch(takes, text=text, direction=direction,
                                            voice_ref=targets[0][0], target_seconds=targets[0][1], score_single=True)]
    key = decisions.key_or_none("")
    if not key:
        return [None] * len(lines)
    try:
        with ExitStack() as stack:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="h3-speech-lines-")))
            # Give the detailed rubrics once, rather than repeating them for every take.
            rubrics = {
                "identity": ("Voice identity", IDENTITY_LEVELS),
                "transcription": ("Word accuracy", TRANSCRIPTION_LEVELS),
                "expr": ("Acting and expression", TTS_EXPRESSION_LEVELS),
                "text": ("Intelligibility", VOICE_SPEECH_LEVELS),
            }
            header = [
                "Judge each line independently against its own script and direction. Compare only takes of that line.",
                "Transcribe by ear. Ignore punctuation and unspoken directions. Check names, numbers and omissions.",
                "Judge speaker timbre and accent independently of emotion. Use the following levels from 1 to 5.",
            ]
            for label, levels in rubrics.values():
                header.append(label + ": " + " ".join(f"{i}. {level}" for i, level in enumerate(levels, 1)))
            items = [decisions.text("\n".join(header))]
            references = {}
            for n, (ref, _) in enumerate(targets):
                if ref:
                    references.setdefault(Path(ref), []).append(str(n + 1))
            for i, (path, numbers) in enumerate(references.items()):
                if not path.is_file():
                    continue
                dst = folder / f"reference_{i}.mp3"
                if dub_targets is not None and path.suffix.lower() == ".wav":
                    try:
                        samples, rate = pcm.decode_wav(path.read_bytes())
                        ref = _audio_preview(samples[:10 * rate], rate, dst)
                    except (OSError, ValueError, H3Error):
                        ref = write_compact_audio(path, dst, max_seconds=10)
                else:
                    ref = write_compact_audio(path, dst, max_seconds=10)
                label = "Match this reference voice for lines " + ", ".join(numbers) + ":"
                items.extend([decisions.text(label), decisions.media_spec(ref)])
            questions = {}
            for n, (takes, text, direction) in enumerate(lines):
                line = f"Line {n + 1}"
                items.append(decisions.text(f"{line} script: {text[:1000]}\n{line} direction: {direction[:600]}"))
                choices = {}
                for i, (samples, rate) in enumerate(takes):
                    label = f"{line} take {i + 1}"
                    clip = samples[:45 * rate]
                    path = _audio_preview(clip, rate, folder / f"{n}_{i}.mp3")
                    items.extend([decisions.text(label), decisions.media_spec(path, duration_s=len(clip) / rate)])
                    for metric, (name, levels) in rubrics.items():
                        questions[f"l{n}_{metric}_{i}"] = decisions.score(
                            f"{label}: {name} level?", [str(j + 1) for j in range(len(levels))])
                    questions[f"l{n}_clean_{i}"] = decisions.yes_no(
                        f"Is {label} free of glitches, clipping, dead air and cutoffs?")
                    choices[f"take_{i}"] = label
                if len(choices) > 1:
                    questions[f"l{n}_best"] = decisions.choice(f"Which take of {line} is best overall?", choices)
            blocks = decisions.prepare_input_blocks(items, key=key, stack=stack)
            answers = decisions.decide(questions, blocks, key=key, timeout=90)
            results = []
            for n, (takes, text, direction) in enumerate(lines):
                prefix = f"l{n}_"
                local = {k[len(prefix):]: v for k, v in answers.items() if k.startswith(prefix)}
                valid = [(i, take, None) for i, take in enumerate(takes)]
                results.append(_speech_verdict(valid, [""] * len(takes), local, targets[n][1]) if local else None)
            return results
    except Exception as exc:
        print(f"[audio:decision_qc] Speech group QC skipped ({exc})", flush=True)
        return [None] * len(lines)
