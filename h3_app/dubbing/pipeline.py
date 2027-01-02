"""Dub & Translate: turn a source into timed lines, then voice them with Drama 3 and remix.

Analysis extracts the soundtrack, optionally separates vocals from the background,
and transcribes with Gemini or locally: OmniVAD + Qwen3-ASR + ForcedAligner, or
MOSS-Transcribe-Diarize on SGLang-Omni, which also tells speakers apart, or Nemotron
Transcribe on vLLM, which also times each speaker's words through overlaps; Hy-MT then
translates. Dubbing clones each line's voice from the original audio, fits the take to
its slot, lays the lines on the timeline and mixes them over the background. Takes
are content-keyed, so an unchanged line is never generated twice.

Each step is a generator of status strings that ends with one result object.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, ExitStack
import contextvars
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Generator, Iterator, TypeVar
import uuid
import wave

import numpy as np

from h3_app.catalog import VIDEO_EXTENSIONS
from h3_app.audio.phonemes import strip_notes
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled, check_cancelled
from h3_app.media_tools import probe_audio_seconds, run_media_process
from h3_app.smear import run_probe
from h3_app.provenance import read_snapshot, write_snapshot

from . import (
    cohere_transcribe,
    diarization,
    gemini,
    gemini_transcribe,
    mai_transcribe,
    moss,
    nemotron,
    refinement,
    segments as segment_tools,
    session as sessions,
    tools,
    tools_worker,
)
from .alignment import open_alignment
from .pcm import FITTED_AUDIO_RATE as RATE, read_slice, write_wav as _write_wav
from .results import DUB_FAMILY, PLAYER_DIR, Player, load_player, load_result, player_folder, prune_players as _prune_players, save_player
from .segments import TARGET_LANGUAGES as TARGET_LANGUAGES
from .text import (
    DEFAULT_REWRITE_STYLE as DEFAULT_REWRITE_STYLE,
    DEFAULT_STYLE,
    LINE_TAKE_KEYS,
    REWRITE_STYLES as REWRITE_STYLES,
    SAME_LANGUAGE,
    SUBTITLE_MODES,
    TAKE_PROBLEMS,
    TIMING_PROBLEMS,
    TRANSLATION_STYLES as TRANSLATION_STYLES,
    _filter_path,
    _language_code,
    _output_stem,
    _save_marks,
    stored_marks,
    take_mark,
    apply_same_language_rule as apply_same_language_rule,
    dub_label,
    dub_language,
    dub_subtitles,
    empty_vocal_intervals,
    kept_original,
    length_advice,
    long_lines as long_lines,
    manual_transcript,
    moss_lines,
    rewrite_style_text,
    same_language,
    spoken_language,
    style_text,
    subtitle_lines,
    take_problems,
    timing_problems as timing_problems,
    translation_advice,
    translation_issues as translation_issues,
    unchanged,
)
from .timing import (
    SMART_DELAY as SMART_DELAY,
    SMART_PAUSE,
    TEMPO_WARNING,
    TIMINGS as TIMINGS,
    TIMING_MATCH as TIMING_MATCH,
    TIMING_NATURAL,
    TIMING_SMART,
    Timed,
    atempo_chain,
    slot_end,
    smart_layout,
    smart_note,
)
from .voices import (
    MIN_REFERENCE_SECONDS,
    ORIGINAL_VOICE,
    PIPELINE_COHERE as PIPELINE_COHERE,
    PIPELINE_GEMINI as PIPELINE_GEMINI,
    PIPELINE_GEMINI_TRANSCRIBE as PIPELINE_GEMINI_TRANSCRIBE,
    PIPELINE_LOCAL as PIPELINE_LOCAL,
    PIPELINE_MAI as PIPELINE_MAI,
    PIPELINE_MANUAL as PIPELINE_MANUAL,
    PIPELINE_MOSS as PIPELINE_MOSS,
    PIPELINE_NEMOTRON as PIPELINE_NEMOTRON,
    PIPELINE_ZONOS3 as PIPELINE_ZONOS3,
    PIPELINES as PIPELINES,
    REFERENCE_PAD,
    VOICE_LINE,
    VOICE_MODES as VOICE_MODES,
    VOICE_NEAREST,
    VOICE_OVERLAP,
    _native_words,
    _trimmed,
    clean_lines,
    default_voice_mode,
    nearest_clean,
    overlap_references_available,
    pick_speaker_reference_with_decision,
    session_has_diarization as session_has_diarization,
    session_speakers as session_speakers,
    set_speaker as set_speaker,
    speaker_activity,
    speaker_reference,
    speaker_settings,
    speaker_settings_available as speaker_settings_available,
)
# Transcriptions that need no GPU on this server, so Workshop can run them.
CLOUD_PIPELINES = frozenset({PIPELINE_GEMINI, PIPELINE_GEMINI_TRANSCRIBE, PIPELINE_MAI, PIPELINE_MANUAL})
DEFAULT_TRANSCRIPTION = PIPELINE_COHERE
DEFAULT_TTS_ENGINE = "drama3"
TRANSLATOR_HYMT = "Hy-MT 1.8B (local)"
TRANSLATOR_GEMINI = "Gemini"
TRANSLATORS = (TRANSLATOR_HYMT, TRANSLATOR_GEMINI)
SEPARATOR_MODELS = tuple(tools.layout.SEPARATOR_MODELS)
SOURCE_LANGUAGES = ("Auto-detect", "English", "Chinese", "Cantonese", "Japanese", "Korean", "French", "German",
                    "Spanish", "Portuguese", "Italian", "Russian", "Arabic", "Hindi", "Indonesian", "Thai",
                    "Vietnamese", "Turkish", "Malay", "Dutch", "Polish", "Greek")
# Drama 3 sampling (temperature, top_p, top_k); Soundstage offers the same three.
VOICE_PRESETS = {"Strict": (0.7, 0.7, 30), "Balance": (1.0, 0.9, 0), "Expressive": (2.0, 1.0, 30)}
# Why a line keeps its original voice; the server does not identify the underlying cause.
KEPT_ORIGINAL = "Drama 3 returned no audio; it keeps its original voice"
GEMINI_TRANSLATE_BATCH = 60
# Each fitted take is one ffmpeg run; these many run at once while the dub is laid out.
TIMING_WORKERS = max(1, min(8, os.cpu_count() or 4))
# Hy-MT sees this many earlier lines of the dialogue as background for each line.
CONTEXT_LINES = 2
# Constant bitrate: browsers seek a long variable-bitrate MP3 by estimate and land seconds away
# from the reported time, so the dub would drift from its subtitles after every seek.
PLAYER_MP3 = ("-c:a", "libmp3lame", "-b:a", "128k")
OUTPUT_MP3 = ("-c:a", "libmp3lame", "-b:a", "192k")
# Session key: the separator a Workshop analysis left for Studio's first preview or dub.
SEPARATE_LATER = "separate_later"


# ---------------------------------------------------------------------------
# Requests and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalyzeRequest:
    source: str
    pipeline: str = DEFAULT_TRANSCRIPTION
    target_language: str = "English"
    source_language: str = "Auto-detect"
    translate: bool = True
    translator: str = TRANSLATOR_HYMT
    separate: bool = True
    separator_model: str = "Balanced (BS-Roformer)"
    aligner: bool = True
    merge_gap: float = 0.35
    gemini_model: str = ""
    api_key: str = ""
    ignore_non_speech: bool = True
    notes: str = ""
    # Take the stems and transcript from an earlier analysis of the same file when its settings match.
    reuse: bool = True
    refine_timestamps: bool = True
    # Hy-MT translates each line with the lines before it, numbered, and keeps the last one. Off by default.
    translation_context: bool = False
    # PIPELINE_MANUAL: the chat model's reply, used instead of transcribing.
    manual_reply: str = ""
    # Workshop has no GPU: separation waits for Studio, and Hy-MT leaves its lines untranslated.
    cloud_only: bool = False
    # A name in TRANSLATION_STYLES, or the viewer's own wording.
    style: str = DEFAULT_STYLE
    # With target SAME_LANGUAGE: rewrite every line in ``style`` instead of copying what was said.
    rewrite: bool = False
    # Gemini prompts only, both off by default: shorten lines that would clearly run long, and mark easily
    # misread Chinese characters with pinyin notes for Drama 3.
    shorten_lines: bool = False
    readings: bool = False
    moss_backend: str = ""
    moss_model: str = ""
    drama3_tags: bool = True
    cohere_transcript_mode: str = cohere_transcribe.DEFAULT_TRANSCRIPT_MODE
    cohere_vad: bool = True
    # Speaker diarization (Nemotron 3 Diarization by default, or optional Pyannote) + optional
    # SR-CorrNet overlap separation and WeSpeaker voice identity for transcribe-only engines
    # (Qwen3-ASR and Cohere Transcribe 2.0).
    diarize_speakers: bool = True
    diarization_backend: str = diarization.DEFAULT_BACKEND
    separate_overlaps: bool = False
    match_voices: bool = False
    voice_group: str = ""
    identity_scope: str = ""
    min_speakers: int = 0
    max_speakers: int = 0
    gemini_transcribe_tier: str = gemini_transcribe.DEFAULT_TIER


@dataclass(frozen=True)
class DubRequest:
    session_id: str
    voice_mode: str = VOICE_LINE
    preset: str = "Balance"
    timing: str = TIMING_SMART
    parallel: int = 16
    max_speed: float = 1.35
    speech_volume: float = 100.0
    background_volume: float = 100.0
    keep_original_track: bool = True
    regenerate: tuple[int, ...] = ()
    # Time every subtitle word with Qwen3's aligner; unchanged lines reuse their takes and timing.
    word_timing: bool = True
    tts_engine: str = DEFAULT_TTS_ENGINE
    # When True, lines whose takes fail checks keep their original voice instead of aborting the dub.
    fallback_failed_takes: bool = False
    # When True (and vocals are separated), fill empty gaps between lines with the original vocal stem.
    fill_empty_with_original: bool = False
    # When True, denoise extracted speaker reference clips with Inworld Voice Isolator before TTS cloning
    # while leaving the stereo backing track and original vocals untouched.
    denoise_references: bool = False
    speech_takes: int = 0


@dataclass
class Analysis:
    session: sessions.Session
    message: str


@dataclass
class WordAlignment:
    player: Player
    message: str


@dataclass
class Dub:
    session: sessions.Session
    audio: Path
    video: Path | None
    subtitles: list[Path]
    message: str
    player: Player | None = None


@dataclass
class LinePreview:
    rate: int
    samples: np.ndarray
    message: str


@dataclass
class _Line:
    index: int
    segment: dict
    reference: Path
    transcript: str
    key: str = ""
    take: np.ndarray | None = None
    note: str = ""
    speed: float = 1.0
    timing_problem: str = ""  # Smart timing still found it too long; it is marked for review
    audition: dict | None = None


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def blocking(label: str, work: Callable[[Callable[[str], None]], Any]) -> Iterator[str]:
    """Drama 3's heartbeat runner as status strings; returns ``work(report)``'s result."""
    from h3_app.drama3.serving.speech import run_blocking

    updates = run_blocking(label, work)
    while True:
        try:
            update = next(updates)
        except StopIteration as done:
            return done.value
        yield update.status


def _ffmpeg(arguments: list[str], target: Path, *, timeout: float = 3600, action: str) -> Path:
    partial = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.partial{target.suffix}")
    try:
        process = run_media_process(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments, str(partial)],
                                    timeout=timeout, partial_outputs=(partial,))
        if process.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
            raise H3Error(f"{action} failed: {process.stderr.strip()[-600:] or 'ffmpeg reported no output'}")
        check_cancelled()
        partial.replace(target)
        return target
    finally:
        partial.unlink(missing_ok=True)


def _to_pcm(source: Path, target: Path, *, channels: int = 2, action: str) -> Path:
    return _ffmpeg(["-i", str(source), "-vn", "-ac", str(channels), "-ar", str(RATE), "-c:a", "pcm_s16le"],
                   target, action=action)


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    from h3_app.audio.pcm import resample_audio

    return resample_audio(samples, source_rate, target_rate)


def _language(value: str) -> str:
    return "" if not value or value == "Auto-detect" else value


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS | {".m4v"}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _copy_lines(session: sessions.Session, indices: list[int]) -> None:
    """New text starts as what was said; those lines keep their original audio."""
    keys = {(line["start"], line["speaker"], line["source"])
            for line in (session.segments[i] for i in indices)}

    def apply(latest: sessions.Session) -> None:
        updated = latest.segments
        for line in updated:
            if (line["start"], line["speaker"], line["source"]) in keys:
                if line["translation"] and line["translation"] != line["source"]:
                    for enhanced_key in ("drama3_text",):
                        line.pop(enhanced_key, None)
                line["translation"], line["dub"] = line["source"], False
        latest.segments = updated

    sessions.modify(session, apply)


def _stems(session: sessions.Session, model: str, donor: sessions.Session | None, *, runtime, free_gpu,
           hf_token=None) -> Iterator[str]:
    """Vocals and backing in the session folder: an earlier session's, else separated now."""
    if donor is not None:
        yield "Reusing the separated vocals from an earlier analysis of this file"
        return {key: _link_or_copy(donor.path(key), session.root / f"{key}.wav") for key in ("vocals", "backing")}
    reply = yield from blocking(
        "Separating vocals from the background",
        lambda report: tools.run("separate", {"input": str(session.path("audio")),
                                              "output_dir": str(session.root / "stems"), "model": model},
                                 runtime, free_gpu=free_gpu, hf_token=hf_token, report=report))
    stems = {key: _to_pcm(Path(reply[key]), session.root / f"{key}.wav", action=f"Saving the {key} stem")
             for key in ("vocals", "backing")}
    shutil.rmtree(session.root / "stems", ignore_errors=True)  # converted copies replace the raw stems
    shutil.rmtree(session.root / "references", ignore_errors=True)  # drop any pre-separation reference clips
    shutil.rmtree(session.root / "references_denoised", ignore_errors=True)
    return stems


def _open_source(request: AnalyzeRequest, *, manual: dict | None = None, runtime, free_gpu,
                 hf_token=None) -> Iterator[str]:
    """A new session with the soundtrack and, when asked for, its stems.

    Returns the session, earlier sessions of the same file and what was reused from them.
    """
    yield "Preparing the source"
    session = sessions.create(runtime, request.source, video=is_video(request.source))
    session.data.update(pipeline=request.pipeline, target_language=str(request.target_language or "").strip(),
                        source_language=_language(request.source_language))
    yield "Extracting the soundtrack"
    audio = _to_pcm(session.path("source"), session.root / "audio.wav", action="Extracting the soundtrack")
    session.set_file("audio", audio)
    session.data["duration"] = round(probe_audio_seconds(audio) or 0.0, 3)
    session.save()
    if manual is not None and session.data["duration"] and manual["segments"][-1]["start"] >= session.data["duration"]:
        raise H3Error(f"The reply's last line starts at {segment_tools.format_time(manual['segments'][-1]['start'])}, "
                      "past the end of this source. Was it made from this file's audio?")
    earlier = sessions.same_source(session) if request.reuse else []
    reused = []
    if request.separate:
        donor = _earlier_stems(earlier, request.separator_model)
        if donor is None and request.cloud_only:
            yield "Leaving vocal separation for Studio"
            session.data[SEPARATE_LATER] = request.separator_model
        else:
            stems = yield from _stems(session, request.separator_model, donor, runtime=runtime, free_gpu=free_gpu,
                                      hf_token=hf_token)
            for key, path in stems.items():
                session.set_file(key, path)
            session.data["separator_model"] = request.separator_model
            if donor is not None:
                reused.append("separated vocals")
        session.save()
    return session, earlier, reused


def _speech_mp3(session: sessions.Session, *, action: str = "Preparing audio for Gemini") -> Path:
    return _ffmpeg(["-i", str(session.speech_audio), "-ac", "1", "-c:a", "libmp3lame", "-b:a", "96k"],
                   session.root / "speech.mp3", action=action)


def prepare_speech(request: AnalyzeRequest, *, runtime, free_gpu, hf_token=None) -> Iterator[str | Path]:
    """The audio to attach in a chat model, ending in its path.

    Its stems stay in a session of their own, which the analysis of this file then reuses.
    """
    session, _earlier, _reused = yield from _open_source(request, runtime=runtime, free_gpu=free_gpu,
                                                         hf_token=hf_token)
    yield _speech_mp3(session)


def finish_separation(session: sessions.Session, *, runtime, free_gpu, hf_token=None) -> Iterator[str]:
    """Separate what a Workshop analysis left for Studio, keeping the lines edited since."""
    model = session.data.get(SEPARATE_LATER)
    if not model:
        return
    stems = yield from _stems(session, model, _earlier_stems(sessions.same_source(session), model),
                              runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    shutil.rmtree(session.root / "references", ignore_errors=True)
    shutil.rmtree(session.root / "references_denoised", ignore_errors=True)

    def apply(latest: sessions.Session) -> None:
        for key, path in stems.items():
            latest.set_file(key, path)
        latest.data["separator_model"] = model
        latest.data.pop(SEPARATE_LATER, None)

    sessions.modify(session, apply)


def analysis_requires_gpu(values) -> bool:
    """Classify the page and Gradio analyze_source inputs, including optional local steps."""
    if len(values) == 6:  # prepare_speech only extracts audio unless stems were requested.
        return bool(values[2])
    if len(values) < 21:
        return True
    separate, transcription = values[2], values[4]
    if separate or transcription not in CLOUD_PIPELINES:
        return True
    same_language = str(values[6]).strip() == SAME_LANGUAGE
    translate = bool(values[20]) if same_language else bool(values[7]) and transcription != PIPELINE_MANUAL
    return translate and values[8] != TRANSLATOR_GEMINI


def _split_zonos3_dubbing_turn(start_t: float, end_t: float, text: str) -> list[dict[str, Any]]:
    """Split a speaker turn into sentence-sized dubbing cues before forced word alignment.

    Unlike `tools_worker.proportional_lines` (which re-merges consecutive sentences up to 90 chars,
    lumping 3–5 CJK sentences / ~20 s into one cue), this keeps one sentence per dubbing cue
    (merging only <= 3-char lead-in interjections like "あ。" or "Oh." and splitting unpunctuated
    run-on clauses at commas past 42 CJK chars or 95 Latin chars).
    """
    raw = " ".join(str(text or "").split()).strip()
    if not raw:
        return []
    is_cjk = bool(tools_worker.CJK.search(raw))
    max_clause_chars = 42 if is_cjk else 95

    raw_sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?;。！？；…])\s*", raw)
        if part.strip()
    ]
    pieces: list[str] = []
    for sent in raw_sentences:
        if len(sent) <= max_clause_chars:
            pieces.append(sent)
            continue
        sub_clauses = [p.strip() for p in re.split(r"(?<=[,，、])\s*", sent) if p.strip()]
        buf = ""
        for sub in sub_clauses:
            candidate = tools_worker.join_words([buf, sub]) if buf else sub
            if buf and len(candidate) > max_clause_chars:
                pieces.append(buf)
                buf = sub
            else:
                buf = candidate
        if buf:
            pieces.append(buf)

    merged: list[str] = []
    carry = ""
    for piece in pieces:
        if carry:
            piece = tools_worker.join_words([carry, piece])
            carry = ""
        stripped_punct = re.sub(r"[\s,.!?;:，。、！？；：…]+", "", piece)
        if len(stripped_punct) <= (2 if is_cjk else 3):
            carry = piece
        else:
            merged.append(piece)
    if carry:
        if merged:
            merged[-1] = tools_worker.join_words([merged[-1], carry])
        else:
            merged.append(carry)

    total_w = sum(max(1, len(g)) for g in merged) or 1
    out: list[dict[str, Any]] = []
    cursor = float(start_t)
    span = max(0.0, float(end_t) - float(start_t))
    for idx, group in enumerate(merged):
        stop = float(end_t) if idx == len(merged) - 1 else min(float(end_t), cursor + span * max(1, len(group)) / total_w)
        out.append({"start": round(cursor, 3), "end": round(stop, 3), "text": group})
        cursor = stop
    return out


def analyze(request: AnalyzeRequest, *, runtime, free_gpu, hf_token=None) -> Iterator[str | Analysis]:
    if request.pipeline not in PIPELINES:
        raise H3Error(f"Unknown transcription pipeline: {request.pipeline}")
    if request.cloud_only and request.pipeline not in CLOUD_PIPELINES:
        raise H3Error("Workshop analyzes with Gemini, Gemini Transcribe 1, MAI Transcribe 2.5, or a pasted reply; "
                      "open this project in Studio for the others.")
    target_language = str(request.target_language or "").strip()
    same = target_language == SAME_LANGUAGE
    if request.translate and not target_language:
        raise H3Error("Choose the language to dub into.")
    if request.refine_timestamps and request.pipeline == PIPELINE_LOCAL and not request.aligner:
        raise H3Error("Enable Qwen3 word timing before refining it with Align.")
    if request.pipeline == PIPELINE_NEMOTRON:
        nemotron.require_supported()
    if request.pipeline == PIPELINE_COHERE:
        cohere_transcribe.resolve_language(_language(request.source_language))
        cohere_transcribe.normalize_transcript_mode(request.cohere_transcript_mode)
    if request.pipeline == PIPELINE_MAI:
        mai_transcribe.api_key()
    if request.pipeline == PIPELINE_GEMINI_TRANSCRIBE:
        gemini_transcribe.api_key(request.gemini_transcribe_tier, request.api_key)
    key = _transcript_key(request)
    manual = manual_transcript(request.manual_reply) if request.pipeline == PIPELINE_MANUAL else None
    session, earlier, reused = yield from _open_source(request, manual=manual, runtime=runtime, free_gpu=free_gpu,
                                                       hf_token=hf_token)
    transcript = _earlier_transcript(earlier, key)
    speech = session.speech_audio
    groups = []
    if transcript is not None:
        yield "Reusing the transcript from an earlier analysis of this file"
        reused.append("transcript")
    elif request.pipeline == PIPELINE_COHERE:
        upload = _ffmpeg(["-i", str(speech), "-ac", "1", "-ar", str(cohere_transcribe.SAMPLE_RATE), "-c:a", "pcm_s16le"],
                         session.root / "speech-cohere-16k.wav", action="Preparing audio for Cohere Transcribe 2.0")
        try:
            transcript = yield from blocking(
                "Transcribing speech with Cohere Transcribe 2.0",
                lambda report: cohere_transcribe.transcribe_for_dubbing(
                    runtime,
                    upload,
                    language=_language(request.source_language),
                    transcript_mode=request.cohere_transcript_mode,
                    use_vad=bool(request.cohere_vad),
                    merge_gap=float(request.merge_gap),
                    free_gpu=free_gpu,
                    hf_token=hf_token,
                    report=report,
                ),
            )
        finally:
            upload.unlink(missing_ok=True)
        groups = transcript.pop("groups", [])
    elif request.pipeline == PIPELINE_ZONOS3:
        from h3_app.audio import align as audio_align
        from h3_app.audio import transcribe as audio_transcribe
        from h3_app.audio.zonos3_script import strip_speech_tags

        res = yield from blocking(
            "Transcribing and separating speakers with ZONOS3-Small",
            lambda report: audio_transcribe.transcribe_audio(
                speech,
                runtime,
                engine=audio_transcribe.ASR_ZONOS3,
                language=_language(request.source_language),
                align_words=False,
                zonos3_speaker_labels=True,
                zonos3_audio_tags=False,
                zonos3_translate_to="",
                zonos3_instructions="",
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            ),
        )
        raw_lines: list[dict[str, Any]] = []
        for seg in res.segments:
            src_raw = str(seg.get("source_text") or seg.get("text") or "").strip()
            if not src_raw:
                continue
            clean_src = strip_speech_tags(src_raw) or src_raw
            spk = str(seg.get("speaker") or "speaker1").strip() or "speaker1"
            start_t = float(seg.get("start", 0.0))
            end_t = float(seg.get("end", 0.0))
            # Split multi-sentence speaker turns at sentence boundaries so Dubbing gets
            # natural 1-sentence cues (even in CJK where 90 chars spans 3–5 sentences),
            # then run forced alignment for exact per-line timestamps.
            parts = _split_zonos3_dubbing_turn(start_t, end_t, clean_src)
            for part in parts:
                part_text = str(part.get("text") or "").strip()
                if not part_text:
                    continue
                raw_lines.append({
                    "start": float(part.get("start", start_t)),
                    "end": float(part.get("end", end_t)),
                    "speaker": spk,
                    "source": part_text,
                    "translation": "",
                })
        aligned_words_out: list[dict[str, Any]] = []
        if raw_lines:
            alignable = [
                (idx, line["source"])
                for idx, line in enumerate(raw_lines)
                if any(ch.isalnum() for ch in line["source"])
            ]
            if alignable:
                # ZONOS3-Small ASR does not emit timestamps; run forced alignment on the
                # original-language sentence lines so dubbing timing and speaker reference clips are accurate.
                try:
                    def _align_zonos3_turns(report):
                        src_lines = [txt for _, txt in alignable]
                        lang_hint = _language(request.source_language) or str(res.language or "")
                        try:
                            return audio_align.align_audio_words(
                                speech,
                                src_lines,
                                runtime,
                                language=lang_hint,
                                refine_boundaries=bool(request.refine_timestamps),
                                free_gpu=free_gpu,
                                hf_token=hf_token,
                                report=report,
                            )
                        except H3Error:
                            if not request.refine_timestamps:
                                raise
                            return audio_align.align_audio_words(
                                speech,
                                src_lines,
                                runtime,
                                language=lang_hint,
                                refine_boundaries=False,
                                free_gpu=free_gpu,
                                hf_token=hf_token,
                                report=report,
                            )

                    aligned = yield from blocking(
                        "Aligning ZONOS3-Small transcript timestamps",
                        _align_zonos3_turns,
                    )
                    if aligned and len(aligned.lines) == len(alignable):
                        for (line_idx, _), entry in zip(alignable, aligned.lines):
                            line = raw_lines[line_idx]
                            s_t = float(entry.get("start", line["start"]))
                            e_t = float(entry.get("end", line["end"]))
                            if e_t > s_t:
                                line["start"] = round(s_t, 3)
                                line["end"] = round(e_t, 3)
                            for w in entry.get("words") or ():
                                if isinstance(w, dict) and str(w.get("text") or "").strip():
                                    aligned_words_out.append({
                                        "text": str(w["text"]),
                                        "start": float(w.get("start", s_t)),
                                        "end": float(w.get("end", e_t)),
                                        "speaker": line["speaker"],
                                    })
                except Exception as exc:
                    yield f"Timestamp alignment skipped ({exc}); using proportional turn timing"
        normalized_lines = segment_tools.normalize(raw_lines)
        if not normalized_lines:
            raise H3Error("No speech was found in this source.")
        transcript = {
            "segments": normalized_lines,
            "speakers": {spk: "" for spk in dict.fromkeys(s["speaker"] for s in normalized_lines)},
            "language": str(res.language or _language(request.source_language) or ""),
            **({"words": aligned_words_out} if aligned_words_out else {}),
        }
    elif request.pipeline == PIPELINE_MOSS:
        duration = float(session.data.get("duration") or 0.0)
        found = yield from blocking(
            "Finding speakers and transcribing with MOSS",
            lambda report: moss.transcribe(runtime, speech, duration=duration, free_gpu=free_gpu,
                                           hf_token=hf_token, report=report, backend=request.moss_backend,
                                           model=request.moss_model))
        found = moss_lines(found)
        if not found:
            raise H3Error("No speech was found in this source.")
        transcript = {"segments": found, "speakers": {speaker: "" for speaker in
                                                      dict.fromkeys(s["speaker"] for s in found)}}
    elif request.pipeline == PIPELINE_NEMOTRON:
        duration = float(session.data.get("duration") or 0.0)
        upload = _ffmpeg(["-i", str(speech), "-ac", "1", "-ar", str(nemotron.UPLOAD_RATE), "-c:a", "pcm_s16le"],
                         session.root / "speech-16k.wav", action="Preparing audio for Nemotron")
        try:
            found = yield from blocking(
                "Finding speakers, words and overlaps with Nemotron",
                lambda report: nemotron.transcribe(runtime, upload, duration=duration, free_gpu=free_gpu,
                                                   hf_token=hf_token, report=report))
        finally:
            upload.unlink(missing_ok=True)
        # The words and who spoke when stay with the transcript: edits never change what was heard.
        transcript = {**found, "speakers": {speaker: "" for speaker in
                                            dict.fromkeys(s["speaker"] for s in found["segments"])}}
    elif request.pipeline == PIPELINE_MANUAL:
        yield "Reading the pasted reply"
        transcript = manual
    elif request.pipeline == PIPELINE_MAI:
        duration = float(session.data.get("duration") or 0.0)
        upload = _speech_mp3(session, action="Preparing audio for MAI Transcribe 2.5")
        transcript = yield from blocking(
            "Finding speakers and word timings with MAI Transcribe 2.5",
            lambda _report: mai_transcribe.transcribe(
                upload,
                duration=duration,
                source_language=_language(request.source_language),
            ),
        )
    elif request.pipeline == PIPELINE_GEMINI_TRANSCRIBE:
        duration = float(session.data.get("duration") or 0.0)
        resolved_tier = gemini_transcribe.normalize_tier(request.gemini_transcribe_tier)
        upload = _speech_mp3(session, action="Preparing audio for Gemini Transcribe 1")
        transcript = yield from blocking(
            f"Finding speakers and word timings with Gemini Transcribe 1 ({resolved_tier})",
            lambda _report: gemini_transcribe.transcribe(
                upload,
                tier=resolved_tier,
                duration=duration,
                source_language=_language(request.source_language),
                api_key_override=request.api_key,
            ),
        )
    elif request.pipeline == PIPELINE_GEMINI:
        upload = _speech_mp3(session)
        transcript = yield from blocking(
            f"Transcribing{' and translating' if request.translate and not same else ''} with "
            f"{request.gemini_model}",
            lambda _report: gemini.transcribe(upload, model=request.gemini_model, api_key=request.api_key,
                                              target_language=target_language,
                                              translate=request.translate and not same,
                                              ignore_non_speech=request.ignore_non_speech,
                                              notes=request.notes, style=style_text(request.style),
                                              shorten=request.shorten_lines, readings=request.readings,
                                              drama3_tags=request.drama3_tags))
    else:
        reply = yield from blocking(
            "Finding speech and transcribing with Qwen3-ASR",
            lambda report: tools.run("transcribe", {"audio": str(speech), "language": _language(
                request.source_language) or None, "aligner": bool(request.aligner),
                "merge_gap": float(request.merge_gap),
                "word_details": bool(request.refine_timestamps or request.diarize_speakers)},
                runtime, free_gpu=free_gpu, hf_token=hf_token,
                report=report))
        if not reply.get("segments"):
            raise H3Error("No speech was found in this source.")
        groups = reply.get("groups") or []
        transcript = {
            "segments": segment_tools.normalize({"start": s["start"], "end": s["end"], "source": s["text"]}
                                                for s in reply["segments"]),
            "speakers": {segment_tools.DEFAULT_SPEAKER: "Single voice (local transcription)"},
            "language": reply.get("language") or "",
        }
        if request.diarize_speakers:
            qwen_words = [
                {
                    "text": str(w["text"]),
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "speaker": segment_tools.DEFAULT_SPEAKER,
                }
                for group in groups
                for w in (group.get("words") or ())
                if isinstance(w, dict) and str(w.get("text") or "").strip()
            ]
            if qwen_words:
                transcript["words"] = qwen_words
    if request.refine_timestamps and request.pipeline in {PIPELINE_LOCAL, PIPELINE_COHERE} and "refinement" not in transcript:
        transcript = yield from _refine_timestamps(
            session, transcript, groups, runtime=runtime)
    if request.diarize_speakers and request.pipeline in {PIPELINE_LOCAL, PIPELINE_COHERE} and "diarization" not in transcript:
        asr_engine = "cohere" if request.pipeline == PIPELINE_COHERE else "qwen"
        diar_backend = diarization.normalize_backend(request.diarization_backend)
        diar_name = diarization.backend_label(diar_backend)
        transcript = yield from blocking(
            f"Detecting speakers and matching voices with {diar_name} & WeSpeaker"
            if request.match_voices else f"Detecting speakers and overlaps with {diar_name}",
            lambda report: diarization.apply_diarization_and_identity(
                speech,
                transcript,
                asr_engine=asr_engine,
                language=_language(request.source_language) or str(transcript.get("language") or ""),
                cohere_transcript_mode=request.cohere_transcript_mode,
                backend=diar_backend,
                separate_overlaps=bool(request.separate_overlaps),
                match_voices=bool(request.match_voices),
                voice_group=str(request.voice_group or ""),
                identity_scope=str(request.identity_scope or ""),
                min_speakers=int(request.min_speakers or 0),
                max_speakers=int(request.max_speakers or 0),
                runtime=runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            ),
        )
    if "overlaps" in transcript:
        transcript = dict(transcript)
        raw = transcript.pop("overlaps")
        speakers = set(transcript["speakers"]) | {line["speaker"] for line in transcript["segments"]}
        validated = segment_tools.transcript_overlaps(raw, speakers, session.data.get("duration") or 0.0)
        if validated or not raw:
            transcript["overlaps"] = validated
    # Kept as transcribed, before edits and later translations, for the next analysis of this file.
    session.data["transcript"] = {**transcript, "key": key}
    session.segments, session.data["speakers"] = transcript["segments"], dict(transcript["speakers"])
    if transcript.get("language") and not session.data.get("source_language"):
        session.data["source_language"] = transcript["language"]
    if same:
        session.data.update(rewrite=bool(request.rewrite),
                            rewrite_style=str(request.style or "").strip() if request.rewrite else "")
    session.save()
    if same:
        yield from _same_language_lines(session, request, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    # A pasted reply calls no model, so it needs no key: lines it left empty wait in Review lines.
    elif request.translate and request.pipeline != PIPELINE_MANUAL:
        # Gemini may already have translated; the translator fills every line still without one.
        missing = [i for i, s in enumerate(session.segments) if s["source"] and not s["translation"]]
        if missing and (request.translator == TRANSLATOR_GEMINI or not request.cloud_only):
            yield from _translate(session, missing, request, runtime=runtime, free_gpu=free_gpu,
                                  hf_token=hf_token)
    count = len(session.segments)
    speakers = len({s["speaker"] for s in session.segments})
    translated = sum(bool(s["translation"]) for s in session.segments)
    if same:
        edited = sum(bool(s.get("dub", True)) and bool(s["translation"]) for s in session.segments)
        message = (f"Found {count} line(s) from {speakers} speaker(s); "
                   + (f"rewrote them, {edited} changed. " if request.rewrite else "copied them as said. ")
                   + "Edit lines to change them; only edited lines are voiced.")
    else:
        message = (f"Found {count} line(s) from {speakers} speaker(s); {translated} translated into "
                   f"{target_language or 'nothing yet'}. Review the lines, then dub.")
    if reused:
        message += (f" Reused the {' and '.join(reused)} from an earlier analysis of this file; untick "
                    "Reuse earlier results to redo them.")
    if transcript.get("refinement"):
        message += " " + transcript["refinement"]["summary"]
    if isinstance(transcript.get("diarization"), dict) and transcript["diarization"].get("summary"):
        message += " " + transcript["diarization"]["summary"]
    if session.data.get(SEPARATE_LATER):
        message += " Studio separates the vocals before the first preview or dub."
    yield Analysis(session, message + translation_advice(session.segments) + length_advice(session.segments))


def _transcript_key(request: AnalyzeRequest) -> str:
    """The settings a transcript depends on, beyond the source file itself."""
    settings: dict[str, Any] = {"pipeline": request.pipeline,
                                "separator": request.separator_model if request.separate else ""}
    if request.pipeline == PIPELINE_LOCAL and request.refine_timestamps:
        settings.update(refinement=refinement.REVISION, language=_language(request.source_language))
    if request.pipeline == PIPELINE_MOSS:
        settings.update(model=moss.resolve_model(request.moss_model).identity)
        backend = moss.resolve_backend(request.moss_backend)
        if backend != moss.BACKEND_MOSS_SERVE:
            settings["backend"] = backend
    elif request.pipeline == PIPELINE_ZONOS3:
        settings.update(
            language=_language(request.source_language),
            aligned=True,
            refine_timestamps=bool(request.refine_timestamps),
            revision=3,
        )
    elif request.pipeline == PIPELINE_NEMOTRON:
        settings.update(model=nemotron.MODEL_REPO)
    elif request.pipeline == PIPELINE_COHERE:
        settings.update(
            model=cohere_transcribe.MODEL_REPO,
            language=_language(request.source_language),
            transcript_mode=cohere_transcribe.normalize_transcript_mode(request.cohere_transcript_mode),
            vad=bool(request.cohere_vad),
        )
        if request.cohere_vad:
            settings["merge_gap"] = round(float(request.merge_gap), 3)
        if request.refine_timestamps:
            settings["refinement"] = refinement.REVISION
    elif request.pipeline == PIPELINE_MAI:
        settings.update(
            model=mai_transcribe.MODEL,
            language=_language(request.source_language),
            diarization=True,
            timestamps="word",
        )
    elif request.pipeline == PIPELINE_GEMINI_TRANSCRIBE:
        settings.update(
            model=gemini_transcribe.MODEL,
            language=_language(request.source_language),
            diarization=True,
            timestamps="word",
        )
    elif request.pipeline == PIPELINE_GEMINI:
        # Gemini translates as it transcribes, except when the language stays the same.
        translating = request.translate and str(request.target_language or "").strip() != SAME_LANGUAGE
        settings.update(model=request.gemini_model, prompt_revision=gemini.TRANSCRIBE_PROMPT_REVISION,
                        ignore_non_speech=bool(request.ignore_non_speech),
                        target=str(request.target_language or "").strip() if translating else "")
        if translating and str(request.notes or "").strip():
            settings["notes"] = str(request.notes).strip()
        # Precise adds nothing, so transcripts from before styles stay reusable.
        if translating and style_text(request.style) != style_text(DEFAULT_STYLE):
            settings["style"] = style_text(request.style)
        # Added only when on, so transcripts from before these options stay reusable.
        if translating and request.shorten_lines:
            settings["shorten"] = True
        if translating and request.readings:
            settings["readings"] = True
        if request.drama3_tags and (translating or str(request.target_language or "").strip() == SAME_LANGUAGE):
            settings["drama3_tags"] = True
    elif request.pipeline == PIPELINE_MANUAL:
        settings.update(reply=hashlib.sha256(str(request.manual_reply).encode("utf-8")).hexdigest())
    else:
        settings.update(language=_language(request.source_language), aligner=bool(request.aligner),
                        merge_gap=round(float(request.merge_gap), 3))
    if request.diarize_speakers and request.pipeline in {PIPELINE_LOCAL, PIPELINE_COHERE}:
        diar_backend = diarization.normalize_backend(request.diarization_backend)
        settings["diarize_speakers"] = diarization.REVISION
        settings["diarization_backend"] = diar_backend
        if request.separate_overlaps:
            settings["separate_overlaps"] = True
        if request.match_voices:
            settings["match_voices"] = True
            settings["voice_group"] = str(request.voice_group or "").strip()
            settings["identity_scope"] = diarization.normalize_scope(request.identity_scope)
    return json.dumps(settings, sort_keys=True)


def _refine_timestamps(session, transcript, groups, *, runtime):
    """Preserve the baseline and per-word evidence; any failed group keeps its original line cuts."""
    baseline = transcript["segments"]
    audit = {"revision": refinement.REVISION, "original_segments": baseline, "groups": [
        {"start": group["start"], "end": group["end"], "language": group.get("language", ""),
         "original_words": group.get("words", []), "status": "original"} for group in groups]}
    try:
        refinement.check_runtime()
        if not groups:
            raise H3Error("The transcription returned no acoustic word timings to refine.")
        group_lines = segment_tools.normalize({**line, "source": line["text"]}
                                              for group in groups for line in group["lines"])
        if group_lines != baseline:
            raise H3Error("The word-timing groups do not match the original transcript lines.")
        for group in groups:
            group["language_code"] = refinement.language_code(group.get("language"))
        if not any(group["language_code"] and group.get("words") for group in groups):
            raise H3Error("No speech group has acoustic word timing in one of Align's supported languages.")
        results = yield from blocking(
            "Refining speech boundaries with Align",
            lambda report: refinement.refine(session.speech_audio, groups, tools_worker.models_root(
                runtime.comfy_dir / "models"), timeout=runtime.generation_timeout, report=report))
        if not isinstance(results, list) or len(results) != len(groups):
            raise H3Error("Align returned invalid speech groups.")
        lines, refined_words, accepted, corrected = [], [], 0, 0
        for index, (group, result) in enumerate(zip(groups, results)):
            try:
                parts, evidence = refinement.apply_group(group, result, session.data["duration"])
                accepted += 1
                corrected += evidence["status"] == "refined"
                group_words = evidence.get("words") or group.get("words") or []
            except (ValueError, KeyError, TypeError) as exc:
                parts = group["lines"]
                evidence = {"status": "original", "error": str(exc), "original_words": group.get("words", [])}
                group_words = group.get("words") or []
            lines += [{**part, "source": part["text"]} for part in parts]
            refined_words += [
                {
                    "text": str(w["text"]),
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "speaker": str(w.get("speaker") or segment_tools.DEFAULT_SPEAKER),
                }
                for w in group_words
                if isinstance(w, dict) and str(w.get("text") or "").strip()
            ]
            audit["groups"][index].update(evidence)
        updated = {**transcript, "segments": segment_tools.normalize(lines)}
        if "words" in transcript and refined_words:
            updated["words"] = refined_words
        transcript = updated
        audit["summary"] = (f"Used acoustic word timing for {accepted}/{len(groups)} speech groups "
                            f"({corrected} refined by Align); the others kept their original cuts.")
    except (H3Error, OSError, ValueError) as exc:
        audit["summary"] = f"Align refinement skipped; original timing kept. {exc}"
    return {**transcript, "refinement": audit}


def _earlier_stems(earlier: list[sessions.Session], model: str) -> sessions.Session | None:
    """The latest earlier session whose stems came from ``model`` and are still on disk."""
    for candidate in earlier:
        paths = [candidate.path(key) for key in ("vocals", "backing")]
        if candidate.data.get("separator_model") == model and all(path and path.is_file() for path in paths):
            return candidate
    return None


def _earlier_transcript(earlier: list[sessions.Session], key: str) -> dict | None:
    for candidate in earlier:
        transcript = candidate.data.get("transcript")
        if isinstance(transcript, dict) and transcript.get("key") == key and transcript.get("segments"):
            return transcript
    return None


def _link_or_copy(source: Path, target: Path) -> Path:
    """Share a finished stem with a hard link (stems are never rewritten), else copy it."""
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


def _language_options(session, target, style):
    if target == SAME_LANGUAGE:
        return {"language": spoken_language(session), "style": rewrite_style_text(style)}
    return {"target_language": target, "source_language": session.data.get("source_language", ""),
            "style": style_text(style)}


def _translate(session: sessions.Session, indices: list[int], request, *, runtime, free_gpu,
               hf_token=None) -> Iterator[str]:
    lines = session.segments
    texts = [lines[i]["source"] for i in indices]
    target = session.data.get("target_language") or request.target_language
    rewrite = target == SAME_LANGUAGE
    options = _language_options(session, target, request.style)
    if request.translator == TRANSLATOR_GEMINI:
        generate = gemini.rewrite if rewrite else gemini.translate
        action = "Rewriting" if rewrite else "Translating"
        seconds = [lines[i]["end"] - lines[i]["start"] for i in indices]
        translated = []
        for first in range(0, len(texts), GEMINI_TRANSLATE_BATCH):
            batch = texts[first:first + GEMINI_TRANSLATE_BATCH]
            translated += yield from blocking(
                f"{action} lines {first + 1}-{first + len(batch)} of {len(texts)} with Gemini",
                lambda _report, batch=batch, first=first: generate(
                    batch, model=request.gemini_model, api_key=request.api_key, notes=request.notes,
                    seconds=seconds[first:first + len(batch)], shorten=request.shorten_lines,
                    readings=request.readings, **options))
    else:
        contexts = [""] * len(texts)
        if rewrite:
            language = options["language"] or "the same language"
            status = f"Rewriting {len(texts)} line(s) with Hy-MT (experimental)"
        else:
            language = target
            status = f"Translating {len(texts)} line(s) into {target} with Hy-MT"
            if request.translation_context:
                contexts = ["\n".join(s["source"] for s in lines[max(0, i - CONTEXT_LINES):i] if s["source"])
                            for i in indices]
        reply = yield from blocking(status, lambda report: tools.run(
            "translate", {"texts": texts, "contexts": contexts, "target_language": language,
                          "notes": request.notes, "style": options["style"]},
            runtime, free_gpu=free_gpu, hf_token=hf_token, report=report))
        translated = reply["texts"]
    _save_translations(session, {_translation_key(i, lines[i]): text for i, text in zip(indices, translated)}, target)


def _same_language_lines(session: sessions.Session, request, *, runtime, free_gpu,
                         hf_token=None) -> Iterator[str]:
    """Fill each line's new text: a copy of what was said, or a rewrite."""
    indices = [i for i, s in enumerate(session.segments) if s["source"]]
    if request.rewrite and (request.translator == TRANSLATOR_GEMINI or not request.cloud_only):
        yield from _translate(session, indices, request, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    else:
        # Workshop has no Hy-MT: there the lines start as said, to rewrite in Studio or by hand.
        yield "Copying the lines as said"
        _copy_lines(session, indices)


def _source_identity(line: dict) -> tuple:
    return line["start"], line["speaker"], line["source"]


def _translation_key(index: int, line: dict) -> tuple:
    return (index, *_source_identity(line))


def _save_translations(session: sessions.Session, results: dict, target: str) -> int:
    """Match each result to one line, preferring its old position; skip ambiguous matches."""
    applied = 0

    def apply(latest: sessions.Session) -> None:
        nonlocal applied
        updated = latest.segments
        for line, text in segment_tools.matching_updates(updated, results, _source_identity):
            if line["translation"] != text:
                for enhanced_key in ("drama3_text",):
                    line.pop(enhanced_key, None)
            line["translation"] = text
            if target == SAME_LANGUAGE:
                line["dub"] = bool(text.strip()) and not unchanged(line)
            applied += 1
        latest.segments = updated
        latest.data["target_language"] = target

    sessions.modify(session, apply)
    return applied


def _save_rich_line_updates(
    session: sessions.Session,
    results: dict,
    target: str,
    *,
    enhance_only: bool = False,
) -> tuple[int, int, int]:
    """Save translation and/or Drama 3 fields onto matched lines.

    Returns ``(applied_count, drama3_count, rejected_drama3_count)``.
    """
    from . import enhance as dub_enhance

    applied = 0
    drama3_saved = 0
    rejected_drama3 = 0

    def apply(latest: sessions.Session) -> None:
        nonlocal applied, drama3_saved, rejected_drama3
        updated = latest.segments
        for line, entry in segment_tools.matching_updates(updated, results, _source_identity):
            if enhance_only:
                raw_d3 = entry.get("drama3_text")
                if raw_d3 is None:
                    raw_d3 = entry.get("translation") or ""
                plain = line.get("translation") or ""
                if not plain:
                    continue
                cleaned = dub_enhance.clean_drama3_text(raw_d3, plain_fallback=plain, verify_words=True)
                if cleaned:
                    line["drama3_text"] = cleaned
                    drama3_saved += 1
                elif str(raw_d3 or "").strip():
                    rejected_drama3 += 1
                    line["drama3_text"] = plain
                else:
                    continue
                if target == SAME_LANGUAGE and unchanged(line):
                    line["dub"] = True
                applied += 1
                continue

            raw_d3 = entry.get("drama3_text")
            plain = entry.get("translation") or ""
            if not plain and raw_d3:
                plain = dub_enhance.strip_drama3_to_plain(raw_d3)
            if not plain:
                continue
            changed = line["translation"] != plain
            if changed:
                for enhanced_key in ("drama3_text",):
                    line.pop(enhanced_key, None)
            line["translation"] = plain
            has_tags = False
            if raw_d3 is not None:
                cleaned = dub_enhance.clean_drama3_text(raw_d3, plain_fallback=plain, verify_words=True)
                if cleaned:
                    line["drama3_text"] = cleaned
                    drama3_saved += 1
                    has_tags = True
                elif str(raw_d3).strip():
                    rejected_drama3 += 1
                    line.pop("drama3_text", None)
            if target == SAME_LANGUAGE:
                line["dub"] = bool(plain.strip()) and (not unchanged(line) or has_tags)
            applied += 1
        latest.segments = updated
        if not enhance_only and target:
            latest.data["target_language"] = target

    sessions.modify(session, apply)
    return applied, drama3_saved, rejected_drama3


def translation_request(session: sessions.Session, indices: list[int] | None, target_language: str,
                        notes: str = "", style: str = DEFAULT_STYLE, *, shorten: bool = False,
                        readings: bool = False, mode: str = "translate",
                        drama3_tags: bool = False) -> tuple[str, dict]:
    """A prompt to copy for these lines (all without a choice), and what its reply will answer.

    ``mode`` is ``"translate"`` (fresh translation/rewrite), ``"refine"`` (polish existing
    translations against their originals), or ``"enhance"`` (add Drama 3 cues/tags while keeping
    existing translations verbatim). ``drama3_tags`` includes Drama 3 cue/tag markup in the reply.
    The answer is matched to the lines by that record, so edits made meanwhile cannot misplace it.
    """
    from . import enhance as dub_enhance

    lines = session.segments
    resolved_mode = str(mode or "translate").strip().lower()
    if resolved_mode not in ("translate", "refine", "enhance"):
        resolved_mode = "translate"
    target = str(target_language or "").strip() or session.data.get("target_language") or ""
    pool = range(len(lines)) if indices is None else indices

    if resolved_mode == "enhance":
        chosen = [i for i in pool if 0 <= i < len(lines) and str(lines[i].get("translation") or "").strip()]
        if not chosen:
            raise H3Error("Translate the selected line(s) first before adding Drama 3 tags.")
        prompt = dub_enhance.drama3_manual_prompt(
            lines,
            chosen,
            target_language=dub_language(session),
            speakers_desc=session.data.get("speakers") or {},
            same=same_language(session),
        )
        return prompt, {
            "session": session.id,
            "target": target or session.data.get("target_language") or "",
            "mode": "enhance",
            "drama3_tags": True,
            "lines": [list(_translation_key(i, lines[i])) for i in chosen],
        }

    if resolved_mode == "refine":
        chosen = [
            i
            for i in pool
            if 0 <= i < len(lines) and (str(lines[i].get("source") or "").strip() or str(lines[i].get("translation") or "").strip())
        ]
        if not chosen:
            raise H3Error("No line has text to refine.")
        if not target:
            raise H3Error("Choose the language to dub into.")
        sources = [lines[i]["source"] for i in chosen]
        translations = [lines[i]["translation"] for i in chosen]
        speakers = [lines[i]["speaker"] for i in chosen]
        seconds = [lines[i]["end"] - lines[i]["start"] for i in chosen]
        prompt = gemini.refine_prompt(
            sources,
            translations,
            same_language=(target == SAME_LANGUAGE),
            speakers=speakers,
            notes=str(notes or ""),
            seconds=seconds,
            shorten=shorten,
            readings=readings,
            drama3_tags=bool(drama3_tags),
            **_language_options(session, target, style),
        )
        return prompt, {
            "session": session.id,
            "target": target,
            "mode": "refine",
            "drama3_tags": bool(drama3_tags),
            "lines": [list(_translation_key(i, lines[i])) for i in chosen],
        }

    chosen = [i for i in pool if 0 <= i < len(lines) and lines[i]["source"]]
    if not chosen:
        raise H3Error("No line has original text to translate.")
    if not target:
        raise H3Error("Choose the language to dub into.")
    texts = [lines[i]["source"] for i in chosen]
    seconds = [lines[i]["end"] - lines[i]["start"] for i in chosen]
    build_prompt = gemini.rewrite_prompt if target == SAME_LANGUAGE else gemini.translation_prompt
    prompt = build_prompt(texts, notes=str(notes or ""), seconds=seconds, shorten=shorten, readings=readings,
                          drama3_tags=bool(drama3_tags), **_language_options(session, target, style))
    return prompt, {
        "session": session.id,
        "target": target,
        "mode": "translate",
        "drama3_tags": bool(drama3_tags),
        "lines": [list(_translation_key(i, lines[i])) for i in chosen],
    }


def apply_translation_reply(session_id: str, request: dict | None, reply: str, *, runtime) -> Analysis:
    """Save a chat model's translations, refinements, and/or Drama 3 tags for ``translation_request``."""
    if not isinstance(request, dict) or request.get("session") != session_id:
        raise H3Error("Copy the prompt for this session first.")
    if not str(reply or "").strip():
        raise H3Error("Paste the chat model's JSON reply first.")
    session = sessions.load(runtime, session_id)
    keys = [tuple(line) for line in request["lines"]]
    if any(len(key) != 4 for key in keys):
        raise H3Error("Copy the prompt again before applying translations.")
    try:
        entries = segment_tools.parse_lines_reply(reply, len(keys))
    except ValueError as exc:
        raise H3Error(f"The pasted reply could not be read: {exc}") from exc
    mode = str(request.get("mode") or "translate").strip().lower()
    enhance_only = mode == "enhance"
    has_rich = enhance_only or bool(request.get("drama3_tags")) or any(
        "drama3_text" in entry
        for entry in entries
    )
    target = request.get("target") or session.data.get("target_language") or ""
    if has_rich:
        applied, drama3_saved, rejected_drama3 = _save_rich_line_updates(
            session,
            {key: entry for key, entry in zip(keys, entries)},
            target,
            enhance_only=enhance_only,
        )
        session = sessions.load(runtime, session_id)
        skipped = len(keys) - applied
        reject_note = f" ({rejected_drama3} kept plain because wording changed)" if rejected_drama3 else ""
        if enhance_only:
            done = f"Applied Drama 3 tags to {applied} line(s){reject_note}."
            return Analysis(
                session,
                done + (f" {skipped} line(s) were left: edited since copying, or empty in the reply." if skipped else ""),
            )
        tag_note = f" with {drama3_saved} Drama 3 enhanced" if drama3_saved else ""
        if mode == "refine":
            done = (
                f"Applied {applied} refined line(s){tag_note}{reject_note}."
                if target == SAME_LANGUAGE
                else f"Applied {applied} refined translation(s) into {target}{tag_note}{reject_note}."
            )
        else:
            done = (
                f"Applied {applied} rewritten line(s){tag_note}{reject_note}."
                if target == SAME_LANGUAGE
                else f"Applied {applied} translation(s) into {target}{tag_note}{reject_note}."
            )
        return Analysis(
            session,
            done
            + (f" {skipped} line(s) were left: edited since copying, or empty in the reply." if skipped else "")
            + translation_advice(session.segments)
            + length_advice(session.segments),
        )

    texts = [entry["translation"] for entry in entries]
    applied = _save_translations(session, {key: text for key, text in zip(keys, texts) if text}, target)
    skipped = len(keys) - applied
    if mode == "refine":
        done = (
            f"Applied {applied} refined line(s)."
            if target == SAME_LANGUAGE
            else f"Applied {applied} refined translation(s) into {target}."
        )
    else:
        done = (
            f"Applied {applied} rewritten line(s)."
            if target == SAME_LANGUAGE
            else f"Applied {applied} translation(s) into {target}."
        )
    return Analysis(session, done
                    + (f" {skipped} line(s) were left: edited since copying, or empty in the reply." if skipped else "")
                    + translation_advice(session.segments) + length_advice(session.segments))


def refine_translations(
    session_id: str,
    indices: list[int] | None,
    request,
    *,
    runtime,
    free_gpu=None,
    hf_token=None,
) -> Iterator[str | Analysis]:
    """Refine existing translations (or same-language rewrites) using the configured LLM."""
    del free_gpu, hf_token
    session = sessions.load(runtime, session_id)
    lines = session.segments
    if not lines:
        raise H3Error("Analyze a source first.")
    target = str(request.target_language or "").strip() or session.data.get("target_language") or ""
    if not target:
        raise H3Error("Choose the language to dub into.")
    same = target == SAME_LANGUAGE
    if indices is not None:
        chosen = [
            i
            for i in sorted({int(idx) for idx in indices if 0 <= idx < len(lines)})
            if str(lines[i].get("source") or "").strip() or str(lines[i].get("translation") or "").strip()
        ]
    else:
        chosen = [
            i
            for i, seg in enumerate(lines)
            if seg.get("dub", True)
            and (str(seg.get("translation") or "").strip() or str(seg.get("source") or "").strip())
        ]
    if not chosen:
        raise H3Error("No voiced lines ready to refine.")

    options = _language_options(session, target, request.style)
    include_drama3 = bool(getattr(request, "drama3_tags", False))
    sources = [lines[i]["source"] for i in chosen]
    translations = [lines[i]["translation"] for i in chosen]
    speakers = [lines[i]["speaker"] for i in chosen]
    seconds = [max(0.1, float(lines[i]["end"]) - float(lines[i]["start"])) for i in chosen]

    results: list = []
    for first in range(0, len(chosen), GEMINI_TRANSLATE_BATCH):
        end = first + GEMINI_TRANSLATE_BATCH
        label = (
            f"line {chosen[first] + 1}"
            if len(chosen[first:end]) == 1
            else f"lines {first + 1}–{min(end, len(chosen))} of {len(chosen)}"
        )
        batch = yield from blocking(
            f"Refining {label}",
            lambda _report, first=first, end=end: gemini.refine(
                sources[first:end],
                translations[first:end],
                model=request.gemini_model,
                api_key=request.api_key,
                same_language=same,
                speakers=speakers[first:end],
                notes=request.notes,
                seconds=seconds[first:end],
                shorten=request.shorten_lines,
                readings=request.readings,
                drama3_tags=include_drama3,
                **options,
            ),
        )
        results.extend(batch)

    if include_drama3:
        applied, drama3_saved, rejected_drama3 = _save_rich_line_updates(
            session,
            {_translation_key(i, lines[i]): entry for i, entry in zip(chosen, results)},
            target,
            enhance_only=False,
        )
        session = sessions.load(runtime, session_id)
        tag_note = f" with {drama3_saved} Drama 3 enhanced" if drama3_saved else ""
        reject_note = f" ({rejected_drama3} kept plain because wording changed)" if rejected_drama3 else ""
        msg = (
            f"Refined {applied} line(s){tag_note}{reject_note}."
            if same
            else f"Refined {applied} translation(s) into {target}{tag_note}{reject_note}."
        )
        yield Analysis(session, msg + translation_advice(session.segments) + length_advice(session.segments))
        return

    applied = _save_translations(
        session,
        {_translation_key(i, lines[i]): text for i, text in zip(chosen, results) if text},
        target,
    )
    session = sessions.load(runtime, session_id)
    if same:
        yield Analysis(session, f"Refined {applied} line(s)." + length_advice(session.segments))
        return
    yield Analysis(
        session,
        f"Refined {applied} translation(s) into {target}."
        + translation_advice(session.segments)
        + length_advice(session.segments),
    )


def shorten_to_fit(
    session_id: str,
    indices: list[int] | None,
    request,
    *,
    runtime,
    free_gpu=None,
    hf_token=None,
) -> Iterator[str | Analysis]:
    """Shorten overly long translations/rewrites to fit each line's available speaking slot."""
    del free_gpu, hf_token
    session = sessions.load(runtime, session_id)
    lines = session.segments
    if not lines:
        raise H3Error("Analyze a source first.")
    target = str(request.target_language or "").strip() or session.data.get("target_language") or ""
    if not target:
        raise H3Error("Choose the language to dub into.")
    same = target == SAME_LANGUAGE
    if indices is not None and len(indices) > 0:
        chosen = [
            i for i in sorted({int(idx) for idx in indices if 0 <= idx < len(lines)})
            if str(lines[i].get("translation") or "").strip() or str(lines[i].get("source") or "").strip()
        ]
    else:
        rushed_set = set(long_lines(lines)) | set(timing_problems(session))
        chosen = sorted(i for i in rushed_set if 0 <= i < len(lines))
    if not chosen:
        raise H3Error("No rushed or long lines to shorten. Pick a line first if you still want it tightened.")

    duration = float(session.data.get("duration") or 0.0)
    options = _language_options(session, target, request.style)
    sources = [lines[i]["source"] for i in chosen]
    translations = [lines[i]["translation"] or lines[i]["source"] for i in chosen]
    speakers = [lines[i]["speaker"] for i in chosen]
    budgets = []
    for i in chosen:
        span = max(0.15, float(lines[i]["end"]) - float(lines[i]["start"]))
        avail = max(span, slot_end(lines, i, duration) - float(lines[i]["start"]))
        # Aim slightly tighter than the raw slot so TTS speaks at a natural ~1.0-1.15x pace.
        budgets.append(round(min(span * 1.12, avail * 0.92), 2))

    extra_note = (
        "CRITICAL DUBBING FIT: Every line MUST be shortened so it can be spoken naturally inside its exact "
        "time budget without rushing, while preserving core meaning, names, numbers, and tone."
    )
    combined_notes = f"{request.notes}\n{extra_note}".strip() if request.notes else extra_note

    results: list = []
    for first in range(0, len(chosen), GEMINI_TRANSLATE_BATCH):
        end = first + GEMINI_TRANSLATE_BATCH
        label = (
            f"line {chosen[first] + 1}"
            if len(chosen[first:end]) == 1
            else f"lines {first + 1}–{min(end, len(chosen))} of {len(chosen)}"
        )
        batch = yield from blocking(
            f"Shortening {label} to fit slot",
            lambda _report, first=first, end=end: gemini.refine(
                sources[first:end],
                translations[first:end],
                model=request.gemini_model,
                api_key=request.api_key,
                same_language=same,
                speakers=speakers[first:end],
                notes=combined_notes,
                seconds=budgets[first:end],
                shorten=True,
                readings=request.readings,
                drama3_tags=False,
                **options,
            ),
        )
        results.extend(batch)

    applied = _save_translations(
        session,
        {_translation_key(i, lines[i]): text for i, text in zip(chosen, results) if text},
        target,
    )
    session = sessions.load(runtime, session_id)
    yield Analysis(
        session,
        f"Shortened {applied} line(s) to fit their speaking slots."
        + length_advice(session.segments),
    )


def import_subtitles_session(
    source_path: str,
    imported_segments: list[dict],
    *,
    target_language: str = "English",
    source_language: str = "Auto-detect",
    separate: bool = True,
    separator_model: str = "Balanced (BS-Roformer)",
    runtime,
) -> sessions.Session:
    """Create a dubbing session directly from a source media file and imported subtitle segments on CPU."""
    cleaned = segment_tools.normalize(imported_segments)
    if not cleaned:
        raise H3Error("The subtitle file contains no valid timed lines.")
    session = sessions.create(runtime, source_path, video=is_video(source_path))
    speakers_set = {seg["speaker"] for seg in cleaned}
    pipe = PIPELINE_MANUAL if (len(speakers_set) > 1 or any(s != segment_tools.DEFAULT_SPEAKER for s in speakers_set)) else DEFAULT_TRANSCRIPTION
    session.data.update(
        pipeline=pipe,
        target_language=str(target_language or "").strip(),
        source_language=_language(source_language),
    )
    audio = _to_pcm(session.path("source"), session.root / "audio.wav", action="Extracting the soundtrack")
    session.set_file("audio", audio)
    session.data["duration"] = round(probe_audio_seconds(audio) or 0.0, 3)
    if separate:
        earlier = sessions.same_source(session)
        donor = _earlier_stems(earlier, separator_model)
        if donor is not None:
            for key in ("vocals", "backing"):
                session.set_file(key, _link_or_copy(donor.path(key), session.root / f"{key}.wav"))
            session.data["separator_model"] = separator_model
        else:
            session.data[SEPARATE_LATER] = separator_model
    apply_same_language_rule(session, cleaned)
    session.segments = cleaned
    session.save()
    return session


def retranslate(session_id: str, indices: list[int] | None, request, *, runtime, free_gpu,
                hf_token=None) -> Iterator[str | Analysis]:
    """Translate the chosen lines again; without a choice, only lines that have no translation.

    A new target language makes every saved translation stale, so then every line is translated.
    """
    session = sessions.load(runtime, session_id)
    previous = session.data.get("target_language") or ""
    if request.target_language:
        session.data["target_language"] = request.target_language
    changed = bool(request.target_language) and request.target_language != previous
    same = session.data.get("target_language") == SAME_LANGUAGE
    if changed or same:
        target = session.data["target_language"]

        def apply(latest: sessions.Session) -> None:
            latest.data["target_language"] = target
            if same:
                latest.data.update(rewrite=bool(request.rewrite),
                                   rewrite_style=str(request.style or "").strip() if request.rewrite else "")
            elif previous == SAME_LANGUAGE:
                # Leaving the same language: every line is translated and voiced again.
                updated = latest.segments
                for line in updated:
                    line["dub"] = True
                latest.segments = updated

        # Under the lock, on top of whatever the editor saved meanwhile.
        sessions.modify(session, apply)
        session = sessions.load(runtime, session_id)
    lines = session.segments
    if indices is None:
        indices = [i for i, s in enumerate(lines) if s["source"] and (changed or not s["translation"])]
    indices = [i for i in indices if lines[i]["source"]]
    if not indices:
        target = session.data.get("target_language") or "the target language"
        yield Analysis(session, "Every line already has its new text. Select lines to copy or rewrite them again."
                       if same else f"Every line already has a translation into {target}. "
                                    "Select lines to translate them again.")
        return
    if same and not request.rewrite:
        _copy_lines(session, indices)
        yield Analysis(sessions.load(runtime, session_id),
                       f"Copied {len(indices)} line(s) back to what was said; they keep their original audio.")
        return
    yield from _translate(session, indices, request, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    if same:
        yield Analysis(session, f"Rewrote {len(indices)} line(s)." + length_advice(session.segments))
        return
    yield Analysis(session, f"Translated {len(indices)} line(s) into {session.data['target_language']}."
                            + translation_advice(session.segments) + length_advice(session.segments))


# ---------------------------------------------------------------------------
# Dubbing
# ---------------------------------------------------------------------------


def _reference_clip(session: sessions.Session, segment: dict) -> Path:
    """The line's original audio, named by its times so an edited start or end cuts a new clip."""
    target = session.root / "references" / f"clip_{segment['start']:.3f}_{segment['end']:.3f}.wav"
    if not target.is_file():
        start = max(0.0, segment["start"] - REFERENCE_PAD)
        _write_wav(read_slice(session.speech_audio, start, segment["end"] + REFERENCE_PAD), RATE, target)
    return target


def _resolve_line_voice_override(
    session: sessions.Session,
    index: int,
    segment: dict,
    runtime,
    saved_refs: dict[str, tuple[Path, str]],
) -> tuple[Path, str] | None:
    """Resolve an explicit per-line voice override (takes priority over all speaker settings)."""
    voice = segment.get("voice")
    if not isinstance(voice, dict):
        return None
    kind = voice.get("kind")
    if kind == "library":
        key = str(voice.get("key") or "").strip()
        if not key:
            return None
        if key not in saved_refs:
            from h3_app.audio.speakers import load_speaker

            try:
                preset = load_speaker(key, runtime)
            except H3Error as exc:
                raise H3Error(f"{exc} Choose another voice for line {index + 1} in Review lines.") from exc
            saved_refs[key] = (preset.audio, preset.transcript)
        return saved_refs[key]
    if kind == "upload":
        rel = str(voice.get("file") or "").strip()
        if not rel:
            return None
        allowed_root = (session.root / segment_tools.LINE_VOICE_DIR).resolve()
        candidate = (session.root / rel).resolve()
        if not candidate.is_relative_to(allowed_root) or not candidate.is_file():
            raise H3Error(
                f"The uploaded voice clip for line {index + 1} is no longer available; "
                "upload it again or clear it in Review lines."
            )
        return candidate, str(voice.get("transcript") or "")
    return None


def _resolve_speaker_custom_ref(
    session: sessions.Session,
    speaker: str,
    spk_cfg: dict[str, dict],
    lines: list[dict],
) -> tuple[Path, str] | None:
    """Resolve a speaker-level uploaded voice clip or pinned reference line."""
    entry = spk_cfg.get(speaker)
    if not isinstance(entry, dict):
        return None
    upload = entry.get("upload")
    if isinstance(upload, dict) and upload.get("kind") == "upload":
        rel = str(upload.get("file") or "").strip()
        allowed_root = (session.root / segment_tools.LINE_VOICE_DIR).resolve()
        candidate = (session.root / rel).resolve() if rel else None
        if candidate is not None and candidate.is_relative_to(allowed_root) and candidate.is_file():
            return candidate, str(upload.get("transcript") or "")
    ref_line = entry.get("ref_line")
    if isinstance(ref_line, int) and not isinstance(ref_line, bool) and 0 <= ref_line < len(lines):
        ref_seg = lines[ref_line]
        if ref_seg.get("end", 0) > ref_seg.get("start", 0):
            clip, transcript = _trimmed(session, ref_seg)
            return _reference_clip(session, clip), transcript or ref_seg.get("source") or ""
    return None


def _plan(session: sessions.Session, indices: list[int], voice_mode: str, runtime=None, *,
          isolated: dict[int, tuple[Path, str]] | None = None,
          clean: set[int] | None = None,
          chosen_voices: dict[str, str] | None = None) -> list[_Line]:
    """Each line to voice with its reference: per-line override first, then speaker preset/pin, else a source clip."""
    from h3_app.audio.speakers import load_speaker

    lines = session.segments
    planned = []
    speaker_refs: dict[str, tuple[Path, str]] = {}
    spk_cfg = speaker_settings(session)
    if chosen_voices is None:
        chosen_voices = {speaker: entry["voice"] for speaker, entry in spk_cfg.items()
                         if entry["voice"] != ORIGINAL_VOICE}
    saved_refs: dict[str, tuple[Path, str]] = {}
    nearby = voice_mode in (VOICE_NEAREST, VOICE_OVERLAP)
    solo_clean = clean
    if nearby and clean is None:
        clean = solo_clean = clean_lines(lines, speaker_activity(session))
    elif not nearby:
        clean = set()
    isolated = isolated or {}
    for index in indices:
        segment = lines[index]
        if not segment["translation"]:
            continue
        own_length = segment["end"] - segment["start"]
        line_override = _resolve_line_voice_override(session, index, segment, runtime, saved_refs)
        voice = chosen_voices.get(segment["speaker"])
        spk_custom = None if (line_override is not None or voice) else _resolve_speaker_custom_ref(
            session, segment["speaker"], spk_cfg, lines,
        )
        if line_override is not None:
            reference = line_override
        elif voice:
            if voice not in saved_refs:
                try:
                    preset = load_speaker(voice, runtime)
                except H3Error as exc:
                    raise H3Error(f"{exc} Choose another voice for {segment['speaker']} under Speakers.") from exc
                saved_refs[voice] = (preset.audio, preset.transcript)
            reference = saved_refs[voice]
        elif spk_custom is not None:
            reference = spk_custom
        elif nearby and index not in clean and index in isolated:
            reference = isolated[index]
        elif nearby:
            best = nearest_clean(lines, index, clean)
            if best is None:
                if segment["source"] and own_length >= MIN_REFERENCE_SECONDS:
                    # No clean speech from this speaker anywhere: the line's own audio, cross-talk and all.
                    reference = (_reference_clip(session, segment), segment["source"])
                else:
                    # Short or untranscribed line with no clean speech: prefer the speaker's best available clip.
                    best_any = speaker_reference(lines, segment["speaker"], clean=solo_clean)
                    if best_any is not None and best_any != index:
                        clip, transcript = _trimmed(session, lines[best_any])
                        reference = (_reference_clip(session, clip), transcript)
                    else:
                        reference = (_reference_clip(session, segment), segment["source"] or segment["translation"])
            else:
                clip, transcript = _trimmed(session, lines[best])
                reference = (_reference_clip(session, clip), transcript)
        elif voice_mode == VOICE_LINE and segment["source"] and own_length >= MIN_REFERENCE_SECONDS:
            reference = (_reference_clip(session, segment), segment["source"])
        else:
            speaker = segment["speaker"]
            if speaker not in speaker_refs:
                if solo_clean is None:
                    solo_clean = clean_lines(lines, speaker_activity(session))
                best = pick_speaker_reference_with_decision(
                    lines,
                    speaker,
                    clean=solo_clean,
                    clip_resolver=lambda ln: _reference_clip(session, ln),
                )
                if best is None:
                    best = max(range(len(lines)), key=lambda i: lines[i]["end"] - lines[i]["start"]
                               if lines[i]["source"] else -1)
                speaker_refs[speaker] = (_reference_clip(session, lines[best]), lines[best]["source"])
            reference = speaker_refs[speaker]
        planned.append(_Line(index, segment, *reference))
    return planned


def _denoised_reference_path(session: sessions.Session, ref_path: Path) -> Path:
    """Cache path for a Voice-Isolator-cleaned copy of a session-owned reference clip."""
    rel = ref_path.resolve().relative_to(session.root.resolve())
    flat = "__".join(rel.with_suffix("").parts)
    return session.root / "references_denoised" / f"{flat}.wav"


def _denoised_skip_path(dst: Path) -> Path:
    return dst.with_suffix(".skip")


def _ref_signature(ref_path: Path) -> str | None:
    try:
        st = ref_path.stat()
    except OSError:
        return None
    return f"{st.st_mtime_ns}:{st.st_size}"


def _is_denoised_skipped(ref_path: Path, dst: Path) -> bool:
    skip_path = _denoised_skip_path(dst)
    try:
        recorded = skip_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    sig = _ref_signature(ref_path)
    return sig is not None and recorded == sig


def _is_session_reference(session: sessions.Session, ref_path: Path) -> bool:
    """True when ``ref_path`` is an extracted clip inside the session (not a Voice Library preset or uploaded line voice)."""
    try:
        rel = ref_path.resolve().relative_to(session.root.resolve())
        return not (rel.parts and rel.parts[0] == segment_tools.LINE_VOICE_DIR)
    except ValueError:
        return False


def _denoise_planned_references(
    session: sessions.Session,
    planned: list[_Line],
    *,
    runtime,
    free_gpu,
    hf_token,
) -> Iterator[str]:
    """Clean extracted speaker reference clips in one batch via Inworld Voice Isolator."""
    mapping: dict[Path, Path] = {}
    pending: list[dict[str, str]] = []
    for line in planned:
        ref = line.reference
        if ref in mapping or not ref.is_file() or not _is_session_reference(session, ref):
            continue
        dst = _denoised_reference_path(session, ref)
        mapping[ref] = dst
        if (dst.is_file() and dst.stat().st_size > 0) or _is_denoised_skipped(ref, dst):
            continue
        pending.append({"input": str(ref), "output": str(dst)})
    if pending:
        reply = yield from blocking(
            "Denoising voice-clone references with Inworld Voice Isolator",
            lambda report: tools.run(
                "isolate_voice",
                {"clips": pending},
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            ),
        )
        if isinstance(reply, dict) and isinstance(reply.get("outputs"), list) and len(reply["outputs"]) == len(pending):
            for item, out in zip(pending, reply["outputs"]):
                src_p = Path(item["input"])
                dst_p = Path(item["output"])
                skip_p = _denoised_skip_path(dst_p)
                if out is None and not (dst_p.is_file() and dst_p.stat().st_size > 0):
                    sig = _ref_signature(src_p)
                    if sig is not None:
                        try:
                            skip_p.parent.mkdir(parents=True, exist_ok=True)
                            skip_p.write_text(sig, encoding="utf-8")
                        except OSError:
                            pass
                elif dst_p.is_file() and dst_p.stat().st_size > 0:
                    try:
                        skip_p.unlink(missing_ok=True)
                    except OSError:
                        pass
    for line in planned:
        dst = mapping.get(line.reference)
        if dst is not None and dst.is_file() and dst.stat().st_size > 0:
            line.reference = dst


def _prepare_plan(session, indices, voice_mode, *, runtime, free_gpu, hf_token,
                  denoise_references: bool = False):
    if voice_mode != VOICE_OVERLAP:
        planned = _plan(session, indices, voice_mode, runtime)
        if denoise_references and planned:
            yield from _denoise_planned_references(
                session, planned, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
            )
        return planned, ""
    if not overlap_references_available(session):
        planned = _plan(session, indices, default_voice_mode(session.data.get("pipeline"),
                                                             diarized=session_has_diarization(session)), runtime)
        if denoise_references and planned:
            yield from _denoise_planned_references(
                session, planned, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
            )
        return (planned,
                "Overlap references require a speaker transcript from Nemotron, MAI Transcribe 2.5, Gemini, "
                "speaker diarization, or a pasted reply.")
    from . import overlap

    lines = session.segments
    chosen_voices = {speaker: entry["voice"] for speaker, entry in speaker_settings(session).items()
                     if entry["voice"] != ORIGINAL_VOICE}
    clean = clean_lines(lines, speaker_activity(session))
    candidates = {index: lines[index] for index in indices
                  if index not in clean and lines[index]["source"] and lines[index]["translation"]
                  and not lines[index].get("voice")
                  and lines[index]["speaker"] not in chosen_voices}
    if not candidates or not overlap.has_overlap_candidates(session, candidates):
        planned = _plan(session, indices, voice_mode, runtime, clean=clean, chosen_voices=chosen_voices)
        if denoise_references and planned:
            yield from _denoise_planned_references(
                session, planned, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
            )
        return planned, ""
    try:
        isolated, message = yield from blocking(
            "Preparing isolated voice references",
            lambda report: overlap.prepare(session, candidates, runtime, free_gpu=free_gpu, hf_token=hf_token,
                                           report=report))
    except JobCancelled:
        raise
    except OSError:
        check_cancelled()
        logging.getLogger(__name__).exception("Could not prepare isolated voice reference files")
        isolated, message = {}, "Could not prepare isolated voice files. Used nearest clean voice behavior."
    planned = _plan(session, indices, voice_mode, runtime, isolated=isolated, clean=clean, chosen_voices=chosen_voices)
    if denoise_references and planned:
        yield from _denoise_planned_references(
            session, planned, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
        )
    return planned, message


def _stretch(samples: np.ndarray, rate: int, tempo: float, cache: Path | None = None) -> np.ndarray:
    """Play speech ``tempo`` times faster (below 1: slower), pitch kept, with ffmpeg's atempo.

    With a ``cache`` folder the result is kept there under a hash of the take and the
    tempo, so a later dub that fits the same take the same way skips ffmpeg.
    """
    from h3_app.audio.pcm import decode_wav

    cached = None
    if cache is not None:
        digest = hashlib.blake2b(np.ascontiguousarray(samples, dtype=np.float32).tobytes(), digest_size=16)
        digest.update(f"{rate}:{tempo:.6f}".encode())
        cached = cache / f"{digest.hexdigest()}.wav"
        try:
            timed = decode_wav(cached.read_bytes())[0]
            os.utime(cached)  # marks it as used by this dub
            return timed
        except (OSError, ValueError, EOFError, wave.Error):
            cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dub-stretch-", dir=cache) as directory:
        source = _write_wav(samples, rate, Path(directory) / "take.wav")
        target = _ffmpeg(["-i", str(source), "-af", atempo_chain(tempo), "-ar", str(rate), "-ac", "1"],
                         Path(directory) / "timed.wav", timeout=300, action="Fitting a line to its timing")
        timed = decode_wav(target.read_bytes())[0]
        if cached is not None:
            try:
                os.replace(target, cached)
            except OSError:  # another line with the same take and tempo is saving it right now
                pass
        return timed


def match(samples: np.ndarray, rate: int, target: float,
          cache: Path | None = None) -> tuple[np.ndarray, float, str]:
    """Stretch a take to exactly ``target`` seconds, then pad or trim the last samples."""
    from h3_app.audio.pcm import apply_edge_fade

    seconds = len(samples) / rate
    if target <= 0 or not len(samples):
        return samples, 1.0, ""
    tempo = seconds / target
    timed = _stretch(samples, rate, tempo, cache) if abs(seconds - target) > 0.03 else samples
    size = int(round(target * rate))
    if len(timed) > size:
        timed = apply_edge_fade(timed[:size], rate, 0.005, head=False, tail=True)
    elif len(timed) < size:
        timed = np.concatenate([timed, np.zeros(size - len(timed), dtype=np.float32)])
    note = ""
    if tempo > TEMPO_WARNING[1]:
        note = f"sped up {tempo:.2f}x to match; a shorter translation would sound more natural"
    elif tempo < TEMPO_WARNING[0]:
        note = f"slowed to {tempo:.2f}x to match; a longer translation would sound more natural"
    return timed, tempo, note


def fit(samples: np.ndarray, rate: int, available: float, max_speed: float,
        cache: Path | None = None) -> tuple[np.ndarray, float, str]:
    """Speed a take up to fit ``available`` seconds, by at most ``max_speed``; reports what it did."""
    seconds = len(samples) / rate
    if seconds <= available + 0.02 or available <= 0:
        return samples, 1.0, ""
    factor = min(seconds / available, max(1.0, float(max_speed)))
    fitted = _stretch(samples, rate, factor, cache) if factor > 1.01 else samples
    over = len(fitted) / rate - available
    note = f"{over:.1f}s longer than its slot" if over > 0.05 else ""
    return fitted, factor, note


def timed_take(take: np.ndarray, lines: list[dict], index: int, duration: float, request: DubRequest,
               cache: Path | None = None) -> tuple[np.ndarray, float, str, float]:
    """The take as it will play: (samples, tempo, note, seconds it was fitted to)."""
    segment = lines[index]
    if request.timing == TIMING_NATURAL:
        available = slot_end(lines, index, duration) - segment["start"]
        return (*fit(take, RATE, available, request.max_speed, cache), available)
    available = segment["end"] - segment["start"]
    return (*match(take, RATE, available, cache), available)


_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def _parallel(name: str, workers: int, items: list[_Item], work: Callable[[_Item], _Result]) -> Iterator[_Result]:
    """Yield in completion order, keeping at most one task per worker in flight.

    Each task inherits the job's Interrupt. Wait for active writers before leaving
    the stage, even if a sibling fails or the progress stream closes.
    """
    if len(items) <= 1 or workers == 1:
        for item in items:
            check_cancelled()
            yield work(item)
        return
    remaining = iter(items)
    with ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix=name) as pool:
        pending = set()
        while True:
            check_cancelled()
            for _ in range(workers - len(pending)):
                try:
                    item = next(remaining)
                except StopIteration:
                    break
                pending.add(pool.submit(contextvars.copy_context().run, work, item))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()


def place_takes(planned: list[_Line], lines: list[dict], duration: float, request: DubRequest,
                cache: Path | None = None, *, assume_others: bool = False) -> dict[int, Timed]:
    """Each voiced line's take as it will play and where it starts, for any timing.

    With ``assume_others`` (a single-line preview), Smart timing assumes every other line to dub
    fills exactly its own original time.
    """
    with_audio = [line for line in planned if line.take is not None and len(line.take)]

    def run(work: Callable[[_Line], Timed]) -> dict[int, Timed]:
        results = dict(_parallel("dub-timing", TIMING_WORKERS, with_audio, lambda line: (line.index, work(line))))
        return {line.index: results[line.index] for line in with_audio}

    if request.timing != TIMING_SMART:
        def classic(line: _Line) -> Timed:
            fitted, speed, note, available = timed_take(line.take, lines, line.index, duration, request, cache)
            return Timed(fitted, line.segment["start"], speed, note, available)

        return run(classic)

    from h3_app.audio.pcm import shorten_pauses

    by_index = {line.index: line for line in with_audio}
    natural = {index: len(line.take) / RATE for index, line in by_index.items()}
    if assume_others:
        natural.update({index: line["end"] - line["start"] for index, line in enumerate(lines)
                        if index not in natural and line["translation"] and line.get("dub", True)})
    shortened: dict[int, np.ndarray] = {}

    def tightened(index: int) -> float:
        if index not in by_index:
            return natural[index]
        if index not in shortened:
            longer_than, keep = SMART_PAUSE
            shortened[index] = shorten_pauses(by_index[index].take, RATE, longer_than=longer_than, keep=keep)
        return len(shortened[index]) / RATE

    layout = smart_layout(lines, natural, tightened, request.max_speed)

    def smart(line: _Line) -> Timed:
        from h3_app.audio.pcm import apply_edge_fade

        placement = layout[line.index]
        samples = shortened[line.index] if placement.tighten else line.take
        if placement.tempo > 1.005:
            samples = _stretch(samples, RATE, placement.tempo, cache)
        # Never longer than planned, so the gap before the next line holds.
        cap = int(round(placement.seconds * RATE))
        if len(samples) > cap:
            samples = apply_edge_fade(samples[:cap], RATE, 0.005, head=False, tail=True)
        note = smart_note(placement) if placement.squeezed else ""
        return Timed(samples, placement.start, placement.tempo, note, placement.room, placement.squeezed)

    return run(smart)


def _timing_cache(session: sessions.Session) -> Path:
    return session.root / "timed"


def _synthesize(planned: list[_Line], request: DubRequest, session: sessions.Session, *, runtime, free_gpu,
                hf_token=None):
    """Fill each line's ``take`` (mono at RATE), reusing saved takes unless regeneration was asked."""
    from h3_app.audio.serving import clamp_s2pro_top_k
    from h3_app.audio.tts import ENGINE_S2_PRO, ENGINE_ZONOS3, create_line_speaker, normalize_speech_engine
    from h3_app.drama3.serving import audio, takes as take_store
    from h3_app.drama3.serving.generate import FRAMES_PER_SECOND
    from h3_app.drama3.serving.planner import expected_seconds
    from h3_app.drama3.serving.speech import LineSpeaker, persist_caches

    temperature, top_p, top_k = VOICE_PRESETS.get(request.preset, VOICE_PRESETS["Balance"])
    sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
    resolved_tts = normalize_speech_engine(request.tts_engine)
    is_zonos3 = resolved_tts == ENGINE_ZONOS3
    is_s2pro = resolved_tts == ENGINE_S2_PRO
    speaker = create_line_speaker(runtime, resolved_tts) if (is_zonos3 or is_s2pro) else LineSpeaker(runtime)
    serving = getattr(speaker, "settings" if (is_zonos3 or is_s2pro) else "global_settings", None)
    from .enhance import clean_drama3_text
    from . import auditions

    if is_zonos3:
        from h3_app.audio.serving import zonos3_sampling_params
        from h3_app.audio.zonos3_script import (
            adapt_drama3_text_for_zonos3,
            has_zonos3_pause_tags,
        )

        sampling = zonos3_sampling_params(
            uses_vllm_omni=bool(getattr(getattr(speaker, "server", None), "uses_vllm_omni", False)),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            cloned=True,
            map_preset=True,
        )
    elif is_s2pro:
        sampling.update(temperature=min(1.5, temperature), top_k=clamp_s2pro_top_k(top_k))
    speaker_fps = float(
        getattr(getattr(speaker, "server", None), "frames_per_second", FRAMES_PER_SECOND) or FRAMES_PER_SECOND
    )
    store = take_store.takes_root(runtime)
    forced = set(request.regenerate)
    previous_problems = take_problems(session)
    count = max(1, min(3, int(request.speech_takes)))
    histories = auditions.histories(session)
    occurrences: dict[str, int] = {}
    staged: dict[Path, Path] = {}
    pending = []
    speech_inputs = []
    line_texts: dict[int, str] = {}
    for checked, line in enumerate(planned):
        check_cancelled()
        if checked and checked % 100 == 0:
            yield f"Checking saved takes: {checked}/{len(planned)} lines"
        if line.reference not in staged:
            staged[line.reference] = speaker.reference(line.reference)
        reference = staged[line.reference]
        plain = line.segment["translation"]
        tagged = str(line.segment.get("drama3_text") or "").strip()
        text = (clean_drama3_text(tagged, plain_fallback=plain) or plain) if tagged else plain
        line_texts[line.index] = text
        line_sampling = sampling
        if is_zonos3:
            adapted_text = adapt_drama3_text_for_zonos3(text)
            if has_zonos3_pause_tags(adapted_text):
                line_sampling = {**sampling, "pauses": True}
        budget = speaker.budget(text)
        content = take_store.take_key(speaker=f"dub:{line.segment['speaker']}", text=text,
                                      reference=reference.stem, transcript=line.transcript,
                                      sampling=line_sampling, max_new_tokens=budget,
                                      engine=getattr(speaker, "take_engine_id", None))
        occurrence = occurrences.get(content, 0)
        occurrences[content] = occurrence + 1
        line.key = take_store.occurrence_key(content, occurrence)
        # Failed takes from older versions must not be replayed indefinitely.
        previous_problem = previous_problems.get(line.index)
        entry = histories.get(take_mark(line.segment), {})
        cached = line.key
        if entry.get("base") == line.key and re.fullmatch(r"ss[0-9a-f]{32}", entry.get("active", "")):
            cached = entry["active"]
        elif count > 1:
            cached = None
        saved = None if not cached or line.index in forced or previous_problem else take_store.load_take(store, cached)
        if saved is not None:
            try:
                check = audio.check_take(saved[0], saved[1], expected_seconds(text),
                                         max_seconds=budget / speaker_fps)
                if check.ok:
                    line.key = cached
                    line.take = _resample(audio.tidy_take(*saved), saved[1], RATE)
            except ValueError:
                pass
        if line.take is None:
            pending.append(line)
            for position in range(count):
                key = (line, position) if count > 1 else line
                speech_inputs.append((key, text, reference, line.transcript))
    reused = len(planned) - len(pending)
    if not pending:
        _record_line_take_keys(session, planned)
        yield f"Reusing all {reused} saved take(s)"
        return serving
    yield f"Reusing {reused} saved take(s); generating {len(pending)}" if reused else f"Generating {len(pending)} line(s)"
    tools.stop()  # Drama 3 needs the VRAM the transcription models hold.
    for update in speaker.ready(free_gpu, hf_token):
        yield update.status

    started, done, failed = time.monotonic(), 0, 0
    outcomes: dict[int, tuple[dict, str]] = {}
    try:
        with closing(speaker.speak(speech_inputs, sampling=sampling, parallel=request.parallel,
                                   thread_prefix="dub-sglang", keep_going=True)) as batches, closing(
                auditions.ranked_batches(batches, pending, count if request.speech_takes else 0,
                                         line_texts, store, histories)) as ranked:
            for batch in ranked:
                if batch is None:
                    yield f"Google Decision · Scoring {len(pending) - done} remaining line(s)…"
                    continue
                for spoken in batch:
                    line = spoken.key[0] if count > 1 else spoken.key
                    problem = spoken.problem
                    if spoken.no_audio:
                        problem = KEPT_ORIGINAL
                    elif not spoken.samples.size:
                        problem = problem or "no translated audio returned"
                    # Only failures and recovered lines need an immediate manifest write.
                    if problem or line.index in previous_problems:
                        outcomes[line.index] = (line.segment, problem)
                    done += 1
                    if problem:
                        failed += 1
                        line.note = problem
                        line.take = None
                        # Remove a stale failed take at this identity; it must never
                        # masquerade as a successful translation in a later job.
                        try:
                            (store / f"{line.key}.wav").unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue
                    line.take = _resample(audio.tidy_take(spoken.samples, spoken.rate), spoken.rate, RATE)
                    line.note = ""
                    if line.audition:
                        continue
                    try:
                        take_store.save_take(store, line.key, spoken.wav)
                    except OSError as exc:  # a full disk must not fail the dub
                        line.note = f"take not saved: {exc}"
                # Persist before yielding: interruption or a later server failure
                # must not hide failures already returned by the server.
                if outcomes:
                    _record_take_problems(session, outcomes)
                    outcomes.clear()
                warning = f"; {failed} failed (see Review lines)" if failed else ""
                yield f"Voicing lines: {done}/{len(pending)} ({time.monotonic() - started:.0f}s){warning}"
    finally:
        # Recorded even when interrupted, so the lines voiced so far keep their marks.
        if outcomes:
            _record_take_problems(session, outcomes)
    yield from _drama3_fallback_retries(
        pending, line_texts, staged, speaker, sampling, request, session, store, audio, take_store
    )
    _record_line_take_keys(session, planned)
    if getattr(speaker, "settings", None) is not None:
        persist_caches()
    take_store.prune(store)
    return serving


def _drama3_fallback_retries(
    pending: list[_Line],
    line_texts: dict[int, str],
    staged: dict[Path, Path],
    speaker,
    sampling: dict,
    request: DubRequest,
    session: sessions.Session,
    store: Path,
    audio,
    take_store,
) -> Iterator[str]:
    """Retry failed Drama 3 lines with progressively simpler inputs before giving up.

    1. Speaker's best clean reference (keeping Drama 3 tags) when the planned clip differed.
    2. Plain ``translation`` without Drama 3 cues/tags.
    3. Plain ``translation`` without ``{phoneme}`` pronunciation notes.
    """
    failed = [line for line in pending if line.take is None and line.note]
    if not failed:
        return

    chosen_voices = {
        sp: entry["voice"]
        for sp, entry in speaker_settings(session).items()
        if entry["voice"] != ORIGINAL_VOICE
    }
    lines = session.segments
    solo_clean = clean_lines(lines, speaker_activity(session)) if lines else set()
    has_audio = session.speech_audio is not None and session.speech_audio.is_file()
    alt_refs: dict[int, tuple[Path, str]] = {}
    if has_audio and lines:
        for line in failed:
            sp = line.segment["speaker"]
            if sp in chosen_voices or line.segment.get("voice"):
                continue
            best = speaker_reference(lines, sp, clean=solo_clean)
            if best is None:
                continue
            try:
                clip, transcript = _trimmed(session, lines[best])
                ref_path = _reference_clip(session, clip)
                if request.denoise_references:
                    cached_denoised = _denoised_reference_path(session, ref_path)
                    if cached_denoised.is_file() and cached_denoised.stat().st_size > 0:
                        ref_path = cached_denoised
            except (OSError, ValueError, H3Error):
                continue
            if ref_path == line.reference and transcript == line.transcript:
                continue
            if ref_path not in staged:
                staged[ref_path] = speaker.reference(ref_path)
            alt_refs[line.index] = (staged[ref_path], transcript)

    def run_pass(label: str, inputs: list[tuple[_Line, str, Path, str]]) -> Iterator[str]:
        if not inputs:
            return
        yield label
        from . import auditions

        history = auditions.histories(session)
        prompts = {line.index: text for line, text, _, _ in inputs}
        cleared: dict[int, tuple[dict, str]] = {}
        try:
            with closing(speaker.speak(inputs, sampling=sampling, parallel=request.parallel,
                                       thread_prefix="dub-sglang", keep_going=True)) as batches, closing(
                    auditions.ranked_batches(batches, [item[0] for item in inputs], int(bool(request.speech_takes)),
                                             prompts, store, history)) as ranked:
                for batch in ranked:
                    if batch is None:
                        yield "Google Decision · Scoring retried lines…"
                        continue
                    for spoken in batch:
                        if spoken.no_audio or spoken.problem or not spoken.samples.size:
                            continue
                        line = spoken.key
                        line.take = _resample(audio.tidy_take(spoken.samples, spoken.rate), spoken.rate, RATE)
                        line.note = ""
                        if not line.audition:
                            try:
                                take_store.save_take(store, line.key, spoken.wav)
                            except OSError as exc:
                                line.note = f"take not saved: {exc}"
                        cleared[line.index] = (line.segment, "")
                    if cleared:
                        _record_take_problems(session, cleared)
                        cleared.clear()
        finally:
            if cleared:
                _record_take_problems(session, cleared)

    # Pass 1: try the speaker's best clean reference while keeping expressive Drama 3 tags.
    ref_inputs = [
        (line, line_texts[line.index], *alt_refs[line.index])
        for line in failed
        if line.index in alt_refs
    ]
    yield from run_pass(
        f"Retrying {len(ref_inputs)} failed line(s) with speaker's best voice clip",
        ref_inputs,
    )

    # Pass 2: drop Drama 3 cues/tags and retry with plain translation.
    still_failed = [line for line in failed if line.take is None and line.note]
    plain_inputs = []
    for line in still_failed:
        plain = line.segment["translation"]
        if plain and plain != line_texts[line.index]:
            ref, transcript = alt_refs.get(line.index, (staged[line.reference], line.transcript))
            plain_inputs.append((line, plain, ref, transcript))
    yield from run_pass(
        f"Retrying {len(plain_inputs)} failed line(s) without Drama 3 tags",
        plain_inputs,
    )

    # Pass 3: drop pronunciation notes as a last resort.
    still_failed = [line for line in failed if line.take is None and line.note]
    bare_inputs = []
    for line in still_failed:
        plain = line.segment["translation"]
        bare = strip_notes(plain)
        if bare and bare != plain and bare != line_texts[line.index]:
            ref, transcript = alt_refs.get(line.index, (staged[line.reference], line.transcript))
            bare_inputs.append((line, bare, ref, transcript))
    yield from run_pass(
        f"Retrying {len(bare_inputs)} failed line(s) without pronunciation notes",
        bare_inputs,
    )


def _record_line_take_keys(session: sessions.Session, planned: list[_Line]) -> None:
    """Persist the active Drama 3 take key per line so cleanup keeps previewed and dubbed takes."""
    if not planned:
        return

    def change(latest: sessions.Session) -> None:
        current = {take_mark(line) for line in latest.segments}
        marks = {mark: key for mark, key in stored_marks(latest, LINE_TAKE_KEYS).items() if mark in current}
        for line in planned:
            mark = take_mark(line.segment)
            if line.take is not None and line.key:
                marks[mark] = line.key
            else:
                marks.pop(mark, None)
        if any(line.audition for line in planned):
            from .auditions import histories

            history = histories(latest)
            for line in planned:
                if line.audition:
                    history[take_mark(line.segment)] = line.audition
            latest.data["dub_auditions"] = [entry for mark, entry in history.items() if mark in current]
        _save_marks(latest, LINE_TAKE_KEYS, marks)

    sessions.modify(session, change)


def _record_take_problems(session: sessions.Session, outcomes: dict[int, tuple[dict, str]]) -> None:
    """Mark lines whose new take failed, clear those that now have a good one, and drop stale marks."""

    def change(latest: sessions.Session) -> None:
        current = {take_mark(line) for line in latest.segments}
        marks = {mark: reason for mark, reason in stored_marks(latest, TAKE_PROBLEMS).items() if mark in current}
        for segment, problem in outcomes.values():
            if problem:
                marks[take_mark(segment)] = problem
            else:
                marks.pop(take_mark(segment), None)
        _save_marks(latest, TAKE_PROBLEMS, marks)

    sessions.modify(session, change)


def _record_timing_problems(session: sessions.Session, planned: list[_Line]) -> None:
    """Replace the timing marks with this dub's: they describe its layout, not the takes."""
    marks = {take_mark(line.segment): line.timing_problem for line in planned if line.timing_problem}
    sessions.modify(session, lambda latest: _save_marks(latest, TIMING_PROBLEMS, marks))


def original_line(session_id: str, index: int, *, runtime, pad: float = 0.0) -> LinePreview:
    """The original soundtrack at the saved line's cuts (plus optional ``pad`` pre/post context)."""
    session = sessions.load(runtime, session_id)
    lines = session.segments
    if not 0 <= index < len(lines):
        raise H3Error(f"No line {index + 1}; the table has {len(lines)} line(s).")
    audio = session.path("audio")
    if audio is None or not audio.is_file():
        raise H3Error("This session's original soundtrack is missing. Analyze the source again.")
    line = lines[index]
    pad_s = max(0.0, min(5.0, float(pad or 0.0)))
    duration = float(session.data.get("duration") or 0.0)
    start_s = max(0.0, float(line["start"]) - pad_s)
    end_s = float(line["end"]) + pad_s
    if duration > 0:
        end_s = min(duration, max(end_s, start_s + 0.05))
    samples = read_slice(audio, start_s, end_s)
    if not samples.size:
        raise H3Error("This line's times are outside the original audio. Adjust its Start and End.")
    return LinePreview(RATE, samples, f"Original line {index + 1}: "
                       f"{segment_tools.format_time(start_s)}–{segment_tools.format_time(end_s)}.")


def preview_line(request: DubRequest, index: int, *, runtime, free_gpu, hf_token=None) -> Iterator[str | LinePreview]:
    session = sessions.load(runtime, request.session_id)
    yield from finish_separation(session, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    lines = session.segments
    if not 0 <= index < len(lines):
        raise H3Error(f"No line {index + 1}; the table has {len(lines)} line(s).")
    planned, reference_note = yield from _prepare_plan(
        session, [index], request.voice_mode, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
        denoise_references=request.denoise_references)
    if not planned:
        raise H3Error(f"Line {index + 1} has no translation to speak.")
    yield from _synthesize(planned, request, session, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    line = planned[0]
    if line.note == KEPT_ORIGINAL:
        kept = original_line(request.session_id, index, runtime=runtime)
        message = f"Line {index + 1}: {KEPT_ORIGINAL}. Playing the original."
        yield LinePreview(kept.rate, kept.samples, " ".join(filter(None, (message, reference_note))))
        return
    if line.take is None or not len(line.take):
        raise H3Error(f"Line {index + 1}: {line.note or 'no audio was generated'}. Try New take again, "
                      "or edit its translation.")
    timed = place_takes(planned, lines, session.data.get("duration", 0.0), request, _timing_cache(session),
                        assume_others=True)[index]
    fitted, speed, note = timed.samples, timed.speed, timed.note
    volume = speaker_settings(session).get(line.segment["speaker"], {}).get("volume", 100.0)
    if volume != 100.0:
        fitted = fitted * np.float32(volume / 100.0)
    slot = "an open" if math.isinf(timed.available) else f"a {timed.available:.1f}s"
    details = [f"Line {index + 1}: {len(fitted) / RATE:.1f}s for {slot} slot",
               "fresh translated take" if index in request.regenerate else "saved translated take"]
    shift = timed.start - line.segment["start"]
    if abs(shift) >= 0.05:
        details.append(f"starts {abs(shift):.1f}s {'late' if shift > 0 else 'early'}")
    if not note and abs(speed - 1.0) > 0.01:
        details.append(f"{'sped up' if speed > 1 else 'slowed to'} {speed:.2f}x")
    details += [part for part in (note, line.note) if part]
    yield LinePreview(RATE, fitted, " ".join(filter(None, (" · ".join(details) + ".", reference_note))))


def _apply_original_vocals(
    track: np.ndarray,
    vocals: Path,
    lines: list[dict],
    voiced: set[int],
    spoken: dict[int, tuple[float, float]],
    source_duration: float,
    gains: dict[str, float],
    *,
    fill_empty_with_original: bool = False,
) -> None:
    """Restore original vocals for unvoiced lines and, when requested, empty gaps between lines."""
    from h3_app.audio.pcm import apply_edge_fade

    # Unticked or untranslated lines keep their original voice, as do lines the TTS engine could
    # not voice. Apply a 10 ms micro-fade at raw slice boundaries so vocal cuts never click.
    for first, last, speakers in kept_original(lines, voiced):
        start = int(round(first * RATE))
        original = apply_edge_fade(read_slice(vocals, first, last), RATE, 0.010)
        # Overlapping speakers share these samples: only a single speaker's volume can apply.
        if len(speakers) == 1 and next(iter(speakers)) in gains:
            original *= np.float32(gains[next(iter(speakers))])
        end = min(len(track), start + len(original))
        track[start:end] += original[: end - start]
    if fill_empty_with_original:
        for first, last in empty_vocal_intervals(lines, spoken, source_duration):
            start = int(round(first * RATE))
            gap = apply_edge_fade(
                read_slice(vocals, first, last),
                RATE,
                0.010,
                head=first > 0.0,
                tail=last < source_duration,
            )
            end = min(len(track), start + len(gap))
            track[start:end] += gap[: end - start]


def _speech_track(session: sessions.Session, planned: list[_Line], request: DubRequest,
                  duration: float, clips: dict[int, np.ndarray] | None = None,
                  *, lines: list[dict] | None = None,
                  ) -> tuple[np.ndarray, list[str], dict[int, tuple[float, float]]]:
    """The dubbed speech on the source's timeline, the check notes, and where each voiced line plays.

    A last line still too long after the speed-up runs past the end of the source
    instead of being cut off; the timeline grows to hold it. ``clips``, when given,
    receives each voiced line's fitted take as placed, keyed by line index.
    """
    lines = session.segments if lines is None else lines
    notes = []
    placed = []
    gains = {speaker: entry["volume"] / 100.0 for speaker, entry in speaker_settings(session).items()
             if entry["volume"] != 100.0}
    cache = _timing_cache(session)
    started = time.time()
    timed = place_takes(planned, lines, duration, request, cache)
    # Fitted takes this dub did not use belong to old takes or old timings.
    for path in cache.glob("*.wav") if cache.is_dir() else ():
        try:
            if path.stat().st_mtime < started - 10:  # margin for coarse file times
                path.unlink()
        except OSError:
            pass
    for line in planned:
        if line.index not in timed:
            notes.append(f"line {line.index + 1}: {line.note or 'no audio'}, original kept")
            continue
        result = timed[line.index]
        fitted = result.samples
        if line.segment["speaker"] in gains:
            fitted = fitted * np.float32(gains[line.segment["speaker"]])
        line.speed = result.speed
        line.timing_problem = result.note if result.squeezed else ""
        if result.note or line.note:
            notes.append(f"line {line.index + 1}: " + "; ".join(part for part in (result.note, line.note) if part))
        placed.append((line.index, int(round(result.start * RATE)), fitted))
    source_length = int(round(duration * RATE))
    track = np.zeros(max([source_length] + [start + len(fitted) for _, start, fitted in placed]), dtype=np.float32)
    spoken = {}
    for index, start, fitted in placed:
        track[start:start + len(fitted)] += fitted
        spoken[index] = (start / RATE, (start + len(fitted)) / RATE)
        if clips is not None:
            clips[index] = fitted
    if len(track) > source_length + RATE // 20:
        notes.append(f"the dub runs {(len(track) - source_length) / RATE:.1f}s past the end of the source")
    voiced = set(spoken)
    if session.path("vocals") is not None:
        _apply_original_vocals(
            track,
            session.path("vocals"),
            lines,
            voiced,
            spoken,
            duration,
            gains,
            fill_empty_with_original=bool(request.fill_empty_with_original),
        )
    return track, notes, spoken


def _validated_word_timing(text: str, words, duration: float) -> list[dict]:
    """Accept only complete timings that can actually play within this clip."""
    return tools_worker.aligned_clip_words(text, words, duration)


def _word_timings(session: sessions.Session, lines: list[dict], spoken: dict[int, tuple[float, float]],
                  clips: dict[int, np.ndarray], *, runtime, free_gpu, hf_token=None,
                  notes: list[str], existing: dict | None = None, align_source: bool = True) -> Iterator[str]:
    """Each line's ``{"source": words, "translation": words}`` on the player's timeline, where Qwen3 aligns them.

    The translation is timed on its fitted take as placed, the source on the original voice.
    Results are cached by clip audio and text, so a re-dub aligns only the lines that changed;
    a line that cannot be aligned keeps plain subtitles. Without ``align_source`` only the
    source words already in ``existing`` (the transcriber's own) are used: aligning edited
    lines against cross-talk would time them to the wrong voice.
    """
    from h3_app.audio.pcm import encode_wav

    rate = tools_worker.ASR_RATE
    original = session.path("vocals") or session.path("audio")
    jobs = []  # (index, field, offset, wav, text)
    for index, line in enumerate(lines):
        known = "source" in (existing or {}).get(index, {})
        if ((align_source or known) and original is not None and line["source"].strip()
                and line["end"] > line["start"]):
            samples = read_slice(original, line["start"], line["end"])
            jobs.append((index, "source", line["start"], samples, line["source"]))
        if index in clips and line["translation"].strip():
            jobs.append((index, "translation", spoken[index][0], clips[index], line["translation"]))
    cache = session.root / "word_timing"
    found, pending = {}, []
    for index, field, offset, samples, text in jobs:
        duration = len(samples) / RATE
        previous = (existing or {}).get(index, {}).get(field)
        if previous:
            try:
                timed = _validated_word_timing(text, [
                    {"text": word["text"], "start": round(float(word["start"]) - offset, 3),
                     "end": round(float(word["end"]) - offset, 3)} for word in previous], duration)
                found[(index, field)] = (offset, timed)
                continue
            except (ValueError, TypeError, KeyError):
                pass
        wav = encode_wav(_resample(np.asarray(samples, dtype=np.float32), RATE, rate), rate)
        path = cache / f"{hashlib.sha256(wav + text.encode()).hexdigest()}.json"
        try:
            timed = json.loads(path.read_text(encoding="utf-8"))
            # Older caches include null/empty failures. Only complete, valid word
            # timings may suppress another alignment attempt.
            timed = _validated_word_timing(text, timed, duration)
            found[(index, field)] = (offset, timed)
        except (OSError, ValueError, TypeError, KeyError):
            pending.append((index, field, offset, duration, wav, text, path))
    if pending:
        try:
            with tempfile.TemporaryDirectory(prefix="dub-words-", dir=session.root) as directory:
                payload = []
                for number, (*_, wav, text, _path) in enumerate(pending):
                    clip = Path(directory) / f"{number}.wav"
                    clip.write_bytes(wav)
                    field = pending[number][1]
                    language = (session.data.get("source_language", "") if field == "source"
                                else dub_language(session))
                    payload.append({"audio": str(clip), "text": text, "language": language,
                                    "duration": pending[number][3]})
                reply = yield from blocking("Timing subtitle words with Qwen3", lambda report: tools.run(
                    "align_words", {"clips": payload}, runtime, free_gpu=free_gpu, hf_token=hf_token,
                    report=report))
            words = reply.get("words") or []
            if len(words) != len(pending):
                raise H3Error("The aligner returned word timing for the wrong number of lines.")
            cache.mkdir(parents=True, exist_ok=True)
            errors = reply.get("errors") or []
            for position, ((index, field, offset, duration, _wav, text, path), timed) in enumerate(zip(pending, words)):
                try:
                    timed = _validated_word_timing(text, timed, duration)
                except (ValueError, TypeError, KeyError) as exc:
                    reason = (str(errors[position])[:240] if position < len(errors) and errors[position]
                              else str(exc) if timed else "No valid word timings returned")
                    label = "original" if field == "source" else "translated"
                    notes.append(f"{label} line {index + 1}: {reason}")
                    continue
                found[(index, field)] = (offset, timed)
                try:
                    path.write_text(json.dumps(timed, ensure_ascii=False), encoding="utf-8")
                except OSError:
                    pass
        except JobCancelled:
            raise
        except Exception as exc:  # the dub is finished; only its word highlighting is lost
            notes.append(f"word-by-word subtitles unavailable for {len(pending)} line(s): {exc}")
    missing = []
    for field, label in (("source", "original"), ("translation", "translated")):
        indices = sorted({index + 1 for index, job_field, *_ in jobs
                          if job_field == field and (index, field) not in found})
        if indices:
            numbers = ", ".join(map(str, indices[:20])) + (", …" if len(indices) > 20 else "")
            missing.append(f"{label} lines {numbers}")
    if missing:
        notes.append("word-by-word subtitles unavailable for " + "; ".join(missing)
                     + ". Plain subtitles are kept. Use Generate / repair word alignment to retry.")
    timings: dict[int, dict[str, list[dict]]] = {}
    for (index, field), (offset, timed) in found.items():
        if timed:
            timings.setdefault(index, {})[field] = [
                {"text": word["text"], "start": round(offset + float(word["start"]), 3),
                 "end": round(offset + float(word["end"]), 3)} for word in timed]
    return timings


def _video_seconds(source: Path) -> float | None:
    """The first video stream's length, or None when it cannot be read."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
           "-of", "csv=p=0", str(source)]
    try:
        proc = run_media_process(cmd, capture_output=True, text=True, timeout=30)
        seconds = float(proc.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return seconds if proc.returncode == 0 and seconds > 0 else None


def _video_size(source: Path) -> tuple[int, int] | None:
    """The first video's displayed size, matching FFmpeg's autorotation when burning subtitles."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height:stream_side_data=rotation", "-of", "json", str(source)]
    try:
        proc = run_probe(run_media_process, cmd, capture_output=True, text=True, timeout=30)
        stream = json.loads(proc.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        rotation = next((float(side["rotation"]) for side in stream.get("side_data_list", [])
                         if "rotation" in side), 0.0)
        if abs(rotation) % 180 == 90:
            width, height = height, width
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError):
        return None
    return (width, height) if proc.returncode == 0 and width > 0 and height > 0 else None


def _video_fps(source: Path) -> float:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate,r_frame_rate",
             "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
            capture_output=True, text=True, timeout=15,
        )
        for line in (proc.stdout or "").splitlines():
            raw = line.strip()
            if not raw or raw in ("0/0", "N/A"):
                continue
            if "/" in raw:
                num, den = raw.split("/", 1)
                if float(den) > 0:
                    val = float(num) / float(den)
                    if 5.0 <= val <= 120.0:
                        return val
            else:
                val = float(raw)
                if 5.0 <= val <= 120.0:
                    return val
    except Exception:
        pass
    return 24.0


def export_subtitled_video(
    video: str,
    subtitles: str,
    *,
    runtime,
    mode: str = "translation",
    lip_sync: bool = False,
    subtitle_options: dict | None = None,
) -> Path:
    """Burn a finished dub's subtitles into a new export, preserving its audio tracks.

    ``mode`` ("translation", "source" or "both") picks the rows as the result player shows them,
    with word-by-word highlighting where words are aligned. ``subtitle_options`` configures any of
    the 9 rich subtitle styles (defaulting to Classic ASS fast path). ``lip_sync`` selects the
    companion picture while keeping the base dub's player and subtitle timings.
    """
    from h3_app.dubbing.text import dub_rich_lines
    from h3_app.rich_subtitles import RichSubtitleOptions

    if mode not in SUBTITLE_MODES:
        raise H3Error(f"Unknown subtitles choice: {mode}.")
    opts = RichSubtitleOptions.from_dict(subtitle_options, default_bilingual_order="translation_first")
    root = (runtime.outputs_dir / "dubbing").resolve()
    dub, captions = Path(video).resolve(), Path(subtitles).resolve()
    if (dub.parent != root or captions.parent != root or dub.suffix != ".mp4"
            or captions.suffix != ".srt" or not captions.name.startswith(dub.stem + ".")
            or captions.name.endswith(".original.srt")
            or not dub.is_file() or not captions.is_file()):
        raise H3Error("Generate a video dub with translated subtitles first; its files must still exist.")
    source = dub
    if lip_sync:
        source = dub.with_name(f"{dub.stem}.lipsync.mp4")
        if source.resolve() != source or not source.is_file():
            raise H3Error("Generate lip sync for this dub first; its video must still exist.")
    duration = probe_audio_seconds(source)
    if not duration:
        raise H3Error("Could not read the dubbed video's duration.")
    target = root / f"{source.stem}_subtitled_{uuid.uuid4().hex[:8]}.mp4"
    # A dub longer than the picture holds its last frame: pad by the overrun (the whole duration
    # when the picture cannot be measured; -t trims it) before drawing captions, so the held
    # frame still shows the changing subtitles.
    picture = _video_seconds(source)
    overrun = duration - picture if picture else duration
    player = load_player(dub)
    size = _video_size(source) or (1280, 720)
    use_rich_overlay = bool(opts.uses_canvas_overlay and player is not None and player.lines)
    if use_rich_overlay:
        from h3_app.rich_subtitle_overlay import run_ffmpeg_with_rich_overlay

        fps = _video_fps(source)
        partial = target.with_name(f".{target.stem}.partial{target.suffix}")
        base_chain = (
            f"[0:v]tpad=stop_mode=clone:stop_duration={overrun:.3f}[base];[base][1:v]overlay=0:0:shortest=1:format=auto[burned]"
            if overrun > 0.05
            else "[0:v][1:v]overlay=0:0:shortest=1:format=auto[burned]"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-f", "image2pipe", "-vcodec", "png", "-r", f"{fps:.6f}", "-i", "pipe:0",
            "-filter_complex", base_chain,
            "-map", "[burned]", "-map", "0:a?", "-map", "0:s?",
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-c:s", "copy", "-movflags", "+faststart", str(partial),
        ]
        try:
            proc = run_ffmpeg_with_rich_overlay(
                cmd,
                runtime=runtime,
                lines=dub_rich_lines(player, mode, opts, portrait=size[1] > size[0]),
                options=opts,
                width=size[0],
                height=size[1],
                fps=fps,
                duration=duration,
                timeout=runtime.generation_timeout,
            )
            if proc.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
                partial.unlink(missing_ok=True)
                raise H3Error(f"Exporting video with rich subtitles failed: {proc.stderr.strip()[-500:] or 'ffmpeg error'}")
            partial.replace(target)
            result = target
        except Exception:
            partial.unlink(missing_ok=True)
            raise
    else:
        script = dub_subtitles(player, mode, *size, options=opts) if player is not None and player.lines else None
        drawn = target.with_name(f".{target.stem}.ass")
        if script is not None:
            drawn.write_text(script, encoding="utf-8")
            filters = f"ass={_filter_path(drawn)}"
        else:
            mode = "translation"
            filters = f"subtitles={_filter_path(captions)}"
        if overrun > 0.05:
            filters = f"tpad=stop_mode=clone:stop_duration={overrun:.3f}," + filters
        # The selectable subtitle tracks are kept alongside the burned-in ones.
        try:
            result = _ffmpeg(["-i", str(source), "-map", "0:v:0", "-map", "0:a?", "-map", "0:s?",
                              "-vf", filters, "-t", f"{duration:.3f}", "-c:v", "libx264", "-crf", "18",
                              "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "copy", "-c:s", "copy",
                              "-movflags", "+faststart"], target, timeout=runtime.generation_timeout,
                             action="Exporting video with burned-in subtitles")
        finally:
            drawn.unlink(missing_ok=True)
    original = read_snapshot(source) or read_snapshot(dub) or {}
    write_snapshot(result, {"family": DUB_FAMILY, "source_asset_ids": [original["asset_id"]]
                           if original.get("asset_id") else [], "settings": {
        **original.get("settings", {}), "source": source.name, "burned_subtitles": True,
        "subtitle_file": captions.name, "subtitle_mode": mode, "subtitle_options": opts.to_dict()}})
    return result


def _copy_track(source: Path, target: Path) -> None:
    """Publish only complete copies, including when another job reads the cache."""
    partial = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, partial)
        check_cancelled()
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _player_track(source: Path, dest: Path, gain: float, cache_dir: Path, stem: str) -> Path:
    cached = None
    if stem:
        try:
            st = source.stat()
            cache_dir.mkdir(parents=True, exist_ok=True)
            # Older entries could have been published halfway through a copy.
            identity = hashlib.sha256(str(source).encode()).hexdigest()[:16]
            cached = cache_dir / f"v2_{stem}_{identity}_{st.st_size}_{st.st_mtime_ns}_{gain:.3f}.mp3"
            if cached.is_file() and cached.stat().st_size > 0:
                _copy_track(cached, dest)
                return dest
        except OSError:
            pass  # An unavailable cache must not prevent encoding.
    built = _ffmpeg(["-i", str(source), "-af", f"volume={gain:.3f}", *PLAYER_MP3],
                    dest, action=f"Preparing the result player ({dest.stem})")
    if cached is not None:
        try:
            _copy_track(built, cached)
        except OSError:
            pass
    return built


def _player(session: sessions.Session, speech: Path, folder: Path, *, separated: bool, speech_gain: float,
            background_gain: float, video: Path | None, mixed: Path, lines: list[dict],
            spoken: dict[int, tuple[float, float]], duration: float, language: str,
            words: dict[int, dict[str, list[dict]]] | None = None,
            problems: dict[int, str] | None = None,
            fill_empty_with_original: bool = False) -> Generator[str, None, Player]:
    """The dub's voice, the original voice and the background as separate tracks for the result player.

    Without separation the background still holds the original voices, so the player
    switches between the finished mix and the original soundtrack, with no music switch.
    """
    folder.mkdir(parents=True, exist_ok=True)

    tracks = [("original", "vocals" if separated else "audio", 1.0)]
    if separated:
        tracks.extend([("dub", "", speech_gain), ("music", "backing", background_gain)])

    def encode(track: tuple[str, str, float]) -> tuple[str, Path]:
        name, stem, gain = track
        source = session.path(stem) if stem else speech
        if source is None or not source.is_file():
            raise H3Error(f"Missing {stem or 'speech'} audio for the result player. Prepare audio and dub again.")
        return name, _player_track(source, folder / f"{name}.mp3", gain, session.root / "player_cache", stem)

    encoded = {}
    with closing(_parallel("dub-player", min(3, TIMING_WORKERS), tracks, encode)) as completed:
        for name, path in completed:
            encoded[name] = path
            if separated:
                yield f"Preparing the result player: {len(encoded)}/{len(tracks)} tracks ({name} ready)"
    dub_track, original, music = encoded.get("dub", mixed), encoded["original"], encoded.get("music")
    shown = subtitle_lines(lines, spoken)
    cues = [{"start": line["start"], "end": line["end"], "shown_start": shown[index]["start"],
             "shown_end": shown[index]["end"],
             "speaker": line["speaker"], "source": line["source"], "translation": line["translation"],
             "translation_spoken": index in spoken,
             "line_number": index + 1,
             "take_problem": (problems or {}).get(index, ""),
             "source_words": (words or {}).get(index, {}).get("source", []),
             "translation_words": (words or {}).get(index, {}).get("translation", [])}
            for index, line in enumerate(lines) if line["source"] or line["translation"]]
    return Player(video, dub_track, original, music, duration, cues, language,
                  session.data.get("source_language", ""), word_timing=words is not None,
                  fill_empty_with_original=bool(fill_empty_with_original and separated))


def dub(request: DubRequest, *, runtime, free_gpu, hf_token=None) -> Iterator[str | Dub]:
    session = sessions.load(runtime, request.session_id)
    lines = session.segments
    chosen = [i for i, segment in enumerate(lines) if segment.get("dub", True) and segment["translation"]]
    if not chosen:
        if same_language(session):
            raise H3Error("No line is edited: change a line's new text, or switch Dub on, to voice it.")
        raise H3Error("No line is ready to dub: give lines a translation and tick Dub.")
    yield from finish_separation(session, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)
    # Separation saves onto the latest manifest, which may hold lines edited while it ran:
    # pick the lines again from what is saved now, so positions match.
    lines = session.segments
    chosen = [i for i, segment in enumerate(lines) if segment.get("dub", True) and segment["translation"]]
    if not chosen:
        raise H3Error("No line is ready to dub: give lines a translation and tick Dub.")
    duration = float(session.data.get("duration") or 0.0) or max(s["end"] for s in lines) + 1.0
    planned, reference_note = yield from _prepare_plan(
        session, chosen, request.voice_mode, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
        denoise_references=request.denoise_references)
    serving = yield from _synthesize(planned, request, session, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token)

    from h3_app.audio.tts import ENGINE_S2_PRO, ENGINE_ZONOS3, normalize_speech_engine

    resolved_tts = normalize_speech_engine(request.tts_engine)
    engine_label = (
        "ZONOS3-Small"
        if resolved_tts == ENGINE_ZONOS3
        else ("S2 Pro" if resolved_tts == ENGINE_S2_PRO else "Drama 3")
    )
    # Lines the TTS engine cannot voice keep their original voice; other failures stop the dub
    # unless ``fallback_failed_takes`` was requested and at least one line succeeded.
    kept = [line for line in planned if line.note == KEPT_ORIGINAL]
    planned = [line for line in planned if line.note != KEPT_ORIGINAL]
    if not planned:
        raise H3Error(f"{engine_label} could not voice any of the chosen lines: their references may be too short, "
                      f"or the {engine_label} server is failing (see its log). Pick a saved voice for these speakers "
                      "under Speakers, or try another Clone from.")
    failed = [line for line in planned if line.take is None or not len(line.take)]
    if failed:
        good = [line for line in planned if line.take is not None and len(line.take)]
        if request.fallback_failed_takes and good:
            _record_take_problems(
                session,
                {line.index: (line.segment, line.note or "no translated audio returned") for line in failed},
            )
            kept.extend(failed)
            planned = good
        else:
            reasons = "; ".join(f"line {line.index + 1}: {line.note or 'no translated audio returned'}" for line in failed[:20])
            raise H3Error(f"Translated speech generation failed: {reasons}. "
                          "Use Preview to generate a fresh take, or untick these lines to keep their original voice.")
    yield "Placing lines on the timeline"
    clips: dict[int, np.ndarray] = {}
    track, notes, spoken = _speech_track(session, planned, request, duration, clips, lines=lines)
    missing = [line for line in planned if line.index not in spoken]
    if missing:
        reasons = {line.index: (line.segment, "translated take was not placed on the timeline") for line in missing}
        _record_take_problems(session, reasons)
        raise H3Error("Translated speech was not placed for line(s): "
                      + ", ".join(str(line.index + 1) for line in missing) + ". Dub was not saved; retry these lines.")
    if kept:
        notes.insert(0, f"{len(kept)} line(s) kept their original voice because {engine_label} could not voice them: "
                     + ", ".join(str(line.index + 1) for line in kept[:20]) + ("…" if len(kept) > 20 else ""))
    _record_timing_problems(session, planned)
    overrun = max(0.0, len(track) / RATE - duration)
    speech = _write_wav(track, RATE, session.root / "speech.wav")
    separated = session.path("backing") is not None
    background = session.path("backing") or session.path("audio")
    speech_gain = max(0.0, float(request.speech_volume)) / 100.0
    background_gain = max(0.0, float(request.background_volume)) / 100.0
    # Pronunciation notes (还{huan2}) are only for Drama 3: subtitles, word timing and the player show the words.
    lines = [{**line, "translation": strip_notes(line["translation"])} for line in lines]
    yield "Mixing the dub over the background"
    with ExitStack() as stack:
        inputs = ["-i", str(background), "-i", str(speech)]
        graph = (f"[1:a]volume={speech_gain:.3f},aformat=channel_layouts=stereo[sp];"
                 f"[0:a]volume={background_gain:.3f},aformat=channel_layouts=stereo[bg];")
        bed = "bg"
        if not separated:
            from h3_app.audio.pcm import speech_duck_curve

            # Write the 350 ms hold envelope in blocks. FFmpeg streams the background and applies
            # the envelope and lookahead limiter without decoding the whole mix into memory.
            with wave.open(str(background), "rb") as raw:
                background_frames = math.ceil(raw.getnframes() * RATE / raw.getframerate())
            count = max(background_frames, len(track))
            centers, gains = speech_duck_curve(track, RATE, count, speech_gain=speech_gain)
            folder = stack.enter_context(tempfile.TemporaryDirectory(dir=session.root, prefix=".duck-"))
            envelope = Path(folder) / "gain.f32"
            with envelope.open("wb") as key:
                for start in range(0, count, RATE):
                    check_cancelled()
                    positions = np.arange(start, min(start + RATE, count))
                    key.write(np.interp(positions, centers, gains).astype("<f4").tobytes())
            inputs += ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", str(envelope)]
            graph += "[2:a]pan=stereo|c0=c0|c1=c0[key];[bg][key]amultiply[ducked];"
            bed = "ducked"
        del track
        graph += (f"[{bed}][sp]amix=inputs=2:normalize=0:duration=longest,"
                  "alimiter=limit=0.841:level=0:latency=1[out]")
        mix = _ffmpeg([*inputs, "-filter_complex", graph, "-map", "[out]", "-ar", str(RATE),
                       "-c:a", "pcm_s16le"], session.root / "mix.wav", action="Mixing the dub")

    language = dub_language(session)
    label = dub_label(session)
    output_dir = runtime.outputs_dir / "dubbing"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _output_stem(session, language + ("edited" if same_language(session) else ""))
    subtitles = []
    for field_name, suffix in (("translation", language or "dub"), ("source", "original")):
        shown = subtitle_lines(lines, spoken) if field_name == "translation" else lines
        text = segment_tools.to_srt(shown, field_name)
        if text.strip():
            path = output_dir / f"{stem}.{re.sub(r'[^A-Za-z0-9]+', '', suffix).lower() or 'dub'}.srt"
            tmp_srt = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                tmp_srt.write_text(text, encoding="utf-8")
                os.replace(tmp_srt, path)
            finally:
                tmp_srt.unlink(missing_ok=True)
            subtitles.append(path)
    yield "Encoding the dubbed audio"
    audio_out = _ffmpeg(["-i", str(mix), *OUTPUT_MP3], output_dir / f"{stem}.mp3",
                        action="Encoding the dubbed audio")
    if resolved_tts == ENGINE_ZONOS3:
        from h3_requirements import ZONOS3_HF_REPO

        backend = serving.backend_label if serving else "ZONOS3-Small"
        model = serving.active_model_label if serving else ZONOS3_HF_REPO
    elif resolved_tts == ENGINE_S2_PRO:
        from h3_requirements import S2_PRO_HF_REPO

        backend = "SGLang-Omni"
        model = S2_PRO_HF_REPO
    else:
        from h3_app.drama3.serving.config import load_drama3_settings

        drama3_cfg = serving or load_drama3_settings()
        backend, model = drama3_cfg.backend_label, drama3_cfg.active_model_key
    settings = {
        "source": session.data.get("name"), "target_language": label,
        "source_language": session.data.get("source_language", ""), "pipeline": session.data.get("pipeline"),
        "separated": separated, "voice_mode": request.voice_mode, "preset": request.preset,
        "timing": request.timing, "max_speed": request.max_speed, "speech_volume": request.speech_volume,
        "background_volume": request.background_volume, "lines": len(lines), "dubbed_lines": len(planned),
        "sped_up_lines": sum(line.speed > 1.01 for line in planned), "session": session.id,
        "word_timing": bool(request.word_timing),
        "fill_empty_with_original": bool(request.fill_empty_with_original and separated),
        "denoise_references": bool(request.denoise_references),
        "tts_engine": resolved_tts,
        "drama3_backend": backend,
        "drama3_model": model,
        "failed_lines": [{"line_number": line.index + 1, "reason": line.note} for line in kept],
        "speakers": speaker_settings(session),
    }
    write_snapshot(audio_out, {"family": DUB_FAMILY, "settings": settings})

    video_out = None
    if session.data.get("video"):
        yield "Writing the dubbed video"
        source = session.path("source")
        inputs = ["-i", str(source), "-i", str(mix)]
        maps = ["-map", "0:v:0", "-map", "1:a:0"]
        metadata = ["-metadata:s:a:0", f"language={_language_code(language)}",
                    "-metadata:s:a:0", f"title=Dub ({label or 'translated'})", "-disposition:a:0", "default"]
        if request.keep_original_track:
            inputs += ["-i", str(session.path("audio"))]
            maps += ["-map", "2:a:0"]
            metadata += ["-metadata:s:a:1", f"language={_language_code(session.data.get('source_language', ''))}",
                         "-metadata:s:a:1", "title=Original", "-disposition:a:1", "0"]
        for number, path in enumerate(subtitles):
            inputs += ["-i", str(path)]
            maps += ["-map", f"{len(inputs) // 2 - 1}:s:0"]
            original = path.name.endswith(".original.srt")
            metadata += [f"-metadata:s:s:{number}",
                         f"language={_language_code(session.data.get('source_language', '') if original else language)}",
                         f"-metadata:s:s:{number}", f"title={'Original' if original else label or 'Translated'}"]
        # Keep the picture unchanged; subtitle burning is a separate export after generation.
        video_out = _ffmpeg([*inputs, *maps, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text",
                             *metadata, "-movflags", "+faststart"], output_dir / f"{stem}.mp4",
                            timeout=runtime.generation_timeout, action="Writing the dubbed video")
        write_snapshot(video_out, {"family": DUB_FAMILY, "settings": {
            **settings, "original_track": request.keep_original_track, "burned_subtitles": False}})
    words = None
    if request.word_timing:
        yield "Timing subtitle words"
        native = {index: {"source": found} for index, line in enumerate(lines)
                  if (found := _native_words(session, line))}
        words = yield from _word_timings(session, lines, spoken, clips, runtime=runtime, free_gpu=free_gpu,
                                         hf_token=hf_token, notes=notes, existing=native,
                                         align_source=session.data.get("pipeline") != PIPELINE_NEMOTRON)
    yield "Preparing the result player"
    _prune_players(output_dir)
    folder = output_dir / PLAYER_DIR / stem
    player = yield from _player(
        session, speech, folder, separated=separated, speech_gain=speech_gain,
        background_gain=background_gain, video=video_out, mixed=audio_out, lines=lines,
        spoken=spoken, duration=duration + overrun, language=label, words=words,
        problems={line.index: line.note for line in kept},
        fill_empty_with_original=bool(request.fill_empty_with_original and separated),
    )
    yield "Saving the result player and audio for later alignment"
    # Freeze the exact fitted clips and dialogue for alignment without regenerating
    # voices or applying any edits made after this dub.
    try:
        # Media shows this player again for the dub's outputs.
        save_player(folder, player)
    except OSError as exc:
        notes.insert(0, f"Dub saved, but its result player could not be saved for Media: {exc}.")
    try:
        tmp_align_dir = folder / f".tmp-align-{uuid.uuid4().hex[:8]}"
        tmp_align_dir.mkdir(parents=True, exist_ok=True)
        npz_tmp = tmp_align_dir / "alignment.npz"
        json_tmp = tmp_align_dir / "alignment.json"
        try:
            np.savez_compressed(npz_tmp, **{str(index): clip for index, clip in clips.items()})
            alignment_data = {
                "lines": lines, "spoken": spoken, "files": dict(session.data.get("files", {})),
                # The player keeps the dub's label ("English · edited"); the aligner needs its language.
                "language": language,
            }
            visual_speakers = (session.data.get("transcript") or {}).get("visual_speakers")
            if visual_speakers:
                alignment_data["visual_speakers"] = visual_speakers
            json_tmp.write_text(
                json.dumps(alignment_data, ensure_ascii=False, default=str), encoding="utf-8"
            )
            os.replace(npz_tmp, folder / "alignment.npz")
            os.replace(json_tmp, folder / "alignment.json")
        finally:
            shutil.rmtree(tmp_align_dir, ignore_errors=True)
    except OSError as exc:
        notes.insert(0, f"Dub saved, but word-alignment repair audio could not be saved: {exc}. "
                     "The repair button is unavailable for this result; generate a dub again after resolving storage.")
        for name in ("alignment.npz", "alignment.json"):
            try:
                (folder / name).unlink(missing_ok=True)
            except OSError:
                pass
    clips.clear()
    for work_file in (speech, mix):
        work_file.unlink(missing_ok=True)
    # Only this field is the dub's: lines edited while it ran stay as saved.
    take_keys = [line.key for line in planned if line.key]
    sessions.modify(session, lambda latest: latest.data.update(
        last_output=str(video_out or audio_out),
        last_take_keys=take_keys,
    ))
    sped = sum(line.speed > 1.01 for line in planned)
    slowed = sum(line.speed < 0.99 for line in planned)
    message = (f"Voiced {len(planned)} edited line(s); every other line kept its original audio"
               if same_language(session) else f"Dubbed {len(planned)} line(s) into {language or 'the target language'}")
    if kept:
        message = (f"**Incomplete dub: {len(kept)} line(s) failed and kept their original voice.** "
                   "Retry them in Review lines and generate the dub again.\n\n" + message)
    if request.timing == TIMING_SMART:
        squeezed = sum(bool(line.timing_problem) for line in planned)
        message += f"; {sped} sped up to fit" if sped else ""
        message += f", {squeezed} still too long (marked in Review lines)" if squeezed else ""
    elif request.timing == TIMING_NATURAL:
        message += f"; {sped} sped up to fit" if sped else ""
    elif sped or slowed:
        message += f"; matched to the original timing ({sped} sped up, {slowed} slowed down)"
    if notes:
        message += ".\n\nCheck: " + "; ".join(notes[:12]) + ("; …" if len(notes) > 12 else "")
    message += "" if notes else "."
    if reference_note:
        message += "\n\n" + reference_note
    yield Dub(session, audio_out, video_out, subtitles, message, player)


def align_dub_words(session_id: str, *, runtime, free_gpu, hf_token=None) -> Iterator[str | WordAlignment]:
    """Align the latest completed dub's frozen audio and text; reuse successful word caches."""
    session = sessions.load(runtime, session_id)
    output = Path(session.data.get("last_output") or "")
    output_dir = (runtime.outputs_dir / "dubbing").resolve()
    if output.resolve().parent != output_dir or not output.is_file():
        raise H3Error("Generate a dub first; its output files must still exist.")
    try:
        with open_alignment(output) as (saved, archive):
            clips = {int(index): archive[index] for index in archive.files}
    except (OSError, ValueError, KeyError) as exc:
        raise H3Error("This dub has no saved alignment audio. Generate the dub once to enable this button.") from exc
    # The player saved with the dub; dubs from before player.json keep it in alignment.json.
    player = load_player(output)
    if player is None:
        raise H3Error("This dub's result player is missing. Generate the dub again to enable this button.")
    frozen = sessions.Session(session.root, {"files": saved["files"], "source_language": player.source_language,
                                             "target_language": saved.get("language", player.target_language)})
    if frozen.speech_audio is None or not frozen.speech_audio.is_file():
        raise H3Error("The original audio is no longer available. Analyze the source again.")
    lines = saved["lines"]
    spoken = {int(index): tuple(bounds) for index, bounds in saved["spoken"].items()}
    notes = []
    cue_indices = [index for index, line in enumerate(lines) if line["source"] or line["translation"]]
    existing = {}
    for index, cue in zip(cue_indices, player.lines):
        for field in ("source", "translation"):
            timed = cue.get(f"{field}_words") or []
            try:
                offset = lines[index]["start"] if field == "source" else spoken[index][0]
                duration = (lines[index]["end"] - offset if field == "source" else len(clips[index]) / RATE)
                _validated_word_timing(lines[index][field], [
                    {"text": word["text"], "start": round(float(word["start"]) - offset, 3),
                     "end": round(float(word["end"]) - offset, 3)} for word in timed], duration)
            except (ValueError, TypeError, KeyError):
                continue
            existing.setdefault(index, {})[field] = timed
    yield "Generating missing word timings; reusing successful alignments"
    words = yield from _word_timings(frozen, lines, spoken, clips, runtime=runtime, free_gpu=free_gpu,
                                     hf_token=hf_token, notes=notes, existing=existing)
    for index, cue in zip(cue_indices, player.lines):
        cue["source_words"] = words.get(index, {}).get("source", [])
        cue["translation_words"] = words.get(index, {}).get("translation", [])
    player.word_timing = True
    expected = [(index, field) for index, line in enumerate(lines)
                for field in ("source", "translation")
                if line[field].strip() and (field == "source" or index in clips)]
    completed = sum(bool(words.get(index, {}).get(field)) for index, field in expected)
    before = sum(bool(existing.get(index, {}).get(field)) for index, field in expected)
    message = (f"All word timings generated: {completed}/{len(expected)} eligible original and translated tracks aligned."
               if completed == len(expected) else
               f"Word timings generated: {completed}/{len(expected)} line tracks aligned; "
               f"{len(expected) - completed} still missing. " + " ".join(notes))
    message += (f" Newly aligned this run: {max(0, completed - before)}; already aligned: {before}. "
                "The player below has been refreshed; replay it without generating the dub again."
                if completed == len(expected) else
                f" Newly aligned this run: {max(0, completed - before)}; already aligned: {before}. "
                "Missing tracks still use plain subtitles. Generating the dub again is not required to apply a successful repair.")
    save_player(player_folder(output), player)
    yield WordAlignment(player, message)


def _remux_video_audio(video: Path, mix: Path, *, timeout: float) -> Path:
    """Replace the primary audio track of a dubbed MP4 on CPU while copying video, extra audio, and subtitles."""
    return _ffmpeg(
        [
            "-i", str(video),
            "-i", str(mix),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-map", "0:a:1?",
            "-map", "0:s?",
            "-map_metadata:s:a:0", "0:s:a:0",
            "-c:v", "copy",
            "-c:a", "copy",
            "-c:a:0", "aac",
            "-b:a:0", "192k",
            "-c:s", "copy",
            "-disposition:a:0", "default",
            "-movflags", "+faststart",
        ],
        video,
        timeout=timeout,
        action="Updating the dubbed video audio",
    )


def _update_snapshot_mix_settings(
    path: Path | None,
    *,
    fill_empty_with_original: bool | None = None,
    speech_volume: float | None = None,
    background_volume: float | None = None,
) -> None:
    if path is None or not path.is_file():
        return
    snapshot = read_snapshot(path)
    if not isinstance(snapshot, dict):
        return
    settings = dict(snapshot.get("settings") or {})
    if fill_empty_with_original is not None:
        settings["fill_empty_with_original"] = bool(fill_empty_with_original)
    if speech_volume is not None:
        settings["speech_volume"] = round(float(speech_volume), 1)
    if background_volume is not None:
        settings["background_volume"] = round(float(background_volume), 1)
    write_snapshot(path, {**snapshot, "settings": settings})


def _update_snapshot_fill_gaps(path: Path | None, enabled: bool) -> None:
    _update_snapshot_mix_settings(path, fill_empty_with_original=enabled)


def build_dub_vocal_stem_wav(session_id: str, *, runtime) -> tuple[bytes, str]:
    """Build an isolated PCM WAV dubbed vocal stem from the latest dub's saved alignment clips on CPU."""
    from h3_app.audio.pcm import encode_wav

    session = sessions.load(runtime, session_id)
    output = Path(session.data.get("last_output") or "")
    output_dir = (runtime.outputs_dir / "dubbing").resolve()
    if output.resolve().parent != output_dir or not output.is_file():
        raise H3Error("Generate a dub first; its output files must still exist.")
    result = load_result(output)
    player = load_player(output)
    try:
        with open_alignment(output) as (saved, archive):
            clips = {int(index): np.asarray(archive[index], dtype=np.float32) for index in archive.files}
    except (OSError, ValueError, KeyError) as exc:
        raise H3Error("This dub has no saved vocal stem archive. Generate the dub again first.") from exc

    snapshot = read_snapshot((result.audio or result.video or result.lip_sync) if result else output) or {}
    settings = snapshot.get("settings") or {}
    speech_gain = max(0.0, float(settings.get("speech_volume", 100.0))) / 100.0
    fill_empty = bool(settings.get("fill_empty_with_original", getattr(player, "fill_empty_with_original", False)))
    saved_speakers = settings.get("speakers") if isinstance(settings.get("speakers"), dict) else speaker_settings(session)
    gains = {
        speaker: float(entry.get("volume", 100.0)) / 100.0
        for speaker, entry in saved_speakers.items()
        if isinstance(entry, dict) and float(entry.get("volume", 100.0)) != 100.0
    }
    lines = saved["lines"]
    spoken = {int(index): (float(bounds[0]), float(bounds[1])) for index, bounds in saved["spoken"].items()}
    files = saved.get("files") or {}
    vocals = (session.root / files["vocals"]) if files.get("vocals") else session.path("vocals")
    source_duration = (
        float(session.data.get("duration") or 0.0)
        or (float(probe_audio_seconds(vocals) or 0.0) if vocals and vocals.is_file() else 0.0)
        or float(getattr(player, "duration", 0.0) or 0.0)
    )
    source_length = int(round(source_duration * RATE))
    placed = [
        (index, int(round(spoken[index][0] * RATE)), clips[index])
        for index in sorted(clips)
        if index in spoken
    ]
    track = np.zeros(max([source_length, 1] + [start + len(fitted) for _, start, fitted in placed]), dtype=np.float32)
    for _index, start, fitted in placed:
        track[start:start + len(fitted)] += fitted
    if vocals is not None and vocals.is_file():
        _apply_original_vocals(
            track,
            vocals,
            lines,
            set(spoken),
            spoken,
            source_duration,
            gains,
            fill_empty_with_original=fill_empty,
        )
    if abs(speech_gain - 1.0) > 1e-4:
        track = np.clip(track * np.float32(speech_gain), -1.0, 1.0)
    stem_name = f"{output.stem}.vocals.wav"
    return encode_wav(track, RATE), stem_name


def remix_dub_mix(
    session_id: str,
    *,
    speech_volume: float | None = None,
    background_volume: float | None = None,
    fill_empty_with_original: bool | None = None,
    runtime,
) -> Iterator[str | Dub]:
    """Adjust speech volume, background volume, and/or gap filling on a completed dub on CPU without GPU."""
    session = sessions.load(runtime, session_id)
    output = Path(session.data.get("last_output") or "")
    output_dir = (runtime.outputs_dir / "dubbing").resolve()
    if output.resolve().parent != output_dir or not output.is_file():
        raise H3Error("Generate a dub first; its output files must still exist.")
    result = load_result(output)
    player = load_player(output)
    if result is None or player is None:
        raise H3Error("This dub's result player is missing. Generate the dub again first.")
    try:
        with open_alignment(output) as (saved, archive):
            clips = {int(index): np.asarray(archive[index], dtype=np.float32) for index in archive.files}
    except (OSError, ValueError, KeyError) as exc:
        raise H3Error("This dub has no saved line audio to remix. Generate the dub again first.") from exc

    files = saved.get("files") or {}
    vocals = (session.root / files["vocals"]) if files.get("vocals") else session.path("vocals")
    backing = (session.root / files["backing"]) if files.get("backing") else session.path("backing")
    if vocals is None or not vocals.is_file() or backing is None or not backing.is_file():
        raise H3Error("Separated vocals and background are required for CPU stem remixing.")

    snapshot = read_snapshot(result.audio or result.video or result.lip_sync) or {}
    settings = snapshot.get("settings") or {}
    next_speech_vol = max(0.0, min(200.0, float(
        speech_volume if speech_volume is not None else settings.get("speech_volume", 100.0)
    )))
    next_bg_vol = max(0.0, min(200.0, float(
        background_volume if background_volume is not None else settings.get("background_volume", 100.0)
    )))
    enabled = bool(
        fill_empty_with_original
        if fill_empty_with_original is not None
        else settings.get("fill_empty_with_original", getattr(player, "fill_empty_with_original", False))
    )
    speech_gain = next_speech_vol / 100.0
    background_gain = next_bg_vol / 100.0
    saved_speakers = settings.get("speakers") if isinstance(settings.get("speakers"), dict) else speaker_settings(session)
    gains = {
        speaker: float(entry.get("volume", 100.0)) / 100.0
        for speaker, entry in saved_speakers.items()
        if isinstance(entry, dict) and float(entry.get("volume", 100.0)) != 100.0
    }

    lines = saved["lines"]
    spoken = {int(index): (float(bounds[0]), float(bounds[1])) for index, bounds in saved["spoken"].items()}
    source_duration = (
        float(session.data.get("duration") or 0.0)
        or float(probe_audio_seconds(vocals) or 0.0)
        or float(player.duration or 0.0)
    )
    source_length = int(round(source_duration * RATE))
    placed = [
        (index, int(round(spoken[index][0] * RATE)), clips[index])
        for index in sorted(clips)
        if index in spoken
    ]

    if fill_empty_with_original is not None and speech_volume is None and background_volume is None:
        yield ("Filling empty timeline gaps with original vocals…" if enabled
               else "Removing original vocals from empty timeline gaps…")
    else:
        yield f"Remixing dub stems on CPU ({round(next_speech_vol)}% voice / {round(next_bg_vol)}% background)…"
    track = np.zeros(max([source_length] + [start + len(fitted) for _, start, fitted in placed]), dtype=np.float32)
    for _index, start, fitted in placed:
        track[start:start + len(fitted)] += fitted
    _apply_original_vocals(
        track,
        vocals,
        lines,
        set(spoken),
        spoken,
        source_duration,
        gains,
        fill_empty_with_original=enabled,
    )

    tag = uuid.uuid4().hex[:8]
    speech = session.root / f"speech.remix.{tag}.wav"
    mix = session.root / f"mix.remix.{tag}.wav"
    timeout = getattr(runtime, "generation_timeout", 3600)
    folder = player_folder(output)
    try:
        _write_wav(track, RATE, speech)
        del track
        yield "Remixing the dubbed track on CPU…"
        graph = (
            f"[1:a]volume={speech_gain:.3f},aformat=channel_layouts=stereo[sp];"
            f"[0:a]volume={background_gain:.3f},aformat=channel_layouts=stereo[bg];"
            "[bg][sp]amix=inputs=2:normalize=0:duration=longest,"
            "alimiter=limit=0.841:level=0:latency=1[out]"
        )
        _ffmpeg(
            ["-i", str(backing), "-i", str(speech), "-filter_complex", graph, "-map", "[out]",
             "-ar", str(RATE), "-c:a", "pcm_s16le"],
            mix,
            action="Remixing the dub",
        )
        _ffmpeg(
            ["-i", str(speech), "-af", f"volume={speech_gain:.3f}", *PLAYER_MP3],
            folder / "dub.mp3",
            action="Updating the result player",
        )
        if player.music is not None and backing.is_file():
            _ffmpeg(
                ["-i", str(backing), "-af", f"volume={background_gain:.3f}", *PLAYER_MP3],
                folder / "music.mp3",
                action="Updating the result player background",
            )
        if result.audio is not None and result.audio.is_file():
            _ffmpeg(["-i", str(mix), *OUTPUT_MP3], result.audio, action="Updating the dubbed audio")
            _update_snapshot_mix_settings(
                result.audio,
                fill_empty_with_original=enabled,
                speech_volume=next_speech_vol,
                background_volume=next_bg_vol,
            )
        if result.video is not None and result.video.is_file():
            yield "Updating the dubbed video…"
            _remux_video_audio(result.video, mix, timeout=timeout)
            _update_snapshot_mix_settings(
                result.video,
                fill_empty_with_original=enabled,
                speech_volume=next_speech_vol,
                background_volume=next_bg_vol,
            )
        if result.lip_sync is not None and result.lip_sync.is_file():
            yield "Updating the lip-sync video…"
            _remux_video_audio(result.lip_sync, mix, timeout=timeout)
            _update_snapshot_mix_settings(
                result.lip_sync,
                fill_empty_with_original=enabled,
                speech_volume=next_speech_vol,
                background_volume=next_bg_vol,
            )
    finally:
        for work_file in (speech, mix):
            work_file.unlink(missing_ok=True)

    player.fill_empty_with_original = enabled
    save_player(folder, player)
    if fill_empty_with_original is not None and speech_volume is None and background_volume is None:
        message = (
            "Filled empty gaps with original vocals (remixed on CPU)."
            if enabled else
            "Removed original vocals from empty gaps (remixed on CPU)."
        )
    else:
        message = f"Updated mix ({round(next_speech_vol)}% voice / {round(next_bg_vol)}% background) on CPU."
    yield Dub(session, result.audio or output, result.video, list(result.subtitles), message, player)


def remix_dub_gaps(session_id: str, fill_empty_with_original: bool, *, runtime) -> Iterator[str | Dub]:
    """Toggle filling empty timeline gaps with original vocals on a completed dub, on CPU without GPU."""
    yield from remix_dub_mix(
        session_id,
        fill_empty_with_original=bool(fill_empty_with_original),
        runtime=runtime,
    )
