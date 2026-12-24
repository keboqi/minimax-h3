"""Unified Transcribe, Diarization & Vocal Isolation service (`h3_app/audio/transcribe.py`).

Consolidates ASR calls across `/audio/#transcribe`, Soundstage Cast reference auto-transcription,
Storyboard subtitle transcription, Remake source inspection, and Dubbing analysis onto shared checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
import uuid
import wave
from typing import Any, Callable

from h3_app.dubbing import tools as dub_tools
from h3_app.errors import H3Error

from . import pcm

ASR_QWEN3 = "qwen3_asr"
ASR_COHERE = "cohere_transcribe"
ASR_MOSS_DIARIZE = "moss_diarize"
ASR_NEMOTRON = "nemotron_asr"
ASR_ZONOS3 = "zonos3_small"
ASR_MAI = "mai_transcribe"
ASR_GEMINI_TRANSCRIBE = "gemini_transcribe"

CLOUD_ASR_ENGINES = frozenset({ASR_MAI, ASR_GEMINI_TRANSCRIBE})

ASR_ENGINE_CHOICES: tuple[tuple[str, str], ...] = (
    ("ZONOS3-Small (speakers · audio tags · 195-lang translate)", ASR_ZONOS3),
    ("Qwen3-ASR 1.7B + OmniVAD (fast)", ASR_QWEN3),
    ("Cohere Transcribe 2.0 + OmniVAD (14 langs · 10ms timing)", ASR_COHERE),
    ("MOSS-Transcribe-Diarize (speaker-aware, up to 90m)", ASR_MOSS_DIARIZE),
    ("Nemotron 3.5 Transcribe 30B (overlapping speakers)", ASR_NEMOTRON),
    ("MAI Transcribe 2.5 (Azure cloud · speakers · up to 2h)", ASR_MAI),
    ("Gemini Transcribe 1 (Google cloud · Free 1h / Paid 8h)", ASR_GEMINI_TRANSCRIBE),
)

ZONOS3_AUDIO_QA_PRESETS: tuple[tuple[str, str], ...] = (
    ("Full audio breakdown", "Please give me a detailed explanation of everything that happened in this audio clip, including speakers, delivery, emotions, and background sounds."),
    ("Describe all speakers", "Please describe all of the speakers in this clip in as much detail as possible (gender, approximate age, vocal timbre, accent, pace, and emotion)."),
    ("Recording environment & quality", "Describe all aspects of the recording environment, mic proximity, acoustics, and background noise in this clip."),
    ("Delivery & pronunciation feedback", "Analyze the speaker's vocal delivery, pacing, clarity, and pronunciation, and provide actionable notes on how to improve."),
)

VOICE_ISOLATOR_STEM = dub_tools.layout.VOICE_ISOLATOR_MODEL

STEM_MODES: tuple[tuple[str, str], ...] = (
    ("Off (raw audio)", "off"),
    ("Fast (UVR-MDX-NET)", "Fast (UVR-MDX-NET)"),
    ("Balanced (BS-Roformer)", "Balanced (BS-Roformer)"),
    ("Quality (Mel-Band-Roformer)", "Quality (Mel-Band-Roformer)"),
    (VOICE_ISOLATOR_STEM, VOICE_ISOLATOR_STEM),
)


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    segments: list[dict[str, Any]]
    words: list[dict[str, Any]]
    engine: str
    vocals_path: Path | None = None
    background_path: Path | None = None
    overlaps: list[dict[str, Any]] | None = None
    diarization: dict[str, Any] | None = None
    regenerable_script: str = ""
    translated_text: str = ""


@dataclass(frozen=True)
class AudioAnalysisResult:
    answer: str
    prompt: str
    engine: str
    backend_label: str


def _refine_cohere_groups(
    audio_path: Path,
    groups: list[dict[str, Any]],
    runtime,
    *,
    duration: float,
    report: Callable[[str], None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Optionally refine Cohere word/line boundaries with Desert Ant Align; return None to keep originals."""
    if not groups or duration <= 0.0:
        return None
    from h3_app.dubbing import refinement, tools_worker

    try:
        refinement.check_runtime()
        prepared = []
        for group in groups:
            prepared.append({
                **group,
                "language_code": refinement.language_code(group.get("language")),
            })
        if not any(g["language_code"] and g.get("words") for g in prepared):
            return None
        root = tools_worker.models_root(dub_tools.models_dir(runtime))
        timeout = float(getattr(runtime, "generation_timeout", 600))
        results = refinement.refine(audio_path, prepared, root, timeout=timeout, report=report)
        if not isinstance(results, list) or len(results) != len(prepared):
            return None
    except (H3Error, OSError, ValueError):
        return None

    refined_segments: list[dict[str, Any]] = []
    refined_words: list[dict[str, Any]] = []
    for group, result in zip(prepared, results):
        try:
            parts, evidence = refinement.apply_group(group, result, duration)
            refined_segments.extend(parts)
            refined_words.extend(evidence.get("words") or group.get("words") or [])
        except (ValueError, KeyError, TypeError):
            refined_segments.extend(group.get("lines") or [])
            refined_words.extend(group.get("words") or [])
    return refined_segments, refined_words


def _apply_optional_diarization(
    asr_input: Path,
    segments: list[dict[str, Any]],
    words: list[dict[str, Any]],
    *,
    asr_engine: str,
    language: str,
    transcript_mode: str,
    diarization_backend: str,
    separate_overlaps: bool,
    match_voices: bool,
    voice_group: str,
    identity_scope: str,
    min_speakers: int,
    max_speakers: int,
    runtime,
    free_gpu: Callable[[], None],
    hf_token: str | None,
    report: Callable[[str], None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    from h3_app.dubbing import diarization, segments as segment_tools

    base_transcript = {
        "segments": segment_tools.normalize(
            {"start": s["start"], "end": s["end"], "source": s.get("text", s.get("source", ""))}
            for s in segments
        ),
        "words": words,
        "language": language,
    }
    updated = diarization.apply_diarization_and_identity(
        asr_input,
        base_transcript,
        asr_engine=asr_engine,
        language=language,
        cohere_transcript_mode=transcript_mode,
        backend=diarization_backend,
        separate_overlaps=bool(separate_overlaps),
        match_voices=bool(match_voices),
        voice_group=str(voice_group or ""),
        identity_scope=str(identity_scope or ""),
        min_speakers=int(min_speakers or 0),
        max_speakers=int(max_speakers or 0),
        runtime=runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    out_segments = [{**seg, "text": seg["source"]} for seg in updated.get("segments") or ()]
    out_words = list(updated.get("words") or words)
    out_overlaps = list(updated.get("overlaps") or ())
    diar_meta = dict(updated.get("diarization") or {})
    full_text = "\n".join(
        f"{seg.get('speaker', 'Speaker')}: {seg['text']}"
        for seg in out_segments
        if seg.get("text")
    )
    return out_segments, out_words, out_overlaps, diar_meta, full_text


def _encode_cloud_mp3(wav_path: Path, target: Path) -> Path:
    """Compress mono 16 kHz WAV to 64 kbps MP3 for cloud upload, falling back to WAV if ffmpeg fails."""
    from h3_app.processes import run_media_process

    try:
        proc = run_media_process(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(wav_path), "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k", str(target),
            ],
            partial_outputs=(target,),
        )
        if proc.returncode == 0 and target.is_file() and target.stat().st_size > 0:
            return target
    except Exception:
        pass
    return wav_path


def _attach_segment_words(
    segments: list[dict[str, Any]],
    words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Copy segments with ``text`` populated and matching word-level timings attached per turn."""
    out: list[dict[str, Any]] = []
    for seg in segments:
        s_start = float(seg.get("start", 0.0))
        s_end = float(seg.get("end", s_start))
        s_speaker = seg.get("speaker")
        seg_words = [
            w for w in words
            if (not s_speaker or not w.get("speaker") or w.get("speaker") == s_speaker)
            and float(w.get("start", 0.0)) >= s_start - 0.05
            and float(w.get("end", 0.0)) <= s_end + 0.05
        ]
        item = {**seg, "text": seg.get("text") or seg.get("source") or ""}
        if seg_words:
            item["words"] = seg_words
        out.append(item)
    return out


def _parse_zonos3_json_segments(raw_json: str) -> dict[str, Any] | None:
    """Parse ZONOS3-Small JSON transcription output, salvaging complete segments if truncated."""
    import json as _json
    import re as _re
    from h3_app.llm import repair_json, strip_code_fence

    cleaned = strip_code_fence(raw_json)
    for candidate in (cleaned,):
        try:
            obj = _json.loads(candidate)
            if isinstance(obj, dict) and isinstance(obj.get("segments"), list):
                return obj
        except ValueError:
            pass
    repaired = repair_json(raw_json)
    if isinstance(repaired, dict) and isinstance(repaired.get("segments"), list):
        return repaired
    # Salvage completed segment objects when output was cut off mid-JSON.
    lang_match = _re.search(r'"language"\s*:\s*"([^"]*)"', cleaned)
    detected_lang = lang_match.group(1) if lang_match else ""
    segs_idx = cleaned.find('"segments"')
    if segs_idx < 0:
        return None
    bracket_idx = cleaned.find("[", segs_idx)
    if bracket_idx < 0:
        return None
    decoder = _json.JSONDecoder()
    pos = bracket_idx + 1
    salvaged: list[dict[str, Any]] = []
    n = len(cleaned)
    while pos < n:
        while pos < n and cleaned[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or cleaned[pos] != "{":
            break
        try:
            item, end = decoder.raw_decode(cleaned, pos)
        except ValueError:
            break
        if isinstance(item, dict):
            salvaged.append(item)
        pos = end
    if salvaged:
        return {"language": detected_lang, "segments": salvaged}
    return None


def transcribe_audio(
    source_path: str | Path,
    runtime,
    *,
    engine: str = ASR_QWEN3,
    language: str = "",
    align_words: bool = True,
    transcript_mode: str = "verbatim",
    use_vad: bool = True,
    merge_gap: float = 0.35,
    refine_boundaries: bool = True,
    stem_separation: str = "off",
    diarize_speakers: bool = False,
    diarization_backend: str = "nemotron",
    separate_overlaps: bool = False,
    match_voices: bool = False,
    voice_group: str = "",
    identity_scope: str = "",
    min_speakers: int = 0,
    max_speakers: int = 0,
    gemini_transcribe_tier: str = "free",
    api_key: str = "",
    zonos3_speaker_labels: bool = True,
    zonos3_audio_tags: bool = False,
    zonos3_translate_to: str = "",
    zonos3_instructions: str = "",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> TranscriptionResult:
    """Transcribe speech (with optional vocal isolation, speaker diarization, and word timing)."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Audio or video file not found: {src}")

    report = report or (lambda _message: None)
    vocals_out: Path | None = None
    bg_out: Path | None = None
    raw_lang = str(language or "").strip()
    resolved_lang = dub_tools.layout.asr_language(raw_lang)
    lang_arg = resolved_lang if resolved_lang is not None else raw_lang
    if engine == ASR_COHERE:
        from h3_app.dubbing import cohere_transcribe

        cohere_transcribe.resolve_language(raw_lang)
        cohere_transcribe.normalize_transcript_mode(transcript_mode)
    elif engine == ASR_MAI:
        from h3_app.dubbing import mai_transcribe

        mai_transcribe.api_key(api_key)
    elif engine == ASR_GEMINI_TRANSCRIBE:
        from h3_app.dubbing import gemini_transcribe

        gemini_transcribe.api_key(gemini_transcribe_tier, api_key)

    with tempfile.TemporaryDirectory(prefix="unified-asr-") as tmp:
        tmp_dir = Path(tmp)
        target_sr, sr_tag = (44100, "44k") if engine == ASR_ZONOS3 else (16000, "16k")
        mono_wav = pcm.extract_mono_wav(src, tmp_dir / f"source_{sr_tag}.wav", sample_rate=target_sr)
        asr_input = mono_wav

        if stem_separation and stem_separation.lower() != "off":
            if stem_separation == VOICE_ISOLATOR_STEM:
                report("Denoising speech (Inworld Voice Isolator)")
            else:
                report(f"Separating vocals ({stem_separation})")
            stems_dir = Path(runtime.output_dir) / "audio" / "stems" / uuid.uuid4().hex
            stems_dir.mkdir(parents=True, exist_ok=True)
            sep_reply = dub_tools.run(
                "separate",
                {
                    "input": str(src),
                    "output_dir": str(stems_dir),
                    "model": stem_separation,
                },
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            if sep_reply.get("vocals") and Path(sep_reply["vocals"]).is_file():
                vocals_out = Path(sep_reply["vocals"])
                asr_input = pcm.extract_mono_wav(vocals_out, tmp_dir / f"vocals_{sr_tag}.wav", sample_rate=target_sr)
            if sep_reply.get("backing") and Path(sep_reply["backing"]).is_file():
                bg_out = Path(sep_reply["backing"])

        if engine == ASR_ZONOS3:
            from h3_app.audio.serving import resolve_zonos3_server
            from h3_app.audio.zonos3_script import (
                DESCRIPTIVE_ASR_PROMPT,
                DESCRIPTIVE_DIARIZED_ASR_PROMPT,
                build_zonos3_segments,
                format_turns_as_drama3_script,
                parse_zonos3_transcript,
                strip_speech_tags,
                trim_repetition_loop,
            )

            with wave.open(str(asr_input), "rb") as source:
                duration = source.getnframes() / source.getframerate()

            server = resolve_zonos3_server(runtime)
            server.ensure_ready(free_gpu, progress=report, hf_token=hf_token)

            target_lang = str(zonos3_translate_to or "").strip()
            custom_inst = str(zonos3_instructions or "").strip()
            use_tags = bool(zonos3_audio_tags)
            use_speakers = bool(zonos3_speaker_labels)

            if target_lang and not use_speakers and not use_tags and not custom_inst:
                report(f"Translating speech to {target_lang} with ZONOS3-Small ({server.label})")
                translated = server.translate(asr_input, language=target_lang, temperature=0.0)
                seg = {"start": 0.0, "end": round(duration, 3), "speaker": "speaker1", "text": translated, "translated_text": translated}
                return TranscriptionResult(
                    text=translated,
                    language=target_lang,
                    segments=[seg] if translated else [],
                    words=[],
                    engine=ASR_ZONOS3,
                    vocals_path=vocals_out,
                    background_path=bg_out,
                    regenerable_script=f"speaker1: {translated}" if translated else "",
                    translated_text=translated,
                )

            # Step 1: Always run native `task="asr"` in the original language so ZONOS3-Small's
            # trained speaker-separation (`[speaker:k]`) and descriptive `[tags]` stay in-distribution.
            # Per official `zonos3/prompt.py` `asr_instructions()`, `speaker_labels=True` prepends
            # `SPEAKER_LABEL_INSTRUCTION` BEFORE custom `instructions` (only `pauses` conflicts).
            inst_parts: list[str] = []
            if use_tags:
                inst_parts.append(DESCRIPTIVE_DIARIZED_ASR_PROMPT if use_speakers else DESCRIPTIVE_ASR_PROMPT)
            if custom_inst:
                inst_parts.append(custom_inst)
            instructions = " ".join(inst_parts)

            report(
                f"Transcribing with ZONOS3-Small ({server.label}"
                f"{' · speaker separation' if use_speakers else ''}"
                f"{' · audio tags' if use_tags else ''})"
            )
            raw_transcript = server.transcribe(
                asr_input,
                speaker_labels=use_speakers,
                instructions=instructions,
                temperature=0.0,
            )
            raw_transcript = trim_repetition_loop(raw_transcript)
            src_turns = parse_zonos3_transcript(raw_transcript)

            aligned_words: list[dict[str, Any]] = []
            aligned_bounds: list[tuple[float, float]] = []
            if align_words and src_turns:
                plain_lines = [t.plain_text for t in src_turns if t.plain_text.strip()]
                if len(plain_lines) == len(src_turns):
                    try:
                        from .align import align_audio_words

                        report("Aligning word-level timestamps")
                        try:
                            aligned_res = align_audio_words(
                                asr_input,
                                plain_lines,
                                runtime,
                                language=raw_lang,
                                refine_boundaries=bool(refine_boundaries),
                                free_gpu=free_gpu,
                                hf_token=hf_token,
                                report=report,
                            )
                        except H3Error:
                            if not refine_boundaries:
                                raise
                            aligned_res = align_audio_words(
                                asr_input,
                                plain_lines,
                                runtime,
                                language=raw_lang,
                                refine_boundaries=False,
                                free_gpu=free_gpu,
                                hf_token=hf_token,
                                report=report,
                            )
                        if len(aligned_res.lines) == len(src_turns):
                            collected_words: list[dict[str, Any]] = []
                            for line_item, turn in zip(aligned_res.lines, src_turns):
                                aligned_bounds.append(
                                    (float(line_item.get("start", 0.0)), float(line_item.get("end", 0.0)))
                                )
                                for w in line_item.get("words") or ():
                                    if isinstance(w, dict):
                                        if not w.get("speaker"):
                                            w["speaker"] = turn.speaker
                                        collected_words.append(w)
                            aligned_words = collected_words or list(aligned_res.words or [])
                        else:
                            aligned_words = list(aligned_res.words or [])
                    except Exception:
                        aligned_words = []
                        aligned_bounds = []

            if target_lang:
                report(f"Translating transcript to {target_lang} with ZONOS3-Small ({server.label})")
                multi_turn = use_speakers or len(src_turns) > 1
                source_formatted = (
                    "\n".join(
                        f"speaker{t.speaker_index}: {t.tagged_text if use_tags else t.plain_text}"
                        for t in src_turns
                    )
                    if multi_turn
                    else raw_transcript
                )
                tag_rule = (
                    " Keep every [square bracket] delivery/audio tag in place and translate ALL spoken dialogue "
                    f"outside brackets into natural {target_lang}."
                    if use_tags
                    else f" Translate ALL spoken dialogue into natural {target_lang}."
                )
                speaker_rule = (
                    " Preserve every 'speakerN:' prefix and turn boundary exactly (one turn per line)."
                    if multi_turn
                    else ""
                )
                translated_raw = server.chat_text(
                    source_formatted,
                    system=(
                        f"Translate the following speech transcript into {target_lang}.{speaker_rule}{tag_rule} "
                        "Do not leave spoken dialogue in the source language. Return only the translated transcript."
                    ),
                    max_tokens=max(2048, min(8192, len(source_formatted) * 3 + 512)),
                    temperature=0.0,
                )
                normalized_tr = re.sub(
                    r"(?im)^\s*speaker\s*(\d+)\s*[:：]\s*",
                    r"[speaker:\1] ",
                    translated_raw or "",
                )
                tr_turns = parse_zonos3_transcript(normalized_tr or raw_transcript)
                segments = build_zonos3_segments(tr_turns, duration, include_tags=use_tags or bool(custom_inst))
                if len(aligned_bounds) == len(segments):
                    for seg, (s_t, e_t) in zip(segments, aligned_bounds):
                        if e_t > s_t:
                            seg["start"], seg["end"] = round(s_t, 3), round(e_t, 3)
                for idx, seg in enumerate(segments):
                    seg["translated_text"] = seg.get("text") or ""
                    if idx < len(src_turns):
                        seg["source_text"] = src_turns[idx].tagged_text if use_tags else src_turns[idx].plain_text
                if aligned_words:
                    segments = _attach_segment_words(segments, aligned_words)
                regen_script = format_turns_as_drama3_script(tr_turns, include_tags=True)
                full_text = regen_script if (use_speakers or len(tr_turns) > 1) else (translated_raw or raw_transcript)
                return TranscriptionResult(
                    text=full_text,
                    language=target_lang,
                    segments=segments,
                    words=aligned_words,
                    engine=ASR_ZONOS3,
                    vocals_path=vocals_out,
                    background_path=bg_out,
                    regenerable_script=regen_script,
                    translated_text=full_text,
                )

            segments = build_zonos3_segments(src_turns, duration, include_tags=use_tags or bool(custom_inst))
            if len(aligned_bounds) == len(segments):
                for seg, (s_t, e_t) in zip(segments, aligned_bounds):
                    if e_t > s_t:
                        seg["start"], seg["end"] = round(s_t, 3), round(e_t, 3)
            if aligned_words:
                segments = _attach_segment_words(segments, aligned_words)
            regen_script = format_turns_as_drama3_script(src_turns, include_tags=True)
            full_text = regen_script if (use_speakers or len(src_turns) > 1) else raw_transcript
            return TranscriptionResult(
                text=full_text,
                language=raw_lang,
                segments=segments,
                words=aligned_words,
                engine=ASR_ZONOS3,
                vocals_path=vocals_out,
                background_path=bg_out,
                regenerable_script=regen_script,
            )

        if engine in CLOUD_ASR_ENGINES:
            from h3_app.dubbing import gemini_transcribe, mai_transcribe

            with wave.open(str(asr_input), "rb") as source:
                duration = source.getnframes() / source.getframerate()
            upload = _encode_cloud_mp3(asr_input, tmp_dir / "cloud_upload.mp3")
            if engine == ASR_MAI:
                report("Transcribing with Azure MAI Transcribe 2.5")
                reply = mai_transcribe.transcribe(
                    upload,
                    duration=duration,
                    source_language=raw_lang,
                    api_key_override=api_key,
                )
            else:
                resolved_tier = gemini_transcribe.normalize_tier(gemini_transcribe_tier)
                report(f"Transcribing with Gemini Transcribe 1 ({resolved_tier})")
                reply = gemini_transcribe.transcribe(
                    upload,
                    tier=resolved_tier,
                    duration=duration,
                    source_language=raw_lang,
                    diarize=True,
                    word_timestamps=bool(align_words),
                    api_key_override=api_key,
                )
            words = list(reply.get("words") or []) if align_words else []
            segments = _attach_segment_words(list(reply.get("segments") or []), words)
            detected_lang = str(reply.get("language") or raw_lang or "")
            full_text = "\n".join(
                f"{seg.get('speaker', 'Speaker')}: {seg['text']}"
                for seg in segments
                if seg.get("text")
            )
            return TranscriptionResult(
                text=full_text,
                language=detected_lang,
                segments=segments,
                words=words,
                engine=engine,
                vocals_path=vocals_out,
                background_path=bg_out,
            )

        if engine in {ASR_NEMOTRON, ASR_MOSS_DIARIZE}:
            from h3_app.dubbing import moss, nemotron

            with wave.open(str(asr_input), "rb") as source:
                duration = source.getnframes() / source.getframerate()
            if engine == ASR_NEMOTRON:
                report("Transcribing overlapping speakers with Nemotron 3.5 30B")
                reply = nemotron.transcribe(
                    runtime, asr_input, duration=duration, free_gpu=free_gpu, hf_token=hf_token, report=report,
                )
                segments = [{**segment, "text": segment["source"]} for segment in reply["segments"]]
                words = reply["words"] if align_words else []
            else:
                report("Transcribing & diarizing speakers with MOSS")
                segments = moss.transcribe(
                    runtime, asr_input, duration=duration, free_gpu=free_gpu, hf_token=hf_token, report=report,
                )
                words = []
            full_text = "\n".join(
                f"{seg.get('speaker', 'Speaker')}: {seg['text']}" for seg in segments if seg.get("text")
            )
            return TranscriptionResult(full_text, "", segments, words, engine, vocals_out, bg_out)

        if engine == ASR_COHERE:
            from h3_app.dubbing import cohere_transcribe

            need_cohere_words = bool(align_words or diarize_speakers)
            report("Transcribing speech with Cohere Transcribe 2.0")
            reply = cohere_transcribe.transcribe(
                runtime,
                asr_input,
                language=raw_lang,
                align_words=need_cohere_words,
                transcript_mode=transcript_mode,
                use_vad=bool(use_vad),
                merge_gap=float(merge_gap),
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            segments = list(reply.get("segments") or [])
            words = list(reply.get("words") or []) if need_cohere_words else []
            groups = list(reply.get("groups") or [])
            if need_cohere_words and refine_boundaries and groups:
                with wave.open(str(asr_input), "rb") as source:
                    duration = source.getnframes() / source.getframerate()
                refined = _refine_cohere_groups(asr_input, groups, runtime, duration=duration, report=report)
                if refined is not None:
                    segments, words = refined
            full_text = str(reply.get("text") or "").strip() or " ".join(
                str(seg.get("text") or "").strip() for seg in segments if seg.get("text")
            ).strip()
            detected_lang = str(reply.get("language") or raw_lang or "")
            overlaps_out: list[dict[str, Any]] | None = None
            diar_meta: dict[str, Any] | None = None
            if diarize_speakers and segments:
                segments, words, overlaps_out, diar_meta, full_text = _apply_optional_diarization(
                    asr_input,
                    segments,
                    words,
                    asr_engine="cohere",
                    language=detected_lang,
                    transcript_mode=transcript_mode,
                    diarization_backend=diarization_backend,
                    separate_overlaps=separate_overlaps,
                    match_voices=match_voices,
                    voice_group=voice_group,
                    identity_scope=identity_scope,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    runtime=runtime,
                    free_gpu=free_gpu,
                    hf_token=hf_token,
                    report=report,
                )
            return TranscriptionResult(
                text=full_text,
                language=detected_lang,
                segments=segments,
                words=words,
                engine=ASR_COHERE,
                vocals_path=vocals_out,
                background_path=bg_out,
                overlaps=overlaps_out,
                diarization=diar_meta,
            )

        # Default: Qwen3-ASR 1.7B + OmniVAD (+ Qwen3-ForcedAligner when align_words=True)
        need_words = bool(align_words or diarize_speakers)
        reply = dub_tools.run(
            "transcribe",
            {
                "audio": str(asr_input),
                "language": lang_arg or None,
                "aligner": need_words,
                "word_details": need_words,
            },
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        segments = list(reply.get("segments") or [])
        groups = list(reply.get("groups") or [])
        words = [w for grp in groups for w in (grp.get("words") or [])]
        full_text = " ".join(str(seg.get("text") or "").strip() for seg in segments if seg.get("text")).strip()
        detected_lang = str(reply.get("language") or lang_arg or "")
        overlaps_out = None
        diar_meta = None
        if diarize_speakers and segments:
            segments, words, overlaps_out, diar_meta, full_text = _apply_optional_diarization(
                asr_input,
                segments,
                words,
                asr_engine="qwen",
                language=detected_lang,
                transcript_mode=transcript_mode,
                diarization_backend=diarization_backend,
                separate_overlaps=separate_overlaps,
                match_voices=match_voices,
                voice_group=voice_group,
                identity_scope=identity_scope,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                runtime=runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
        return TranscriptionResult(
            text=full_text,
            language=detected_lang,
            segments=segments,
            words=words,
            engine=ASR_QWEN3,
            vocals_path=vocals_out,
            background_path=bg_out,
            overlaps=overlaps_out,
            diarization=diar_meta,
        )


def transcribe_reference_clip(
    audio_path: str | Path,
    runtime,
    *,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> str:
    """Fast verbatim reference clip transcription using the shared Qwen3-ASR worker."""
    result = transcribe_audio(
        audio_path,
        runtime,
        engine=ASR_QWEN3,
        align_words=False,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    if not result.text.strip():
        raise H3Error("No speech was detected in the reference audio clip.")
    return result.text.strip()


def analyze_audio_zonos3(
    source_path: str | Path,
    question: str,
    runtime,
    *,
    system: str = "",
    max_tokens: int = 4096,
    temperature: float = 0.0,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> AudioAnalysisResult:
    """Run freeform Audio QA / analysis on an audio or video clip using ZONOS3-Small Omni chat."""
    from h3_app.audio.serving import resolve_zonos3_server

    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Audio or video file not found: {src}")
    prompt = str(question or "").strip()
    if not prompt:
        raise H3Error("Enter a question or analysis prompt for the audio clip.")

    report = report or (lambda _m: None)
    server = resolve_zonos3_server(runtime)
    server.ensure_ready(free_gpu, progress=report, hf_token=hf_token)

    with tempfile.TemporaryDirectory(prefix="zonos3-qa-") as tmp:
        # Preserve higher bandwidth (44.1 kHz mono WAV) for acoustic/environment/music QA
        wav_path = pcm.extract_mono_wav(src, Path(tmp) / "qa_44k.wav", sample_rate=44100)
        report(f"Analyzing audio with ZONOS3-Small ({server.label})…")
        answer = server.chat_audio(
            wav_path,
            prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    return AudioAnalysisResult(
        answer=answer,
        prompt=prompt,
        engine=ASR_ZONOS3,
        backend_label=server.label,
    )
