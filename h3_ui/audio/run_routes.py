"""Audio Studio generation and run lifecycle routes."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING
import uuid

from fastapi import Body, FastAPI, HTTPException, Request

from h3_app.audio import align as audio_align
from h3_app.audio import decision_qc as audio_decision_qc
from h3_app.audio import library as audio_library
from h3_app.audio import music as audio_music
from h3_app.audio import sfx as audio_sfx
from h3_app.audio import transcribe as audio_transcribe
from h3_app.audio import translate as audio_translate
from h3_app.audio import tts as audio_tts
from h3_app.audio import voice_design as audio_vd
from h3_app.errors import H3Error
from h3_app.generation.requests import Drama3Request
from h3_app.jobs import CURRENT_JOB, JOBS, Job
from h3_app.llm.gemini import owner_context
from h3_gpu import supports_local_gpu

from ..page_routes import interrupt_active_run, owner_of, session_of
from ..page_runs import Run, guarded

if TYPE_CHECKING:
    from .page import AudioPageState


class AudioRun(Run):
    def __init__(self, owner: str, kind: str, *, status: str = "Waiting for the GPU…"):
        super().__init__(owner, "audio", kind, status=status)
        self.payload: dict[str, Any] | None = None

    def public(self, scene_id=None) -> dict[str, Any]:
        return {**super().public(scene_id), "done": self.finished_at is not None, "payload": self.payload}


@contextmanager
def _claim_audio_job(owner: str, family: str, run: Run):
    """Acquire the GPU lease for an Audio Studio run, expose ``run.job_id``, and bind ``CURRENT_JOB``."""
    job = Job(owner, family)
    run.job_id = job.id
    with JOBS.run(owner, family, accepted=job):
        token = CURRENT_JOB.set(job)
        try:
            yield job
        finally:
            CURRENT_JOB.reset(token)


def install_run_routes(app: FastAPI, pages: AudioPageState, api: str) -> None:
    @app.post(f"{api}/tts")
    @guarded
    def start_tts(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "tts") is not None:
            raise H3Error("A speech synthesis job is already running.")
        run = AudioRun(owner, "tts", status="Queued speech synthesis…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "audio_tts", run):
                resolved_engine = audio_tts.normalize_speech_engine(
                    str(body.get("engine") or audio_tts.ENGINE_ZONOS3),
                    default=audio_tts.ENGINE_ZONOS3,
                )
                is_qwen = resolved_engine == audio_tts.ENGINE_QWEN3_TTS
                voice_key = "" if is_qwen else str(body.get("voice_key") or "").strip()
                ref_path = "" if is_qwen else str(body.get("reference_path") or "").strip()
                ref_transcript = "" if is_qwen else str(body.get("reference_transcript") or "").strip()
                voice_label = "VoiceDesign" if is_qwen else "Preset"
                if voice_key:
                    preset = audio_library.load_voice(voice_key, runtime)
                    ref_path = str(preset.audio)
                    ref_transcript = preset.transcript
                    voice_label = preset.name
                elif ref_path:
                    ref_path = str(pages.require_media(owner, ref_path))
                    voice_label = Path(ref_path).stem[:24]
                if ref_path and not ref_transcript:
                    run.status = "Transcribing reference clip…"
                    ref_transcript = audio_transcribe.transcribe_reference_clip(
                        ref_path,
                        runtime,
                        prefer_zonos3=(resolved_engine == audio_tts.ENGINE_ZONOS3),
                        free_gpu=pages.services.free_gpu,
                        hf_token=pages.services.hf_token(),
                        report=lambda m: setattr(run, "status", m),
                    )
                seed_val = int(body["seed"]) if body.get("seed") not in (None, "") else -1
                if resolved_engine == audio_tts.ENGINE_DRAMA3:
                    default_temp, default_top_p, default_top_k = 1.0, 0.9, 0
                elif resolved_engine == audio_tts.ENGINE_S2_PRO:
                    default_temp, default_top_p, default_top_k = 0.8, 0.8, 30
                else:
                    default_temp, default_top_p, default_top_k = 0.75, 0.69, 80
                ref_cfg = float(body["reference_cfg"]) if body.get("reference_cfg") not in (None, "") else 1.0
                inst_cfg = float(body["instruction_cfg"]) if body.get("instruction_cfg") not in (None, "") else 1.0
                tag_cfg = float(body["tag_cfg"]) if body.get("tag_cfg") not in (None, "") else 1.0
                temp_val = float(body["temperature"]) if body.get("temperature") not in (None, "") else default_temp
                top_p_val = float(body["top_p"]) if body.get("top_p") not in (None, "") else default_top_p
                top_k_val = int(body["top_k"]) if body.get("top_k") not in (None, "") else default_top_k
                variations = max(1, min(4, int(body.get("variations") or 1)))
                takes_out = [
                    audio_tts.synthesize_single_speech(
                        str(body.get("text") or ""),
                        runtime,
                        engine=resolved_engine,
                        instructions=str(body.get("instructions") or ""),
                        reference_audio=ref_path or None,
                        reference_transcript=ref_transcript,
                        language=str(body.get("language") or "Auto"),
                        reference_cfg=ref_cfg,
                        instruction_cfg=inst_cfg,
                        tag_cfg=tag_cfg,
                        temperature=temp_val,
                        top_p=top_p_val,
                        top_k=top_k_val,
                        seed=seed_val if idx == 0 else -1,
                        align_output=bool(body.get("align_output", True)),
                        free_gpu=pages.services.free_gpu,
                        hf_token=pages.services.hf_token(),
                        report=lambda m: setattr(run, "status", m),
                    )
                    for idx in range(variations)
                ]
                res = takes_out[0]
                tts_qc = None
                if len(takes_out) > 1:
                    tts_qc = audio_decision_qc.evaluate_speech_takes_batch(
                        takes_out,
                        text=str(body.get("text") or ""),
                        direction=str(body.get("instructions") or ""),
                        voice_ref=ref_path or None,
                    )
                    if tts_qc and 0 <= int(tts_qc["winner_index"]) < len(takes_out):
                        res = takes_out[int(tts_qc["winner_index"])]
                recent = pages.record_take(
                    owner,
                    kind="tts",
                    title=f"{voice_label} · Speech",
                    meta=res.backend_label,
                    audio_path=res.audio_path,
                    duration_seconds=res.duration_seconds,
                    seed=seed_val if seed_val >= 0 else None,
                    words=res.words,
                    draft={
                        "engine": res.engine,
                        "voice_key": voice_key,
                        "instructions": str(body.get("instructions") or ""),
                        "language": str(body.get("language") or "Auto"),
                        "text": str(body.get("text") or ""),
                        "reference_cfg": ref_cfg,
                        "instruction_cfg": inst_cfg,
                        "tag_cfg": tag_cfg,
                        "temperature": temp_val,
                        "top_p": top_p_val,
                        "top_k": top_k_val,
                    },
                )
                run.payload = {
                    "audio_path": str(res.audio_path),
                    "audio_url": pages.media_url_for(res.audio_path, owner=owner),
                    "duration_seconds": res.duration_seconds,
                    "sample_rate": res.sample_rate,
                    "engine": res.engine,
                    "backend_label": res.backend_label,
                    "spoken_text": res.spoken_text,
                    "reference_transcript": ref_transcript,
                    "words": res.words,
                    "recent_takes": recent,
                    **({"decision_qc": tts_qc} if tts_qc else {}),
                }
                run.status = f"Generated {res.duration_seconds:.2f}s ({res.backend_label})"

        pages.runs["tts"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/voice-design")
    @guarded
    def start_voice_design(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "voice_design") is not None:
            raise H3Error("Voice Design audition is already running.")
        run = AudioRun(owner, "voice_design", status="Queued Voice Design…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "drama3_voice", run):
                engine = str(body.get("engine") or audio_vd.ENGINE_ZONOS3)
                count = int(body.get("count") or 2)
                generation = pages.services.generation_services
                drama3_options = {}
                if engine == audio_vd.ENGINE_DRAMA3 and generation is not None:
                    drama3_options = {
                        "services": generation(),
                        "drama3_request": Drama3Request("", parallel=max(1, min(4, count))),
                    }
                candidates = audio_vd.design_voice_candidates(
                    str(body.get("description") or ""),
                    str(body.get("preview_text") or ""),
                    runtime,
                    engine=engine,
                    language=str(body.get("language") or "Auto"),
                    count=count,
                    guidance_scale=float(body.get("guidance_scale") or 1.0),
                    isolate_voice=bool(body.get("isolate_voice")),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                    **drama3_options,
                )
                vd_qc = None
                rec_idx = None
                valid_with_idx = [(idx, c) for idx, c in enumerate(candidates) if c.audio_path is not None]
                if len(valid_with_idx) > 1:
                    chosen_cand, vd_qc = audio_decision_qc.pick_best_voice_candidate(
                        [c for _, c in valid_with_idx],
                        description=str(body.get("description") or ""),
                        preview_text=str(body.get("preview_text") or ""),
                        language=str(body.get("language") or "Auto"),
                    )
                    if vd_qc is not None:
                        rec_idx = next((idx for idx, c in valid_with_idx if c is chosen_cand), None)
                    else:
                        scored_valid = [
                            (idx, float(c.quality_score))
                            for idx, c in valid_with_idx
                            if c.quality_score is not None
                        ]
                        if scored_valid:
                            rec_idx = max(scored_valid, key=lambda item: item[1])[0]
                run.payload = {
                    "candidates": [
                        {
                            "audio_path": str(c.audio_path) if c.audio_path else "",
                            "audio_url": pages.media_url_for(c.audio_path, owner=owner) if c.audio_path else "",
                            "transcript": c.transcript,
                            "seed": c.seed,
                            "engine": c.engine,
                            "error": c.error,
                            **({"heard_text": c.heard_text} if c.heard_text else {}),
                            **({"asr_similarity": c.asr_similarity} if c.asr_similarity is not None else {}),
                            **({"quality_score": c.quality_score} if c.quality_score is not None else {}),
                        }
                        for c in candidates
                    ],
                    **({"recommended_index": rec_idx} if rec_idx is not None else {}),
                    **({"decision_qc": vd_qc} if vd_qc else {}),
                }
                ok_count = sum(1 for c in candidates if c.audio_path is not None)
                run.status = f"Audition ready ({ok_count}/{len(candidates)} candidate takes)"

        pages.runs["voice_design"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/sfx")
    @guarded
    def start_sfx(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        take_kind = body.get("take_kind")
        take_kind = "music" if take_kind in ("song", "music") else "sfx"
        if pages.active_run(owner, "sfx") is not None:
            raise H3Error("Sound effect generation is already running.")
        run = AudioRun(owner, "sfx", status="Queued sound generation…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "drama3_sound", run):
                run.status = "Generating stereo sound takes…"
                desc = str(body.get("description") or "")
                role = str(body.get("role") or "cue")
                takes = audio_sfx.generate_sfx_takes(
                    desc,
                    float(body.get("duration") or 5),
                    variations=int(body.get("variations") or 2),
                    role=role,
                    runtime=runtime,
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                )
                sfx_qc = None
                rec_idx = None
                valid_sfx = [(idx, t) for idx, t in enumerate(takes) if t.audio_path is not None]
                if len(valid_sfx) > 1:
                    chosen_sfx, sfx_qc = audio_decision_qc.pick_best_sfx_take(
                        [t for _, t in valid_sfx],
                        prompt=desc,
                        context=f"Audio Studio · role={role}",
                    )
                    if sfx_qc is not None:
                        rec_idx = next((idx for idx, t in valid_sfx if t is chosen_sfx), None)
                recent: list[dict[str, Any]] = []
                for idx, t in enumerate(takes):
                    if t.audio_path is not None:
                        recent = pages.record_take(
                            owner,
                            kind=take_kind,
                            title=f"{(desc[:26].strip() or 'Sound Effect')} · v{idx + 1}",
                            meta="Ambient Bed" if t.role == "bed" else "One-Shot Cue",
                            audio_path=t.audio_path,
                            duration_seconds=t.duration_seconds,
                            draft={"description": desc, "duration": t.duration_seconds, "role": t.role},
                        )
                run.payload = {
                    "takes": [
                        {
                            "audio_path": str(t.audio_path) if t.audio_path else "",
                            "audio_url": pages.media_url_for(t.audio_path, owner=owner) if t.audio_path else "",
                            "description": t.description,
                            "duration_seconds": t.duration_seconds,
                            "role": t.role,
                            "error": t.error,
                        }
                        for t in takes
                    ],
                    "recent_takes": recent,
                    **({"recommended_index": rec_idx, "decision_qc": sfx_qc} if sfx_qc else {}),
                }
                run.status = f"Generated {sum(1 for t in takes if t.audio_path)} sound clip(s)"

        pages.runs["sfx"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/transcribe")
    @guarded
    def start_transcribe(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "transcribe") is not None:
            raise H3Error("Transcription is already running.")
        src_str = str(pages.require_media(owner, body.get("source_path")))
        engine = str(body.get("engine") or audio_transcribe.ASR_QWEN3)
        stem_separation = str(body.get("stem_separation") or "off")
        gemini_transcribe_tier = str(body.get("gemini_transcribe_tier") or "free")
        api_key = str(body.get("api_key") or "").strip()
        needs_gpu = engine not in audio_transcribe.CLOUD_ASR_ENGINES or stem_separation.lower() != "off"
        run = AudioRun(
            owner,
            "transcribe",
            status="Queued transcription…" if needs_gpu else "Starting cloud transcription…",
        )
        runtime = pages.services.runtime()

        def work(_run: Run):
            def _execute():
                with owner_context(owner):
                    res = audio_transcribe.transcribe_audio(
                        src_str,
                        runtime,
                        engine=engine,
                        language=str(body.get("language") or ""),
                        align_words=bool(body.get("align_words", True)),
                        transcript_mode=str(body.get("transcript_mode") or "verbatim"),
                        use_vad=bool(body.get("use_vad", True)),
                        merge_gap=float(body.get("merge_gap", 0.35)),
                        refine_boundaries=bool(body.get("refine_boundaries", True)),
                        stem_separation=stem_separation,
                        diarize_speakers=bool(body.get("diarize_speakers", False)),
                        diarization_backend=str(body.get("diarization_backend") or "nemotron"),
                        separate_overlaps=bool(body.get("separate_overlaps", False)),
                        match_voices=bool(body.get("match_voices", False)),
                        voice_group=str(body.get("voice_group") or ""),
                        identity_scope=str(body.get("identity_scope") or ""),
                        min_speakers=int(body.get("min_speakers") or 0),
                        max_speakers=int(body.get("max_speakers") or 0),
                        gemini_transcribe_tier=gemini_transcribe_tier,
                        api_key=api_key,
                        zonos3_speaker_labels=bool(body.get("zonos3_speaker_labels", True)),
                        zonos3_pauses=bool(body.get("zonos3_pauses", False)),
                        zonos3_audio_tags=bool(body.get("zonos3_audio_tags", False)),
                        zonos3_translate_to=str(body.get("zonos3_translate_to") or ""),
                        zonos3_context=str(body.get("zonos3_context") or ""),
                        zonos3_instructions=str(body.get("zonos3_instructions") or ""),
                        free_gpu=pages.services.free_gpu,
                        hf_token=pages.services.hf_token(),
                        report=lambda m: setattr(run, "status", m),
                    )
                src_url = pages.media_url_for(src_str)
                has_word_timings = bool(res.words)
                layout_exports = (
                    audio_align.format_subtitle_exports(res.segments, include_word_tags=has_word_timings)
                    if (res.segments and res.translated_text)
                    else {}
                )
                json_export = (
                    json.dumps(
                        {
                            "engine": res.engine,
                            "language": res.language,
                            "text": res.text,
                            "source_text": res.source_text or res.text,
                            "translated_text": res.translated_text,
                            "regenerable_script": res.regenerable_script,
                            "segments": res.segments,
                            "words": res.words,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    if res.segments
                    else ""
                )
                run.payload = {
                    "source_path": src_str,
                    "source_url": src_url,
                    "text": res.text,
                    "source_text": res.source_text or res.text,
                    "language": res.language,
                    "engine": res.engine,
                    "segments": res.segments,
                    "words": res.words,
                    "overlaps": res.overlaps or [],
                    "diarization": res.diarization,
                    "regenerable_script": res.regenerable_script,
                    "translated_text": res.translated_text,
                    "vtt": audio_align.format_vtt(res.segments, include_word_tags=has_word_timings) if res.segments else "",
                    "srt": audio_align.format_srt(res.segments) if res.segments else "",
                    "json": json_export,
                    **({"layout_exports": layout_exports} if layout_exports else {}),
                    "vocals_path": str(res.vocals_path or ""),
                    "background_path": str(res.background_path or ""),
                    "vocals_url": pages.media_url_for(res.vocals_path, owner=owner) if res.vocals_path else "",
                    "background_url": pages.media_url_for(res.background_path, owner=owner) if res.background_path else "",
                }
                summary = (res.diarization or {}).get("summary") if isinstance(res.diarization, dict) else ""
                run.status = f"Transcribed {len(res.segments)} segment(s)" + (f" · {summary}" if summary else "")

            if needs_gpu:
                with _claim_audio_job(owner, "dubbing_analyze", run):
                    _execute()
            else:
                _execute()

        pages.runs["transcribe"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/analyze")
    @guarded
    def start_audio_analyze(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "analyze") is not None:
            raise H3Error("Audio analysis is already running.")
        src_str = str(pages.require_media(owner, body.get("source_path")))
        question = str(body.get("question") or "").strip()
        if not question:
            raise H3Error("Enter a question or analysis prompt for the audio clip.")
        run = AudioRun(owner, "analyze", status="Queued ZONOS3-Small Audio QA…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "zonos3_small", run):
                qa_temp = (
                    float(body["temperature"])
                    if body.get("temperature") not in (None, "")
                    else 0.0
                )
                res = audio_transcribe.analyze_audio_zonos3(
                    src_str,
                    question,
                    runtime,
                    system=str(body.get("system") or ""),
                    max_tokens=int(body.get("max_tokens") or 4096),
                    temperature=qa_temp,
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                run.payload = {
                    "source_path": src_str,
                    "source_url": pages.media_url_for(src_str, owner=owner),
                    "question": res.prompt,
                    "answer": res.answer,
                    "engine": res.engine,
                    "backend_label": res.backend_label,
                }
                run.status = f"Analysis complete ({res.backend_label})"

        pages.runs["analyze"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/align")
    @guarded
    def start_align(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "align") is not None:
            raise H3Error("Word alignment is already running.")
        src_str = str(pages.require_media(owner, body.get("source_path")))
        transcript = str(body.get("transcript") or "")
        if not transcript.strip():
            raise H3Error("Provide transcript text to align against the audio.")
        run = AudioRun(owner, "align", status="Queued word alignment…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "dubbing_words", run):
                res = audio_align.align_audio_words(
                    src_str,
                    transcript,
                    runtime,
                    language=str(body.get("language") or ""),
                    refine_boundaries=bool(body.get("refine_boundaries", False)),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                src_url = pages.media_url_for(src_str)
                run.payload = {
                    "source_path": src_str,
                    "source_url": src_url,
                    "duration_seconds": res.duration_seconds,
                    "refined": res.refined,
                    "lines": res.lines,
                    "words": res.words,
                    "vtt": audio_align.format_vtt(res.lines, include_word_tags=True),
                    "srt": audio_align.format_srt(res.lines),
                    "json": audio_align.format_alignment_json(res),
                }
                run.status = f"Aligned {len(res.words)} word(s) across {len(res.lines)} line(s)"

        pages.runs["align"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/translate")
    @guarded
    def start_translate(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "translate") is not None:
            raise H3Error("Transcript translation is already running.")
        gpu_available = supports_local_gpu("dub_tools")
        default_translator = audio_translate.TRANSLATOR_HYMT if gpu_available else audio_translate.TRANSLATOR_LLM
        target_language = str(body.get("target_language") or body.get("language") or "").strip()
        translator = str(body.get("translator") or default_translator).strip()
        model = str(body.get("model") or "").strip()
        include_context = bool(body.get("include_context", False))
        gemini_api_key = str(body.get("gemini_api_key") or "").strip()
        raw_lines = body.get("lines") if isinstance(body.get("lines"), list) else None
        raw_text = str(body.get("text") or "")
        mode = "align" if str(body.get("mode") or "") == "align" else "transcribe"

        # Validate language, translator, and input lines synchronously before queueing a run.
        audio_translate.Translation.from_request(
            {
                "language": target_language,
                "translator": translator,
                "include_context": include_context,
                **({"model": model} if model else {}),
                **({"gemini_api_key": gemini_api_key} if gemini_api_key else {}),
            },
            gpu_available=gpu_available,
        )
        normalized_lines = audio_translate.normalize_input_lines(raw_lines, raw_text)
        run = AudioRun(owner, "translate", status=f"Queued translation to {target_language}…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            def _execute():
                with owner_context(owner):
                    res = audio_translate.translate_transcript(
                        lines=normalized_lines,
                        target_language=target_language,
                        translator=translator,
                        model=model,
                        include_context=include_context,
                        gemini_api_key=gemini_api_key,
                        gpu_available=gpu_available,
                        runtime=runtime,
                        free_gpu=pages.services.free_gpu,
                        report=lambda m: setattr(run, "status", m),
                    )
                has_timings = any("start" in ln and "end" in ln for ln in res.lines)
                include_word_tags = mode == "align"
                layout_exports = (
                    audio_align.format_subtitle_exports(res.lines, include_word_tags=include_word_tags)
                    if has_timings
                    else {}
                )
                flat_words = [w for ln in res.lines for w in (ln.get("words") or []) if isinstance(w, dict)]
                json_export = json.dumps(
                    {
                        "target_language": res.target_language,
                        "translator": res.translator,
                        "lines": res.lines,
                        "words": flat_words,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                run.payload = {
                    "mode": mode,
                    "target_language": res.target_language,
                    "translator": res.translator,
                    "model": res.model,
                    "lines": res.lines,
                    "text": res.text,
                    "translated_text": res.translated_text,
                    "srt": layout_exports.get("original", {}).get("srt", ""),
                    "vtt": layout_exports.get("original", {}).get("vtt", ""),
                    "json": json_export,
                    "layout_exports": layout_exports,
                }
                run.status = f"Translated {len(res.lines)} line(s) to {res.target_language}"

            if translator.lower() in (audio_translate.TRANSLATOR_HYMT, "hy-mt", "hy-mt2", "hy-mt 1.8b (local)", "hy-mt2 1.8b"):
                with _claim_audio_job(owner, "dubbing_translate", run):
                    _execute()
            else:
                _execute()

        pages.runs["translate"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{api}/music/duck")
    @guarded
    def start_music_duck_mix(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        speech_path = pages.require_media(owner, body.get("speech_path"))
        music_path = pages.require_media(owner, body.get("music_path"))
        run = AudioRun(owner, "music_duck", status="Mixing dialogue and music")

        def work(_run: Run):
            with _claim_audio_job(owner, "audio_music_duck", run) as job:
                depth_db = abs(float(body.get("duck_depth_db") or 6.0))
                out_path = Path(runtime.output_dir) / "audio" / f"ducked_mix_{uuid.uuid4().hex[:10]}.mp3"
                mixed = audio_music.mix_underscore_bed(
                    speech_path,
                    music_path,
                    out_path,
                    volume_percent=float(body.get("volume_percent", 24.0)),
                    ducking=bool(body.get("ducking", True)),
                    duck_depth_db=depth_db,
                )
                job.check()
                recent = pages.record_take(
                    owner,
                    kind="music",
                    title=f"Ducked Mix · {speech_path.stem[:18]}",
                    meta=f"Underscore -{depth_db:g} dB",
                    audio_path=mixed,
                )
                run.payload = {
                    "audio_path": str(mixed),
                    "audio_url": pages.media_url_for(mixed, owner=owner),
                    "duck_depth_db": depth_db,
                    "recent_takes": recent,
                }
                run.status = "Ducked mix ready."

        pages.runs["music_duck"].start(run, work)
        return {"run": run.public()}

    @app.get(f"{api}/runs/{{kind}}/{{run_id}}")
    @guarded
    def poll_run(request: Request, kind: str, run_id: str):
        if kind not in pages.runs:
            raise HTTPException(status_code=404)
        run = pages.get_run(owner_of(request), kind, run_id)
        if run is None:
            raise HTTPException(status_code=404)
        return {"run": run.public()}

    @app.post(f"{api}/runs/{{kind}}/{{run_id}}/interrupt")
    @guarded
    def stop_run(request: Request, kind: str, run_id: str):
        run = pages.get_run(owner_of(request), kind, run_id)
        if run is None:
            raise HTTPException(status_code=404)
        if run.finished_at is not None:
            return {"message": "This run has already finished."}
        family = {
            "tts": "audio_tts",
            "voice_design": "drama3_voice",
            "sfx": "drama3_sound",
            "transcribe": "dubbing_analyze",
            "analyze": "zonos3_small",
            "align": "dubbing_words",
            "translate": "dubbing_translate",
            "music_duck": "audio_music_duck",
        }[kind]
        return {"message": interrupt_active_run(
            request, run, family, pages.services.interrupt, session=session_of(request),
        )}

    @app.post(f"{api}/send-to-avatar")
    @guarded
    def send_audio_to_avatar(request: Request, body: dict = Body(...)):
        from h3_app import vidu_s3

        owner = owner_of(request)
        raw_path = str(body.get("audio_path") or "").strip()
        if not raw_path or not Path(raw_path).is_file():
            raise H3Error("Choose a generated audio clip on stage first.")
        is_song = bool(body.get("is_song", False))
        label = str(body.get("label") or Path(raw_path).stem).strip()
        vidu_s3.receive_handoff(
            owner,
            audio=raw_path,
            label=label,
            source_kind="song" if is_song else "audio",
            isolate_vocals=bool(body.get("isolate_vocals", is_song)),
            direction_brief=(
                "Expressive singing performance matched to the vocal phrasing."
                if is_song
                else "Natural spoken performance matched to the audio pacing."
            ),
        )
        return {"ok": True, "url": "/avatar/"}
