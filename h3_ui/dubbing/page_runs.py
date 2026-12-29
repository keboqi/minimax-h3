"""Job execution, analysis/dub/auto/batch/export/share/player routes for the Dubbing page."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import Body, FastAPI, Request
from fastapi.responses import Response

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL
from h3_app.dubbing import pipeline, projects, session as sessions, shares
from h3_app.dubbing.results import TRACKS, load_player, load_result
from h3_app.errors import H3Error
from h3_gpu import supports_local_assist
from h3_app.jobs import JobCancelled, cancel_scope
from h3_app.take_cleanup import register_project_busy_check

from ..page_routes import SKIP, file_response, file_version, found, not_found, owner_of, session_of, value
from ..page_runs import guarded
from .page_batch import Batches
from .page_payloads import (
    ANALYZE,
    API,
    AUTO,
    DEFAULT_SEPARATOR,
    DUB,
    EXPORT,
    FAMILIES,
    LINES,
    REMIX,
    SOURCE_KEY,
    STUDIO_ONLY,
    WORDS,
    DubRun,
    _error,
    _plain,
    _progress_from_status,
    _result_player_html,
    _status,
    _step,
    _version,
)


def install_dub_run_routes(app: FastAPI, ctx) -> None:
    """Install job-backed analysis, translation, dubbing, auto, batch, share, and output routes."""
    handlers = ctx.handlers
    gpu = ctx.gpu
    interrupt = ctx.interrupt
    admission_lock = ctx.admission_lock
    runs = ctx.runs
    active_runs = ctx.active_runs
    runtime = ctx.runtime
    checked_source = ctx.checked_source
    load = ctx.load
    payload = ctx.payload

    def frames(run: DubRun, owner, request_session, kind: str, callback: Callable, values: list, *, job=True):
        """Use Studio's job registry for both local and hosted work."""
        if job and gpu:
            from . import page as _page

            family = {"refine": "dubbing_refine", "shorten": "dubbing_refine", "enhance": "dubbing_enhance",
                      "lip-sync-assemble": "dubbing_lip_sync_assemble"}.get(run.task, FAMILIES[kind])
            yield from _page.run_job(run, owner, request_session, family,
                                     values, _page.owned_generation(callback, family))
            return
        from h3_app.llm import gemini as llm_gemini

        def raise_if_stopped() -> None:
            if run.stop_requested:
                raise JobCancelled("Interrupted.")

        with llm_gemini.owner_context(owner), cancel_scope(raise_if_stopped):
            updates = callback(*values)
            try:
                for update in updates:
                    raise_if_stopped()
                    yield update
            finally:
                updates.close()

    def start(request: Request, kind: str, key: str, task: str, callback: Callable, values: list,
              read: Callable[[DubRun, tuple], None], *, job=True, session_id=None, dub_video=None,
              shot_keys: list[str] | None = None) -> dict:
        owner = owner_of(request)
        request_session = session_of(request)
        run = DubRun(owner, key, kind, task=task, session=session_id, dub_video=dub_video)
        if shot_keys is not None:
            run.shot_progress = {key: {"state": "queued"} for key in shot_keys}
        run.status = "Starting…"

        def work(run: DubRun):
            for update in frames(run, owner, request_session, kind, callback, values, job=job):
                read(run, update)
            if run.error is None and not run.message:
                run.status = run.status if run.status and run.status != "Starting…" else "Done."

        runs[kind].start(run, work)
        return {"run": run.public()}

    def reader(status_index: int, *, session_index: int | None = None, audio_index: int | None = None,
               file_index: int | None = None) -> Callable[[DubRun, tuple], None]:
        def read(run: DubRun, update: tuple) -> None:
            if run.shot_progress is not None and isinstance(event := update[0], dict):
                run.shot_progress = {**run.shot_progress, event["shot_key"]: event}
            status = _status(update[status_index])
            if status:
                if status.strip() in ("Interrupted.", "Auto interrupted."):
                    run.stop_requested = True
                    raise JobCancelled("Interrupted.")
                problem = _error(status)
                if problem:
                    run.error = problem
                    run.status = "Stopped."
                else:
                    run.status = _plain(status).replace("**", "").strip()
                    next_step = _step(status)
                    if next_step and next_step != run.step:
                        run.progress = None
                    run.step = next_step or run.step
                    prog = _progress_from_status(run.status)
                    if prog is not None:
                        run.progress = prog
            if session_index is not None and (found := value(update[session_index])) not in (SKIP, None, ""):
                run.session = str(found)
            if audio_index is not None and isinstance(found := value(update[audio_index]), bytes):
                run.audio = found
            if file_index is not None and isinstance(found := value(update[file_index]), str) and found:
                run.file = found
            run.revision += 1

        return read

    def picked(body: dict) -> dict:
        return {"picked": [int(index) for index in body.get("picked") or [] if isinstance(index, int)]}

    def analysis_inputs(body: dict):
        source = checked_source(body.get("source"))
        if not source:
            raise H3Error("Upload a video or audio file, or pick one from Media.")
        project = projects.analysis_target(runtime(), body.get("project"), source)
        values = [source, None, bool(body.get("separate", True)),
                  body.get("separator_model") or DEFAULT_SEPARATOR, body.get("pipeline") or pipeline.DEFAULT_TRANSCRIPTION,
                  body.get("source_language") or "Auto-detect", body.get("target_language") or "",
                  bool(body.get("translate", True)), body.get("translator") or pipeline.TRANSLATOR_HYMT,
                  bool(body.get("aligner", True)), float(body.get("merge_gap", 0.35)),
                  body.get("gemini_model") or DEFAULT_GEMINI_PROMPT_MODEL, body.get("api_key") or "",
                  body.get("notes") or "", bool(body.get("reuse", True)), bool(body.get("refine_timestamps", True)),
                  bool(body.get("translation_context", False)),
                  project,
                  body.get("manual_reply") or "", body.get("style") or pipeline.DEFAULT_STYLE,
                  bool(body.get("rewrite", False)), bool(body.get("shorten_lines", False)),
                  bool(body.get("readings", False)), str(body.get("moss_backend") or ""),
                  str(body.get("moss_model") or "")]
        has_tail = "gemini_transcribe_tier" in body
        has_diar = has_tail or any(
            k in body
            for k in (
                "diarize_speakers",
                "diarization_backend",
                "separate_overlaps",
                "match_voices",
                "voice_group",
                "identity_scope",
                "min_speakers",
                "max_speakers",
            )
        )
        if has_diar:
            values.append(bool(body.get("drama3_tags", True)))
            values.append(str(body.get("cohere_transcript_mode") or "verbatim"))
            values.append(bool(body.get("cohere_vad", True)))
            values.append(bool(body.get("diarize_speakers", True)))
            values.append(bool(body.get("separate_overlaps", False)))
            values.append(bool(body.get("match_voices", False)))
            values.append(str(body.get("voice_group") or ""))
            values.append(str(body.get("identity_scope") or ""))
            values.append(int(body.get("min_speakers") or 0))
            values.append(int(body.get("max_speakers") or 0))
            values.append(str(body.get("diarization_backend") or "nemotron"))
            if has_tail:
                values.append(str(body.get("gemini_transcribe_tier") or "free"))
        elif "cohere_vad" in body:
            values.append(bool(body.get("drama3_tags", True)))
            values.append(str(body.get("cohere_transcript_mode") or "verbatim"))
            values.append(bool(body["cohere_vad"]))
        elif "cohere_transcript_mode" in body:
            values.append(bool(body.get("drama3_tags", True)))
            values.append(str(body.get("cohere_transcript_mode") or "verbatim"))
        elif "drama3_tags" in body:
            values.append(bool(body["drama3_tags"]))
        read_frame = reader(3, session_index=0)

        def read_analysis(run, update):
            read_frame(run, update)
            if run.session and handlers.project_selection(project, run.session):
                run.project = project["name"]

        return values, read_analysis

    @app.post(f"{API}/analyze", include_in_schema=False)
    @guarded
    def analyze(request: Request, body: dict = Body(...)):
        values, read_analysis = analysis_inputs(body)
        return start(request, ANALYZE, SOURCE_KEY, "analyze", handlers.analyze_source, values, read_analysis)

    @app.post(f"{API}/prepare-audio", include_in_schema=False)
    @guarded
    def prepare_audio(request: Request, body: dict = Body(...)):
        values = [checked_source(body.get("source")), None, bool(body.get("separate", True)),
                  body.get("separator_model") or DEFAULT_SEPARATOR, bool(body.get("reuse", True)),
                  body.get("target_language") or ""]
        if not values[0]:
            raise H3Error("Upload a video or audio file, or pick one from Media.")
        return start(request, ANALYZE, SOURCE_KEY, "prepare", handlers.prepare_speech, values,
                     reader(1, file_index=0))

    @app.post(f"{API}/translate", include_in_schema=False)
    @guarded
    def translate(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        load(session_id)
        values = [session_id, picked(body), body.get("target_language") or "",
                  body.get("translator") or pipeline.TRANSLATOR_HYMT,
                  body.get("gemini_model") or DEFAULT_GEMINI_PROMPT_MODEL, body.get("api_key") or "",
                  body.get("notes") or "", bool(body.get("translation_context", False)),
                  body.get("style") or pipeline.DEFAULT_STYLE, bool(body.get("rewrite", False)),
                  bool(body.get("shorten_lines", False)), bool(body.get("readings", False))]
        return start(request, LINES, session_id, "translate", handlers.translate_lines, values, reader(2),
                     session_id=session_id)

    @app.post(f"{API}/refine", include_in_schema=False)
    @guarded
    def refine_lines_route(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        load(session_id)
        values = [
            session_id,
            picked(body),
            body.get("target_language") or "",
            body.get("gemini_model") or DEFAULT_GEMINI_PROMPT_MODEL,
            body.get("api_key") or "",
            body.get("notes") or "",
            body.get("style") or pipeline.DEFAULT_STYLE,
            bool(body.get("shorten_lines", False)),
            bool(body.get("readings", False)),
            bool(body.get("drama3_tags", False)),
        ]
        return start(request, LINES, session_id, "refine", handlers.refine_lines, values, reader(2),
                     session_id=session_id)

    @app.post(f"{API}/shorten", include_in_schema=False)
    @guarded
    def shorten_lines_route(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        load(session_id)
        values = [
            session_id,
            picked(body),
            body.get("target_language") or "",
            body.get("gemini_model") or DEFAULT_GEMINI_PROMPT_MODEL,
            body.get("api_key") or "",
            body.get("notes") or "",
            body.get("style") or pipeline.DEFAULT_STYLE,
            bool(body.get("readings", False)),
        ]
        return start(request, LINES, session_id, "shorten", handlers.shorten_lines, values, reader(2),
                     session_id=session_id)

    @app.post(f"{API}/enhance", include_in_schema=False)
    @guarded
    def enhance_lines_route(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        load(session_id)
        values = [
            session_id,
            picked(body),
            str(body.get("target") or "drama3"),
            body.get("gemini_model") or DEFAULT_GEMINI_PROMPT_MODEL,
            body.get("api_key") or "",
            bool(body.get("refine_translations", False)),
            body.get("style") or pipeline.DEFAULT_STYLE,
            body.get("notes") or "",
            bool(body.get("shorten_lines", False)),
            bool(body.get("readings", False)),
        ]
        return start(request, LINES, session_id, "enhance", handlers.enhance_lines, values, reader(2),
                     session_id=session_id)

    def take_count(body):
        count = body.get("speech_takes", 1)
        if type(count) is not int or count not in (1, 2, 3):
            raise H3Error("Choose 1, 2 or 3 takes per line.")
        return count

    def dub_settings(body: dict) -> list:
        return [body.get("voice_mode") or pipeline.VOICE_LINE, body.get("preset") or "Balance",
                body.get("timing") or pipeline.TIMING_SMART, float(body.get("max_speed", 1.35)),
                int(body.get("parallel", 16))]

    @app.post(f"{API}/preview", include_in_schema=False)
    @guarded
    def preview(request: Request, body: dict = Body(...)):
        if not gpu:
            raise H3Error(STUDIO_ONLY.format("preview a line"))
        session_id = str(body.get("session") or "")
        session = load(session_id)
        fresh = bool(body.get("fresh"))
        indices = body.get("lines") if fresh and "lines" in body else [body.get("line")]
        if (not isinstance(indices, list) or not indices
                or any(not isinstance(index, int) or isinstance(index, bool)
                       or not 0 <= index < len(session.segments) for index in indices)):
            raise H3Error("Pick a line first.")
        callback = handlers.preview_new_take if fresh else handlers.preview_line
        values = [session_id, ",".join(str(index + 1) for index in sorted(set(indices))), *dub_settings(body)]
        denoise_refs = bool(body.get("denoise_references", False))
        if "speech_takes" in body:
            values.extend([str(body.get("tts_engine") or pipeline.DEFAULT_TTS_ENGINE), denoise_refs, take_count(body)])
        elif body.get("tts_engine") or denoise_refs:
            values.append(str(body.get("tts_engine") or pipeline.DEFAULT_TTS_ENGINE))
        if denoise_refs and "speech_takes" not in body:
            values.append(True)
        return start(request, LINES, session_id, "take" if fresh else "preview", callback, values,
                     reader(1, audio_index=0), session_id=session_id)

    def dub_inputs(session_id, body):
        inputs = [session_id, *dub_settings(body), float(body.get("speech_volume", 100)),
                  float(body.get("background_volume", 100)), bool(body.get("keep_original", True)),
                  str(body.get("regenerate") or ""), bool(body.get("word_timing", True))]
        fill_gaps = bool(body.get("fill_empty_with_original", False))
        denoise_refs = bool(body.get("denoise_references", False))
        if "speech_takes" in body:
            return [*inputs, str(body.get("tts_engine") or pipeline.DEFAULT_TTS_ENGINE),
                    bool(body.get("fallback_failed_takes")), fill_gaps, denoise_refs, take_count(body)]
        if body.get("tts_engine") or body.get("fallback_failed_takes") or fill_gaps or denoise_refs:
            inputs.append(str(body.get("tts_engine") or pipeline.DEFAULT_TTS_ENGINE))
        if body.get("fallback_failed_takes") or fill_gaps or denoise_refs:
            inputs.append(bool(body.get("fallback_failed_takes", False)))
        if fill_gaps or denoise_refs:
            inputs.append(fill_gaps)
        if denoise_refs:
            inputs.append(True)
        return inputs

    @app.post(f"{API}/dub", include_in_schema=False)
    @guarded
    def dub(request: Request, body: dict = Body(...)):
        if not gpu:
            raise H3Error(STUDIO_ONLY.format("generate the dub"))
        session_id = str(body.get("session") or "")
        load(session_id)
        values = dub_inputs(session_id, body)
        return start(request, DUB, session_id, "dub", handlers.generate_dub, values, reader(4),
                     session_id=session_id)

    @app.post(f"{API}/align", include_in_schema=False)
    @guarded
    def align(request: Request, body: dict = Body(...)):
        if not (gpu or supports_local_assist("dub_tools")):
            raise H3Error(STUDIO_ONLY.format("align words"))
        session_id = str(body.get("session") or "")
        load(session_id)
        return start(request, WORDS, session_id, "words", handlers.align_words, [session_id], reader(1),
                     session_id=session_id)

    @app.post(f"{API}/remix-gaps", include_in_schema=False)
    @guarded
    def remix_gaps(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        load(session_id)
        enabled = bool(body.get("fill_empty_with_original", False))
        return start(request, REMIX, session_id, "remix", handlers.remix_gaps, [session_id, enabled],
                     reader(1), job=False, session_id=session_id)

    @app.post(f"{API}/remix-mix", include_in_schema=False)
    @guarded
    def remix_mix_route(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        load(session_id)
        sp_vol = float(body["speech_volume"]) if body.get("speech_volume") is not None else None
        bg_vol = float(body["background_volume"]) if body.get("background_volume") is not None else None
        fill_gaps = bool(body["fill_empty_with_original"]) if "fill_empty_with_original" in body and body["fill_empty_with_original"] is not None else None
        return start(
            request, REMIX, session_id, "remix", handlers.remix_mix,
            [session_id, sp_vol, bg_vol, fill_gaps],
            reader(1), job=False, session_id=session_id,
        )

    @app.get(f"{API}/vocal-stem", include_in_schema=False)
    @guarded
    def download_vocal_stem(session: str, request: Request):
        owner_of(request)
        wav_bytes, stem_name = pipeline.build_dub_vocal_stem_wav(session, runtime=runtime())
        return Response(
            wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'attachment; filename="{stem_name}"',
                "Cache-Control": "private, no-cache",
            },
        )


    ctx.start = start
    ctx.reader = reader

    def start_auto(owner, request_session, body, *, batch=False):
        if not gpu:
            raise H3Error(STUDIO_ONLY.format("run Auto mode"))
        if not batch and batches.active(owner):
            raise H3Error("A batch is running. Stop it before starting another Auto run.")
        body = dict(body)
        existing = load(body["session"]) if body.get("session") else None
        prepared = bool(existing and existing.segments)
        analysis = None
        if not prepared:
            same = body.get("target_language") == pipeline.SAME_LANGUAGE
            if same and body.get("rewrite") and body.get("rewrite_by_hand"):
                raise H3Error("Apply the rewrite by hand in Review lines before starting Auto mode.")
            if same and body.get("rewrite"):
                body["style"] = body.get("rewrite_style") or pipeline.DEFAULT_REWRITE_STYLE
            body["source"] = body.get("source") or (str(existing.path("source")) if existing else None)
            if body.get("pipeline") == pipeline.PIPELINE_MANUAL and not body.get("manual_reply"):
                raise H3Error("Paste the transcription reply or analyze this project before starting Auto mode.")
            analysis = analysis_inputs(body)
        # Validate numeric settings before accepting a run.
        dub_inputs("", body)
        if prepared and body.get("target_language") and existing.data.get("target_language"):
            if body["target_language"] != existing.data["target_language"]:
                raise H3Error("The dub language changed. Use Translate again in Review lines before running Auto mode.")
        run = DubRun(owner, SOURCE_KEY, AUTO, task=AUTO, session=existing.id if existing else None, batch=batch)
        run.project = (body.get("project") or {}).get("name") if prepared else None

        def work(run):
            if analysis:
                run.step = "analyze"
                values, read = analysis
                # A draft's source session is not a completed analysis.
                run.session = None
                for update in frames(run, owner, request_session, ANALYZE, handlers.analyze_source, values):
                    read(run, update)
                if run.error:
                    return
                if not run.session or not load(run.session).segments:
                    raise H3Error("Analysis returned no lines to dub.")
            if run.stop_requested:
                raise JobCancelled("Interrupted.")
            session = load(run.session)
            if any(line.get("dub", True) and not line.get("translation") for line in session.segments):
                raise H3Error("Some lines have no new text. Translate or edit them in Review lines, then run Auto again.")
            settings = dict(body)
            settings.setdefault("voice_mode", pipeline.default_voice_mode(
                session.data.get("pipeline"),
                diarized=pipeline.session_has_diarization(session),
            ))
            if pipeline.same_language(session) and not session.data.get("rewrite"):
                settings.setdefault("timing", pipeline.TIMING_MATCH)
            run.step, run.status = "dub", "Generating dub…"
            read = reader(4, file_index=2)
            for update in frames(run, owner, request_session, DUB, handlers.generate_dub,
                                 dub_inputs(run.session, settings)):
                read(run, update)
            if not run.error and not run.file:
                raise H3Error("Generation finished without a dub. Review the session and try again.")

        return runs[AUTO].start(run, work)

    @app.post(f"{API}/auto", include_in_schema=False)
    @guarded
    def auto(request: Request, body: dict = Body(...)):
        return {"run": start_auto(owner_of(request), session_of(request), body).public()}

    def auto_project(owner, name, request_session, api_key):
        data, session = projects.load(runtime(), name)
        return start_auto(owner, request_session, {**data["settings"], "session": session.id,
                          "project": {"name": name, "session": session.id}, "api_key": api_key}, batch=True)

    batches = Batches(auto_project, (lambda session, run: interrupt(
        session, family=run.family, job_id=run.job_id)) if interrupt else None)

    @app.get(f"{API}/batch", include_in_schema=False)
    @guarded
    def read_batch(request: Request):
        rt = runtime()
        return {
            "batch": batches.payload(owner_of(request)),
            "projects": projects.names(rt),
            "summaries": projects.summaries(rt),
        }

    @app.post(f"{API}/batch", include_in_schema=False)
    @guarded
    def start_batch(request: Request, body: dict = Body(...)):
        if not gpu:
            raise H3Error(STUDIO_ONLY.format("batch generate dubs"))
        owner = owner_of(request)
        with admission_lock:
            if active_runs(owner):
                raise H3Error("Wait for the current dubbing action before starting a batch.")
            batches.start(owner, body.get("names"), session_of(request), str(body.get("api_key") or ""))
        return {"batch": batches.payload(owner)}

    @app.post(f"{API}/batch/stop", include_in_schema=False)
    @guarded
    def stop_batch(request: Request):
        owner = owner_of(request)
        return {"message": batches.stop(owner, session_of(request)), "batch": batches.payload(owner)}

    @app.post(f"{API}/subtitles/refine", include_in_schema=False)
    @guarded
    def refine_dub_subtitles(request: Request, body: dict = Body(default={})):
        import json as _json
        from h3_app.dubbing.results import load_player, player_folder, save_player
        from h3_app.subtitle_refiner import project_word_timings, refine_subtitles

        session_id = str(body.get("session") or "")
        session = load(session_id)
        result = load_result(session.data.get("last_output")) if session.data.get("last_output") else None
        target_media = (result.video or result.audio) if result is not None else None
        if result is None or not target_media:
            raise H3Error("Generate a dub first.")
        player = load_player(target_media)
        if player is None or not player.lines:
            raise H3Error("This dub has no player subtitle lines to refine.")
        folder = player_folder(target_media)
        backup_path = folder / "player.pre_refine.json"

        if body.get("revert"):
            if not backup_path.is_file():
                raise H3Error("No pre-refinement subtitle backup is available.")
            prev_lines = _json.loads(backup_path.read_text(encoding="utf-8"))
            player.lines = prev_lines
            save_player(folder, player)
            backup_path.unlink(missing_ok=True)
            return {"ok": True, "reverted": True, "session": payload(session, request)}

        backup_path.write_text(_json.dumps(player.lines, ensure_ascii=False), encoding="utf-8")
        # Map dubbing player lines ({source, translation, start, end, shown_start, shown_end, ...}) to refiner schema.
        refiner_input = [
            {
                "speaker": str(ln.get("speaker") or ""),
                "text": str(ln.get("source") or ""),
                "translation": str(ln.get("translation") or ""),
                "start": float(ln.get("start") or 0.0),
                "end": float(ln.get("end") or 0.0),
                "shown_start": float(ln.get("shown_start", ln.get("start") or 0.0)),
                "shown_end": float(ln.get("shown_end", ln.get("end") or 0.0)),
                "words": ln.get("source_words") or [],
                "_orig_cue": ln,
            }
            for ln in player.lines
        ]
        res = refine_subtitles(
            refiner_input,
            target=str(body.get("target") or "translation"),
            preset=str(body.get("preset") or "natural"),
            instruction=str(body.get("instruction") or ""),
            target_language=str(player.target_language or ""),
            allow_split=body.get("allow_split") if "allow_split" in body else None,
        )
        updated_lines = []
        for ref_cue in res.lines:
            orig_cue = ref_cue.get("_orig_cue") or {}
            updated = dict(orig_cue)
            new_src = str(ref_cue.get("text") or orig_cue.get("source") or "")
            new_trans = str(ref_cue.get("translation") or orig_cue.get("translation") or "")
            new_start = float(ref_cue.get("start", orig_cue.get("start", 0.0)))
            new_end = float(ref_cue.get("end", orig_cue.get("end", new_start)))
            orig_start = float(orig_cue.get("start", 0.0))
            orig_end = float(orig_cue.get("end", orig_start))
            orig_shown_start = float(orig_cue.get("shown_start", orig_start))
            orig_shown_end = float(orig_cue.get("shown_end", orig_end))

            updated["source"] = new_src
            updated["translation"] = new_trans
            updated["start"] = round(new_start, 3)
            updated["end"] = round(new_end, 3)

            # Map shown_start/shown_end proportionally if a cue was split.
            if orig_end > orig_start and (abs(new_start - orig_start) > 1e-3 or abs(new_end - orig_end) > 1e-3):
                r0 = max(0.0, min(1.0, (new_start - orig_start) / (orig_end - orig_start)))
                r1 = max(r0, min(1.0, (new_end - orig_start) / (orig_end - orig_start)))
                shown_dur = max(0.0, orig_shown_end - orig_shown_start)
                s_start = round(orig_shown_start + r0 * shown_dur, 3)
                s_end = round(orig_shown_start + r1 * shown_dur, 3)
            else:
                s_start, s_end = orig_shown_start, orig_shown_end
            updated["shown_start"] = s_start
            updated["shown_end"] = s_end

            # Seamlessly preserve word-level timings on both source and translation tracks.
            if ref_cue.get("words"):
                updated["source_words"] = ref_cue["words"]
            elif orig_cue.get("source_words"):
                updated["source_words"] = project_word_timings(new_src, orig_cue["source_words"], new_start, new_end)
            if orig_cue.get("translation_words"):
                updated["translation_words"] = project_word_timings(new_trans, orig_cue["translation_words"], s_start, s_end)
            updated_lines.append(updated)
        player.lines = updated_lines
        save_player(folder, player)
        return {
            "ok": True,
            "can_revert": True,
            "refine_result": {
                "model": res.model,
                "target": res.target,
                "preset": res.preset,
                "changed_count": res.changed_count,
                "split_count": res.split_count,
            },
            "session": payload(session, request),
        }

    @app.post(f"{API}/export", include_in_schema=False)
    @guarded
    def export(request: Request, body: dict = Body(...)):
        session_id = str(body.get("session") or "")
        session = load(session_id)
        result = load_result(session.data.get("last_output")) if session.data.get("last_output") else None
        if result is None or not result.video or not result.translated_subtitles:
            raise H3Error("Generate a video dub first.")
        mode = str(body.get("subtitles") or "translation")
        if mode not in pipeline.SUBTITLE_MODES:
            raise H3Error("Choose which subtitles to burn in: translation, original or both.")
        picture = body.get("picture", "original")
        if picture not in ("original", "lipsync"):
            raise H3Error("Choose which picture to export: Original or Lip sync.")
        source = {"video": str(result.video), "subtitles": str(result.translated_subtitles),
                  "mode": mode, "lip_sync": picture == "lipsync",
                  "subtitle_options": body.get("subtitle_options")}
        return start(request, EXPORT, session_id, "export", handlers.export_subtitles, [source],
                     reader(1, file_index=0), job=False, session_id=session_id)

    @app.get(f"{API}/run", include_in_schema=False)
    @guarded
    def read_runs(request: Request, session: str = ""):
        owner = owner_of(request)
        found = {}
        for kind, items in runs.items():
            key = SOURCE_KEY if kind in (ANALYZE, AUTO) else session
            run = items.latest(owner, key) if key else None
            found[kind] = run.public() if run is not None else None
        return {"runs": found}

    def owned_run(request: Request, run_id: str) -> DubRun:
        owner = owner_of(request)
        for items in runs.values():
            run = items.items.get(run_id)
            if run is not None and run.owner == owner:
                return run
        raise not_found()

    @app.get(f"{API}/run-audio", include_in_schema=False)
    def run_audio(id: str, request: Request):
        with found():
            run = owned_run(request, id)
        if run.audio is None:
            raise not_found()
        return Response(run.audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get(f"{API}/run-file", include_in_schema=False)
    def run_file(id: str, request: Request):
        with found():
            run = owned_run(request, id)
        if not run.file:
            raise not_found()
        return file_response(run.file, cache="no-store", filename=Path(run.file).name)

    @app.post(f"{API}/interrupt", include_in_schema=False)
    @guarded
    def stop(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        kind = body.get("kind")
        if kind not in runs:
            raise H3Error("Unknown step.")
        run = runs[kind].active(owner, SOURCE_KEY if kind in (ANALYZE, AUTO) else str(body.get("session") or ""))
        if run is None:
            return {"message": "Nothing is running.", "run": None}
        run.stop_requested = True
        if run.job_id is not None and interrupt is not None:
            message = interrupt(session_of(request), family=run.family or FAMILIES.get(kind), job_id=run.job_id)
        else:
            message = "Interrupting…"
        return {"message": message, "run": run.public()}

    # Share (Workshop serves the links) ------------------------------------
    @app.post(f"{API}/share", include_in_schema=False)
    @guarded
    def create_share(request: Request, body: dict = Body(...)):
        owner_of(request)
        if gpu:
            raise H3Error("Share links are made in Workshop. Open this project there.")
        session = load(body.get("session"))
        output = session.data.get("last_output")
        if not output:
            raise H3Error("Generate the dub in Studio first.")
        shares.create(runtime(), Path(output), str(session.data.get("name") or ""))
        return {"session": payload(request, session)}

    @app.delete(f"{API}/share", include_in_schema=False)
    @guarded
    def stop_share(request: Request, session: str):
        owner_of(request)
        loaded = load(session)
        output = loaded.data.get("last_output")
        if output:
            shares.revoke(runtime(), Path(output))
        return {"session": payload(request, loaded)}

    # Files -----------------------------------------------------------------
    @app.get(f"{API}/result-player", include_in_schema=False)
    @guarded
    def result_player(session: str, request: Request):
        owner_of(request)
        loaded = load(session)
        output = loaded.data.get("last_output")
        player = load_player(output) if output else None
        return {"html": _result_player_html(loaded.id, output, player)}

    def latest_result(session_id: str):
        session = load(session_id)
        output = session.data.get("last_output")
        result = load_result(output) if output else None
        if result is None:
            raise not_found()
        return result

    @app.get(f"{API}/track", include_in_schema=False)
    def track(session: str, name: str, request: Request):
        with found():
            owner_of(request)
            player = latest_result(session).player
        path = getattr(player, name, None) if player is not None and name in TRACKS else None
        return file_response(
            path,
            request=request,
            version=_version(path) if path else "",
            accepted_versions=(file_version(path),) if path else (),
            unversioned_cache="private, max-age=3600",
        )

    @app.get(f"{API}/output", include_in_schema=False)
    def output(session: str, name: str, request: Request, inline: bool = False):
        with found():
            owner_of(request)
            result = latest_result(session)
        candidates = [result.video, result.audio, result.lip_sync, *result.subtitles]
        files = {path.name: path for path in candidates if path is not None}
        if name not in files:
            raise not_found()
        target = files[name]
        return file_response(
            target,
            request=request,
            version=_version(target),
            accepted_versions=(file_version(target),),
            unversioned_cache="private, max-age=3600",
            filename=None if inline else name,
        )

    def _is_dubbing_busy(project_id: str) -> str | None:
        try:
            _data, sess = projects.load(runtime(), project_id)
        except H3Error:
            return None
        session_id = sess.id
        last_output = sess.data.get("last_output")
        dub_name = Path(str(last_output)).name if last_output else ""
        for collection in runs.values():
            for item in collection.items.values():
                if item.finished_at is not None:
                    continue
                if (
                    item.session == session_id
                    or item.storyboard_id == session_id
                    or item.kind == AUTO
                    or item.batch
                    or (dub_name and item.dub_video == dub_name)
                ):
                    return "Wait for the current dubbing action before clearing history takes."
        if any(
            q.finished_at is None
            and any(item.key == project_id and item.state in batches.working for item in q.items)
            for q in batches.queues.values()
        ):
            return "Wait for the current dubbing batch before clearing history takes."
        return None

    register_project_busy_check(app, "dubbing", _is_dubbing_busy)

    ctx.batches = batches
    ctx.latest_result = latest_result
