"""Lip-sync planning, manual overrides, shot takes, scoring, and assembly routes for Dubbing."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Body, FastAPI, Request

from h3_app.dubbing import lip_sync_review, session as sessions
from h3_app.dubbing.lip_sync import (
    DEFAULT_LIP_SYNC_ENGINE,
    LipSyncWindow,
    TAKE_ORIGINAL,
    clear_lip_sync_history_takes,
    delete_lip_sync_shot_take,
    filter_lip_sync_windows,
    lip_sync_take_preview_path,
    load_lip_sync_plan,
    load_lip_sync_takes,
    load_manual_overrides,
    revise_lip_sync_plan,
    select_lip_sync_shot_take,
    validate_face_size_range,
    validate_lip_sync_engine,
    validate_lip_sync_options,
)
from h3_app.dubbing.results import load_result, player_folder
from h3_app.errors import H3Error
from h3_app.llm import decisions

from ..page_routes import file_response, file_version, found, not_found, owner_of
from ..page_runs import guarded
from . import presenters
from .page_payloads import API, LIP_SYNC, LIP_SYNC_DETECT, STUDIO_ONLY, _version


def install_lipsync_routes(app: FastAPI, ctx) -> None:
    """Install `/dubbing/api/lip-sync*` endpoints."""
    handlers = ctx.handlers
    gpu = ctx.gpu
    lip_sync_available = ctx.lip_sync_available
    admission_lock = ctx.admission_lock
    h3_values = ctx.h3_values
    load = ctx.load
    start = ctx.start
    reader = ctx.reader
    lip_sync_busy = ctx.lip_sync_busy
    latest_result = ctx.latest_result

    def lip_sync_source(session_id, video=None, video_version=None):
        loaded = load(session_id)
        output = loaded.data.get("last_output")
        result = load_result(output) if output else None
        dub = result.video if result else None
        if dub is None or not dub.is_file():
            raise H3Error("Generate a video dub first.")
        if (video is not None and video != dub.name) or (video_version is not None and video_version != _version(dub)):
            raise H3Error("The dub changed. Open Lip Sync again to review the current video.")
        return loaded, dub

    def checked_lip_sync_plan(dub, revision):
        plan = load_lip_sync_plan(dub)
        if plan is None:
            raise H3Error("Detect faces and speakers before reviewing this dub.")
        if revision is not None and plan["revision"] != revision:
            raise H3Error("The lip-sync plan changed. Review the updated face assignments.")
        return plan

    def _lip_sync_plan_response(sid: str, loaded: sessions.Session, dub: Path) -> dict[str, Any]:
        ver = _version(dub)
        plan = load_lip_sync_plan(dub)
        overrides = load_manual_overrides(dub)
        out = dub.with_name(f"{dub.stem}.lipsync.mp4")
        output = None
        if out.is_file():
            over = _version(out)
            output = {
                "name": out.name,
                "size": out.stat().st_size,
                "url": f"{API}/output?session={sid}&name={quote(out.name)}&v={over}",
                "inline_url": f"{API}/output?session={sid}&name={quote(out.name)}&inline=true&v={over}",
            }
        speakers = {}
        for line in loaded.segments:
            spk = str(line.get("speaker") or "")
            if spk and spk not in speakers:
                speakers[spk] = presenters.speaker_label(spk)
        raw_takes = load_lip_sync_takes(dub)
        review_shots = lip_sync_review.review_shots(plan)
        takes_shots: dict[str, Any] = {}
        for s_key, entry in (raw_takes.get("shots") or {}).items():
            if not isinstance(entry, dict):
                continue
            enriched_list = []
            review_shot = review_shots.get(s_key)
            for tk in entry.get("takes") or ():
                coverage = lip_sync_review.take_coverage(review_shot, tk)
                item = {
                    "id": tk.get("id"),
                    "number": tk.get("number"),
                    "shot_index": tk.get("shot_index"),
                    "speaker": tk.get("speaker"),
                    "created_at": tk.get("created_at"),
                    "engine": tk.get("engine"),
                    "settings": tk.get("settings") or {},
                    "track_id": tk.get("track_id"),
                    "coverage": coverage,
                    "review": lip_sync_review.current_review(review_shot, tk, coverage),
                    "preview_url": (
                        f"{API}/lip-sync-take-preview?session={sid}"
                        f"&shot_key={quote(s_key)}&take_id={quote(str(tk.get('id') or ''))}"
                        f"&v={quote(str(tk.get('preview_file') or tk.get('created_at') or ''))}"
                    ),
                }
                enriched_list.append(item)
            takes_shots[s_key] = {
                "active_take_id": entry.get("active_take_id") or TAKE_ORIGINAL,
                "recommended_take_id": lip_sync_review.recommended_take(enriched_list),
                "takes": enriched_list,
            }
        return {
            "session": sid,
            "video": dub.name,
            "video_version": ver,
            "video_url": f"{API}/output?session={sid}&name={quote(dub.name)}&inline=true&v={ver}",
            "speakers": speakers,
            "plan": plan,
            "overrides": {f"{s}:{spk}": tid for (s, spk), tid in overrides.items()},
            "take_scoring": decisions.enabled(),
            "output": output,
            "takes": {
                "shots": takes_shots,
                "assembled": raw_takes.get("assembled"),
            },
        }

    @app.get(f"{API}/lip-sync-plan", include_in_schema=False)
    @guarded
    def lip_sync_plan(session: str, request: Request, video: str | None = None, video_version: str | None = None):
        owner_of(request)
        loaded, dub = lip_sync_source(session, video, video_version)
        return _lip_sync_plan_response(session, loaded, dub)

    @app.post(f"{API}/lip-sync-detect", include_in_schema=False)
    @guarded
    def lip_sync_detect(request: Request, body: dict = Body(...)):
        if not lip_sync_available:
            raise H3Error(STUDIO_ONLY.format("detect faces and speakers"))
        session_id = str(body.get("session") or "")
        _, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
        force = bool(body.get("force", False))
        return start(
            request, LIP_SYNC_DETECT, session_id, LIP_SYNC_DETECT,
            partial(handlers.detect_lip_sync, gemini_api_key=body.get("api_key")),
            [session_id, force, str(dub)], reader(1), session_id=session_id, dub_video=dub.name,
        )

    @app.post(f"{API}/lip-sync-overrides", include_in_schema=False)
    @guarded
    def lip_sync_overrides_save(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        edits = {}
        reset = set()
        raw_overrides = body.get("overrides") or []
        if isinstance(raw_overrides, list):
            for item in raw_overrides:
                if not isinstance(item, dict) or "shot_index" not in item or not item.get("speaker"):
                    raise H3Error("Each face override needs shot_index and speaker.")
                key = (int(item["shot_index"]), str(item["speaker"]))
                if item.get("reset"):
                    edits.pop(key, None)
                    reset.add(key)
                else:
                    track_id = item.get("track_id")
                    reset.discard(key)
                    edits[key] = None if track_id is None else int(track_id)
        with admission_lock:
            loaded, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            if lip_sync_busy(dub.name):
                raise H3Error("Wait for the current lip-sync operation before changing assignments.")
            plan = checked_lip_sync_plan(dub, body.get("plan_revision"))
            revise_lip_sync_plan(
                dub, plan, edits, reset=reset, clear=bool(body.get("clear")),
                visual_speakers=(loaded.data.get("transcript") or {}).get("visual_speakers"),
            )
            return _lip_sync_plan_response(session_id, loaded, dub)

    def _lip_sync_request_options(request: Request, body: dict):
        engine = body.get("engine")
        if engine is not None:
            engine = validate_lip_sync_engine(engine)
        validated_options = validate_lip_sync_options(
            bbox_shift=body.get("bbox_shift"),
            inference_steps=body.get("inference_steps"),
            guidance_scale=body.get("guidance_scale"),
            tbdub_mode=body.get("tbdub_mode"),
        )
        h3_refinement = None
        if h3_values is not None and (engine or DEFAULT_LIP_SYNC_ENGINE) == "h3":
            from h3_app.refinement import H3_REFINEMENT_FIELDS

            raw_h3 = h3_values(owner_of(request)) or {}
            h3_refinement = {name: raw_h3[name] for name in H3_REFINEMENT_FIELDS if name in raw_h3}
        return engine, validated_options, h3_refinement

    @app.post(f"{API}/lip-sync", include_in_schema=False)
    @guarded
    def lip_sync(request: Request, body: dict = Body(...)):
        if not lip_sync_available:
            raise H3Error(STUDIO_ONLY.format("run lip sync"))
        session_id = str(body.get("session") or "")
        raw_overrides = body.get("overrides")
        overrides: list[tuple[int, str, int | None]] | None = None
        if isinstance(raw_overrides, list) and raw_overrides:
            overrides = []
            for item in raw_overrides:
                if not isinstance(item, dict) or "shot_index" not in item or not item.get("speaker"):
                    raise H3Error("Each face override needs shot_index and speaker.")
                track_id = item.get("track_id")
                overrides.append((int(item["shot_index"]), str(item["speaker"]),
                                  None if track_id is None else int(track_id)))
        engine, validated_options, h3_refinement = _lip_sync_request_options(request, body)
        strength = body.get("strength")
        feather = body.get("feather")
        raw_min = body.get("min_face_size")
        raw_max = body.get("max_face_size")
        if raw_min is not None or raw_max is not None:
            min_size, max_size = validate_face_size_range(raw_min, raw_max)
        else:
            min_size, max_size = 0.0, 1.0
        with admission_lock:
            _, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            values = [session_id, overrides, strength, feather]
            revision = body.get("plan_revision")
            if revision is not None:
                if overrides:
                    raise H3Error("Save changes to face assignments before rendering the reviewed plan.")
                plan = checked_lip_sync_plan(dub, revision)
                if plan.get("windows_count") == 0:
                    raise H3Error("No render windows. Review the speaker assignments first.")
                if (isinstance(plan.get("windows"), list) and plan["windows"]
                        and (raw_min is not None or raw_max is not None)):
                    planned = [LipSyncWindow(**w) for w in plan["windows"]]
                    if not filter_lip_sync_windows(planned, min_face_size=min_size, max_face_size=max_size):
                        raise H3Error("No speaking windows fall within the selected face size range. Widen the range or manually select a face.")
                values.extend((str(dub), revision))
            return start(
                request, LIP_SYNC, session_id, LIP_SYNC,
                partial(
                    handlers.lip_sync_video,
                    gemini_api_key=body.get("api_key"),
                    min_face_size=raw_min,
                    max_face_size=raw_max,
                    engine=engine,
                    bbox_shift=validated_options.get("bbox_shift"),
                    inference_steps=validated_options.get("inference_steps"),
                    guidance_scale=validated_options.get("guidance_scale"),
                    tbdub_mode=validated_options.get("tbdub_mode"),
                    refinement=h3_refinement,
                ),
                values, reader(1, file_index=0), session_id=session_id, dub_video=dub.name,
            )

    @app.get(f"{API}/lip-sync-take-preview", include_in_schema=False)
    def lip_sync_take_preview(session: str, shot_key: str, take_id: str, request: Request):
        with found():
            owner_of(request)
            result = latest_result(session)
        dub = result.video
        if dub is None or not dub.is_file():
            raise not_found()
        preview = lip_sync_take_preview_path(dub, shot_key, take_id)
        if preview is None:
            with admission_lock:
                preview = lip_sync_take_preview_path(dub, shot_key, take_id, build_missing=not lip_sync_busy(dub.name))
        if preview is None:
            raise not_found()
        return file_response(
            preview,
            request=request,
            version=preview.name,
            accepted_versions=(file_version(preview),),
            unversioned_cache="private, max-age=3600",
        )

    @app.post(f"{API}/lip-sync-take-select", include_in_schema=False)
    @guarded
    def lip_sync_take_select(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        shot_key = str(body.get("shot_key") or "")
        take_id = str(body.get("take_id") or "")
        delete = bool(body.get("delete", False))
        if not shot_key or not take_id:
            raise H3Error("Provide shot_key and take_id.")
        with admission_lock:
            loaded, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            if lip_sync_busy(dub.name):
                raise H3Error("Wait for the current lip-sync operation before changing shot takes.")
            if delete:
                delete_lip_sync_shot_take(dub, shot_key, take_id)
            else:
                select_lip_sync_shot_take(dub, shot_key, take_id)
            return _lip_sync_plan_response(session_id, loaded, dub)

    @app.post(f"{API}/lip-sync-clear-history", include_in_schema=False)
    @guarded
    def lip_sync_clear_history(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        with admission_lock:
            loaded, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            if lip_sync_busy(dub.name):
                raise H3Error("Wait for the current lip-sync operation before clearing history takes.")
            outcome = clear_lip_sync_history_takes(dub)
            removed = int(outcome.get("removed_takes", 0))
            kept = int(outcome.get("kept_takes", 0))
            removed_files = int(outcome.get("removed_files", 0))
            if removed or removed_files:
                message = f"Cleared {removed} history take(s) across shots (kept {kept} active)."
            else:
                message = f"No history takes to clear (kept {kept} active)."
            return {**_lip_sync_plan_response(session_id, loaded, dub), "outcome": outcome, "message": message}

    @app.post(f"{API}/lip-sync-shots", include_in_schema=False)
    @guarded
    def lip_sync_shots(request: Request, body: dict = Body(...)):
        if not lip_sync_available:
            raise H3Error(STUDIO_ONLY.format("render shot takes"))
        session_id = str(body.get("session") or "")
        raw_keys = body.get("shot_keys")
        if not isinstance(raw_keys, list) or not raw_keys:
            raise H3Error("Select at least one shot to render.")
        shot_keys = [str(k) for k in raw_keys if k]
        fresh = bool(body.get("fresh", True))
        engine, validated_options, h3_refinement = _lip_sync_request_options(request, body)
        strength = body.get("strength")
        feather = body.get("feather")
        with admission_lock:
            _, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            revision = body.get("plan_revision")
            checked_lip_sync_plan(dub, revision)
            return start(
                request, LIP_SYNC, session_id, "lip-sync-shots",
                partial(
                    handlers.lip_sync_shots,
                    fresh=fresh,
                    engine=engine,
                    bbox_shift=validated_options.get("bbox_shift"),
                    inference_steps=validated_options.get("inference_steps"),
                    guidance_scale=validated_options.get("guidance_scale"),
                    tbdub_mode=validated_options.get("tbdub_mode"),
                    refinement=h3_refinement,
                ),
                [session_id, shot_keys, strength, feather, str(dub), revision],
                reader(1), session_id=session_id, dub_video=dub.name, shot_keys=shot_keys,
            )

    @app.post(f"{API}/lip-sync-score-takes", include_in_schema=False)
    @guarded
    def lip_sync_score_takes(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        shot_key = str(body.get("shot_key") or "")
        key = decisions.key_or_none(body.get("api_key"))
        if not key:
            raise H3Error("Enable Gemini Decision and configure a Gemini API key in System to score lip-sync takes.")
        with admission_lock:
            _, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            plan = checked_lip_sync_plan(dub, body.get("plan_revision"))
            shot = lip_sync_review.review_shots(plan).get(shot_key)
            entry = load_lip_sync_takes(dub)["shots"].get(shot_key) or {}
            candidates = [take for take in entry.get("takes", ())
                          if lip_sync_review.take_coverage(shot, take) == "complete"]
            if not candidates:
                raise H3Error("Render a complete take for this shot's current face and speaking windows first.")

            def score():
                for update in lip_sync_review.score_shot_takes(dub, shot, candidates, key=key):
                    if isinstance(update, str):
                        yield None, update
                        continue
                    # Yield before committing so an interrupted page run discards an in-flight result.
                    yield None, "Saving take score…"
                    with admission_lock:
                        checked_lip_sync_plan(dub, plan["revision"])
                        lip_sync_review.save_take_review(dub, shot_key, *update)

            return start(request, LIP_SYNC, session_id, "lip-sync-score-takes", score, [], reader(1),
                         job=False, session_id=session_id, dub_video=dub.name)

    @app.post(f"{API}/lip-sync-assemble", include_in_schema=False)
    @guarded
    def lip_sync_assemble(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        with admission_lock:
            _, dub = lip_sync_source(session_id, body.get("video"), body.get("video_version"))
            return start(
                request, LIP_SYNC, session_id, "lip-sync-assemble",
                handlers.lip_sync_assemble,
                [session_id, str(dub)],
                reader(1, file_index=0), session_id=session_id, dub_video=dub.name,
            )

