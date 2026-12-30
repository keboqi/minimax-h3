"""Sound Stage's optional post-draw segmentation and effect editing routes."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
import contextvars
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from fastapi import Body, Request

from h3_app.soundstage import effect_enhancement
from h3_app.soundstage.geometry import layers as depth_layers
from h3_app.soundstage.results import planning_audio
from h3_app.soundstage.visual_timing import shot_speech_cues
from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_gpu import is_cpu_only, supports_local_assist

from ..job_bindings import owned_generation
from ..page_runs import guarded
from . import effect_depth, effect_normal, effect_regions, effects_pass, visuals
from .page_common import PageRun, file_response, found, not_found, run_job, timeline_payload, writer_service
from .page_store import editing
from .project_visuals import planning_mix

SEGMENT, ENHANCE, REFINE_MASK = "segment_effects", "enhance_effects", "refine_effect_mask"
GENERATE_VFX = "generate_vfx"
EFFECT_RUNS = (SEGMENT, ENHANCE, REFINE_MASK, GENERATE_VFX)
WRITER_BATCH_SIZE = 8
MAX_TOTAL_REGIONS = 24


def _grounding_context(item):
    layers = item["applied"] if item.get("applied") is not None else item.get("default", ())
    return {
        "prompt": item.get("prompt", ""),
        "beat": item.get("beat", ""),
        "subjects": [s["key"] for s in item.get("subjects_info") or () if s.get("key")],
        "effects": list(dict.fromkeys(layer["preset"] for layer in layers if layer.get("preset"))),
    }


def install_effect_routes(app, *, api, export, store, gpu, runs, owner_of, session_of, project, payload,
                          mix_of, check_available, video_settings, plan_payload):
    def has_gpu() -> bool:
        return bool((gpu and not is_cpu_only()) or supports_local_assist("soundstage_geometry"))

    def effect_context(name, editing_data=None):
        if editing_data is None:
            data, audio, mix, settings = mix_of(name, strict=True)
        else:
            # The caller already has the project transaction. Bind against its
            # snapshot without opening a second transaction to normalize the plan.
            _, result = project(name)
            data = editing_data
            audio, mix = planning_mix(name, data, result, export, strict=True)
            settings = video_settings(data, export.engines)
        root = export.deps.runtime_config().output_dir
        saved = visuals.read_plan(audio, settings["limit"])
        record = visuals.read_stills(audio, root)
        plan = plan_payload(name, saved, float(mix.get("duration") or 0), record, mix.get("voices", {}),
                            root, audio, settings)
        items = effects_pass.inventory(audio, root, plan["rows"], plan["subjects"], data,
                                       speech=shot_speech_cues(mix), depth_model=settings["depth_model"],
                                       normal_model=settings["normal_model"])
        if not items:
            raise H3Error("Draw the shots before enhancing their effects.")
        return (
            visuals.stills_dir(audio, root),
            items,
            timeline_payload(mix)["sounds"],
            settings,
            plan.get("art_style", ""),
        )

    def effect_inputs(name, editing_data=None):
        folder, items, sounds, _, _ = effect_context(name, editing_data)
        return folder, items, sounds

    def find_effect_shot(items, body):
        item = next((item for item in items if item["shot_id"] == body.get("shot_id")), None)
        if item is None or item["image"] != body.get("image"):
            raise H3Error("This shot changed. Open its current effects and try again.")
        return item

    def start_effect_job(request, name, kind, status, work):
        owner = owner_of(request)
        run = PageRun(owner, name, kind)
        run.status = status
        with runs.lock:
            check_available(owner, name)
            runs.start(run, work)
        return {"video_run": run.public(None)}

    def run_visual_job(run, owner, session, generate):
        callback = owned_generation(generate, "drama3_visuals")
        try:
            for _ in run_job(run, owner, session, "drama3_visuals", [], callback):
                pass
        finally:
            run.job_id, run.family = None, None

    def await_writer_reply(pool, run, fn, *args, timeout_message: str, **kwargs):
        ctx = contextvars.copy_context()
        future = pool.submit(ctx.run, fn, *args, **kwargs)
        deadline = time.monotonic() + visuals.PLAN_TIMEOUT
        while not run.stop_requested:
            try:
                return future.result(timeout=visuals.PLAN_TICK)
            except FuturesTimeout:
                if time.monotonic() >= deadline:
                    raise H3Error(timeout_message) from None
        return None

    def saved_shot_regions(data: dict, shot_id: str, image: str) -> dict:
        entry = (data.get("video_effect_regions") or {}).get(shot_id) or {}
        return dict(entry.get("regions", {})) if entry.get("image") == image else {}

    def save_shot_regions(data: dict, shot_id: str, image: str, updates: dict) -> None:
        fixes = data.setdefault("video_effect_regions", {})
        fixes[shot_id] = {"image": image, "regions": {**saved_shot_regions(data, shot_id, image), **updates}}

    def missing_depth_for(folder, target_items, depth_model):
        get_services = getattr(export.deps, "generation_services", None)
        if not callable(get_services) or get_services() is None:
            return []
        return effect_depth.missing_stills(folder, [item["image"] for item in target_items], depth_model)

    def missing_normal_for(folder, target_items, normal_model):
        if not effect_normal.is_enabled(normal_model):
            return []
        get_services = getattr(export.deps, "generation_services", None)
        if not callable(get_services) or get_services() is None:
            return []
        return effect_normal.missing_stills(folder, [item["image"] for item in target_items], normal_model)

    @app.post(f"{api}/project/video/effects/segment", include_in_schema=False)
    @guarded
    def segment_effects(name: str, request: Request, body: dict = Body(default={})):
        return start_segmentation(name, request, body, include_geometry=False)

    @app.post(f"{api}/project/video/effects/generate-all", include_in_schema=False)
    @guarded
    def generate_all_vfx(name: str, request: Request, body: dict = Body(default={})):
        # The combined action only fills gaps. Never forward force or shot overrides.
        options = {k: body[k] for k in ("writer", "verify_masks") if k in body}
        return start_segmentation(name, request, options, include_geometry=True)

    def start_segmentation(name, request, body, *, include_geometry):
        if not has_gpu():
            raise H3Error("Open Sound Stage on the GPU server to run SAM 3.1.")
        folder, items, _, settings, _ = effect_context(name)
        depth_model = settings["depth_model"]
        normal_model = settings["normal_model"]
        target_items = [find_effect_shot(items, body)] if body.get("shot_id") else items
        force_resegment = bool(body.get("force", False))
        only_fallback = bool(body.get("only_fallback", False))
        verify_masks = bool(body.get("verify_masks", False))
        pending_map: dict[tuple[str, tuple[str, ...]], dict] = {}
        for item in target_items:
            is_non_vlm = (item.get("grounding_report") or {}).get("source") != "vlm"
            if item["regions"] is None or force_resegment or (only_fallback and is_non_vlm):
                key = (item["image"], tuple(item["labels"]))
                pending_map.setdefault(key, item)
        pending = sorted(pending_map)
        clear_overrides = force_resegment or only_fallback
        depths = missing_depth_for(folder, target_items, depth_model) if include_geometry else []
        normals = missing_normal_for(folder, target_items, normal_model) if include_geometry else []
        if not pending and not depths and not normals:
            if include_geometry:
                return {**payload(owner_of(request), name), "message": "All enabled VFX maps and masks are ready."}
            return {**payload(owner_of(request), name), "message": "Shot regions are already available."}
        owner, session = owner_of(request), session_of(request)
        runtime = export.deps.runtime_config()
        refine_roles = bool(body.get("decision_refine", False))
        writer = writer_service(body)
        decision_key = str(body.get("gemini_api_key") or (writer[1] if len(writer) > 1 else "") or "")

        def work(run):
            failures = []
            resegmented_images: set[str] = set()
            total_proposed = 0
            total_matched = 0

            def segment():
                nonlocal total_proposed, total_matched
                services = export.deps.generation_services()
                if pending:
                    effect_regions.prepare(services, runtime=runtime)

                    def requests():
                        for key in pending:
                            item = pending_map[key]
                            subjects = {
                                s["key"]: {"kind": s.get("kind", ""), "anchor": s.get("description", "")}
                                for s in item.get("subjects_info") or () if s.get("key")
                            }
                            yield folder / key[0], key[1], _grounding_context(item), subjects

                    def update_status(message):
                        if not run.stop_requested:
                            run.status = message

                    run.status = f"Grounding {len(pending)} shots for SAM 3.1…"
                    results = effect_regions.segment_stills(
                        requests(), services, runtime, writer=writer, api_key=decision_key,
                        verify_masks=verify_masks, refine_roles=refine_roles, on_status=update_status,
                    )
                    for index, result in enumerate(results, 1):
                        image, _ = pending[index - 1]
                        check_cancelled()
                        try:
                            if isinstance(result, Exception):
                                raise result
                            rep = effect_regions.read_grounding_report(folder, image)
                            if rep:
                                total_proposed += int(rep.get("proposed_count") or 0)
                                total_matched += int(rep.get("matched_count") or 0)
                                run.status = (
                                    f"Shot {index}/{len(pending)}: VLM detected {rep.get('proposed_count', 0)}"
                                    f" → SAM caught {rep.get('matched_count', 0)}"
                                )
                            if clear_overrides:
                                resegmented_images.add(image)
                        except (H3Error, OSError) as exc:
                            check_cancelled()
                            failures.append(str(exc))
                        yield run.status
                if clear_overrides and resegmented_images:
                    with editing(store, name) as data:
                        fixes = data.get("video_effect_regions")
                        if isinstance(fixes, dict):
                            for shot_item in target_items:
                                if shot_item["image"] in resegmented_images:
                                    fixes.pop(shot_item["shot_id"], None)
            def geometry():
                def progress(label):
                    def update(index, total):
                        if not run.stop_requested:
                            run.status = f"{label} {index}/{total}…"
                    return update

                depth_count, normal_count = effect_depth.ensure_stills_depth_and_normal(
                    folder, depths, normals, depth_model, normal_model,
                    export.deps.generation_services(), runtime,
                    on_depth_progress=progress("Depth"), on_normal_progress=progress("Normals"),
                    on_joint_progress=progress("Depth & normals"),
                )
                check_cancelled()
                # Individual sidecar failures are logged and skipped by the
                # estimators. Don't report a successful pass with missing maps.
                if depth_count < len(depths) or normal_count < len(normals):
                    left_d = missing_depth_for(folder, target_items, depth_model)
                    left_n = missing_normal_for(folder, target_items, normal_model)
                    if left_d or left_n:
                        raise H3Error(
                            f"Still missing {len(left_d)} depth maps and {len(left_n)} normal maps. "
                            "Check the model logs and retry Generate All."
                        )

            def generate():
                if not depths and not normals:
                    yield from segment()
                    return
                # Only overlap independent resident runners. ComfyUI shares model
                # state across workflows and must finish geometry before SAM.
                parallel = (
                    pending and effect_regions._h3_serve_sam31_available(runtime) is not None
                    and (not depths or effect_depth._h3_serve_depth_ready(depth_model, runtime))
                    and (not normals or effect_normal._h3_serve_normal_ready(normal_model, runtime))
                )
                if parallel:
                    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vfx-geometry") as pool:
                        maps = pool.submit(contextvars.copy_context().run, geometry)
                        yield from segment()
                        maps.result()
                else:
                    geometry()
                    check_cancelled()
                    if pending and not run.stop_requested:
                        yield from segment()
                run.revision += 1
                yield run.status

            run_visual_job(run, owner, session, generate)
            if pending and len(failures) == len(pending):
                raise H3Error(f"SAM 3.1 could not segment these shots. {failures[0]}")
            if include_geometry and not run.stop_requested:
                run.status = "VFX generation finished."
                if failures:
                    run.status += f" {len(failures)} SAM shots failed and can be retried."
            elif pending:
                run.status = f"Processed {len(pending) - len(failures)} shots."
                if total_proposed:
                    run.status += f" VLM detected {total_proposed} → SAM caught {total_matched}."
                if failures:
                    run.status += f" {len(failures)} failed and can be retried."

        if include_geometry:
            return start_effect_job(request, name, GENERATE_VFX, "Preparing depth, normals and SAM 3.1…", work)
        return start_effect_job(request, name, SEGMENT, "Preparing SAM 3.1…", work)

    def current_prompt(name, include_manual, editing_data=None, *, include_shot_prompt=False):
        _, items, sounds = effect_inputs(name, editing_data)
        shots, token = effects_pass.prompt_input(items, sounds, include_manual, include_shot_prompt=include_shot_prompt)
        if not shots:
            raise H3Error("No eligible shots are available for enhancement with these options.")
        return shots, token

    def store_effect_proposal(name, include_manual, *, reply=None, decisions=None, expected=None):
        with editing(store, name) as data:
            shots, token = current_prompt(name, include_manual, data)
            if expected is not None and token != expected:
                raise H3Error("The shots changed while the writer was working. Generate a new proposal.")
            if decisions is None:
                decisions = effect_enhancement.check_reply(reply, shots, token)
            data["video_effect_proposal"] = {"id": uuid4().hex, "revision": token,
                                             "include_manual": include_manual, "decisions": decisions}

    @app.post(f"{api}/project/video/effects/prompt", include_in_schema=False)
    @guarded
    def effects_prompt(name: str, request: Request, body: dict = Body(default={})):
        owner_of(request)
        shots, token = current_prompt(name, body.get("include_manual") is True, include_shot_prompt=True)
        return {"prompt": effect_enhancement.copy_prompt(shots, token, export.deps.runtime_config())}

    @app.post(f"{api}/project/video/effects/generate", include_in_schema=False)
    @guarded
    def generate_effects(name: str, request: Request, body: dict = Body(...)):
        include_manual = body.get("include_manual") is True
        audit_with_decision = bool(body.get("decision_audit", False))
        folder, items, sounds = effect_inputs(name)
        shots, token = effects_pass.prompt_input(items, sounds, include_manual, include_shot_prompt=False)
        if not shots:
            raise H3Error("No eligible shots are available for enhancement with these options.")
        writer = writer_service(body)
        decision_key = str(body.get("gemini_api_key") or (writer[1] if len(writer) > 1 else "") or "")
        runtime = export.deps.runtime_config()

        def work(run):
            batches = [shots[first:first + WRITER_BATCH_SIZE] for first in range(0, len(shots), WRITER_BATCH_SIZE)]
            decisions = []
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-effects-writer")
            try:
                for index, batch in enumerate(batches, 1):
                    if run.stop_requested:
                        return
                    run.status = f"Writing visual effects · batch {index}/{len(batches)}…"
                    def _on_batch_status(msg, idx=index, total=len(batches)):
                        run.status = f"Visual effects batch {idx}/{total}: {msg}"

                    if decisions:
                        previous = batches[index - 2][-1]
                        if previous["shot_number"] + 1 == batch[0]["shot_number"]:
                            # Carry the proposed lighting across a writer batch boundary.
                            prior = {"beat": previous["beat"],
                                     "effects": decisions[-1].get("effects", previous["effects"])}
                            batch = [{**batch[0], "previous_shot": prior}, *batch[1:]]
                    with TemporaryDirectory() as scratch:
                        media_values = effects_pass.batch_media_inputs(folder, items, batch, scratch)
                        reply = await_writer_reply(
                            pool,
                            run,
                            effect_enhancement.generate_reply,
                            batch,
                            token,
                            writer,
                            runtime,
                            media_values=media_values,
                            on_status=_on_batch_status,
                            should_stop=lambda: run.stop_requested,
                            timeout_message="The effects writer timed out. Try again or paste a reply.",
                        )
                    if reply is None:
                        return
                    decisions.extend(effect_enhancement.check_reply(reply, batch, token, verify_revision=False))
                if audit_with_decision and not run.stop_requested:
                    folder_dir, shot_items, _, _, _ = effect_context(name)
                    by_sid = {it["shot_id"]: it for it in shot_items}
                    for dec_item in decisions:
                        if dec_item.get("action") == "replace" and dec_item.get("effects"):
                            shot_info = by_sid.get(dec_item.get("shot_id"))
                            if shot_info and shot_info.get("image"):
                                qc = effect_enhancement.audit_effect_stack_with_decision(
                                    folder_dir / shot_info["image"],
                                    dec_item["effects"],
                                    shot_prompt=str(shot_info.get("prompt") or ""),
                                    api_key=decision_key,
                                )
                                if isinstance(qc, dict):
                                    dec_item["decision_qc"] = qc
                                    if not qc.get("pass", True):
                                        warns = list(dec_item.get("warnings") or ())
                                        warns.append("Gemini Decision flagged effect stack balance or scene fit.")
                                        dec_item["warnings"] = warns
                with runs.lock:
                    if not run.stop_requested:
                        store_effect_proposal(name, include_manual, decisions=decisions, expected=token)
                        run.status = "Effects proposal ready to preview."
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        return start_effect_job(request, name, ENHANCE, "Writing visual effects…", work)

    @app.post(f"{api}/project/video/effects/reply", include_in_schema=False)
    @guarded
    def paste_effects(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        reply = body.get("reply")
        if not isinstance(reply, str) or not reply.strip():
            raise H3Error("Paste the writer's JSON reply.")
        with runs.lock:
            check_available(owner, name)
            store_effect_proposal(name, body.get("include_manual") is True, reply=reply)
        return payload(owner, name)

    @app.post(f"{api}/project/video/effects/apply", include_in_schema=False)
    @guarded
    def apply_effects(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        with runs.lock, editing(store, name) as data:
            check_available(owner, name)
            proposal = data.get("video_effect_proposal")
            if not proposal or proposal["id"] != body.get("id"):
                raise H3Error("This proposal changed. Review the current proposal before applying.")
            _, items, sounds = effect_inputs(name, data)
            _, token = effects_pass.prompt_input(items, sounds, proposal["include_manual"])
            if token != proposal["revision"]:
                raise H3Error("The shots changed. Generate a new proposal.")
            by_id = {item["shot_id"]: item for item in items}
            stacks = data.setdefault("video_effect_stacks", {})
            shot_proposals = data.get("video_effect_shot_proposals")
            for decision in proposal["decisions"]:
                if decision["action"] == "replace":
                    shot_id = decision["shot_id"]
                    stacks[shot_id] = {"image": by_id[shot_id]["image"], "effects": decision["effects"]}
                    if isinstance(shot_proposals, dict):
                        shot_proposals.pop(shot_id, None)
            data.pop("video_effect_proposal")
        return payload(owner, name)

    def parse_shot_enhance_options(item, body):
        raw_dir = body.get("direction")
        if raw_dir is not None and not isinstance(raw_dir, str):
            raise H3Error("Enhancement direction must be text.")
        direction = " ".join((raw_dir or "").split())[:400]
        draft_raw = body.get("draft_effects")
        draft_effects = None
        if draft_raw is not None:
            region_ids = {region["id"] for region in item["regions"] or ()}
            draft_effects = effect_enhancement.check_stack(draft_raw, region_ids)
        return draft_effects, direction

    def build_shot_prompt_state(items, sounds, settings, art_style, item, draft_effects, direction):
        shot_input, token = effects_pass.shot_prompt_input(
            items,
            sounds,
            item["shot_id"],
            style_preset=settings["preset"],
            art_style=art_style,
            orientation=settings["orientation"],
            draft_effects=draft_effects,
            user_direction=direction,
        )
        can_add = bool(has_gpu() and len(item["regions"] or ()) < MAX_TOTAL_REGIONS)
        return shot_input, token, can_add

    def materialize_new_shot_regions(run, owner, session, name, body, folder, item, new_reqs, runtime):
        if not new_reqs:
            return {}, []
        if not has_gpu():
            return {}, ["Skipped new object segments because GPU segmentation is unavailable here."]
        id_map = {}
        warnings = []
        run.status = f"Segmenting {len(new_reqs)} new object(s) for shot {item['index'] + 1} with SAM 3.1…"

        def generate():
            services = export.deps.generation_services()
            effect_regions.prepare(services)
            created, seg_map, skipped = effect_regions.segment_new_regions(
                folder / item["image"],
                new_reqs,
                item["regions"],
                services,
                runtime,
                max_total=MAX_TOTAL_REGIONS,
            )
            check_cancelled()
            if created:
                with editing(store, name) as data:
                    _, current_items, _ = effect_inputs(name, data)
                    current_item = find_effect_shot(current_items, body)
                    saved_regions = saved_shot_regions(data, item["shot_id"], item["image"])
                    used_ids = {r["id"] for r in current_item["regions"] or ()} | set(saved_regions)
                    remapped_created = {}
                    next_num = 1
                    for old_cid, cspec in created.items():
                        final_cid = old_cid
                        if final_cid in used_ids:
                            final_cid, next_num = effect_regions.next_custom_id(used_ids, next_num)
                        used_ids.add(final_cid)
                        remapped_created[final_cid] = {**cspec, "id": final_cid}
                        for new_key, target_cid in list(seg_map.items()):
                            if target_cid == old_cid:
                                seg_map[new_key] = final_cid
                    save_shot_regions(data, item["shot_id"], item["image"], remapped_created)
            id_map.update(seg_map)
            if skipped:
                warnings.append(f"SAM 3.1 found no mask for: {', '.join(skipped)}.")
            yield run.status

        try:
            run_visual_job(run, owner, session, generate)
        except H3Error as exc:
            if run.stop_requested:
                raise
            warnings.append(f"Skipped new object segments ({exc}).")
        return id_map, warnings

    def commit_shot_proposal(name, body, shot_input, decision, id_map, warnings):
        with editing(store, name) as data:
            _, latest_items, _ = effect_inputs(name, data)
            latest_item = find_effect_shot(latest_items, body)
            resolved = effect_enhancement.resolve_shot_stack(
                decision, shot_input, id_map, extra_warnings=warnings
            )
            proposals = data.setdefault("video_effect_shot_proposals", {})
            proposals[latest_item["shot_id"]] = {
                "id": uuid4().hex,
                "image": latest_item["image"],
                **resolved,
            }

    @app.post(f"{api}/project/video/effects/shot/prompt", include_in_schema=False)
    @guarded
    def shot_effects_prompt(name: str, request: Request, body: dict = Body(...)):
        owner_of(request)
        _, items, sounds, settings, art_style = effect_context(name)
        item = find_effect_shot(items, body)
        draft_effects, direction = parse_shot_enhance_options(item, body)
        shot_input, token, can_add = build_shot_prompt_state(
            items, sounds, settings, art_style, item, draft_effects, direction
        )
        return {
            "prompt": effect_enhancement.copy_shot_prompt(
                shot_input,
                token,
                export.deps.runtime_config(),
                can_add_regions=can_add,
                user_direction=direction,
            )
        }

    @app.post(f"{api}/project/video/effects/shot/generate", include_in_schema=False)
    @guarded
    def generate_shot_effects(name: str, request: Request, body: dict = Body(...)):
        owner, session = owner_of(request), session_of(request)
        folder, items, sounds, settings, art_style = effect_context(name)
        initial_item = find_effect_shot(items, body)
        draft_effects, direction = parse_shot_enhance_options(initial_item, body)
        writer = writer_service(body)
        runtime = export.deps.runtime_config()
        model_label = writer[4] if writer[2] == "OpenAI-compatible" else writer[0]

        def work(run):
            cur_folder, cur_items, cur_sounds, cur_settings, cur_art = folder, items, sounds, settings, art_style
            cur_item = initial_item
            prep_warnings = []
            if has_gpu() and not run.stop_requested:
                try:
                    need_sam = cur_item["regions"] is None
                    if need_sam:
                        def prep_visuals():
                            services = export.deps.generation_services()
                            if need_sam:
                                run.status = f"Segmenting shot {cur_item['index'] + 1} with SAM 3.1…"
                                effect_regions.prepare(services)
                                check_cancelled()
                                subj_info = cur_item.get("subjects_info") or ()
                                def _on_shot_vlm_status(msg, num=cur_item["index"] + 1):
                                    run.status = f"Shot {num}: {msg}"

                                effect_regions.segment_vlm(
                                    cur_folder / cur_item["image"],
                                    labels=cur_item["labels"],
                                    row=_grounding_context(cur_item),
                                    subjects={
                                        s["key"]: {"kind": s.get("kind", ""), "anchor": s.get("description", "")}
                                        for s in subj_info if s.get("key")
                                    },
                                    services=services,
                                    runtime=runtime,
                                    writer=writer,
                                    on_status=_on_shot_vlm_status,
                                )
                                yield run.status

                        run_visual_job(run, owner, session, prep_visuals)
                        cur_folder, cur_items, cur_sounds, cur_settings, cur_art = effect_context(name)
                        cur_item = find_effect_shot(cur_items, body)
                except H3Error as exc:
                    if run.stop_requested:
                        raise
                    prep_warnings.append(f"Skipped GPU segmentation preparation ({exc}).")

            if run.stop_requested:
                return

            shot_input, token, can_add = build_shot_prompt_state(
                cur_items, cur_sounds, cur_settings, cur_art, cur_item, draft_effects, direction
            )
            run.status = f"Enhancing shot {cur_item['index'] + 1} effects with {model_label}…"
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-shot-effects-writer")
            decision = None
            try:
                with TemporaryDirectory() as scratch:
                    media_values = effects_pass.shot_media_inputs(cur_folder, cur_item, scratch)
                    retry_context = ""
                    def _on_shot_enhance_status(msg, num=cur_item["index"] + 1):
                        run.status = f"Shot {num} effects: {msg}"

                    for attempt in range(2):
                        reply = await_writer_reply(
                            pool,
                            run,
                            effect_enhancement.generate_shot_reply,
                            shot_input,
                            token,
                            writer,
                            runtime,
                            timeout_message="The shot effects writer timed out. Try again or paste a reply.",
                            media_values=media_values,
                            can_add_regions=can_add,
                            user_direction=direction,
                            context=retry_context,
                            on_status=_on_shot_enhance_status,
                            should_stop=lambda: run.stop_requested,
                        )
                        if run.stop_requested or reply is None:
                            return
                        try:
                            decision = effect_enhancement.check_shot_reply(
                                reply, shot_input, token, verify_revision=False
                            )
                            break
                        except H3Error as exc:
                            if attempt > 0 or run.stop_requested:
                                raise
                            retry_context = (
                                f"Your previous JSON reply failed validation: {exc}\n"
                                "Return one valid JSON object fixing this error."
                            )
                            run.status = f"Retrying shot {cur_item['index'] + 1} effects with {model_label}…"
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            if run.stop_requested or decision is None:
                return

            id_map, warnings = materialize_new_shot_regions(
                run, owner, session, name, body, cur_folder, cur_item, decision["new_regions"], runtime
            )
            with runs.lock:
                if not run.stop_requested:
                    commit_shot_proposal(name, body, shot_input, decision, id_map, prep_warnings + warnings)
                    run.status = f"Shot {cur_item['index'] + 1} effects ready to preview."

        return start_effect_job(
            request, name, ENHANCE, f"Enhancing shot {initial_item['index'] + 1} effects…", work
        )

    @app.post(f"{api}/project/video/effects/shot/reply", include_in_schema=False)
    @guarded
    def paste_shot_effects(name: str, request: Request, body: dict = Body(...)):
        owner, session = owner_of(request), session_of(request)
        reply = body.get("reply")
        if not isinstance(reply, str) or not reply.strip():
            raise H3Error("Paste the writer's JSON reply.")
        folder, items, sounds, settings, art_style = effect_context(name)
        item = find_effect_shot(items, body)
        draft_effects, direction = parse_shot_enhance_options(item, body)
        shot_input, token, _ = build_shot_prompt_state(
            items, sounds, settings, art_style, item, draft_effects, direction
        )
        decision = effect_enhancement.check_shot_reply(reply, shot_input, token)
        if decision["new_regions"] and has_gpu():
            runtime = export.deps.runtime_config()

            def work(run):
                id_map, warnings = materialize_new_shot_regions(
                    run, owner, session, name, body, folder, item, decision["new_regions"], runtime
                )
                with runs.lock:
                    if not run.stop_requested:
                        commit_shot_proposal(name, body, shot_input, decision, id_map, warnings)
                        run.status = f"Shot {item['index'] + 1} effects ready to preview."

            return start_effect_job(
                request, name, ENHANCE, f"Segmenting new objects for shot {item['index'] + 1}…", work
            )

        warnings = (
            ["Skipped new object segments because GPU segmentation is unavailable here."]
            if decision["new_regions"] else []
        )
        with runs.lock:
            check_available(owner, name)
            commit_shot_proposal(name, body, shot_input, decision, {}, warnings)
        return payload(owner, name)

    @app.post(f"{api}/project/video/effects/shot", include_in_schema=False)
    @guarded
    def save_effect_stack(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        with runs.lock, editing(store, name) as data:
            check_available(owner, name)
            _, items, _ = effect_inputs(name, data)
            item = find_effect_shot(items, body)
            shot_proposals = data.get("video_effect_shot_proposals")
            if isinstance(shot_proposals, dict):
                shot_proposals.pop(item["shot_id"], None)
            if body.get("dismiss_proposal") is not True:
                stacks = data.setdefault("video_effect_stacks", {})
                if body.get("reset") is True:
                    stacks.pop(item["shot_id"], None)
                else:
                    regions = {region["id"] for region in item["regions"] or ()}
                    stack = effect_enhancement.check_stack(body.get("effects"), regions)
                    stacks[item["shot_id"]] = {"image": item["image"], "effects": stack, "manual": True}
        return payload(owner, name)

    def parse_mask_clicks(image_path, body):
        from PIL import Image

        with Image.open(image_path) as source:
            width, height = source.size
        clicks = {}
        for key in ("include", "exclude"):
            raw = body.get(key)
            points = [] if raw is None else raw
            if not isinstance(points, list) or len(points) > 32 or any(
                not isinstance(p, list) or len(p) != 2 or
                any(type(n) not in (int, float) or not 0 <= n <= 1 for n in p) for p in points
            ):
                raise H3Error("Mask points must be inside the image.")
            clicks[key] = effect_regions.norm_points_to_pixels(points, width, height)
        if not clicks["include"]:
            raise H3Error("Add at least one Include point inside the object.")
        return clicks

    @app.post(f"{api}/project/video/effects/refine", include_in_schema=False)
    @guarded
    def refine_effect_mask(name: str, request: Request, body: dict = Body(...)):
        if not has_gpu():
            raise H3Error("Open Sound Stage on the GPU server to refine a mask.")
        owner, session = owner_of(request), session_of(request)
        folder, items, _ = effect_inputs(name)
        item = find_effect_shot(items, body)
        region = next((r for r in item["regions"] or () if r["id"] == body.get("region_id")), None)
        if region is None:
            raise H3Error("Choose a region to refine.")
        runtime = export.deps.runtime_config()
        image = folder / item["image"]
        clicks = parse_mask_clicks(image, body)

        def work(run):
            def generate():
                services = export.deps.generation_services()
                effect_regions.prepare(services)
                refined = effect_regions.segment(image, [region["label"]], services, runtime, clicks=clicks)
                if not refined:
                    raise H3Error("SAM 3.1 found no mask for those points.")
                check_cancelled()
                with editing(store, name) as data:
                    _, current, _ = effect_inputs(name, data)
                    find_effect_shot(current, body)
                    save_shot_regions(data, item["shot_id"], item["image"], {
                        region["id"]: {**refined[0], "id": region["id"]}
                    })
                yield "Updated mask."

            run_visual_job(run, owner, session, generate)
            run.status = "Updated mask."

        return start_effect_job(request, name, REFINE_MASK, "Refining the mask…", work)

    @app.post(f"{api}/project/video/effects/region", include_in_schema=False)
    @guarded
    def add_effect_region(name: str, request: Request, body: dict = Body(...)):
        if not has_gpu():
            raise H3Error("Open Sound Stage on the GPU server to add a segment.")
        owner, session = owner_of(request), session_of(request)
        folder, items, _ = effect_inputs(name)
        item = find_effect_shot(items, body)
        if item["regions"] is None:
            raise H3Error("Segment the shot before adding a custom segment.")
        if len(item["regions"]) >= MAX_TOTAL_REGIONS:
            raise H3Error(f"A shot can have at most {MAX_TOTAL_REGIONS} segments.")
        raw_label = body.get("label")
        if raw_label is not None and not isinstance(raw_label, str):
            raise H3Error("Segment label must be text.")
        label = " ".join((raw_label or "").split())[:48]
        runtime = export.deps.runtime_config()
        image = folder / item["image"]
        clicks = parse_mask_clicks(image, body)

        def work(run):
            def generate():
                services = export.deps.generation_services()
                effect_regions.prepare(services)
                created = effect_regions.segment(image, [label or "segment"], services, runtime, clicks=clicks)
                if not created:
                    raise H3Error("SAM 3.1 found no mask for those points.")
                check_cancelled()
                with editing(store, name) as data:
                    _, current, _ = effect_inputs(name, data)
                    current_item = find_effect_shot(current, body)
                    if current_item["regions"] is None:
                        raise H3Error("Segment the shot before adding a custom segment.")
                    regions = saved_shot_regions(data, item["shot_id"], item["image"])
                    used_ids = {r["id"] for r in current_item["regions"]} | set(regions)
                    new_id, next_after = effect_regions.next_custom_id(used_ids)
                    final_label = label or f"segment {next_after - 1}"
                    save_shot_regions(data, item["shot_id"], item["image"], {
                        new_id: {**created[0], "id": new_id, "label": final_label}
                    })
                yield "Added segment."

            run_visual_job(run, owner, session, generate)
            run.status = "Added segment."

        return start_effect_job(request, name, REFINE_MASK, "Creating the mask…", work)

    def serve_sidecar_png(name: str, file: str, request: Request, folder_name: str, pattern: str):
        with found():
            owner_of(request)
            _, result = project(name)
            audio = Path(result) if result else planning_audio(name, export.deps.runtime_config().output_dir)
        match = re.fullmatch(pattern, file)
        root = export.deps.runtime_config().output_dir
        record = visuals.read_stills(audio, root)
        if not match or not record or not any(shot["image"] == match[1] for shot in record["shots"]):
            raise not_found()
        return file_response(
            visuals.stills_dir(audio, root) / folder_name / file,
            request=request,
            media_type="image/webp" if file.lower().endswith(".webp") else "image/png",
            immutable=True,
        )

    @app.get(f"{api}/video/effect-mask", include_in_schema=False)
    def effect_mask(name: str, file: str, request: Request):
        return serve_sidecar_png(
            name, file, request, effect_regions.MASK_FOLDER,
            r"([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{32}\.region_\d+\.png",
        )

    @app.post(f"{api}/project/video/effects/audit-segments", include_in_schema=False)
    @guarded
    def audit_segments(name: str, request: Request, body: dict = Body(default=None)):
        owner_of(request)
        from h3_app.soundstage.geometry import segment_audit

        req_body = body if isinstance(body, dict) else {}
        target_shot_id = str(req_body.get("shot_id") or "").strip() or None
        use_decision = bool(req_body.get("use_decision", False))
        decision_key = str(req_body.get("gemini_api_key") or "").strip()
        folder, items, _ = effect_inputs(name)
        selected = [it for it in items if it.get("shot_id") == target_shot_id] if target_shot_id else items
        if target_shot_id and not selected:
            raise H3Error("This shot changed. Open its current effects and try again.")
        shots_out = []
        total_regions = 0
        flagged_count = 0
        decision_used_any = False
        for it in selected:
            regs = it.get("regions") or []
            if not regs:
                continue
            _, rep = segment_audit.audit_shot_regions(
                folder,
                it["image"],
                regs,
                depth_file=it.get("depth_file"),
                use_decision=use_decision,
                api_key=decision_key,
                write_sidecar=True,
            )
            total_regions += int(rep.get("total_regions") or 0)
            flagged_count += int(rep.get("flagged_count") or 0)
            decision_used_any = decision_used_any or bool(rep.get("decision_used"))
            shots_out.append({"shot_id": it["shot_id"], **rep})
        return {
            "shots": shots_out,
            "total_regions": total_regions,
            "flagged_count": flagged_count,
            "decision_used": decision_used_any,
        }

    @app.post(f"{api}/project/video/effects/layers", include_in_schema=False)
    @guarded
    def generate_depth_layers(name: str, request: Request, body: dict = Body(default=None)):
        payload = body if isinstance(body, dict) else {}
        mode = str(payload.get("mode") or "missing_and_outdated")
        if mode not in depth_layers.VALID_BATCH_MODES:
            raise H3Error(f"Unsupported depth layers batch mode: {mode}")
        target_shot_id = str(payload.get("shot_id") or "").strip() or None

        def work(run):
            folder, items, _ = effect_inputs(name)
            selected = [it for it in items if it.get("shot_id") == target_shot_id] if target_shot_id else items
            if target_shot_id and not selected:
                raise H3Error("This shot changed. Open its current effects and try again.")
            depth_layers.generate_batch(folder, selected, run, mode=mode)

        label = "Refreshing outdated 2.5D depth layers…" if mode == "outdated" else "Building 2.5D depth layers…"
        return start_effect_job(request, name, "layers", label, work)

    @app.get(f"{api}/video/effect-layer", include_in_schema=False)
    def effect_depth_layer(name: str, file: str, request: Request):
        return serve_sidecar_png(name, file, request, effect_depth.DEPTH_FOLDER, depth_layers.LAYER_FILE_PATTERN)

    @app.get(f"{api}/video/effect-depth", include_in_schema=False)
    def effect_depth_map(name: str, file: str, request: Request):
        return serve_sidecar_png(
            name, file, request, effect_depth.DEPTH_FOLDER,
            r"([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{16}\.depth\.png",
        )

    @app.get(f"{api}/video/effect-normal", include_in_schema=False)
    def effect_normal_map(name: str, file: str, request: Request):
        return serve_sidecar_png(
            name, file, request, effect_normal.NORMAL_FOLDER,
            r"([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{16}\.normal\.png",
        )

    def run_vfx_and_layers_for_auto(run, owner, name, session, body, *, geometry_fn=None):
        """Run 4B (Depth + Normals overlapped with VLM grounding, then SAM 3.1) and 4C (2.5D depth layers)."""
        if run.stop_requested:
            return
        folder, items, _ = effect_inputs(name)
        if not items:
            if callable(geometry_fn):
                geometry_fn()
            return
        # 4B: Identify shots missing SAM 3.1 masks and start VLM grounding in parallel with Depth + Normals
        pending_map = {}
        for item in items:
            if not item.get("regions"):
                key = (item["image"], item["prompt"])
                pending_map.setdefault(key, item)
        pending = sorted(pending_map)
        runtime = export.deps.runtime_config()
        writer = writer_service(body)
        decision_key = str((body or {}).get("gemini_api_key") or (writer[1] if len(writer) > 1 else "") or "")

        def _grounding_requests():
            for key in pending:
                item = pending_map[key]
                subjects = {
                    s["key"]: {"kind": s.get("kind", ""), "anchor": s.get("description", "")}
                    for s in item.get("subjects_info") or () if s.get("key")
                }
                yield folder / key[0], key[1], _grounding_context(item), subjects

        prefetched = None
        if pending and has_gpu():
            prefetched = effect_regions.start_grounding_prefetch(
                _grounding_requests(),
                writer=writer,
                runtime=runtime,
            )

        try:
            if callable(geometry_fn):
                run.stage, run.status, run.job_id = (
                    "vfx",
                    (
                        f"Estimating depth & normals while grounding {len(pending)} shots (4B)…"
                        if prefetched is not None
                        else "Estimating depth & surface normals (4B)…"
                    ),
                    None,
                )
                geometry_fn()
                run.revision += 1
            if run.stop_requested:
                return
            if pending and has_gpu():
                run.stage, run.status, run.job_id = "vfx", f"Segmenting {len(pending)} shots with SAM 3.1 (4B)…", None

                def generate_sam():
                    nonlocal prefetched
                    services = export.deps.generation_services()
                    effect_regions.prepare(services, runtime=runtime)

                    def update_status(message):
                        if not run.stop_requested:
                            run.status = message

                    handed_off = prefetched
                    prefetched = None
                    results = effect_regions.segment_stills(
                        _grounding_requests(), services, runtime, writer=writer, api_key=decision_key,
                        verify_masks=True, refine_roles=False, on_status=update_status,
                        prefetched_grounding=handed_off,
                    )
                    for index, result in enumerate(results, 1):
                        check_cancelled()
                        if isinstance(result, Exception):
                            continue
                        run.status = f"SAM 3.1 segmented {index}/{len(pending)} shots (4B)…"
                        yield run.status

                run_visual_job(run, owner, session, generate_sam)
                run.revision += 1
        finally:
            if prefetched is not None and prefetched[0] is not None:
                prefetched[0].shutdown(wait=False, cancel_futures=True)

        if run.stop_requested:
            return
        # 4C: Build 2.5D depth layers after finalized masks & depth maps
        run.stage, run.status, run.job_id = "layers", "Building 2.5D depth layers (4C)…", None
        folder, refreshed_items, _ = effect_inputs(name)
        if refreshed_items:
            depth_layers.generate_batch(folder, refreshed_items, run, mode="missing_and_outdated")
            run.revision += 1

    return run_vfx_and_layers_for_auto
