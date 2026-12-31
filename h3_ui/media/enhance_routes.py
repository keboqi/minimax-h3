"""Layer-project, download/cookie, historical scan, and GPU enhancement routes for the Media page."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from threading import Event
from typing import Any, Callable
from urllib.parse import quote
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

import h3_models as models
from h3_app import catalog, media_review
from h3_app.catalog import (
    KANDINSKY3D_3D,
    KANDINSKY3D_BACKGROUND_MODES,
    KANDINSKY3D_DEFAULT_BACKGROUND_MODE,
    KANDINSKY3D_DEFAULT_MAX_FACES,
    KANDINSKY3D_MAX_FACES,
    KANDINSKY3D_MIN_FACES,
    LAYER_DECOMPOSITION,
    UNLIMITED_SVG,
)
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, JobCancelled
from h3_app.llm import decisions, gemini
from h3_app.layered_images import (
    layer_project_path,
    project_lock,
    read_layer_png,
    read_layer_project,
    save_layer_project,
)
from h3_app.unlimited_svg import validate_unlimited_svg_temperature
from h3_app.workflows.ming_layers import (
    DEFAULT_LAYER_MODE,
    DEFAULT_LAYER_RESOLUTION,
    DEFAULT_LAYERS,
    MAX_LAYERS,
    MIN_LAYERS,
    layer_prompt,
    plan_layers_with_gemini,
    validate_layer_boxes,
    validate_layer_mode,
    validate_layer_resolution,
)

from ..job_admission import execute_accepted
from ..page_fields import plain
from ..page_routes import (
    IMMUTABLE_MEDIA_CACHE, REVALIDATE_MEDIA_CACHE, conditional_response,
    file_response, file_version, interrupt_active_run, owner_of,
)
from ..page_runs import Runs, guarded
from .state import API, DOWNLOAD, ENHANCE, IMAGE_METHODS, MediaPageState, MediaRun, SCAN, choice


def install_media_work_routes(
    app: FastAPI,
    pages: MediaPageState,
    runs: dict[str, Runs],
    session_of: Callable[[Request, str], Any],
    run_payloads: Callable[[str], dict[str, Any]],
) -> None:
    """Install layer-editing, historical scan, URL download/cookies, and GPU enhancement routes."""
    services = pages.services
    enhancements = runs[ENHANCE]

    def layered_image(path: str) -> tuple[Path, Path]:
        image = pages.managed(path, "Image").resolve()
        project = layer_project_path(image)
        if not project.is_file() or project.is_symlink():
            raise H3Error("This image has no layer project.")
        return image, project

    def project_for(path: str) -> Path:
        return layered_image(path)[1]

    @app.get(f"{API}/layers", include_in_schema=False)
    @guarded
    def read_layers(request: Request, path: str):
        owner_of(request)
        with project_lock:
            return read_layer_project(project_for(path))

    @app.post(f"{API}/layers", include_in_schema=False)
    @guarded
    def edit_layers(request: Request, body: dict = Body(...)):
        owner_of(request)
        with project_lock:
            image, project = layered_image(str(body.get("path") or ""))
            saved = save_layer_project(project, body.get("revision"), body.get("layers"), image=image)
            pages.refresh_image_preview(image)
            return saved

    @app.get(f"{API}/layers/png", include_in_schema=False)
    @guarded
    def layer_png(request: Request, path: str, layer: int | None = None, download: bool = False):
        owner_of(request)
        requested = request.query_params.get("v", "")
        with project_lock:
            project = project_for(path)
            proj_ver = file_version(project)
            matched = bool(requested and proj_ver and requested == proj_ver)
            if requested and not matched:
                try:
                    matched = requested == read_layer_project(project).get("revision")
                except H3Error:
                    matched = False
            pixels = read_layer_png(project, layer)
        extra_headers: dict[str, str] = {}
        if download:
            name = Path(path).stem
            name = f"{name}-composite.png" if layer is None else f"{name}-layer-{layer:02d}.png"
            extra_headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(name, safe='')}"
        cache = IMMUTABLE_MEDIA_CACHE if matched else REVALIDATE_MEDIA_CACHE
        return conditional_response(
            request,
            pixels,
            media_type="image/png",
            cache_control=cache,
            headers=extra_headers or None,
        )

    @app.get(f"{API}/layers/ora", include_in_schema=False)
    @guarded
    def layer_ora(request: Request, path: str):
        owner_of(request)
        with project_lock:
            project = project_for(path)
            try:
                archive = project.read_bytes()
            except OSError as exc:
                raise H3Error("This layer project could not be exported.") from exc
        name = quote(f"{Path(path).stem}.ora", safe="")
        return Response(archive, media_type="image/openraster", headers={
            "Cache-Control": "no-store", "Content-Disposition": f"attachment; filename*=UTF-8''{name}",
        })


    def start(owner: str, kind: str, work: Callable[[MediaRun], None], status: str, mode: str | None = None,
              *, batch_paths: tuple[str, ...] = ()):
        run = MediaRun(owner, kind, kind, status=status, mode=mode, batch_paths=batch_paths)
        runs[kind].start(run, work)
        return {"runs": run_payloads(owner)}

    @app.post(f"{API}/scan", include_in_schema=False)
    @guarded
    def scan(request: Request):
        owner = owner_of(request)

        def work(run: MediaRun):
            for message in services.index().rebuild():
                run.status = plain(message)
                run.revision += 1

        return start(owner, SCAN, work, "Scanning historical media…")

    def downloads():
        if services.downloads is None:
            raise H3Error("Downloads aren't available here.")
        return services.downloads

    @app.post(f"{API}/download", include_in_schema=False)
    @guarded
    def download(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        actions = downloads()
        session = session_of(request, owner)
        url, quality = str(body.get("url") or "").strip(), str(body.get("quality") or "")

        def work(run: MediaRun):
            for status, path in actions.download_video(url, quality, request=session):
                run.status = plain(status)
                if path:
                    run.result, run.mode = str(path), "Video"
                run.revision += 1
            if run.status.startswith("Error:"):
                raise H3Error(run.status.removeprefix("Error:").strip())

        return start(owner, DOWNLOAD, work, "Starting the download…", "Video")

    @app.post(f"{API}/download/info", include_in_schema=False)
    @guarded
    def download_info(request: Request, body: dict = Body(...)):
        owner_of(request)
        return {"message": plain(downloads().video_info(str(body.get("url") or "").strip()))}

    @app.post(f"{API}/download/stop", include_in_schema=False)
    @guarded
    def download_stop(request: Request):
        owner = owner_of(request)
        return {"message": plain(downloads().stop_downloads(session_of(request, owner))),
                "runs": run_payloads(owner)}

    def cookie_answer(actions, message: str = "") -> dict[str, Any]:
        """The saved sites after a cookie action, and what the action said."""
        sites = list(actions.cookie_site_choices().get("choices") or [])
        return {"message": plain(message), "summary": plain(actions.cookie_sites()),
                "sites": [site[0] if isinstance(site, (list, tuple)) else site for site in sites]}

    @app.get(f"{API}/cookies", include_in_schema=False)
    @guarded
    def cookies(request: Request):
        owner_of(request)
        return cookie_answer(downloads())

    @app.post(f"{API}/cookies/curl", include_in_schema=False)
    @guarded
    def cookies_curl(request: Request, body: dict = Body(...)):
        owner_of(request)
        actions = downloads()
        message = actions.import_curl_cookies(str(body.get("curl") or ""), str(body.get("domain") or ""))[0]
        return {**cookie_answer(actions, message), "saved": not plain(message).startswith("Not saved")}

    @app.post(f"{API}/cookies/file", include_in_schema=False)
    @guarded
    def cookies_file(request: Request, file: UploadFile = File(...), domain: str = Form("")):
        owner_of(request)
        actions = downloads()
        folder = Path(tempfile.mkdtemp(prefix="h3-media-cookies-"))
        try:
            target = folder / "cookies.txt"
            with target.open("wb") as handle:
                shutil.copyfileobj(file.file, handle)
            message = actions.import_cookie_file(str(target), domain)[0]
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return cookie_answer(actions, message)

    @app.post(f"{API}/cookies/delete", include_in_schema=False)
    @guarded
    def cookies_delete(request: Request, body: dict = Body(...)):
        owner_of(request)
        actions = downloads()
        return cookie_answer(actions, actions.delete_cookies(str(body.get("domain") or ""))[0])

    @app.post(f"{API}/enhance", include_in_schema=False)
    @guarded
    def enhance(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        if not services.enhance or "gallery" not in JOBS.callbacks:
            raise H3Error("Enhancing needs the GPU. Open Media in Studio.")
        mode = pages.mode_of(str(body.get("mode")))
        if mode == "Audio":
            raise H3Error("Audio gallery outputs are available for playback and download.")
        requested = body.get("paths", [str(body.get("path") or "")])
        if not isinstance(requested, list) or not requested or not all(isinstance(path, str) for path in requested):
            raise H3Error("Select files of the same media type to enhance.")
        method = str(body.get("method") or "")
        allowed = IMAGE_METHODS if mode == "Image" else tuple(catalog.POSTPROCESS_OPTIONS)
        if method not in allowed:
            raise H3Error("Choose an enhancement method.")
        raw_seed = body.get("seed", -1)
        try:
            if method == LAYER_DECOMPOSITION and type(raw_seed) not in (int, str):
                raise ValueError
            seed = int(raw_seed)
        except (TypeError, ValueError) as exc:
            raise H3Error("Seed must be a whole number.") from exc
        prompt_value = str(body.get("prompt") or "")
        if method == LAYER_DECOMPOSITION:
            layer_mode = validate_layer_mode(body.get("layer_mode", DEFAULT_LAYER_MODE))
            layer_resolution = validate_layer_resolution(body.get("layer_resolution", DEFAULT_LAYER_RESOLUTION))
            count = body.get("layer_count", DEFAULT_LAYERS)
            plan = body.get("layer_plan", "")
            boxes = body.get("layer_boxes")
            if layer_mode == "bbox":
                boxes = validate_layer_boxes(boxes)
                count = len(boxes) + 1
            layer_prompt(count, plan, mode=layer_mode, boxes=boxes)
            if not -1 <= seed < 2**63:
                raise H3Error("Choose a seed from -1 through 9223372036854775807.")
            layer_payload: dict[str, Any] = {
                "count": count,
                "plan": plan,
                "resolution": layer_resolution,
                "mode": layer_mode,
            }
            if boxes is not None:
                layer_payload["boxes"] = boxes
            prompt_value = json.dumps(layer_payload)
        if method in catalog.KANDINSKY_IMAGESR_OPTIONS:
            try:
                creativity = int(body.get("creativity", catalog.KANDINSKY_IMAGESR_DEFAULT_CREATIVITY))
            except (TypeError, ValueError) as exc:
                raise H3Error("Creativity must be a whole number from 0 to 8.") from exc
            if not 0 <= creativity <= 8:
                raise H3Error("Creativity must be between 0 and 8.")
            kandinsky_model = choice(
                body.get("kandinsky_model"),
                models.KANDINSKY_IMAGESR_MODEL_CHOICES,
                "Kandinsky ImageSR model",
                models.DEFAULT_KANDINSKY_IMAGESR_MODEL,
            )
            prompt_value = json.dumps({"creativity": creativity, "model": kandinsky_model})
        if method == UNLIMITED_SVG:
            temperature = validate_unlimited_svg_temperature(
                body.get("temperature", catalog.UNLIMITED_SVG_DEFAULT_TEMPERATURE)
            )
            prompt_value = f"{temperature:g}"
        if method == KANDINSKY3D_3D:
            with_texture = bool(body.get("with_texture", True))
            try:
                max_faces = int(body.get("max_faces", KANDINSKY3D_DEFAULT_MAX_FACES))
            except (TypeError, ValueError) as exc:
                raise H3Error("Max faces must be a whole number.") from exc
            if not KANDINSKY3D_MIN_FACES <= max_faces <= KANDINSKY3D_MAX_FACES:
                raise H3Error(f"Max faces must be between {KANDINSKY3D_MIN_FACES:,} and {KANDINSKY3D_MAX_FACES:,}.")
            bg_mode = str(body.get("background_mode") or KANDINSKY3D_DEFAULT_BACKGROUND_MODE).strip().lower()
            if bg_mode not in KANDINSKY3D_BACKGROUND_MODES:
                raise H3Error("Choose a valid foreground masking mode (auto, sam31, alpha, or rmbg).")
            k3d_payload: dict[str, Any] = {
                "with_texture": with_texture,
                "max_faces": max_faces,
                "background_mode": bg_mode,
            }
            raw_layer_id = body.get("layer_id")
            if raw_layer_id not in (None, ""):
                try:
                    layer_id = int(raw_layer_id)
                except (TypeError, ValueError) as exc:
                    raise H3Error("Layer ID must be a whole number.") from exc
                if layer_id < 0:
                    raise H3Error("Layer ID must be non-negative.")
                k3d_payload["layer_id"] = layer_id
            prompt_value = json.dumps(k3d_payload)
        settings = [method, seed,
                  choice(body.get("seedvr2_model"), models.SEEDVR2_MODEL_CHOICES, "SeedVR2 model",
                         services.seedvr2_default or models.DEFAULT_SEEDVR2_MODEL),
                  choice(body.get("ltx_model"), models.LTX25_MODEL_CHOICES, "finishing LTX model",
                         models.DEFAULT_LTX25_MODEL),
                  prompt_value, bool(body.get("force_offload")),
                  choice(body.get("resolution"), catalog.UPSCALE_RESOLUTION_PRESETS, "target resolution",
                         catalog.DEFAULT_UPSCALE_RESOLUTION)]
        if services.h3_values is not None:
            from h3_app.refinement import H3_REFINEMENT_FIELDS

            h3 = services.h3_values(owner)
            settings.extend(h3.get(name) for name in H3_REFINEMENT_FIELDS)
        session = session_of(request, owner)

        def process(run: MediaRun, path: str, prefix: str = "") -> tuple[str | None, str]:
            if run.stop_requested.is_set():
                raise JobCancelled()
            job = JOBS.accept(owner, "gallery", [mode, path, *settings],
                              callback=JOBS.callbacks["gallery"], key=uuid.uuid4().hex,
                              media_indices=(1,), output_indices=(3, 4))
            with enhancements.lock:
                run.job_id = job.id
                if run.stop_requested.is_set():
                    job.cancelled.set()
            result, detail = None, "The job produced no output."
            last_preview_sig: tuple[int, int] | None = None
            try:
                for update in execute_accepted(job.id, session):
                    status = update[-1] if update else None
                    if isinstance(status, str) and status:
                        detail = plain(status)
                        run.status = prefix + detail
                    selected = update[7] if len(update) > 7 else None
                    if isinstance(selected, str) and selected and selected != path:
                        result = selected
                    preview = getattr(job, "live_preview_path", None)
                    if preview:
                        preview_file = Path(preview)
                        try:
                            stat = preview_file.stat()
                        except OSError:
                            stat = None
                        if stat is not None and stat.st_size > 0:
                            sig = (stat.st_mtime_ns, stat.st_size)
                            if sig != last_preview_sig:
                                last_preview_sig = sig
                                run.preview_path = str(preview_file)
                                run.preview_rev += 1
                    run.revision += 1
            finally:
                with enhancements.lock:
                    run.job_id = None
                    run.preview_path = None
            return result, job.error or detail

        def work(run: MediaRun):
            if not run.batch_paths:
                run.result, detail = process(run, paths[0])
                if method in (LAYER_DECOMPOSITION, UNLIMITED_SVG, KANDINSKY3D_3D) and run.result is None:
                    raise H3Error(detail)
                return

            completed = 0
            failures = []
            interrupted = False
            for number, path in enumerate(paths, 1):
                name = Path(path).name
                prefix = f"{number} of {len(paths)} · {name} · "
                try:
                    run.status = prefix + "Waiting for processing…"
                    run.revision += 1
                    result, detail = process(run, path, prefix)
                except JobCancelled:
                    interrupted = True
                    break
                except Exception as exc:
                    result, detail = None, str(exc)
                if result:
                    completed += 1
                else:
                    failures.append(f"{name} — {detail}")
            summary = "Batch interrupted." if interrupted else "Batch finished."
            run.status = f"{summary} {completed} of {len(paths)} completed."
            if failures:
                run.status += f" {len(failures)} failed. " + " ".join(failures)

        with enhancements.lock:
            paths = tuple(dict.fromkeys(str(pages.managed(path, mode).resolve()) for path in requested))
            batch = paths if len(paths) > 1 else ()
            status = f"Preparing {len(paths)} items…" if batch else "Waiting for the GPU…"
            return start(owner, ENHANCE, work, status, mode, batch_paths=batch)

    @app.post(f"{API}/enhance/stop", include_in_schema=False)
    @guarded
    def enhance_stop(request: Request):
        owner = owner_of(request)
        with enhancements.lock:
            run = enhancements.active(owner, ENHANCE)
            if run and run.batch_paths:
                run.stop_requested.set()
                job_id = run.job_id
            else:
                job_id = None
        if run and run.batch_paths:
            if job_id and services.interrupt is not None:
                services.interrupt(session_of(request, owner), family="gallery", job_id=job_id)
            return {"message": "Batch interruption requested.", "runs": run_payloads(owner)}
        message = interrupt_active_run(
            request, run, "gallery", services.interrupt,
            starting="The enhancement is still starting. Try again in a moment.",
            session=session_of(request, owner),
        )
        return {"message": plain(message), "runs": run_payloads(owner)}

    @app.get(f"{API}/enhance/preview", include_in_schema=False)
    def enhance_preview(request: Request):
        try:
            owner = owner_of(request)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail="Preview not available") from exc
        with enhancements.lock:
            run = enhancements.active(owner, ENHANCE)
            preview = run.preview_path if run is not None else None
            preview_rev = str(run.preview_rev) if run is not None else ""
        if not preview:
            raise HTTPException(status_code=404, detail="Preview not available")
        file = Path(preview)
        if not file.is_file():
            raise HTTPException(status_code=404, detail="Preview not available")
        return file_response(
            file,
            request=request,
            media_type="image/svg+xml",
            version=preview_rev,
            unversioned_cache="private, no-cache",
            headers={"Content-Security-Policy": "sandbox"},
        )

    @app.post(f"{API}/layers/plan", include_in_schema=False)
    @guarded
    def plan_layers(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        source = pages.managed(str(body.get("path") or ""), "Image")
        mode = validate_layer_mode(body.get("layer_mode", DEFAULT_LAYER_MODE))
        raw_count = body.get("layer_count")
        count = None if raw_count in (None, "") else raw_count
        return plan_layers_with_gemini(source, mode=mode, count=count, owner=owner)

    @app.post(f"{API}/review", include_in_schema=False)
    @guarded
    def review_media_items(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        mode = pages.mode_of(str(body.get("mode") or ""))
        raw_paths = body.get("paths")
        if raw_paths is None:
            raw_paths = [body.get("path")] if body.get("path") else []
        if not isinstance(raw_paths, list):
            raise H3Error("Provide one or more library file paths.")
        files = [pages.managed(str(p or ""), mode) for p in raw_paths[:50]]
        if not files:
            raise H3Error("Select at least one media item to review.")
        tag_only = bool(body.get("tag_only", True))
        detailed = bool(body.get("detailed", False))
        sync = bool(body.get("sync", False))
        prompt = str(body.get("prompt") or "")
        if not tag_only and not detailed and not prompt.strip():
            detailed = True
        api_key = str(body.get("gemini_api_key") or "")
        with gemini.owner_context(owner):
            if sync and len(files) == 1:
                key = decisions.key_or_none(api_key)
                if key is None:
                    raise H3Error("A Gemini API key is required and Gemini Decision must be enabled.")
                payload = media_review.review(files[0], prompt, key=key, detailed=detailed, tag_only=tag_only)
                media_review.save_decision(files[0], payload)
                return {"review": payload, "path": str(files[0])}
            scheduled = 0
            skipped = 0
            for file_path in files:
                if media_review.schedule(file_path, prompt, api_key=api_key, enabled=True,
                                         detailed=detailed, tag_only=tag_only):
                    scheduled += 1
                else:
                    skipped += 1
            return {"scheduled": scheduled, "skipped": skipped, "total": len(files)}

    @app.post(f"{API}/compare/evaluate", include_in_schema=False)
    @guarded
    def compare_evaluate(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        mode = pages.mode_of(str(body.get("mode") or ""))
        file_a = pages.managed(str(body.get("path_a") or ""), mode)
        file_b = pages.managed(str(body.get("path_b") or ""), mode)
        with gemini.owner_context(owner):
            comparison = media_review.compare_media_pair(
                file_a,
                file_b,
                prompt=str(body.get("prompt") or ""),
                criteria=str(body.get("criteria") or ""),
                key=str(body.get("gemini_api_key") or ""),
            )
        return {"comparison": comparison, "path_a": str(file_a), "path_b": str(file_b)}

    @app.get(f"{API}/run", include_in_schema=False)
    @guarded
    def read_runs(request: Request):
        return {"runs": run_payloads(owner_of(request))}
