"""The Media standalone page (`/media/`) and its JSON REST API."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
import zipfile

import h3_models as models
from h3_app import catalog
from h3_app.catalog import IMAGE_EXTENSIONS
from h3_app.errors import H3Error
from h3_app.llm import gemini
from h3_app.workflows.ming_layers import (
    DEFAULT_LAYER_MODE,
    DEFAULT_LAYER_RESOLUTION,
    DEFAULT_LAYERS,
    LAYER_MODES,
    LAYER_RESOLUTIONS,
    MAX_LAYERS,
    MIN_LAYERS,
)

from ..page_fields import plain
from ..page_routes import (
    conditional_response, file_response, file_version,
    install_static_page, owner_of, session_of as build_session,
)
from ..page_runs import Runs, guarded
from .enhance_routes import install_media_work_routes
from .remote_routes import install_media_remote_routes
from .state import (
    ALL_KIND,
    API,
    BUSY,
    DOWNLOAD,
    ENHANCE,
    EXTENSIONS,
    IMAGE_METHODS,
    IMPORT_LIMIT,
    KANDINSKY_IMAGESR_HELP,
    KINDS,
    LTX_OPTIONS,
    METHOD_HELP,
    MediaPageServices,
    MediaPageState,
    MediaRun,
    NOUNS,
    PAGE_SIZE,
    ROUTE,
    SCAN,
    SEEDVR2_HELP,
    SORTS,
    STATIC,
    STATIC_TYPES,
    TRANSFER,
    VIEW_KINDS,
    choice,
    infer_mode,
    media_url,
    method_fields,
    result_css,
)


def install_media_page(app: FastAPI, pages: MediaPageState) -> MediaPageState:
    """Serve the page at ``/media/`` and its API under ``/media/api``."""
    services = pages.services
    runs = {kind: Runs(busy=message) for kind, message in BUSY.items()}
    enhancements = runs[ENHANCE]
    css = result_css()

    def session_of(request: Request, owner: str):
        # Downloads stop by this key; enhancement builds its download link from ``request``.
        return build_session(request, session_hash=f"media-{owner}", include_request=True)

    def run_payloads(owner: str) -> dict[str, Any]:
        found = {}
        for kind, group in runs.items():
            run = group.latest(owner, kind)
            found[kind] = run.public() if run else None
        return found

    def serve(file: Path, download: bool, request: Request) -> Response:
        extra_headers = {"Content-Security-Policy": "sandbox"} if file.suffix.lower() == ".svg" and not download else None
        return file_response(
            file,
            request=request,
            filename=file.name if download else None,
            version=file_version(file),
            unversioned_cache="private, max-age=3600",
            headers=extra_headers,
        )

    def checked(request: Request, action: Callable[[], Path], download: bool = False) -> Response:
        try:
            owner_of(request)
            return serve(action(), download, request)
        except (H3Error, ValueError, OSError) as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc

    # The page --------------------------------------------------------------------
    @app.get(f"{ROUTE}/results.css", include_in_schema=False)
    def media_result_css(request: Request):
        return conditional_response(request, css, media_type="text/css", cache_control="no-cache")

    @app.get(f"{ROUTE}/results.js", include_in_schema=False)
    def media_result_js(request: Request):
        """The result views' scripts, as a module the page calls on each view it shows."""
        from h3_ui.soundstage.result_view import SOUNDSTAGE_SUBTITLES_JS
        from h3_ui.soundstage.stage_video import STAGE_VIDEO_JS
        from h3_ui.dubbing.player import PLAYER_JS
        from h3_ui.player_fullscreen import FULLSCREEN_MODULE_JS

        body = (
            f"export const followSubtitles = {SOUNDSTAGE_SUBTITLES_JS.strip()};\n"
            f"{FULLSCREEN_MODULE_JS.strip()}\n"
            f"export function bindPlayer(element) {{\n{PLAYER_JS}\n}}\n"
            f"export function bindStage(element) {{\n{STAGE_VIDEO_JS}\n}}\n"
        )
        return conditional_response(request, body, media_type="application/javascript", cache_control="no-cache")

    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)
    public_remote_session = install_media_remote_routes(app, pages, runs, run_payloads)

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        set_as = services.set_as()
        downloads = services.downloads
        video_methods = list(catalog.POSTPROCESS_OPTIONS)
        from h3_app.media_transfer import CONFLICT_MODES, DEFAULT_CONFLICT_MODE
        from h3_app.project_transfer import tailscale
        from h3_app.video_download import DEFAULT_QUALITY, QUALITIES

        return {
            "kinds": list(VIEW_KINDS), "page_size": PAGE_SIZE, "sorts": [list(sort) for sort in SORTS],
            "set_as": list(set_as.names) if set_as is not None else [],
            "downloads": downloads is not None,
            "tailscale": tailscale.client_enabled(),
            "remote": public_remote_session(owner),
            "conflict_modes": list(CONFLICT_MODES),
            "default_conflict": DEFAULT_CONFLICT_MODE,
            "qualities": list(QUALITIES), "quality": DEFAULT_QUALITY,
            "enhance": {
                "on": bool(services.enhance),
                "methods": {"Video": video_methods, "Image": list(IMAGE_METHODS)},
                "default_methods": {"Video": catalog.DEFAULT_RECAVSR_OPTION, "Image": catalog.KANDINSKY_IMAGESR_4X},
                "fields": {method: method_fields(method) for method in {*video_methods, *IMAGE_METHODS}},
                "method_help": METHOD_HELP, "seedvr2_help": SEEDVR2_HELP,
                "layer_count": {"min": MIN_LAYERS, "max": MAX_LAYERS, "default": DEFAULT_LAYERS},
                "layer_resolutions": list(LAYER_RESOLUTIONS),
                "layer_resolution": DEFAULT_LAYER_RESOLUTION,
                "layer_modes": list(LAYER_MODES),
                "layer_mode": DEFAULT_LAYER_MODE,
                "resolutions": list(catalog.UPSCALE_RESOLUTION_PRESETS),
                "resolution": catalog.DEFAULT_UPSCALE_RESOLUTION,
                "seedvr2": list(models.SEEDVR2_MODEL_CHOICES),
                "seedvr2_default": services.seedvr2_default or models.DEFAULT_SEEDVR2_MODEL,
                "kandinsky": list(models.KANDINSKY_IMAGESR_MODEL_CHOICES),
                "kandinsky_default": models.DEFAULT_KANDINSKY_IMAGESR_MODEL,
                "kandinsky_help": KANDINSKY_IMAGESR_HELP,
                "ltx": list(models.LTX25_MODEL_CHOICES), "ltx_default": models.DEFAULT_LTX25_MODEL,
            },
            "runs": run_payloads(owner),
        }

    # Browsing ----------------------------------------------------------------------
    @app.get(f"{API}/items", include_in_schema=False)
    @guarded
    def list_items(request: Request, mode: str = "Video", query: str = "", favorite: bool = False,
                   engine: str = "", sort: str = "newest", limit: int = PAGE_SIZE, semantic: bool = False):
        owner = owner_of(request)
        with gemini.owner_context(owner):
            return pages.items(mode, query, favorite, engine, sort, limit, semantic=semantic)

    @app.get(f"{API}/item", include_in_schema=False)
    @guarded
    def read_item(request: Request, mode: str, path: str):
        owner_of(request)
        return pages.describe(mode, path)

    @app.get(f"{API}/file", include_in_schema=False)
    def read_file(request: Request, mode: str, path: str, download: bool = False):
        return checked(request, lambda: pages.managed(path, mode), download)

    @app.post(f"{API}/download-batch", include_in_schema=False)
    @guarded
    def download_batch(request: Request, body: dict = Body(...)):
        owner_of(request)
        mode = str(body.get("mode") or "Image")
        raw_items = body.get("items")
        resolved: list[Path] = []
        if isinstance(raw_items, list) and raw_items:
            if len(raw_items) > 100:
                raise H3Error("Batch download supports up to 100 items at once.")
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                item_path = str(entry.get("path") or "")
                item_mode = str(entry.get("mode") or mode)
                resolved.append(pages.managed(item_path, item_mode))
        else:
            raw_paths = body.get("paths") or []
            if not isinstance(raw_paths, list) or not raw_paths:
                raise H3Error("Select at least one media item to download.")
            if len(raw_paths) > 100:
                raise H3Error("Batch download supports up to 100 items at once.")
            for raw in raw_paths:
                item_path = str(raw or "")
                item_mode = infer_mode(item_path) if mode == ALL_KIND else mode
                resolved.append(pages.managed(item_path, item_mode or mode))
        if not resolved:
            raise H3Error("Select at least one media item to download.")
        tmp = tempfile.NamedTemporaryFile(prefix="h3-media-batch-", suffix=".zip", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
                used: set[str] = set()
                for idx, fpath in enumerate(resolved, 1):
                    arc = f"{idx:02d}_{fpath.name}"
                    if arc in used:
                        arc = f"{idx:02d}_{uuid.uuid4().hex[:6]}_{fpath.name}"
                    used.add(arc)
                    zf.write(fpath, arcname=arc)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return FileResponse(
            tmp_path,
            media_type="application/zip",
            filename=f"media-batch-{len(resolved)}.zip",
            headers={"Cache-Control": "no-store"},
            background=BackgroundTask(tmp_path.unlink, missing_ok=True),
        )

    @app.get(f"{API}/track", include_in_schema=False)
    def read_track(request: Request, mode: str, path: str, name: str):
        return checked(request, lambda: pages.track(mode, path, name))

    @app.get(f"{API}/stage", include_in_schema=False)
    def read_stage(request: Request, mode: str, path: str):
        return checked(request, lambda: pages.stage(mode, path))

    # Annotations ----------------------------------------------------------------------
    @app.post(f"{API}/annotate", include_in_schema=False)
    @guarded
    def annotate(request: Request, body: dict = Body(...)):
        owner_of(request)
        favorite = body.get("favorite")
        return pages.annotate(str(body.get("mode")), str(body.get("path") or ""),
                              body.get("tags"), None if favorite is None else bool(favorite))

    @app.post(f"{API}/annotate-batch", include_in_schema=False)
    @guarded
    def annotate_batch(request: Request, body: dict = Body(...)):
        from h3_app.media_transfer import parse_tags

        owner_of(request)
        raw_items = body.get("items") or []
        entries = [
            (str(it.get("mode") or ALL_KIND), str(it.get("path") or ""))
            for it in raw_items
            if isinstance(it, dict) and str(it.get("path") or "").strip()
        ]
        favorite = body.get("favorite")
        has_set = "set_tags" in body and body.get("set_tags") is not None
        return pages.annotate_batch(
            entries,
            add_tags=parse_tags(body.get("add_tags")),
            remove_tags=parse_tags(body.get("remove_tags")),
            set_tags=parse_tags(body.get("set_tags")) if has_set else None,
            favorite=None if favorite is None else bool(favorite),
        )

    @app.post(f"{API}/delete-batch", include_in_schema=False)
    @guarded
    def delete_batch(request: Request, body: dict = Body(...)):
        owner_of(request)
        raw_items = body.get("items") or []
        entries = [
            (str(it.get("mode") or ALL_KIND), str(it.get("path") or ""))
            for it in raw_items
            if isinstance(it, dict) and str(it.get("path") or "").strip()
        ]
        with enhancements.lock:
            batch_paths = {
                path
                for run in enhancements.items.values()
                if run.finished_at is None
                for path in run.batch_paths
            }
            return pages.delete_batch(entries, batch_paths=batch_paths)

    # Set as --------------------------------------------------------------------------
    @app.post(f"{API}/set-as", include_in_schema=False)
    @guarded
    def set_as(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        destinations = services.set_as()
        if destinations is None:
            raise H3Error("Set as isn't available here.")
        managed = pages.managed(str(body.get("path") or ""), "Image")
        if managed.suffix.lower() not in IMAGE_EXTENSIONS:
            raise H3Error("SVG files cannot be sent to raster studio inputs; choose a PNG, JPG, or WebP image.")
        path = str(managed)
        return {"message": plain(destinations.queue(owner, str(body.get("name") or ""), path))}

    # Deletion --------------------------------------------------------------------------
    @app.post(f"{API}/delete/prepare", include_in_schema=False)
    @guarded
    def prepare_deletion(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        return {"message": pages.prepare_deletion(owner, str(body.get("mode")), body.get("path"),
                                                  str(body.get("action") or ""))}

    @app.post(f"{API}/delete/confirm", include_in_schema=False)
    @guarded
    def confirm_deletion(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        with enhancements.lock:
            batch_paths = {path for run in enhancements.items.values() if run.finished_at is None
                           for path in run.batch_paths}
            return {"message": pages.confirm_deletion(owner, str(body.get("mode")), body.get("path"),
                                                       batch_paths=batch_paths)}

    @app.post(f"{API}/delete/cancel", include_in_schema=False)
    @guarded
    def cancel_deletion(request: Request):
        pages.cancel_deletion(owner_of(request))
        return {"ok": True}

    # Import ---------------------------------------------------------------------------
    @app.post(f"{API}/import", include_in_schema=False)
    @guarded
    def import_media(request: Request, files: list[UploadFile] = File(...), tags: str = Form("")):
        owner_of(request)
        if len(files) > IMPORT_LIMIT:
            raise H3Error(f"Add up to {IMPORT_LIMIT} files at a time.")
        folder = Path(tempfile.mkdtemp(prefix="h3-media-import-"))
        try:
            uploads = []
            for file in files:
                # Each upload gets its own folder, so two files with the same name stay apart.
                upload = folder / uuid.uuid4().hex / uuid.uuid4().hex
                upload.parent.mkdir()
                with upload.open("wb") as handle:
                    shutil.copyfileobj(file.file, handle)
                uploads.append((upload, file.filename or ""))
            return pages.import_files(uploads, tags=tags)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    install_media_work_routes(app, pages, runs, session_of, run_payloads)
    return pages


__all__ = [
    "API",
    "IMAGE_METHODS",
    "KINDS",
    "MediaPageServices",
    "MediaPageState",
    "MediaRun",
    "PAGE_SIZE",
    "ROUTE",
    "choice",
    "install_media_page",
    "media_url",
    "method_fields",
    "result_css",
]
