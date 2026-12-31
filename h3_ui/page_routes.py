"""Shared FastAPI route mounting, owner/session extraction, and run interruption for standalone pages."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator, Mapping
import uuid

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, OPENAI_PROMPT_MODELS
from h3_app.errors import H3Error
from h3_app.http_cache import (
    IMMUTABLE_MEDIA_CACHE as IMMUTABLE_MEDIA_CACHE,
    REVALIDATE_MEDIA_CACHE as REVALIDATE_MEDIA_CACHE,
    cache_control_for as cache_control_for,
    cached_file_response,
    conditional_response as conditional_response,
    etag_for_stat as etag_for_stat,
    file_version as file_version,
    is_not_modified as is_not_modified,
)
from h3_app.jobs import JOBS, JobCancelled
from h3_app.workspace_store import request_owner

from .job_admission import execute_accepted
from .page_fields import UI_LIMIT, library_items, library_source, spool_image
from .page_runs import Run, guarded

SKIP = object()


@dataclass
class PageRun(Run):
    """A run of a standalone page; ``family`` is its running job's family, which Interrupt names."""

    family: str | None = None
    stop_requested: bool = False

    def public(self, *args):
        return {**super().public(*args), "stop_requested": self.stop_requested}


def value(update) -> Any:
    """What a tab handler set a component to, or SKIP when it left it alone."""
    if isinstance(update, dict) and update.get("__type__") == "update":
        return update.get("value", SKIP)
    return update


def writer_service(body: Mapping[str, Any]) -> list[Any]:
    """The writer service inputs: model, Gemini key, backend, OpenAI key, model and base URL.

    Falls back to the global System LLM setting whenever no explicit per-request backend is given.
    """
    from h3_app.llm.config import is_global_backend, load_llm_settings

    service = body.get("writer") or {}
    raw_backend = service.get("prompt_writer_backend")
    cfg = load_llm_settings()
    if is_global_backend(raw_backend):
        return [
            service.get("gemini_prompt_model") or cfg.gemini_model,
            service.get("gemini_api_key") or "",
            cfg.backend_name,
            service.get("openai_api_key") or "",
            service.get("openai_model") or cfg.openai_model,
            service.get("openai_base_url") or cfg.openai_base_url or "",
        ]
    return [
        service.get("gemini_prompt_model") or cfg.gemini_model,
        service.get("gemini_api_key") or "",
        raw_backend,
        service.get("openai_api_key") or "",
        service.get("openai_model") or cfg.openai_model,
        service.get("openai_base_url") or "",
    ]


def run_job(run: PageRun, owner: str, session, family: str, values: list, callback, **options) -> Iterator:
    """Accept a job for ``run`` on the usual job path and yield each frame it makes."""
    if run.stop_requested:
        raise JobCancelled("Interrupted before job admission.")
    job = JOBS.accept(owner, family, values, callback=callback, key=uuid.uuid4().hex, **options)
    run.job_id, run.family = job.id, family
    yield from execute_accepted(job.id, session)


def not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="File not found")


@contextmanager
def found() -> Iterator[None]:
    """Answer a file request whose project, slot or run can't be read with 404, as a missing file."""
    try:
        yield
    except (H3Error, ValueError, IndexError) as exc:
        raise not_found() from exc


def file_response(
    path,
    *,
    request: Request | None = None,
    cache: str = "private, max-age=3600",
    media_type: str | None = None,
    filename: str | None = None,
    version: str | None = None,
    accepted_versions: Iterable[str] = (),
    immutable: bool = False,
    unversioned_cache: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """Serve ``path`` with ETag/Last-Modified 304 support and version-aware caching, or 404 when missing."""
    return cached_file_response(
        path,
        request=request,
        cache=cache,
        media_type=media_type,
        filename=filename,
        version=version,
        accepted_versions=accepted_versions,
        immutable=immutable,
        unversioned_cache=unversioned_cache,
        headers=headers,
    )

COMMON_STATIC = Path(__file__).with_name("page_static")
VIRTUAL_HOSTS_STATIC = Path(__file__).with_name("virtual_hosts")
COMMON_STATIC_TYPES = {
    "theme.js": "application/javascript",
    "typography.css": "text/css",
    "common.js": "application/javascript",
    "score_radar.css": "text/css",
    "audio_kit.js": "application/javascript",
    "audio_kit.css": "text/css",
    "subtitle_kit.js": "application/javascript",
    "rich_subtitles.js": "application/javascript",
    "rich_subtitles_ui.js": "application/javascript",
    "motion_guide_kit.js": "application/javascript",
    "motion_guide_kit.css": "text/css",
    "glb_viewer.js": "application/javascript",
}
COMMON_VIRTUAL_HOST_TYPES = {
    "avatar.js": "application/javascript",
    "avatar_picker.js": "application/javascript",
    "avatar_picker.css": "text/css",
}


def install_common_static(app: FastAPI) -> None:
    """Mount `/page-common/{name}` once per FastAPI application."""
    if getattr(app.state, "h3_common_static_installed", False):
        return
    app.state.h3_common_static_installed = True

    @app.get("/page-common/{name}", include_in_schema=False)
    def common_page_asset(name: str, request: Request):
        if name in COMMON_STATIC_TYPES and (COMMON_STATIC / name).is_file():
            path, media_type = COMMON_STATIC / name, COMMON_STATIC_TYPES[name]
        elif name in COMMON_VIRTUAL_HOST_TYPES and (VIRTUAL_HOSTS_STATIC / name).is_file():
            path, media_type = VIRTUAL_HOSTS_STATIC / name, COMMON_VIRTUAL_HOST_TYPES[name]
        else:
            raise HTTPException(status_code=404)
        return file_response(
            path,
            request=request,
            media_type=media_type,
            cache="no-cache",
        )


def install_static_page(
    app: FastAPI,
    route: str,
    static_dir: Path,
    static_types: Mapping[str, str],
    *,
    extra_files: Mapping[str, tuple[Path, str]] | None = None,
) -> None:
    """Mount `GET {route}`, `GET {route}/`, and `GET {route}/{name}` for a standalone page."""
    install_common_static(app)
    prefix = route.rstrip("/")

    @app.get(prefix, include_in_schema=False)
    def page_redirect():
        return RedirectResponse(f"{prefix}/")

    @app.get(f"{prefix}/", include_in_schema=False)
    def page_index(request: Request):
        return file_response(static_dir / "index.html", request=request, media_type="text/html", cache="no-cache")

    for asset_name, (asset_path, media_type) in (extra_files or {}).items():
        def register_extra(name: str, path: Path, mime: str) -> None:
            @app.get(f"{prefix}/{name}", include_in_schema=False)
            def page_extra_asset(request: Request):
                return file_response(path, request=request, media_type=mime, cache="no-cache")

        register_extra(asset_name, asset_path, media_type)

    @app.get(f"{prefix}/{{name}}", include_in_schema=False)
    def page_asset(name: str, request: Request):
        if name in static_types:
            return file_response(
                static_dir / name,
                request=request,
                media_type=static_types[name],
                cache="no-cache",
            )
        if name in COMMON_STATIC_TYPES and (COMMON_STATIC / name).is_file():
            return file_response(
                COMMON_STATIC / name,
                request=request,
                media_type=COMMON_STATIC_TYPES[name],
                cache="no-cache",
            )
        raise HTTPException(status_code=404)


def owner_of(request: Request) -> str:
    return request_owner(request, JOBS.store)


def media_file_url(api: str, path: str | Path, *, download: bool = False) -> str:
    """Build a versioned ``{api}/file?path=...&v=...`` URL for ``install_media_routes``."""
    from urllib.parse import quote

    target = str(path)
    ver = file_version(target)
    url = f"{api}/file?path={quote(target, safe='')}"
    if ver:
        url += f"&v={ver}"
    if download:
        url += "&download=true"
    return url


def install_media_routes(app: FastAPI, api: str, pages) -> None:
    @app.get(f"{api}/library", include_in_schema=False)
    @guarded
    def library_page(request: Request, query: str = "", limit: int = 24):
        owner_of(request)
        return library_items(pages.services.library(), query, limit)

    @app.get(f"{api}/file", include_in_schema=False)
    def read_file(path: str, request: Request, download: bool = False):
        with found():
            owner = owner_of(request)
        if not pages.may_read(owner, path):
            raise not_found()
        return file_response(
            path,
            request=request,
            version=file_version(path),
            unversioned_cache="private, max-age=3600",
            filename=Path(path).name if download else None,
        )


def install_reference_routes(app: FastAPI, api: str, pages, add, answer) -> None:
    """Stage images outside the draft lock and commit their paths in one edit."""
    @app.post(f"{api}/references/upload", include_in_schema=False)
    @guarded
    def upload_references(request: Request, files: list[UploadFile] = File(...)):
        owner = owner_of(request)
        folder = pages.uploads(owner)
        with ExitStack() as rollback:
            paths = [str(spool_image(upload, folder, rollback)) for upload in files]
            return pages.edit(owner, lambda state: add(state, paths), answer, rollback=rollback)

    @app.post(f"{api}/references/library", include_in_schema=False)
    @guarded
    def reference_from_library(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        source = library_source(pages.services.library(), str(body.get("source") or ""))
        with ExitStack() as rollback:
            path = pages.keep(owner, source, rollback)
            return pages.edit(owner, lambda state: add(state, [path]), answer, rollback=rollback)


def session_of(request: Request, *, session_hash: str | None = None, include_request: bool = False) -> SimpleNamespace:
    """What outlives ``request`` and names its owner to the job path."""
    values: dict[str, Any] = {
        "cookies": dict(request.cookies),
        "session_hash": session_hash,
        "headers": dict(request.headers),
    }
    if include_request:
        values.update(request=request, client=request.client)
    return SimpleNamespace(**values)


def validate_ui_patch(body: Mapping[str, Any]) -> dict[str, Any]:
    ui = body.get("ui")
    if not isinstance(ui, dict) or len(json.dumps(ui)) > UI_LIMIT:
        raise H3Error("That is too much to remember.")
    return ui


def interrupt_active_run(
    request: Request,
    run: Run | None,
    family: str,
    interrupt: Callable[..., str] | None,
    *,
    idle: str = "Nothing is running.",
    starting: str = "The run is still starting. Try again in a moment.",
    session: Any = None,
) -> str:
    if interrupt is None:
        raise H3Error("Nothing can run here.")
    if run is None:
        return idle
    if run.job_id is None:
        return starting
    return interrupt(session or session_of(request), family=family, job_id=run.job_id)


def commit_shared_volume(app: FastAPI) -> None:
    """Commit the Modal shared volume when running in Workshop so GPU Studio sees writes immediately."""
    fn = getattr(app.state, "commit_volume", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def decode_inline_upload(
    item: Mapping[str, Any],
    directory: str | Path,
    allowed_extensions: set[str] | frozenset[str],
    *,
    default_ext: str = ".png",
    max_bytes: int = 32 * 1024 * 1024,
) -> Path:
    """Decode a base64 inline asset payload ``{"filename": "...", "base64": "..."}`` to a temp file."""
    import base64
    import binascii

    if not isinstance(item, Mapping):
        raise H3Error("Inline asset must be an object with 'base64' (and optional 'filename').")
    raw_b64 = str(item.get("base64") or item.get("data") or "").strip()
    if not raw_b64:
        raise H3Error("Inline asset is missing 'base64' content.")
    if "," in raw_b64 and raw_b64[:64].lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1].strip()
    try:
        blob = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise H3Error("Inline asset is not valid base64.") from exc
    if not blob:
        raise H3Error("Inline asset is empty.")
    if len(blob) > max_bytes:
        raise H3Error(f"Inline asset exceeds {max_bytes // (1024 * 1024)} MB limit.")

    filename = str(item.get("filename") or f"asset{default_ext}").strip()
    ext = Path(filename).suffix.lower() or default_ext
    allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_extensions}
    if ext not in allowed:
        raise H3Error(f"Unsupported inline file extension '{ext}'. Allowed: {', '.join(sorted(allowed))}.")
    target = Path(directory) / f"inline-{uuid.uuid4().hex[:10]}{ext}"
    target.write_bytes(blob)
    return target


def install_agent_capabilities(app: FastAPI, *, gpu: bool) -> None:
    """Mount an OpenAPI-visible discovery endpoint for local and online coding agents."""
    if getattr(app.state, "h3_agent_caps_installed", False):
        return
    app.state.h3_agent_caps_installed = True
    app.state.h3_agent_gpu = bool(gpu)

    @app.get("/api/agent/capabilities", include_in_schema=True, tags=["Workshop Agent API"])
    def agent_capabilities():
        import os

        key_enabled = bool((os.getenv("H3_WORKSHOP_API_KEY") or os.getenv("H3_API_KEY") or "").strip())
        return {
            "service": "Prism Studio Workshop Agent API",
            "gpu": bool(getattr(app.state, "h3_agent_gpu", False)),
            "auth": {
                "api_key_configured": key_enabled,
                "headers": ["Authorization: Bearer <key>", "X-H3-API-Key: <key>", "X-H3-Agent-Id: <optional-id>"],
                "cookie_fallback": "h3_workspace_owner (auto-issued on first request; use a cookie jar if no API key is configured)",
            },
            "prompt_modes": ["auto", "generate", "rewrite", "refine"],
            "avatar": {
                "list": "GET /avatar/api/projects",
                "get": "GET /avatar/api/projects/{project_id}",
                "upsert": "POST /avatar/api/projects",
                "upload_asset": "POST /avatar/api/projects/{project_id}/upload (multipart kind=portrait|audio|reference)",
                "prepare": "POST /avatar/api/projects/{project_id}/prepare (single-call upsert + inline base64 assets + plan + AI generate/rewrite/refine)",
                "plan_segments": "POST /avatar/api/projects/{project_id}/plan-segments",
                "rewrite": "POST /avatar/api/projects/{project_id}/rewrite (supports mode, target_indices, feedback, partial_regen)",
                "max_active_references": 3,
                "duration_range_s": [1.0, 120.0],
            },
            "remake_vidu_s3": {
                "list": "GET /remake/api/vidu/projects",
                "get": "GET /remake/api/vidu/projects/{key}",
                "prepare": "POST /remake/api/vidu/projects (single-call upsert + inline base64 refs + AI generate/rewrite/refine)",
                "upload_source": "POST /remake/api/source (multipart video)",
                "upload_picture": "POST /remake/api/picture (multipart image)",
                "save": "POST /remake/api/save (persists vidu_segments & copies refs into project)",
                "rewrite": "POST /remake/api/rewrite (supports mode, target_indices, vidu_segment_index, rewrite_all, feedback, partial_regen)",
                "max_references_per_segment": 2,
            },
        }
