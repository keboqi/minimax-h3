"""Shared FastAPI route mounting, owner/session extraction, and run interruption for standalone pages."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping
import uuid

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, OPENAI_PROMPT_MODELS
from h3_app.errors import H3Error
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
    cache: str = "private, max-age=3600",
    media_type: str | None = None,
    filename: str | None = None,
) -> FileResponse:
    """Serve ``path``, or 404 when it is no file."""
    if not path or not Path(path).is_file():
        raise not_found()
    return FileResponse(path, media_type=media_type, filename=filename, headers={"Cache-Control": cache})

COMMON_STATIC = Path(__file__).with_name("page_static")
COMMON_STATIC_TYPES = {
    "common.js": "application/javascript",
    "score_radar.css": "text/css",
    "audio_kit.js": "application/javascript",
    "audio_kit.css": "text/css",
}


def install_common_static(app: FastAPI) -> None:
    """Mount `/page-common/{name}` once per FastAPI application."""
    if getattr(app.state, "h3_common_static_installed", False):
        return
    app.state.h3_common_static_installed = True

    @app.get("/page-common/{name}", include_in_schema=False)
    def common_page_asset(name: str):
        if name not in COMMON_STATIC_TYPES or not (COMMON_STATIC / name).is_file():
            raise HTTPException(status_code=404)
        return FileResponse(
            COMMON_STATIC / name,
            media_type=COMMON_STATIC_TYPES[name],
            headers={"Cache-Control": "no-cache"},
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
    def page_index():
        return FileResponse(static_dir / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    for asset_name, (asset_path, media_type) in (extra_files or {}).items():
        def register_extra(name: str, path: Path, mime: str) -> None:
            @app.get(f"{prefix}/{name}", include_in_schema=False)
            def page_extra_asset():
                return FileResponse(path, media_type=mime, headers={"Cache-Control": "no-cache"})

        register_extra(asset_name, asset_path, media_type)

    @app.get(f"{prefix}/{{name}}", include_in_schema=False)
    def page_asset(name: str):
        if name in static_types:
            return FileResponse(static_dir / name, media_type=static_types[name], headers={"Cache-Control": "no-cache"})
        if name in COMMON_STATIC_TYPES and (COMMON_STATIC / name).is_file():
            return FileResponse(
                COMMON_STATIC / name,
                media_type=COMMON_STATIC_TYPES[name],
                headers={"Cache-Control": "no-cache"},
            )
        raise HTTPException(status_code=404)


def owner_of(request: Request) -> str:
    return request_owner(request, JOBS.store)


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
        return file_response(path, filename=Path(path).name if download else None)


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
