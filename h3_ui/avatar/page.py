"""Standalone Avatar Studio FastAPI page (`/avatar/`) and Virtual Hosts JSON REST API.

Hosts the shared 2D `.bcpuppet` Virtual Hosts library, creator, layer workbench,
and Talk Live workspace for Podcast Studio, Dubbing, and Soundstage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request

from h3_app.config import RuntimeConfig
from h3_gpu import is_cpu_only

from ..page_fields import global_llm_summary
from ..page_progress import ProgressRuns
from ..page_routes import (
    PageRun,
    file_response,
    install_static_page,
    owner_of,
)
from ..page_runs import guarded
from ..virtual_hosts import RENDERER
from ..virtual_hosts.services import HostServices

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {
    **{f"style-{key}.webp": "image/webp" for key in ("anime", "chibi", "editorial", "studio3d")},
    "app.js": "application/javascript",
    "virtual_hosts.js": "application/javascript",
    "virtual_hosts_live.js": "application/javascript",
    "app.css": "text/css",
}
ROUTE = "/avatar"
API = f"{ROUTE}/api"


@dataclass(frozen=True)
class AvatarPageServices:
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    hf_token: Callable[[], str | None] = lambda: None
    interrupt: Callable[..., str] | None = None
    library: Callable[[], Any] = lambda: None
    generation_services: Callable[[], Any] | None = None
    gpu: bool = True

    @classmethod
    def from_bootstrap(
        cls,
        app_services,
        *,
        library: Callable[[], Any] = lambda: None,
    ) -> "AvatarPageServices":
        host = HostServices.from_bootstrap(app_services)
        return cls(
            runtime=host.runtime,
            free_gpu=host.free_gpu,
            hf_token=host.hf_token,
            interrupt=app_services.interrupt,
            library=library,
            generation_services=host.generation_services,
            gpu=host.gpu,
        )


def install_avatar_page(app: FastAPI, *, services: AvatarPageServices) -> None:
    """Mount the `/avatar/` standalone Virtual Hosts page and `/avatar/api/*` endpoints."""

    @app.get(f"{ROUTE}/puppet.js", include_in_schema=False)
    def read_puppet_js(request: Request):
        if not RENDERER.is_file():
            raise HTTPException(status_code=404, detail="Puppet renderer not found")
        return file_response(RENDERER, request=request, media_type="application/javascript", cache="no-cache")

    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        return {
            "gpu": bool(services.gpu and not is_cpu_only()),
            "global_llm": global_llm_summary(owner),
        }

    # --- Shared 2D Virtual Host (`.bcpuppet`) Manager & Live Interactive Routes ---
    from h3_app.virtual_hosts import store as podcast_avatars
    from ..virtual_hosts.live_routes import install_virtual_host_live_routes
    from ..virtual_hosts.routes import install_avatar_routes

    vh_runs = ProgressRuns(busy="A Virtual Host job is already running.")

    @app.post(f"{API}/avatars/compact", include_in_schema=False)
    @guarded
    def compact_virtual_hosts(request: Request):
        owner = owner_of(request)
        kind = "avatar_compact"
        run = PageRun(owner=owner, storyboard_id=kind, kind=kind, status="Checking host library…")

        def prepare(active: PageRun) -> None:
            def report(message: str) -> None:
                active.status = message

            store = podcast_avatars.VirtualHostStore.for_runtime(services.runtime())
            active.result = store.prepare_compact_library(download=True, report=report)
            active.status = "Finished checking compact textures."

        with vh_runs.lock:
            existing = vh_runs.active(owner, kind, kind)
            if existing is None:
                existing = vh_runs.start(run, prepare)
            return {"run": vh_runs.public_run(existing, kind)}

    @app.get(f"{API}/vh-runs/{{run_id}}", include_in_schema=False)
    @guarded
    def get_vh_run(run_id: str, request: Request):
        owner = owner_of(request)
        with vh_runs.lock:
            run = vh_runs.items.get(run_id)
            if run is None or run.owner != owner:
                raise HTTPException(status_code=404, detail="Run not found")
            data = vh_runs.public_run(run, run.storyboard_id)
        return {"run": data}

    install_avatar_routes(
        app,
        api=API,
        avatar_store=lambda: podcast_avatars.VirtualHostStore.for_runtime(services.runtime()),
        services=services,
        launch_job=vh_runs.launch_job,
        set_run_progress=vh_runs.update,
        public_run=vh_runs.public_run,
    )
    install_virtual_host_live_routes(
        app,
        api=API,
        services=services,
        avatar_store=lambda: podcast_avatars.VirtualHostStore.for_runtime(services.runtime()),
        launch_job=vh_runs.launch_job,
        public_run=vh_runs.public_run,
    )
