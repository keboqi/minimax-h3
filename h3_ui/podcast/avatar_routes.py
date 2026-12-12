"""Podcast-specific speaker assignments and episode tracks for virtual hosts."""
from __future__ import annotations

from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from h3_app.podcast import post, schema as podcast_schema
from h3_app.virtual_hosts import store as podcast_avatars
from ..page_runs import guarded
from ..virtual_hosts import routes


def install_avatar_routes(
    app: FastAPI,
    *,
    api: str,
    avatar_store: Callable[[], podcast_avatars.VirtualHostStore],
    store: Callable[[], podcast_schema.PodcastStore] | None = None,
    project_payload: Callable[[str, str], dict[str, Any]] | None = None,
    **options: Any,
) -> None:
    def assign(owner: str, pid: str, role: str, avatar_id: str) -> dict[str, Any]:
        if role not in {"host_a", "host_b"} or store is None or project_payload is None:
            return {}

        def bind(project: dict[str, Any]) -> None:
            speaker = project["speakers"][role]
            avatar = dict(speaker.get("avatar") or podcast_schema.default_avatar(role))
            speaker["avatar"] = {**avatar, "avatar_id": avatar_id, "enabled": True}

        store().edit(pid, bind)
        return project_payload(owner, pid)

    routes.install_avatar_routes(
        app, api=api, avatar_store=avatar_store, assign=assign,
        load_project=(lambda pid: store().load(pid)) if store is not None else None,
        **options,
    )

    if store is not None:
        @app.get(f"{api}/project/avatar-tracks", include_in_schema=False)
        @guarded
        def project_avatar_tracks_route(id: str, request: Request):
            st = store()
            proj = st.load(id)
            pdir = st.project_dir(id)
            if not post.mix_is_current(proj, pdir):
                raise HTTPException(status_code=404, detail="Build the current episode mix first.")
            timeline = podcast_schema.compute_timeline(proj, pdir)
            payload = podcast_avatars.build_episode_avatar_tracks(proj, pdir, timeline)
            has_ver = bool(str(request.query_params.get("v") or "").strip())
            return JSONResponse(
                content=payload,
                headers={"Cache-Control": "private, max-age=300" if has_ver else "private, no-cache"},
            )
