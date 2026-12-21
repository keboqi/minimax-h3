"""Podcast-specific speaker assignments and episode tracks for virtual hosts."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from threading import RLock
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request

from h3_app.podcast import post, schema as podcast_schema
from h3_app.virtual_hosts import store as podcast_avatars
from ..page_routes import IMMUTABLE_MEDIA_CACHE, REVALIDATE_MEDIA_CACHE, conditional_response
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
            if avatar_id and not str(speaker.get("preset_id") or "").strip():
                default_voice = avatar_store().get_default_voice(avatar_id)
                if default_voice:
                    speaker["preset_id"] = default_voice

        store().edit(pid, bind)
        return project_payload(owner, pid)

    routes.install_avatar_routes(
        app, api=api, avatar_store=avatar_store, assign=assign,
        load_project=(lambda pid: store().load(pid)) if store is not None else None,
        **options,
    )

    if store is not None:
        tracks_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        tracks_lock = RLock()

        @app.get(f"{api}/project/avatar-tracks", include_in_schema=False)
        @guarded
        def project_avatar_tracks_route(id: str, request: Request):
            st = store()
            proj = st.load(id)
            pdir = st.project_dir(id)
            outputs = post.current_mix(proj, pdir)
            if not outputs or post.MASTER not in outputs:
                raise HTTPException(status_code=404, detail="Build the current episode mix first.")
            mix_stamp = "|".join(f"{name}:{sig}" for name, sig in outputs.items() if name != post.MASTER)
            provided = (request.query_params.get("v") or "").strip()
            cache_hdr = IMMUTABLE_MEDIA_CACHE if (provided and mix_stamp and provided == mix_stamp) else REVALIDATE_MEDIA_CACHE
            etag = f'"{hashlib.sha256(f"pod-tracks:{id}:{mix_stamp}".encode()).hexdigest()[:24]}"'
            cache_key = (id, mix_stamp)
            with tracks_lock:
                cached = tracks_cache.get(cache_key)
                if cached is not None:
                    tracks_cache.move_to_end(cache_key)
            if cached is None:
                timeline = podcast_schema.compute_timeline(proj, pdir)
                payload = podcast_avatars.build_episode_avatar_tracks(proj, pdir, timeline)
                cached = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                with tracks_lock:
                    tracks_cache[cache_key] = cached
                    tracks_cache.move_to_end(cache_key)
                    while len(tracks_cache) > 24:
                        tracks_cache.popitem(last=False)
            return conditional_response(
                request,
                cached,
                media_type="application/json",
                etag=etag,
                cache=cache_hdr,
            )
