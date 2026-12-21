"""Thin FastAPI route installer for Soundstage Virtual Host (`.bcpuppet`) avatars and lip-sync tracks."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import FastAPI, Request

from h3_app.soundstage.results import lossless_master_for, result_settings
from h3_app.virtual_hosts import store as virtual_host_store

from ..page_progress import ProgressRuns
from ..page_routes import owner_of
from ..page_runs import guarded
from ..virtual_hosts import routes as virtual_host_routes
from .page_common import conditional_response, file_version, not_found, timeline_payload
from .page_store import editing


def install_soundstage_avatar_routes(
    app: FastAPI,
    *,
    api: str,
    store,
    video_export,
    library,
    free_gpu,
    takes_dir: Callable[[], Path],
    project: Callable[[str], tuple[dict[str, Any], str | None]],
    payload: Callable[[str, str], dict[str, Any]],
    resolved_runtime: Callable[[], Any],
    mix_version: Callable[[str | Path, str], str],
    media_cache: Callable[[Request, str], str],
) -> ProgressRuns:
    """Install Soundstage's shared Virtual Host routes, progress polling, and dry-take lip-sync endpoint."""
    avatar_runs = ProgressRuns(busy="An avatar creation job is already running.", shared=True)

    def _avatar_store() -> virtual_host_store.VirtualHostStore:
        return virtual_host_store.VirtualHostStore.for_runtime(resolved_runtime())

    def _assign_avatar(owner: str, pid: str, role: str, avatar_id: str) -> dict[str, Any]:
        if not pid or not role:
            return {}
        raw_slot = role.split(":", 1)[1] if ":" in role else role
        try:
            slot = int(raw_slot)
        except ValueError:
            return {}
        if slot < 0:
            return {}

        with editing(store, pid) as data:
            clean_id = str(avatar_id or "").strip()
            data[f"voice_{slot}_avatar_id"] = clean_id
            if clean_id:
                data[f"voice_{slot}_avatar_enabled"] = True
                preset = data.get(f"voice_{slot}_preset")
                has_voice = (bool(preset) and preset != "Upload / record") or bool(data.get(f"voice_{slot}_audio"))
                if not has_voice:
                    default_voice = _avatar_store().get_default_voice(clean_id)
                    if default_voice:
                        try:
                            from h3_app.audio import library as voice_library

                            voice_library.load_voice(default_voice, resolved_runtime())
                            data[f"voice_{slot}_preset"] = default_voice
                        except Exception:
                            pass
        return payload(owner, pid)

    _gen_services_fn = getattr(getattr(video_export, "deps", None), "generation_services", None)
    _avatar_services = SimpleNamespace(
        runtime=resolved_runtime,
        generation_services=_gen_services_fn,
        library=library,
        free_gpu=free_gpu or (lambda: None),
    )

    virtual_host_routes.install_avatar_routes(
        app,
        api=api,
        avatar_store=_avatar_store,
        assign=_assign_avatar,
        services=_avatar_services,
        launch_job=avatar_runs.launch_job,
        set_run_progress=avatar_runs.update,
        public_run=avatar_runs.public_run,
    )

    @app.get(f"{api}/runs/{{run_id}}", include_in_schema=False)
    @guarded
    def read_avatar_run(run_id: str, request: Request):
        owner = owner_of(request)
        with avatar_runs.lock:
            run = avatar_runs.items.get(run_id)
            if run is None or run.owner != owner:
                return not_found("Run not found.")
            return {"run": avatar_runs.public_run(run, run.storyboard_id)}

    avatar_tracks_cache: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
    avatar_tracks_lock = RLock()

    @app.get(f"{api}/avatar-tracks", include_in_schema=False)
    @guarded
    def soundstage_avatar_tracks(name: str, request: Request):
        owner_of(request)
        _data, result = project(name)
        if not result:
            return not_found("Speak the project first.")
        dry_audio_path = lossless_master_for(result) or Path(result)
        version = mix_version(result, "")
        cache_hdr = media_cache(request, version)
        audio_ver = file_version(dry_audio_path)
        cache_key = (str(dry_audio_path), audio_ver, version)
        etag = f'"{hashlib.sha256(f"ss-tracks-dry:{version}:{audio_ver}".encode()).hexdigest()[:24]}"'
        with avatar_tracks_lock:
            cached = avatar_tracks_cache.get(cache_key)
            if cached is not None:
                avatar_tracks_cache.move_to_end(cache_key)
        if cached is None:
            mix_settings = result_settings(result)
            lines = timeline_payload(mix_settings)["lines"]
            tracks = virtual_host_store.build_soundstage_avatar_tracks(
                dry_audio_path,
                lines,
                chunks=mix_settings.get("chunks"),
                takes_dir=takes_dir(),
                duration_s=mix_settings.get("duration"),
            )
            cached = json.dumps(tracks, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            with avatar_tracks_lock:
                avatar_tracks_cache[cache_key] = cached
                avatar_tracks_cache.move_to_end(cache_key)
                while len(avatar_tracks_cache) > 24:
                    avatar_tracks_cache.popitem(last=False)
        return conditional_response(
            request,
            cached,
            media_type="application/json",
            etag=etag,
            cache=cache_hdr,
        )

    return avatar_runs
