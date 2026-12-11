"""Virtual Host (`.bcpuppet`) preset, upload, texture serving, and offline lip-sync track routes."""

from __future__ import annotations

from typing import Any, Callable

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from h3_app.errors import H3Error
from h3_app.podcast import avatars as podcast_avatars
from h3_app.podcast import schema as podcast_schema

from ..page_routes import file_response, owner_of
from ..page_runs import guarded


def install_avatar_routes(
    app: FastAPI,
    *,
    api: str,
    store: Callable[[], podcast_schema.PodcastStore],
    avatar_store: Callable[[], podcast_avatars.PodcastAvatarStore],
    project_payload: Callable[[str, str], dict[str, Any]],
) -> None:
    """Register BaoCut `.bcpuppet` preset catalog, asset serving, custom upload, and offline lip-sync routes."""

    @app.get(f"{api}/avatars", include_in_schema=False)
    @guarded
    def list_avatars_route():
        return {"avatars": avatar_store().list_presets()}

    @app.get(f"{api}/avatars/{{avatar_id}}/thumb", include_in_schema=False)
    @guarded
    def avatar_thumb_route(avatar_id: str):
        path, mime = avatar_store().resolve_thumbnail_path(avatar_id)
        return file_response(path, cache="public, max-age=86400", media_type=mime)

    @app.get(f"{api}/avatars/{{avatar_id}}/model.json", include_in_schema=False)
    @guarded
    def avatar_model_route(avatar_id: str):
        model = avatar_store().read_model_json(avatar_id)
        return model

    @app.get(f"{api}/avatars/{{avatar_id}}/tex/{{tex_path:path}}", include_in_schema=False)
    @guarded
    def avatar_texture_route(avatar_id: str, tex_path: str):
        data, mime = avatar_store().read_texture_bytes(avatar_id, tex_path)
        return Response(
            content=data,
            media_type=mime,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.post(f"{api}/avatars/upload", include_in_schema=False)
    @guarded
    async def upload_avatar_route(
        request: Request,
        file: UploadFile = File(...),
        name: str = Form(""),
        project_id: str = Form(""),
        role: str = Form(""),
    ):
        raw = await file.read(podcast_avatars.MAX_CUSTOM_PUPPET_BYTES + 1)
        if len(raw) > podcast_avatars.MAX_CUSTOM_PUPPET_BYTES:
            raise H3Error("Avatar package exceeds the 48 MB size limit.")
        entry = avatar_store().import_custom_bcpuppet(
            file.filename or "custom.bcpuppet",
            raw,
            display_name=name,
        )
        out: dict[str, Any] = {
            "avatar": entry,
            "avatars": avatar_store().list_presets(),
            "status": f"Imported virtual host '{entry['name']}'.",
        }
        pid = str(project_id or "").strip()
        target_role = str(role or "").strip()
        if pid and target_role in {"host_a", "host_b"}:
            owner = owner_of(request)
            st = store()

            def _bind(proj: dict[str, Any]) -> None:
                cur_av = dict(proj["speakers"][target_role].get("avatar") or podcast_schema.default_avatar(target_role))
                cur_av["avatar_id"] = entry["id"]
                cur_av["enabled"] = True
                proj["speakers"][target_role]["avatar"] = cur_av

            st.edit(pid, _bind)
            out.update(project_payload(owner, pid))
        return out

    @app.delete(f"{api}/avatars/{{avatar_id}}", include_in_schema=False)
    @guarded
    def delete_avatar_route(avatar_id: str):
        removed = avatar_store().delete_custom_avatar(avatar_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Custom avatar not found")
        return {
            "avatars": avatar_store().list_presets(),
            "status": f"Deleted custom avatar '{avatar_id}'.",
        }

    @app.get(f"{api}/project/avatar-tracks", include_in_schema=False)
    @guarded
    def project_avatar_tracks_route(id: str):
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        timeline = podcast_schema.compute_timeline(proj, pdir)
        return podcast_avatars.build_episode_avatar_tracks(proj, pdir, timeline)
