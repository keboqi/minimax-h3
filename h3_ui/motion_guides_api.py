"""Shared FastAPI endpoints for the Three.js 3D Motion Guide component (MiniMax H3 + Storyboard)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import Body, FastAPI, HTTPException, Request

from h3_app.catalog import GEMINI_PROMPT_MODELS, OPENAI_PROMPT_MODELS
from h3_app.errors import H3Error
from h3_app.llm import gemini as _llm_gemini
from h3_app.llm.config import (
    PROVIDER_BASALT,
    PROVIDER_GEMINI,
    PROVIDER_LABELS,
    PROVIDER_OPENAI,
    load_llm_settings,
)
from h3_app.motion_guides import (
    MotionGuideStore,
    adapt_prompt_for_guide,
    build_meta_prompt,
    finetune_motion_guide_script,
    generate_motion_guide_script,
)

from .page_routes import owner_of


API = "/api/motion-guides"


def install_motion_guides_api(
    app: FastAPI,
    *,
    root: Callable[[], Path],
    runtime: Callable[[], Any] | None = None,
) -> None:
    """Install shared ``/api/motion-guides/*`` endpoints once on ``app``."""
    if getattr(app.state, "_motion_guides_installed", False):
        return
    app.state._motion_guides_installed = True

    def store() -> MotionGuideStore:
        return MotionGuideStore(Path(root()) / ".motion-guides")

    @app.get(f"{API}/config")
    def config_endpoint() -> dict[str, Any]:
        cfg = load_llm_settings()
        providers = [
            {
                "id": "global",
                "label": f"Global default ({PROVIDER_LABELS.get(cfg.provider, cfg.provider)} · {cfg.active_model_label})",
                "provider": cfg.provider,
                "model": cfg.active_model_label,
            },
            {
                "id": PROVIDER_GEMINI,
                "label": f"{PROVIDER_LABELS[PROVIDER_GEMINI]} · {cfg.gemini_model}",
                "provider": PROVIDER_GEMINI,
                "model": cfg.gemini_model,
                "models": list(GEMINI_PROMPT_MODELS),
            },
            {
                "id": PROVIDER_BASALT,
                "label": f"{PROVIDER_LABELS[PROVIDER_BASALT]} · {cfg.basalt_model_short_label}",
                "provider": PROVIDER_BASALT,
                "model": cfg.basalt_alias,
            },
            {
                "id": PROVIDER_OPENAI,
                "label": f"{PROVIDER_LABELS[PROVIDER_OPENAI]} · {cfg.openai_model}",
                "provider": PROVIDER_OPENAI,
                "model": cfg.openai_model,
                "models": list(OPENAI_PROMPT_MODELS),
            },
        ]
        return {"providers": providers, "active_provider": cfg.provider}

    @app.get(f"{API}/scripts")
    def list_scripts_endpoint() -> dict[str, Any]:
        return {"scripts": store().list_scripts()}

    @app.post(f"{API}/scripts")
    def save_script_endpoint(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            saved = store().save_script(body)
        except H3Error as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"script": saved, "scripts": store().list_scripts()}

    @app.post(f"{API}/scripts/{{script_id}}/duplicate")
    def duplicate_script_endpoint(script_id: str) -> dict[str, Any]:
        try:
            copy = store().duplicate_script(script_id)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"script": copy, "scripts": store().list_scripts()}

    @app.post(f"{API}/scripts/{{script_id}}/star")
    def toggle_star_endpoint(script_id: str) -> dict[str, Any]:
        try:
            updated = store().toggle_star(script_id)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"script": updated, "scripts": store().list_scripts()}

    @app.post(f"{API}/scripts/{{script_id}}/use")
    def record_use_endpoint(script_id: str) -> dict[str, Any]:
        updated = store().record_use(script_id)
        return {"script": updated}

    @app.delete(f"{API}/scripts/{{script_id}}")
    def delete_script_endpoint(script_id: str) -> dict[str, Any]:
        removed = store().delete_script(script_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Saved script not found.")
        return {"deleted": script_id, "scripts": store().list_scripts()}

    @app.post(f"{API}/meta-prompt")
    def meta_prompt_endpoint(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        text = build_meta_prompt(
            str(body.get("raw_prompt") or ""),
            duration=float(body.get("duration") or 6.0),
            aspect=str(body.get("aspect") or "16:9"),
            video_tag=str(body.get("video_tag") or "<Video 1>"),
        )
        return {"meta_prompt": text}

    @app.post(f"{API}/adapt-prompt")
    def adapt_prompt_endpoint(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        return adapt_prompt_for_guide(
            str(body.get("raw_prompt") or ""),
            str(body.get("video_tag") or "<Video 1>"),
            directive=str(body.get("directive") or ""),
            color_map=body.get("color_map") if isinstance(body.get("color_map"), list) else None,
        )

    @app.post(f"{API}/generate")
    def generate_endpoint(request: Request, body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            owner = owner_of(request)
        except ValueError:
            owner = ""
        backend = str(body.get("backend") or "global").strip() or "global"
        gemini_model = str(body.get("gemini_model") or "").strip() or None
        openai_model = str(body.get("openai_model") or "").strip() or None
        rt = runtime() if callable(runtime) else None
        try:
            with _llm_gemini.owner_context(owner):
                result = generate_motion_guide_script(
                    str(body.get("raw_prompt") or ""),
                    duration=float(body.get("duration") or 6.0),
                    aspect=str(body.get("aspect") or "16:9"),
                    video_tag=str(body.get("video_tag") or "<Video 1>"),
                    backend=backend,
                    gemini_model=gemini_model,
                    openai_model=openai_model,
                    runtime=rt,
                )
        except H3Error as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Script generation failed: {exc}") from exc
        return result

    @app.post(f"{API}/finetune")
    def finetune_endpoint(request: Request, body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            owner = owner_of(request)
        except ValueError:
            owner = ""
        backend = str(body.get("backend") or "global").strip() or "global"
        gemini_model = str(body.get("gemini_model") or "").strip() or None
        openai_model = str(body.get("openai_model") or "").strip() or None
        rt = runtime() if callable(runtime) else None
        try:
            with _llm_gemini.owner_context(owner):
                result = finetune_motion_guide_script(
                    str(body.get("current_script") or ""),
                    str(body.get("instruction") or ""),
                    raw_prompt=str(body.get("raw_prompt") or ""),
                    duration=float(body.get("duration") or 6.0),
                    aspect=str(body.get("aspect") or "16:9"),
                    video_tag=str(body.get("video_tag") or "<Video 1>"),
                    color_map=body.get("color_map") if isinstance(body.get("color_map"), list) else None,
                    prompt_directive=str(body.get("prompt_directive") or ""),
                    backend=backend,
                    gemini_model=gemini_model,
                    openai_model=openai_model,
                    runtime=rt,
                )
        except H3Error as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Script finetuning failed: {exc}") from exc
        return result

    @app.post(f"{API}/links")
    def link_media_endpoint(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            linked = store().link_media(str(body.get("media_name") or ""), body)
        except H3Error as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"link": linked}

    @app.get(f"{API}/links")
    def list_media_links_endpoint() -> dict[str, Any]:
        return {"links": store().list_media_links()}

    @app.get(f"{API}/links/{{media_name:path}}")
    def get_media_link_endpoint(media_name: str) -> dict[str, Any]:
        linked = store().get_media_link(media_name)
        return {"link": linked}
