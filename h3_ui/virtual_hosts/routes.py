"""Virtual Host (`.bcpuppet`) preset, upload, AI creation (Ideogram 4.6 Dev), texture serving, and layer editing routes."""

from __future__ import annotations

import json
from pathlib import Path
import secrets
import tempfile
from typing import Any, Callable, Iterator

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from h3_app.catalog import IMAGE_EXTENSIONS
from h3_app.errors import H3Error
from h3_app.virtual_hosts import creator
from h3_app.virtual_hosts import store as hosts
from h3_gpu import CPU_ONLY_MESSAGE, comfy_enabled, is_cpu_only as is_cpu_only, supports_local_gpu, unavailable_backend_message

from ..page_fields import library_items, library_source
from ..page_routes import (
    PageRun, conditional_response, file_response, file_version, owner_of, session_of,
)
from ..page_runs import guarded


def install_avatar_routes(
    app: FastAPI,
    *,
    api: str,
    avatar_store: Callable[[], hosts.VirtualHostStore],
    load_project: Callable[[str], dict[str, Any]] | None = None,
    assign: Callable[[str, str, str, str], dict[str, Any]] | None = None,
    services: Any = None,
    launch_job: Callable[..., PageRun] | None = None,
    set_run_progress: Callable[..., None] | None = None,
    public_run: Callable[[PageRun, str], dict[str, Any]] | None = None,
) -> None:
    """Register BaoCut `.bcpuppet` catalog, AI creator (Ideogram 4.6 Dev), upload, and layer editing routes."""

    def _gpu_image_services() -> Any | None:
        if not comfy_enabled():
            return None
        gen_fn = getattr(services, "generation_services", None) if services is not None else None
        return gen_fn() if callable(gen_fn) else gen_fn

    def _require_model_services(model_key: str, models_map: dict[str, dict[str, Any]]) -> Any | None:
        spec = models_map.get(model_key)
        if spec and not spec.get("requires_gpu", True):
            return None
        if not comfy_enabled():
            label = spec["label"] if spec else model_key
            raise H3Error(
                f"{label} requires Studio GPU (ComfyUI). Switch to a cloud API model (GPT Image / Nano Banana / MAI-Image) or attach ComfyUI. {unavailable_backend_message()}"
            )
        gen = _gpu_image_services()
        if gen is None:
            raise H3Error("Local GPU image generation services are unavailable in this runtime.")
        return gen

    def _library() -> Any:
        lib_fn = getattr(services, "library", None) if services is not None else None
        return lib_fn() if callable(lib_fn) else lib_fn

    def _runtime() -> Any:
        rt_fn = getattr(services, "runtime", None) if services is not None else None
        return rt_fn() if callable(rt_fn) else rt_fn

    def _free_gpu() -> None:
        fn = getattr(services, "free_gpu", None) if services is not None else None
        if callable(fn):
            fn()

    def _hf_token() -> str | None:
        fn = getattr(services, "hf_token", None) if services is not None else None
        if callable(fn):
            return fn()
        from h3_models import resolve_hf_token

        return resolve_hf_token()

    def _default_voice_suggestion(host: dict[str, Any]) -> tuple[str, str]:
        name = str(host.get("name") or host.get("id") or "Host").strip()
        gender = str(host.get("gender") or "").strip().lower()
        age = str(host.get("age") or "").strip().lower()
        age_phrase = {
            "child": "young child",
            "teen": "teenage",
            "twenties": "young adult in their twenties",
            "thirties": "adult in their thirties",
        }.get(age, "young adult")
        sex_phrase = gender if gender in ("male", "female") else "warm expressive"
        desc = (
            f"{age_phrase.capitalize()} {sex_phrase} voice, natural conversational cadence, "
            "clear articulation, warm studio timbre. Clean dry studio speech, no music or noise."
        )
        preview = (
            f"Hi, I'm {name}! Thanks for stopping by — let's dive right into today's story together."
        )
        return desc, preview

    @app.get(f"{api}/avatars", include_in_schema=False)
    @guarded
    def list_avatars_route():
        return {"avatars": avatar_store().list_presets()}

    def _workspace_store() -> Any:
        st_fn = getattr(services, "store", None) if services is not None else None
        if st_fn is not None:
            return st_fn() if callable(st_fn) else st_fn
        try:
            from h3_app.jobs import JOBS

            return getattr(JOBS, "store", None)
        except Exception:
            return None

    def _soundstage_project_voices(rt: Any) -> list[dict[str, Any]]:
        ws_store = _workspace_store()
        if ws_store is None or rt is None or not hasattr(ws_store, "soundstage_projects"):
            return []
        from h3_app.soundstage.results import clips_dir as ss_clips_dir
        from h3_app.soundstage.slots import SOUNDSTAGE_VOICE_SLOTS

        clips_root = ss_clips_dir(rt.output_dir)
        found: list[dict[str, Any]] = []
        try:
            project_names = list(ws_store.soundstage_projects())
        except Exception:
            return []
        for entry in project_names:
            proj_name = entry[0] if isinstance(entry, (tuple, list)) and entry else str(entry)
            try:
                data, _ = ws_store.soundstage_project(proj_name)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            shown = max(1, min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS))
            for slot in range(shown):
                raw_audio = str(data.get(f"voice_{slot}_audio") or "").strip()
                if not raw_audio:
                    continue
                cand = Path(raw_audio)
                if not cand.is_absolute():
                    cand = clips_root / raw_audio
                if not cand.is_file():
                    continue
                speaker_name = str(data.get(f"voice_{slot}_save_name") or "").strip() or f"Speaker {slot}"
                found.append({
                    "id": f"soundstage:{proj_name}:{slot}",
                    "project": proj_name,
                    "slot": slot,
                    "name": speaker_name,
                    "avatar_id": str(data.get(f"voice_{slot}_avatar_id") or "").strip(),
                    "description": str(data.get(f"voice_{slot}_description") or "").strip(),
                    "transcript": str(data.get(f"voice_{slot}_transcript") or "").strip(),
                    "audio_path": cand,
                })
        return found

    def _voice_design_engines() -> tuple[list[dict[str, str]], bool]:
        from h3_app.audio import voice_design as shared_vd

        local_vd_ok = supports_local_gpu("voice_design")
        modal_vd_ok = bool(shared_vd.modal_tts_url())
        engines = [
            *([] if not local_vd_ok else [{"id": shared_vd.ENGINE_QWEN, "label": "Qwen3-TTS VoiceDesign (Local GPU)"}]),
            {"id": shared_vd.ENGINE_ZONOS3, "label": "ZONOS3-Small (TTS / Voice Design)"},
            *([] if not modal_vd_ok else [{"id": shared_vd.ENGINE_MODAL, "label": "Modal VoiceDesign (Cloud)"}]),
        ]
        return engines, bool(local_vd_ok or modal_vd_ok)

    @app.get(f"{api}/avatars/voices", include_in_schema=False)
    @guarded
    def list_avatar_voices_route():
        from urllib.parse import quote
        from h3_app.audio import library as voice_library
        from h3_app.audio import voice_design as shared_vd

        rt = _runtime()
        if rt is None:
            return {"voices": [], "project_voices": [], "groups": [], "engines": [], "can_generate": False}
        voices = []
        for preset in voice_library.list_voices(rt):
            item = voice_library.serialize_voice(preset)
            ver = item.get("audio_version") or ""
            item["audio_url"] = (
                f"{api}/avatars/voices/audio?key={quote(preset.key)}"
                + (f"&v={quote(ver)}" if ver else "")
            )
            voices.append(item)
        project_voices = [
            {k: v for k, v in pv.items() if k != "audio_path"}
            for pv in _soundstage_project_voices(rt)
        ]
        engines, can_gen = _voice_design_engines()
        if not engines:
            engines = [{"id": shared_vd.ENGINE_QWEN, "label": "Qwen3-TTS VoiceDesign"}]
        return {
            "voices": voices,
            "project_voices": project_voices,
            "groups": voice_library.list_voice_groups(rt),
            "engines": engines,
            "default_engine": engines[0]["id"],
            "can_generate": can_gen,
        }

    @app.get(f"{api}/avatars/voices/audio", include_in_schema=False)
    @guarded
    def avatar_voice_audio_route(request: Request, key: str = "", v: str = ""):
        from h3_app.audio import library as voice_library

        rt = _runtime()
        if rt is None:
            raise HTTPException(status_code=404, detail="Voice library unavailable")
        clean_key = str(key or "").strip()
        if not clean_key:
            raise HTTPException(status_code=400, detail="Missing voice key")
        try:
            preset = voice_library.load_voice(clean_key, rt)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        suffix = preset.audio.suffix.lower()
        media_type = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }.get(suffix, "application/octet-stream")
        cache_hdr = "private, max-age=31536000, immutable" if v else "private, no-cache"
        return file_response(preset.audio, request=request, media_type=media_type, cache=cache_hdr)

    @app.patch(f"{api}/avatars/{{avatar_id}}/voice", include_in_schema=False)
    @guarded
    def assign_avatar_voice_route(avatar_id: str, body: dict = Body(...)):
        from h3_app.audio import library as voice_library

        voice_key = str(body.get("voice_key") if "voice_key" in body else body.get("default_voice_key") or "").strip()
        rt = _runtime()
        store = avatar_store()
        if voice_key.startswith("soundstage:"):
            if rt is None:
                raise H3Error("Runtime configuration is unavailable.")
            matched = next((pv for pv in _soundstage_project_voices(rt) if pv["id"] == voice_key), None)
            if matched is None:
                raise H3Error("That Soundstage project voice clip could not be found.")
            host = store.get_avatar(avatar_id)
            save_name = str(matched["name"] or (host or {}).get("name") or avatar_id).strip()[:60]
            saved = voice_library.save_voice(
                save_name,
                matched["audio_path"],
                matched["transcript"],
                rt,
                description=matched["description"],
                group="Virtual Hosts",
            )
            voice_key = saved.key
        elif voice_key and rt is not None:
            voice_library.load_voice(voice_key, rt)
        updated = store.set_default_voice(avatar_id, voice_key)
        status = (
            f"Assigned default voice '{voice_key}' to '{updated['name']}'."
            if voice_key
            else f"Cleared default voice for '{updated['name']}'."
        )
        return {
            "avatar": updated,
            "avatars": store.list_presets(),
            "voice_key": voice_key,
            "status": status,
        }

    @app.post(f"{api}/avatars/{{avatar_id}}/voice/generate", include_in_schema=False)
    @guarded
    def generate_avatar_voice_route(avatar_id: str, request: Request, body: dict = Body(...)):
        if launch_job is None or public_run is None:
            raise H3Error("Background job runner is unavailable.")
        from h3_app.audio import library as voice_library
        from h3_app.audio import voice_design as shared_vd

        engines, can_gen = _voice_design_engines()
        if not can_gen:
            raise H3Error(f"Voice generation requires GPU or MODAL_TTS_URL. {CPU_ONLY_MESSAGE}")
        owner = owner_of(request)
        session = session_of(request)
        store = avatar_store()
        host = store.get_avatar(avatar_id)
        if host is None:
            raise HTTPException(status_code=404, detail=f"Virtual host '{avatar_id}' not found.")
        rt = _runtime()
        if rt is None:
            raise H3Error("Runtime configuration is unavailable.")

        suggested_desc, suggested_preview = _default_voice_suggestion(host)
        description = str(body.get("description") or "").strip() or suggested_desc
        preview_text = str(body.get("preview_text") or "").strip() or suggested_preview
        requested_engine = str(body.get("engine") or "").strip()
        allowed_ids = [e["id"] for e in engines]
        engine = requested_engine if requested_engine in allowed_ids else allowed_ids[0]
        language = str(body.get("language") or "Auto").strip() or "Auto"
        save_name = str(body.get("save_name") or host.get("name") or host["id"]).strip()[:60]
        group = str(body.get("group") or "Virtual Hosts").strip()[:40] or "Virtual Hosts"

        def _work(active_run: PageRun) -> Iterator[str]:
            if set_run_progress:
                set_run_progress(active_run.id, stage=f"Generating voice ({engine})…", percent=20)
            yield f"Generating default voice for '{host['name']}' with {engine}…"
            cand_count = 2 if str(engine or "").lower().startswith("zonos") else 1
            candidates = shared_vd.design_voice_candidates(
                description,
                preview_text,
                rt,
                engine=engine,
                language=language,
                count=cand_count,
                free_gpu=_free_gpu,
                hf_token=_hf_token(),
                report=lambda msg: set_run_progress(active_run.id, stage=msg, percent=55) if set_run_progress else None,
            )
            valid = [c for c in candidates if c.audio_path and c.audio_path.is_file()]
            scored_valid = [c for c in valid if getattr(c, "quality_score", None) is not None]
            best = (
                max(scored_valid, key=lambda c: float(c.quality_score))
                if scored_valid
                else (valid[0] if valid else None)
            )
            if best is None or best.audio_path is None:
                err = next((c.error for c in candidates if c.error), "Voice generation produced no audio.")
                raise H3Error(err)
            if set_run_progress:
                set_run_progress(active_run.id, stage="Saving voice to library…", percent=85)
            saved = voice_library.save_voice(
                save_name,
                best.audio_path,
                best.transcript or preview_text,
                rt,
                description=description,
                group=group,
            )
            updated = store.set_default_voice(avatar_id, saved.key)
            if set_run_progress:
                set_run_progress(active_run.id, stage="Default voice ready", percent=100)
            serialized = voice_library.serialize_voice(saved)
            active_run.result = {
                "avatar": updated,
                "avatars": store.list_presets(),
                "voice": serialized,
                "voice_key": saved.key,
                "status": f"Generated & assigned default voice '{saved.name}' to '{updated['name']}'.",
            }
            yield active_run.result["status"]

        run = launch_job(
            owner=owner,
            session=session,
            project_id=f"avatar_voice:{avatar_id}",
            kind="avatar_voice",
            family="voice_design",
            values=[],
            status=f"Generating default voice for '{host['name']}'…",
            work_gen=_work,
            conflict_key=f"avatar_voice:{avatar_id}",
        )
        return {"run": public_run(run, f"avatar_voice:{avatar_id}")}

    @app.get(f"{api}/avatars/create/config", include_in_schema=False)
    @guarded
    def avatar_create_config_route():
        gpu_ok = _gpu_image_services() is not None
        base_models = [
            {
                "id": mid,
                "label": spec["label"],
                "supports_i2i": spec["supports_i2i"],
                "requires_gpu": bool(spec.get("requires_gpu", True)),
                "available": creator.image_model_available(mid, gpu_available=gpu_ok),
            }
            for mid, spec in creator.BASE_IMAGE_MODELS.items()
        ]
        edit_models = [
            {
                "id": mid,
                "label": spec["label"],
                "requires_gpu": bool(spec.get("requires_gpu", True)),
                "available": creator.image_model_available(mid, gpu_available=gpu_ok),
            }
            for mid, spec in creator.EDIT_IMAGE_MODELS.items()
        ]
        default_base = (
            creator.DEFAULT_BASE_IMAGE_MODEL
            if creator.image_model_available(creator.DEFAULT_BASE_IMAGE_MODEL, gpu_available=gpu_ok)
            else next((m["id"] for m in base_models if m["available"]), creator.DEFAULT_BASE_IMAGE_MODEL)
        )
        default_edit = (
            creator.DEFAULT_EDIT_IMAGE_MODEL
            if creator.image_model_available(creator.DEFAULT_EDIT_IMAGE_MODEL, gpu_available=gpu_ok)
            else next((m["id"] for m in edit_models if m["available"]), creator.DEFAULT_EDIT_IMAGE_MODEL)
        )
        nb3_ok = creator.image_model_available("nano_banana", gpu_available=gpu_ok)
        any_edit_ok = any(m["available"] for m in edit_models)
        fast_sheet_models = [
            {
                "id": mid,
                "label": spec["label"],
                "short_label": spec["short_label"],
                "provider": spec["provider"],
                "width": spec["width"],
                "height": spec["height"],
                "cols": spec["cols"],
                "rows": spec["rows"],
                "requires_gpu": False,
                "supports_i2i": True,
                "available": creator.fast_sheet_model_available(mid),
            }
            for mid, spec in creator.FAST_SHEET_MODELS.items()
        ]
        default_fast_sheet = (
            creator.DEFAULT_FAST_SHEET_MODEL
            if creator.fast_sheet_model_available(creator.DEFAULT_FAST_SHEET_MODEL)
            else next((m["id"] for m in fast_sheet_models if m["available"]), creator.DEFAULT_FAST_SHEET_MODEL)
        )
        any_sheet_ok = any(m["available"] for m in fast_sheet_models)
        pipelines = [
            {
                **spec,
                "available": (
                    nb3_ok if spec.get("requires_nano_banana")
                    else (any_sheet_ok if spec.get("is_fast_sheet") else any_edit_ok)
                ),
            }
            for spec in creator.BUILD_PIPELINES.values()
        ]
        local_flash_ok = supports_local_gpu("kandinsky_imagesr_flash")
        return {
            "available": gpu_ok or any(m["available"] for m in base_models) or any_edit_ok or any_sheet_ok,
            "gpu_available": gpu_ok,
            "upscale_available": bool(gpu_ok or local_flash_ok),
            "sheet_int8_available": local_flash_ok,
            "decision_available": creator.vh_decision.available(),
            "default_auto_regenerate": False,
            "has_library": _library() is not None,
            "engine": "Ideogram 4.6 Dev",
            "base_system_prompt": creator.BASE_RIG_SYSTEM_PROMPT,
            "base_models": base_models,
            "default_base_model": default_base,
            "edit_models": edit_models,
            "default_edit_model": default_edit,
            "fast_sheet_models": fast_sheet_models,
            "default_fast_sheet_model": default_fast_sheet,
            "upscale_models": creator.avatar_upscale_models(
                gpu_available=gpu_ok, local_flash_available=local_flash_ok,
            ),
            "default_upscale_model": (
                creator.KANDINSKY_IMAGESR_FLASH_2X
                if (not gpu_ok and local_flash_ok)
                else creator.DEFAULT_AVATAR_UPSCALE_MODEL
            ),
            "pipelines": pipelines,
            "default_pipeline": "fast_sheet",
            "default_expression_preset": "full",
            "aspects": [
                {"id": aid, "label": spec["label"], "width": spec["width"], "height": spec["height"]}
                for aid, spec in creator.AVATAR_ASPECTS.items()
            ],
            "styles": [
                {"id": sid, "label": spec["label"], "width": spec["width"], "height": spec["height"]}
                for sid, spec in creator.AVATAR_STYLES.items()
            ],
            "expression_presets": [
                {"id": "none", "label": "Fast · Core only (7 edits / 5 mux)"},
                {"id": "standard", "label": "Standard · + Smile & Surprised (9 edits / 5 mux)"},
                {"id": "full", "label": "Full · All 5 expressions (12 edits / 5 mux)"},
            ],
        }

    @app.post(f"{api}/avatars/create/prompt", include_in_schema=False)
    @guarded
    def avatar_create_prompt_route(body: dict = Body(...)):
        prompt = str(body.get("prompt") or "")
        style = str(body.get("style") or creator.DEFAULT_AVATAR_STYLE)
        custom_style = str(body.get("custom_style") or "")
        custom_aspect = str(body.get("custom_aspect") or "")
        has_reference = bool(body.get("has_reference", False))
        full_prompt = creator.build_base_portrait_prompt(
            prompt,
            style=style,
            custom_style=custom_style,
            custom_aspect=custom_aspect,
            has_reference=has_reference,
        )
        return {"prompt": full_prompt}

    @app.get(f"{api}/avatars/media", include_in_schema=False)
    @guarded
    def avatar_media_library_route(request: Request, query: str = "", limit: int = 36):
        owner_of(request)
        lib = _library()
        if lib is None:
            return {"items": [], "available": False}
        data = library_items(lib, query, limit, mode="Image")
        raster_items = [
            it for it in (data.get("items") or [])
            if Path(str(it.get("path") or "")).suffix.lower() in IMAGE_EXTENSIONS
        ]
        return {"items": raster_items, "available": True}

    @app.post(f"{api}/avatars/create/import-base", include_in_schema=False)
    @guarded
    async def import_avatar_base_route(
        request: Request,
        style: str = Form(creator.DEFAULT_AVATAR_STYLE),
        custom_aspect: str = Form(""),
        media_path: str = Form(""),
        file: UploadFile | None = File(None),
    ):
        owner_of(request)
        av_root = avatar_store().root
        tmp_path: Path | None = None
        try:
            if file is not None and file.filename:
                raw = await file.read(20 * 1024 * 1024 + 1)
                if len(raw) > 20 * 1024 * 1024:
                    raise H3Error("Base portrait image exceeds the 20 MB limit.")
                if not raw:
                    raise H3Error("Uploaded image file is empty.")
                suffix = Path(file.filename).suffix.lower() or ".png"
                if suffix not in IMAGE_EXTENSIONS:
                    raise H3Error("Choose a PNG, JPG, or WebP image for the base portrait.")
                tmp_file = tempfile.NamedTemporaryFile(prefix="h3_av_base_", suffix=suffix, delete=False)
                tmp_file.write(raw)
                tmp_file.close()
                tmp_path = Path(tmp_file.name)
                src_path: str | Path = tmp_path
                source_label = "upload"
            elif str(media_path or "").strip():
                lib = _library()
                if lib is None:
                    raise H3Error("Media library is unavailable here.")
                src_str = library_source(lib, str(media_path).strip())
                if Path(src_str).suffix.lower() not in IMAGE_EXTENSIONS:
                    raise H3Error("SVG files cannot be used as a raster base portrait; choose a PNG, JPG, or WebP image.")
                src_path = src_str
                source_label = "media"
            else:
                raise H3Error("Upload an image file or select an image from Media first.")

            draft = creator.import_base_avatar_image(
                avatar_root=av_root,
                image_path=src_path,
                style=style,
                custom_aspect=custom_aspect,
                source_label=source_label,
            )
            preview_target = creator.draft_preview(av_root, draft["draft_id"])
            preview_ver = file_version(preview_target) if preview_target is not None else ""
            preview_url = f"{api}/avatars/draft/{draft['draft_id']}/image"
            if preview_ver:
                preview_url = f"{preview_url}?v={preview_ver}"
            return {
                "draft": draft,
                "preview_url": preview_url,
                "status": "Base portrait loaded! Review it, then click Auto-Generate Layers & Pack.",
            }
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @app.get(f"{api}/avatars/draft/{{draft_id}}/image", include_in_schema=False)
    @guarded
    def avatar_draft_image_route(draft_id: str, request: Request):
        target = creator.draft_preview(avatar_store().root, draft_id)
        if target is None:
            raise HTTPException(status_code=404, detail="Draft portrait not found")
        return file_response(
            target,
            request=request,
            media_type="image/png",
            version=file_version(target),
            unversioned_cache="private, max-age=3600",
        )

    @app.post(f"{api}/avatars/create/base", include_in_schema=False)
    @guarded
    async def create_avatar_base_route(
        request: Request,
        prompt: str = Form(""),
        style: str = Form(creator.DEFAULT_AVATAR_STYLE),
        custom_style: str = Form(""),
        custom_aspect: str = Form(""),
        base_model: str = Form(creator.DEFAULT_BASE_IMAGE_MODEL),
        webgl_sheet: bool = Form(False),
        nextgen_mode: str = Form("sheets"),
        sheet_resolution: str = Form("4K"),
        gpt_model: str = Form(""),
        seed: int = Form(-1),
        steps: int = Form(12),
        project_id: str = Form(""),
        reference_image: UploadFile | None = File(None),
    ):
        if launch_job is None or public_run is None:
            raise H3Error("Background job runner is unavailable.")
        model_key = base_model if base_model in creator.BASE_IMAGE_MODELS else creator.DEFAULT_BASE_IMAGE_MODEL
        if webgl_sheet:
            if nextgen_mode not in ("single", "sheets") or sheet_resolution not in ("2K", "4K"):
                raise H3Error("Unknown WebGL2 sheet configuration.")
            model_key = "nano_banana"
        elif gpt_model:
            model_key = "gpt_image"
        model_spec = creator.BASE_IMAGE_MODELS[model_key]
        gen_services = _require_model_services(model_key, creator.BASE_IMAGE_MODELS)
        owner = owner_of(request)
        session = session_of(request)
        pid = str(project_id or "").strip()
        proj = load_project(pid) if (pid and load_project is not None) else None

        ref_tmp_path: Path | None = None
        if reference_image is not None and reference_image.filename:
            raw_ref = await reference_image.read(20 * 1024 * 1024 + 1)
            if len(raw_ref) > 20 * 1024 * 1024:
                raise H3Error("Reference image exceeds the 20 MB limit.")
            if raw_ref:
                suffix = Path(reference_image.filename).suffix.lower() or ".png"
                tmp_file = tempfile.NamedTemporaryFile(prefix="h3_av_ref_", suffix=suffix, delete=False)
                tmp_file.write(raw_ref)
                tmp_file.close()
                ref_tmp_path = Path(tmp_file.name)

        rt = services.runtime()
        av_root = avatar_store().root

        def _work(active_run: PageRun) -> Iterator[str]:
            try:
                if set_run_progress:
                    set_run_progress(active_run.id, stage=f"Base Portrait · {model_spec['label']}", percent=15)
                yield f"Generating base portrait with {model_spec['label']}…"
                draft = creator.generate_base_avatar(
                    avatar_root=av_root,
                    user_prompt=prompt,
                    style=style,
                    custom_style=custom_style,
                    custom_aspect=custom_aspect,
                    base_model=model_key,
                    webgl_sheet=webgl_sheet, nextgen_mode=nextgen_mode,
                    sheet_resolution=sheet_resolution, gpt_model=gpt_model,
                    reference_image_path=ref_tmp_path,
                    seed=seed,
                    steps=steps,
                    services=gen_services,
                    runtime=rt,
                    project=proj,
                    report=lambda m: set_run_progress(active_run.id, stage=m) if set_run_progress else None,
                )
                if set_run_progress:
                    set_run_progress(active_run.id, stage="Base portrait ready", percent=100)
                preview_target = creator.draft_preview(av_root, draft["draft_id"])
                preview_ver = file_version(preview_target) if preview_target is not None else ""
                preview_url = f"{api}/avatars/draft/{draft['draft_id']}/image"
                if preview_ver:
                    preview_url = f"{preview_url}?v={preview_ver}"
                active_run.result = {
                    "draft": draft,
                    "preview_url": preview_url,
                    "status": ("Complete WebGL2 sheet ready. Finish locally without further generation."
                               if webgl_sheet and nextgen_mode == "single" else "Portrait and body ready. Finish the WebGL2 rig with one more call."
                               if webgl_sheet else "Base portrait generated! Review it, then click Auto-Generate Layers & Pack."),
                }
                yield active_run.result["status"]
            finally:
                if ref_tmp_path is not None:
                    ref_tmp_path.unlink(missing_ok=True)

        try:
            run = launch_job(
                owner=owner,
                session=session,
                project_id=pid or "avatar_creator",
                kind="avatar_base",
                family=model_spec["family"],
                values=[],
                status=f"Generating base portrait with {model_spec['label']}…",
                work_gen=_work,
                conflict_key=f"base:{secrets.token_hex(6)}",
            )
        except Exception:
            if ref_tmp_path is not None:
                ref_tmp_path.unlink(missing_ok=True)
            raise
        return {"run": public_run(run, pid or "avatar_creator")}

    @app.post(f"{api}/avatars/create/fast-sheet", include_in_schema=False)
    @guarded
    async def create_avatar_fast_sheet_route(
        request: Request,
        prompt: str = Form(""),
        name: str = Form("AI Host"),
        style: str = Form(creator.DEFAULT_AVATAR_STYLE),
        custom_style: str = Form(""),
        sheet_model: str = Form(creator.DEFAULT_FAST_SHEET_MODEL),
        auto_regenerate: bool = Form(False),
        auto_upscale: bool = Form(False),
        seed: int = Form(-1),
        steps: int = Form(12),
        project_id: str = Form(""),
        role: str = Form(""),
        reference_image: UploadFile | None = File(None),
    ):
        if launch_job is None or public_run is None:
            raise H3Error("Background job runner is unavailable.")
        model_key = creator.normalize_fast_sheet_model(sheet_model)
        spec = creator.FAST_SHEET_MODELS[model_key]
        if not creator.fast_sheet_model_available(model_key):
            raise H3Error(f"{spec['label']} is not configured. Check your API credentials in System / .env.")
        owner = owner_of(request)
        session = session_of(request)
        pid = str(project_id or "").strip()
        target_role = str(role or "").strip()
        proj = load_project(pid) if (pid and load_project is not None) else None

        ref_tmp_path: Path | None = None
        if reference_image is not None and reference_image.filename:
            raw_ref = await reference_image.read(20 * 1024 * 1024 + 1)
            if len(raw_ref) > 20 * 1024 * 1024:
                raise H3Error("Reference image exceeds the 20 MB limit.")
            if raw_ref:
                suffix = Path(reference_image.filename).suffix.lower() or ".png"
                tmp_file = tempfile.NamedTemporaryFile(prefix="h3_av_sheet_ref_", suffix=suffix, delete=False)
                tmp_file.write(raw_ref)
                tmp_file.close()
                ref_tmp_path = Path(tmp_file.name)

        rt = services.runtime()
        av_store = avatar_store()

        def _work(active_run: PageRun) -> Iterator[str]:
            try:
                def _report(msg: str) -> None:
                    pct = 25 if msg.startswith("[1/") else (65 if msg.startswith("[2/") else 85)
                    if set_run_progress:
                        set_run_progress(active_run.id, stage=msg, percent=pct)

                yield f"Generating Fast 6-in-1 virtual host with {spec['short_label']}…"
                gpu_services = _gpu_image_services() if auto_upscale else None
                up_model = (
                    creator.KANDINSKY_IMAGESR_FLASH_2X
                    if (gpu_services is None and supports_local_gpu("kandinsky_imagesr_flash"))
                    else creator.DEFAULT_AVATAR_UPSCALE_MODEL
                )
                entry = creator.generate_fast_sheet_avatar(
                    avatar_store=av_store,
                    user_prompt=prompt,
                    name=name,
                    style=style,
                    custom_style=custom_style,
                    sheet_model=model_key,
                    reference_image_path=ref_tmp_path,
                    auto_regenerate=bool(auto_regenerate),
                    auto_upscale=bool(auto_upscale),
                    upscale_model=up_model,
                    seed=seed,
                    steps=steps,
                    services=gpu_services,
                    runtime=rt,
                    project=proj,
                    report=_report,
                )
                dec = entry.get("decision") if isinstance(entry.get("decision"), dict) else None
                flagged = list((dec or {}).get("flagged_layers") or [])
                if dec and flagged:
                    status_msg = (
                        f"Created Fast 6-in-1 host '{entry['name']}' (Smart QC {dec.get('score', '?')}/100) — "
                        f"{len(flagged)} layer{'s' if len(flagged) != 1 else ''} flagged in Layer Workbench."
                    )
                elif dec:
                    status_msg = f"Created Fast 6-in-1 host '{entry['name']}' (Smart QC {dec.get('score', '?')}/100 · {dec.get('label', 'OK')})!"
                else:
                    status_msg = f"Created Fast 6-in-1 host '{entry['name']}' in 1 call!"
                res_payload: dict[str, Any] = {
                    "avatar": entry,
                    "avatars": av_store.list_presets(),
                    "status": status_msg,
                }
                if pid and target_role and assign is not None:
                    res_payload.update(assign(owner, pid, target_role, entry["id"]))
                if set_run_progress:
                    set_run_progress(active_run.id, stage="Virtual host ready", percent=100)
                active_run.result = res_payload
                yield res_payload["status"]
            finally:
                if ref_tmp_path is not None:
                    ref_tmp_path.unlink(missing_ok=True)

        try:
            run = launch_job(
                owner=owner,
                session=session,
                project_id=pid or "avatar_creator",
                kind="avatar_fast_sheet",
                family=spec["family"],
                values=[],
                status=f"Generating Fast 6-in-1 sheet with {spec['short_label']}…",
                work_gen=_work,
                conflict_key=f"sheet:{secrets.token_hex(6)}",
            )
        except Exception:
            if ref_tmp_path is not None:
                ref_tmp_path.unlink(missing_ok=True)
            raise
        return {"run": public_run(run, pid or "avatar_creator")}

    @app.post(f"{api}/avatars/create/build", include_in_schema=False)
    @guarded
    def create_avatar_build_route(request: Request, body: dict = Body(...)):
        if launch_job is None or public_run is None:
            raise H3Error("Background job runner is unavailable.")
        owner = owner_of(request)
        session = session_of(request)
        draft_id = str(body.get("draft_id") or "").strip()
        if not draft_id:
            raise H3Error("Generate a base portrait first.")
        pipeline = creator.normalize_pipeline(body.get("pipeline"))
        saved_mode = creator.draft_sheet_mode(avatar_store().root, draft_id) if pipeline == "nextgen" else ""
        nextgen_mode = str(body.get("nextgen_mode") or saved_mode or "sheets")
        local_pack = saved_mode == nextgen_mode == "single"
        if pipeline == "nextgen" and nextgen_mode not in ("single", "sheets", "layers"):
            raise H3Error("Unknown WebGL2 generation mode.")
        sheet_model = creator.normalize_fast_sheet_model(body.get("sheet_model"))
        if pipeline == "nextgen":
            edit_key = "nano_banana"
            if not local_pack and not creator.image_model_available("nano_banana", gpu_available=_gpu_image_services() is not None):
                raise H3Error("Next-Gen WebGL2 rig requires Nano Banana 3 (configure GEMINI_API_KEY in System).")
            edit_spec = creator.EDIT_IMAGE_MODELS[edit_key]
            gen_services = None
        elif pipeline == "fast_sheet":
            s_spec = creator.FAST_SHEET_MODELS[sheet_model]
            if not creator.fast_sheet_model_available(sheet_model):
                raise H3Error(f"{s_spec['label']} is not configured. Check your API credentials in System / .env.")
            edit_key = s_spec["provider"]
            edit_spec = {"label": s_spec["short_label"], "family": s_spec["family"], "requires_gpu": False}
            gen_services = None
        else:
            raw_edit_model = str(body.get("edit_model") or creator.DEFAULT_EDIT_IMAGE_MODEL).strip()
            edit_key = raw_edit_model if raw_edit_model in creator.EDIT_IMAGE_MODELS else creator.DEFAULT_EDIT_IMAGE_MODEL
            edit_spec = creator.EDIT_IMAGE_MODELS[edit_key]
            gen_services = _require_model_services(edit_key, creator.EDIT_IMAGE_MODELS)
        name = str(body.get("name") or "AI Host").strip()
        expression_preset = str(body.get("expression_preset") or "full").strip().lower()
        snapback = bool(body.get("snapback", True))
        auto_regenerate = bool(body.get("auto_regenerate", False))
        seed = int(body.get("seed") if body.get("seed") is not None else -1)
        steps = int(body.get("steps") if body.get("steps") is not None else 12)
        pid = str(body.get("project_id") or "").strip()
        target_role = str(body.get("role") or "").strip()
        proj = load_project(pid) if (pid and load_project is not None) else None
        rt = services.runtime()
        av_store = avatar_store()

        def _work(active_run: PageRun) -> Iterator[str]:
            total_steps = creator.pipeline_step_count(pipeline, expression_preset, nextgen_mode)
            if saved_mode == nextgen_mode and saved_mode in ("single", "sheets"):
                total_steps -= 1
            step_counter = [0]

            def _report(msg: str) -> None:
                if msg.startswith("["):
                    step_counter[0] += 1
                pct = min(95, int(round((step_counter[0] / max(1, total_steps + 1)) * 100)))
                if set_run_progress:
                    set_run_progress(active_run.id, stage=msg, percent=pct)

            pipe_label = creator.BUILD_PIPELINES[pipeline]["short_label"]
            if total_steps:
                yield f"Building {pipe_label} ({total_steps} {edit_spec['label']} passes)…"
            else:
                yield "Packing saved WebGL2 sheet locally…"
            entry = creator.build_puppet_from_draft(
                avatar_store=av_store,
                draft_id=draft_id,
                name=name,
                expression_preset=expression_preset,
                edit_model=edit_key,
                pipeline=pipeline,
                nextgen_mode=nextgen_mode,
                sheet_resolution=str(body.get("sheet_resolution") or "4K"),
                sheet_upscale=body.get("sheet_upscale", 1),
                sheet_upscaler=str(body.get("sheet_upscaler") or "lanczos"),
                sheet_model=sheet_model,
                snapback=snapback,
                auto_regenerate=auto_regenerate,
                seed=seed,
                steps=steps,
                services=gen_services,
                runtime=rt,
                project=proj,
                report=_report,
            )
            dec = entry.get("decision") if isinstance(entry.get("decision"), dict) else None
            flagged = list((dec or {}).get("flagged_layers") or [])
            if dec and flagged:
                status_msg = (
                    f"Created virtual host '{entry['name']}' (Smart QC {dec.get('score', '?')}/100) — "
                    f"{len(flagged)} layer{'s' if len(flagged) != 1 else ''} flagged for regeneration in Layer Workbench."
                )
            elif dec:
                status_msg = f"Created virtual host '{entry['name']}' (Smart QC {dec.get('score', '?')}/100 · {dec.get('label', 'OK')})!"
            else:
                status_msg = f"Created virtual host '{entry['name']}'!"
            res_payload: dict[str, Any] = {
                "avatar": entry,
                "avatars": av_store.list_presets(),
                "status": status_msg,
            }
            if pid and target_role and assign is not None:
                res_payload.update(assign(owner, pid, target_role, entry["id"]))
            if set_run_progress:
                set_run_progress(active_run.id, stage="Virtual host ready", percent=100)
            active_run.result = res_payload
            yield res_payload["status"]

        run = launch_job(
            owner=owner,
            session=session,
            project_id=pid or "avatar_creator",
            kind="avatar_build",
            family=edit_spec["family"],
            values=[],
            status="Packing saved WebGL2 sheet locally…" if local_pack else f"Auto-generating virtual host layers with {edit_spec['label']}…",
            work_gen=_work,
            conflict_key=f"draft:{draft_id}",
        )
        return {"run": public_run(run, pid or "avatar_creator")}

    versioned_cache = "private, max-age=31536000, immutable"

    @app.get(f"{api}/avatars/{{avatar_id}}/thumb", include_in_schema=False)
    @guarded
    def avatar_thumb_route(avatar_id: str, request: Request, v: str = ""):
        path, mime = avatar_store().resolve_thumbnail_path(avatar_id)
        cache_hdr = "private, no-cache" if str(avatar_id).startswith("custom-") else "public, max-age=86400"
        return file_response(path, request=request, cache=versioned_cache if v else cache_hdr, media_type=mime)

    @app.get(f"{api}/avatars/{{avatar_id}}/source-ref", include_in_schema=False)
    @guarded
    def avatar_source_ref_route(avatar_id: str, request: Request, v: str = ""):
        resolved = avatar_store().resolve_source_ref_path(avatar_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail="No raw creation reference image saved for this avatar.")
        path, mime = resolved
        return file_response(path, request=request, cache=versioned_cache if v else "private, no-cache", media_type=mime)

    @app.get(f"{api}/avatars/{{avatar_id}}/model.json", include_in_schema=False)
    @guarded
    def avatar_model_route(avatar_id: str, request: Request, v: str = ""):
        store = avatar_store()
        model = store.read_model_json(avatar_id)
        revision = store.package_revision(store.resolve_package_path(avatar_id))
        return conditional_response(
            request,
            json.dumps(model, separators=(",", ":")),
            media_type="application/json",
            cache_control=versioned_cache if v and v == revision else "private, no-cache",
            etag=f'"model-{revision}"',
            headers={"X-Avatar-Revision": revision},
        )

    @app.get(f"{api}/avatars/{{avatar_id}}/preview", include_in_schema=False)
    @guarded
    def avatar_preview_route(avatar_id: str, request: Request, v: str = "", expressions: bool = False):
        store = avatar_store()
        revision = store.package_revision(store.resolve_package_path(avatar_id))
        # Revalidate a stage opened without a catalog without reading any texture files.
        def preview_headers(rev: str) -> dict[str, str]:
            return {
                "Cache-Control": versioned_cache if v else "private, no-cache",
                "ETag": f'W/"preview-1-{int(expressions)}-{rev}"',
                "X-Avatar-Revision": rev,
            }

        headers = preview_headers(revision)
        if v and v != revision:
            return Response(status_code=409, headers={"Cache-Control": "no-store"})
        if request.headers.get("if-none-match") == headers["ETag"]:
            return Response(status_code=304, headers=headers)
        revision, model, images = store.preview_textures(avatar_id, expressions=expressions)
        if v and v != revision:
            return Response(status_code=409, headers={"Cache-Control": "no-store"})
        # Use the browser's native multipart parser. Names have passed the package path allowlist.
        boundary = secrets.token_hex(16)
        parts = []
        if not expressions:
            parts.extend((
                f'--{boundary}\r\nContent-Disposition: form-data; name="@model"\r\n\r\n'.encode("ascii"),
                json.dumps(model, separators=(",", ":")).encode(), b"\r\n",
            ))
        for name, data in images.items():
            parts.extend((
                (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="cut"\r\n'
                 'Content-Type: application/octet-stream\r\n\r\n').encode("ascii"),
                data, b"\r\n",
            ))
        parts.append(f"--{boundary}--\r\n".encode("ascii"))
        return Response(b"".join(parts), media_type=f"multipart/form-data; boundary={boundary}",
                        headers=preview_headers(revision))

    @app.get(f"{api}/avatars/{{avatar_id}}/tex/{{tex_path:path}}", include_in_schema=False)
    @guarded
    def avatar_texture_route(avatar_id: str, tex_path: str, request: Request, size: str = "full", v: str = ""):
        data, mime = avatar_store().read_texture_bytes(avatar_id, tex_path, small=size == "small")
        if v:
            cache_hdr = versioned_cache
        else:
            cache_hdr = "private, no-cache" if str(avatar_id).startswith("custom-") else "public, max-age=86400"
        return conditional_response(
            request,
            data,
            media_type=mime,
            cache_control=cache_hdr,
        )

    def _attach_layer_urls(info: dict[str, Any]) -> dict[str, Any]:
        enc_id = info["avatar_id"]
        for layer in info.get("layers") or []:
            if layer.get("exists"):
                layer["image_url"] = f"{api}/avatars/{enc_id}/layers/{layer['key']}/image"
        for cut in info.get("cuts") or []:
            if cut.get("texture"):
                cut["image_url"] = f"{api}/avatars/{enc_id}/tex/{cut['texture']}"
        return info

    @app.get(f"{api}/avatars/{{avatar_id}}/layers", include_in_schema=False)
    @guarded
    def avatar_layers_route(avatar_id: str):
        info = creator.list_avatar_source_layers(avatar_store(), avatar_id)
        return _attach_layer_urls(info)

    @app.get(f"{api}/avatars/{{avatar_id}}/layers/{{layer_key}}/image", include_in_schema=False)
    @guarded
    def avatar_layer_image_route(avatar_id: str, layer_key: str, request: Request, v: str = "", size: str = "full"):
        store = avatar_store()
        path = creator.resolve_avatar_source_layer_image(store, avatar_id, layer_key)
        cache_hdr = versioned_cache if v else "private, no-cache"
        if size == "small":
            try:
                preview = store.source_thumbnail(avatar_id, path)
            except (OSError, ValueError, ImportError, KeyError):
                preview = None
            if preview:
                return file_response(preview, request=request, cache=cache_hdr, media_type="image/webp")
        return file_response(path, request=request, cache=cache_hdr, media_type="image/png")

    @app.post(f"{api}/avatars/{{avatar_id}}/layers/rebundle", include_in_schema=False)
    @guarded
    def rebundle_avatar_layers_route(avatar_id: str, upgrade: bool = False):
        av_store = avatar_store()
        updated = creator.rebundle_avatar_from_sources(
            avatar_store=av_store,
            avatar_id=avatar_id,
            upgrade=upgrade,
        )
        if upgrade:
            return {"avatar": updated, "avatars": av_store.list_presets()}
        layers_info = _attach_layer_urls(creator.list_avatar_source_layers(av_store, updated["id"]))
        return {
            "avatar": updated,
            "avatars": av_store.list_presets(),
            "layers": layers_info,
            "status": f"Rebundled .bcpuppet for '{updated['name']}'!",
        }

    @app.post(f"{api}/avatars/{{avatar_id}}/layers/regenerate", include_in_schema=False)
    @guarded
    def regenerate_avatar_layers_route(avatar_id: str, request: Request, body: dict = Body(...)):
        if launch_job is None or public_run is None:
            raise H3Error("Background job runner is unavailable.")
        owner = owner_of(request)
        session = session_of(request)
        raw_layers = body.get("layers")
        if isinstance(raw_layers, str):
            layer_keys = [raw_layers]
        elif isinstance(raw_layers, list):
            layer_keys = [str(x) for x in raw_layers if str(x or "").strip()]
        else:
            layer_keys = []
        layer_keys = list(dict.fromkeys(key.strip().lower() for key in layer_keys if key.strip()))
        if not layer_keys:
            raise H3Error("Select at least one layer to regenerate.")
        raw_edit_model = str(body.get("edit_model") or "").strip()
        edit_key = raw_edit_model if raw_edit_model in creator.EDIT_IMAGE_MODELS else creator.DEFAULT_EDIT_IMAGE_MODEL
        if layer_keys == ["partmap"]:
            edit_key = creator.DEFAULT_PARTMAP_MODEL
        edit_spec = creator.EDIT_IMAGE_MODELS[edit_key]
        gen_services = _require_model_services(edit_key, creator.EDIT_IMAGE_MODELS)
        custom_note = str(body.get("custom_note") or "").strip()
        rebundle = bool(body.get("rebundle", False))
        seed = int(body.get("seed") if body.get("seed") is not None else -1)
        steps = int(body.get("steps") if body.get("steps") is not None else 12)
        pid = str(body.get("project_id") or "").strip()
        proj = load_project(pid) if (pid and load_project is not None) else None
        rt = services.runtime()
        av_store = avatar_store()

        def _work(active_run: PageRun) -> Iterator[str]:
            total = len(layer_keys)
            step_counter = [0]

            def _report(msg: str) -> None:
                if msg.startswith("["):
                    step_counter[0] += 1
                pct = min(95, int(round((step_counter[0] / max(1, total + (1 if rebundle else 0))) * 100)))
                if set_run_progress:
                    set_run_progress(active_run.id, stage=msg, percent=pct)

            yield f"Regenerating {total} layer{'s' if total != 1 else ''} with {edit_spec['label']}…"
            updated = creator.regenerate_avatar_layers(
                avatar_store=av_store,
                avatar_id=avatar_id,
                layer_keys=layer_keys,
                custom_note=custom_note,
                edit_model=edit_key,
                auto_partmap=True,
                seed=seed,
                steps=steps,
                rebundle=rebundle,
                services=gen_services,
                runtime=rt,
                project=proj,
                report=_report,
            )
            layers_info = _attach_layer_urls(creator.list_avatar_source_layers(av_store, updated["id"]))
            if set_run_progress:
                set_run_progress(active_run.id, stage="Layers regenerated", percent=100)
            active_run.result = {
                "avatar": updated,
                "avatars": av_store.list_presets(),
                "layers": layers_info,
                "rebundled": rebundle,
                "status": (
                    f"Regenerated {total} layer{'s' if total != 1 else ''} & rebundled '{updated['name']}'!"
                    if rebundle
                    else f"Regenerated {total} layer{'s' if total != 1 else ''}. Review, then click Rebundle .bcpuppet when ready."
                ),
            }
            yield active_run.result["status"]

        run = launch_job(
            owner=owner,
            session=session,
            project_id=pid or "avatar_creator",
            kind="avatar_regen",
            family=edit_spec["family"],
            values=[],
            status=f"Regenerating {len(layer_keys)} avatar layer{'s' if len(layer_keys) != 1 else ''} with {edit_spec['label']}…",
            work_gen=_work,
            conflict_key=f"avatar:{avatar_id}",
        )
        return {"run": public_run(run, pid or "avatar_creator")}

    @app.post(f"{api}/avatars/{{avatar_id}}/layers/upscale", include_in_schema=False)
    @guarded
    def upscale_avatar_layers_route(avatar_id: str, request: Request, body: dict = Body(...)):
        if launch_job is None or public_run is None:
            raise H3Error("Background job runner is unavailable.")
        if not supports_local_gpu("kandinsky_imagesr_flash"):
            raise H3Error(f"Avatar upscaling requires Studio GPU. {CPU_ONLY_MESSAGE}")
        gen_services = _gpu_image_services()
        if gen_services is None and not (not comfy_enabled() and supports_local_gpu("kandinsky_imagesr_flash")):
            raise H3Error("Local GPU image upscaling services are unavailable in this runtime.")
        owner = owner_of(request)
        session = session_of(request)
        raw_model = str(body.get("upscale_model") or body.get("model") or "").strip()
        if raw_model and raw_model not in creator.AVATAR_UPSCALE_MODELS:
            raise H3Error(f"Unknown avatar upscale model: {raw_model}")
        upscale_model = creator.normalize_avatar_upscale_model(raw_model)
        creativity = int(body.get("creativity") if body.get("creativity") is not None else 4)
        seed = int(body.get("seed") if body.get("seed") is not None else -1)
        force_offload = bool(body.get("force_offload", False))
        pid = str(body.get("project_id") or "").strip()
        proj = load_project(pid) if (pid and load_project is not None) else None
        rt = services.runtime()
        av_store = avatar_store()
        host = av_store.get_custom_avatar(avatar_id)
        if host is None:
            raise HTTPException(status_code=404, detail=f"Custom virtual host '{avatar_id}' not found.")

        def _work(active_run: PageRun) -> Iterator[str]:
            def _report(msg: str) -> None:
                import re

                pct = 20
                low = msg.lower()
                if "downloading" in low:
                    pct = 15
                elif "preparing" in low or "unloading" in low:
                    pct = 25
                elif "upscaling" in low:
                    match = re.search(r"\b(\d+)/(\d+)\b", msg)
                    if match:
                        cur, tot = int(match.group(1)), max(1, int(match.group(2)))
                        pct = min(78, 30 + int(round(((cur - 0.5) / tot) * 48)))
                    else:
                        pct = 55
                elif "aligning" in low:
                    pct = 82
                elif "re-slicing" in low or "rebundling" in low:
                    pct = 92
                if set_run_progress:
                    set_run_progress(active_run.id, stage=msg, percent=pct)

            yield f"Upscaling '{host['name']}' source layers with {upscale_model}…"
            updated, up_info = creator.upscale_avatar_sources_and_rebundle(
                avatar_store=av_store,
                avatar_id=avatar_id,
                upscale_model=upscale_model,
                creativity=creativity,
                seed=seed,
                force_offload=force_offload,
                services=gen_services,
                runtime=rt,
                project=proj,
                report=_report,
            )
            layers_info = _attach_layer_urls(creator.list_avatar_source_layers(av_store, updated["id"]))
            if set_run_progress:
                set_run_progress(active_run.id, stage="Avatar upscaled & rebundled", percent=100)
            fw, fh = up_info["from"]
            tw, th = up_info["to"]
            cnt = up_info["count"]
            status_msg = (
                f"Upscaled {cnt} layers ({fw}×{fh} → {tw}×{th}) with {upscale_model} & rebundled '{updated['name']}'!"
            )
            active_run.result = {
                "avatar": updated,
                "avatars": av_store.list_presets(),
                "layers": layers_info,
                "upscale": up_info,
                "status": status_msg,
            }
            yield status_msg

        run = launch_job(
            owner=owner,
            session=session,
            project_id=pid or "avatar_creator",
            kind="avatar_upscale",
            family="upscale",
            values=[],
            status=f"Upscaling '{host['name']}' with {upscale_model}…",
            work_gen=_work,
            conflict_key=f"avatar:{avatar_id}",
        )
        return {"run": public_run(run, pid or "avatar_creator")}

    @app.post(f"{api}/avatars/upload", include_in_schema=False)
    @guarded
    async def upload_avatar_route(
        request: Request,
        file: UploadFile = File(...),
        name: str = Form(""),
        project_id: str = Form(""),
        role: str = Form(""),
    ):
        raw = await file.read(hosts.MAX_CUSTOM_PUPPET_BYTES + 1)
        if len(raw) > hosts.MAX_CUSTOM_PUPPET_BYTES:
            raise H3Error("Avatar package exceeds the 48 MB size limit.")
        store = avatar_store()
        entry = store.import_custom_bcpuppet(
            file.filename or "custom.bcpuppet",
            raw,
            display_name=name,
        )
        out: dict[str, Any] = {
            "avatar": entry,
            "avatars": store.list_presets(),
            "status": f"Imported virtual host '{entry['name']}'.",
        }
        pid = str(project_id or "").strip()
        target_role = str(role or "").strip()
        if pid and target_role and assign is not None:
            out.update(assign(owner_of(request), pid, target_role, entry["id"]))
        return out

    @app.patch(f"{api}/avatars/{{avatar_id}}", include_in_schema=False)
    @guarded
    def rename_avatar_route(avatar_id: str, body: dict = Body(...)):
        store = avatar_store()
        new_name = str(body.get("name") or "").strip()
        has_voice = "default_voice_key" in body or "voice_key" in body
        has_source_prompt = "source_prompt" in body
        entry = None
        if new_name:
            entry = store.rename_custom_avatar(avatar_id, new_name)
        if has_voice:
            from h3_app.audio import library as voice_library

            voice_key = str(body.get("default_voice_key") if "default_voice_key" in body else body.get("voice_key") or "").strip()
            rt = _runtime()
            if voice_key and rt is not None:
                voice_library.load_voice(voice_key, rt)
            entry = store.set_default_voice(avatar_id, voice_key)
        if has_source_prompt:
            entry = store.set_creation_source(avatar_id, prompt=str(body.get("source_prompt") or ""))
        if entry is None:
            entry = store.rename_custom_avatar(avatar_id, new_name)
        return {
            "avatar": entry,
            "avatars": store.list_presets(),
            "status": f"Updated virtual host '{entry['name']}'.",
        }

    @app.delete(f"{api}/avatars/{{avatar_id}}/sources", include_in_schema=False)
    @guarded
    def clean_avatar_sources_route(avatar_id: str):
        store = avatar_store()
        draft_id = creator.clean_avatar_sources(store, avatar_id)
        return {"avatars": store.list_presets(), "removed_draft_id": draft_id}

    @app.delete(f"{api}/avatars/{{avatar_id}}", include_in_schema=False)
    @guarded
    def delete_avatar_route(avatar_id: str):
        store = avatar_store()
        removed = store.delete_custom_avatar(avatar_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Custom avatar not found")
        return {
            "avatars": store.list_presets(),
            "status": f"Deleted custom avatar '{avatar_id}'.",
        }
