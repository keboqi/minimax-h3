"""Track 4 Background Music routes for Podcast Studio (4 models, user upload, shared library)."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, Request, UploadFile

from h3_app import stable_audio
from h3_app.audio import background_music as bgm_store
from h3_app.audio import music as audio_music
from h3_app.audio import preset_files
from h3_app.errors import H3Error
from h3_app.generation import ace_music_flash as ace_music_flash_generation
from h3_app.generation.requests import AceMusicFlashRequest
from h3_app.llm.gemini import owner_context
from h3_app.podcast import haru_serving, music as podcast_music, post
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

from ..job_bindings import owned_generation
from ..page_routes import PageRun, file_version, found, owner_of, run_job, session_of
from ..page_runs import guarded

MAX_MUSIC_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB cap for music track uploads


def _extract_update_value(item: Any) -> Any:
    if isinstance(item, dict) and "__type__" in item:
        return item.get("value")
    return item


def _write_upload_temp(upload: UploadFile, target: Path) -> None:
    written = 0
    with target.open("wb") as out:
        while chunk := upload.file.read(1024 * 256):
            written += len(chunk)
            if written > MAX_MUSIC_UPLOAD_BYTES:
                raise H3Error("Background music upload exceeds the 100 MB limit.")
            out.write(chunk)
    if written == 0:
        raise H3Error("Uploaded audio file is empty.")


def music_models_catalog(
    *,
    gpu: bool,
    music_handlers: Any,
    yue2_handlers: Any,
    ace_music_flash_handlers: Any = None,
    generation_services: Any = None,
) -> list[dict[str, Any]]:
    """Return the 4 background music generation models with current Studio availability."""
    rows: list[dict[str, Any]] = []
    for spec in audio_music.BACKGROUND_MUSIC_MODELS:
        mid = spec["id"]
        if mid == audio_music.MUSIC_MODEL_MUSIC3:
            avail = bool(gpu and music_handlers is not None)
        elif mid == audio_music.MUSIC_MODEL_YUE2:
            avail = bool(gpu and yue2_handlers is not None)
        elif mid == audio_music.MUSIC_MODEL_ACE_MUSIC_FLASH:
            avail = bool(gpu and (ace_music_flash_handlers is not None or generation_services is not None))
        else:
            avail = bool(gpu)
        rows.append({**spec, "available": avail})
    return rows


def install_music_routes(
    app: FastAPI,
    *,
    api: str,
    services: Any,
    store: Callable[[], Any],
    runs: Any,
    project_payload: Callable[[str, str], dict[str, Any]],
    set_run_progress: Callable[..., None],
    public_run: Callable[[PageRun, str], dict[str, Any]],
    writer_kwargs: Callable[[dict[str, Any]], dict[str, Any]],
    serve_audio: Callable[..., Any],
    prewarm_mix_mp3s: Callable[[Path], None],
    persist_volume: Callable[[], None] = lambda: None,
) -> None:
    """Mount Track 4 Background Music and Shared Music Library routes under `/podcast/api`."""

    def _library_payload() -> list[dict[str, Any]]:
        rt = services.runtime()
        return [bgm_store.serialize_background_music(p) for p in bgm_store.list_background_music(rt)]

    def _maybe_rebuild_mix(proj: dict[str, Any], pdir: Path) -> bool:
        export_dir = pdir / "export"
        if not ((export_dir / "track_1_host_a.wav").is_file() and (export_dir / "track_2_host_b.wav").is_file()):
            return False
        scenes = proj.get("scenes") or []
        if not scenes:
            return False
        try:
            post.build_episode_stems_and_master(proj, pdir)
            prewarm_mix_mp3s(pdir)
            return True
        except H3Error:
            return False

    def _ace_music_flash_available() -> bool:
        return bool(
            getattr(services, "ace_music_flash_handlers", None) is not None
            or getattr(services, "generation_services", None) is not None
        )

    def _require_model(model_id: str) -> None:
        if is_cpu_only():
            raise H3Error(f"Background music generation requires Studio (GPU). {CPU_ONLY_MESSAGE}")
        if model_id == audio_music.MUSIC_MODEL_MUSIC3 and services.music_handlers is None:
            raise H3Error("MiniMax Music 3 is unavailable here.")
        if model_id == audio_music.MUSIC_MODEL_YUE2 and services.yue2_handlers is None:
            raise H3Error("YuE2 is unavailable here.")
        if model_id == audio_music.MUSIC_MODEL_ACE_MUSIC_FLASH and not _ace_music_flash_available():
            raise H3Error("ACE Music V1 Flash is unavailable here.")

    # --- Shared Background Music Library CRUD (shared with Soundstage) ---

    @app.get(f"{api}/music-library", include_in_schema=False)
    @guarded
    def list_music_library_route(request: Request):
        owner_of(request)
        return {"music_library": _library_payload()}

    @app.get(f"{api}/music-library/audio", include_in_schema=False)
    @guarded
    def stream_music_library_audio(name: str, request: Request, format: str = "mp3"):
        owner_of(request)
        with found():
            preset = bgm_store.load_background_music(name, services.runtime())
            return serve_audio(
                preset.audio,
                request=request,
                fmt=format,
                cache_dir=preset.audio.parent / post.MP3_CACHE_DIR,
                bitrate=post.MP3_STEREO_BITRATE,
                version=file_version(preset.audio),
            )

    @app.post(f"{api}/music-library/upload", include_in_schema=False)
    @guarded
    async def upload_music_library_route(
        request: Request,
        name: str = Form(""),
        description: str = Form(""),
        file: UploadFile = File(...),
    ):
        owner_of(request)
        suffix = Path(file.filename or "music.wav").suffix.lower() or ".wav"
        if suffix not in preset_files.AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus, or WebM audio track.")
        preset_name = (name or "").strip() or Path(file.filename or "Background Music").stem
        with tempfile.TemporaryDirectory(prefix="podcast-bgm-lib-") as tmp:
            raw_path = Path(tmp) / f"upload{suffix}"
            _write_upload_temp(file, raw_path)
            saved = bgm_store.save_background_music(
                preset_name,
                raw_path,
                services.runtime(),
                description=description,
                model="upload",
                source="uploaded",
            )
        return {
            "saved": bgm_store.serialize_background_music(saved),
            "music_library": _library_payload(),
            "status": f'Saved "{saved.name}" to shared background music library.',
        }

    @app.post(f"{api}/music-library/update", include_in_schema=False)
    @guarded
    def update_music_library_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        old_name = str(body.get("old_name") or body.get("key") or "").strip()
        new_name = str(body.get("name") or old_name).strip()
        description = str(body.get("description") or "")
        updated = bgm_store.update_background_music(old_name, new_name, description, services.runtime())
        return {
            "saved": bgm_store.serialize_background_music(updated),
            "music_library": _library_payload(),
            "status": f'Updated saved music "{updated.name}".',
        }

    @app.post(f"{api}/music-library/delete", include_in_schema=False)
    @guarded
    def delete_music_library_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "").strip()
        bgm_store.delete_background_music(name, services.runtime())
        return {
            "deleted": name,
            "music_library": _library_payload(),
            "status": f'Deleted saved background music "{name}".',
        }

    # --- Project Track 4 Music: Generate (4 models), Upload, Apply from Library, Save to Library, Remove ---

    @app.post(f"{api}/project/music/generate", include_in_schema=False)
    @guarded
    def generate_project_music_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj_snap = st.load(id)
        model_id = audio_music.normalize_music_model(
            body.get("model") or (proj_snap.get("music_bus") or {}).get("model")
        )
        _require_model(model_id)

        duration_s = audio_music.clamp_music_duration(
            model_id,
            body.get("duration_s")
            if body.get("duration_s") is not None
            else (proj_snap.get("music_bus") or {}).get("duration_s"),
        )
        direct_prompt = str(body.get("direct_prompt") or "").strip()
        extra_notes = str(body.get("notes") or body.get("prompt_notes") or "").strip()
        save_to_library = bool(body.get("save_to_library", False))
        save_name = str(body.get("save_name") or "").strip()
        if not direct_prompt:
            # Validate episode content upfront before launching the background thread.
            podcast_music.extract_podcast_music_content(proj_snap)

        w = writer_kwargs(body)
        model_label = podcast_music.music_model_label(model_id)
        family = (
            "music"
            if model_id == audio_music.MUSIC_MODEL_MUSIC3
            else (
                "yue2"
                if model_id == audio_music.MUSIC_MODEL_YUE2
                else (
                    "ace_music_flash"
                    if model_id == audio_music.MUSIC_MODEL_ACE_MUSIC_FLASH
                    else "podcast_music"
                )
            )
        )

        run = PageRun(
            owner=owner,
            storyboard_id=id,
            kind="music",
            status=f"Preparing {model_label} background music…",
        )
        set_run_progress(run.id, stage=f"Background Music · {model_label}", percent=5, active_scenes=[])

        def _work(active_run: PageRun) -> None:
            with owner_context(owner):
                cur = st.load(id)
                pdir = st.project_dir(id)
                rt = services.runtime()

                set_run_progress(active_run.id, stage="Writing music brief", percent=15)
                active_run.status = f"Writing {model_label} brief from episode content…"
                title, content = (
                    (str(cur.get("title") or ""), "")
                    if direct_prompt
                    else podcast_music.extract_podcast_music_content(cur)
                )
                prompt_text, lyrics_text = audio_music.write_background_music_brief(
                    model_id,
                    title=title,
                    content=content,
                    kind="podcast",
                    duration=duration_s,
                    extra_notes=extra_notes,
                    direct_prompt=direct_prompt,
                    writer_model=w["gemini_model"],
                    gemini_api_key=w["gemini_api_key"],
                    backend=w["writer_backend"],
                    openai_api_key=w["openai_api_key"],
                    openai_model=w["openai_model"],
                    openai_base_url=w["openai_base_url"] or None,
                    write_music3=(
                        getattr(services.music_handlers, "enhance_music3_prompt", None)
                        if services.music_handlers is not None
                        else None
                    ),
                    write_yue2=(
                        getattr(services.yue2_handlers, "enhance_yue2_prompt", None)
                        if services.yue2_handlers is not None
                        else None
                    ),
                    write_ace_music_flash=(
                        getattr(services.ace_music_flash_handlers, "enhance_ace_music_flash_prompt", None)
                        if getattr(services, "ace_music_flash_handlers", None) is not None
                        else None
                    ),
                    runtime=rt,
                )

                if active_run.stop_requested:
                    active_run.status = "Interrupted."
                    return

                # Single-GPU VRAM lifecycle: evict Haru before running any music generation model.
                set_run_progress(active_run.id, stage=f"Generating ({model_label})", percent=30)
                active_run.status = f"Evicting Haru & launching {model_label}…"
                haru_serving.evict_haru_server(
                    config=haru_serving.HaruServerConfig.from_project(cur),
                    report=lambda m: setattr(active_run, "status", m),
                )

                out_path: Path | None = None
                if model_id == audio_music.MUSIC_MODEL_MUSIC3:
                    gen_cb = owned_generation(services.music_handlers.generate_music3, "music")
                    vals = audio_music.music3_job_values(prompt_text, duration=duration_s, lyrics=lyrics_text)
                    for update in run_job(active_run, owner, session, "music", vals, gen_cb, output_indices=(0,)):
                        status_val = _extract_update_value(update[1]) if len(update) > 1 else None
                        if isinstance(status_val, str) and status_val:
                            active_run.status = status_val.splitlines()[0]
                            if status_val.startswith("Error:"):
                                raise H3Error(active_run.status.removeprefix("Error:").strip())
                        out_val = _extract_update_value(update[0]) if update else None
                        if isinstance(out_val, (str, Path)) and out_val:
                            out_path = Path(out_val)
                elif model_id == audio_music.MUSIC_MODEL_YUE2:
                    gen_cb = owned_generation(services.yue2_handlers.generate_yue2, "yue2")
                    vals = audio_music.yue2_job_values(prompt_text, duration=duration_s, lyrics=lyrics_text)
                    for update in run_job(active_run, owner, session, "yue2", vals, gen_cb, output_indices=(0,)):
                        status_val = _extract_update_value(update[1]) if len(update) > 1 else None
                        if isinstance(status_val, str) and status_val:
                            active_run.status = status_val.splitlines()[0]
                            if status_val.startswith("Error:"):
                                raise H3Error(active_run.status.removeprefix("Error:").strip())
                        out_val = _extract_update_value(update[0]) if update else None
                        if isinstance(out_val, (str, Path)) and out_val:
                            out_path = Path(out_val)
                elif model_id == audio_music.MUSIC_MODEL_ACE_MUSIC_FLASH:
                    ace_handlers = getattr(services, "ace_music_flash_handlers", None)
                    if ace_handlers is not None:
                        gen_cb = owned_generation(ace_handlers.generate_ace_music_flash, "ace_music_flash")
                    else:
                        def _generate_ace_music_flash(*values):
                            request = AceMusicFlashRequest(*values)
                            yield from ace_music_flash_generation.generate_ace_music_flash(
                                request, services.generation_services(), rt,
                            )

                        gen_cb = owned_generation(
                            _generate_ace_music_flash,
                            "ace_music_flash",
                            input_names=tuple(AceMusicFlashRequest.__dataclass_fields__),
                        )
                    vals = audio_music.ace_music_flash_job_values(
                        prompt_text, duration=duration_s, lyrics=lyrics_text
                    )
                    for update in run_job(
                        active_run, owner, session, "ace_music_flash", vals, gen_cb, output_indices=(0,)
                    ):
                        status_val = _extract_update_value(update[1]) if len(update) > 1 else None
                        if isinstance(status_val, str) and status_val:
                            active_run.status = status_val.splitlines()[0]
                            if status_val.startswith("Error:"):
                                raise H3Error(active_run.status.removeprefix("Error:").strip())
                        out_val = _extract_update_value(update[0]) if update else None
                        if isinstance(out_val, (str, Path)) and out_val:
                            out_path = Path(out_val)
                else:
                    def _run_stable_audio(*_args):
                        nonlocal out_path
                        yield f"Synthesizing {duration_s}s instrumental bed with Stable Audio 3 Medium…"
                        out_path = stable_audio.generate_sound_reference(
                            prompt_text,
                            duration_s,
                            rt,
                            free_gpu=services.free_gpu,
                            hf_token=services.hf_token(),
                        )
                        yield "Stable Audio 3 Medium track ready."

                    for msg in run_job(active_run, owner, session, "podcast_music", [id, model_id], _run_stable_audio):
                        active_run.status = str(msg)

                if active_run.stop_requested:
                    active_run.status = "Interrupted."
                    return
                if out_path is None or not out_path.is_file():
                    raise H3Error(f"{model_label} returned no audio.")

                set_run_progress(active_run.id, stage="Attaching Track 4", percent=85)
                active_run.status = "Attaching background music to Track 4…"
                prev_rel = str((cur.get("music_bus") or {}).get("file") or "")
                rel_music = podcast_music.attach_music_file_to_project(pdir, out_path, previous_rel=prev_rel)
                attached_abs = pdir / rel_music

                saved_preset_name = ""
                if save_to_library:
                    lib_name = podcast_music.default_saved_music_name(cur, explicit_name=save_name)
                    preset = bgm_store.save_background_music(
                        lib_name,
                        attached_abs,
                        rt,
                        description=prompt_text,
                        model=model_id,
                        duration=duration_s,
                        source="generated",
                    )
                    saved_preset_name = preset.name

                display_name = saved_preset_name or save_name or f"{cur.get('title') or 'Podcast'} ({model_label})"

                def _apply_music(latest: dict[str, Any]) -> None:
                    bus = latest.setdefault("music_bus", {})
                    bus["enabled"] = True
                    bus["file"] = rel_music
                    bus["name"] = display_name[:120]
                    bus["preset_name"] = saved_preset_name
                    bus["model"] = model_id
                    bus["prompt"] = prompt_text[:2000]
                    bus["duration_s"] = duration_s

                updated_proj = st.edit(id, _apply_music)
                rebuilt = _maybe_rebuild_mix(updated_proj, pdir)
                persist_volume()
                set_run_progress(active_run.id, stage="Track 4 ready", percent=100)
                saved_note = f' Saved to shared library as "{saved_preset_name}".' if saved_preset_name else ""
                mix_note = " 4-bus mix updated." if rebuilt else ""
                active_run.message = f"Generated Track 4 background music with {model_label}.{saved_note}{mix_note}"
                active_run.status = "Done."
                active_run.revision += 1

        runs.start(run, _work)
        return {"run": public_run(run, id)}

    @app.post(f"{api}/project/music/upload", include_in_schema=False)
    @guarded
    async def upload_project_music_route(
        request: Request,
        id: str = Form(...),
        name: str = Form(""),
        description: str = Form(""),
        save_to_library: bool = Form(True),
        file: UploadFile = File(...),
    ):
        owner = owner_of(request)
        suffix = Path(file.filename or "music.wav").suffix.lower() or ".wav"
        if suffix not in preset_files.AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus, or WebM audio track.")
        st = store()
        cur = st.load(id)
        pdir = st.project_dir(id)
        rt = services.runtime()
        stem = Path(file.filename or "Uploaded Music").stem
        display_name = (name or "").strip() or stem

        with tempfile.TemporaryDirectory(prefix="podcast-bgm-up-") as tmp:
            raw_path = Path(tmp) / f"upload{suffix}"
            _write_upload_temp(file, raw_path)
            prev_rel = str((cur.get("music_bus") or {}).get("file") or "")
            rel_music = podcast_music.attach_music_file_to_project(pdir, raw_path, previous_rel=prev_rel)
            saved_preset_name = ""
            if save_to_library:
                lib_name = podcast_music.default_saved_music_name(cur, explicit_name=display_name, fallback_stem=stem)
                preset = bgm_store.save_background_music(
                    lib_name,
                    pdir / rel_music,
                    rt,
                    description=description,
                    model="upload",
                    source="uploaded",
                )
                saved_preset_name = preset.name

        def _apply(latest: dict[str, Any]) -> None:
            bus = latest.setdefault("music_bus", {})
            bus["enabled"] = True
            bus["file"] = rel_music
            bus["name"] = (saved_preset_name or display_name)[:120]
            bus["preset_name"] = saved_preset_name
            bus["model"] = "upload"
            if description.strip():
                bus["prompt"] = description.strip()[:2000]

        updated = st.edit(id, _apply)
        rebuilt = _maybe_rebuild_mix(updated, pdir)
        persist_volume()
        saved_note = f' & saved to shared library as "{saved_preset_name}"' if saved_preset_name else ""
        mix_note = " 4-bus mix updated." if rebuilt else ""
        return {
            **project_payload(owner, id),
            "music_library": _library_payload(),
            "status": f'Uploaded "{display_name}" to Track 4{saved_note}.{mix_note}',
        }

    @app.post(f"{api}/project/music/apply", include_in_schema=False)
    @guarded
    def apply_project_music_route(id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        preset_name = str(body.get("preset_name") or body.get("name") or "").strip()
        rt = services.runtime()
        preset = bgm_store.load_background_music(preset_name, rt)
        st = store()
        cur = st.load(id)
        pdir = st.project_dir(id)
        prev_rel = str((cur.get("music_bus") or {}).get("file") or "")
        rel_music = podcast_music.attach_music_file_to_project(pdir, preset.audio, previous_rel=prev_rel)

        def _apply(latest: dict[str, Any]) -> None:
            bus = latest.setdefault("music_bus", {})
            bus["enabled"] = True
            bus["file"] = rel_music
            bus["name"] = preset.name[:120]
            bus["preset_name"] = preset.name
            bus["model"] = preset.model or "upload"
            bus["prompt"] = preset.description[:2000]

        updated = st.edit(id, _apply)
        rebuilt = _maybe_rebuild_mix(updated, pdir)
        persist_volume()
        mix_note = " 4-bus mix updated." if rebuilt else ""
        return {
            **project_payload(owner, id),
            "music_library": _library_payload(),
            "status": f'Applied saved background music "{preset.name}" to Track 4.{mix_note}',
        }

    @app.post(f"{api}/project/music/save-preset", include_in_schema=False)
    @guarded
    def save_project_music_preset_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()
        cur = st.load(id)
        pdir = st.project_dir(id)
        music_file = podcast_music.resolve_project_music_file(pdir, cur)
        if music_file is None:
            raise H3Error("Generate or upload a Track 4 background music clip before saving it to the library.")
        bus = cur.get("music_bus") or {}
        name = podcast_music.default_saved_music_name(
            cur,
            explicit_name=str(body.get("name") or bus.get("preset_name") or bus.get("name") or ""),
        )
        description = str(body.get("description") if "description" in body else bus.get("prompt") or "")
        model = str(bus.get("model") or "upload")
        source = "uploaded" if model == "upload" else "generated"
        preset = bgm_store.save_background_music(
            name,
            music_file,
            services.runtime(),
            description=description,
            model=model,
            source=source,
        )

        def _link(latest: dict[str, Any]) -> None:
            latest.setdefault("music_bus", {})["preset_name"] = preset.name
            latest["music_bus"]["name"] = preset.name
            if description.strip():
                latest["music_bus"]["prompt"] = description.strip()[:2000]

        st.edit(id, _link)
        return {
            **project_payload(owner, id),
            "saved": bgm_store.serialize_background_music(preset),
            "music_library": _library_payload(),
            "status": f'Saved "{preset.name}" to shared background music library.',
        }

    @app.delete(f"{api}/project/music", include_in_schema=False)
    @guarded
    def delete_project_music_route(id: str, request: Request):
        owner = owner_of(request)
        st = store()
        cur = st.load(id)
        pdir = st.project_dir(id)
        old_file = podcast_music.resolve_project_music_file(pdir, cur)
        if old_file is not None:
            old_file.unlink(missing_ok=True)
        (pdir / "export" / "track_4_music.wav").unlink(missing_ok=True)

        def _clear(latest: dict[str, Any]) -> None:
            bus = latest.setdefault("music_bus", {})
            bus["enabled"] = False
            bus["file"] = ""
            bus["name"] = ""
            bus["preset_name"] = ""

        updated = st.edit(id, _clear)
        _maybe_rebuild_mix(updated, pdir)
        persist_volume()
        return {
            **project_payload(owner, id),
            "status": "Removed background music from Track 4.",
        }
