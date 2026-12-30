"""FastAPI HTTP & WebSocket routes for Live Interactive 2D Virtual Hosts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect

from h3_app.audio import speakers as shared_speakers
from h3_app.errors import H3Error
from h3_app.llm.config import is_global_backend, load_llm_settings
from h3_app.llm.gemini import owner_context
from h3_app.podcast import amphion_serving, fish_realtime_serving, gemini_live_serving, haru_serving, minicpm_serving
from h3_app.podcast import schema as podcast_schema
from h3_app.podcast import speakers as podcast_speakers
from h3_app.virtual_hosts import live as vh_live
from h3_app.virtual_hosts import personas as vh_personas
from h3_app.virtual_hosts import source_personas as vh_sources
from h3_app.virtual_hosts import store as vh_store
from h3_gpu import gpu_profile, haru_context_options, is_cpu_only

from ..page_fields import global_llm_summary
from ..page_routes import PageRun, file_response, file_version, owner_of, session_of
from ..page_runs import guarded

MAX_VOICE_UPLOAD_BYTES = 50 * 1024 * 1024


class VirtualHostLiveManager:
    """Tracks the active Virtual Host live runner so only one realtime session claims server slots at a time."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_runner: vh_live.VirtualHostLiveRunner | None = None

    def register(self, runner: vh_live.VirtualHostLiveRunner) -> None:
        with self._lock:
            if self._active_runner is not None and self._active_runner is not runner:
                self._active_runner.stop()
            self._active_runner = runner

    def unregister(self, runner: vh_live.VirtualHostLiveRunner) -> None:
        with self._lock:
            if self._active_runner is runner:
                self._active_runner = None

    def stop_active(self) -> None:
        with self._lock:
            if self._active_runner is not None:
                self._active_runner.stop()


def _writer_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    w = body.get("writer") if isinstance(body.get("writer"), dict) else {}
    raw_backend = w.get("backend") or w.get("prompt_writer_backend")
    cfg = load_llm_settings()
    if is_global_backend(raw_backend):
        return {
            "writer_backend": cfg.backend_name,
            "gemini_model": cfg.gemini_model,
            "gemini_api_key": "",
            "openai_model": cfg.openai_model,
            "openai_api_key": "",
            "openai_base_url": cfg.openai_base_url or "",
        }
    return {
        "writer_backend": str(raw_backend),
        "gemini_model": str(w.get("gemini_model") or w.get("model") or cfg.gemini_model),
        "gemini_api_key": str(w.get("gemini_key") or w.get("gemini_api_key") or ""),
        "openai_model": str(w.get("openai_model") or cfg.openai_model),
        "openai_api_key": str(w.get("openai_key") or w.get("openai_api_key") or ""),
        "openai_base_url": str(w.get("openai_url") or w.get("openai_base_url") or ""),
    }


def _models_by_backend() -> dict[str, list[dict[str, str]]]:
    return {
        "haru_vllm": [
            {"id": "higurashi-ai/Haru-122B-A10B-Preview-NVFP4", "label": "Haru-122B NVFP4 (1 Blackwell 96 GB GPU)"},
            {"id": "higurashi-ai/Haru-4B", "label": "Haru-4B (1 GPU · ~10 GiB · Fast)"},
            {"id": "higurashi-ai/Haru-122B-A10B-Preview", "label": "Haru-122B BF16 (Multi-GPU)"},
        ],
        "haru_llama": [
            {"id": podcast_schema.default_model_for_backend("haru_llama"), "label": "Haru-122B GGUF CPU-Split (~18 GiB)"},
        ],
        "amphion_live": list(amphion_serving.AMPHION_MODEL_PRESETS),
        "fish_realtime1_mini": list(fish_realtime_serving.FISH_REALTIME_MODEL_PRESETS),
        "minicpm_o": list(minicpm_serving.MINICPM_MODEL_PRESETS),
        "gemini_live": list(gemini_live_serving.GEMINI_LIVE_MODEL_PRESETS),
        "gemini_live_duplex": list(gemini_live_serving.GEMINI_LIVE_DUPLEX_MODEL_PRESETS),
    }


def _persona_prompt_options(
    body: dict[str, Any],
    avatar_store: Callable[[], vh_store.VirtualHostStore],
) -> dict[str, Any]:
    avatar_id = str(body.get("avatar_id") or "").strip()
    avatar_name = str(body.get("avatar_name") or "").strip()
    avatar_look = str(body.get("avatar_look") or "").strip()
    if avatar_id and (not avatar_name or not avatar_look):
        try:
            for item in avatar_store().list_presets():
                if item.get("id") == avatar_id:
                    avatar_name = avatar_name or str(item.get("name") or "")
                    avatar_look = avatar_look or str(item.get("look") or "")
                    break
        except Exception:
            pass
    return {
        "idea": str(body.get("idea") or body.get("prompt") or body.get("concept") or ""),
        "tone_hint": str(body.get("tone_hint") or body.get("tone") or ""),
        "context_hint": str(body.get("context_hint") or body.get("context") or ""),
        "language": str(body.get("language") or "auto"),
        "avatar_name": avatar_name,
        "avatar_look": avatar_look,
    }


def install_virtual_host_live_routes(
    app: FastAPI,
    *,
    api: str,
    services: Any,
    avatar_store: Callable[[], vh_store.VirtualHostStore],
    launch_job: Callable[..., PageRun],
    public_run: Callable[[PageRun, str], dict[str, Any]],
) -> VirtualHostLiveManager:
    """Register Virtual Host Live Talk config, voices, persona CRUD/LLM generator, prepare/evict, and WS routes."""
    live_manager = VirtualHostLiveManager()

    def persona_store() -> vh_personas.VirtualHostPersonaStore:
        return vh_personas.VirtualHostPersonaStore.for_runtime(services.runtime())

    @app.get(f"{api}/virtual-hosts/live/config", include_in_schema=False)
    @guarded
    def vh_live_config_route(
        request: Request,
        backend: str = "",
        model_path: str = "",
        endpoint_url: str = "",
        port: int | None = None,
        max_model_len: int | None = None,
    ):
        owner = owner_of(request)
        rt = services.runtime()
        probe_serving: dict[str, Any] = {}
        if backend:
            probe_serving["backend"] = backend
        if model_path:
            probe_serving["model_path"] = model_path
        if endpoint_url:
            probe_serving["endpoint_url"] = endpoint_url
        if port is not None:
            probe_serving["port"] = int(port)
        if max_model_len is not None:
            probe_serving["max_model_len"] = int(max_model_len)
        vram = haru_serving.vram_lifecycle_status({"serving": probe_serving} if probe_serving else None)
        gpu_total_gib = vram.get("total_gib")
        return {
            "gpu": not is_cpu_only(),
            "gpu_profile": gpu_profile(),
            "backends": list(vh_live.VIRTUAL_HOST_LIVE_BACKENDS),
            "models_by_backend": _models_by_backend(),
            "haru_max_context_tokens": haru_serving.current_gpu_max_context_tokens(gpu_total_gib=gpu_total_gib),
            "haru_context_options": haru_context_options(gpu_total_gib=gpu_total_gib, include_locked=True),
            "fish_realtime_max_context_tokens": fish_realtime_serving.fish_gpu_peak_context_tokens(
                gpu_total_gib,
                gpu_count=max(1, len(fish_realtime_serving.detect_gpu_topology())),
            ),
            "fish_realtime_context_options": list(fish_realtime_serving.FISH_REALTIME_CONTEXT_OPTIONS),
            "minicpm_max_context_tokens": minicpm_serving.minicpm_gpu_peak_context_tokens(gpu_total_gib),
            "minicpm_context_options": list(minicpm_serving.MINICPM_CONTEXT_OPTIONS),
            "languages": [{"code": c, "label": label} for c, label in podcast_schema.PODCAST_LANGUAGES],
            "speakers": podcast_speakers.list_shared_presets(rt),
            "gemini_live_voices": list(gemini_live_serving.GEMINI_LIVE_VOICES),
            "personas": persona_store().list_personas(),
            "vram": vram,
            "global_llm": global_llm_summary(owner),
        }

    # --- Voice Presets (Shared Speaker Library) ---

    @app.get(f"{api}/virtual-hosts/voices/audio", include_in_schema=False)
    @guarded
    def vh_voice_audio_route(key: str, request: Request):
        owner_of(request)
        preset = shared_speakers.load_speaker(key, services.runtime())
        return file_response(
            preset.audio,
            request=request,
            version=file_version(preset.audio),
            unversioned_cache="private, max-age=3600",
        )

    @app.post(f"{api}/virtual-hosts/voices/upload", include_in_schema=False)
    @guarded
    async def vh_voice_upload_route(
        request: Request,
        file: UploadFile = File(...),
        name: str = Form(""),
        transcript: str = Form(""),
        description: str = Form(""),
        group: str = Form("Podcast"),
    ):
        owner_of(request)
        raw = await file.read(MAX_VOICE_UPLOAD_BYTES + 1)
        if len(raw) > MAX_VOICE_UPLOAD_BYTES:
            raise H3Error("Voice reference clip exceeds the 50 MB limit.")
        if not raw:
            raise H3Error("Uploaded audio clip is empty.")
        suffix = Path(file.filename or "voice.wav").suffix.lower() or ".wav"
        voice_name = str(name or Path(file.filename or "Voice").stem).strip()[:64] or "Custom Voice"
        rt = services.runtime()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix="h3_vh_voice_", suffix=suffix, delete=False) as tf:
                tf.write(raw)
                tmp_path = Path(tf.name)
            preset, prepared = podcast_speakers.save_uploaded_preset(
                voice_name,
                tmp_path,
                rt,
                transcript=transcript,
                description=description,
                group=group or "Podcast",
            )
            return {
                "voice_key": preset.key,
                "name": preset.name,
                "duration_s": round(prepared.trimmed_seconds, 2),
                "speakers": podcast_speakers.list_shared_presets(rt),
                "status": f'Saved voice preset "{preset.name}" ({prepared.trimmed_seconds:.1f}s).',
            }
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    # --- Persona Presets CRUD + LLM Generator ---

    @app.get(f"{api}/virtual-hosts/personas", include_in_schema=False)
    @guarded
    def list_personas_route(request: Request):
        owner_of(request)
        return {"personas": persona_store().list_personas()}

    @app.post(f"{api}/virtual-hosts/personas", include_in_schema=False)
    @guarded
    def create_persona_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        st = persona_store()
        created = st.create(body)
        return {
            "persona": created,
            "personas": st.list_personas(),
            "status": f'Saved persona preset "{created["name"]}".',
        }

    @app.patch(f"{api}/virtual-hosts/personas/{{persona_id}}", include_in_schema=False)
    @guarded
    def update_persona_route(persona_id: str, request: Request, body: dict = Body(...)):
        owner_of(request)
        st = persona_store()
        updated = st.update(persona_id, body)
        return {
            "persona": updated,
            "personas": st.list_personas(),
            "status": f'Updated persona preset "{updated["name"]}".',
        }

    @app.delete(f"{api}/virtual-hosts/personas/{{persona_id}}", include_in_schema=False)
    @guarded
    def delete_persona_route(persona_id: str, request: Request):
        owner_of(request)
        st = persona_store()
        st.delete(persona_id)
        return {
            "deleted": persona_id,
            "personas": st.list_personas(),
            "status": "Deleted persona preset.",
        }

    @app.post(f"{api}/virtual-hosts/personas/reset", include_in_schema=False)
    @guarded
    def reset_personas_route(request: Request):
        owner_of(request)
        restored = persona_store().reset_defaults()
        return {
            "personas": restored,
            "status": "Restored built-in Virtual Host persona presets.",
        }

    @app.get(f"{api}/virtual-hosts/personas/sources", include_in_schema=False)
    @guarded
    def list_persona_sources_route(request: Request):
        owner = owner_of(request)
        return {"sources": vh_sources.list_persona_sources(services.runtime(), owner)}

    @app.post(f"{api}/virtual-hosts/personas/prompt", include_in_schema=False)
    @guarded
    def persona_prompt_route(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        opts = _persona_prompt_options(body, avatar_store)
        source = body.get("source") if isinstance(body.get("source"), dict) else None
        if source and source.get("source_type"):
            dossier = vh_sources.extract_source_character_dossier(
                source_type=str(source.get("source_type") or ""),
                project_id=str(source.get("project_id") or ""),
                character_id=str(source.get("character_id") or ""),
                runtime=services.runtime(),
                owner=owner,
            )
            prompt = vh_sources.build_source_persona_prompt(
                dossier,
                extra_idea=opts["idea"],
                tone_hint=opts["tone_hint"],
                context_hint=opts["context_hint"],
                language=opts["language"],
                avatar_name=opts["avatar_name"],
                avatar_look=opts["avatar_look"],
            )
            return {
                "prompt": prompt,
                "source_ref": {
                    "source_type": dossier["source_type"],
                    "project_id": dossier["project_id"],
                    "project_label": dossier["project_label"],
                    "character_id": dossier["character_id"],
                    "character_name": dossier["character_name"],
                },
                "voice_key": dossier.get("voice_key") or "",
                "avatar_id": dossier.get("avatar_id") or "",
            }
        prompt = vh_personas.build_persona_prompt(**opts)
        return {"prompt": prompt}

    @app.post(f"{api}/virtual-hosts/personas/parse", include_in_schema=False)
    @guarded
    def persona_parse_route(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        source = body.get("source") if isinstance(body.get("source"), dict) else None
        extra_voice = str(body.get("voice_key") or "")
        extra_avatar = str(body.get("avatar_id") or "")
        source_ref: dict[str, str] | None = None
        if source and source.get("source_type") and source.get("project_id") and source.get("character_id"):
            try:
                dossier = vh_sources.extract_source_character_dossier(
                    source_type=str(source.get("source_type") or ""),
                    project_id=str(source.get("project_id") or ""),
                    character_id=str(source.get("character_id") or ""),
                    runtime=services.runtime(),
                    owner=owner,
                )
                extra_voice = dossier.get("voice_key") or extra_voice
                extra_avatar = dossier.get("avatar_id") or extra_avatar
                source_ref = {
                    "source_type": dossier["source_type"],
                    "project_id": dossier["project_id"],
                    "project_label": dossier["project_label"],
                    "character_id": dossier["character_id"],
                    "character_name": dossier["character_name"],
                }
            except H3Error:
                pass
        parsed = vh_personas.parse_persona_reply(
            str(body.get("reply") or ""),
            fallback_language=str(body.get("language") or "auto"),
            default_avatar_id=extra_avatar,
            default_voice_id=extra_voice,
        )
        if source_ref is not None:
            parsed["source_ref"] = source_ref
        st = persona_store()
        created = st.create(parsed)
        return {
            "persona": created,
            "personas": st.list_personas(),
            "status": f'Parsed & saved persona preset "{created["name"]}".',
        }

    @app.post(f"{api}/virtual-hosts/personas/generate", include_in_schema=False)
    @guarded
    def persona_generate_route(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        opts = _persona_prompt_options(body, avatar_store)
        source = body.get("source") if isinstance(body.get("source"), dict) else None
        with owner_context(owner):
            if source and source.get("source_type"):
                generated = vh_sources.generate_source_persona_preset(
                    source_type=str(source.get("source_type") or ""),
                    project_id=str(source.get("project_id") or ""),
                    character_id=str(source.get("character_id") or ""),
                    runtime=services.runtime(),
                    owner=owner,
                    extra_idea=opts["idea"],
                    tone_hint=opts["tone_hint"],
                    context_hint=opts["context_hint"],
                    language=opts["language"],
                    avatar_name=opts["avatar_name"],
                    avatar_look=opts["avatar_look"],
                    default_avatar_id=str(body.get("avatar_id") or ""),
                    default_voice_id=str(body.get("voice_key") or ""),
                    **_writer_kwargs(body),
                )
            else:
                generated = vh_personas.generate_persona_preset(
                    **opts,
                    default_avatar_id=str(body.get("avatar_id") or ""),
                    default_voice_id=str(body.get("voice_key") or ""),
                    **_writer_kwargs(body),
                )
        st = persona_store()
        created = st.create(generated)
        return {
            "persona": created,
            "personas": st.list_personas(),
            "status": f'Generated & saved persona preset "{created["name"]}".',
        }

    # --- Realtime Backend Warmup & VRAM Eviction ---

    @app.post(f"{api}/virtual-hosts/live/prepare", include_in_schema=False)
    @guarded
    def vh_live_prepare_route(request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        serving = body.get("serving") if isinstance(body.get("serving"), dict) else {}
        voice_key = str(body.get("voice_key") or "").strip()
        cfg = vh_live.build_serving_config(serving)
        has_remote = bool(cfg.endpoint_url)
        is_cloud = vh_live.backend_is_cloud(cfg.backend)
        if is_cpu_only() and not has_remote and not is_cloud:
            raise H3Error(
                "Live Virtual Host conversation requires Studio (GPU), a cloud backend (Gemini Live), "
                "or a configured remote realtime server URL. "
                "You can still manage & generate Persona Presets here in Workshop."
            )
        rt = services.runtime()
        if voice_key and not is_cloud:
            podcast_speakers.resolve_preset_audio(voice_key, rt)
        elif not voice_key and vh_live.backend_requires_voice_preset(cfg.backend):
            raise H3Error(
                f"{vh_live.backend_display_name(cfg.backend)} requires a Voice Preset. "
                "Select a saved voice or upload a 3–30 s clip first."
            )

        with owner_context(owner):
            srv = haru_serving.shared_haru_server(rt, cfg)
            probe_proj = {"serving": serving}
            if srv.healthy(timeout=1.0) and not srv.sleeping:
                return {"ready": True, "vram": haru_serving.vram_lifecycle_status(probe_proj, fresh=True)}
            if is_cloud:
                srv.ensure_ready(None, report=lambda _m: None)
                return {"ready": True, "vram": haru_serving.vram_lifecycle_status(probe_proj, fresh=True)}

        engine_name = vh_live.backend_display_name(cfg.backend)

        def _do(active_run: PageRun):
            srv.ensure_ready(
                services.free_gpu,
                hf_token=services.hf_token(),
                report=lambda m: setattr(active_run, "status", m),
            )
            active_run.result = {
                "ready": True,
                "vram": haru_serving.vram_lifecycle_status(probe_proj, fresh=True),
            }
            active_run.status = f"{engine_name} is warm and ready for Virtual Host Live."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id="virtual_host_live",
            kind="vh_live_prepare",
            family="podcast_haru",
            values=[cfg.backend, cfg.model_path],
            status=f"Preparing {engine_name} for Virtual Host Live…",
            work_gen=_do,
        )
        return {"ready": False, "run": public_run(run, "virtual_host_live")}

    @app.post(f"{api}/virtual-hosts/live/evict", include_in_schema=False)
    @guarded
    def vh_live_evict_route(request: Request, body: dict = Body(default={})):
        owner_of(request)
        live_manager.stop_active()
        serving = body.get("serving") if isinstance(body.get("serving"), dict) else {}
        cfg = vh_live.build_serving_config(serving) if serving else None
        evicted = haru_serving.evict_haru_server(config=cfg, force=True)
        vram = haru_serving.vram_lifecycle_status({"serving": serving} if serving else None, fresh=True)
        return {
            "evicted": evicted,
            "vram": vram,
            "status": "Freed realtime backend VRAM." if evicted else "No active realtime backend needed eviction.",
        }

    # --- Full-Duplex Interactive Live WebSocket ---

    @app.websocket(f"{api}/virtual-hosts/live/ws")
    async def vh_live_ws_route(ws: WebSocket):
        try:
            owner = owner_of(ws)
        except Exception:
            await ws.close(code=1008, reason="Unauthorized")
            return
        await ws.accept()
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=256)
        runner: vh_live.VirtualHostLiveRunner | None = None
        worker_thread: threading.Thread | None = None

        def _push(ev: dict[str, Any] | None) -> None:
            def _put() -> None:
                if out_q.full():
                    if isinstance(ev, dict) and ev.get("type") == "frame":
                        return
                    try:
                        out_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    out_q.put_nowait(ev)
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_put)

        try:
            init_msg = await ws.receive_json()
            if init_msg.get("type") != "start":
                await ws.send_json({"type": "error", "error": "Expected initial 'start' message."})
                await ws.close(code=1003)
                return

            serving = init_msg.get("serving") if isinstance(init_msg.get("serving"), dict) else {}
            cfg = vh_live.build_serving_config(serving)
            if is_cpu_only() and not cfg.endpoint_url and not vh_live.backend_is_cloud(cfg.backend):
                await ws.send_json({
                    "type": "error",
                    "error": "Live Virtual Host conversation requires Studio (GPU), a cloud backend (Gemini Live), or a configured remote server URL.",
                })
                await ws.close(code=1008)
                return

            avatar_id = str(init_msg.get("avatar_id") or "").strip()
            host_meta: dict[str, Any] = {}
            if avatar_id:
                try:
                    for item in avatar_store().list_presets():
                        if item.get("id") == avatar_id:
                            host_meta = item
                            break
                except Exception:
                    pass

            persona_payload = init_msg.get("persona") if isinstance(init_msg.get("persona"), dict) else {}
            dir_data = {
                **persona_payload,
                "host_name": str(init_msg.get("host_name") or host_meta.get("name") or "Virtual Host"),
                "host_gender": str(init_msg.get("host_gender") or host_meta.get("gender") or ""),
                "host_look": str(init_msg.get("host_look") or host_meta.get("look") or ""),
                "user_name": str(init_msg.get("user_name") or "You"),
                "greet_on_start": bool(init_msg.get("greet_on_start", True)),
            }
            direction = vh_live.HostLiveDirection.from_dict(dir_data)
            pace_rt = bool(init_msg.get("pace_realtime", True))
            max_ticks = int(init_msg["max_ticks"]) if init_msg.get("max_ticks") is not None else None

            runner = vh_live.VirtualHostLiveRunner(
                runtime=services.runtime(),
                serving=serving,
                direction=direction,
                voice_key=str(init_msg.get("voice_key") or ""),
                vad_mode=str(init_msg.get("vad_mode") or "auto"),
                see_enabled=bool(init_msg.get("see_enabled", False)),
                on_event=_push,
            )
            live_manager.register(runner)

            def _run_worker() -> None:
                try:
                    assert runner is not None
                    with owner_context(owner):
                        runner.run(pace_realtime=pace_rt, max_ticks=max_ticks)
                except Exception as exc:
                    print(f"[avatar:vh_live] ERROR: {exc}", flush=True)
                    _push({"type": "error", "error": str(exc)})
                finally:
                    _push({"type": "ended", "duration_s": round(runner._elapsed_s, 2) if runner else 0.0})
                    _push(None)

            worker_thread = threading.Thread(target=_run_worker, name="vh-live-session", daemon=True)
            worker_thread.start()

            async def _sender() -> None:
                while True:
                    ev = await out_q.get()
                    if ev is None:
                        break
                    await ws.send_json(ev)

            async def _receiver() -> None:
                assert runner is not None
                while True:
                    packet = await ws.receive()
                    ptype = packet.get("type")
                    if ptype == "websocket.disconnect":
                        break
                    raw_bytes = packet.get("bytes")
                    if raw_bytes is not None:
                        runner.push_user_pcm16(raw_bytes)
                        continue
                    raw_text = packet.get("text")
                    if not raw_text:
                        continue
                    try:
                        msg = json.loads(raw_text)
                    except ValueError:
                        continue
                    mtype = str(msg.get("type") or "")
                    if mtype == "user_text":
                        runner.send_user_text(str(msg.get("text") or ""))
                    elif mtype == "user_turn_end":
                        runner.signal_user_turn_end()
                    elif mtype == "trigger_beat":
                        runner.request_beat_trigger(msg)
                    elif mtype == "update_beats":
                        runner.update_beats(msg.get("beats"))
                    elif mtype == "pivot":
                        runner.request_pivot(msg)
                    elif mtype == "video_frame":
                        runner.push_video_frame(
                            str(msg.get("data") or ""),
                            str(msg.get("mime_type") or "image/jpeg"),
                        )
                    elif mtype == "vision_state":
                        runner.set_vision_enabled(bool(msg.get("enabled", False)))
                    elif mtype == "stop":
                        runner.stop()

            send_task = asyncio.create_task(_sender())
            recv_task = asyncio.create_task(_receiver())
            done, pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
            if runner is not None:
                runner.stop()
            for task in pending:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, WebSocketDisconnect):
                    pass
            for task in done:
                exc = task.exception() if not task.cancelled() else None
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    raise exc
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            print(f"[avatar:vh_live_ws] ERROR: {exc}", flush=True)
            try:
                await ws.send_json({"type": "error", "error": str(exc)})
            except Exception:
                pass
        finally:
            if runner is not None:
                runner.stop()
                live_manager.unregister(runner)
            if worker_thread is not None and worker_thread.is_alive():
                worker_thread.join(timeout=5.0)
            try:
                await ws.close()
            except Exception:
                pass

    return live_manager
