"""Standalone Podcast Mode FastAPI page (`/podcast/`) and JSON REST API."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response

from h3_app import audio_tools, gpu_runtime
from h3_app.audio import background_music as bgm_store
from h3_app.audio import preset_files
from h3_app.audio import speakers as shared_speakers
from h3_app.audio import transcribe as audio_transcribe
from h3_app.audio import voice_design as shared_vd
from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, GEMINI_PROMPT_MODELS, OPENAI_PROMPT_MODELS
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.virtual_hosts import store as podcast_avatars
from h3_app.llm import decisions
from h3_app.llm.gemini import owner_context
from h3_app.podcast import decision as podcast_decision
from h3_app.podcast import amphion_serving, fish_realtime_serving, gemini_live_serving, haru_serving, live as podcast_live, minicpm_serving, music as podcast_music, planner, post
from h3_app.podcast import refine as podcast_refine
from h3_app.podcast import schema as podcast_schema
from h3_app.podcast import sfx_policy
from h3_app.podcast import speakers as podcast_speakers
from h3_app.take_cleanup import register_project_busy_check
from h3_app.voice_design import LANGUAGES as VOICE_DESIGN_LANGUAGES
from h3_gpu import (
    CPU_ONLY_MESSAGE,
    gpu_profile,
    haru_context_options,
    has_full_studio,
    is_cpu_only,
    local_gpu_summary,
    runtime_capabilities,
    supports_local_gpu,
)

from ..page_fields import global_llm_summary
from ..page_routes import (
    PageRun,
    cache_control_for,
    commit_shared_volume,
    etag_for_stat,
    file_response,
    file_version,
    found,
    install_static_page,
    interrupt_active_run,
    is_not_modified,
    owner_of,
    session_of,
)
from ..virtual_hosts import RENDERER
from ..virtual_hosts.services import HostServices
from ..page_progress import ProgressRuns
from ..page_runs import guarded
from .avatar_routes import install_avatar_routes
from .live_routes import LiveSessionManager, install_live_routes
from .music_routes import install_music_routes, music_models_catalog

class _MixPreviewResponse(FileResponse):
    """Let browsers cache a complete MP3 as one entry while retaining seek support."""

    async def __call__(self, scope, receive, send):
        # Chrome may re-fetch an entire 206 response on replay. Only the open
        # range starting at zero requests the whole file. Keep all real seeks.
        headers = scope["headers"]
        if (b"range", b"bytes=0-") in headers:
            scope = {**scope, "headers": [(k, v) for k, v in headers if k != b"range"]}
        await super().__call__(scope, receive, send)


STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {
    "app.js": "application/javascript",
    "mixer.js": "application/javascript",
    "live.js": "application/javascript",
    "app.css": "text/css",
}
ROUTE = "/podcast"
API = f"{ROUTE}/api"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB cap for 3 s–3 min voice reference uploads


@dataclass(frozen=True)
class PodcastPageServices:
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    hf_token: Callable[[], str | None] = lambda: None
    interrupt: Callable[..., str] | None = None
    music_handlers: Any = None
    yue2_handlers: Any = None
    ace_music_flash_handlers: Any = None
    generation_services: Callable[[], Any] | None = None
    library: Callable[[], Any] = lambda: None

    @classmethod
    def from_bootstrap(
        cls,
        app_services,
        engine_handlers: dict[str, Any] | None = None,
        *,
        library: Callable[[], Any] = lambda: None,
    ) -> "PodcastPageServices":
        host = HostServices.from_bootstrap(app_services)
        handlers = engine_handlers or {}
        return cls(
            runtime=host.runtime,
            free_gpu=host.free_gpu,
            hf_token=host.hf_token,
            interrupt=app_services.interrupt,
            music_handlers=handlers.get("music"),
            yue2_handlers=handlers.get("yue2"),
            ace_music_flash_handlers=handlers.get("ace_music_flash"),
            generation_services=host.generation_services,
            library=library,
        )


def _script_options(body: dict[str, Any], project: dict[str, Any]) -> dict[str, Any]:
    return {
        "topic_or_draft": str(body.get("topic_or_draft", project.get("topic_or_draft") or "")),
        "input_mode": str(body.get("input_mode") or project.get("input_mode") or "topic"),
        "host_a": project["speakers"]["host_a"],
        "host_b": project["speakers"]["host_b"],
        "scene_count": int(body.get("scene_count") or 4),
        "target_seconds": body.get("target_seconds") or podcast_schema.DEFAULT_SCENE_DURATION_S,
        "language": str(body.get("language") or project.get("language") or "auto"),
    }


def _writer_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    from h3_app.llm.config import is_global_backend, load_llm_settings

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
        "gemini_model": str(w.get("gemini_model") or w.get("gemini_prompt_model") or cfg.gemini_model),
        "gemini_api_key": str(w.get("gemini_api_key") or ""),
        "openai_model": str(w.get("openai_model") or cfg.openai_model),
        "openai_api_key": str(w.get("openai_api_key") or ""),
        "openai_base_url": str(w.get("openai_base_url") or ""),
    }


def _resolve_scene_indices(project: dict[str, Any], scene_id: str | None, *, require_match: bool = False) -> list[int]:
    scenes = project.get("scenes") or []
    if scene_id:
        indices = [idx for idx, sc in enumerate(scenes) if sc["scene_id"] == scene_id]
        if require_match and not indices:
            raise H3Error(f'Scene "{scene_id}" was not found.')
        return indices
    indices = list(range(len(scenes)))
    if require_match and not indices:
        raise H3Error("No matching scenes found.")
    return indices


def _apply_parsed_speakers(proj: dict[str, Any], parsed_speakers: dict[str, dict[str, Any]] | None) -> int:
    if not parsed_speakers:
        return 0
    applied = 0
    for role in ("host_a", "host_b"):
        incoming = parsed_speakers.get(role)
        if not isinstance(incoming, dict):
            continue
        target = proj["speakers"][role]
        has_bound_preset = bool(str(target.get("preset_id") or "").strip())
        # When a voice preset is already bound, preserve its vocal identity (name, gender,
        # voice_description, preview_text, voice_language) so script re-planning never flips
        # Haru's [Your Gender] opposite the bound voice audio, while still adapting persona.
        if has_bound_preset:
            fields = ("speaking_style", "backchannels")
        else:
            if incoming.get("name"):
                target["name"] = incoming["name"]
            fields = ("gender", "speaking_style", "voice_description", "preview_text", "voice_language", "backchannels")
        for field in fields:
            if incoming.get(field):
                target[field] = incoming[field]
        applied += 1
    return applied


def _apply_scene_sfx_cues(proj: dict[str, Any], by_scene: dict[str, list[dict[str, Any]]]) -> None:
    for sc in proj["scenes"]:
        cues = by_scene.get(sc["scene_id"])
        if cues is not None:
            sc["sfx_cues"] = cues


def _build_design_targets(proj_snap: dict[str, Any], body: dict[str, Any], role: str) -> list[dict[str, str]]:
    only_missing = bool(body.get("only_missing", True))
    if role == "both":
        roles_to_run = [
            r
            for r in ("host_a", "host_b")
            if not only_missing or not str(proj_snap["speakers"][r].get("preset_id") or "").strip()
        ] or ["host_a", "host_b"]
    else:
        roles_to_run = [role]

    targets: list[dict[str, str]] = []
    for r in roles_to_run:
        cfg = proj_snap["speakers"][r]
        if role == "both":
            nm = str(cfg.get("name") or "").strip()
            desc = str(cfg.get("voice_description") or cfg.get("speaking_style") or "").strip()
            prev = str(cfg.get("preview_text") or "").strip()
        else:
            nm = str(body["name"] if "name" in body else cfg.get("name") or "").strip()
            desc = str(body["description"] if "description" in body else cfg.get("voice_description") or "").strip()
            prev = str(body["preview_text"] if "preview_text" in body else cfg.get("preview_text") or "").strip()
        req_lang = str(body.get("language") or cfg.get("voice_language") or "Auto")
        lang = podcast_speakers.voice_design_language_for_text(
            prev, req_lang, project_language=str(proj_snap.get("language") or "")
        )
        if not nm or not desc or not prev:
            label = "Host A" if r == "host_a" else "Host B"
            raise H3Error(f"{label} needs a speaker name, voice description, and preview speech before Voice Design.")
        targets.append({"role": r, "name": nm, "description": desc, "preview_text": prev, "language": lang})
    return targets


def install_podcast_page(app: FastAPI, *, services: PodcastPageServices) -> None:
    """Mount `/podcast/` static assets and `/podcast/api/*` endpoints on the FastAPI app."""
    install_static_page(
        app,
        ROUTE,
        STATIC,
        STATIC_TYPES,
        extra_files={
            "avatar.js": (RENDERER, "application/javascript"),
            "avatar_picker.js": (RENDERER.with_name("avatar_picker.js"), "application/javascript"),
            "avatar_picker.css": (RENDERER.with_name("avatar_picker.css"), "text/css"),
        },
    )
    runs = ProgressRuns(busy="A Podcast job is already running for this project.", scenes=True)
    live_manager = LiveSessionManager()
    _set_run_progress = runs.update
    _public_run = runs.public_run
    launch_job = runs.launch_job

    def _podcast_busy_reason(project_id: str) -> str | None:
        with runs.lock:
            if runs.active(None, project_id) is not None:
                return "Wait for this Podcast job to finish before modifying or clearing its files."
        if live_manager.has_active_session(project_id):
            return "Stop the active Live Studio session for this podcast before modifying or clearing its files."
        return None

    register_project_busy_check(app, "podcast", _podcast_busy_reason)

    def store() -> podcast_schema.PodcastStore:
        return podcast_schema.PodcastStore.for_runtime(services.runtime())

    def scenario_store() -> podcast_live.LiveScenarioStore:
        return podcast_live.LiveScenarioStore.for_runtime(services.runtime())

    def _persist_podcast_volume() -> None:
        if callable(getattr(app.state, "commit_volume", None)):
            commit_shared_volume(app)
        else:
            gpu_runtime.persist_caches()

    def _mix_export_stamp(outputs: dict[str, str]) -> str:
        # Faders can invalidate the master without changing any playback stream.
        return "|".join(f"{name}:{sig}" for name, sig in outputs.items() if name != post.MASTER)

    def _prepare_mix_mp3s(pdir: Path) -> None:
        """Finish encoding the playback files before reporting a successful build."""
        cache_dir = pdir / post.MP3_CACHE_DIR
        with ThreadPoolExecutor(max_workers=5, thread_name_prefix="podcast-mp3") as pool:
            previews = [
                pool.submit(post.ensure_mp3_preview, src, bitrate=br, cache_dir=cache_dir)
                for name, br in post.MIX_TRACKS.items()
                if (src := pdir / "export" / f"{name}.wav").is_file()
            ]
            for preview in previews:
                if preview.result().suffix.lower() != ".mp3":
                    raise H3Error("Could not prepare MP3 playback. Check ffmpeg with libmp3lame and rebuild the mix.")

    def project_payload(owner: str, project_id: str) -> dict[str, Any]:
        st = store()
        proj = st.load(project_id)
        pdir = st.project_dir(project_id)
        tl = podcast_schema.compute_timeline(proj, pdir)
        outputs = post.current_mix(proj, pdir)
        exports = {name: name in outputs for name in post.MIX_TRACKS}
        active = runs.active(owner, project_id)
        rt = services.runtime()
        return {
            "project": proj,
            "live_take_id": live_manager.take_id_for(owner, project_id),
            "timeline": tl,
            "sfx_resolved": sfx_policy.resolve_sfx_settings(proj),
            "exports": exports,
            "music_ready": podcast_music.resolve_project_music_file(pdir, proj) is not None,
            "mix_stamp": _mix_export_stamp(outputs),
            "vram": haru_serving.vram_lifecycle_status(proj),
            "script_language": podcast_speakers.resolve_project_language(proj),
            "language_warnings": podcast_speakers.check_language_mismatches(proj, rt),
            "active_run": _public_run(active, project_id) if active else None,
        }

    def _require_local_gpu(action: str) -> None:
        if not supports_local_gpu():
            raise H3Error(f"{action} requires Studio (GPU). {CPU_ONLY_MESSAGE}")

    def _require_haru_target(proj: dict[str, Any], action: str) -> None:
        serving = proj.get("serving") or {}
        has_remote = bool(str(serving.get("endpoint_url") or "").strip())
        is_cloud = podcast_schema.is_cloud_serving_backend(serving.get("backend"))
        if is_cpu_only() and not has_remote and not is_cloud:
            raise H3Error(
                f"{action} requires Studio (GPU), a cloud backend (Gemini Live), or a configured remote Haru Server URL. "
                "Save your changes here in Workshop, then open or push this project to Studio to render."
            )

    # --- Boot & Project CRUD ---

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        rt = services.runtime()
        with owner_context(owner):
            decision_ready = podcast_decision.available()
        vram = haru_serving.vram_lifecycle_status()
        gpu_total_gib = vram.get("total_gib")
        return {
            "gpu": not is_cpu_only() and has_full_studio(),
            "local_gpu": local_gpu_summary(),
            "voice_design_gpu": (not is_cpu_only() and has_full_studio()) or supports_local_gpu("voice_design"),
            "align_gpu": (not is_cpu_only() and has_full_studio()) or supports_local_gpu("dub_tools"),
            "sfx_gpu": (not is_cpu_only() and has_full_studio()) or supports_local_gpu("stable_audio"),
            "capabilities": runtime_capabilities(),
            "gpu_profile": gpu_profile(),
            "haru_max_context_tokens": haru_serving.current_gpu_max_context_tokens(gpu_total_gib=gpu_total_gib),
            "haru_context_options": haru_context_options(gpu_total_gib=gpu_total_gib, include_locked=True),
            "decision_available": decision_ready,
            "decision_model": decisions.MODEL,
            "volume_reload": bool(
                getattr(request.app.state, "podcast_volume_reload", False)
                or getattr(request.app.state, "dubbing_volume_reload", False)
            ),
            "projects": store().list_projects(),
            "speakers": podcast_speakers.list_shared_presets(rt),
            "speaker_groups": shared_speakers.list_groups(rt),
            "serving_backends": [
                {"id": "haru_vllm", "label": "Haru (h3-serve · Managed Full-Duplex)", "default_port": 8090},
                {"id": "haru_llama", "label": "haru_llama (GGUF CPU-Split · ~18 GiB)", "default_port": 8097},
                {"id": "amphion_live", "label": "AmphionLive-1.0 (h3-serve · Full-Duplex · 13–29 GiB)", "default_port": 8090},
                {"id": "fish_realtime1_mini", "label": "Fish Audio Realtime1-Mini (Thinker + S2-Pro + ATD · h3-serve)", "default_port": 8090},
                {"id": "minicpm_o", "label": "MiniCPM-o 5.5 NVFP4 (Omni Full-Duplex · Vision + Audio · ~30 GiB · h3-serve)", "default_port": 8090},
                {"id": "gemini_live", "label": "Gemini Live 1 (Cloud API · No GPU · Timed Beats)", "default_port": 443, "cloud": True},
                {"id": "gemini_live_duplex", "label": "Gemini Live Duplex 1 (Cloud API · Full-Duplex · Tier 1+ for 2 Hosts)", "default_port": 443, "cloud": True},
            ],
            "haru_models": [
                {"id": "higurashi-ai/Haru-122B-A10B-Preview-NVFP4", "label": "Haru-122B NVFP4 (1 Blackwell 96 GB GPU · h3-serve)"},
                {"id": "higurashi-ai/Haru-4B", "label": "Haru-4B (1 GPU · ~10 GiB · h3-serve)"},
                {"id": "higurashi-ai/Haru-122B-A10B-Preview", "label": "Haru-122B BF16 (4×80 GB GPUs · h3-serve)"},
            ],
            "amphion_models": list(amphion_serving.AMPHION_MODEL_PRESETS),
            "fish_realtime_models": list(fish_realtime_serving.FISH_REALTIME_MODEL_PRESETS),
            "minicpm_models": list(minicpm_serving.MINICPM_MODEL_PRESETS),
            "gemini_live_models": list(gemini_live_serving.GEMINI_LIVE_MODEL_PRESETS),
            "gemini_live_duplex_models": list(gemini_live_serving.GEMINI_LIVE_DUPLEX_MODEL_PRESETS),
            "gemini_live_voices": list(gemini_live_serving.GEMINI_LIVE_VOICES),
            "fish_realtime_max_context_tokens": fish_realtime_serving.fish_gpu_peak_context_tokens(
                gpu_total_gib,
                gpu_count=max(1, len(fish_realtime_serving.detect_gpu_topology())),
            ),
            "fish_realtime_context_options": list(fish_realtime_serving.FISH_REALTIME_CONTEXT_OPTIONS),
            "minicpm_max_context_tokens": minicpm_serving.minicpm_gpu_peak_context_tokens(gpu_total_gib),
            "minicpm_context_options": list(minicpm_serving.MINICPM_CONTEXT_OPTIONS),
            "export_rates": list(podcast_schema.EXPORT_SAMPLE_RATES),
            "languages": [{"code": c, "label": label} for c, label in podcast_schema.PODCAST_LANGUAGES],
            "max_parallel_scenes": podcast_schema.MAX_PARALLEL_SCENES,
            "live_scenarios": scenario_store().list_scenarios(),
            "asr_engines": [{"id": eid, "label": label} for label, eid in audio_transcribe.ASR_ENGINE_CHOICES],
            "voice_design_engines": [
                shared_vd.ENGINE_QWEN,
                *(
                    e
                    for e in shared_vd.UNIFIED_VOICE_DESIGN_ENGINES
                    if e not in (shared_vd.ENGINE_QWEN, shared_vd.ENGINE_DRAMA3)
                ),
            ],
            "voice_design_languages": list(VOICE_DESIGN_LANGUAGES),
            "music_models": music_models_catalog(
                gpu=not is_cpu_only(),
                music_handlers=services.music_handlers,
                yue2_handlers=services.yue2_handlers,
                ace_music_flash_handlers=services.ace_music_flash_handlers,
                generation_services=services.generation_services,
            ),
            "music_library": [
                bgm_store.serialize_background_music(p)
                for p in bgm_store.list_background_music(rt)
            ],
            **sfx_policy.public_boot_catalog(),
            "writer": {
                "gemini_models": list(GEMINI_PROMPT_MODELS),
                "gemini_model": DEFAULT_GEMINI_PROMPT_MODEL,
                "openai_models": list(OPENAI_PROMPT_MODELS),
            },
            "global_llm": global_llm_summary(owner),
            "vram": vram,
        }

    @app.get(f"{API}/projects", include_in_schema=False)
    @guarded
    def list_projects(request: Request):
        owner_of(request)
        return {"projects": store().list_projects()}

    @app.post(f"{API}/projects", include_in_schema=False)
    @guarded
    def create_project(request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        title = str(body.get("title") or "Untitled Podcast").strip()
        raw_example = body.get("example", False)
        is_example = bool(raw_example)
        example_lang = (
            str(raw_example).strip().lower()
            if isinstance(raw_example, str) and raw_example.strip().lower() in {"en", "zh", "ja"}
            else str(body.get("example_language") or body.get("language") or "en").strip().lower()
        )
        st = store()
        proj = st.create(title=title, example=is_example, example_language=example_lang)
        return {**project_payload(owner, proj["project_id"]), "projects": st.list_projects()}

    @app.get(f"{API}/project", include_in_schema=False)
    @guarded
    def read_project(id: str, request: Request):
        owner = owner_of(request)
        return project_payload(owner, id)

    @app.patch(f"{API}/project", include_in_schema=False)
    @guarded
    def save_project(id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        st = store()

        def mutate(proj: dict[str, Any]) -> None:
            for key in ("title", "language", "relationship", "topic_or_draft", "input_mode", "export_sample_rate"):
                if key in body:
                    proj[key] = body[key]
            if isinstance(body.get("serving"), dict):
                proj["serving"] = {**proj["serving"], **body["serving"]}
            if isinstance(body.get("speakers"), dict):
                for role in ("host_a", "host_b"):
                    if isinstance(body["speakers"].get(role), dict):
                        proj["speakers"][role] = {**proj["speakers"][role], **body["speakers"][role]}
            if isinstance(body.get("sfx_bus"), dict):
                proj["sfx_bus"] = {**proj.get("sfx_bus", {}), **body["sfx_bus"]}
            if isinstance(body.get("music_bus"), dict):
                inc_music = body["music_bus"]
                cur_music = dict(proj.get("music_bus") or {})
                for field in ("enabled", "gain_db", "pan", "ducking", "duck_depth_db", "model", "prompt", "duration_s", "name"):
                    if field in inc_music:
                        cur_music[field] = inc_music[field]
                proj["music_bus"] = cur_music
            if isinstance(body.get("scenes"), list):
                pdir = st.project_dir(id)
                prev_by_id = {
                    str(s.get("scene_id") or ""): s
                    for s in (proj.get("scenes") or [])
                    if isinstance(s, dict)
                }
                sanitized_scenes: list[dict[str, Any]] = []
                for raw_sc in body["scenes"]:
                    if not isinstance(raw_sc, dict):
                        continue
                    inc = dict(raw_sc)
                    sid = str(inc.get("scene_id") or "")
                    prev = prev_by_id.get(sid)
                    if prev is not None and (inc.get("words") or []):
                        disk_sig = podcast_schema.scene_stems_signature(pdir, prev)
                        inc_sig = str(inc.get("aligned_stems_sig") or "").strip()
                        # Never let a stale browser auto-save resurrect old word timestamps
                        # after a chapter's stems were regenerated or restored on the server.
                        if (
                            (
                                inc_sig
                                and disk_sig
                                and not podcast_schema.scene_stems_signature_matches(inc_sig, pdir, prev, current=disk_sig)
                            )
                            or (
                                not (prev.get("words") or [])
                                and int(prev.get("duration_samples") or 0) != int(inc.get("duration_samples") or 0)
                            )
                        ):
                            inc["words"] = []
                            inc["aligned_stems_sig"] = ""
                    if prev is not None:
                        # Server-managed take history, active take metadata, and QC verdicts are tied
                        # to on-disk WAVs; never let a stale client PATCH resurrect deleted takes or
                        # clobber newly rendered/restored take state.
                        inc["take_history"] = list(prev.get("take_history") or [])
                        inc["take_pinned"] = bool(prev.get("take_pinned", False))
                        if "last_refine" in prev:
                            inc["last_refine"] = prev["last_refine"]
                        else:
                            inc.pop("last_refine", None)
                        inc["render_transcript"] = dict(prev.get("render_transcript") or {"host_a": "", "host_b": ""})
                        inc["duration_samples"] = int(prev.get("duration_samples") or 0)
                        if "decision" in prev:
                            inc["decision"] = dict(prev["decision"])
                        else:
                            inc.pop("decision", None)
                        if "script_decision" in prev:
                            inc["script_decision"] = dict(prev["script_decision"])
                        else:
                            inc.pop("script_decision", None)
                    sanitized_scenes.append(inc)
                proj["scenes"] = sanitized_scenes

        st.edit(id, mutate)
        return {**project_payload(owner, id), "projects": st.list_projects()}

    @app.post(f"{API}/project/duplicate", include_in_schema=False)
    @guarded
    def duplicate_project(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()
        copied = st.duplicate(id, new_title=body.get("title"))
        return {**project_payload(owner, copied["project_id"]), "projects": st.list_projects()}

    @app.delete(f"{API}/project", include_in_schema=False)
    @guarded
    def delete_project(id: str, request: Request):
        owner_of(request)
        st = store()
        live_manager.delete_project_and_cleanup(st, id)
        return {"deleted": id, "projects": st.list_projects()}

    # --- Step 1: Script Planner (Built-in LLM + Copy Prompt & Paste/Parse) ---

    def replace_script(st: podcast_schema.PodcastStore, project_id: str, mutate: Callable) -> None:
        with runs.lock:
            if runs.active(None, project_id):
                raise H3Error("Wait for the current job to finish before replacing the script.")
            st.replace_script(project_id, mutate)

    @app.post(f"{API}/project/script/prompt", include_in_schema=False)
    @guarded
    def script_prompt(id: str, request: Request, body: dict = Body(default={})):
        owner_of(request)
        proj = store().load(id)
        return {"prompt": planner.build_script_prompt(**_script_options(body, proj))}

    @app.post(f"{API}/project/script/parse", include_in_schema=False)
    @guarded
    def script_parse(id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        st = store()
        snap = st.load(id)
        parsed = planner.parse_script_reply(
            str(body.get("reply") or ""),
            host_a_name=snap["speakers"]["host_a"]["name"],
            host_b_name=snap["speakers"]["host_b"]["name"],
        )

        speakers_updated = 0

        def mutate(proj: dict[str, Any]) -> None:
            nonlocal speakers_updated
            if parsed.get("title") and body.get("apply_title", True):
                proj["title"] = parsed["title"]
            if parsed.get("relationship"):
                proj["relationship"] = parsed["relationship"]
            speakers_updated = _apply_parsed_speakers(proj, parsed.get("speakers"))
            proj["scenes"] = parsed["scenes"]
            if "topic_or_draft" in body:
                proj["topic_or_draft"] = str(body["topic_or_draft"] or "")
            if "input_mode" in body:
                proj["input_mode"] = str(body["input_mode"] or "topic")

        replace_script(st, id, mutate)
        spk_note = f" + {speakers_updated} host voice brief(s)" if speakers_updated else ""
        return {
            **project_payload(owner, id),
            "projects": st.list_projects(),
            "status": f"Parsed {len(parsed['scenes'])} dual-layer scene(s){spk_note} from pasted reply.",
            "warnings": parsed.get("warnings") or [],
        }

    @app.post(f"{API}/project/script/generate", include_in_schema=False)
    @guarded
    def script_generate(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()
        snap = st.load(id)
        options = _script_options(body, snap)
        with owner_context(owner):
            res = planner.generate_script_scenes(**options, **_writer_kwargs(body))

        speakers_updated = 0

        def mutate(proj: dict[str, Any]) -> None:
            nonlocal speakers_updated
            if res.get("title") and body.get("apply_title", True):
                proj["title"] = res["title"]
            if res.get("relationship"):
                proj["relationship"] = res["relationship"]
            if "language" in body:
                proj["language"] = body["language"]
            speakers_updated = _apply_parsed_speakers(proj, res.get("speakers"))
            proj["topic_or_draft"] = options["topic_or_draft"]
            proj["input_mode"] = options["input_mode"]
            proj["scenes"] = res["scenes"]

        replace_script(st, id, mutate)
        spk_note = f" + {speakers_updated} host voice brief(s)" if speakers_updated else ""
        return {
            **project_payload(owner, id),
            "projects": st.list_projects(),
            "status": f"Planned {len(res['scenes'])} scenes{spk_note}. {res.get('status', '')}".strip(),
            "warnings": res.get("warnings") or [],
        }

    @app.post(f"{API}/project/script/check", include_in_schema=False)
    @guarded
    def script_check_route(id: str, request: Request, body: dict = Body(default={})):
        """Evaluate every planned chapter & host voice preview in one batched Gemini Decision call."""
        owner = owner_of(request)
        st = store()
        proj = st.load(id)
        api_key = str((body.get("writer") or {}).get("gemini_api_key") or body.get("gemini_api_key") or "")
        with owner_context(owner):
            check = podcast_decision.evaluate_script_chapters(proj, api_key=api_key, require_key=True)
        assert check is not None

        def apply_check(latest: dict[str, Any]) -> None:
            chapters = check.get("chapters") or {}
            for sc in latest["scenes"]:
                if sc["scene_id"] in chapters:
                    sc["script_decision"] = chapters[sc["scene_id"]]

        st.edit(id, apply_check)
        flagged = check.get("flagged_chapters") or []
        avg = check.get("average_score", 0)
        summary = (
            f"Gemini Decision script check: avg {avg}/100 · "
            + (f"{len(flagged)} chapter(s) to tighten ({', '.join(flagged)})." if flagged else "all chapters ready to record.")
        )
        return {
            **project_payload(owner, id),
            "script_check": check,
            "warnings": check.get("preview_warnings") or [],
            "status": summary,
        }

    @app.post(f"{API}/project/cards/preview", include_in_schema=False)
    @guarded
    def preview_cards_route(id: str, request: Request, body: dict = Body(default={})):
        """Return the exact compiled Haru `[Situation]` cards for a chapter (supports live unsaved edits)."""
        owner_of(request)
        proj = store().load(id)
        if isinstance(body.get("speakers"), dict):
            for role in ("host_a", "host_b"):
                if isinstance(body["speakers"].get(role), dict):
                    proj["speakers"][role] = {**proj["speakers"][role], **body["speakers"][role]}
        if "language" in body:
            proj["language"] = podcast_schema.normalize_language_code(body.get("language"), allow_auto=True)
        scenes = proj.get("scenes") or []
        if not scenes:
            raise H3Error("Add a chapter before previewing compiled Haru cards.")
        scene_id = str(body.get("scene_id") or "").strip()
        scene_index = next((i for i, sc in enumerate(scenes) if sc["scene_id"] == scene_id), 0)
        if isinstance(body.get("scene"), dict):
            merged_sc = podcast_schema.normalize_scene({**scenes[scene_index], **body["scene"]}, scene_index)
            proj["scenes"][scene_index] = merged_sc
        card_a, card_b, lang = podcast_speakers.compile_scene_cards(proj, scene_index)
        return {
            "scene_id": proj["scenes"][scene_index]["scene_id"],
            "language": lang,
            "card_a": card_a["instructions"],
            "card_b": card_b["instructions"],
            "situation_a": card_a["situation"],
            "situation_b": card_b["situation"],
        }

    # --- Step 2: Shared Speaker Preset Registry, Upload 24 kHz Trim, Voice Design ---

    @app.get(f"{API}/speakers", include_in_schema=False)
    @guarded
    def list_speakers_route(request: Request):
        owner_of(request)
        rt = services.runtime()
        return {
            "speakers": podcast_speakers.list_shared_presets(rt),
            "groups": shared_speakers.list_groups(rt),
        }

    def _serve_audio(
        source_path: Path,
        *,
        request: Request | None = None,
        fmt: str = "mp3",
        cache_dir: Path | None = None,
        bitrate: str | None = None,
        download_stem: str | None = None,
        require_mp3: bool = False,
        cache: str = "private, no-cache",
        version: str | None = None,
        accepted_versions: tuple[str, ...] = (),
        immutable: bool = False,
    ):
        audio_fmt = str(fmt or "mp3").strip().lower()
        if audio_fmt not in {"mp3", "wav"}:
            raise H3Error("Unsupported audio format (choose mp3 or wav).")
        if not source_path.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found")
        if audio_fmt == "mp3":
            served = post.ensure_mp3_preview(source_path, bitrate=bitrate, cache_dir=cache_dir)
            if require_mp3 and served.suffix.lower() != ".mp3":
                raise H3Error("MP3 playback unavailable. Check ffmpeg and rebuild the mix.")
        else:
            served = source_path
        is_mp3 = served.suffix.lower() == ".mp3"
        media_type = "audio/mpeg" if is_mp3 else ("audio/wav" if served.suffix.lower() == ".wav" else None)
        filename = f"{download_stem}{'.mp3' if is_mp3 else served.suffix.lower()}" if download_stem else None
        if require_mp3 and is_mp3:
            from email.utils import formatdate

            st = served.stat()
            etag = etag_for_stat(st)
            resolved_cache = cache_control_for(
                request,
                version=version,
                accepted_versions=accepted_versions,
                immutable=immutable,
                download=filename is not None,
                default=cache,
            )
            headers = {
                "Cache-Control": resolved_cache,
                "ETag": etag,
                "Last-Modified": formatdate(st.st_mtime, usegmt=True),
                "Content-Encoding": "identity",
            }
            if request is not None and "no-store" not in resolved_cache.lower() and is_not_modified(request, etag, mtime=st.st_mtime):
                return Response(status_code=304, headers=headers)
            return _MixPreviewResponse(served, media_type=media_type, stat_result=st, headers=headers)
        response = file_response(
            served,
            request=request,
            cache=cache,
            media_type=media_type,
            filename=filename,
            version=version,
            accepted_versions=accepted_versions,
            immutable=immutable,
        )
        # Preserve file byte offsets and Content-Length through GZipMiddleware.
        response.headers["Content-Encoding"] = "identity"
        return response

    @app.get(f"{API}/speakers/audio", include_in_schema=False)
    @guarded
    def speaker_audio(key: str, request: Request, format: str = "mp3"):
        owner_of(request)
        with found():
            preset = shared_speakers.load_speaker(key, services.runtime())
            return _serve_audio(
                preset.audio,
                request=request,
                fmt=format,
                cache_dir=preset.audio.parent / post.MP3_CACHE_DIR,
                bitrate=post.MP3_MONO_BITRATE,
                version=file_version(preset.audio),
            )

    @app.post(f"{API}/project/speakers/upload", include_in_schema=False)
    @guarded
    async def upload_speaker_route(
        request: Request,
        id: str = Form(...),
        role: str = Form(...),
        name: str = Form(...),
        group: str = Form("Podcast"),
        transcript: str = Form(""),
        description: str = Form(""),
        file: UploadFile = File(...),
    ):
        owner = owner_of(request)
        if role not in {"host_a", "host_b"}:
            raise H3Error("Role must be host_a or host_b.")
        suffix = Path(file.filename or "clip.wav").suffix.lower() or ".wav"
        if suffix not in preset_files.AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus, or WebM audio clip.")
        with tempfile.TemporaryDirectory(prefix="podcast-up-") as tmp:
            raw_path = Path(tmp) / f"upload{suffix}"
            written = 0
            with raw_path.open("wb") as out:
                while chunk := file.file.read(1024 * 256):
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise H3Error("Reference audio upload exceeds the 50 MB limit.")
                    out.write(chunk)
            preset, prepared = podcast_speakers.save_uploaded_preset(
                name=name,
                upload_path=raw_path,
                runtime=services.runtime(),
                transcript=transcript,
                description=description,
                group=group,
            )

        def bind(proj: dict[str, Any]) -> None:
            proj["speakers"][role]["preset_id"] = preset.key
            proj["speakers"][role]["name"] = preset.name
            if description.strip():
                proj["speakers"][role]["voice_description"] = description.strip()
                if not str(proj["speakers"][role].get("speaking_style") or "").strip():
                    proj["speakers"][role]["speaking_style"] = description.strip()

        store().edit(id, bind)
        return {
            **project_payload(owner, id),
            "speakers": podcast_speakers.list_shared_presets(services.runtime()),
            "prepared": {
                "original_seconds": prepared.original_seconds,
                "trimmed_seconds": prepared.trimmed_seconds,
                "lead_trimmed_s": prepared.lead_trimmed_s,
                "trail_trimmed_s": prepared.trail_trimmed_s,
                "sample_rate": prepared.sample_rate,
                "channels": prepared.channels,
            },
            "status": (
                f"Saved {preset.name} to shared registry "
                f"({prepared.trimmed_seconds:.1f}s @ 24 kHz mono; trimmed {prepared.lead_trimmed_s:.2f}s lead / {prepared.trail_trimmed_s:.2f}s trail)."
            ),
        }

    @app.post(f"{API}/project/speakers/design", include_in_schema=False)
    @guarded
    def design_speaker_route(id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        session = session_of(request)
        _require_local_gpu("Voice Design synthesis")
        st = store()
        proj_snap = st.load(id)
        role = str(body.get("role") or "host_a").strip().lower()
        if role not in {"host_a", "host_b", "both"}:
            raise H3Error("Role must be host_a, host_b, or both.")
        engine = str(body.get("engine") or shared_vd.ENGINE_QWEN)
        group = str(body.get("group") or "Podcast")
        targets = _build_design_targets(proj_snap, body, role)
        label_summary = " + ".join(t["name"] for t in targets)

        def _do(active_run: PageRun):
            summaries: list[str] = []
            try:
                total_targets = len(targets)
                for idx, item in enumerate(targets, start=1):
                    prefix = f"[{idx}/{total_targets}] " if total_targets > 1 else ""
                    _set_run_progress(
                        active_run.id,
                        stage=f"Voice Design ({idx}/{total_targets})",
                        current=idx - 1,
                        total=total_targets,
                        percent=int(round(((idx - 1) / float(max(1, total_targets))) * 100)),
                    )
                    active_run.status = f"{prefix}Designing {item['name']}…"
                    yield active_run.status
                    preset, prepared = podcast_speakers.design_and_save_preset(
                        name=item["name"],
                        description=item["description"],
                        preview_text=item["preview_text"],
                        runtime=services.runtime(),
                        engine=engine,
                        language=item["language"],
                        group=group,
                        free_gpu=services.free_gpu,
                        hf_token=services.hf_token(),
                        unload_after=False,
                        report=lambda m, p=prefix: setattr(active_run, "status", f"{p}{m}"),
                    )

                    def bind_designed(proj: dict[str, Any], target_item=item, saved=preset) -> None:
                        spk = proj["speakers"][target_item["role"]]
                        spk["preset_id"] = saved.key
                        spk["name"] = saved.name
                        spk["voice_description"] = target_item["description"]
                        spk["preview_text"] = target_item["preview_text"]
                        spk["voice_language"] = target_item["language"]
                        if not spk.get("speaking_style"):
                            spk["speaking_style"] = target_item["description"][:400]

                    st.edit(id, bind_designed)
                    active_run.revision += 1
                    _set_run_progress(
                        active_run.id,
                        stage=f"Voice Design ({idx}/{total_targets})",
                        current=idx,
                        total=total_targets,
                        percent=int(round((idx / float(max(1, total_targets))) * 100)),
                    )
                    summaries.append(f"{preset.name} ({prepared.trimmed_seconds:.1f}s)")
            finally:
                audio_tools.stop()
            active_run.message = (
                f"Designed & cached {', '.join(summaries)} @ 24 kHz mono; "
                "Voice Design worker unloaded."
            )
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="voice_design",
            family="podcast_voice_design",
            values=[id, role, label_summary],
            status=f"Synthesizing voice preset ({label_summary})…",
            work_gen=_do,
        )
        return {"run": _public_run(run, id)}

    # --- Step 3: Dual-Stem Haru Render & VRAM Lifecycle ---

    @app.get(f"{API}/vram", include_in_schema=False)
    @guarded
    def vram_route(request: Request, id: str | None = None):
        owner_of(request)
        proj = store().load(id) if id else None
        return {"vram": haru_serving.vram_lifecycle_status(proj)}

    @app.post(f"{API}/vram/evict", include_in_schema=False)
    @guarded
    def vram_evict_route(request: Request, id: str | None = None):
        owner_of(request)
        proj = store().load(id) if id else None
        serving = (proj.get("serving") or {}) if proj else {}
        if podcast_schema.is_cloud_serving_backend(serving.get("backend")):
            return {
                "evicted": False,
                "vram": haru_serving.vram_lifecycle_status(proj, fresh=True),
                "status": "Cloud Gemini Live backend uses no local GPU VRAM.",
            }
        has_remote = bool(proj and str(serving.get("endpoint_url") or "").strip())
        if is_cpu_only() and not has_remote:
            return {
                "evicted": False,
                "vram": haru_serving.vram_lifecycle_status(proj),
                "status": "Workshop CPU mode — no local Haru server to evict.",
            }
        cfg = haru_serving.HaruServerConfig.from_project(proj) if proj else None
        evicted = haru_serving.evict_haru_server(config=cfg, force=True)
        vram = haru_serving.vram_lifecycle_status(proj, fresh=True)
        if not evicted:
            status = "Haru server was already stopped."
        elif vram.get("haru_state") == "sleeping":
            status = "Put Haru server to sleep (weights offloaded to host RAM) and freed VRAM."
        else:
            status = "Stopped Haru server and freed VRAM."
        return {
            "evicted": evicted,
            "vram": vram,
            "status": status,
        }

    @app.post(f"{API}/project/render", include_in_schema=False)
    @guarded
    def render_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj = st.load(id)
        if not proj["scenes"]:
            raise H3Error("Plan at least one scene in Step 1 before rendering.")
        _require_haru_target(proj, "Haru dual-stem rendering")

        scene_id = body.get("scene_id")
        only_pending = bool(body.get("only_pending", False))
        auto_qc = bool(body.get("auto_qc", True))
        guidance_override = body.get("guidance_scale")
        tweak_override = body.get("director_tweak")
        duration_override = body.get("target_duration_s")
        language_override = (
            podcast_schema.normalize_language_code(body.get("language"), allow_auto=False, allow_inherit=True)
            if "language" in body
            else None
        )
        parallel_override = int(body["parallel_scenes"]) if body.get("parallel_scenes") is not None else None
        if parallel_override is not None:
            parallel_override = max(1, min(podcast_schema.MAX_PARALLEL_SCENES, parallel_override))
        raw_takes = body.get("takes") if body.get("takes") is not None else body.get("num_takes")
        if raw_takes is not None:
            try:
                takes_count = max(1, min(podcast_schema.MAX_PARALLEL_TAKES, int(raw_takes)))
            except (TypeError, ValueError) as exc:
                raise H3Error(f"takes must be an integer between 1 and {podcast_schema.MAX_PARALLEL_TAKES}.") from exc
        else:
            takes_count = 1
        raw_retries = body.get("max_auto_retries")
        if raw_retries is not None:
            try:
                max_auto_retries = max(0, min(2, int(raw_retries)))
            except (TypeError, ValueError) as exc:
                raise H3Error("max_auto_retries must be an integer between 0 and 2.") from exc
        else:
            max_auto_retries = 1

        indices = _resolve_scene_indices(proj, scene_id, require_match=True)
        if not scene_id and only_pending:
            pdir = st.project_dir(id)
            tl = podcast_schema.compute_timeline(proj, pdir)
            tl_by_id = {row["scene_id"]: row for row in tl["scenes"]}
            indices = [
                idx
                for idx in indices
                if not tl_by_id.get(proj["scenes"][idx]["scene_id"], {}).get("rendered_stems")
                or bool(proj["scenes"][idx].get("needs_retake"))
            ]
            if not indices:
                raise H3Error("All chapters are already rendered and none are flagged for retake.")
        supports_parallel = proj["serving"].get("backend") in podcast_schema.PARALLEL_SERVING_BACKENDS
        max_ch_par = max(1, podcast_schema.MAX_PARALLEL_SCENES // takes_count)
        eff_par = (
            1
            if len(indices) <= 1 or not supports_parallel
            else max(1, min(max_ch_par, parallel_override or int(proj["serving"].get("parallel_scenes") or podcast_schema.DEFAULT_PARALLEL_SCENES), len(indices)))
        )
        if takes_count > 1:
            take_mode = f"{takes_count}× parallel takes" if supports_parallel else f"{takes_count} sequential takes"
            mode_note = f"{eff_par}× parallel chapters · {take_mode}" if eff_par > 1 else take_mode
        else:
            mode_note = f"{eff_par}× parallel" if eff_par > 1 else "sequential"

        def _do(active_run: PageRun):
            cur = st.load(id)
            pdir = st.project_dir(id)
            yield active_run.status

            def _on_done(idx: int, res: dict[str, Any]) -> None:
                sid = res["scene_id"]
                fallback_sc = cur["scenes"][idx]

                def apply_rendered(latest: dict[str, Any]) -> None:
                    target = next((s for s in latest["scenes"] if s["scene_id"] == sid), None)
                    if target is not None:
                        target["duration_samples"] = res["duration_samples"]
                        target["target_duration_s"] = res.get("target_duration_s", fallback_sc["target_duration_s"])
                        target["guidance_scale"] = res.get("guidance_scale", fallback_sc["guidance_scale"])
                        target["director_tweak"] = res.get("director_tweak", fallback_sc["director_tweak"])
                        podcast_schema.reset_take_analysis(target)
                        target["needs_retake"] = bool(res.get("needs_retake", False))
                        if isinstance(res.get("decision"), dict):
                            target["decision"] = res["decision"]
                        if isinstance(res.get("take_history"), list):
                            target["take_history"] = res["take_history"]
                        if "take_pinned" in res:
                            target["take_pinned"] = bool(res["take_pinned"])
                        if isinstance(res.get("render_transcript"), dict):
                            target["render_transcript"] = res["render_transcript"]
                        if language_override is not None:
                            target["language"] = language_override

                st.edit(id, apply_rendered)
                active_run.revision += 1

            haru_serving.render_dual_stem_scenes_batch(
                cur,
                pdir,
                indices,
                services.runtime(),
                free_gpu=services.free_gpu,
                hf_token=services.hf_token(),
                parallel_scenes=parallel_override,
                num_takes=takes_count,
                guidance_scale=float(guidance_override) if guidance_override is not None else None,
                director_tweak=str(tweak_override) if tweak_override is not None else None,
                target_duration_s=int(duration_override) if duration_override is not None else None,
                language_override=language_override,
                auto_qc=auto_qc,
                max_auto_retries=max_auto_retries,
                on_scene_done=_on_done,
                on_progress=lambda info: _set_run_progress(
                    active_run.id,
                    stage=info.get("stage"),
                    current=info.get("current"),
                    total=info.get("total"),
                    percent=info.get("percent"),
                    active_scenes=info.get("active_scenes"),
                ),
                report=lambda m: setattr(active_run, "status", m),
            )
            _set_run_progress(active_run.id, stage="Render complete", current=len(indices), total=len(indices), percent=100, active_scenes=[])
            _persist_podcast_volume()
            if takes_count > 1 and len(indices) == 1:
                done_sid = cur["scenes"][indices[0]]["scene_id"]
                active_run.message = (
                    f"Regenerated {takes_count} takes for {done_sid} ({mode_note}; best active, alternates saved for A/B compare). Downstream offsets rippled automatically."
                )
            else:
                active_run.message = (
                    f"Rendered {len(indices)} dual-stem chapter(s) ({mode_note}). Downstream offsets rippled automatically."
                )
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="render",
            family="podcast_render",
            values=[id, scene_id or "all"],
            status=f"Preparing Haru dual-stem render ({len(indices)} chapter(s) · {mode_note})…",
            work_gen=_do,
        )
        return {"run": _public_run(run, id)}

    @app.post(f"{API}/project/render/review", include_in_schema=False)
    @guarded
    def render_review_route(id: str, request: Request, body: dict = Body(default={})):
        """Score one or all rendered chapters with multimodal Gemini Decision (works on CPU Workshop or GPU Studio)."""
        owner = owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        rt = services.runtime()
        scene_id = str(body.get("scene_id") or "").strip() or None
        auto_flag = bool(body.get("auto_flag", True))
        api_key = str((body.get("writer") or {}).get("gemini_api_key") or body.get("gemini_api_key") or "")

        indices = _resolve_scene_indices(proj, scene_id, require_match=True)
        tl = podcast_schema.compute_timeline(proj, pdir)
        rendered_ids = {row["scene_id"] for row in tl["scenes"] if row.get("rendered_stems")}
        targets = [idx for idx in indices if proj["scenes"][idx]["scene_id"] in rendered_ids]
        if not targets:
            raise H3Error("Render at least one chapter in Step 3 before scoring with Gemini Decision.")

        preset_a: Path | None = None
        preset_b: Path | None = None
        try:
            if proj["speakers"]["host_a"].get("preset_id"):
                preset_a = podcast_speakers.resolve_preset_audio(proj["speakers"]["host_a"]["preset_id"], rt)
        except Exception:
            preset_a = None
        try:
            if proj["speakers"]["host_b"].get("preset_id"):
                preset_b = podcast_speakers.resolve_preset_audio(proj["speakers"]["host_b"]["preset_id"], rt)
        except Exception:
            preset_b = None

        reviews: dict[str, dict[str, Any]] = {}
        with owner_context(owner), tempfile.TemporaryDirectory(prefix="pod-rev-refs-") as ref_tmp:
            shared_refs = podcast_decision.prepare_speaker_ref_snippets(preset_a, preset_b, Path(ref_tmp))
            tier = decisions.load_decision_settings().tier
            max_workers = 1 if (tier == decisions.TIER_FREE and len(targets) > 2) else min(3, len(targets))
            if max_workers <= 1:
                for idx in targets:
                    sid = proj["scenes"][idx]["scene_id"]
                    reviews[sid] = podcast_decision.evaluate_chapter_take(
                        proj,
                        pdir,
                        idx,
                        preset_a_path=preset_a,
                        preset_b_path=preset_b,
                        preencoded_refs=shared_refs,
                        api_key=api_key,
                        require_key=True,
                    )
            else:
                from concurrent.futures import ThreadPoolExecutor
                import contextvars

                def _eval_idx(ch_idx: int) -> tuple[str, dict[str, Any]]:
                    ch_sid = proj["scenes"][ch_idx]["scene_id"]
                    return ch_sid, podcast_decision.evaluate_chapter_take(
                        proj,
                        pdir,
                        ch_idx,
                        preset_a_path=preset_a,
                        preset_b_path=preset_b,
                        preencoded_refs=shared_refs,
                        api_key=api_key,
                        require_key=True,
                    )

                with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pod-ch-rev") as rev_pool:
                    futs = [rev_pool.submit(contextvars.copy_context().run, _eval_idx, idx) for idx in targets]
                    for fut in futs:
                        ch_sid, ch_verdict = fut.result()
                        reviews[ch_sid] = ch_verdict

        def apply_reviews(latest: dict[str, Any]) -> None:
            for sc in latest["scenes"]:
                verdict = reviews.get(sc["scene_id"])
                if verdict is not None:
                    sc["decision"] = verdict
                    if auto_flag:
                        sc["needs_retake"] = not bool(verdict.get("pass", True))

        st.edit(id, apply_reviews)
        flagged = [sid for sid, v in reviews.items() if not v.get("pass", True)]
        avg = int(round(sum(int(v.get("score") or 0) for v in reviews.values()) / max(1, len(reviews))))
        summary = (
            f"Gemini Decision scored {len(reviews)} chapter(s) (avg {avg}/100)"
            + (f" · flagged {len(flagged)} for retake ({', '.join(flagged)})." if flagged else " · all passed.")
        )
        return {
            **project_payload(owner, id),
            "reviews": reviews,
            "status": summary,
        }

    @app.post(f"{API}/project/scene/restore_take", include_in_schema=False)
    @guarded
    def restore_take_route(id: str, request: Request, body: dict = Body(...)):
        """Reversibly swap an archived chapter take back to the active Host A / Host B stems."""
        owner = owner_of(request)
        st = store()
        pdir = st.project_dir(id)
        scene_id = str(body.get("scene_id") or "").strip()
        take_id = str(body.get("take_id") or "").strip()
        if not scene_id or not take_id:
            raise H3Error("Provide both scene_id and take_id to restore an archived take.")
        restored_info: dict[str, Any] = {}

        def _restore(proj: dict[str, Any]) -> None:
            indices = _resolve_scene_indices(proj, scene_id, require_match=True)
            idx = indices[0]
            restored = podcast_schema.restore_scene_take(proj, pdir, idx, take_id)
            restored_info.update(restored)
            sc = proj["scenes"][idx]
            if any(podcast_schema.resolve_project_file(pdir, c["file"]).is_file() for c in sc.get("sfx_cues") or []):
                post.composite_scene_sfx(proj, pdir, idx)

        st.edit(id, _restore)
        _persist_podcast_volume()
        return {
            **project_payload(owner, id),
            "restored_take_id": take_id,
            "status": f"Restored archived take {take_id} for {scene_id} (previous active take saved to history).",
        }

    @app.post(f"{API}/project/scene/pin_take", include_in_schema=False)
    @guarded
    def pin_take_route(id: str, request: Request, body: dict = Body(...)):
        """Pin or unpin the active take or an archived take so it is never auto-pruned on regeneration."""
        owner = owner_of(request)
        st = store()
        pdir = st.project_dir(id)
        scene_id = str(body.get("scene_id") or "").strip()
        take_id = str(body.get("take_id") or "").strip() or None
        if not scene_id:
            raise H3Error("Provide scene_id to pin or unpin a take.")
        if "pinned" not in body:
            raise H3Error("Provide boolean 'pinned' field.")
        pinned = bool(body.get("pinned"))

        def _pin(proj: dict[str, Any]) -> None:
            indices = _resolve_scene_indices(proj, scene_id, require_match=True)
            idx = indices[0]
            if not take_id:
                sc = proj["scenes"][idx]
                a_ok = podcast_schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"]).is_file()
                b_ok = podcast_schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"]).is_file()
                if not (a_ok and b_ok):
                    raise H3Error(f"Render stems for {scene_id} before pinning the active take.")
            podcast_schema.set_scene_take_pinned(proj, idx, take_id=take_id, pinned=pinned)

        st.edit(id, _pin)
        if take_id:
            status = (
                f"Secured take {take_id} for {scene_id} (pinned; will not be auto-pruned)."
                if pinned
                else f"Unpinned take {take_id} for {scene_id}."
            )
        else:
            status = (
                f"Secured active take for {scene_id} (will stay pinned in history on regeneration)."
                if pinned
                else f"Unpinned active take for {scene_id}."
            )
        return {
            **project_payload(owner, id),
            "scene_id": scene_id,
            "take_id": take_id,
            "pinned": pinned,
            "status": status,
        }

    @app.post(f"{API}/project/auto-produce", include_in_schema=False)
    @guarded
    def auto_produce_route(id: str, request: Request, body: dict = Body(default={})):
        """Hands-free multi-stage pipeline: Voices -> Render -> Align -> Auto-Cut -> SFX -> 4-Bus Mix."""
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj_snap = st.load(id)
        _require_haru_target(proj_snap, "Auto-Produce")

        opt_voices = bool(body.get("synthesize_voices", True))
        opt_qc = bool(body.get("auto_qc", True))
        opt_align = bool(body.get("align_words", True))
        opt_auto_cut = bool(body.get("auto_cut", False))
        opt_sfx = bool(body.get("include_sfx", True))
        opt_mix = bool(body.get("build_mix", True))
        writer_kw = _writer_kwargs(body)

        def _do(active_run: PageRun):
            completed_steps: list[str] = []
            cur = st.load(id)
            pdir = st.project_dir(id)

            # 1. Script generation if episode has no chapters yet and has topic/draft notes.
            if not (cur.get("scenes") or []):
                topic = str(cur.get("topic_or_draft") or "").strip()
                if not topic:
                    raise H3Error("Add chapters or enter a topic/draft in Step 1 before running Auto-Produce.")
                _set_run_progress(active_run.id, stage="1/6 · Planning script", current=0, total=6, percent=5)
                active_run.status = "Planning podcast chapters & host briefs…"
                yield active_run.status
                with owner_context(owner):
                    res = planner.generate_script_scenes(**_script_options({}, cur), **writer_kw)

                def _apply_plan(latest: dict[str, Any]) -> None:
                    if res.get("title"):
                        latest["title"] = res["title"]
                    if res.get("relationship"):
                        latest["relationship"] = res["relationship"]
                    _apply_parsed_speakers(latest, res.get("speakers"))
                    latest["scenes"] = res["scenes"]

                st.edit(id, _apply_plan)
                active_run.revision += 1
                completed_steps.append(f"Planned {len(res['scenes'])} chapters")
                cur = st.load(id)

            # 2. Voice Design for missing host presets (local GPU & non-cloud backends only).
            is_cloud = podcast_schema.is_cloud_serving_backend((cur.get("serving") or {}).get("backend"))
            missing_roles = [
                r for r in ("host_a", "host_b")
                if not str((cur.get("speakers") or {}).get(r, {}).get("preset_id") or "").strip()
            ]
            if opt_voices and missing_roles and not is_cloud and supports_local_gpu("voice_design"):
                targets = _build_design_targets(cur, {"only_missing": True}, "both")
                _set_run_progress(active_run.id, stage="2/6 · Voice Design", current=1, total=6, percent=15)
                try:
                    for item in targets:
                        if active_run.stop_requested:
                            return
                        active_run.status = f"Synthesizing missing voice for {item['name']}…"
                        yield active_run.status
                        preset, _prepared = podcast_speakers.design_and_save_preset(
                            name=item["name"],
                            description=item["description"],
                            preview_text=item["preview_text"],
                            runtime=services.runtime(),
                            engine=shared_vd.ENGINE_QWEN,
                            language=item["language"],
                            group="Podcast",
                            free_gpu=services.free_gpu,
                            hf_token=services.hf_token(),
                            unload_after=False,
                            report=lambda m: setattr(active_run, "status", m),
                        )

                        def _bind_voice(latest: dict[str, Any], t=item, saved=preset) -> None:
                            spk = latest["speakers"][t["role"]]
                            spk["preset_id"] = saved.key
                            spk["name"] = saved.name

                        st.edit(id, _bind_voice)
                        active_run.revision += 1
                finally:
                    audio_tools.stop()
                completed_steps.append(f"Synthesized {len(targets)} voice(s)")
                cur = st.load(id)

            # 3. Render pending / flagged dual-stem chapters.
            if active_run.stop_requested:
                return
            tl = podcast_schema.compute_timeline(cur, pdir)
            tl_by_id = {row["scene_id"]: row for row in tl["scenes"]}
            pending_indices = [
                idx for idx, sc in enumerate(cur["scenes"])
                if not tl_by_id.get(sc["scene_id"], {}).get("rendered_stems") or bool(sc.get("needs_retake"))
            ]
            if pending_indices:
                _set_run_progress(active_run.id, stage="3/6 · Dual-Stem Render", current=2, total=6, percent=30)
                active_run.status = f"Rendering {len(pending_indices)} pending chapter(s)…"
                yield active_run.status

                def _on_scene_done(idx: int, res: dict[str, Any]) -> None:
                    sid = res["scene_id"]
                    fallback_sc = cur["scenes"][idx]

                    def _apply_rendered(latest: dict[str, Any]) -> None:
                        target = next((s for s in latest["scenes"] if s["scene_id"] == sid), None)
                        if target is not None:
                            target["duration_samples"] = res["duration_samples"]
                            target["target_duration_s"] = res.get("target_duration_s", fallback_sc["target_duration_s"])
                            target["guidance_scale"] = res.get("guidance_scale", fallback_sc["guidance_scale"])
                            target["director_tweak"] = res.get("director_tweak", fallback_sc["director_tweak"])
                            podcast_schema.reset_take_analysis(target)
                            target["needs_retake"] = bool(res.get("needs_retake", False))
                            if isinstance(res.get("decision"), dict):
                                target["decision"] = res["decision"]
                            if isinstance(res.get("take_history"), list):
                                target["take_history"] = res["take_history"]
                            if isinstance(res.get("render_transcript"), dict):
                                target["render_transcript"] = res["render_transcript"]

                    st.edit(id, _apply_rendered)
                    active_run.revision += 1

                haru_serving.render_dual_stem_scenes_batch(
                    cur,
                    pdir,
                    pending_indices,
                    services.runtime(),
                    free_gpu=services.free_gpu,
                    hf_token=services.hf_token(),
                    auto_qc=opt_qc,
                    on_scene_done=_on_scene_done,
                    on_progress=lambda info: _set_run_progress(
                        active_run.id,
                        stage=f"3/6 · {info.get('stage') or 'Rendering'}",
                        current=info.get("current"),
                        total=info.get("total"),
                        percent=30 + int(round((float(info.get("percent") or 0) / 100.0) * 30)),
                        active_scenes=info.get("active_scenes"),
                    ),
                    report=lambda m: setattr(active_run, "status", m),
                )
                completed_steps.append(f"Rendered {len(pending_indices)} chapter(s)")
                cur = st.load(id)

            # 4. Isolated Stem Word Alignment (local GPU).
            if active_run.stop_requested:
                return
            if opt_align and supports_local_gpu("dub_tools"):
                tl = podcast_schema.compute_timeline(cur, pdir)
                tl_by_id = {row["scene_id"]: row for row in tl["scenes"]}
                align_indices = [
                    idx for idx, sc in enumerate(cur["scenes"])
                    if tl_by_id.get(sc["scene_id"], {}).get("needs_align")
                ]
                if align_indices:
                    _set_run_progress(active_run.id, stage="4/6 · Stem Alignment", current=3, total=6, percent=65)
                    for step_num, idx in enumerate(align_indices, start=1):
                        if active_run.stop_requested:
                            return
                        sid = cur["scenes"][idx]["scene_id"]
                        active_run.status = f"Aligning isolated stems for {sid} ({step_num}/{len(align_indices)})…"
                        yield active_run.status
                        words = post.align_scene_stems(
                            cur,
                            pdir,
                            idx,
                            services.runtime(),
                            engine=audio_transcribe.ASR_QWEN3,
                            free_gpu=services.free_gpu,
                            hf_token=services.hf_token(),
                            report=lambda m: setattr(active_run, "status", m),
                        )
                        sig = podcast_schema.scene_stems_signature(pdir, cur["scenes"][idx])

                        def _apply_words(latest: dict[str, Any], target_sid=sid, aligned=words, s=sig) -> None:
                            target = next((x for x in latest["scenes"] if x["scene_id"] == target_sid), None)
                            if target is not None:
                                target["words"] = aligned
                                target["aligned_stems_sig"] = s

                        st.edit(id, _apply_words)
                        active_run.revision += 1
                    completed_steps.append(f"Aligned {len(align_indices)} chapter(s)")
                    cur = st.load(id)

            # 5. Optional AI Auto-Cut.
            if active_run.stop_requested:
                return
            if opt_auto_cut:
                _set_run_progress(active_run.id, stage="5/6 · AI Auto-Cut", current=4, total=6, percent=75)
                refined_n = 0
                for idx, sc in enumerate(cur["scenes"]):
                    if active_run.stop_requested:
                        return
                    if not (sc.get("words") or []):
                        continue
                    sid = sc["scene_id"]
                    active_run.status = f"Analyzing {sid} for repeats & dead air…"
                    yield active_run.status
                    with owner_context(owner):
                        proposal = podcast_refine.propose_scene_cuts(cur, idx, **writer_kw)
                    cuts = proposal.get("cuts") or []
                    if cuts:
                        def _apply_cuts(latest: dict[str, Any], t_sid=sid, c_list=cuts, c_sum=proposal.get("summary") or "") -> None:
                            t_idx = next((i for i, x in enumerate(latest["scenes"]) if x["scene_id"] == t_sid), None)
                            if t_idx is not None:
                                podcast_refine.apply_scene_cuts(latest, pdir, t_idx, c_list, summary=c_sum)

                        st.edit(id, _apply_cuts)
                        refined_n += 1
                        active_run.revision += 1
                if refined_n:
                    completed_steps.append(f"Auto-Cut {refined_n} chapter(s)")
                cur = st.load(id)

            # 6. Optional Track 3 SFX propose + render.
            if active_run.stop_requested:
                return
            if opt_sfx and supports_local_gpu("stable_audio"):
                total_existing_cues = sum(len(sc.get("sfx_cues") or []) for sc in cur["scenes"])
                if total_existing_cues == 0:
                    _set_run_progress(active_run.id, stage="5/6 · Proposing SFX", current=4, total=6, percent=80)
                    active_run.status = "Proposing adaptive Track 3 SFX cues…"
                    yield active_run.status
                    with owner_context(owner):
                        sfx_res = planner.propose_sfx_cues(cur, **writer_kw)

                    def _apply_sfx(latest: dict[str, Any]) -> None:
                        _apply_scene_sfx_cues(latest, sfx_res["by_scene"])
                        if sfx_res.get("sound_identity"):
                            latest["sfx_identity"] = sfx_res["sound_identity"]

                    st.edit(id, _apply_sfx)
                    active_run.revision += 1
                    cur = st.load(id)

                rendered_motifs: set[str] = set()
                sfx_rendered = 0
                for idx, sc in enumerate(cur["scenes"]):
                    if active_run.stop_requested:
                        return
                    missing = [
                        c for c in (sc.get("sfx_cues") or [])
                        if not podcast_schema.resolve_project_file(pdir, c["file"]).is_file()
                    ]
                    if not missing:
                        continue
                    _set_run_progress(active_run.id, stage=f"5/6 · Rendering SFX ({sc['scene_id']})", current=4, total=6, percent=86)
                    active_run.status = f"Synthesizing {len(missing)} SFX cue(s) for {sc['scene_id']}…"
                    yield active_run.status
                    post.render_scene_sfx_cues(
                        cur,
                        pdir,
                        idx,
                        services.runtime(),
                        only_missing=True,
                        rendered_motifs=rendered_motifs,
                        free_gpu=services.free_gpu,
                        hf_token=services.hf_token(),
                        report=lambda m: setattr(active_run, "status", m),
                    )
                    sfx_rendered += len(missing)
                    active_run.revision += 1
                if sfx_rendered:
                    completed_steps.append(f"Rendered {sfx_rendered} SFX cue(s)")
                cur = st.load(id)

            # 7. Final 4-Bus Mixdown & MP3 pre-warm.
            if active_run.stop_requested:
                return
            if opt_mix:
                tl = podcast_schema.compute_timeline(cur, pdir)
                if tl["scenes"] and all(r.get("rendered_stems") for r in tl["scenes"]):
                    _set_run_progress(active_run.id, stage="6/6 · 4-Bus Master Mix", current=5, total=6, percent=94)
                    active_run.status = "Building 4-Bus Stems & Stereo Master…"
                    yield active_run.status
                    post.build_episode_stems_and_master(cur, pdir)
                    _prepare_mix_mp3s(pdir)
                    completed_steps.append("Built 4-Bus Master")

            _set_run_progress(active_run.id, stage="Auto-Produce complete", current=6, total=6, percent=100, active_scenes=[])
            _persist_podcast_volume()
            active_run.message = (
                "Auto-Produce complete: " + " → ".join(completed_steps) + "."
                if completed_steps
                else "Auto-Produce checked all stages — everything is already up to date."
            )
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="auto_produce",
            family="podcast_auto_produce",
            values=[id],
            status="Starting Auto-Produce pipeline…",
            work_gen=_do,
        )
        return {"run": _public_run(run, id)}

    # --- Step 4: Isolated Stem Alignment & Track 3 SFX ---

    @app.post(f"{API}/project/align", include_in_schema=False)
    @guarded
    def align_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        _require_local_gpu("Isolated stem alignment")
        st = store()
        proj = st.load(id)
        engine = str(body.get("engine") or audio_transcribe.ASR_QWEN3)
        language = str(body.get("language") or "")
        scene_id = body.get("scene_id")
        only_missing = bool(body.get("only_missing", False))
        indices = _resolve_scene_indices(proj, scene_id, require_match=True)
        if not scene_id and only_missing:
            pdir = st.project_dir(id)
            tl = podcast_schema.compute_timeline(proj, pdir)
            tl_by_id = {row["scene_id"]: row for row in tl["scenes"]}
            indices = [
                idx
                for idx in indices
                if tl_by_id.get(proj["scenes"][idx]["scene_id"], {}).get("needs_align")
            ]
            if not indices:
                raise H3Error("All rendered chapters already have up-to-date aligned words.")

        def _do(active_run: PageRun):
            cur = st.load(id)
            pdir = st.project_dir(id)
            total_words = 0
            total_scenes = len(indices)
            for step_num, idx in enumerate(indices, start=1):
                sid = cur["scenes"][idx]["scene_id"]
                _set_run_progress(
                    active_run.id,
                    stage=f"Aligning {sid} ({step_num}/{total_scenes})",
                    current=step_num - 1,
                    total=total_scenes,
                    percent=int(round(((step_num - 1) / float(max(1, total_scenes))) * 100)),
                    active_scenes=[sid],
                )
                active_run.status = f"Aligning isolated stems for {sid} ({step_num}/{total_scenes})…"
                yield active_run.status
                words = post.align_scene_stems(
                    cur,
                    pdir,
                    idx,
                    services.runtime(),
                    engine=engine,
                    language=language,
                    free_gpu=services.free_gpu,
                    hf_token=services.hf_token(),
                    report=lambda m: setattr(active_run, "status", m),
                )
                total_words += len(words)

                aligned_sig = podcast_schema.scene_stems_signature(pdir, cur["scenes"][idx])

                def apply_words(
                    latest: dict[str, Any],
                    target_sid=sid,
                    aligned_words=words,
                    sig=aligned_sig,
                ) -> None:
                    target = next((s for s in latest["scenes"] if s["scene_id"] == target_sid), None)
                    if target is not None:
                        target["words"] = aligned_words
                        target["aligned_stems_sig"] = sig

                st.edit(id, apply_words)
                active_run.revision += 1
                _set_run_progress(
                    active_run.id,
                    stage=f"Aligned {sid} ({step_num}/{total_scenes})",
                    current=step_num,
                    total=total_scenes,
                    percent=int(round((step_num / float(max(1, total_scenes))) * 100)),
                    active_scenes=[],
                )
            active_run.message = f"Aligned {total_words} words across {total_scenes} isolated dual-stem scene(s)."
            _persist_podcast_volume()
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="align",
            family="podcast_align",
            values=[id, scene_id or "all"],
            status=(
                "Aligning isolated stems…"
                if haru_serving.keep_haru_vram_resident()
                else "Evicting Haru and aligning isolated stems…"
            ),
            work_gen=_do,
        )
        return {"run": _public_run(run, id)}

    @app.post(f"{API}/project/refine/propose", include_in_schema=False)
    @guarded
    def refine_propose_route(id: str, request: Request, body: dict = Body(default={})):
        """Analyze one aligned chapter's word timeline with LLM and return reviewable cut/mute proposals."""
        owner = owner_of(request)
        st = store()
        proj_snap = st.load(id)
        scene_id = str(body.get("scene_id") or "").strip()
        if not scene_id:
            raise H3Error("Provide scene_id to analyze cuts for a chapter.")
        idx = _resolve_scene_indices(proj_snap, scene_id, require_match=True)[0]
        with owner_context(owner):
            proposal = podcast_refine.propose_scene_cuts(
                proj_snap,
                idx,
                **_writer_kwargs(body),
            )
        cut_n = len(proposal.get("cuts") or [])
        tok_note = f" (~{proposal.get('estimated_tokens', 0)} tokens)" if proposal.get("estimated_tokens") else ""
        if cut_n > 0:
            status = (
                f"Found {cut_n} suggested edit(s) for {scene_id} "
                f"(-{proposal.get('removed_s', 0.0):.1f}s){tok_note}. Review and click Apply Cuts."
            )
        else:
            status = f"{scene_id} looks clean — no repeats or bad segments detected{tok_note}."
        return {"proposal": proposal, "status": status}

    @app.post(f"{API}/project/refine/apply", include_in_schema=False)
    @guarded
    def refine_apply_route(id: str, request: Request, body: dict = Body(...)):
        """Apply approved AI cuts/mutes to both host stems, remapping words, SFX anchors, and duration."""
        owner = owner_of(request)
        st = store()
        pdir = st.project_dir(id)
        scene_id = str(body.get("scene_id") or "").strip()
        if not scene_id:
            raise H3Error("Provide scene_id to apply cuts.")
        cuts = body.get("cuts")
        if not isinstance(cuts, list) or not cuts:
            raise H3Error("Provide a non-empty list of cuts to apply.")
        summary = str(body.get("summary") or "").strip()
        refine_meta: dict[str, Any] = {}

        def _apply(proj: dict[str, Any]) -> None:
            idx = _resolve_scene_indices(proj, scene_id, require_match=True)[0]
            meta = podcast_refine.apply_scene_cuts(proj, pdir, idx, cuts, summary=summary)
            refine_meta.update(meta)

        st.edit(id, _apply)
        _persist_podcast_volume()
        return {
            **project_payload(owner, id),
            "refine": refine_meta,
            "status": (
                f"Refined {scene_id}: {refine_meta.get('cuts_applied', 0)} edit(s), "
                f"{refine_meta.get('original_duration_s', 0.0):.1f}s → {refine_meta.get('refined_duration_s', 0.0):.1f}s "
                f"(-{refine_meta.get('removed_s', 0.0):.1f}s; raw take saved in Saved Takes)."
            ),
        }

    @app.post(f"{API}/project/refine/auto_all", include_in_schema=False)
    @guarded
    def refine_auto_all_route(id: str, request: Request, body: dict = Body(default={})):
        """Batch-analyze and auto-cut all aligned chapters (non-destructively archiving each raw take)."""
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj_snap = st.load(id)
        pdir = st.project_dir(id)
        scene_id = str(body.get("scene_id") or "").strip() or None
        indices = _resolve_scene_indices(proj_snap, scene_id, require_match=bool(scene_id))
        tl = podcast_schema.compute_timeline(proj_snap, pdir)
        tl_by_id = {row["scene_id"]: row for row in tl["scenes"]}
        eligible = [
            idx
            for idx in indices
            if (proj_snap["scenes"][idx].get("words") or [])
            and tl_by_id.get(proj_snap["scenes"][idx]["scene_id"], {}).get("rendered_stems")
        ]
        if not eligible:
            raise H3Error("Align at least one rendered chapter in Phase A before running AI Auto-Cut.")
        writer_kw = _writer_kwargs(body)

        def _do(active_run: PageRun):
            total_scenes = len(eligible)
            refined_scenes = 0
            total_cuts = 0
            total_removed_s = 0.0
            for step_num, idx in enumerate(eligible, start=1):
                cur = st.load(id)
                if idx >= len(cur["scenes"]):
                    continue
                sid = cur["scenes"][idx]["scene_id"]
                _set_run_progress(
                    active_run.id,
                    stage=f"AI Auto-Cut {sid} ({step_num}/{total_scenes})",
                    current=step_num - 1,
                    total=total_scenes,
                    percent=int(round(((step_num - 1) / float(max(1, total_scenes))) * 100)),
                    active_scenes=[sid],
                )
                active_run.status = f"Analyzing aligned transcript for {sid} ({step_num}/{total_scenes})…"
                yield active_run.status
                with owner_context(owner):
                    proposal = podcast_refine.propose_scene_cuts(cur, idx, **writer_kw)
                proposed_cuts = proposal.get("cuts") or []
                if proposed_cuts:
                    active_run.status = (
                        f"Splicing {len(proposed_cuts)} edit(s) on {sid} "
                        f"(-{proposal.get('removed_s', 0.0):.1f}s)…"
                    )
                    yield active_run.status
                    meta_box: dict[str, Any] = {}

                    def _apply_one(
                        latest: dict[str, Any],
                        target_sid=sid,
                        cut_list=proposed_cuts,
                        cut_sum=proposal.get("summary") or "",
                    ) -> None:
                        t_idx = next(
                            (i for i, s in enumerate(latest["scenes"]) if s["scene_id"] == target_sid),
                            None,
                        )
                        if t_idx is not None:
                            meta_box.update(
                                podcast_refine.apply_scene_cuts(
                                    latest,
                                    pdir,
                                    t_idx,
                                    cut_list,
                                    summary=cut_sum,
                                )
                            )

                    st.edit(id, _apply_one)
                    if meta_box:
                        refined_scenes += 1
                        total_cuts += int(meta_box.get("cuts_applied") or 0)
                        total_removed_s += float(meta_box.get("removed_s") or 0.0)
                        active_run.revision += 1
                _set_run_progress(
                    active_run.id,
                    stage=f"AI Auto-Cut {sid} ({step_num}/{total_scenes})",
                    current=step_num,
                    total=total_scenes,
                    percent=int(round((step_num / float(max(1, total_scenes))) * 100)),
                    active_scenes=[],
                )
            if refined_scenes > 0:
                _persist_podcast_volume()
                active_run.message = (
                    f"AI Auto-Cut refined {refined_scenes}/{total_scenes} chapter(s): "
                    f"{total_cuts} edit(s), -{total_removed_s:.1f}s removed (raw takes archived)."
                )
            else:
                active_run.message = f"Checked {total_scenes} aligned chapter(s) — all looked clean, no cuts needed."
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="refine",
            family="podcast_refine",
            values=[id, scene_id or "all"],
            status="Analyzing aligned chapters for AI Auto-Cut…",
            work_gen=_do,
        )
        return {"run": _public_run(run, id)}

    @app.post(f"{API}/project/sfx/prompt", include_in_schema=False)
    @guarded
    def sfx_prompt_route(id: str, request: Request, body: dict = Body(default={})):
        owner_of(request)
        proj = store().load(id)
        scene_id = str(body.get("scene_id") or "").strip() or None
        profile = str(body.get("profile") or "").strip() or None
        level = str(body.get("level") or "").strip() or None
        target_count = 1 if scene_id else max(1, len(proj.get("scenes") or []))
        resolved = sfx_policy.resolve_sfx_settings(
            proj,
            profile_override=profile,
            level_override=level,
            scene_count=target_count,
        )
        prompt = planner.build_sfx_prompt(proj, scene_id=scene_id, profile=profile, level=level)
        return {
            "prompt": prompt,
            "estimated_tokens": planner.estimate_prompt_tokens(prompt),
            "resolved": resolved,
        }

    @app.post(f"{API}/project/sfx/parse", include_in_schema=False)
    @guarded
    def sfx_parse_route(id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        st = store()
        parsed_meta = planner.parse_sfx_reply_with_meta(str(body.get("reply") or ""), st.load(id))
        by_scene = parsed_meta["by_scene"]
        added = sum(len(cues) for cues in by_scene.values())

        def _apply(proj: dict[str, Any]) -> None:
            _apply_scene_sfx_cues(proj, by_scene)
            if parsed_meta.get("sound_identity"):
                proj["sfx_identity"] = parsed_meta["sound_identity"]

        st.edit(id, _apply)
        return {**project_payload(owner, id), "status": f"Parsed {added} scene-relative Track 3 SFX cue(s)."}

    @app.post(f"{API}/project/sfx/propose", include_in_schema=False)
    @guarded
    def sfx_propose_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()
        proj_snap = st.load(id)
        scene_id = str(body.get("scene_id") or "").strip() or None
        profile = str(body.get("profile") or "").strip() or None
        level = str(body.get("level") or "").strip() or None
        with owner_context(owner):
            res = planner.propose_sfx_cues(
                proj_snap,
                scene_id=scene_id,
                profile=profile,
                level=level,
                **_writer_kwargs(body),
            )

        def _apply(proj: dict[str, Any]) -> None:
            _apply_scene_sfx_cues(proj, res["by_scene"])
            if profile is not None:
                proj.setdefault("sfx_bus", {})["profile"] = sfx_policy.normalize_sfx_profile(profile, allow_auto=True)
            if level is not None:
                proj.setdefault("sfx_bus", {})["level"] = sfx_policy.normalize_sfx_level(level, allow_auto=True)
            if res.get("sound_identity"):
                proj["sfx_identity"] = res["sound_identity"]

        st.edit(id, _apply)
        scope_note = f" for {scene_id}" if scene_id else ""
        resolved = res.get("resolved") or {}
        style_tag = (
            f" {resolved.get('profile_short_label', '')} · {resolved.get('level_short_label', '')}"
            if resolved
            else " broadcast"
        )
        tok_note = f" (~{res.get('estimated_tokens', 0)} prompt tokens)" if res.get("estimated_tokens") else ""
        dec_meta = res.get("decision") if isinstance(res.get("decision"), dict) else None
        dec_note = (
            f" · Decision vetted ({dec_meta.get('dropped', 0)} cue(s) pruned)"
            if dec_meta and dec_meta.get("dropped", 0) > 0
            else (" · Decision vetted" if dec_meta else "")
        )
        return {
            **project_payload(owner, id),
            "estimated_tokens": res.get("estimated_tokens", 0),
            "resolved": resolved,
            "decision": dec_meta,
            "status": f"Proposed {res['count']}{style_tag} SFX cue(s){scope_note}{tok_note}{dec_note}.",
        }

    @app.post(f"{API}/project/sfx/render", include_in_schema=False)
    @guarded
    def sfx_render_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        _require_local_gpu("Track 3 SFX synthesis")
        st = store()
        proj = st.load(id)
        scene_id = body.get("scene_id")
        cue_id = body.get("cue_id")
        only_missing = bool(body.get("only_missing", False))
        indices = _resolve_scene_indices(proj, scene_id)
        if only_missing and not cue_id:
            pdir = st.project_dir(id)
            indices = [
                idx
                for idx in indices
                if any(
                    not podcast_schema.resolve_project_file(pdir, c["file"]).is_file()
                    for c in (proj["scenes"][idx].get("sfx_cues") or [])
                )
            ]
            if not indices:
                raise H3Error("All Track 3 SFX cues are already synthesized.")

        def _do(active_run: PageRun):
            cur = st.load(id)
            pdir = st.project_dir(id)
            total_cues = 0
            for idx in indices:
                cues = cur["scenes"][idx].get("sfx_cues") or []
                for c in cues:
                    if cue_id and c["cue_id"] != str(cue_id):
                        continue
                    if only_missing and not cue_id and podcast_schema.resolve_project_file(pdir, c["file"]).is_file():
                        continue
                    total_cues += 1
            done_cues = 0
            rendered_motifs: set[str] = set()
            for idx in indices:
                sid = cur["scenes"][idx]["scene_id"]
                _set_run_progress(
                    active_run.id,
                    stage=f"Synthesizing SFX · {sid}",
                    current=done_cues,
                    total=max(1, total_cues),
                    percent=int(round((done_cues / float(max(1, total_cues))) * 100)),
                    active_scenes=[sid],
                )

                def _cue_tick(_i: int, _n: int, _c: dict[str, Any], _sid=sid) -> None:
                    nonlocal done_cues
                    done_cues += 1
                    _set_run_progress(
                        active_run.id,
                        stage=f"Synthesizing SFX ({done_cues}/{max(1, total_cues)})",
                        current=done_cues,
                        total=max(1, total_cues),
                        percent=int(round((done_cues / float(max(1, total_cues))) * 100)),
                        active_scenes=[_sid],
                    )

                post.render_scene_sfx_cues(
                    cur,
                    pdir,
                    idx,
                    services.runtime(),
                    cue_id=str(cue_id) if cue_id else None,
                    only_missing=only_missing,
                    rendered_motifs=rendered_motifs,
                    free_gpu=services.free_gpu,
                    hf_token=services.hf_token(),
                    on_cue_done=_cue_tick,
                    report=lambda m: setattr(active_run, "status", m),
                )
                active_run.revision += 1
            _set_run_progress(active_run.id, stage="SFX complete", current=total_cues, total=max(1, total_cues), percent=100, active_scenes=[])
            _persist_podcast_volume()
            active_run.message = "Track 3 SFX stem(s) synthesized and composited."
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="sfx",
            family="podcast_sfx",
            values=[id, scene_id or "all"],
            status="Synthesizing Track 3 SFX cues…",
            work_gen=_do,
        )
        return {"run": _public_run(run, id)}

    @app.post(f"{API}/project/sfx/composite", include_in_schema=False)
    @guarded
    def sfx_composite_route(id: str, request: Request, body: dict = Body(default={})):
        """Instant CPU-only Track 3 recomposite after nudging, muting, or deleting SFX hits."""
        owner = owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        for idx in _resolve_scene_indices(proj, body.get("scene_id")):
            post.composite_scene_sfx(proj, pdir, idx)
        _persist_podcast_volume()
        return {**project_payload(owner, id), "status": "Recomposited isolated Track 3 SFX stem (0 GB VRAM)."}

    # --- Step 5: 3-Bus Mixdown, Audio Streaming, Subtitles & Export Bundle ---

    @app.post(f"{API}/project/mix", include_in_schema=False)
    @guarded
    def mix_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()

        def apply_mix_settings(proj: dict[str, Any]) -> None:
            if "export_sample_rate" in body:
                proj["export_sample_rate"] = int(body["export_sample_rate"])
            if isinstance(body.get("speakers"), dict):
                for role in ("host_a", "host_b"):
                    incoming = body["speakers"].get(role)
                    if isinstance(incoming, dict):
                        for field in ("pan", "volume_db"):
                            if field in incoming:
                                proj["speakers"][role][field] = incoming[field]
            if isinstance(body.get("sfx_bus"), dict):
                for field in ("pan", "gain_db"):
                    if field in body["sfx_bus"]:
                        proj["sfx_bus"][field] = body["sfx_bus"][field]
            if isinstance(body.get("music_bus"), dict):
                for field in ("enabled", "pan", "gain_db", "ducking", "duck_depth_db"):
                    if field in body["music_bus"]:
                        proj.setdefault("music_bus", {})[field] = body["music_bus"][field]

        proj = st.edit(id, apply_mix_settings)
        pdir = st.project_dir(id)
        previous = {sc["scene_id"]: sc["duration_samples"] for sc in proj["scenes"]}
        result = post.build_episode_stems_and_master(proj, pdir)
        _prepare_mix_mp3s(pdir)
        durations = {sc["scene_id"]: sc["duration_samples"] for sc in proj["scenes"]}

        def sync_durations(latest: dict[str, Any]) -> None:
            if post.MASTER not in post.current_mix(latest, pdir):
                raise H3Error("Episode changed while preparing playback. Rebuild the mix.")
            for sc in latest["scenes"]:
                if sc["scene_id"] in durations:
                    sc["duration_samples"] = durations[sc["scene_id"]]

        if previous != durations:
            st.edit(id, sync_durations)
        _persist_podcast_volume()
        payload = project_payload(owner, id)
        if not payload["exports"][post.MASTER]:
            raise H3Error("Episode changed while preparing playback. Rebuild the mix.")
        bus_count = 4 if result.get("track_4_music") else 3
        return {
            **payload,
            "mix": result,
            "status": f"Built {bus_count}-bus stems + stereo master at {result['export_sample_rate'] // 1000} kHz ({result['duration_seconds']:.2f}s).",
        }

    @app.get(f"{API}/project/audio/{{kind}}", include_in_schema=False)
    @guarded
    def stream_audio(
        kind: str,
        id: str,
        request: Request,
        scene_id: str | None = None,
        cue_id: str | None = None,
        take_id: str | None = None,
        format: str = "mp3",
        download: bool = False,
    ):
        owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        mp3_cache = pdir / post.MP3_CACHE_DIR
        with found():
            track = post.MASTER if kind == "master" else kind
            if kind == "music_source":
                src_path = podcast_music.resolve_project_music_file(pdir, proj)
                if src_path is None:
                    raise HTTPException(status_code=404, detail="Background music track not found")
                bus_file = str((proj.get("music_bus") or {}).get("file") or "")
                return _serve_audio(
                    src_path,
                    request=request,
                    fmt=format,
                    cache_dir=mp3_cache,
                    bitrate=post.MP3_STEREO_BITRATE,
                    download_stem="background_music" if download else None,
                    version=bus_file or file_version(src_path),
                    accepted_versions=(podcast_schema.file_signature(src_path), file_version(src_path)),
                )
            if track in post.MIX_TRACKS:
                outputs = post.current_mix(proj, pdir)
                if track not in outputs:
                    raise HTTPException(status_code=404, detail="Build the current episode mix first.")
                src_path = pdir / "export" / f"{track}.wav"
                version = request.query_params.get("v")
                versioned = bool(version and not download and version == _mix_export_stamp(outputs))
                return _serve_audio(
                    src_path,
                    request=request,
                    fmt=format,
                    cache_dir=mp3_cache,
                    bitrate=post.MIX_TRACKS[track],
                    download_stem=track if download else None,
                    require_mp3=bool(version and not download),
                    cache="private, max-age=2592000, immutable" if versioned else "private, no-cache",
                )
            if scene_id:
                sc = next((s for s in proj["scenes"] if s["scene_id"] == scene_id), None)
                if sc is None:
                    raise HTTPException(status_code=404, detail="Scene not found")
                stem_key = {"scene_a": "host_a_wav", "scene_b": "host_b_wav", "scene_sfx": "sfx_wav"}.get(kind)
                if stem_key:
                    if take_id and stem_key in {"host_a_wav", "host_b_wav"}:
                        tk = next((t for t in (sc.get("take_history") or []) if t.get("take_id") == take_id), None)
                        if tk is None:
                            raise HTTPException(status_code=404, detail="Archived take not found")
                        src_path = podcast_schema.resolve_project_file(pdir, tk[stem_key])
                        return _serve_audio(
                            src_path,
                            request=request,
                            fmt=format,
                            cache_dir=mp3_cache,
                            bitrate=post.MP3_MONO_BITRATE,
                            download_stem=f"{sc['scene_id']}_{kind}" if download else None,
                            immutable=not download,
                        )
                    src_path = podcast_schema.resolve_project_file(pdir, sc["stems"][stem_key])
                    expected_ver = (
                        podcast_schema.scene_stems_signature(pdir, sc)
                        if stem_key in {"host_a_wav", "host_b_wav"}
                        else podcast_schema.file_signature(src_path)
                    )
                    return _serve_audio(
                        src_path,
                        request=request,
                        fmt=format,
                        cache_dir=mp3_cache,
                        bitrate=post.MP3_MONO_BITRATE,
                        download_stem=f"{sc['scene_id']}_{kind}" if download else None,
                        version=expected_ver or file_version(src_path),
                        accepted_versions=(
                            podcast_schema.file_signature(src_path),
                            file_version(src_path),
                            str(sc.get("duration_samples") or ""),
                        ),
                    )
                if kind == "cue" and cue_id:
                    cue = next((c for c in sc["sfx_cues"] if c["cue_id"] == cue_id), None)
                    if cue:
                        src_path = podcast_schema.resolve_project_file(pdir, cue["file"])
                        return _serve_audio(
                            src_path,
                            request=request,
                            fmt=format,
                            cache_dir=mp3_cache,
                            bitrate=post.MP3_MONO_BITRATE,
                            download_stem=f"{sc['scene_id']}_{cue['cue_id']}" if download else None,
                            version=podcast_schema.file_signature(src_path) or file_version(src_path),
                            accepted_versions=(file_version(src_path), str(cue.get("file") or "")),
                        )
            raise HTTPException(status_code=404, detail="Audio stem not found")

    @app.post(f"{API}/project/send-to-avatar", include_in_schema=False)
    @guarded
    def send_podcast_to_avatar(request: Request, body: dict = Body(...)):
        from h3_app import vidu_s3

        owner = owner_of(request)
        proj_id = str(body.get("id") or "").strip()
        if not proj_id:
            raise H3Error("Open a Podcast project first.")
        st = store()
        proj = st.load(proj_id)
        pdir = st.project_dir(proj_id)
        track = str(body.get("track") or "host_a").strip().lower()
        scene_id = str(body.get("scene_id") or "").strip() or None
        audio_path: Path | None = None
        label_suffix = "Mix"
        if scene_id:
            sc = next((s for s in proj.get("scenes") or [] if s.get("scene_id") == scene_id), None)
            if sc is None:
                raise H3Error("Selected Podcast scene was not found.")
            stem_key = "host_b_wav" if track == "host_b" else "host_a_wav"
            rel = (sc.get("stems") or {}).get(stem_key)
            if rel:
                audio_path = podcast_schema.resolve_project_file(pdir, rel)
            label_suffix = f"{sc.get('title') or scene_id} · {'Host B' if track == 'host_b' else 'Host A'}"
        else:
            candidates = {
                "host_a": (pdir / "export" / "track_1_host_a.wav", "Host A"),
                "host_b": (pdir / "export" / "track_2_host_b.wav", "Host B"),
                "mix": (pdir / "export" / "podcast_master_stereo.wav", "Master Mix"),
            }
            cand, label_suffix = candidates.get(track, candidates["mix"])
            if cand.stem in post.current_mix(proj, pdir):
                audio_path = cand
        if audio_path is None or not audio_path.is_file():
            raise H3Error("Render or mix the Podcast audio track first before sending to Avatar.")
        title = str(proj.get("title") or proj_id)
        host_name = ""
        if track in {"host_a", "host_b"}:
            host_name = str((proj.get("speakers") or {}).get(track, {}).get("name") or "").strip()
        brief = (
            f"Podcast host {host_name or label_suffix} speaking naturally in a studio setup; "
            "during silent pauses when the co-host speaks, listen attentively with relaxed closed lips and subtle nods."
        )
        vidu_s3.receive_handoff(
            owner,
            audio=str(audio_path),
            label=f"{title} — {host_name or label_suffix}",
            source_kind="podcast",
            direction_brief=brief,
        )
        return {"ok": True, "url": "/avatar/"}

    @app.get(f"{API}/project/subtitles/{{fmt}}", include_in_schema=False)
    @guarded
    def subtitles_route(fmt: str, id: str, request: Request):
        owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        fmt_l = fmt.lower()
        if fmt_l == "ass":
            return PlainTextResponse(
                post.format_overlap_ass(proj, pdir),
                headers={"Content-Disposition": f'attachment; filename="{id}.ass"'},
            )
        if fmt_l == "srt":
            return PlainTextResponse(
                post.format_podcast_srt(proj, pdir),
                headers={"Content-Disposition": f'attachment; filename="{id}.srt"'},
            )
        if fmt_l == "vtt":
            return PlainTextResponse(
                post.format_podcast_vtt(proj, pdir),
                media_type="text/vtt",
                headers={"Content-Disposition": f'attachment; filename="{id}.vtt"'},
            )
        if fmt_l == "json":
            return post.build_words_aligned_json(proj, pdir)
        raise H3Error("Unsupported subtitle format (choose ass, srt, vtt, or json).")

    @app.get(f"{API}/project/export.zip", include_in_schema=False)
    @guarded
    def export_zip_route(id: str, request: Request):
        owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        zip_path = post.build_export_bundle_zip(proj, pdir)
        _persist_podcast_volume()
        return file_response(
            zip_path,
            cache="no-store",
            media_type="application/zip",
            filename=f"{id}_production_bundle.zip",
        )

    # --- Run Polling & Interrupt ---

    @app.get(f"{API}/runs/{{run_id}}", include_in_schema=False)
    @guarded
    def read_run(run_id: str, request: Request):
        owner = owner_of(request)
        with runs.lock:
            run = runs.items.get(run_id)
            if run is None or run.owner != owner:
                raise HTTPException(status_code=404, detail="Run not found")
            data = _public_run(run, run.storyboard_id)
            is_active_render = run.kind == "render" and run.finished_at is None
        vram_snap: dict[str, Any] | None = None
        if is_active_render:
            log = haru_serving.active_server_log_tail(10)
            if log:
                data["log"] = log
            try:
                proj = store().load(run.storyboard_id) if run.storyboard_id else None
            except Exception:
                proj = None
            vram_snap = haru_serving.vram_lifecycle_status(proj)
        return {"run": data, **({"vram": vram_snap} if vram_snap is not None else {})}

    @app.post(f"{API}/runs/{{run_id}}/interrupt", include_in_schema=False)
    @guarded
    def interrupt_run(run_id: str, request: Request):
        owner = owner_of(request)
        with runs.lock:
            run = runs.items.get(run_id)
            if run is None or run.owner != owner:
                raise HTTPException(status_code=404, detail="Run not found")
            run.stop_requested = True
            family = run.family
        if services.interrupt and family:
            interrupt_active_run(request, run, family, services.interrupt)
        return Response(status_code=204)

    # --- Track 4 Background Music & Shared Library Routes ---
    install_music_routes(
        app,
        api=API,
        services=services,
        store=store,
        runs=runs,
        project_payload=project_payload,
        set_run_progress=_set_run_progress,
        public_run=_public_run,
        writer_kwargs=_writer_kwargs,
        serve_audio=_serve_audio,
        prewarm_mix_mp3s=_prepare_mix_mp3s,
        persist_volume=_persist_podcast_volume,
    )

    # --- Virtual Host (`.bcpuppet`) Shared Store & Routes ---
    def avatar_store() -> podcast_avatars.VirtualHostStore:
        return podcast_avatars.VirtualHostStore.for_runtime(services.runtime())

    install_avatar_routes(
        app,
        api=API,
        services=services,
        store=store,
        avatar_store=avatar_store,
        project_payload=project_payload,
        launch_job=launch_job,
        set_run_progress=_set_run_progress,
        public_run=_public_run,
    )

    # --- Live Conversation Simulator Routes ---
    install_live_routes(
        app,
        api=API,
        services=services,
        store=store,
        scenario_store=scenario_store,
        project_payload=project_payload,
        launch_job=launch_job,
        live_manager=live_manager,
        writer_kwargs=_writer_kwargs,
    )
