"""Standalone Podcast Mode FastAPI page (`/podcast/`) and JSON REST API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import queue as std_queue
import tempfile
import threading
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from h3_app import audio_tools
from h3_app.audio import preset_files
from h3_app.audio import speakers as shared_speakers
from h3_app.audio import transcribe as audio_transcribe
from h3_app.audio import voice_design as shared_vd
from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, GEMINI_PROMPT_MODELS, OPENAI_PROMPT_MODELS
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.llm.gemini import owner_context
from h3_app.podcast import haru_serving, live as podcast_live, planner, post
from h3_app.podcast import schema as podcast_schema
from h3_app.podcast import speakers as podcast_speakers
from h3_app.voice_design import LANGUAGES as VOICE_DESIGN_LANGUAGES
from h3_gpu import is_cpu_only

from ..page_routes import PageRun, file_response, found, install_static_page, owner_of, run_job, session_of
from ..page_runs import Runs, guarded

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {
    "app.js": "application/javascript",
    "app.css": "text/css",
}
ROUTE = "/podcast"
API = f"{ROUTE}/api"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB cap for 3 s–3 min voice reference uploads
MAX_RETAINED_LIVE_TAKES = 2


@dataclass(frozen=True)
class PodcastPageServices:
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    hf_token: Callable[[], str | None] = lambda: None
    interrupt: Callable[..., str] | None = None

    @classmethod
    def from_bootstrap(cls, app_services) -> "PodcastPageServices":
        runtime_fn = app_services.engine_deps.runtime_config
        dub_services = getattr(getattr(app_services, "dubbing_actions", None), "services", None)
        free_gpu_fn = getattr(dub_services, "free_gpu", None) or (lambda: None)

        def _hf_token() -> str | None:
            gen_fn = app_services.engine_deps.generation_services
            gen = gen_fn() if callable(gen_fn) else None
            tok = getattr(gen, "hf_token", None)
            return tok() if callable(tok) else (str(tok) if tok else None)

        return cls(
            runtime=runtime_fn,
            free_gpu=free_gpu_fn,
            hf_token=_hf_token,
            interrupt=app_services.interrupt,
        )


def _writer_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    w = body.get("writer") if isinstance(body.get("writer"), dict) else {}
    return {
        "writer_backend": str(w.get("backend") or w.get("prompt_writer_backend") or "Gemini"),
        "gemini_model": str(w.get("gemini_model") or w.get("gemini_prompt_model") or DEFAULT_GEMINI_PROMPT_MODEL),
        "gemini_api_key": str(w.get("gemini_api_key") or ""),
        "openai_model": str(w.get("openai_model") or OPENAI_PROMPT_MODELS[0]),
        "openai_api_key": str(w.get("openai_api_key") or ""),
        "openai_base_url": str(w.get("openai_base_url") or ""),
    }


def install_podcast_page(app: FastAPI, *, services: PodcastPageServices) -> None:
    """Mount `/podcast/` static assets and `/podcast/api/*` endpoints on the FastAPI app."""
    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)
    runs = Runs(busy="A Podcast job is already running for this project.")
    live_lock = threading.RLock()
    live_takes: dict[tuple[str, str], tuple[str, podcast_live.LiveTakeRecord]] = {}
    active_live: dict[str, podcast_live.LiveSimulatorRunner] = {}
    live_sessions: dict[str, tuple[str, str, podcast_live.LiveSimulatorRunner]] = {}

    def _start_run(run: PageRun, work_fn: Callable[[PageRun], None]) -> PageRun:
        def _logged(active_run: PageRun) -> None:
            try:
                work_fn(active_run)
            except Exception as exc:
                print(f"[podcast:{active_run.kind}] ERROR: {exc}", flush=True)
                raise

        return runs.start(run, _logged)

    def store() -> podcast_schema.PodcastStore:
        return podcast_schema.PodcastStore.for_runtime(services.runtime())

    def scenario_store() -> podcast_live.LiveScenarioStore:
        return podcast_live.LiveScenarioStore.for_runtime(services.runtime())

    def project_payload(owner: str, project_id: str) -> dict[str, Any]:
        st = store()
        proj = st.load(project_id)
        pdir = st.project_dir(project_id)
        tl = podcast_schema.compute_timeline(proj, pdir)
        export_dir = pdir / "export"
        exports = {
            "track_1_host_a": (export_dir / "track_1_host_a.wav").is_file(),
            "track_2_host_b": (export_dir / "track_2_host_b.wav").is_file(),
            "track_3_sfx": (export_dir / "track_3_sfx.wav").is_file(),
            "podcast_master_stereo": (export_dir / "podcast_master_stereo.wav").is_file(),
        }
        active = runs.active(owner, project_id)
        with live_lock:
            take = live_takes.get((owner, project_id))
            take_id = take[0] if take and take[1].frames_b else None
        rt = services.runtime()
        return {
            "project": proj,
            "live_take_id": take_id,
            "timeline": tl,
            "exports": exports,
            "vram": haru_serving.vram_lifecycle_status(proj),
            "script_language": podcast_speakers.resolve_project_language(proj),
            "language_warnings": podcast_speakers.check_language_mismatches(proj, rt),
            "active_run": active.public(project_id) if active else None,
        }

    # --- Boot & Project CRUD ---

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner_of(request)
        rt = services.runtime()
        st = store()
        projects = st.list_projects()
        return {
            "gpu": not is_cpu_only(),
            "projects": projects,
            "speakers": podcast_speakers.list_shared_presets(rt),
            "speaker_groups": shared_speakers.list_groups(rt),
            "serving_backends": [
                {"id": "haru_vllm", "label": "vLLM-Omni / haru_vllm (Managed Full-Duplex)", "default_port": 8098},
                {"id": "haru_llama", "label": "haru_llama (GGUF CPU-Split · ~18 GiB)", "default_port": 8097},
            ],
            "haru_models": [
                {"id": "higurashi-ai/Haru-122B-A10B-Preview-NVFP4", "label": "Haru-122B NVFP4 (1 Blackwell 96 GB GPU · haru_vllm)"},
                {"id": "higurashi-ai/Haru-4B", "label": "Haru-4B (1 GPU · ~10 GiB · haru_vllm)"},
                {"id": "higurashi-ai/Haru-122B-A10B-Preview", "label": "Haru-122B BF16 (4×80 GB GPUs · haru_vllm)"},
            ],
            "export_rates": list(podcast_schema.EXPORT_SAMPLE_RATES),
            "languages": [{"code": c, "label": label} for c, label in podcast_schema.PODCAST_LANGUAGES],
            "max_parallel_scenes": podcast_schema.MAX_PARALLEL_SCENES,
            "live_scenarios": scenario_store().list_scenarios(),
            "asr_engines": [{"id": eid, "label": label} for label, eid in audio_transcribe.ASR_ENGINE_CHOICES],
            "voice_design_engines": list(shared_vd.UNIFIED_VOICE_DESIGN_ENGINES),
            "voice_design_languages": list(VOICE_DESIGN_LANGUAGES),
            "writer": {
                "gemini_models": list(GEMINI_PROMPT_MODELS),
                "gemini_model": DEFAULT_GEMINI_PROMPT_MODEL,
                "openai_models": list(OPENAI_PROMPT_MODELS),
            },
            "vram": haru_serving.vram_lifecycle_status(),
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
        is_example = bool(body.get("example", False))
        proj = store().create(title=title, example=is_example)
        return {**project_payload(owner, proj["project_id"]), "projects": store().list_projects()}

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
            for key in ("title", "language", "topic_or_draft", "input_mode", "export_sample_rate"):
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
            if isinstance(body.get("scenes"), list):
                proj["scenes"] = body["scenes"]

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
        with live_lock:
            st.delete(id)
            for _, project_id, runner in live_sessions.values():
                if project_id == id:
                    runner.stop()
            for key in list(live_takes):
                if key[1] == id:
                    del live_takes[key]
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
        source = str(body.get("topic_or_draft") if "topic_or_draft" in body else proj.get("topic_or_draft") or "")
        input_mode = str(body.get("input_mode") or proj.get("input_mode") or "topic")
        lang = str(body.get("language") or proj.get("language") or "auto")
        prompt = planner.build_script_prompt(
            source,
            input_mode=input_mode,
            host_a=proj["speakers"]["host_a"],
            host_b=proj["speakers"]["host_b"],
            scene_count=int(body.get("scene_count") or 4),
            target_seconds=body.get("target_seconds") or podcast_schema.DEFAULT_SCENE_DURATION_S,
            language=lang,
        )
        return {"prompt": prompt}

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
            if incoming.get("name") and not has_bound_preset:
                target["name"] = incoming["name"]
            for field in ("gender", "speaking_style", "voice_description", "preview_text", "voice_language", "backchannels"):
                if incoming.get(field):
                    target[field] = incoming[field]
            applied += 1
        return applied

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
        source = str(body.get("topic_or_draft") if "topic_or_draft" in body else snap.get("topic_or_draft") or "")
        input_mode = str(body.get("input_mode") or snap.get("input_mode") or "topic")
        lang = str(body.get("language") or snap.get("language") or "auto")
        with owner_context(owner):
            res = planner.generate_script_scenes(
                source,
                input_mode=input_mode,
                host_a=snap["speakers"]["host_a"],
                host_b=snap["speakers"]["host_b"],
                scene_count=int(body.get("scene_count") or 4),
                target_seconds=body.get("target_seconds") or podcast_schema.DEFAULT_SCENE_DURATION_S,
                language=lang,
                **_writer_kwargs(body),
            )

        speakers_updated = 0

        def mutate(proj: dict[str, Any]) -> None:
            nonlocal speakers_updated
            if res.get("title") and body.get("apply_title", True):
                proj["title"] = res["title"]
            if "language" in body:
                proj["language"] = body["language"]
            speakers_updated = _apply_parsed_speakers(proj, res.get("speakers"))
            proj["topic_or_draft"] = source
            proj["input_mode"] = input_mode
            proj["scenes"] = res["scenes"]

        replace_script(st, id, mutate)
        spk_note = f" + {speakers_updated} host voice brief(s)" if speakers_updated else ""
        return {
            **project_payload(owner, id),
            "projects": st.list_projects(),
            "status": f"Planned {len(res['scenes'])} scenes{spk_note}. {res.get('status', '')}".strip(),
            "warnings": res.get("warnings") or [],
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

    @app.get(f"{API}/speakers/audio", include_in_schema=False)
    @guarded
    def speaker_audio(key: str, request: Request):
        owner_of(request)
        with found():
            preset = shared_speakers.load_speaker(key, services.runtime())
            return file_response(preset.audio, cache="no-store")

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
        st = store()

        def bind(proj: dict[str, Any]) -> None:
            proj["speakers"][role]["preset_id"] = preset.key
            proj["speakers"][role]["name"] = preset.name
            if description.strip():
                proj["speakers"][role]["speaking_style"] = description.strip()

        st.edit(id, bind)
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
        st = store()
        proj_snap = st.load(id)
        role = str(body.get("role") or "host_a").strip().lower()
        if role not in {"host_a", "host_b", "both"}:
            raise H3Error("Role must be host_a, host_b, or both.")
        engine = str(body.get("engine") or shared_vd.ENGINE_QWEN)
        group = str(body.get("group") or "Podcast")
        only_missing = bool(body.get("only_missing", True))

        targets: list[dict[str, str]] = []
        if role == "both":
            roles_to_run = [r for r in ("host_a", "host_b") if not only_missing or not str(proj_snap["speakers"][r].get("preset_id") or "").strip()]
            if not roles_to_run:
                roles_to_run = ["host_a", "host_b"]
            for r in roles_to_run:
                cfg = proj_snap["speakers"][r]
                nm = str(cfg.get("name") or "").strip()
                desc = str(cfg.get("voice_description") or cfg.get("speaking_style") or "").strip()
                prev = str(cfg.get("preview_text") or "").strip()
                req_lang = str(body.get("language") or cfg.get("voice_language") or "Auto")
                lang = podcast_speakers.voice_design_language_for_text(
                    prev, req_lang, project_language=str(proj_snap.get("language") or "")
                )
                if not nm or not desc or not prev:
                    label = "Host A" if r == "host_a" else "Host B"
                    raise H3Error(f"{label} needs a speaker name, voice description, and preview speech before Voice Design.")
                targets.append({"role": r, "name": nm, "description": desc, "preview_text": prev, "language": lang})
        else:
            cfg = proj_snap["speakers"][role]
            nm = str(body.get("name") if "name" in body else cfg.get("name") or "").strip()
            desc = str(body.get("description") if "description" in body else cfg.get("voice_description") or "").strip()
            prev = str(body.get("preview_text") if "preview_text" in body else cfg.get("preview_text") or "").strip()
            req_lang = str(body.get("language") or cfg.get("voice_language") or "Auto")
            lang = podcast_speakers.voice_design_language_for_text(
                prev, req_lang, project_language=str(proj_snap.get("language") or "")
            )
            if not nm or not desc or not prev:
                raise H3Error("Enter a speaker name, voice description, and preview text.")
            targets.append({"role": role, "name": nm, "description": desc, "preview_text": prev, "language": lang})

        label_summary = " + ".join(t["name"] for t in targets)
        run = PageRun(owner=owner, storyboard_id=id, kind="voice_design", status=f"Synthesizing voice preset ({label_summary})…")

        def work(active_run: PageRun) -> None:
            def _do(*_args):
                summaries: list[str] = []
                try:
                    for idx, item in enumerate(targets, start=1):
                        prefix = f"[{idx}/{len(targets)}] " if len(targets) > 1 else ""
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
                        summaries.append(f"{preset.name} ({prepared.trimmed_seconds:.1f}s)")
                finally:
                    audio_tools.stop()
                active_run.message = (
                    f"Designed & cached {', '.join(summaries)} @ 24 kHz mono; "
                    "Voice Design worker unloaded."
                )
                active_run.status = "Done."
                yield active_run.status

            for msg in run_job(active_run, owner, session, "podcast_voice_design", [id, role, label_summary], _do):
                active_run.status = str(msg)

        _start_run(run, work)
        return {"run": run.public(id)}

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
        cfg = haru_serving.HaruServerConfig.from_project(proj) if proj else None
        evicted = haru_serving.evict_haru_server(config=cfg)
        return {
            "evicted": evicted,
            "vram": haru_serving.vram_lifecycle_status(proj),
            "status": "Haru-122B evicted / offloaded to host RAM." if evicted else "Haru-122B was already idle.",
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

        scene_id = body.get("scene_id")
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

        if scene_id:
            indices = [idx for idx, sc in enumerate(proj["scenes"]) if sc["scene_id"] == scene_id]
            if not indices:
                raise H3Error(f'Scene "{scene_id}" was not found.')
        else:
            indices = list(range(len(proj["scenes"])))

        eff_par = (
            1
            if len(indices) <= 1 or proj["serving"].get("backend") != "haru_vllm"
            else max(1, min(podcast_schema.MAX_PARALLEL_SCENES, parallel_override or int(proj["serving"].get("parallel_scenes") or 2), len(indices)))
        )
        mode_note = f"{eff_par}× parallel" if eff_par > 1 else "sequential"
        run = PageRun(
            owner=owner,
            storyboard_id=id,
            kind="render",
            status=f"Preparing Haru dual-stem render ({len(indices)} chapter(s) · {mode_note})…",
        )

        def work(active_run: PageRun) -> None:
            def _do(*_args):
                cur = st.load(id)
                pdir = st.project_dir(id)
                yield active_run.status

                def _on_done(idx: int, res: dict[str, Any]) -> None:
                    sid = res["scene_id"]
                    rendered_scene = cur["scenes"][idx]

                    def apply_rendered(latest: dict[str, Any]) -> None:
                        target = next((s for s in latest["scenes"] if s["scene_id"] == sid), None)
                        if target is not None:
                            target["duration_samples"] = res["duration_samples"]
                            target["target_duration_s"] = rendered_scene["target_duration_s"]
                            target["guidance_scale"] = rendered_scene["guidance_scale"]
                            target["director_tweak"] = rendered_scene["director_tweak"]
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
                    guidance_scale=float(guidance_override) if guidance_override is not None else None,
                    director_tweak=str(tweak_override) if tweak_override is not None else None,
                    target_duration_s=int(duration_override) if duration_override is not None else None,
                    language_override=language_override,
                    on_scene_done=_on_done,
                    report=lambda m: setattr(active_run, "status", m),
                )
                active_run.message = (
                    f"Rendered {len(indices)} dual-stem chapter(s) ({mode_note}). Downstream offsets rippled automatically."
                )
                active_run.status = "Done."
                yield active_run.status

            for msg in run_job(active_run, owner, session, "podcast_render", [id, scene_id or "all"], _do):
                active_run.status = str(msg)

        _start_run(run, work)
        return {"run": run.public(id)}

    # --- Step 4: Isolated Stem Alignment & Track 3 SFX ---

    @app.post(f"{API}/project/align", include_in_schema=False)
    @guarded
    def align_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj = st.load(id)
        engine = str(body.get("engine") or audio_transcribe.ASR_QWEN3)
        language = str(body.get("language") or "")
        scene_id = body.get("scene_id")
        indices = (
            [idx for idx, sc in enumerate(proj["scenes"]) if sc["scene_id"] == scene_id]
            if scene_id
            else list(range(len(proj["scenes"])))
        )
        if not indices:
            raise H3Error("No matching scenes to align.")

        run = PageRun(
            owner=owner,
            storyboard_id=id,
            kind="align",
            status="Evicting Haru and aligning isolated stems…",
        )

        def work(active_run: PageRun) -> None:
            def _do(*_args):
                cur = st.load(id)
                pdir = st.project_dir(id)
                total_words = 0
                for step_num, idx in enumerate(indices, start=1):
                    sid = cur["scenes"][idx]["scene_id"]
                    active_run.status = f"Aligning isolated stems for {sid} ({step_num}/{len(indices)})…"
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

                    def apply_words(latest: dict[str, Any]) -> None:
                        target = next((s for s in latest["scenes"] if s["scene_id"] == sid), None)
                        if target is not None:
                            target["words"] = words

                    st.edit(id, apply_words)
                    active_run.revision += 1
                active_run.message = f"Aligned {total_words} words across {len(indices)} isolated dual-stem scene(s)."
                active_run.status = "Done."
                yield active_run.status

            for msg in run_job(active_run, owner, session, "podcast_align", [id, scene_id or "all"], _do):
                active_run.status = str(msg)

        _start_run(run, work)
        return {"run": run.public(id)}

    @app.post(f"{API}/project/sfx/prompt", include_in_schema=False)
    @guarded
    def sfx_prompt_route(id: str, request: Request):
        owner_of(request)
        proj = store().load(id)
        return {"prompt": planner.build_sfx_prompt(proj)}

    @app.post(f"{API}/project/sfx/parse", include_in_schema=False)
    @guarded
    def sfx_parse_route(id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        st = store()
        snap = st.load(id)
        by_scene = planner.parse_sfx_reply(str(body.get("reply") or ""), snap)
        added = sum(len(cues) for cues in by_scene.values())

        def apply_cues(proj: dict[str, Any]) -> None:
            for sc in proj["scenes"]:
                cues = by_scene.get(sc["scene_id"])
                if cues is not None:
                    sc["sfx_cues"] = cues

        st.edit(id, apply_cues)
        return {**project_payload(owner, id), "status": f"Parsed {added} scene-relative Track 3 SFX cue(s)."}

    @app.post(f"{API}/project/sfx/propose", include_in_schema=False)
    @guarded
    def sfx_propose_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()
        snap = st.load(id)
        with owner_context(owner):
            res = planner.propose_sfx_cues(snap, **_writer_kwargs(body))

        def apply_cues(proj: dict[str, Any]) -> None:
            for sc in proj["scenes"]:
                cues = res["by_scene"].get(sc["scene_id"])
                if cues is not None:
                    sc["sfx_cues"] = cues

        st.edit(id, apply_cues)
        return {**project_payload(owner, id), "status": f"Proposed {res['count']} sparse scene-relative SFX cue(s)."}

    @app.post(f"{API}/project/sfx/render", include_in_schema=False)
    @guarded
    def sfx_render_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj = st.load(id)
        scene_id = body.get("scene_id")
        cue_id = body.get("cue_id")
        indices = (
            [idx for idx, sc in enumerate(proj["scenes"]) if sc["scene_id"] == scene_id]
            if scene_id
            else list(range(len(proj["scenes"])))
        )
        run = PageRun(owner=owner, storyboard_id=id, kind="sfx", status="Synthesizing Track 3 SFX cues…")

        def work(active_run: PageRun) -> None:
            def _do(*_args):
                cur = st.load(id)
                pdir = st.project_dir(id)
                for idx in indices:
                    post.render_scene_sfx_cues(
                        cur,
                        pdir,
                        idx,
                        services.runtime(),
                        cue_id=str(cue_id) if cue_id else None,
                        free_gpu=services.free_gpu,
                        hf_token=services.hf_token(),
                        report=lambda m: setattr(active_run, "status", m),
                    )
                    active_run.revision += 1
                active_run.message = "Track 3 SFX stem(s) synthesized and composited."
                active_run.status = "Done."
                yield active_run.status

            for msg in run_job(active_run, owner, session, "podcast_sfx", [id, scene_id or "all"], _do):
                active_run.status = str(msg)

        _start_run(run, work)
        return {"run": run.public(id)}

    @app.post(f"{API}/project/sfx/composite", include_in_schema=False)
    @guarded
    def sfx_composite_route(id: str, request: Request, body: dict = Body(default={})):
        """Instant CPU-only Track 3 recomposite after nudging, muting, or deleting SFX hits."""
        owner = owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        scene_id = body.get("scene_id")
        indices = (
            [idx for idx, sc in enumerate(proj["scenes"]) if sc["scene_id"] == scene_id]
            if scene_id
            else list(range(len(proj["scenes"])))
        )
        for idx in indices:
            post.composite_scene_sfx(proj, pdir, idx)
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

        proj = st.edit(id, apply_mix_settings)
        pdir = st.project_dir(id)
        result = post.build_episode_stems_and_master(proj, pdir)
        st.save(proj)
        return {
            **project_payload(owner, id),
            "mix": result,
            "status": f"Built 3-bus stems + stereo master at {result['export_sample_rate'] // 1000} kHz ({result['duration_seconds']:.2f}s).",
        }

    @app.get(f"{API}/project/audio/{{kind}}", include_in_schema=False)
    @guarded
    def stream_audio(kind: str, id: str, request: Request, scene_id: str | None = None, cue_id: str | None = None):
        owner_of(request)
        st = store()
        proj = st.load(id)
        pdir = st.project_dir(id)
        with found():
            export_map = {
                "track_1_host_a": pdir / "export" / "track_1_host_a.wav",
                "track_2_host_b": pdir / "export" / "track_2_host_b.wav",
                "track_3_sfx": pdir / "export" / "track_3_sfx.wav",
                "master": pdir / "export" / "podcast_master_stereo.wav",
            }
            if kind in export_map:
                return file_response(export_map[kind], cache="no-store")
            if scene_id:
                sc = next((s for s in proj["scenes"] if s["scene_id"] == scene_id), None)
                if sc is None:
                    raise HTTPException(status_code=404, detail="Scene not found")
                if kind == "scene_a":
                    return file_response(podcast_schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"]), cache="no-store")
                if kind == "scene_b":
                    return file_response(podcast_schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"]), cache="no-store")
                if kind == "scene_sfx":
                    return file_response(podcast_schema.resolve_project_file(pdir, sc["stems"]["sfx_wav"]), cache="no-store")
                if kind == "cue" and cue_id:
                    cue = next((c for c in sc["sfx_cues"] if c["cue_id"] == cue_id), None)
                    if cue:
                        return file_response(podcast_schema.resolve_project_file(pdir, cue["file"]), cache="no-store")
            raise HTTPException(status_code=404, detail="Audio stem not found")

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
            data = run.public(run.storyboard_id)
            is_active_render = run.kind == "render" and run.finished_at is None
        if is_active_render:
            log = haru_serving.active_server_log_tail(10)
            if log:
                data["log"] = log
        return {"run": data}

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
            services.interrupt(family)
        return Response(status_code=204)

    # --- Live Conversation Simulator (Real-Time Dual-Host Stream + Runtime Hot-Pivot) ---

    def _host_names_for_project(project_id: str | None) -> tuple[str, str]:
        if project_id:
            try:
                proj = store().load(project_id)
                return (
                    str(proj["speakers"]["host_a"].get("name") or "Alex"),
                    str(proj["speakers"]["host_b"].get("name") or "Maya"),
                )
            except Exception:
                pass
        return ("Alex", "Maya")

    @app.get(f"{API}/live/scenarios", include_in_schema=False)
    @guarded
    def list_live_scenarios_route(request: Request):
        owner_of(request)
        return {"scenarios": scenario_store().list_scenarios()}

    @app.post(f"{API}/live/scenarios", include_in_schema=False)
    @guarded
    def create_live_scenario_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        scn_store = scenario_store()
        created = scn_store.create(body)
        return {
            "scenario": created,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Saved live scenario "{created["name"]}".',
        }

    @app.patch(f"{API}/live/scenarios/{{scenario_id}}", include_in_schema=False)
    @guarded
    def update_live_scenario_route(scenario_id: str, request: Request, body: dict = Body(...)):
        owner_of(request)
        scn_store = scenario_store()
        updated = scn_store.update(scenario_id, body)
        return {
            "scenario": updated,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Updated live scenario "{updated["name"]}".',
        }

    @app.delete(f"{API}/live/scenarios/{{scenario_id}}", include_in_schema=False)
    @guarded
    def delete_live_scenario_route(scenario_id: str, request: Request):
        owner_of(request)
        scn_store = scenario_store()
        scn_store.delete(scenario_id)
        return {
            "deleted": scenario_id,
            "scenarios": scn_store.list_scenarios(),
            "status": "Deleted live scenario.",
        }

    @app.post(f"{API}/live/scenarios/reset", include_in_schema=False)
    @guarded
    def reset_live_scenarios_route(request: Request):
        owner_of(request)
        restored = scenario_store().reset_defaults()
        return {
            "scenarios": restored,
            "status": "Restored built-in Live Studio scenarios.",
        }

    @app.post(f"{API}/live/scenarios/prompt", include_in_schema=False)
    @guarded
    def live_scenario_prompt_route(request: Request, id: str | None = None, body: dict = Body(...)):
        owner_of(request)
        name_a, name_b = _host_names_for_project(id)
        prompt = planner.build_live_scenario_prompt(
            str(body.get("topic") or body.get("topic_idea") or ""),
            persona_hint=str(body.get("persona_hint") or body.get("personas") or ""),
            background_hint=str(body.get("background_hint") or body.get("background") or ""),
            language=str(body.get("language") or "auto"),
            host_a_name=name_a,
            host_b_name=name_b,
        )
        return {"prompt": prompt}

    @app.post(f"{API}/live/scenarios/parse", include_in_schema=False)
    @guarded
    def live_scenario_parse_route(request: Request, id: str | None = None, body: dict = Body(...)):
        owner_of(request)
        name_a, name_b = _host_names_for_project(id)
        parsed = planner.parse_live_scenario_reply(
            str(body.get("reply") or ""),
            fallback_language=str(body.get("language") or "auto"),
            host_a_name=name_a,
            host_b_name=name_b,
        )
        scn_store = scenario_store()
        created = scn_store.create(parsed)
        return {
            "scenario": created,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Parsed & saved live scenario "{created["name"]}".',
        }

    @app.post(f"{API}/live/scenarios/generate", include_in_schema=False)
    @guarded
    def live_scenario_generate_route(request: Request, id: str | None = None, body: dict = Body(...)):
        owner = owner_of(request)
        name_a, name_b = _host_names_for_project(id)
        with owner_context(owner):
            generated = planner.generate_live_scenario(
                str(body.get("topic") or body.get("topic_idea") or ""),
                persona_hint=str(body.get("persona_hint") or body.get("personas") or ""),
                background_hint=str(body.get("background_hint") or body.get("background") or ""),
                language=str(body.get("language") or "auto"),
                host_a_name=name_a,
                host_b_name=name_b,
                **_writer_kwargs(body),
            )
        scn_store = scenario_store()
        created = scn_store.create(generated)
        return {
            "scenario": created,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Generated & saved live scenario "{created["name"]}".',
        }

    @app.post(f"{API}/live/prepare", include_in_schema=False)
    @guarded
    def live_prepare_route(id: str, request: Request):
        owner = owner_of(request)
        session = session_of(request)
        st = store()
        proj = st.load(id)
        # Validate both speaker presets before warming up Haru.
        podcast_speakers.resolve_preset_audio(proj["speakers"]["host_a"].get("preset_id") or "", services.runtime())
        podcast_speakers.resolve_preset_audio(proj["speakers"]["host_b"].get("preset_id") or "", services.runtime())

        cfg = haru_serving.HaruServerConfig.from_project(proj)
        srv = haru_serving.shared_haru_server(services.runtime(), cfg)
        if srv.healthy(timeout=1.0) and not srv.sleeping:
            return {"ready": True, "vram": haru_serving.vram_lifecycle_status(proj)}

        run = PageRun(owner=owner, storyboard_id=id, kind="render", status="Preparing Haru for Live Simulator…")

        def work(active_run: PageRun) -> None:
            def _do(*_args):
                srv.ensure_ready(
                    services.free_gpu,
                    hf_token=services.hf_token(),
                    report=lambda m: setattr(active_run, "status", m),
                )
                active_run.message = "Haru server is warm and ready for Live Simulator."
                active_run.status = "Done."
                yield active_run.status

            for msg in run_job(active_run, owner, session, "podcast_haru", [id, "live_prepare"], _do):
                active_run.status = str(msg)

        _start_run(run, work)
        return {"ready": False, "run": run.public(id)}

    @app.post(f"{API}/live/save", include_in_schema=False)
    @guarded
    def live_save_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        with live_lock:
            entry = live_takes.get((owner, id))
            if entry is None:
                raise H3Error("No recorded live session found for this project yet. Go Live first.")
            sid, rec = entry
            if body.get("session_id") and body["session_id"] != sid:
                raise H3Error("The selected live take has been replaced. Reload the project.")
            snapshot = podcast_live.LiveTakeRecord(
                project_id=rec.project_id,
                title=rec.title,
                direction=rec.direction,
                frames_a=list(rec.frames_a),
                frames_b=list(rec.frames_b),
                transcript_log=list(rec.transcript_log),
                pivots=list(rec.pivots),
            )
        saved = podcast_live.save_live_take_to_project(
            store(),
            id,
            snapshot,
            chapter_title=str(body.get("title") or "").strip(),
        )
        with live_lock:
            if sid not in live_sessions and live_takes.get((owner, id)) is entry:
                del live_takes[(owner, id)]
        return {
            **project_payload(owner, id),
            "projects": store().list_projects(),
            "saved_scene_id": saved["scene_id"],
            "status": f"Saved live recording as {saved['scene_id']} ({saved['duration_s']:.1f}s isolated dual stems).",
        }

    @app.get(f"{API}/live/stream.mp3", include_in_schema=False)
    async def live_stream_mp3_route(id: str, sid: str, request: Request):
        owner = owner_of(request)
        with live_lock:
            entry = live_sessions.get(sid)
        if entry is None or entry[0] != owner or entry[1] != id:
            raise HTTPException(status_code=404, detail="Live MP3 stream not found")
        runner = entry[2]
        sub_q = runner.subscribe_mp3()

        async def _iter_mp3():
            loop = asyncio.get_running_loop()
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        chunk = await loop.run_in_executor(None, lambda: sub_q.get(timeout=0.5))
                    except std_queue.Empty:
                        if runner.stop_event.is_set():
                            break
                        continue
                    if chunk is None:
                        break
                    yield chunk
            finally:
                runner.unsubscribe_mp3(sub_q)

        return StreamingResponse(
            _iter_mp3(),
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket(f"{API}/live/ws")
    async def live_ws_route(ws: WebSocket, id: str):
        try:
            owner = owner_of(ws)
        except Exception:
            await ws.close(code=1008, reason="Unauthorized")
            return
        await ws.accept()
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=256)
        runner: podcast_live.LiveSimulatorRunner | None = None
        worker_thread: threading.Thread | None = None

        def _enqueue(kind: str, payload: Any) -> None:
            def _put() -> None:
                if out_q.full():
                    # Never drop MP3 audio bytes or control events; only shed stale frame meter JSON if backlogged.
                    if kind == "json" and isinstance(payload, dict) and payload.get("type") == "frame":
                        return
                    try:
                        out_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    out_q.put_nowait((kind, payload))
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_put)

        def _push(ev: dict[str, Any] | None) -> None:
            if ev is None:
                _enqueue("eof", None)
            else:
                _enqueue("json", ev)

        def _push_audio(chunk: bytes) -> None:
            _enqueue("bytes", chunk)

        try:
            init_msg = await ws.receive_json()
            if init_msg.get("type") != "start":
                await ws.send_json({"type": "error", "error": "Expected initial 'start' message."})
                await ws.close(code=1003)
                return

            st = store()
            proj = st.load(id)
            rt = services.runtime()
            default_dir = podcast_live.LiveDirection(
                topic=str(proj.get("topic_or_draft") or proj.get("title") or ""),
                background="",
                persona_a=str(proj["speakers"]["host_a"].get("speaking_style") or ""),
                persona_b=str(proj["speakers"]["host_b"].get("speaking_style") or ""),
                first_speaker="host_a",
            )
            direction = podcast_live.LiveDirection.from_dict(init_msg, fallback=default_dir)
            pace_rt = bool(init_msg.get("pace_realtime", True))
            max_ticks = int(init_msg["max_ticks"]) if init_msg.get("max_ticks") is not None else None
            transport = str(init_msg.get("audio_transport") or "ws_mp3").strip().lower()
            audio_mode = "pcm16" if transport == "pcm16" else "mp3"
            bitrate_kbps = int(init_msg.get("bitrate_kbps") or podcast_live.LIVE_MP3_BITRATE_KBPS)

            runner = podcast_live.LiveSimulatorRunner(
                proj,
                rt,
                direction,
                on_event=_push,
                on_audio_chunk=_push_audio if transport == "ws_mp3" else None,
                audio_mode=audio_mode,
                bitrate_kbps=bitrate_kbps,
                vol_a=float(init_msg.get("vol_a", 1.0)),
                vol_b=float(init_msg.get("vol_b", 1.0)),
                mute_a=bool(init_msg.get("mute_a", False)),
                mute_b=bool(init_msg.get("mute_b", False)),
                anti_loop=bool(init_msg.get("anti_loop", True)),
            )
            with live_lock:
                st.load(id)  # Deletion may have completed during runner setup.
                # Stop any previous live runner on this server so Haru's 2 session slots stay free.
                prev = active_live.get("current")
                if prev is not None:
                    prev.stop()
                active_live["current"] = runner
                live_sessions[runner.session_id] = (owner, id, runner)
                key = (owner, id)
                live_takes.pop(key, None)
                if len(live_takes) >= MAX_RETAINED_LIVE_TAKES:
                    del live_takes[next(iter(live_takes))]
                live_takes[key] = (runner.session_id, runner.record)

            def _run_worker() -> None:
                try:
                    assert runner is not None
                    runner.run(pace_realtime=pace_rt, max_ticks=max_ticks)
                except Exception as exc:
                    print(f"[podcast:live] ERROR: {exc}", flush=True)
                    _push({"type": "error", "error": str(exc)})
                finally:
                    _push({"type": "ended", "duration_s": round(runner.record.duration_seconds, 2) if runner else 0.0})
                    _push(None)

            worker_thread = threading.Thread(target=_run_worker, name="podcast-live-sim", daemon=True)
            worker_thread.start()

            async def _sender() -> None:
                while True:
                    kind, payload = await out_q.get()
                    if kind == "eof":
                        break
                    if kind == "bytes":
                        await ws.send_bytes(payload)
                    else:
                        await ws.send_json(payload)

            async def _receiver() -> None:
                assert runner is not None
                while True:
                    msg = await ws.receive_json()
                    mtype = str(msg.get("type") or "")
                    if mtype == "pivot":
                        runner.request_pivot(msg, immediate=bool(msg.get("immediate", False)))
                    elif mtype == "mix":
                        runner.update_mix(
                            vol_a=msg.get("vol_a"),
                            vol_b=msg.get("vol_b"),
                            mute_a=msg.get("mute_a"),
                            mute_b=msg.get("mute_b"),
                        )
                    elif mtype == "config":
                        if "anti_loop" in msg:
                            runner.set_anti_loop(bool(msg["anti_loop"]))
                    elif mtype == "stop":
                        runner.stop()
                        break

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
            print(f"[podcast:live_ws] ERROR: {exc}", flush=True)
            try:
                await ws.send_json({"type": "error", "error": str(exc)})
            except Exception:
                pass
        finally:
            if runner is not None:
                runner.stop()
                with live_lock:
                    if active_live.get("current") is runner:
                        active_live.pop("current", None)
                    live_sessions.pop(runner.session_id, None)
            if worker_thread is not None and worker_thread.is_alive():
                worker_thread.join(timeout=5.0)
            try:
                await ws.close()
            except Exception:
                pass
