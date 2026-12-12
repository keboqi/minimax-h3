"""Standalone Avatar Studio FastAPI page (`/avatar/`) and JSON REST API.

Runs local single-GPU Vidu S3-Avatar (Mini by default, Pro selectable for
H200 / B200 / B300) in Studio and full project preparation in CPU Workshop.
"""

from __future__ import annotations

from h3_app.llm import gemini as _llm_gemini

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from h3_app.catalog import (
    AUDIO_EXTENSIONS,
    DEFAULT_GEMINI_PROMPT_MODEL,
    DEFAULT_OPENAI_PROMPT_MODEL,
    IMAGE_EXTENSIONS,
)
from h3_app import media_review
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.llm.config import is_global_backend, load_llm_settings
from h3_app.media_tools import probe_audio_seconds
from h3_app.prompt_writers.vidu_s3 import enhance_vidu_s3_avatar_prompt
from h3_app.provenance import write_snapshot
from h3_app.realita import run_realita_avatar
from h3_app.workflows.realita import (
    DEFAULT_MODE as REALITA_DEFAULT_MODE,
    DEFAULT_RESOLUTION as REALITA_DEFAULT_RESOLUTION,
    MODE_REF2VA as REALITA_MODE_REF2VA,
    MODE_REFA2V as REALITA_MODE_REFA2V,
    REALITA_ATTRIBUTION_TEXT,
    REALITA_LICENSE_SUMMARY,
    REALITA_MODE_PRESETS,
    REALITA_RESOLUTION_PRESETS,
    normalize_realita_mode,
    normalize_realita_resolution,
)
from h3_app.vidu_s3 import decision as vidu_decision
from h3_app.vidu_s3 import (
    ATTRIBUTION_TEXT,
    AVATAR_SECTIONS,
    DEFAULT_AVATAR_DURATION_S,
    DEFAULT_RESOLUTION,
    DEFAULT_VARIANT,
    FPS,
    LICENSE_SUMMARY,
    MAX_AVATAR_ACTIVE_REFERENCES,
    MAX_AVATAR_DURATION_S,
    MIN_AVATAR_DURATION_S,
    RESOLUTION_PRESETS,
    TASK_AVATAR,
    adopt_project_file,
    clear_draft_cache,
    default_project,
    delete_project,
    draft_cache_stats,
    drafts_dir,
    kv_checkpoint_dir,
    list_projects,
    load_project,
    normalize_avatar_duration,
    normalize_prompt_timeline,
    normalize_reference_timeline,
    normalize_resolution,
    normalize_variant,
    plan_segment_boundaries,
    pop_handoff,
    project_dir,
    record_take,
    refine_avatar,
    remove_draft_artifacts,
    rename_project,
    run_avatar,
    save_project,
    stop as stop_vidu_s3,
    vram_guidance,
)
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

from ..job_bindings import owned_generation
from ..page_fields import global_llm_summary, library_items, library_source, spool_upload
from ..page_routes import (
    PageRun,
    commit_shared_volume,
    decode_inline_upload,
    install_agent_capabilities,
    install_static_page,
    interrupt_active_run,
    owner_of,
    run_job,
    session_of,
)
from ..page_runs import Runs, guarded

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {
    "app.js": "application/javascript",
    "virtual_hosts.js": "application/javascript",
    "app.css": "text/css",
}
ROUTE = "/avatar"
API = f"{ROUTE}/api"
RUN_KEY = "avatar"


@dataclass(frozen=True)
class AvatarPageServices:
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    hf_token: Callable[[], str | None] = lambda: None
    interrupt: Callable[..., str] | None = None
    library: Callable[[], Any] = lambda: None
    remake: Callable[..., Any] | None = None
    storyboard_handlers: Any = None
    generation_services: Callable[[], Any] | None = None
    gpu: bool = True

    @classmethod
    def from_bootstrap(
        cls,
        app_services,
        *,
        library: Callable[[], Any] = lambda: None,
        remake: Callable[..., Any] | None = None,
        storyboard_handlers: Any = None,
    ) -> "AvatarPageServices":
        runtime_fn = app_services.engine_deps.runtime_config
        dub_services = getattr(getattr(app_services, "dubbing_actions", None), "services", None)
        free_gpu_fn = getattr(dub_services, "free_gpu", None) or (lambda: None)
        gen_services_fn = getattr(app_services.engine_deps, "generation_services", None)
        gpu = bool(getattr(dub_services, "gpu", not is_cpu_only()))

        def _hf_token() -> str | None:
            gen = gen_services_fn() if callable(gen_services_fn) else None
            tok = getattr(gen, "hf_token", None)
            if callable(tok):
                resolved = tok()
                if resolved:
                    return str(resolved)
            elif tok:
                return str(tok)
            from h3_models import resolve_hf_token

            return resolve_hf_token()

        return cls(
            runtime=runtime_fn,
            free_gpu=free_gpu_fn,
            hf_token=_hf_token,
            interrupt=app_services.interrupt,
            library=library,
            remake=remake,
            storyboard_handlers=storyboard_handlers,
            generation_services=gen_services_fn,
            gpu=gpu,
        )


def _workspace_root(runtime: RuntimeConfig) -> Path:
    import os

    store = getattr(JOBS, "store", None)
    db = getattr(store, "database", None)
    if db is not None:
        return Path(db).parent
    env_dir = os.environ.get("H3_WORKSPACE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(runtime.outputs_dir) / ".h3-workspace"


def _slice_audio_segment(src: Path, dest: Path, start: float, duration: float) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        except Exception as exc:
            raise H3Error("ffmpeg is required to slice audio for single-beat testing.") from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-v", "error", "-y",
            "-ss", f"{max(0.0, float(start)):.6f}",
            "-t", f"{max(0.5, float(duration)):.6f}",
            "-i", str(src),
            "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2",
            str(dest),
        ],
        check=True,
    )
    return dest


def _probe_duration(path: Path) -> float | None:
    try:
        dur = probe_audio_seconds(path)
        return float(dur) if dur and dur > 0 else None
    except Exception:
        return None


def _writer_settings(body: dict[str, Any]) -> dict[str, Any]:
    w = body.get("writer") if isinstance(body.get("writer"), dict) else {}
    raw_backend = w.get("backend") or "global"
    cfg = load_llm_settings()
    if is_global_backend(raw_backend):
        return {
            "backend": cfg.backend_name,
            "model": cfg.gemini_model or DEFAULT_GEMINI_PROMPT_MODEL,
            "gemini_key": "",
            "openai_model": cfg.openai_model or DEFAULT_OPENAI_PROMPT_MODEL,
            "openai_key": "",
            "openai_url": cfg.openai_base_url or None,
        }
    return {
        "backend": str(raw_backend),
        "model": str(w.get("model") or cfg.gemini_model or DEFAULT_GEMINI_PROMPT_MODEL),
        "gemini_key": str(w.get("gemini_key") or ""),
        "openai_model": str(w.get("openai_model") or cfg.openai_model or DEFAULT_OPENAI_PROMPT_MODEL),
        "openai_key": str(w.get("openai_key") or ""),
        "openai_url": str(w.get("openai_url") or "") or None,
    }


def _try_isolate_vocals(audio_path: Path, runtime: RuntimeConfig, free_gpu, report) -> Path | None:
    """Optionally separate vocals for singing avatars using the existing dubbing separator."""
    try:
        from h3_app.dubbing import tools as dub_tools

        if report:
            report("Separating vocals for cleaner singing lip-sync…")
        out_dir = Path(runtime.output_dir) / "vidu_s3" / "vocals"
        out_dir.mkdir(parents=True, exist_ok=True)
        stems = dub_tools.separate_vocals(audio_path, out_dir, runtime=runtime, free_gpu=free_gpu)
        vocals = stems.get("vocals") if isinstance(stems, dict) else None
        if vocals and Path(vocals).is_file():
            return Path(vocals)
    except Exception as exc:
        if report:
            report(f"Vocal separation unavailable ({exc}); driving lip-sync from full track.")
    return None


def install_avatar_page(app: FastAPI, *, services: AvatarPageServices) -> None:
    """Mount the `/avatar/` standalone page and `/avatar/api/*` endpoints."""
    runs = Runs(busy="An Avatar generation is already running.")
    granted: dict[str, set[str]] = {}

    def grant(owner: str, path: str | Path) -> str:
        resolved = str(Path(path).resolve())
        granted.setdefault(owner, set()).add(resolved)
        return resolved

    def may_read(owner: str, path: str | None) -> bool:
        if not path:
            return False
        try:
            target = Path(path).resolve()
        except OSError:
            return False
        if not target.is_file():
            return False
        if str(target) in granted.get(owner, ()):
            return True
        runtime = services.runtime()
        owner_root = (_workspace_root(runtime) / "avatar").resolve()
        out_roots = [
            owner_root,
            Path(runtime.output_dir).resolve(),
            Path(runtime.outputs_dir).resolve(),
            Path(runtime.input_dir).resolve(),
        ]
        return any(root == target or root in target.parents for root in out_roots)

    def run_payload(owner: str) -> dict[str, Any] | None:
        run = runs.latest(owner, RUN_KEY)
        return run.public(None) if run is not None else None

    def require_gpu() -> None:
        if not services.gpu or is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)

    def _storyboards_summary(owner: str) -> list[dict[str, Any]]:
        sb = services.storyboard_handlers
        if sb is None or not hasattr(sb, "list_storyboards"):
            return []
        try:
            rows = sb.list_storyboards(owner)
        except Exception:
            return []
        result = []
        for row in rows or ():
            bid = row.get("id")
            if not bid:
                continue
            scenes = []
            try:
                full = sb.open_storyboard(owner, bid)
                for idx, sc in enumerate(full.get("scenes") or (), 1):
                    scenes.append({"id": sc.get("id"), "title": sc.get("title") or f"Scene {idx}", "index": idx})
            except Exception:
                pass
            result.append({"id": bid, "name": row.get("name") or bid, "scenes": scenes})
        return result

    def _adopt_incoming(owner: str) -> dict[str, Any] | None:
        incoming = pop_handoff(owner)
        if not incoming:
            return None
        ws = _workspace_root(services.runtime())
        label = incoming.get("label") or "Avatar Handoff"
        proj = default_project(label)
        proj["source_kind"] = incoming.get("source_kind") or "handoff"
        proj["source_label"] = label
        proj["isolate_vocals"] = bool(incoming.get("isolate_vocals", False))
        proj["direction_brief"] = incoming.get("direction_brief") or ""
        proj["return_storyboard"] = incoming.get("return_storyboard")
        proj = save_project(ws, owner, proj)
        if incoming.get("portrait") and Path(incoming["portrait"]).is_file():
            copied = adopt_project_file(ws, owner, proj["id"], incoming["portrait"], "portrait")
            proj["portrait"] = grant(owner, copied)
        if incoming.get("audio") and Path(incoming["audio"]).is_file():
            copied = adopt_project_file(ws, owner, proj["id"], incoming["audio"], "audio")
            proj["audio"] = grant(owner, copied)
            dur = _probe_duration(copied)
            if dur:
                proj["audio_duration"] = round(dur, 2)
                proj["duration"] = normalize_avatar_duration(min(dur, MAX_AVATAR_DURATION_S))
                proj["prompt_timeline"] = [
                    {"time_range": [a, b], "prompt": ""}
                    for a, b in plan_segment_boundaries(proj["duration"])
                ]
        return save_project(ws, owner, proj)

    def _generate_avatar_job(
        owner: str,
        project_id: str,
        portrait: str,
        audio: str,
        prompt_timeline: list[dict[str, Any]],
        reference_timeline: list[dict[str, Any]],
        duration: float,
        variant: str,
        precision: str,
        resolution: str,
        seed: int,
        isolate_vocals: bool,
        draft: bool = False,
        save_checkpoints: bool = False,
        resume_kv_path: str | None = None,
        resume_draft_latent: str | None = None,
        resume_from_kv_dir: str | None = None,
        partial_label: str | None = None,
    ):
        runtime = services.runtime()
        ws = _workspace_root(runtime)
        resolved_variant = normalize_variant(variant)
        resolved_resolution = normalize_resolution(resolution)
        resolved_duration = normalize_avatar_duration(duration)
        resolved_seed = int(seed if seed is not None else 42)
        is_draft = bool(draft)
        want_checkpoints = bool(save_checkpoints)
        normalized_prompts = normalize_prompt_timeline(prompt_timeline, resolved_duration)
        normalized_refs = normalize_reference_timeline(reference_timeline, resolved_duration)

        driving_audio = Path(audio)
        mux_audio: Path | None = None
        yield None, f"Preparing Vidu S3-Avatar ({resolved_variant.title()})…"
        if isolate_vocals:
            vocals = _try_isolate_vocals(driving_audio, runtime, services.free_gpu, None)
            if vocals is not None:
                mux_audio = driving_audio
                driving_audio = vocals

        if is_draft or want_checkpoints:
            clear_draft_cache(runtime.output_dir, max_age_seconds=7 * 86400)

        out_dir = Path(runtime.output_dir) / "h3"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix_tag = "_draft" if is_draft else ""
        out_path = out_dir / f"vidu_s3_avatar{suffix_tag}_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"
        draft_latent_file = (
            drafts_dir(runtime.output_dir) / f"{out_path.stem}.pt"
            if (is_draft or want_checkpoints)
            else None
        )
        kv_dir_file = (
            kv_checkpoint_dir(runtime.output_dir, out_path.stem)
            if want_checkpoints
            else None
        )

        draft_label = " · Draft 1×" if is_draft else ""
        extra_label = f" · {partial_label}" if partial_label else ""
        yield None, f"Running Vidu S3-Avatar ({resolved_variant.title()} · {resolved_resolution} · {resolved_duration:.1f}s{draft_label}{extra_label})…"
        reply = run_avatar(
            image_path=portrait,
            audio_path=driving_audio,
            mux_audio_path=mux_audio,
            output_path=out_path,
            prompt_timeline=normalized_prompts,
            reference_timeline=normalized_refs,
            duration=resolved_duration,
            variant=resolved_variant,
            precision=precision,
            resolution=resolved_resolution,
            seed=resolved_seed,
            draft=is_draft,
            draft_latent_path=draft_latent_file,
            save_checkpoints=want_checkpoints,
            kv_checkpoint_dir=kv_dir_file,
            resume_kv_path=resume_kv_path,
            resume_draft_latent_path=resume_draft_latent,
            resume_from_kv_dir=resume_from_kv_dir,
            runtime=runtime,
            free_gpu=services.free_gpu,
            hf_token=services.hf_token(),
        )

        saved_latent = str(reply.get("draft_latent") or draft_latent_file) if (is_draft or want_checkpoints) else None
        saved_kv_dir = reply.get("kv_dir")
        saved_kv_ckpts = reply.get("kv_checkpoints")
        write_snapshot(out_path, {
            "family": "Avatar",
            "engine": "Vidu S3-Avatar",
            "attribution": ATTRIBUTION_TEXT,
            "avatar": {
                "project_id": project_id,
                "variant": resolved_variant,
                "precision": precision,
                "resolution": resolved_resolution,
                "duration": resolved_duration,
                "seed": resolved_seed,
                "draft": is_draft,
                "draft_latent": saved_latent,
                "kv_dir": saved_kv_dir,
                "partial_label": partial_label,
                "segments": len(normalized_prompts),
                "reference_events": len(normalized_refs),
                "isolated_vocals": bool(mux_audio is not None),
                "width": reply.get("width"),
                "height": reply.get("height"),
                "fps": reply.get("fps", FPS),
            },
        })
        record_take(
            ws,
            owner,
            project_id,
            video_path=out_path,
            variant=resolved_variant,
            resolution=resolved_resolution,
            duration=resolved_duration,
            seed=resolved_seed,
            width=int(reply.get("width") or 0),
            height=int(reply.get("height") or 0),
            draft=is_draft,
            draft_latent=saved_latent,
            kv_dir=saved_kv_dir,
            kv_checkpoints=saved_kv_ckpts,
            partial_label=partial_label,
        )
        grant(owner, out_path)
        vidu_decision.schedule_avatar_review(
            out_path,
            portrait_path=portrait,
            audio_path=audio,
            prompt_timeline=normalized_prompts,
            reference_timeline=normalized_refs,
        )
        done_msg = f"Vidu S3-Avatar ({resolved_variant.title()}{draft_label}{extra_label}) finished · {ATTRIBUTION_TEXT}"
        if is_draft:
            done_msg += " · latent cached (click Refine to 2× HD)"
        yield str(out_path), done_msg

    def _refine_avatar_job(
        owner: str,
        project_id: str,
        source_take_id: str,
        draft_latent: str,
        variant: str,
        resolution: str,
        duration: float,
        seed: int,
        kv_dir: str | None = None,
        auto_clean: bool = True,
    ):
        runtime = services.runtime()
        ws = _workspace_root(runtime)
        latent_path = Path(draft_latent)
        if not latent_path.is_file():
            raise H3Error("The cached Avatar draft latent file was removed. Re-run Draft to regenerate it.")
        out_dir = Path(runtime.output_dir) / "h3"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"vidu_s3_avatar_refined_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"

        yield None, f"Refining Avatar draft to 2× HD ({resolution} · skipping Backbone)…"
        reply = refine_avatar(
            draft_latent_path=latent_path,
            output_path=out_path,
            seed=seed,
            variant=variant,
            runtime=runtime,
            free_gpu=services.free_gpu,
            hf_token=services.hf_token(),
        )
        write_snapshot(out_path, {
            "family": "Avatar",
            "engine": "Vidu S3-Avatar",
            "attribution": ATTRIBUTION_TEXT,
            "avatar": {
                "project_id": project_id,
                "variant": variant,
                "resolution": resolution,
                "duration": duration,
                "seed": seed,
                "draft": False,
                "refined_from": source_take_id,
                "width": reply.get("width"),
                "height": reply.get("height"),
                "fps": reply.get("fps", FPS),
            },
        })
        record_take(
            ws,
            owner,
            project_id,
            video_path=out_path,
            variant=variant,
            resolution=resolution,
            duration=duration,
            seed=seed,
            width=int(reply.get("width") or 0),
            height=int(reply.get("height") or 0),
            draft=False,
            refined_from=source_take_id,
        )
        try:
            proj_meta = load_project(ws, owner, project_id)
        except Exception:
            proj_meta = {}
        if auto_clean:
            remove_draft_artifacts(runtime.output_dir, draft_latent=latent_path, kv_dir=kv_dir)
            try:
                proj = load_project(ws, owner, project_id)
                for take in proj.get("takes") or ():
                    if take.get("id") == source_take_id:
                        take.pop("draft_latent", None)
                        take.pop("kv_dir", None)
                        take.pop("kv_checkpoints", None)
                save_project(ws, owner, proj)
            except Exception:
                pass
        grant(owner, out_path)
        vidu_decision.schedule_avatar_review(
            out_path,
            portrait_path=proj_meta.get("portrait"),
            audio_path=proj_meta.get("audio"),
            prompt_timeline=proj_meta.get("prompt_timeline") or (),
            reference_timeline=proj_meta.get("reference_timeline") or (),
        )
        done_msg = f"Vidu S3-Avatar refined to 2× HD ({resolution}) · {ATTRIBUTION_TEXT}"
        if auto_clean:
            done_msg += " · draft & KV cache cleared"
        yield str(out_path), done_msg

    def _generate_realita_job(
        owner: str,
        project_id: str,
        portrait: str,
        audio: str | None,
        global_prompt: str,
        prompt_timeline: list[dict[str, Any]],
        duration: float,
        realita_mode: str,
        realita_resolution: str,
        seed: int,
        isolate_vocals: bool,
    ):
        runtime = services.runtime()
        ws = _workspace_root(runtime)
        resolved_mode = normalize_realita_mode(realita_mode)
        resolved_res = normalize_realita_resolution(realita_resolution)
        resolved_duration = normalize_avatar_duration(duration)
        resolved_seed = int(seed if seed is not None else 42)

        driving_audio = Path(audio) if audio else None
        mux_audio: Path | None = None
        yield None, f"Preparing SenseNova-Realita V1.0 ({resolved_mode.upper()} · {resolved_res}p)…"
        if resolved_mode == REALITA_MODE_REFA2V and isolate_vocals and driving_audio is not None:
            vocals = _try_isolate_vocals(driving_audio, runtime, services.free_gpu, None)
            if vocals is not None:
                mux_audio = driving_audio
                driving_audio = vocals

        out_dir = Path(runtime.output_dir) / "h3"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"realita_avatar_{resolved_mode}_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"

        yield None, (
            f"Running SenseNova-Realita V1.0 ({resolved_mode.upper()} · {resolved_res}p · "
            f"{resolved_duration:.1f}s)…"
        )
        reply = run_realita_avatar(
            image_path=portrait,
            audio_path=driving_audio,
            mux_audio_path=mux_audio,
            output_path=out_path,
            global_prompt=global_prompt,
            prompt_timeline=prompt_timeline,
            duration=resolved_duration,
            mode=resolved_mode,
            resolution=resolved_res,
            seed=resolved_seed,
            runtime=runtime,
            free_gpu=services.free_gpu,
        )

        write_snapshot(out_path, {
            "family": "Avatar",
            "engine": "SenseNova-Realita V1.0",
            "attribution": REALITA_ATTRIBUTION_TEXT,
            "avatar": {
                "engine": "sensenova_realita",
                "project_id": project_id,
                "mode": resolved_mode,
                "resolution": resolved_res,
                "duration": resolved_duration,
                "seed": resolved_seed,
                "isolated_vocals": bool(mux_audio is not None),
                "width": reply.get("width"),
                "height": reply.get("height"),
                "fps": reply.get("fps", FPS),
                "frames": reply.get("frames"),
            },
        })
        record_take(
            ws,
            owner,
            project_id,
            video_path=out_path,
            engine="sensenova_realita",
            realita_mode=resolved_mode,
            variant="int8_convrot",
            resolution=f"{resolved_res}p",
            duration=resolved_duration,
            seed=resolved_seed,
            width=int(reply.get("width") or 0),
            height=int(reply.get("height") or 0),
            draft=False,
        )
        grant(owner, out_path)
        done_msg = (
            f"SenseNova-Realita V1.0 ({resolved_mode.upper()} · {resolved_res}p) finished · "
            f"{REALITA_ATTRIBUTION_TEXT}"
        )
        yield str(out_path), done_msg

    avatar_callback = owned_generation(_generate_avatar_job, "vidu_s3_avatar")
    avatar_refine_callback = owned_generation(_refine_avatar_job, "vidu_s3_avatar_refine")
    realita_callback = owned_generation(_generate_realita_job, "sensenova_realita_avatar")
    if services.gpu:
        JOBS.register_callback("vidu_s3_avatar", avatar_callback)
        JOBS.register_callback("vidu_s3_avatar_refine", avatar_refine_callback)
        JOBS.register_callback("sensenova_realita_avatar", realita_callback)

    puppet_js_path = Path(__file__).resolve().parent.parent / "podcast" / "page" / "avatar.js"

    @app.get(f"{ROUTE}/puppet.js", include_in_schema=False)
    def read_puppet_js():
        if not puppet_js_path.is_file():
            raise HTTPException(status_code=404, detail="Puppet renderer not found")
        return FileResponse(puppet_js_path, media_type="application/javascript", headers={"Cache-Control": "no-cache"})

    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)
    install_agent_capabilities(app, gpu=bool(services.gpu and not is_cpu_only()))

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        incoming_project = _adopt_incoming(owner)
        projects = list_projects(ws, owner)
        return {
            "gpu": bool(services.gpu and not is_cpu_only()),
            "has_library": services.library() is not None,
            "has_remake": services.remake is not None,
            "projects": projects,
            "incoming_project": incoming_project,
            "run": run_payload(owner),
            "default_engine": "vidu_s3",
            "engines": [
                {
                    "id": "vidu_s3",
                    "label": "Vidu S3-Avatar",
                    "short": "Vidu S3",
                    "attribution": ATTRIBUTION_TEXT,
                    "license": LICENSE_SUMMARY,
                },
                {
                    "id": "sensenova_realita",
                    "label": "SenseNova-Realita V1.0 (H3)",
                    "short": "Realita",
                    "attribution": REALITA_ATTRIBUTION_TEXT,
                    "license": REALITA_LICENSE_SUMMARY,
                },
            ],
            "realita": {
                "default_mode": REALITA_DEFAULT_MODE,
                "default_resolution": REALITA_DEFAULT_RESOLUTION,
                "modes": [{"id": key, "label": label} for key, label in REALITA_MODE_PRESETS],
                "resolutions": [{"id": key, "label": label} for key, label in REALITA_RESOLUTION_PRESETS],
                "attribution": REALITA_ATTRIBUTION_TEXT,
                "license": REALITA_LICENSE_SUMMARY,
            },
            "default_variant": DEFAULT_VARIANT,
            "default_resolution": DEFAULT_RESOLUTION,
            "default_duration": DEFAULT_AVATAR_DURATION_S,
            "min_duration": MIN_AVATAR_DURATION_S,
            "max_duration": MAX_AVATAR_DURATION_S,
            "max_active_references": MAX_AVATAR_ACTIVE_REFERENCES,
            "sections": list(AVATAR_SECTIONS),
            "attribution": ATTRIBUTION_TEXT,
            "license": LICENSE_SUMMARY,
            "resolutions": [{"id": key, "label": label} for key, label in RESOLUTION_PRESETS],
            "variants": [
                {
                    "id": item.variant,
                    "label": item.label,
                    "recommended": item.recommended,
                    "note": item.note,
                }
                for item in vram_guidance(TASK_AVATAR)
            ],
            "storyboards": _storyboards_summary(owner),
            "global_llm": global_llm_summary(owner),
            "cache": draft_cache_stats(services.runtime().output_dir),
        }

    @app.get(f"{API}/pulse", include_in_schema=False)
    @guarded
    def pulse(request: Request):
        owner = owner_of(request)
        incoming_project = _adopt_incoming(owner)
        ws = _workspace_root(services.runtime())
        return {
            "run": run_payload(owner),
            "incoming_project": incoming_project,
            "projects": list_projects(ws, owner) if incoming_project else None,
        }

    @app.get(f"{API}/projects", include_in_schema=False)
    @guarded
    def get_projects(request: Request):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        return {"projects": list_projects(ws, owner)}

    @app.post(f"{API}/projects", include_in_schema=False)
    @guarded
    def create_or_save_project(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        if not body.get("id"):
            created = default_project(str(body.get("name") or "Untitled Avatar"))
            merged = {**created, **{k: v for k, v in body.items() if k != "id"}}
            saved = save_project(ws, owner, merged)
        else:
            saved = save_project(ws, owner, body)
        commit_shared_volume(app)
        return {"project": saved, "projects": list_projects(ws, owner)}

    @app.get(f"{API}/projects/{{project_id}}", include_in_schema=False)
    @guarded
    def get_project(project_id: str, request: Request):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        for take in proj.get("takes") or ():
            if take.get("video") and Path(take["video"]).is_file():
                grant(owner, take["video"])
            take["review"] = media_review.public(take.get("video"))
        return {"project": proj}

    @app.patch(f"{API}/projects/{{project_id}}", include_in_schema=False)
    @guarded
    def patch_project(project_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        updated = rename_project(ws, owner, project_id, str(body.get("name") or ""))
        return {"project": updated, "projects": list_projects(ws, owner)}

    @app.delete(f"{API}/projects/{{project_id}}", include_in_schema=False)
    @guarded
    def remove_project(project_id: str, request: Request):
        owner = owner_of(request)
        runtime = services.runtime()
        ws = _workspace_root(runtime)
        try:
            proj = load_project(ws, owner, project_id)
            for take in proj.get("takes") or ():
                remove_draft_artifacts(
                    runtime.output_dir,
                    draft_latent=take.get("draft_latent"),
                    kv_dir=take.get("kv_dir"),
                )
        except Exception:
            pass
        delete_project(ws, owner, project_id)
        return {"projects": list_projects(ws, owner), "cache": draft_cache_stats(runtime.output_dir)}

    @app.post(f"{API}/projects/{{project_id}}/upload", include_in_schema=False)
    @guarded
    def upload_asset(
        project_id: str,
        request: Request,
        kind: str = Form("portrait"),
        file: UploadFile = File(...),
    ):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        kind_clean = str(kind or "portrait").strip().lower()
        exts = AUDIO_EXTENSIONS if kind_clean == "audio" else IMAGE_EXTENSIONS
        with TemporaryDirectory(prefix="h3-avatar-") as tmp:
            spooled = spool_upload(file, tmp, exts)
            saved_path = adopt_project_file(ws, owner, project_id, spooled, kind_clean)
        path_str = grant(owner, saved_path)
        if kind_clean == "portrait":
            proj["portrait"] = path_str
            proj = save_project(ws, owner, proj)
        elif kind_clean == "audio":
            proj["audio"] = path_str
            dur = _probe_duration(saved_path)
            if dur:
                proj["audio_duration"] = round(dur, 2)
                proj["duration"] = normalize_avatar_duration(min(dur, MAX_AVATAR_DURATION_S))
            proj = save_project(ws, owner, proj)
        commit_shared_volume(app)
        return {"path": path_str, "project": proj}

    @app.get(f"{API}/library", include_in_schema=False)
    @guarded
    def get_library(request: Request, kind: str = "image", query: str = "", limit: int = 36):
        owner_of(request)
        lib = services.library()
        if lib is None:
            return {"items": []}
        mode = "Audio" if str(kind or "").lower() == "audio" else "Image"
        return library_items(lib, query, limit, mode=mode)

    @app.post(f"{API}/projects/{{project_id}}/library", include_in_schema=False)
    @guarded
    def pick_from_library(project_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        lib = services.library()
        if lib is None:
            raise H3Error("Media library is unavailable.")
        src = library_source(lib, str(body.get("source") or ""))
        kind_clean = str(body.get("kind") or "portrait").strip().lower()
        saved_path = adopt_project_file(ws, owner, project_id, src, kind_clean)
        path_str = grant(owner, saved_path)
        if kind_clean == "portrait":
            proj["portrait"] = path_str
            proj = save_project(ws, owner, proj)
        elif kind_clean == "audio":
            proj["audio"] = path_str
            dur = _probe_duration(saved_path)
            if dur:
                proj["audio_duration"] = round(dur, 2)
                proj["duration"] = normalize_avatar_duration(min(dur, MAX_AVATAR_DURATION_S))
            proj = save_project(ws, owner, proj)
        commit_shared_volume(app)
        return {"path": path_str, "project": proj}

    @app.post(f"{API}/projects/{{project_id}}/plan-segments", include_in_schema=False)
    @guarded
    def plan_segments(project_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        duration = normalize_avatar_duration(body.get("duration") or proj.get("duration"))
        ref_timeline = body.get("reference_timeline") if body.get("reference_timeline") is not None else proj.get("reference_timeline") or []
        ref_times = [float(ev.get("start", 0.0)) for ev in ref_timeline if ev.get("images")]
        bounds = plan_segment_boundaries(duration, reference_times=ref_times)
        existing = proj.get("prompt_timeline") or []
        segments = [
            {
                "time_range": [a, b],
                "prompt": str(existing[idx].get("prompt") or "") if idx < len(existing) else "",
            }
            for idx, (a, b) in enumerate(bounds)
        ]
        proj["duration"] = duration
        proj["prompt_timeline"] = segments
        proj = save_project(ws, owner, proj)
        return {"project": proj, "segments": segments}

    @app.post(f"{API}/projects/{{project_id}}/rewrite", include_in_schema=True, tags=["Workshop Agent API"])
    @guarded
    def rewrite_timeline(project_id: str, request: Request, body: dict = Body(...)):
        """Generate, rewrite, or refine the full Avatar prompt timeline or selected beat indices."""
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        duration = normalize_avatar_duration(body.get("duration") or proj.get("duration"))
        brief = str(body.get("direction_brief") if body.get("direction_brief") is not None else proj.get("direction_brief") or "").strip()
        ref_timeline = body.get("reference_timeline") if body.get("reference_timeline") is not None else proj.get("reference_timeline") or []
        existing_timeline = body.get("prompt_timeline") if body.get("prompt_timeline") is not None else proj.get("prompt_timeline") or []
        raw_targets = body.get("target_indices")
        target_indices: list[int] | None = None
        if isinstance(raw_targets, (list, tuple)) and len(raw_targets) > 0:
            target_indices = [int(i) for i in raw_targets]
        elif body.get("segment_index") is not None:
            target_indices = [int(body["segment_index"])]
        prompt_mode = str(body.get("mode") or "auto").strip().lower()
        feedback = str(body.get("feedback") or "").strip()
        partial_regen = bool(body.get("partial_regen", False))
        w = _writer_settings(body)
        segments, status = enhance_vidu_s3_avatar_prompt(
            brief,
            proj.get("portrait"),
            duration=duration,
            reference_timeline=ref_timeline,
            source_kind=str(proj.get("source_kind") or "upload"),
            mode=prompt_mode,
            existing_timeline=existing_timeline,
            target_indices=target_indices,
            feedback=feedback,
            partial_regen=partial_regen,
            model=w["model"],
            temporary_api_key=w["gemini_key"],
            backend=w["backend"],
            openai_api_key=w["openai_key"],
            openai_model=w["openai_model"],
            openai_base_url=w["openai_url"],
            runtime=services.runtime(),
        )
        if segments:
            proj["direction_brief"] = brief
            proj["duration"] = duration
            proj["reference_timeline"] = ref_timeline
            proj["prompt_timeline"] = segments
            proj = save_project(ws, owner, proj)
            commit_shared_volume(app)
        return {"segments": segments, "status": status, "project": proj, "target_indices": target_indices}

    @app.post(f"{API}/projects/{{project_id}}/prepare", include_in_schema=True, tags=["Workshop Agent API"])
    @guarded
    def prepare_project_agent(project_id: str, request: Request, body: dict = Body(...)):
        """Single-call agent endpoint to create/update an Avatar project, attach inline/path assets, and optionally refine prompts."""
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        create_new = str(project_id or "").strip().lower() in {"", "new"}
        if create_new:
            proj = save_project(ws, owner, default_project(str(body.get("name") or "Agent Avatar")))
        else:
            try:
                proj = load_project(ws, owner, project_id)
            except H3Error:
                proj = save_project(ws, owner, default_project(str(body.get("name") or project_id), project_id=project_id))
        pid = proj["id"]

        for field in (
            "name", "direction_brief", "engine", "realita_mode", "realita_resolution",
            "variant", "precision", "resolution", "seed",
            "isolate_vocals", "source_kind", "source_label", "draft", "save_checkpoints",
        ):
            if field in body and body[field] is not None:
                proj[field] = body[field]
        if body.get("duration") is not None:
            proj["duration"] = normalize_avatar_duration(body["duration"])

        # Accept already-uploaded/readable server paths.
        if body.get("portrait") and may_read(owner, str(body["portrait"])):
            proj["portrait"] = grant(owner, str(body["portrait"]))
        if body.get("audio") and may_read(owner, str(body["audio"])):
            proj["audio"] = grant(owner, str(body["audio"]))
            dur = _probe_duration(Path(proj["audio"]))
            if dur:
                proj["audio_duration"] = round(dur, 2)
                if body.get("duration") is None:
                    proj["duration"] = normalize_avatar_duration(min(dur, MAX_AVATAR_DURATION_S))

        ref_timeline = (
            list(body["reference_timeline"])
            if isinstance(body.get("reference_timeline"), list)
            else list(proj.get("reference_timeline") or [])
        )

        # Decode optional inline base64 assets (for pure-JSON local/online agents).
        inline = body.get("inline_assets")
        if isinstance(inline, dict):
            with TemporaryDirectory(prefix="h3-avatar-agent-") as tmp:
                if isinstance(inline.get("portrait"), dict):
                    src = decode_inline_upload(inline["portrait"], tmp, IMAGE_EXTENSIONS, default_ext=".png")
                    saved_path = adopt_project_file(ws, owner, pid, src, "portrait")
                    proj["portrait"] = grant(owner, saved_path)
                if isinstance(inline.get("audio"), dict):
                    src = decode_inline_upload(inline["audio"], tmp, AUDIO_EXTENSIONS, default_ext=".wav")
                    saved_path = adopt_project_file(ws, owner, pid, src, "audio")
                    proj["audio"] = grant(owner, saved_path)
                    dur = _probe_duration(saved_path)
                    if dur:
                        proj["audio_duration"] = round(dur, 2)
                        if body.get("duration") is None:
                            proj["duration"] = normalize_avatar_duration(min(dur, MAX_AVATAR_DURATION_S))
                if isinstance(inline.get("references"), list):
                    for ev in inline["references"]:
                        if not isinstance(ev, dict):
                            continue
                        start_t = float(ev.get("start", 0.0))
                        paths: list[str] = [
                            grant(owner, str(p)) for p in (ev.get("images") or ()) if p and may_read(owner, str(p))
                        ]
                        for file_obj in (ev.get("files") or ()):
                            if len(paths) >= MAX_AVATAR_ACTIVE_REFERENCES:
                                break
                            src = decode_inline_upload(file_obj, tmp, IMAGE_EXTENSIONS, default_ext=".png")
                            saved_path = adopt_project_file(ws, owner, pid, src, "reference")
                            paths.append(grant(owner, saved_path))
                        # Replace existing event at same timestamp or append.
                        ref_timeline = [e for e in ref_timeline if abs(float(e.get("start", -1.0)) - start_t) > 1e-6]
                        ref_timeline.append({"start": round(start_t, 3), "images": paths[:MAX_AVATAR_ACTIVE_REFERENCES]})
                    ref_timeline.sort(key=lambda e: float(e.get("start", 0.0)))

        proj["reference_timeline"] = ref_timeline
        if isinstance(body.get("prompt_timeline"), list):
            proj["prompt_timeline"] = list(body["prompt_timeline"])
        elif body.get("plan_segments"):
            ref_times = [float(ev.get("start", 0.0)) for ev in ref_timeline if ev.get("images")]
            bounds = plan_segment_boundaries(proj["duration"], reference_times=ref_times)
            existing = proj.get("prompt_timeline") or []
            proj["prompt_timeline"] = [
                {
                    "time_range": [a, b],
                    "prompt": str(existing[idx].get("prompt") or "") if idx < len(existing) else "",
                }
                for idx, (a, b) in enumerate(bounds)
            ]

        proj = save_project(ws, owner, proj)
        status = "Avatar project prepared."

        ai_cfg = body.get("ai_rewrite")
        if isinstance(ai_cfg, dict) and ai_cfg.get("enabled", True):
            w = _writer_settings({"writer": ai_cfg.get("writer") or body.get("writer") or {}})
            raw_targets = ai_cfg.get("target_indices")
            t_indices = [int(i) for i in raw_targets] if isinstance(raw_targets, (list, tuple)) and raw_targets else None
            segments, status = enhance_vidu_s3_avatar_prompt(
                str(ai_cfg.get("direction_brief") or proj.get("direction_brief") or "").strip(),
                proj.get("portrait"),
                duration=proj["duration"],
                reference_timeline=proj.get("reference_timeline") or [],
                source_kind=str(proj.get("source_kind") or "upload"),
                mode=str(ai_cfg.get("mode") or "auto"),
                existing_timeline=proj.get("prompt_timeline") or [],
                target_indices=t_indices,
                feedback=str(ai_cfg.get("feedback") or ""),
                partial_regen=bool(ai_cfg.get("partial_regen", False)),
                model=w["model"],
                temporary_api_key=w["gemini_key"],
                backend=w["backend"],
                openai_api_key=w["openai_key"],
                openai_model=w["openai_model"],
                openai_base_url=w["openai_url"],
                runtime=services.runtime(),
            )
            if segments:
                proj["prompt_timeline"] = segments
                proj = save_project(ws, owner, proj)

        commit_shared_volume(app)
        return {"project": proj, "status": status, "url": f"/avatar/?project={pid}"}

    @app.post(f"{API}/projects/{{project_id}}/generate", include_in_schema=False)
    @guarded
    def generate(project_id: str, request: Request, body: dict = Body(...)):
        require_gpu()
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = save_project(ws, owner, {**load_project(ws, owner, project_id), **body, "id": project_id})
        if not proj.get("portrait") or not Path(proj["portrait"]).is_file():
            raise H3Error("Add a character portrait image before generating.")
        engine = str(proj.get("engine") or "vidu_s3").strip().lower()
        session = session_of(request)

        if engine == "sensenova_realita":
            realita_mode = normalize_realita_mode(proj.get("realita_mode"))
            audio_path = proj.get("audio")
            if realita_mode != REALITA_MODE_REF2VA:
                if not audio_path or not Path(audio_path).is_file():
                    need = "driving audio track" if realita_mode == REALITA_MODE_REFA2V else "reference voice audio clip"
                    raise H3Error(f"Add a {need} before generating with SenseNova-Realita ({realita_mode.upper()}).")
            duration = normalize_avatar_duration(proj.get("duration"))
            values = [
                owner,
                project_id,
                proj["portrait"],
                audio_path if (audio_path and Path(audio_path).is_file()) else None,
                str(proj.get("direction_brief") or ""),
                list(proj.get("prompt_timeline") or []),
                duration,
                realita_mode,
                normalize_realita_resolution(proj.get("realita_resolution")),
                int(proj.get("seed") if proj.get("seed") is not None else 42),
                bool(proj.get("isolate_vocals", False)),
            ]

            def work_realita(run: PageRun):
                for output, status in run_job(
                    run,
                    owner,
                    session,
                    "sensenova_realita_avatar",
                    values,
                    JOBS.callbacks["sensenova_realita_avatar"],
                    media_indices=(2, 3) if values[3] else (2,),
                    output_indices=(0,),
                ):
                    if status:
                        run.status = status
                    if output:
                        run.result_url = grant(owner, output)
                    run.revision += 1

            runs.start(PageRun(owner, RUN_KEY, "realita", project=project_id), work_realita)
            return {"run": run_payload(owner), "project": proj}

        if not proj.get("audio") or not Path(proj["audio"]).is_file():
            raise H3Error("Add a driving audio track before generating.")
        duration = normalize_avatar_duration(proj.get("duration"))
        timeline = normalize_prompt_timeline(proj.get("prompt_timeline") or [], duration)
        ref_timeline = normalize_reference_timeline(proj.get("reference_timeline") or [], duration)

        values = [
            owner,
            project_id,
            proj["portrait"],
            proj["audio"],
            timeline,
            ref_timeline,
            duration,
            proj.get("variant") or DEFAULT_VARIANT,
            proj.get("precision") or "auto",
            proj.get("resolution") or DEFAULT_RESOLUTION,
            int(proj.get("seed") if proj.get("seed") is not None else 42),
            bool(proj.get("isolate_vocals", False)),
            bool(proj.get("draft", False)),
            bool(proj.get("save_checkpoints", False)),
        ]

        def work(run: PageRun):
            for output, status in run_job(
                run,
                owner,
                session,
                "vidu_s3_avatar",
                values,
                JOBS.callbacks["vidu_s3_avatar"],
                media_indices=(2, 3),
                output_indices=(0,),
            ):
                if status:
                    run.status = status
                if output:
                    run.result_url = grant(owner, output)
                run.revision += 1

        runs.start(PageRun(owner, RUN_KEY, "generate", project=project_id), work)
        return {"run": run_payload(owner), "project": proj}

    @app.post(f"{API}/projects/{{project_id}}/refine", include_in_schema=False)
    @guarded
    def refine_take(project_id: str, request: Request, body: dict = Body(...)):
        """Refine a cached Avatar draft take's latent bundle to 2× HD without re-running the Backbone."""
        require_gpu()
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        take_id = body.get("take_id") or proj.get("active_take")
        take = next((t for t in (proj.get("takes") or ()) if t.get("id") == take_id), None)
        if not take:
            raise H3Error("Select an Avatar draft take to refine.")
        latent = take.get("draft_latent")
        if not latent or not Path(str(latent)).is_file():
            raise H3Error("This Avatar take has no cached draft latent to refine.")
        values = [
            owner,
            project_id,
            str(take["id"]),
            str(latent),
            normalize_variant(take.get("variant") or proj.get("variant")),
            normalize_resolution(take.get("resolution") or proj.get("resolution")),
            normalize_avatar_duration(take.get("duration") or proj.get("duration")),
            int(take.get("seed") if take.get("seed") is not None else proj.get("seed", 42)),
            take.get("kv_dir"),
            bool(body.get("auto_clean", True)),
        ]
        session = session_of(request)

        def work_refine(run: PageRun):
            for output, status in run_job(
                run,
                owner,
                session,
                "vidu_s3_avatar_refine",
                values,
                JOBS.callbacks["vidu_s3_avatar_refine"],
                media_indices=(),
                output_indices=(0,),
            ):
                if status:
                    run.status = status
                if output:
                    run.result_url = grant(owner, output)
                run.revision += 1

        runs.start(PageRun(owner, RUN_KEY, "refine", project=project_id), work_refine)
        return {"run": run_payload(owner), "project": proj}

    @app.post(f"{API}/projects/{{project_id}}/score-take", include_in_schema=False)
    @guarded
    def score_take(project_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        take_id = body.get("take_id") or proj.get("active_take")
        take = next((t for t in (proj.get("takes") or ()) if t.get("id") == take_id), None)
        if not take or not take.get("video") or not Path(str(take["video"])).is_file():
            raise H3Error("Select an Avatar take with a valid video file first.")
        api_key = str(body.get("gemini_api_key") or "")
        seam_only = bool(body.get("seam_only", False))
        raw_beat = body.get("beat_index")
        beat_index = int(raw_beat) if raw_beat is not None and raw_beat != "" else None
        with _llm_gemini.owner_context(owner):
            if seam_only and beat_index is not None:
                timeline = proj.get("prompt_timeline") or []
                prompt = str(timeline[beat_index].get("prompt") or "") if 0 <= beat_index < len(timeline) else ""
                prev_prompt = str(timeline[beat_index - 1].get("prompt") or "") if 0 <= beat_index - 1 < len(timeline) else ""
                result = vidu_decision.score_beat_transition(
                    take["video"],
                    beat_index=beat_index,
                    prompt=prompt,
                    prev_prompt=prev_prompt,
                    api_key=api_key,
                )
            else:
                result = vidu_decision.score_avatar_take(
                    take["video"],
                    portrait_path=proj.get("portrait"),
                    audio_path=proj.get("audio"),
                    prompt_timeline=proj.get("prompt_timeline") or (),
                    reference_timeline=proj.get("reference_timeline") or (),
                    beat_index=beat_index,
                    api_key=api_key,
                    save=True,
                )
        if result is None:
            raise H3Error("A Gemini API key is required and Gemini Decision must be enabled to score Avatar takes.")
        return {"review": result, "take_id": take.get("id")}

    @app.post(f"{API}/projects/{{project_id}}/resume", include_in_schema=False)
    @guarded
    def resume_from_beat(project_id: str, request: Request, body: dict = Body(...)):
        """Seamlessly regenerate from Beat K onward using a take's opt-in KV-cache checkpoint."""
        require_gpu()
        owner = owner_of(request)
        ws = _workspace_root(services.runtime())
        saved_fields = {k: v for k, v in body.items() if k not in {"take_id", "segment_index"}}
        proj = save_project(ws, owner, {**load_project(ws, owner, project_id), **saved_fields, "id": project_id})
        if not proj.get("portrait") or not Path(proj["portrait"]).is_file():
            raise H3Error("Add a character portrait image before generating.")
        if not proj.get("audio") or not Path(proj["audio"]).is_file():
            raise H3Error("Add a driving audio track before generating.")
        take_id = body.get("take_id") or proj.get("active_take")
        seg_idx = int(body.get("segment_index") or 0)
        if seg_idx <= 0:
            raise H3Error("Choose Beat 2 or later to resume from a saved KV checkpoint.")
        take = next((t for t in (proj.get("takes") or ()) if t.get("id") == take_id), None)
        if not take:
            raise H3Error("Select an Avatar take with saved beat checkpoints first.")
        latent = take.get("draft_latent")
        ckpts = take.get("kv_checkpoints") or []
        ckpt = next((c for c in ckpts if int(c.get("segment_index", -1)) == seg_idx), None)
        if not ckpt or not Path(str(ckpt.get("path") or "")).is_file() or not latent or not Path(str(latent)).is_file():
            raise H3Error(
                f"No saved KV checkpoint found for Beat {seg_idx + 1} on this take. "
                "Enable 'Save beat checkpoints' when generating to allow mid-clip partial regeneration."
            )
        duration = normalize_avatar_duration(proj.get("duration"))
        timeline = normalize_prompt_timeline(proj.get("prompt_timeline") or [], duration)
        ref_timeline = normalize_reference_timeline(proj.get("reference_timeline") or [], duration)
        values = [
            owner,
            project_id,
            proj["portrait"],
            proj["audio"],
            timeline,
            ref_timeline,
            duration,
            take.get("variant") or proj.get("variant") or DEFAULT_VARIANT,
            proj.get("precision") or "auto",
            take.get("resolution") or proj.get("resolution") or DEFAULT_RESOLUTION,
            int(proj.get("seed") if proj.get("seed") is not None else 42),
            bool(proj.get("isolate_vocals", False)),
            bool(proj.get("draft", True)),
            bool(proj.get("save_checkpoints", True)),
            str(ckpt["path"]),
            str(latent),
            take.get("kv_dir"),
            f"Resumed from Beat {seg_idx + 1}",
        ]
        session = session_of(request)

        def work_resume(run: PageRun):
            for output, status in run_job(
                run,
                owner,
                session,
                "vidu_s3_avatar",
                values,
                JOBS.callbacks["vidu_s3_avatar"],
                media_indices=(2, 3),
                output_indices=(0,),
            ):
                if status:
                    run.status = status
                if output:
                    run.result_url = grant(owner, output)
                run.revision += 1

        runs.start(PageRun(owner, RUN_KEY, "generate", project=project_id), work_resume)
        return {"run": run_payload(owner), "project": proj}

    @app.post(f"{API}/projects/{{project_id}}/test-segment", include_in_schema=False)
    @guarded
    def test_single_beat(project_id: str, request: Request, body: dict = Body(...)):
        """Fast isolated 1× Draft test of a single beat (slices driving audio to that beat's time range)."""
        require_gpu()
        owner = owner_of(request)
        runtime = services.runtime()
        ws = _workspace_root(runtime)
        saved_fields = {k: v for k, v in body.items() if k not in {"segment_index"}}
        proj = save_project(ws, owner, {**load_project(ws, owner, project_id), **saved_fields, "id": project_id})
        if not proj.get("portrait") or not Path(proj["portrait"]).is_file():
            raise H3Error("Add a character portrait image first.")
        if not proj.get("audio") or not Path(proj["audio"]).is_file():
            raise H3Error("Add a driving audio track first.")
        full_duration = normalize_avatar_duration(proj.get("duration"))
        timeline = normalize_prompt_timeline(proj.get("prompt_timeline") or [], full_duration)
        seg_idx = int(body.get("segment_index") or 0)
        if not 0 <= seg_idx < len(timeline):
            raise H3Error("Selected beat does not exist.")
        seg = timeline[seg_idx]
        seg_start = float(seg["time_range"][0])
        seg_end = float(seg["time_range"][1])
        seg_dur = normalize_avatar_duration(max(MIN_AVATAR_DURATION_S, seg_end - seg_start))

        slice_wav = drafts_dir(runtime.output_dir) / f"beat_audio_{project_id}_{seg_idx}_{uuid.uuid4().hex[:8]}.wav"
        _slice_audio_segment(Path(proj["audio"]), slice_wav, seg_start, seg_dur)

        full_refs = normalize_reference_timeline(proj.get("reference_timeline") or [], full_duration)
        active_at_start: list[str] = []
        shifted_refs: list[dict[str, Any]] = []
        for ev in full_refs:
            t = float(ev["start"])
            if t <= seg_start + 1e-6:
                active_at_start = list(ev["images"])
            elif t < seg_start + seg_dur:
                shifted_refs.append({"start": round(t - seg_start, 3), "images": list(ev["images"])})
        if active_at_start:
            shifted_refs.insert(0, {"start": 0.0, "images": active_at_start})

        values = [
            owner,
            project_id,
            proj["portrait"],
            str(slice_wav),
            [{"time_range": [0.0, seg_dur], "prompt": seg["prompt"]}],
            shifted_refs,
            seg_dur,
            proj.get("variant") or DEFAULT_VARIANT,
            proj.get("precision") or "auto",
            proj.get("resolution") or DEFAULT_RESOLUTION,
            int(proj.get("seed") if proj.get("seed") is not None else 42),
            bool(proj.get("isolate_vocals", False)),
            True,
            False,
            None,
            None,
            None,
            f"Test Beat {seg_idx + 1} ({seg_start:.1f}–{seg_end:.1f}s)",
        ]
        session = session_of(request)

        def work_test(run: PageRun):
            try:
                for output, status in run_job(
                    run,
                    owner,
                    session,
                    "vidu_s3_avatar",
                    values,
                    JOBS.callbacks["vidu_s3_avatar"],
                    media_indices=(2, 3),
                    output_indices=(0,),
                ):
                    if status:
                        run.status = status
                    if output:
                        run.result_url = grant(owner, output)
                    run.revision += 1
            finally:
                slice_wav.unlink(missing_ok=True)

        runs.start(PageRun(owner, RUN_KEY, "generate", project=project_id), work_test)
        return {"run": run_payload(owner), "project": proj}

    @app.get(f"{API}/cache", include_in_schema=False)
    @guarded
    def cache_info(request: Request):
        owner_of(request)
        return {"cache": draft_cache_stats(services.runtime().output_dir)}

    @app.post(f"{API}/cache/clear", include_in_schema=False)
    @guarded
    def cache_clear(request: Request):
        owner = owner_of(request)
        runtime = services.runtime()
        ws = _workspace_root(runtime)
        cleared = clear_draft_cache(runtime.output_dir)
        for row in list_projects(ws, owner):
            try:
                proj = load_project(ws, owner, row["id"])
                dirty = False
                for take in proj.get("takes") or ():
                    for key in ("draft_latent", "kv_dir", "kv_checkpoints"):
                        if key in take:
                            take.pop(key, None)
                            dirty = True
                if dirty:
                    save_project(ws, owner, proj)
            except Exception:
                pass
        return {"cleared": cleared, "cache": draft_cache_stats(runtime.output_dir)}

    @app.post(f"{API}/interrupt", include_in_schema=False)
    @guarded
    def stop_run(request: Request):
        require_gpu()
        owner = owner_of(request)
        stop_vidu_s3()
        active_refine = runs.active(owner, RUN_KEY, "refine")
        active_realita = runs.active(owner, RUN_KEY, "realita")
        if active_refine is not None:
            message = interrupt_active_run(request, active_refine, "vidu_s3_avatar_refine", services.interrupt)
        elif active_realita is not None:
            message = interrupt_active_run(request, active_realita, "sensenova_realita_avatar", services.interrupt)
        else:
            message = interrupt_active_run(request, runs.active(owner, RUN_KEY, "generate"), "vidu_s3_avatar", services.interrupt)
        return {"message": message, "run": run_payload(owner)}

    @app.post(f"{API}/projects/{{project_id}}/send-to-storyboard", include_in_schema=False)
    @guarded
    def send_to_storyboard(project_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        sb = services.storyboard_handlers
        if sb is None or not hasattr(sb, "import_take"):
            raise H3Error("Storyboard handoff isn't available here.")
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        take_id = body.get("take_id") or proj.get("active_take")
        take = next((t for t in (proj.get("takes") or ()) if t.get("id") == take_id), None)
        if not take or not Path(take["video"]).is_file():
            raise H3Error("Generate or select an Avatar take first.")
        storyboard_id = str(body.get("storyboard_id") or "").strip()
        scene_id = str(body.get("scene_id") or "").strip()
        if not storyboard_id or not scene_id:
            raise H3Error("Choose a Storyboard and scene to receive this Avatar take.")
        sb.import_take(owner, storyboard_id, scene_id, Path(take["video"]), filename=f"{proj['name']}.mp4")
        return {"ok": True, "url": "/storyboard/"}

    @app.post(f"{API}/projects/{{project_id}}/send-to-remake", include_in_schema=False)
    @guarded
    def send_to_remake(project_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        if services.remake is None:
            raise H3Error("Remake handoff isn't available here.")
        ws = _workspace_root(services.runtime())
        proj = load_project(ws, owner, project_id)
        take_id = body.get("take_id") or proj.get("active_take")
        take = next((t for t in (proj.get("takes") or ()) if t.get("id") == take_id), None)
        if not take or not Path(take["video"]).is_file():
            raise H3Error("Generate or select an Avatar take first.")
        mode = str(body.get("mode") or "Vidu S3")
        services.remake(owner, str(take["video"]), f"{proj['name']} (Avatar)", mode=mode)
        return {"ok": True, "url": "/remake/"}

    @app.get(f"{API}/file", include_in_schema=False)
    def read_file(path: str, request: Request):
        try:
            owner = owner_of(request)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        if not may_read(owner, path):
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(Path(path), headers={"Cache-Control": "private, max-age=3600"})

    # --- Shared 2D Virtual Host (`.bcpuppet`) Manager Routes ---
    from h3_app.podcast import avatars as podcast_avatars
    from ..podcast.avatar_routes import install_avatar_routes

    vh_runs = Runs(busy="A Virtual Host creation job is already running.")
    vh_run_meta: dict[str, dict[str, Any]] = {}

    def _vh_set_progress(
        run_id: str,
        *,
        stage: str | None = None,
        percent: int | None = None,
        **_kw: Any,
    ) -> None:
        with vh_runs.lock:
            entry = vh_run_meta.setdefault(run_id, {"started_at": time.time()})
            if stage is not None:
                entry["stage"] = stage
            if percent is not None:
                entry["percent"] = max(0, min(100, int(percent)))

    def _vh_public_run(run: PageRun, project_id: str) -> dict[str, Any]:
        data = run.public(project_id)
        with vh_runs.lock:
            meta = dict(vh_run_meta.get(run.id) or {})
        if meta:
            data["progress"] = meta
        res = getattr(run, "result", None)
        if res is not None:
            data["result"] = res
        return data

    def _vh_launch_job(
        *,
        owner: str,
        session: Any,
        project_id: str,
        kind: str,
        family: str,
        values: list[Any],
        status: str,
        work_gen: Callable[[PageRun], Any],
    ) -> PageRun:
        run = PageRun(owner=owner, storyboard_id=project_id, kind=kind, status=status)
        with vh_runs.lock:
            live_ids = set(vh_runs.items.keys())
            for old_id in list(vh_run_meta):
                if old_id not in live_ids:
                    vh_run_meta.pop(old_id, None)
            vh_run_meta[run.id] = {"started_at": time.time(), "stage": kind, "percent": None}

        def _work(active_run: PageRun) -> None:
            try:
                with _llm_gemini.owner_context(owner):
                    for msg in run_job(active_run, owner, session, family, values, lambda *_a: work_gen(active_run)):
                        active_run.status = str(msg)
            except Exception as exc:
                print(f"[avatar:{active_run.kind}] ERROR: {exc}", flush=True)
                raise

        return vh_runs.start(run, _work)

    @app.post(f"{API}/avatars/compact", include_in_schema=False)
    @guarded
    def compact_virtual_hosts(request: Request):
        owner = owner_of(request)
        kind = "avatar_compact"
        run = PageRun(owner=owner, storyboard_id=kind, kind=kind, status="Checking host library…")

        def prepare(active: PageRun) -> None:
            def report(message: str) -> None:
                active.status = message

            store = podcast_avatars.VirtualHostStore.for_runtime(services.runtime())
            active.result = store.prepare_compact_library(download=True, report=report)
            active.status = "Finished checking compact textures."

        with vh_runs.lock:
            existing = vh_runs.active(owner, kind, kind)
            if existing is None:
                existing = vh_runs.start(run, prepare)
            return {"run": _vh_public_run(existing, kind)}

    @app.get(f"{API}/vh-runs/{{run_id}}", include_in_schema=False)
    @guarded
    def get_vh_run(run_id: str, request: Request):
        owner = owner_of(request)
        with vh_runs.lock:
            run = vh_runs.items.get(run_id)
            if run is None or run.owner != owner:
                raise HTTPException(status_code=404, detail="Run not found")
            data = _vh_public_run(run, run.storyboard_id)
        return {"run": data}

    install_avatar_routes(
        app,
        api=API,
        avatar_store=lambda: podcast_avatars.VirtualHostStore.for_runtime(services.runtime()),
        services=services,
        launch_job=_vh_launch_job,
        set_run_progress=_vh_set_progress,
        public_run=_vh_public_run,
    )
