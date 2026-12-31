"""Runtime configuration and stable Gradio API adapters."""

from __future__ import annotations
from h3_app.public_url import launch_cloudflare, public_url_settings, start_gradio_share, stop_cloudflare

from .prompt_controller import PromptController, PromptServices
from .model_controller import ModelController, ModelServices
from .dubbing.handlers import LIBRARY_LIMIT as DUBBING_LIBRARY_LIMIT, DubbingHandlers, DubbingServices
from .soundstage.handlers import SoundstageHandlers, SoundstageServices
from .media_controller import MediaController, MediaServices

from .h3.layout import (
    resolution_control_updates,
    resolution_info_preview,
    auto_resolution_from_start_frame,
    resolution_choice_updates,
    result_format_layout_updates,
    image_vae_frame_updates,
    latent_upscale_layout_updates,
    fbcache_preset_defaults,
    input_image_frame_preset_updates,
)
from .h3.handlers import H3Handlers, H3Services, mode_help, reference_prompt_help
from h3_app.policy import input_image_upscale_dimensions
import argparse
import math
import os
import signal
import tempfile
import threading
import inspect
import time
import uuid
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, urlsplit, urlunsplit
import gradio as gr
from gradio import networking as gradio_networking
import requests
import uvicorn
import websocket
from fastapi import FastAPI
from h3_models import (
    DEFAULT_H3_LATENT_UPSCALER_MODEL,
    DEFAULT_LTX25_MODEL,
    DEFAULT_SEEDVR2_MODEL,
    H3_LATENT_UPSCALER_MODEL_CHOICES,
    H3_TEXT_ENCODER_CHOICES,
    LTX25_MODEL_CHOICES,
    MUSIC3_MODEL_CHOICES,
    QWEN_IMAGE21_MODEL_CHOICES,
    QWEN_IMAGE21_TEXT_ENCODER_CHOICES,
    YUE2_MODEL_CHOICES,
    SEEDVR2_MODEL_CHOICES,
)
from h3_prompt_rewriter import (
    BASE_MODEL_CHOICES as LOCAL_PROMPT_BASE_MODELS,
    DEFAULT_BASE_MODEL_LABEL as DEFAULT_LOCAL_PROMPT_BASE_MODEL,
    unload_prompt_rewriter,
)
from h3_ui.presentation import (
    backend_status_html,
    generation_readiness as generation_readiness_state,
)
from h3_ui.styles import H3_SETUP_CSS
from h3_app import server as server_routes
from h3_app.comfy import ComfyClient
from h3_app.jobs import gpu_maintenance, JOBS, CURRENT_JOB
from h3_app.provenance import RUN_CONTEXT, write_snapshot, render_snapshot
from h3_app.errors import H3Error
from h3_gpu import (
    CPU_ONLY_MESSAGE,
    comfy_enabled,
    has_full_studio,
    has_local_gpu,
    is_cpu_only,
    is_local_studio,
    local_gpu_summary,
    runtime_capabilities,
    unavailable_backend_message,
)
from h3_app.catalog import (
    AUDIO_EXTENSIONS,
    AUTO_RESOLUTION_MEGAPIXEL_PRESETS,
    AUTO_SOL_TOKEN_THRESHOLD,
    DEFAULT_AUTO_RESOLUTION_MEGAPIXELS,
    DEFAULT_CODECOPSD,
    DEFAULT_CODECOPSD_DROP_RATE,
    DEFAULT_CODECOPSD_PRUNING,
    DEFAULT_CODECOPSD_VLM_DROP,
    DEFAULT_H3_ACCELERATOR_PRESET,
    DEFAULT_SILENT_ACTING,
    DEFAULT_SILENT_ACTING_STRENGTH,
    DEFAULT_TEMPORAL_LATENT_UPSCALE,
    DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE,
    DEFAULT_TEMPORAL_LATENT_UPSCALE_STEPS,
    DEFAULT_GEMINI_PROMPT_MODEL,
    DEFAULT_IMAGE_FRAMES,
    DEFAULT_IMAGE_VAE,
    DEFAULT_INPUT_IMAGE_FRAME_PRESET,
    DEFAULT_PROMPT_WRITER_BACKEND,
    DEFAULT_RESULT_FORMAT,
    DEFAULT_UPSCALE_RESOLUTION,
    DEFAULT_VIDEO_BATCH_COUNT,
    DRAFT_RESOLUTIONS,
    FAST_RESOLUTIONS,
    GEMINI_PROMPT_MODELS,
    GENERATION_POSTPROCESS_OPTIONS,
    H3_REFINEMENT,
    H3_LATENT_UPSCALE_METHODS,
    H3_LATENT_UPSCALE_STANDARD,
    IMAGE_EXTENSIONS,
    MEDIA_IMAGE_EXTENSIONS,
    IMAGE_VAE_CHOICES,
    INPUT_IMAGE_FRAME_PRESETS,
    INPUT_IMAGE_UPSCALE_SLOTS,
    LARGE_RESOLUTIONS,
    OPENAI_PROMPT_MODEL,
    LTX25_DEFAULTS,
    LTX25_WORKFLOWS,
    MAX_IMAGE_FRAMES,
    MAX_VIDEO_BATCH_COUNT,
    MIN_IMAGE_FRAMES,
    MIN_VIDEO_BATCH_COUNT,
    MODEL_PROFILE_CHOICES,
    MUSIC3_DEFAULTS,
    QWEN_IMAGE21_DEFAULTS,
    YUE2_DEFAULTS,
    POSTPROCESS_OPTIONS,
    PROMPT_WRITER_BACKENDS,
    RESULT_FORMATS,
    SLA_PRESET_INPUTS,
    TURBO_SETTINGS,
    UI_DEFAULTS,
    UPSCALE_RESOLUTION_PRESETS,
    UVICORN_WEBSOCKET_OPTIONS,
    VIDEO_EXTENSIONS,
)
from h3_app.policy import estimate_packed_tokens, resolution_summary, upscale_target_dimensions
from h3_app.model_types import ModelConfig, h3_text_encoder_settings, model_file_is_ready
from h3_app import model_service
import h3_app.workflows.ltx as ltx_workflow
import h3_app.workflows.h3 as h3_workflow
from h3_app.workflows.face_refine import build_h3_face_refine_graph
import h3_app.workflows.upscale as upscale_workflow
from h3_app.execution import ExecutionRunner, PromptId, Submission
import h3_app.staging as staging
from h3_app import media_tools
from h3_app import outputs
from h3_app.outputs import OutputContext
from h3_app.config import RuntimeConfig
from h3_app.llm import runtime as llm_runtime
from h3_app import tela_sidecar
from dataclasses import replace
from h3_app.media_types import VideoMetadata
from h3_app.generation import (
    requests as generation_requests,
    services as generation_services,
)
from h3_app.generation import (
    h3 as h3_generation,
    qwen as qwen_generation,
)

SCRIPT_DIR = Path(__file__).resolve().parents[1]
RUNTIME = RuntimeConfig.from_environment(SCRIPT_DIR)
COMFY_URL = RUNTIME.comfy_url
COMFY_DIR = RUNTIME.comfy_dir
INPUT_DIR = RUNTIME.input_dir
OUTPUT_DIR = RUNTIME.output_dir
MODELS_CONFIG = RUNTIME.models_config
SERVER_ATTENTION_BACKEND = RUNTIME.attention_backend
SERVER_DENSE_ATTENTION_BACKEND = RUNTIME.dense_attention_backend
SERVER_MEMORY_PROFILE = RUNTIME.memory_profile
LTX25_WORKFLOW_TEMPLATE_DIR = RUNTIME.workflow_dir
REQUEST_TIMEOUT = RUNTIME.request_timeout
GENERATION_TIMEOUT = RUNTIME.generation_timeout
POLL_SECONDS = RUNTIME.poll_seconds
OUTPUTS_DIR = RUNTIME.outputs_dir
GALLERY_THUMBNAILS_DIR = RUNTIME.gallery_thumbnails_dir
GALLERY_LIMIT = RUNTIME.gallery_limit
GALLERY_METADATA_CACHE_LIMIT = RUNTIME.gallery_metadata_cache_limit
HTTP = requests.Session()


def _refresh_runtime_from_environment() -> RuntimeConfig:
    """Recompute module-level runtime paths after loading standalone .env entries."""
    global RUNTIME, COMFY_URL, COMFY_DIR, INPUT_DIR, OUTPUT_DIR, MODELS_CONFIG
    global SERVER_ATTENTION_BACKEND, SERVER_DENSE_ATTENTION_BACKEND, SERVER_MEMORY_PROFILE
    global LTX25_WORKFLOW_TEMPLATE_DIR, REQUEST_TIMEOUT, GENERATION_TIMEOUT, POLL_SECONDS
    global OUTPUTS_DIR, GALLERY_THUMBNAILS_DIR, GALLERY_LIMIT, GALLERY_METADATA_CACHE_LIMIT
    RUNTIME = RuntimeConfig.from_environment(SCRIPT_DIR)
    COMFY_URL = RUNTIME.comfy_url
    COMFY_DIR = RUNTIME.comfy_dir
    INPUT_DIR = RUNTIME.input_dir
    OUTPUT_DIR = RUNTIME.output_dir
    MODELS_CONFIG = RUNTIME.models_config
    SERVER_ATTENTION_BACKEND = RUNTIME.attention_backend
    SERVER_DENSE_ATTENTION_BACKEND = RUNTIME.dense_attention_backend
    SERVER_MEMORY_PROFILE = RUNTIME.memory_profile
    LTX25_WORKFLOW_TEMPLATE_DIR = RUNTIME.workflow_dir
    REQUEST_TIMEOUT = RUNTIME.request_timeout
    GENERATION_TIMEOUT = RUNTIME.generation_timeout
    POLL_SECONDS = RUNTIME.poll_seconds
    OUTPUTS_DIR = RUNTIME.outputs_dir
    GALLERY_THUMBNAILS_DIR = RUNTIME.gallery_thumbnails_dir
    GALLERY_LIMIT = RUNTIME.gallery_limit
    GALLERY_METADATA_CACHE_LIMIT = RUNTIME.gallery_metadata_cache_limit
    return RUNTIME


# One controller of each kind. Their records hold late-bound effects, so patching
# this module's ComfyUI, graph and file functions reaches them.
MODELS = ModelController(ModelServices(
    _runtime_config=lambda: _runtime_config(),
    unload_comfy_models=lambda: unload_comfy_models(),
))


MEDIA = MediaController(MediaServices(
    _runtime_config=lambda: _runtime_config(),
    catalog_inventory=lambda mode, limit: _catalog_inventory(mode, limit),
    load_model_config=lambda: MODELS.load_model_config(),
    ensure_ltx25_upscale_models=lambda *args, **kwargs: MODELS.ensure_ltx25_upscale_models(*args, **kwargs),
    ensure_seedvr2_upscale_models=lambda *args, **kwargs: MODELS.ensure_seedvr2_upscale_models(*args, **kwargs),
    ensure_cq_image_enhance_models=lambda: MODELS.ensure_cq_image_enhance_models(),
    ensure_model_keys=lambda keys: MODELS.ensure_model_keys(keys),
    ensure_h3_regenerate_models=lambda *args, **kwargs: MODELS.ensure_h3_regenerate_models(*args, **kwargs),
    build_seedvr2_image_upscale_graph=lambda *args, **kwargs: build_seedvr2_image_upscale_graph(*args, **kwargs),
    build_cq_image_enhance_graph=lambda *args, **kwargs: build_cq_image_enhance_graph(*args, **kwargs),
    build_upscale_graph=lambda *args, **kwargs: build_upscale_graph(*args, **kwargs),
    object_info=lambda: object_info(),
    submit_prompt=lambda *args, **kwargs: submit_prompt(*args, **kwargs),
    poll_comfy_progress=lambda *args, **kwargs: poll_comfy_progress(*args, **kwargs),
    stream_comfy_progress=lambda *args, **kwargs: stream_comfy_progress(*args, **kwargs),
    wait_for_history=lambda *args, **kwargs: wait_for_history(*args, **kwargs),
    resolve_output=lambda *args, **kwargs: resolve_output(*args, **kwargs),
    resolve_seedvr2_input_upscale_outputs=lambda *args, **kwargs: resolve_seedvr2_input_upscale_outputs(*args, **kwargs),
    unload_comfy_models=lambda: unload_comfy_models(),
    stage_file=lambda *args, **kwargs: stage_file(*args, **kwargs),
    input_image_upscale_dimensions=lambda *args, **kwargs: input_image_upscale_dimensions(*args, **kwargs),
    upscale_target_dimensions=lambda *args, **kwargs: upscale_target_dimensions(*args, **kwargs),
    postprocess_video=lambda *args, **kwargs: postprocess_video(*args, **kwargs),
    probe_video_metadata=lambda *args, **kwargs: probe_video_metadata(*args, **kwargs),
    write_snapshot=lambda *args, **kwargs: write_snapshot(*args, **kwargs),
    run_unlimited_svg=lambda **kwargs: _run_unlimited_svg(**kwargs),
    run_kandinsky3d=lambda **kwargs: _run_kandinsky3d(**kwargs),
))


def _run_unlimited_svg(**kwargs):
    from h3_app import unlimited_svg
    from h3_models import resolve_hf_token

    return unlimited_svg.run(
        **kwargs,
        runtime=_runtime_config(),
        free_gpu=free_comfy_vram,
        hf_token=resolve_hf_token(),
    )


def _run_kandinsky3d(**kwargs):
    from h3_app import kandinsky3d
    from h3_models import resolve_hf_token

    return kandinsky3d.image_to_3d(
        **kwargs,
        runtime=_runtime_config(),
        free_gpu=free_comfy_vram,
        hf_token=resolve_hf_token(),
    )


H3 = H3Handlers(H3Services(
    # Late-bound so tests that replace this module's generator reach the callbacks.
    runtime_config=lambda: _runtime_config(),
    generate=lambda *args, **kwargs: generate(*args, **kwargs),
    download_url=lambda video, request: MEDIA.absolute_video_download_url(video, request),
))


PROMPTS = PromptController(PromptServices(_runtime_config=lambda: _runtime_config()))
_RUNTIME_OVERRIDE: RuntimeConfig | None = None


def set_runtime_override(runtime: RuntimeConfig | None) -> None:
    """Override runtime paths when building the UI for an alternate root (e.g. Workshop)."""
    global _RUNTIME_OVERRIDE
    _RUNTIME_OVERRIDE = runtime


def _runtime_config() -> RuntimeConfig:
    """Build an explicit service context from startup configuration."""
    if _RUNTIME_OVERRIDE is not None:
        return _RUNTIME_OVERRIDE
    return replace(
        RUNTIME,
        input_root=INPUT_DIR,
        output_root=OUTPUT_DIR,
        thumbnail_root=GALLERY_THUMBNAILS_DIR,
        comfy_url=COMFY_URL,
        comfy_dir=COMFY_DIR,
        models_config=MODELS_CONFIG,
        attention_backend=SERVER_ATTENTION_BACKEND,
        dense_attention_backend=SERVER_DENSE_ATTENTION_BACKEND,
        memory_profile=SERVER_MEMORY_PROFILE,
        request_timeout=REQUEST_TIMEOUT,
        generation_timeout=GENERATION_TIMEOUT,
        poll_seconds=POLL_SECONDS,
        outputs_dir=OUTPUTS_DIR,
        gallery_limit=GALLERY_LIMIT,
        gallery_metadata_cache_limit=GALLERY_METADATA_CACHE_LIMIT,
    )


def build_server(demo: gr.Blocks, allowed_paths: list[str]) -> FastAPI:
    page_static = Path(__file__).with_name("page_static")
    theme = page_static.joinpath("theme.js").read_text(encoding="utf-8")
    typography = page_static.joinpath("typography.css").read_text(encoding="utf-8")
    css = getattr(demo, "h3_css", None)
    if not isinstance(css, str):
        css = H3_SETUP_CSS
    return server_routes.build_server(
        demo,
        allowed_paths,
        server_routes.ServerConfig(
            COMFY_URL,
            OUTPUT_DIR,
            OUTPUTS_DIR,
            LTX25_WORKFLOWS,
            LTX25_WORKFLOW_TEMPLATE_DIR,
            VIDEO_EXTENSIONS,
            MEDIA_IMAGE_EXTENSIONS,
            AUDIO_EXTENSIONS,
            css,
            GALLERY_THUMBNAILS_DIR,
            initial_head=(
                '<link rel="preconnect" href="https://fonts.googleapis.com">'
                '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
                '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..700&amp;family=JetBrains+Mono:wght@400;500;600&amp;display=swap">'
                '<style>html[data-theme="dark"],html[data-theme="dark"] body{background:#0e1013;color:#f2f4f8}'
                'html[data-theme="light"],html[data-theme="light"] body{background:#dfe5e1;color:#202e2b}</style>'
                f'<style data-typography>{typography}</style>'
                f'<script data-studio>{theme}</script>'
            ),
        ),
    )


def ensure_lightvae(video_encoder: str, decoder: str) -> bool:
    return model_service.ensure_lightvae(video_encoder, decoder, runtime=_runtime_config())


def _require_gpu() -> None:
    if not comfy_enabled():
        raise H3Error(unavailable_backend_message())


def api_get(path: str, **kwargs: Any) -> requests.Response:
    _require_gpu()
    return ComfyClient(COMFY_URL, REQUEST_TIMEOUT, HTTP).get(path, **kwargs)


def api_post(path: str, **kwargs: Any) -> requests.Response:
    _require_gpu()
    return ComfyClient(COMFY_URL, REQUEST_TIMEOUT, HTTP).post(path, **kwargs)


def object_info() -> dict[str, Any]:
    return api_get("/object_info").json()


def resolve_sol_policy(attention_mode, mode, width, height, duration, first_image, last_image, use_turbo=False):
    from h3_app.policy import resolve_sol_policy as shared_sol_policy
    return shared_sol_policy(attention_mode, mode, width, height, duration, first_image, last_image,
                             use_turbo, attention_backend=SERVER_ATTENTION_BACKEND)


def stage_file(
    path: str, category: str, transcode_video: bool = False, reuse: bool = False
) -> str:
    return staging.stage_file(
        path, category, transcode_video, reuse, runtime=_runtime_config()
    )


def _submission_signature(builder):
    """``builder``'s signature without the output naming each submission supplies."""
    signature = inspect.signature(builder)
    return signature.replace(parameters=[
        parameter for parameter in signature.parameters.values()
        if parameter.name not in {"output_stamp", "output_nonce"}
    ])


def _output_naming() -> dict[str, str]:
    return {"output_stamp": str(int(time.time())), "output_nonce": uuid.uuid4().hex[:8]}


def build_fl2va_graph(*, first_image, last_image, voice_reference_audios=None,
                      reuse_unchanged_inputs: bool = True, **settings) -> dict[str, Any]:
    """Stage the frames and voice samples, then build with a fresh output name."""
    def staged(path, category):
        return stage_file(path, category, reuse=reuse_unchanged_inputs) if path else None

    return h3_workflow.build_fl2va_graph(
        first_image=staged(first_image, "keyframes"),
        last_image=staged(last_image, "keyframes"),
        voice_reference_audios=[staged(path, "fl2va_voice_audios") for path in voice_reference_audios or []],
        reuse_unchanged_inputs=reuse_unchanged_inputs,
        **settings,
        **_output_naming(),
    )


build_fl2va_graph.__signature__ = _submission_signature(h3_workflow.build_fl2va_graph)


def build_ref2va_graph(*, reference_images, reference_videos, reference_audios,
                       reuse_unchanged_inputs: bool = True, **settings) -> dict[str, Any]:
    """Stage the reference media, then build with a fresh output name."""
    return h3_workflow.build_ref2va_graph(
        reference_images=[stage_file(path, "reference_images", reuse=reuse_unchanged_inputs)
                          for path in reference_images],
        reference_videos=[stage_file(path, "reference_videos", transcode_video=True,
                                     reuse=reuse_unchanged_inputs) for path in reference_videos],
        reference_audios=[stage_file(path, "reference_audios", reuse=reuse_unchanged_inputs)
                          for path in reference_audios],
        reuse_unchanged_inputs=reuse_unchanged_inputs,
        **settings,
        **_output_naming(),
    )


build_ref2va_graph.__signature__ = _submission_signature(h3_workflow.build_ref2va_graph)


def build_remake_graph(**settings) -> dict[str, Any]:
    """Build a Remake graph, already staged, with a fresh output name."""
    return h3_workflow.build_remake_graph(**settings, **_output_naming())


def build_ltx25_graph(
    *,
    model_choice: str = DEFAULT_LTX25_MODEL,
    prompt: str,
    negative_prompt: str,
    first_image: str | None,
    width: int,
    height: int,
    duration: float,
    fps: float,
    seed: int,
    cfg: float,
    sampler_name: str,
    image_strength: float,
    middle_image: str | None = None,
    middle_time: float = LTX25_DEFAULTS["middle_time"],
    middle_strength: float = LTX25_DEFAULTS["middle_strength"],
    end_image: str | None = None,
    end_strength: float = LTX25_DEFAULTS["end_strength"],
    reference_images: tuple[str, ...] = (),
) -> dict[str, Any]:
    first_image = stage_file(first_image, "ltx25_keyframes") if first_image else None
    middle_image = stage_file(middle_image, "ltx25_keyframes") if middle_image else None
    end_image = stage_file(end_image, "ltx25_keyframes") if end_image else None
    reference_sheet = None
    if reference_images:
        from PIL import Image, ImageOps

        count = len(reference_images)
        columns = min(3, count)
        rows = math.ceil(count / columns)
        panel_width, panel_height = (width // columns, height // rows)
        with tempfile.TemporaryDirectory() as temporary:
            sheet = Image.new("RGB", (width, height), "black")
            for index, path in enumerate(reference_images):
                with Image.open(path) as source:
                    panel = ImageOps.contain(
                        ImageOps.exif_transpose(source).convert("RGB"),
                        (panel_width - 8, panel_height - 8),
                    )
                x = index % columns * panel_width + (panel_width - panel.width) // 2
                y = index // columns * panel_height + (panel_height - panel.height) // 2
                sheet.paste(panel, (x, y))
            sheet_path = Path(temporary) / "reference_sheet.png"
            sheet.save(sheet_path)
            reference_sheet = stage_file(str(sheet_path), "ltx25_references")
    return ltx_workflow.build_ltx25_graph(
        model_choice=model_choice,
        prompt=prompt,
        negative_prompt=negative_prompt,
        first_image=first_image,
        width=width,
        height=height,
        duration=duration,
        fps=fps,
        seed=seed,
        cfg=cfg,
        sampler_name=sampler_name,
        image_strength=image_strength,
        middle_image=middle_image,
        middle_time=middle_time,
        middle_strength=middle_strength,
        end_image=end_image,
        end_strength=end_strength,
        reference_sheet=reference_sheet,
        output_stamp=str(int(time.time())),
        output_nonce=uuid.uuid4().hex[:8],
    )


required_seedvr2_image_upscale_nodes = (
    upscale_workflow.required_seedvr2_image_upscale_nodes
)
required_cq_image_enhance_nodes = upscale_workflow.required_cq_image_enhance_nodes
build_cq_image_enhance_graph = upscale_workflow.build_cq_image_enhance_graph


def build_seedvr2_image_upscale_graph(
    *,
    source_images: list[tuple[str, str, float]],
    seed: int,
    models: ModelConfig,
    model_choice: str = DEFAULT_SEEDVR2_MODEL,
    output_token: str,
) -> dict[str, Any]:
    return upscale_workflow.build_seedvr2_image_upscale_graph(
        source_images=source_images,
        seed=seed,
        models=models,
        model_choice=model_choice,
        output_token=output_token,
        output_stamp=str(int(time.time())),
        output_nonce=uuid.uuid4().hex[:8],
    )


required_upscale_nodes = upscale_workflow.required_upscale_nodes


def build_face_refine_graph(*, refinement: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return build_h3_face_refine_graph(
        refinement={**refinement, "_attention_backend": SERVER_ATTENTION_BACKEND}, **kwargs,
    )


def build_upscale_graph(
    *,
    option: str,
    source_video: str,
    seed: int,
    models: ModelConfig,
    seedvr2_model: str = DEFAULT_SEEDVR2_MODEL,
    ltx25_model: str = DEFAULT_LTX25_MODEL,
    prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
    fps: float = 24.0,
    refinement=None,
    output_stamp: str | None = None,
    output_nonce: str | None = None,
) -> tuple[dict[str, Any], int]:
    if option == H3_REFINEMENT:
        refinement = {**(refinement or {}), "_attention_backend": SERVER_ATTENTION_BACKEND}
    return upscale_workflow.build_upscale_graph(
        option=option,
        source_video=source_video,
        seed=seed,
        models=models,
        seedvr2_model=seedvr2_model,
        ltx25_model=ltx25_model,
        prompt=prompt,
        width=width,
        height=height,
        target_width=target_width,
        target_height=target_height,
        fps=fps,
        refinement=refinement,
        output_stamp=output_stamp if output_stamp is not None else str(int(time.time())),
        output_nonce=output_nonce if output_nonce is not None else uuid.uuid4().hex[:8],
    )


def output_context() -> OutputContext:
    job = CURRENT_JOB.get()
    return OutputContext(_runtime_config(), job.output_token if job else None)


def _submission(prompt_id, graph=None):
    if isinstance(prompt_id, PromptId):
        return prompt_id.submission
    job = CURRENT_JOB.get()
    return Submission(
        str(prompt_id),
        graph or {},
        ComfyClient(COMFY_URL, REQUEST_TIMEOUT, HTTP),
        time.monotonic() + GENERATION_TIMEOUT,
        GENERATION_TIMEOUT,
        POLL_SECONDS,
        job=job,
        check_cancelled=job.check if job else lambda: None,
    )


COMFY_START_WAIT = 600.0


def wait_for_comfy(timeout: float = COMFY_START_WAIT) -> None:
    """Wait for a ComfyUI that is still starting: the UI opens before its API does.

    Returns at once when ComfyUI answers; an interrupt still stops the waiting job.
    """
    _require_gpu()
    deadline, error = time.monotonic() + timeout, None
    while True:
        try:
            api_get("/system_stats", timeout=5)
            return
        except requests.ConnectionError as exc:
            error = exc
        if time.monotonic() >= deadline:
            raise H3Error(f"ComfyUI did not start within {timeout:g}s: {error}")
        job = CURRENT_JOB.get()
        if job is not None:
            job.check()
        time.sleep(2.0)


def submit_prompt(graph: dict[str, Any], client_id: str) -> str:
    tela_sidecar.free_tela_vram()
    wait_for_comfy()
    return ExecutionRunner(
        _runtime_config(),
        ComfyClient(COMFY_URL, REQUEST_TIMEOUT, HTTP),
        JOBS,
        connect=websocket.create_connection,
    ).submit(graph, client_id, CURRENT_JOB.get())


def websocket_url(client_id: str) -> str:
    parsed = urlsplit(COMFY_URL)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = f"{parsed.path.rstrip('/')}/ws"
    return urlunsplit((scheme, parsed.netloc, path, f"clientId={quote(client_id)}", ""))


def stream_comfy_progress(ws, prompt_id, graph, started):
    submission = _submission(prompt_id, graph)
    if submission.socket is None:
        submission.socket = ws
    yield from submission.progress()


def poll_comfy_progress(prompt_id, graph):
    yield from _submission(prompt_id, graph).progress()


def wait_for_history(prompt_id):
    return _submission(prompt_id).history()


def resolve_output(history: dict[str, Any], queued_at: float) -> Path:
    return outputs.resolve_output(history, queued_at, context=output_context())


def resolve_audio_output(history: dict[str, Any], queued_at: float) -> Path:
    return outputs.resolve_audio_output(history, queued_at, context=output_context())


def resolve_image_outputs(
    history: dict[str, Any], queued_at: float, expected_count: int
) -> list[Path]:
    return outputs.resolve_image_outputs(
        history, queued_at, expected_count, context=output_context()
    )


def resolve_seedvr2_input_upscale_outputs(
    history: dict[str, Any],
    queued_at: float,
    output_token: str,
    slot_keys: Iterable[str],
) -> dict[str, Path]:
    return outputs.resolve_seedvr2_input_upscale_outputs(
        history, queued_at, output_token, slot_keys, context=output_context()
    )


def postprocess_video(source: Path, option: str) -> Path:
    return media_tools.postprocess_video(source, option, runtime=_runtime_config())


def probe_video_metadata(source: Path) -> VideoMetadata:
    return media_tools.probe_video_metadata(source)


def unload_comfy_models(**kwargs) -> None:
    """Explicitly clear model residency only when the user opts into it."""
    api_post("/api/free", json={"unload_models": True, "free_memory": True}, **kwargs)


def free_comfy_vram(timeout: float = 60.0, *, fast_path: bool = False) -> None:
    """Unload ComfyUI models before another process takes the GPU, and wait for it.

    /free only queues flags. Unchanged global free VRAM is not acknowledgement:
    wait for ComfyUI's own reported Torch allocation to clear instead.
    """
    if not comfy_enabled():
        unload_prompt_rewriter()
        return
    _require_gpu()
    unload_prompt_rewriter()
    from h3_app.comfy import verified_release
    from h3_app.jobs import check_cancelled

    verified_release(api_get, unload_comfy_models, check_cancelled, timeout=timeout, fast_path=fast_path)


llm_runtime.services = llm_runtime.RuntimeServices(
    runtime=lambda: _runtime_config(),
    free_gpu=lambda: free_comfy_vram(),
)
tela_sidecar.configure_comfy_vram_releaser(lambda timeout: free_comfy_vram(timeout, fast_path=True))


@gpu_maintenance("unload")
def unload_all_models() -> tuple[str, str]:
    """Unload every resident ComfyUI model and refresh the backend summary."""
    if not comfy_enabled():
        if has_local_gpu():
            from h3_app.gpu_runtime import release_local_gpu_workers

            release_local_gpu_workers(strict=True)
            label = "Local Studio" if is_local_studio() else "Local Workshop"
            return (f"{label} GPU workers unloaded and VRAM released.", backend_status())
        return (unavailable_backend_message(), backend_status())
    # The unload lease already ran registered backend hooks once.
    try:
        free_comfy_vram()
        return (
            "Managed models unloaded and ComfyUI memory release verified.",
            backend_status(),
        )
    except Exception as exc:
        return (f"ComfyUI VRAM release failed: {exc}.", backend_status())


GALLERY_PAGE_SIZE = 48


def _catalog_inventory(mode, limit):
    from h3_app.media_catalog import catalog_inventory

    return catalog_inventory(mode, limit)


def backend_status() -> str:
    return backend_snapshot()["raw"]


def backend_snapshot() -> dict[str, Any]:
    """Capture the device once and expose structured data alongside the legacy summary."""

    def snapshot(mode, label, raw, *, gpu=None, free=None, total=None, capabilities=None, profiles=None):
        connected = mode == "studio"
        can_unload = connected or bool(gpu)
        vram = None
        if isinstance(total, (int, float)) and total > 0:
            total = round(total, 1)
            free = round(free, 1) if free is not None else None
            used = max(0, round(total - free, 1)) if free is not None else None
            vram = dict(
                free_gib=free,
                total_gib=total,
                used_gib=used,
                used_pct=round(used / total * 100, 1) if total and used is not None else None,
            )
        return dict(
            mode=mode,
            status_label=label,
            headline=f"Connected · {gpu}" if connected else raw.split(" — ")[0],
            message=raw.splitlines()[0],
            raw=raw,
            gpu=gpu,
            vram=vram,
            can_open_comfyui=connected or mode == "attention",
            can_unload_vram=can_unload,
            ownership="attached" if connected else "none",
            activity=None,
            actions=["unload"] if can_unload else [],
            last_error=raw if mode == "attention" else None,
            profiles=profiles or [],
            capabilities=[
                dict(label=name, value=value)
                for name, value in (
                    capabilities
                    or {
                        "ComfyUI": "Not attached",
                        "Memory profile": "Local GPU workers" if gpu else "CPU only",
                    }
                ).items()
            ],
        )

    if is_local_studio() and not comfy_enabled():
        if has_local_gpu():
            from h3_app.gpu_runtime import gpu_memory

            info = local_gpu_summary()
            mem = gpu_memory()
            if mem is not None:
                vram_text = f" · {mem[0] / 1024:.1f}/{mem[1] / 1024:.1f} GiB VRAM free"
            elif info["vram_mib"]:
                vram_text = f" · {int(info['vram_mib']) / 1024:.1f} GiB VRAM"
            else:
                vram_text = ""
            gpu_label = str(info["gpu_name"] or "Local CUDA GPU")
            enabled_names = ", ".join(info["capabilities"]) or "cloud APIs"
            return snapshot(
                "local_studio",
                "Local Studio",
                f"Local Studio · {gpu_label}{vram_text} — Local GPU workers enabled ({enabled_names}); "
                "ComfyUI is not attached (start with --comfy or H3_COMFY_ENABLED=1 to enable ComfyUI engines).",
                gpu=gpu_label,
                free=mem[0] / 1024 if mem else None,
                total=mem[1] / 1024 if mem else (info["vram_mib"] or 0) / 1024,
            )
        return snapshot(
            "local_studio",
            "Local Studio",
            "Local Studio · No local CUDA GPU detected (ComfyUI is not attached). "
            "Cloud APIs, prompt writers, Media library and project editing remain available.",
        )
    if is_cpu_only():
        if has_local_gpu():
            info = local_gpu_summary()
            gpu_label = f"{info['gpu_name']} ({info['vram_mib']} MiB)" if info["gpu_name"] else "Local CUDA GPU"
            return snapshot(
                "workshop",
                "Workshop · Local GPU",
                f"Workshop + Local GPU · {gpu_label} — VoiceDesign, Stable Audio, Dub/ASR tools and "
                "Kandinsky ImageSR Flash are enabled locally (ComfyUI and heavy Studio models remain disabled).",
                gpu=gpu_label,
            )
        return snapshot(
            "workshop",
            "CPU Workshop",
            "CPU Workshop · No GPU backend attached (ComfyUI, SGLang-Omni and GPU workers are disabled). "
            "All UI pages, Media library, Models manager (on Modal), prompt writers, project editing and GPT Image API remain available.",
        )
    try:
        stats = api_get("/system_stats").json()
        live_nodes = set(object_info())
        devices = stats.get("devices", [])
        device = devices[0] if devices else {}
        gpu = device.get("name", "unknown GPU")
        vram_total = device.get("vram_total")
        vram_free = device.get("vram_free")
        if isinstance(vram_total, (int, float)) and isinstance(vram_free, (int, float)):
            vram_text = f" · {vram_free / 2**30:.1f}/{vram_total / 2**30:.1f} GiB VRAM free"
        elif isinstance(vram_total, (int, float)):
            vram_text = f" · {vram_total / 2**30:.1f} GiB VRAM"
        else:
            vram_text = ""
        models = MODELS.load_model_config()
        easycache_status = "available" if "EasyCache" in live_nodes else "unavailable"
        fbcache_status = "available" if "H3FirstBlockCache" in live_nodes else "unavailable"
        accelerator_status = "available" if "MiniMaxH3Accelerator" in live_nodes else "unavailable"
        spectrum_status = "available" if "SpectrumApplyMiniMaxH3" in live_nodes else "unavailable"
        profiles = []

        def add_profile(name, detail):
            profiles.append({"name": name, "detail": detail.lstrip("·| ").replace("`", "")})
            profile_lines.append(f"**{name}** {detail}")

        profile_lines = [
            f"**H3 Accelerator**: {accelerator_status}",
            f"**Spectrum accelerator**: {spectrum_status}",
        ]
        for profile in models.profiles.values():
            add_profile(f"{profile.label}", f"· FL2VA `{profile.fl2va}` · Ref2VA `{profile.ref2va}`")
        for label, filename in (
            ("PDMD / 4-step", models.pdmd_4step_lora),
            ("DMAD / 4-step · shifts 12/2", models.dmad_4step_lora),
            ("DMAD / 8-step · shifts 12/2", models.dmad_8step_lora),
        ):
            if filename:
                add_profile(
                    f"{label} (experimental)",
                    f"| LoRA `{filename}` | FL2VA / Ref2VA | Euler/simple | strength 1.0 | downloads on first use",
                )
        if models.larry_turbo_lora:
            add_profile(
                "Larry Turbo v4-600 EMA",
                f"| LoRA `{models.larry_turbo_lora}` | 6-step default | strength 1.0 | custom loader/sampler",
            )
        if models.turbo_lora:
            add_profile(
                "LightX2V Turbo / 4-step 768p",
                f"· FL2VA v1.3 `{models.turbo_lora}` · Ref2VA v1.0 `{models.turbo_ref_lora}` · strength 1.0",
            )
        if models.turbo_8step_lora:
            add_profile(
                "LightX2V Turbo v1.2 / 8-step 768p",
                f"· FL2VA `{models.turbo_8step_lora}` · Ref2VA `{models.turbo_8step_ref_lora}` · 8-step default · strength 1.0 · FL2VA and Ref2VA",
            )
        for label, filename, step_count in (
            ("LightX2V Turbo Fusion v1.0 / 4-step Full", models.turbo_fusion_4step_full_lora, 4),
            ("LightX2V Turbo Fusion v1.0 / 8-step Full", models.turbo_fusion_8step_full_lora, 8),
        ):
            if filename:
                add_profile(
                    f"{label}",
                    f"| LoRA `{filename}` | T2VA / I2VA / Ref2VA | Euler / shifts 12/3 | {step_count}-step default | strength 1.0 | downloads on first use",
                )
        raw = (
            f"Connected · {gpu}{vram_text} · sparse: {SERVER_ATTENTION_BACKEND} · dense: {SERVER_DENSE_ATTENTION_BACKEND} · memory: {SERVER_MEMORY_PROFILE} · FirstBlockCache: {fbcache_status} · EasyCache: {easycache_status}  \n"
            + "  \n".join(profile_lines)
        )
        return snapshot(
            "studio",
            "Ready",
            raw,
            gpu=gpu,
            profiles=profiles,
            total=vram_total / 2**30 if isinstance(vram_total, (float, int)) else None,
            free=vram_free / 2**30 if isinstance(vram_free, (float, int)) else None,
            capabilities={
                "Sparse attention": SERVER_ATTENTION_BACKEND,
                "Dense attention": SERVER_DENSE_ATTENTION_BACKEND,
                "Memory profile": SERVER_MEMORY_PROFILE,
                "FirstBlockCache": fbcache_status.capitalize(),
                "EasyCache": easycache_status.capitalize(),
                "H3 Accelerator": accelerator_status.capitalize(),
                "Spectrum accelerator": spectrum_status.capitalize(),
            },
        )
    except Exception as exc:
        return snapshot(
            "attention",
            "Backend needs attention",
            f"Backend unavailable: {type(exc).__name__}",
            capabilities={"ComfyUI": "Unavailable"},
        )


def _generation_services() -> generation_services.GenerationServices:
    return generation_services.GenerationServices(
        workflows=generation_services.WorkflowsServices(
            build_fl2va_graph=build_fl2va_graph,
            build_ltx25_graph=build_ltx25_graph,
            build_ref2va_graph=build_ref2va_graph,
            build_remake_graph=build_remake_graph,
            build_upscale_graph=build_upscale_graph,
            build_face_refine_graph=build_face_refine_graph,
        ),
        media=generation_services.MediaServices(
            postprocess_video=postprocess_video,
            probe_video_metadata=probe_video_metadata,
            resolve_audio_output=resolve_audio_output,
            resolve_image_outputs=resolve_image_outputs,
            resolve_output=resolve_output,
            stage_file=stage_file,
        ),
        models=generation_services.ModelsServices(
            ensure_audio_vae=MODELS.ensure_audio_vae,
            ensure_base_video_vae=MODELS.ensure_base_video_vae,
            ensure_h3_latent_upscaler_model=MODELS.ensure_h3_latent_upscaler_model,
            ensure_h3_temporal_upscaler_model=MODELS.ensure_h3_temporal_upscaler_model,
            ensure_h3_semantic_bridge=MODELS.ensure_h3_semantic_bridge,
            ensure_h3_codecopsd=MODELS.ensure_h3_codecopsd,
            ensure_h3_silent_acting=MODELS.ensure_h3_silent_acting,
            ensure_h3_veda_predictor=MODELS.ensure_h3_veda_predictor,
            ensure_h3_text_encoder=MODELS.ensure_h3_text_encoder,
            ensure_int8_video_vae=MODELS.ensure_int8_video_vae,
            ensure_lightvae=ensure_lightvae,
            ensure_ltx25_models=MODELS.ensure_ltx25_models,
            ensure_ltx25_ingredients_model=MODELS.ensure_ltx25_ingredients_model,
            ensure_ltx25_upscale_models=MODELS.ensure_ltx25_upscale_models,
            ensure_h3_regenerate_models=MODELS.ensure_h3_regenerate_models,
            ensure_music3_models=MODELS.ensure_music3_models,
            ensure_qwen_image21_models=MODELS.ensure_qwen_image21_models,
            ensure_yue2_models=MODELS.ensure_yue2_models,
            ensure_ace_music_flash_models=MODELS.ensure_ace_music_flash_models,
            ensure_model_keys=lambda keys: MODELS.ensure_model_keys(keys),
            ensure_profile_model=MODELS.ensure_profile_model,
            ensure_seedvr2_upscale_models=MODELS.ensure_seedvr2_upscale_models,
            ensure_single_frame_image_vae=MODELS.ensure_single_frame_image_vae,
            ensure_trt_video_vae_engine=MODELS.ensure_trt_video_vae_engine,
            ensure_turbo_lora=MODELS.ensure_turbo_lora,
            load_model_config=MODELS.load_model_config,
            missing_ltx25_model_names=MODELS.missing_ltx25_model_names,
            missing_music3_model_names=MODELS.missing_music3_model_names,
            missing_qwen_image21_model_names=MODELS.missing_qwen_image21_model_names,
            missing_yue2_model_names=MODELS.missing_yue2_model_names,
            missing_ace_music_flash_model_names=MODELS.missing_ace_music_flash_model_names,
            trt_vae_decoder_paths=MODELS.trt_vae_decoder_paths,
            unload_comfy_models=unload_comfy_models,
            h3_text_encoder_settings=h3_text_encoder_settings,
            model_file_is_ready=model_file_is_ready,
            unload_prompt_rewriter=unload_prompt_rewriter,
        ),
        execution=generation_services.ExecutionServices(
            object_info=object_info,
            poll_comfy_progress=poll_comfy_progress,
            stream_comfy_progress=stream_comfy_progress,
            submit_prompt=submit_prompt,
            wait_for_history=wait_for_history,
        ),
        policy=generation_services.PolicyServices(
            resolve_request_settings=H3.resolve_request_settings,
            resolve_sol_policy=resolve_sol_policy,
        ),
    )


def generate(
    mode: str,
    model_profile: str,
    text_encoder: str,
    stage_model_offload: bool,
    generation_mode: str,
    turbo_variant: str,
    prompt: str,
    first_image: str | None,
    last_image: str | None,
    ref_image_1: Any,
    ref_image_2: Any,
    ref_image_3: Any,
    ref_image_4: Any,
    ref_image_5: Any,
    ref_image_6: Any,
    ref_image_7: Any,
    ref_image_8: Any,
    ref_image_9: Any,
    ref_video_1: Any,
    ref_video_2: Any,
    ref_video_3: Any,
    ref_audio_1: Any,
    ref_audio_2: Any,
    ref_audio_3: Any,
    duration: float,
    width: int,
    height: int,
    steps: int,
    scheduler: str,
    seed: int,
    attention_mode: str,
    sla_preset: str,
    sol_tau: float,
    sol_thresh_type: str,
    sol_exact_mode: str,
    sol_dense_steps: int,
    sol_step_off: float,
    sol_sink_tokens: int,
    cache_mode: str,
    fbcache_preset: str,
    fbcache_threshold: float,
    fbcache_start: float,
    fbcache_end: float,
    fbcache_max_hits: int,
    fbcache_temporal_guard: bool,
    easycache_threshold: float,
    easycache_start: float,
    easycache_end: float,
    easycache_verbose: bool,
    ref_image_size: str,
    postprocess: str,
    reuse_unchanged_inputs: bool = True,
    latent_upscale: bool = False,
    latent_upscaler_model: str = DEFAULT_H3_LATENT_UPSCALER_MODEL,
    latent_upscale_refine_steps: int = 2,
    latent_upscale_method: str = H3_LATENT_UPSCALE_STANDARD,
    upscale_force_offload: bool = False,
    upscale_resolution: str = DEFAULT_UPSCALE_RESOLUTION,
    seedvr2_model: str = DEFAULT_SEEDVR2_MODEL,
    ltx25_model: str = DEFAULT_LTX25_MODEL,
    use_int8_vae: bool = False,
    use_trt_vae: bool = False,
    image_vae: str = DEFAULT_IMAGE_VAE,
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_frames: int = DEFAULT_IMAGE_FRAMES,
    semantic_bridge: bool = True,
    semantic_bridge_alpha: float = 0.1,
    fl2va_audio_1: Any = None,
    fl2va_audio_2: Any = None,
    fl2va_audio_3: Any = None,
    encoder_small_input: bool = False,
    use_lynnreal_vae: bool = False,
    latent_upscale_refine_lora: str = "Same as generation",
    video_encoder: str = "Original",
    lightvae_decoder: str = "none",
    use_sol_vae: bool = False,
    auto_megapixels: str = DEFAULT_AUTO_RESOLUTION_MEGAPIXELS,
    image_edit_size: str = "Match first image size",
    face_refine: bool = False,
    face_refine_strength: float = 0.4,
    codecopsd: bool = DEFAULT_CODECOPSD,
    codecopsd_pruning: str = DEFAULT_CODECOPSD_PRUNING,
    codecopsd_drop_rate: int = DEFAULT_CODECOPSD_DROP_RATE,
    codecopsd_vlm_drop: bool = DEFAULT_CODECOPSD_VLM_DROP,
    temporal_latent_upscale: bool = DEFAULT_TEMPORAL_LATENT_UPSCALE,
    temporal_latent_upscale_mode: str = DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE,
    temporal_latent_upscale_steps: int = DEFAULT_TEMPORAL_LATENT_UPSCALE_STEPS,
    accelerator_preset: str = DEFAULT_H3_ACCELERATOR_PRESET,
    silent_acting: bool = DEFAULT_SILENT_ACTING,
    silent_acting_strength: float = DEFAULT_SILENT_ACTING_STRENGTH,
    use_crisp_vae: bool = False,
    progress=gr.Progress(track_tqdm=False),
):
    values = dict(locals())
    del values["progress"]
    request = generation_requests.H3Request.from_values(values)
    yield from h3_generation.generate(
        request,
        _generation_services(),
        _runtime_config(),
        run_context=RUN_CONTEXT.get(),
        progress=progress,
    )


soundstage_handlers = SoundstageHandlers(SoundstageServices(
    # Late-bound so the application's runtime hooks stay patchable.
    runtime_config=lambda: _runtime_config(),
    stage_file=lambda *args: stage_file(*args),
    generation_services=lambda: _generation_services(),
    free_gpu=lambda: free_comfy_vram(),
    resolve_result=lambda path: H3.resolve_result_path(path),
))


def _dubbing_media(mode):
    """Newest managed media of one kind for Dub & Translate's source picker."""
    inventory = _catalog_inventory(mode, DUBBING_LIBRARY_LIMIT)
    return list(inventory.paths) if inventory is not None else MEDIA.list_media_paths(mode)


dubbing_handlers = DubbingHandlers(DubbingServices(
    # Late-bound so the application's runtime hooks stay patchable.
    runtime_config=lambda: _runtime_config(),
    free_gpu=lambda: free_comfy_vram(),
    list_media=lambda mode: _dubbing_media(mode),
    generation_services=lambda: _generation_services(),
))


def _engine_deps():
    from h3_ui.engines import EngineDeps

    # Late-bound so the application's runtime hooks stay patchable.
    return EngineDeps(
        runtime_config=lambda: _runtime_config(),
        generation_services=lambda: _generation_services(),
        stage_file=lambda *args, **kwargs: stage_file(*args, **kwargs),
        interrupt=interrupt,
        models=lambda: MODELS,
        resolve_result=lambda path: H3.resolve_result_path(path),
        h3_take=lambda values, remake, progress: _remake_take(values, remake, progress),
        h3_defaults=lambda: storyboard_request_defaults(),
        qwen_take=lambda request, progress: _qwen_take(request, progress),
    )


def _remake_take(values, remake, progress):
    """One Remake run through the regular H3 generator."""
    yield from h3_generation.generate(
        generation_requests.H3Request.from_values(values),
        _generation_services(),
        _runtime_config(),
        run_context={},
        progress=progress,
        remake=remake,
    )


def _qwen_take(request, progress):
    """One Qwen Image 2.1 run through the regular generator."""
    yield from qwen_generation.generate_qwen_image21(
        request, _generation_services(), _runtime_config(), progress=progress,
    )


def _storyboard_take(values, storyboard, outputs):
    """One storyboard take through the regular H3 generator, reporting its saved latents."""
    request = generation_requests.H3Request.from_values(values)
    yield from h3_generation.generate(
        request,
        _generation_services(),
        _runtime_config(),
        run_context={},
        storyboard=storyboard,
        storyboard_outputs=outputs,
    )


_STORYBOARDS = None


def _storyboard_service():
    global _STORYBOARDS
    from h3_app.storyboard import StoryboardService

    if JOBS.store is None:
        raise H3Error("Storyboards need the workspace store, which isn't configured.")
    if _STORYBOARDS is None or _STORYBOARDS.store is not JOBS.store:
        _STORYBOARDS = StoryboardService(JOBS.store, lambda: _runtime_config())
    return _STORYBOARDS


def storyboard_request_defaults():
    """Every H3 generate value a storyboard may need: the signature's defaults, then the UI's."""
    from h3_app.storyboard import request_defaults
    from .h3.handlers import default_request

    values = request_defaults()
    values.update({
        name: parameter.default
        for name, parameter in inspect.signature(generate).parameters.items()
        if parameter.default is not inspect.Parameter.empty and name != "progress"
    })
    values.update(default_request(""))
    return values


def _storyboard_handlers():
    from .storyboard.handlers import StoryboardHandlers, StoryboardServices

    return StoryboardHandlers(StoryboardServices(
        service=_storyboard_service,
        generate_take=_storyboard_take,
        request_defaults=storyboard_request_defaults,
        enhance_prompt=PROMPTS.enhance_h3_prompt,
        free_gpu=lambda: free_comfy_vram(),
        publish=lambda path, metadata: write_snapshot(path, metadata),
    ))


def _soundstage_actions():
    from h3_ui.soundstage.bindings import SoundstageActions
    return SoundstageActions.of(soundstage_handlers, interrupt=interrupt)


def interrupt(request: gr.Request, family: str = "h3", job_id: str | None = None) -> str:
    try:
        from .job_admission import require_owner

        return JOBS.cancel(require_owner(request), family, api_get, api_post, job_id=job_id)
    except Exception as exc:
        return f"Interrupt failed: {exc}"


def compact_backend_status(detail: str) -> str:
    """Render a calm, glanceable status while retaining diagnostics separately."""
    if detail.startswith("Connected"):
        detail = "Connected · ComfyUI"
    return backend_status_html(detail)


def refresh_backend_views() -> tuple[str, str]:
    detail = backend_status()
    return (compact_backend_status(detail), detail)


def drama3_settings_state():
    """Return current global Drama 3 settings updates for System controls."""
    from h3_app.drama3.serving.config import (
        describe_drama3_settings,
        load_drama3_settings,
        model_choices_for_backend,
    )

    cfg = load_drama3_settings()
    return (
        cfg.backend,
        gr.update(choices=model_choices_for_backend(cfg.backend), value=cfg.active_model_key),
        describe_drama3_settings(cfg),
    )


def update_drama3_settings(backend: str, model: str):
    """Persist global Drama 3 serving settings and update dependent System controls."""
    from h3_app.drama3.serving.config import (
        apply_drama3_settings_update,
        model_choices_for_backend,
    )

    saved, status = apply_drama3_settings_update(backend, model)
    return (
        gr.update(choices=model_choices_for_backend(saved.backend), value=saved.active_model_key),
        status,
    )


def build_ui(
    *,
    runtime: RuntimeConfig | None = None,
    store=None,
    build_models=None,
    model_manager=None,
    model_groups=None,
    model_presets=None,
    on_workspace_import=None,
) -> gr.Blocks:
    """Compose the workspace using explicit catalogs and callbacks."""
    from .bootstrap import build_ui as compose_ui
    from .contracts import BootstrapCatalog, BootstrapServices
    from h3_app.jobs import JOBS
    from h3_app.workspace_store import default_store

    if runtime is not None:
        set_runtime_override(runtime)
    active_runtime = _runtime_config()
    JOBS.configure(store if store is not None else default_store(active_runtime.outputs_dir))
    from h3_app.media_catalog import configure_media_catalog

    configure_media_catalog(JOBS.store, _runtime_config)
    from h3_app.media import history_output_candidates
    from h3_app.catalog import LAYER_STAGING

    JOBS.history_outputs = lambda history, entry: [
        str(path)
        for path in history_output_candidates(
            _runtime_config().output_dir,
            history,
            VIDEO_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS,
        )
        if path.parent.name != LAYER_STAGING
    ]
    dubbing_actions = dubbing_handlers
    if not has_full_studio():
        dubbing_actions = DubbingHandlers(replace(
            dubbing_handlers.services,
            gpu=has_full_studio(),
            free_gpu=None if not comfy_enabled() else dubbing_handlers.services.free_gpu,
            generation_services=None if not comfy_enabled() else dubbing_handlers.services.generation_services,
        ))
    return compose_ui(
        BootstrapCatalog.from_mapping(globals(), COMFY_DIR=active_runtime.comfy_dir),
        BootstrapServices(
            api_get=api_get,
            api_post=api_post,
            auto_resolution_from_start_frame=auto_resolution_from_start_frame,
            backend_status=backend_status,
            backend_snapshot=backend_snapshot,
            compact_backend_status=compact_backend_status,
            compact_settings_summary=H3.compact_settings_summary,
            compile_trt_video_vae=MODELS.compile_trt_video_vae,
            delete_selected_gallery_media=MEDIA.delete_selected_gallery_media,
            describe_settings=H3.describe_settings,
            empty_generated_media_gallery=MEDIA.empty_generated_media_gallery,
            enhance_h3_prompt=PROMPTS.enhance_h3_prompt,
            fbcache_preset_defaults=fbcache_preset_defaults,
            generate_for_ui=H3.generate_for_ui,
            generate_with_ui_defaults=H3.generate_with_ui_defaults,
            soundstage_actions=_soundstage_actions(),
            dubbing_actions=dubbing_actions,
            engine_deps=_engine_deps(),
            soundstage_workspace=(JOBS.store, active_runtime.output_dir),
            storyboard_handlers=_storyboard_handlers(),
            drama3_settings_state=drama3_settings_state,
            update_drama3_settings=update_drama3_settings,
            generation_readiness_state=generation_readiness_state,
            image_vae_frame_updates=image_vae_frame_updates,
            import_gallery_media=MEDIA.import_gallery_media,
            input_image_frame_preset_updates=input_image_frame_preset_updates,
            interrupt=interrupt,
            latent_upscale_layout_updates=latent_upscale_layout_updates,
            list_media_paths=MEDIA.list_media_paths,
            gallery_media_download_path=MEDIA.gallery_media_download_path,
            mode_help=mode_help,
            postprocess_selected_gallery_media=MEDIA.postprocess_selected_gallery_media,
            prompt_writer_backend_visibility=PROMPTS.prompt_writer_backend_visibility,
            reference_prompt_help=reference_prompt_help,
            refresh_backend_views=refresh_backend_views,
            refresh_media_page=MEDIA.refresh_media_page,
            render_snapshot=render_snapshot,
            resolution_choice_updates=resolution_choice_updates,
            resolution_control_updates=resolution_control_updates,
            resolution_info_preview=resolution_info_preview,
            resolution_summary=resolution_summary,
            resolve_request_settings=H3.resolve_request_settings,
            result_format_layout_updates=result_format_layout_updates,
            result_settings_for_media=H3.result_settings_for_media,
            select_gallery_media=MEDIA.select_gallery_media,
            unload_all_models=unload_all_models,
            upscale_selected_input_images=MEDIA.upscale_selected_input_images,
        ),
        build_models=build_models,
        model_manager=model_manager,
        model_groups=model_groups,
        model_presets=model_presets,
        on_workspace_import=on_workspace_import,
    )


def selftest() -> None:
    from tests.__main__ import main as run_tests

    result = run_tests([])
    if result:
        raise SystemExit(result)


def main() -> None:
    if not os.getenv("MODAL_ENVIRONMENT"):
        from h3_runtime import apply_standalone_dotenv

        if apply_standalone_dotenv(SCRIPT_DIR):
            _refresh_runtime_from_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Start Local Studio with capability-gated local GPU support (without requiring ComfyUI).",
    )
    parser.add_argument(
        "--comfy",
        action="store_true",
        help="Attach a local ComfyUI backend when running with --local.",
    )
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if args.local:
        os.environ["H3_LOCAL_STUDIO"] = "1"
        os.environ.setdefault("H3_LOCAL_GPU", "auto")
        if args.comfy:
            os.environ["H3_COMFY_ENABLED"] = "1"
        else:
            os.environ.setdefault("H3_COMFY_ENABLED", "0")
        caps = runtime_capabilities()
        gpu_desc = (
            f"{caps['gpu_name']} ({caps['vram_mib']} MiB)"
            if caps["gpu_name"]
            else ("enabled" if caps["local_gpu"] else "none detected")
        )
        enabled_features = [k for k, v in caps["features"].items() if v]
        print(
            f"[h3-ui] Local Studio mode · GPU: {gpu_desc} · ComfyUI: {'attached' if caps['comfy'] else 'off'} · "
            f"Enabled: {', '.join(enabled_features) or 'cloud/prep only'}",
            flush=True,
        )
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    allowed_paths = [str(OUTPUT_DIR.resolve()), str(OUTPUTS_DIR.resolve())]
    print(
        "[h3-ui] Runtime configuration:",
        {
            "comfy_url": COMFY_URL,
            "comfy_dir": str(COMFY_DIR),
            "models_config": str(MODELS_CONFIG),
            "comfy_output": str(OUTPUT_DIR),
            "gradio_output": str(OUTPUTS_DIR),
            "attention_backend": SERVER_ATTENTION_BACKEND,
            "dense_attention_backend": SERVER_DENSE_ATTENTION_BACKEND,
            "allowed_paths": allowed_paths,
        },
        flush=True,
    )
    if comfy_enabled():
        from h3_ui.snapshot_preload import run_before_serving

        # Modal's preloaded endpoints load models here, before the workspace opens.
        run_before_serving()
    demo = build_ui().queue(default_concurrency_limit=1, max_size=8)
    app = build_server(demo, allowed_paths)
    host = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    cloudflare_enabled, share_enabled = public_url_settings()
    shutdown_requested = threading.Event()

    def handle_shutdown(signum, frame):
        shutdown_requested.set()
        server.should_exit = True
        server.force_exit = True

    try:
        signal.signal(signal.SIGINT, handle_shutdown)
    except (ValueError, AttributeError):
        pass
    try:
        signal.signal(signal.SIGTERM, handle_shutdown)
    except (ValueError, AttributeError):
        pass
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, handle_shutdown)
        except (ValueError, AttributeError):
            pass
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="info",
            proxy_headers=True,
            forwarded_allow_ips="*",
            **UVICORN_WEBSOCKET_OPTIONS,
        )
    )
    server_thread = threading.Thread(target=server.run, daemon=True)
    cloudflare_process = None
    server_thread.start()
    try:
        while server_thread.is_alive() and not server.started:
            if shutdown_requested.wait(timeout=0.1):
                break
        if (
            server_thread.is_alive()
            and server.started
            and not shutdown_requested.is_set()
        ):
            if cloudflare_enabled:
                cloudflare_process = launch_cloudflare(
                    port,
                    cache_dir=SCRIPT_DIR / ".cache" / "cloudflared",
                    stop=shutdown_requested,
                )
            if share_enabled:
                share_url = start_gradio_share(
                    lambda: gradio_networking.setup_tunnel(
                        local_host="127.0.0.1",
                        local_port=port,
                        share_token=demo.share_token,
                        share_server_address=getattr(
                            demo, "share_server_address", None
                        ),
                        share_server_tls_certificate=getattr(
                            demo, "share_server_tls_certificate", None
                        ),
                    ),
                    stop=shutdown_requested,
                )
                # The workspace carries queue updates over WebSockets, so a
                # Cloudflare quick tunnel serves it fully when Share is down.
                if (
                    share_url is None
                    and cloudflare_process is None
                    and not shutdown_requested.is_set()
                ):
                    print(
                        "[h3-ui] Gradio Share is unavailable; opening a Cloudflare URL instead",
                        flush=True,
                    )
                    cloudflare_process = launch_cloudflare(
                        port,
                        cache_dir=SCRIPT_DIR / ".cache" / "cloudflared",
                        stop=shutdown_requested,
                    )
        while server_thread.is_alive() and (not shutdown_requested.is_set()):
            server_thread.join(timeout=0.5)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.should_exit = True
        server.force_exit = True
        try:
            stop_cloudflare(cloudflare_process)
        finally:
            server_thread.join(timeout=3)
            try:
                demo.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
