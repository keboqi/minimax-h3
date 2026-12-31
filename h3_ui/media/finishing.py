"""GPU video/image finishing, layer decomposition, SVG vectorization, and input upscaling for MediaController."""

from __future__ import annotations

import contextvars
import inspect
import json
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any, Iterable
import uuid

import gradio as gr
import websocket

from h3_app import gallery_store
from h3_app.catalog import (
    COMFY_POSTPROCESS_OPTIONS,
    H3_REFINEMENT,
    H3_REGENERATE_MODELS,
    IMAGE_EXTENSIONS,
    INPUT_IMAGE_KANDINSKY_OPTIONS,
    INPUT_IMAGE_KANDINSKY_SCALES,
    INPUT_IMAGE_UPSCALE_SLOTS,
    KANDINSKY3D_3D,
    KANDINSKY3D_BACKGROUND_MODES,
    KANDINSKY3D_DEFAULT_BACKGROUND_MODE,
    KANDINSKY3D_DEFAULT_MAX_FACES,
    KANDINSKY3D_MAX_FACES,
    KANDINSKY3D_MIN_FACES,
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_OPTIONS,
    KANDINSKY_VSR_OPTIONS,
    KANDINSKY_VSR_SCALES,
    LAYER_DECOMPOSITION,
    LAYER_STAGING,
    LTX25_CQ_IMAGE_ENHANCER,
    LTX25_POSTPROCESS_MODELS,
    LTX25_SAME_RESOLUTION_OPTIONS,
    MAX_REFERENCE_IMAGES,
    POSTPROCESS_OPTIONS,
    RECAVSR_OPTIONS,
    RELAYVSR_OPTIONS,
    SEEDVR2_UPSCALE,
    UNLIMITED_SVG,
    UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    UPSCALE_RESOLUTION_PRESETS,
)
from h3_app.errors import H3Error
from h3_app.jobs import CURRENT_JOB, check_cancelled, record_failure
from h3_app.layered_images import create_layer_project, layer_project_path, project_lock, read_layer_png
from h3_app.media import history_output_candidates
from h3_app.policy import normalize_paths
from h3_app.provenance import copy_media
from h3_app.status import StageTimings, progress_status
from h3_app.unlimited_svg import validate_unlimited_svg_temperature
from h3_app.workflows.kandinsky_imagesr import (
    build_kandinsky_imagesr_graph,
    check_kandinsky_imagesr_size,
    kandinsky_imagesr_model_keys,
    required_kandinsky_imagesr_nodes,
)
from h3_app.workflows.kandinsky_vsr import check_kandinsky_vsr_size, kandinsky_vsr_model_keys
from h3_app.workflows.ming_layers import (
    DEFAULT_LAYER_MODE,
    DEFAULT_LAYER_RESOLUTION,
    LAYER_MODEL,
    active_layer_model_keys,
    build_ming_layers_graph,
    layer_prompt,
    validate_layer_boxes,
    validate_layer_mode,
    validate_layer_resolution,
)
from h3_app.workflows.recavsr import check_recavsr_size, recavsr_model_keys
from h3_app.tela_sidecar import (
    build_upscaler_tela_command,
    can_route_upscaler_to_tela,
    shared_tela_server,
)
from h3_app.workflows.relayvsr import (
    build_relayvsr_graph,
    check_relayvsr_size,
    relayvsr_model_keys,
    required_relayvsr_nodes,
)
from h3_app.workflows.upscale import (
    required_cq_image_enhance_nodes,
    required_seedvr2_image_upscale_nodes,
)
from h3_models import DEFAULT_KANDINSKY_IMAGESR_MODEL, KANDINSKY_IMAGESR_MODEL_CHOICES
import h3_ui.media_controller as _mc

from ..presentation import error_markdown


class MediaFinishingMixin:
    """Finishing and input-upscaling methods mixed into ``MediaController``."""

    def _postprocess_selected_video(
        self,
        selected_video: str | None,
        option: str,
        seed: int,
        seedvr2_model: str,
        ltx25_model: str,
        ltx25_prompt: str,
        force_offload: bool,
        upscale_resolution: str,
        request: gr.Request,
        progress=gr.Progress(track_tqdm=False),
        *, h3_refinement=None,
    ):
        """Create a new post-processed output from one selected gallery video."""
        started = time.monotonic()
        ws: websocket.WebSocket | None = None
        try:
            if not selected_video:
                raise H3Error("Select a gallery video first.")
            if option not in POSTPROCESS_OPTIONS and option not in H3_REGENERATE_MODELS:
                raise H3Error("Choose a post-processing method.")
            source = self.managed_video_path(selected_video)
            if option == H3_REFINEMENT:
                from h3_app.refinement import refinement_settings
                h3_settings = refinement_settings(h3_refinement)
                seed = h3_settings["seed"]
                ltx25_prompt = h3_settings.get("prompt", "")
                force_offload = h3_settings.get("generation_force_offload", h3_settings["upscale_force_offload"])
            actual_seed = (
                random.randrange(0, 2**63 - 1)
                if int(seed) < 0
                else int(seed)
            )
            progress(0, desc=f"Preparing {option}")
            yield self.gallery_media_progress_result(
                f"Preparing `{source.name}` for {option}"
            )
            if option not in COMFY_POSTPROCESS_OPTIONS:
                result = self.services.postprocess_video(source, option)
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Video", result, option, time.monotonic() - started, request
                )
                return
            standalone_sr = (
                option in RELAYVSR_OPTIONS
                or option in RECAVSR_OPTIONS
                or option in KANDINSKY_VSR_OPTIONS
            )
            models = None if standalone_sr else self.services.load_model_config()
            if option == H3_REFINEMENT:
                metadata = self.services.probe_video_metadata(source)
                target_width, target_height = self.services.upscale_target_dimensions(
                    metadata.width, metadata.height, upscale_resolution)
                h3_refinement = {**(h3_refinement or {}),
                                 "_attention_backend": self.services._runtime_config().attention_backend,
                                 "_source_duration": metadata.duration,
                                 "_target_width": target_width, "_target_height": target_height}
            runtime = self._runtime() if hasattr(self.services, "_runtime_config") else None
            use_tela_upscale = (
                runtime is not None
                and can_route_upscaler_to_tela(option, runtime, seedvr2_model=seedvr2_model)[0]
            )
            if not use_tela_upscale:
                available = set(self.services.object_info())
                missing = (_mc.required_upscale_nodes(option, models, h3_refinement or {})
                           if option == H3_REFINEMENT else _mc.required_upscale_nodes(option, models)) - available
                if missing:
                    raise H3Error(
                        f"{option} is unavailable. Missing ComfyUI nodes: "
                        + ", ".join(sorted(missing))
                    )
            if option in H3_REGENERATE_MODELS or option == H3_REFINEMENT:
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_h3_regenerate_models(
                    models, option, **({"refinement": h3_refinement or {}} if option == H3_REFINEMENT else {})
                )
                stage_bucket = "h3_regenerate"
            elif option in RELAYVSR_OPTIONS:
                metadata = self.services.probe_video_metadata(source)
                check_relayvsr_size(option, metadata.width, metadata.height)
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_model_keys(relayvsr_model_keys(option))
                stage_bucket = "relayvsr_upscale"
            elif option in RECAVSR_OPTIONS:
                metadata = self.services.probe_video_metadata(source)
                check_recavsr_size(option, metadata.width, metadata.height)
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_model_keys(recavsr_model_keys(option))
                stage_bucket = "recavsr_upscale"
            elif option in KANDINSKY_VSR_OPTIONS:
                metadata = self.services.probe_video_metadata(source)
                check_kandinsky_vsr_size(option, metadata.width, metadata.height)
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_model_keys(kandinsky_vsr_model_keys(option))
                stage_bucket = "kandinsky_vsr_upscale"
            elif option == SEEDVR2_UPSCALE:
                model_status = f"SeedVR2 {seedvr2_model}"
                yield self.gallery_media_progress_result(
                    f"Checking {model_status} models"
                )
                downloaded = self.services.ensure_seedvr2_upscale_models(
                    models, seedvr2_model
                )
                stage_bucket = "seedvr2_upscale"
            else:
                model_status = f"{option} with {ltx25_model}"
                yield self.gallery_media_progress_result(
                    f"Checking {model_status} models"
                )
                downloaded = self.services.ensure_ltx25_upscale_models(
                    ltx25_model, option=option
                )
                stage_bucket = (
                    LTX25_POSTPROCESS_MODELS[option]
                    if option in LTX25_SAME_RESOLUTION_OPTIONS
                    else "ltx25_upscale"
                )
            if downloaded:
                yield self.gallery_media_progress_result(
                    f"{option} models downloaded"
                )
            if option != H3_REFINEMENT and not standalone_sr:
                metadata = self.services.probe_video_metadata(source)
            if option in RELAYVSR_OPTIONS:
                scale = RELAYVSR_OPTIONS[option]
                target_width, target_height = metadata.width * scale, metadata.height * scale
                ltx25_prompt = ""
            elif option in RECAVSR_OPTIONS:
                scale = RECAVSR_OPTIONS[option]
                target_width, target_height = metadata.width * scale, metadata.height * scale
                ltx25_prompt = ""
            elif option in KANDINSKY_VSR_OPTIONS:
                scale = KANDINSKY_VSR_SCALES[option]
                target_width, target_height = round(metadata.width * scale), round(metadata.height * scale)
                ltx25_prompt = ""
            elif option in LTX25_SAME_RESOLUTION_OPTIONS:
                target_width, target_height = metadata.width, metadata.height
            else:
                target_width, target_height = self.services.upscale_target_dimensions(
                    metadata.width, metadata.height, upscale_resolution
                )

            def completed_video(result):
                # Snapshot publication also indexes the finished asset and prepares
                # its preview before the gallery reads the catalog again.
                self.services.write_snapshot(result, {
                    "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex],
                    "settings": {
                        **({key: value for key, value in h3_settings.items() if not key.startswith("_")}
                           if option == H3_REFINEMENT else {}),
                        "source": source.name,
                        "method": option,
                        "seed": actual_seed,
                        "prompt": ltx25_prompt,
                        "source_resolution": f"{metadata.width}×{metadata.height}",
                        "target_resolution": f"{target_width}×{target_height}",
                        **({"seedvr2_model": seedvr2_model} if option == SEEDVR2_UPSCALE else {}),
                        **({"ltx25_model": ltx25_model} if option in LTX25_POSTPROCESS_MODELS else {}),
                        **((h3_refinement or {}) if option == H3_REFINEMENT else {}),
                    },
                })
                return self.gallery_media_processed_result(
                    "Video", result, option, time.monotonic() - started, request
                )

            if use_tela_upscale:
                subdir = "relayvsr" if option in RELAYVSR_OPTIONS else "seedvr2"
                token = uuid.uuid4().hex[:8]
                target_mp4 = (Path(runtime.output_dir) / subdir / f"upscale_{int(time.time())}_{token}.mp4").resolve()
                scale_factor = (
                    RELAYVSR_OPTIONS[option]
                    if option in RELAYVSR_OPTIONS
                    else max(1.0, round(max(target_width / max(1, metadata.width), target_height / max(1, metadata.height)), 2))
                )
                timings = StageTimings(option, started, f"Upscaling with {option} (Tela)")
                gen = shared_tela_server(runtime).run_cli_render(
                    lambda binary, pending: build_upscaler_tela_command(
                        binary,
                        runtime,
                        option=option,
                        source_path=source,
                        output_path=pending,
                        seed=actual_seed,
                        scale=scale_factor,
                        seedvr2_model=seedvr2_model,
                        is_image=False,
                    ),
                    target_mp4,
                    stage_label=f"Upscaling with {option} (Tela)",
                    detail=f"{target_width}×{target_height}",
                    started=started,
                    timings=timings,
                    progress=progress,
                )
                try:
                    while True:
                        update = next(gen)
                        yield self.gallery_media_progress_result(update.status)
                except StopIteration as stop:
                    result = stop.value
                finally:
                    timings.finish()
                yield completed_video(result)
                return

            staged_source = self.services.stage_file(str(source), stage_bucket)
            if force_offload:
                yield self.gallery_media_progress_result(
                    f"Unloading resident models before {option}"
                )
                self.services.unload_comfy_models()
            graph, configured_steps = self.services.build_upscale_graph(
                option=option,
                source_video=staged_source,
                seed=actual_seed,
                models=models,
                seedvr2_model=seedvr2_model,
                ltx25_model=ltx25_model,
                prompt=ltx25_prompt,
                width=metadata.width,
                height=metadata.height,
                target_width=target_width,
                target_height=target_height,
                fps=metadata.fps,
                **({"refinement": h3_refinement or {}} if option == H3_REFINEMENT else {}),
            )
            client_id = str(uuid.uuid4())
            ws = None
            queued_at = time.time()
            prompt_id = self.services.submit_prompt(graph, client_id)
            yield self.gallery_media_progress_result(
                progress_status(
                    f"{option} queued",
                    started=started,
                    detail=f"Job `{prompt_id}` · seed {actual_seed}",
                )
            )
            updates = (
                self.services.stream_comfy_progress(ws, prompt_id, graph, started)
                if ws is not None
                else self.services.poll_comfy_progress(prompt_id, graph)
            )
            for stage, completed_nodes, total_nodes, step, step_total in updates:
                if stage == "Generating video and audio":
                    stage = f"Processing with {option}"
                if step is not None and step_total:
                    progress((step, step_total), desc=stage)
                elif total_nodes:
                    progress((completed_nodes, total_nodes), desc=stage)
                yield self.gallery_media_progress_result(
                    progress_status(
                        stage,
                        started=started,
                        completed_nodes=completed_nodes,
                        total_nodes=total_nodes,
                        step=step,
                        step_total=step_total,
                        configured_steps=configured_steps if step is not None else None,
                        detail=f"Post-process job `{prompt_id}`",
                    )
                )
            result = self.services.resolve_output(
                self.services.wait_for_history(prompt_id), queued_at
            )
            progress(1, desc="Complete")
            yield completed_video(result)
        except Exception as exc:
            record_failure(exc)
            yield self.gallery_media_progress_result(
                error_markdown("Post-processing failed", exc)
            )
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    def _decompose_gallery_image(self, source, settings, seed, force_offload, request, progress):
        from PIL import Image, ImageOps
        import json

        started = time.monotonic()
        settings = json.loads(settings)
        mode = validate_layer_mode(settings.get("mode", DEFAULT_LAYER_MODE))
        resolution_bucket = validate_layer_resolution(settings.get("resolution", DEFAULT_LAYER_RESOLUTION))
        boxes = validate_layer_boxes(settings.get("boxes")) if mode == "bbox" else None
        count = len(boxes) + 1 if boxes is not None else settings["count"]
        plan = settings.get("plan", "")
        prompt = layer_prompt(count, plan, mode=mode, boxes=boxes)
        with Image.open(source) as still:
            width, height = ImageOps.exif_transpose(still).size
        scale = resolution_bucket / max(width, height)
        width, height = (max(16, round(value * scale / 16) * 16) for value in (width, height))
        token = f"ming_layers_{uuid.uuid4().hex}"
        seed = int(seed)
        seed = random.randrange(2**63) if seed < 0 else seed
        yield self.gallery_media_progress_result(f"Preparing {count} layers with {LAYER_MODEL}")
        staged = self.services.stage_file(str(source), "gallery_image_layers", reuse=True)
        graph = build_ming_layers_graph(source=staged, width=width, height=height,
                                        count=count, prompt=prompt, seed=seed, token=token)
        missing = {node["class_type"] for node in graph.values()} - set(self.services.object_info())
        if missing:
            raise H3Error(f"{LAYER_MODEL} requires current ComfyUI nodes: {', '.join(sorted(missing))}")
        yield self.gallery_media_progress_result(f"Checking {LAYER_MODEL} weights")
        self.services.ensure_model_keys(active_layer_model_keys())
        if force_offload:
            self.services.unload_comfy_models()
        check_cancelled()
        output_root = self._runtime().output_dir
        staging = output_root / "h3" / LAYER_STAGING
        try:
            prompt_id = self.services.submit_prompt(graph, str(uuid.uuid4()))
            for stage, completed, total, step, step_total in self.services.poll_comfy_progress(prompt_id, graph):
                if step is not None and step_total:
                    progress((step, step_total), desc=stage)
                elif total:
                    progress((completed, total), desc=stage)
                yield self.gallery_media_progress_result(progress_status(
                    stage, started=started, completed_nodes=completed, total_nodes=total,
                    step=step, step_total=step_total, detail=LAYER_MODEL,
                ))
            history = self.services.wait_for_history(prompt_id)
            candidates = history_output_candidates(output_root, history, frozenset({".png"}), directory=staging)
            frames = []
            for index in range(1, count + 1):
                matches = {path for path in candidates if path.name.startswith(f"{token}_{index:02d}_")}
                if len(matches) != 1:
                    raise H3Error(f"Ming did not return exactly one image for layer {index}.")
                frames.append(matches.pop())
            check_cancelled()
            result = (output_root / "h3" / "input_upscale" / f"{token}.png").resolve()
            result.parent.mkdir(parents=True, exist_ok=True)
            create_layer_project(result, frames, (width, height))
            self.services.write_snapshot(result, {
                "job_id": prompt_id, "family": LAYER_DECOMPOSITION,
                "settings": {"model": LAYER_MODEL, "mode": mode, "layer_count": count,
                             "resolution_bucket": resolution_bucket, "prompt": prompt,
                             "seed": seed, "target_resolution": f"{width}×{height}"},
            })
        finally:
            for frame in staging.glob(f"{token}_*.png"):
                frame.unlink(missing_ok=True)
        progress(1, desc="Complete")
        yield self.gallery_media_processed_result(
            "Image", result, LAYER_DECOMPOSITION, time.monotonic() - started, request,
        )

    def postprocess_selected_gallery_image(
        self,
        selected_image: str | None,
        option: str,
        seed: int,
        seedvr2_model: str,
        force_offload: bool,
        upscale_resolution: str,
        request: gr.Request,
        progress=gr.Progress(track_tqdm=False),
        *,
        creativity: int = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
        kandinsky_model: str = DEFAULT_KANDINSKY_IMAGESR_MODEL,
        temperature: float = UNLIMITED_SVG_DEFAULT_TEMPERATURE,
        layer_settings: str = "",
    ):
        """Enhance one selected gallery still and retain its original."""
        started = time.monotonic()
        try:
            if not selected_image:
                raise H3Error("Select a gallery image first.")
            source = self.managed_gallery_image_path(selected_image)
            if source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise H3Error("Select a raster image (PNG, JPG, or WebP) to process.")
            if option == LAYER_DECOMPOSITION:
                yield from self._decompose_gallery_image(
                    source, layer_settings, seed, force_offload, request, progress,
                )
                return
            if option == KANDINSKY3D_3D:
                import base64
                import tempfile

                if self.services.run_kandinsky3d is None:
                    raise H3Error("Kandinsky3D worker is not configured.")
                cfg: dict[str, Any] = {}
                if str(layer_settings or "").strip().startswith("{"):
                    try:
                        parsed_cfg = json.loads(layer_settings)
                        if isinstance(parsed_cfg, dict):
                            cfg = parsed_cfg
                    except (TypeError, ValueError):
                        cfg = {}
                with_texture = bool(cfg.get("with_texture", True))
                try:
                    max_faces = int(cfg.get("max_faces", KANDINSKY3D_DEFAULT_MAX_FACES))
                except (TypeError, ValueError):
                    max_faces = KANDINSKY3D_DEFAULT_MAX_FACES
                max_faces = max(KANDINSKY3D_MIN_FACES, min(KANDINSKY3D_MAX_FACES, max_faces))
                bg_mode = str(cfg.get("background_mode") or KANDINSKY3D_DEFAULT_BACKGROUND_MODE).strip().lower()
                if bg_mode not in KANDINSKY3D_BACKGROUND_MODES:
                    bg_mode = KANDINSKY3D_DEFAULT_BACKGROUND_MODE
                raw_layer_id = cfg.get("layer_id")
                layer_id = int(raw_layer_id) if raw_layer_id not in (None, "") else None
                actual_seed = int(seed)
                if actual_seed < 0:
                    actual_seed = random.randrange(0, 2**31 - 1)

                effective_source = source
                temp_layer_file: Path | None = None
                source_label = source.name
                if layer_id is not None:
                    proj = layer_project_path(source.resolve())
                    if not proj.is_file() or proj.is_symlink():
                        raise H3Error("This image has no layer project.")
                    with project_lock:
                        layer_bytes = read_layer_png(proj, layer_id)
                    tmp = tempfile.NamedTemporaryFile(prefix="h3-k3d-layer-", suffix=".png", delete=False)
                    temp_layer_file = Path(tmp.name)
                    tmp.write(layer_bytes)
                    tmp.close()
                    effective_source = temp_layer_file
                    bg_mode = "alpha"
                    source_label = f"{source.name} (layer #{layer_id})"

                mode_note = "PBR textured GLB" if with_texture else "untextured mesh GLB"
                yield self.gallery_media_progress_result(
                    f"Generating 3D object from `{source_label}` with Kandinsky3D ({mode_note})"
                )
                output_token = uuid.uuid4().hex
                output_dir = (self._runtime().output_dir / "h3" / "kandinsky3d").resolve()
                output_dir.mkdir(parents=True, exist_ok=True)
                result = output_dir / f"kandinsky3d_{output_token}.glb"

                runner = self.services.run_kandinsky3d
                target_fn = getattr(runner, "side_effect", None)
                inspect_target = target_fn if callable(target_fn) else runner
                try:
                    params = inspect.signature(inspect_target).parameters
                    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                except (TypeError, ValueError):
                    params, has_varkw = {}, False

                run_kwargs: dict[str, Any] = {
                    "input_path": effective_source,
                    "output_path": result,
                    "with_texture": with_texture,
                    "max_faces": max_faces,
                    "remove_background": (bg_mode == "rmbg"),
                    "background_mode": bg_mode,
                    "seed": actual_seed,
                    "render_preview": True,
                    "force_offload": bool(force_offload),
                }
                progress_queue: queue.Queue[str] = queue.Queue()
                if has_varkw or "report" in params:
                    run_kwargs["report"] = lambda msg: progress_queue.put(str(msg))

                outcome: dict[str, Any] = {}
                ctx = contextvars.copy_context()

                def _run_k3d():
                    try:
                        outcome["reply"] = runner(**run_kwargs)
                    except BaseException as exc:
                        outcome["error"] = exc

                thread = threading.Thread(
                    target=lambda: ctx.run(_run_k3d),
                    name="kandinsky3d-run",
                    daemon=True,
                )
                thread.start()
                try:
                    while thread.is_alive() or not progress_queue.empty():
                        latest_msg: str | None = None
                        try:
                            latest_msg = progress_queue.get(timeout=0.25)
                            while True:
                                latest_msg = progress_queue.get_nowait()
                        except queue.Empty:
                            pass
                        if latest_msg:
                            yield self.gallery_media_progress_result(latest_msg)
                    thread.join()
                    if "error" in outcome:
                        raise outcome["error"]
                    reply = outcome.get("reply") or {}
                finally:
                    if temp_layer_file is not None:
                        temp_layer_file.unlink(missing_ok=True)

                preview_b64 = str((reply or {}).get("preview_png_base64") or "").strip()
                if preview_b64:
                    try:
                        result.with_name(f"{result.name}.preview").write_bytes(base64.b64decode(preview_b64))
                    except (OSError, ValueError):
                        pass

                settings_meta: dict[str, Any] = {
                    "source": source_label,
                    "method": KANDINSKY3D_3D,
                    "model": "ai-forever/Kandinsky3D-geo + tex" if with_texture else "ai-forever/Kandinsky3D-geo",
                    "with_texture": with_texture,
                    "max_faces": max_faces,
                    "background_mode": bg_mode,
                    "seed": actual_seed,
                    "vertices": int(reply.get("vertices") or 0),
                    "faces": int(reply.get("faces") or 0),
                }
                if layer_id is not None:
                    settings_meta["layer_id"] = layer_id
                self.services.write_snapshot(
                    result,
                    {
                        "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex],
                        "family": "Kandinsky3D",
                        "settings": settings_meta,
                    },
                )
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Image",
                    result,
                    KANDINSKY3D_3D,
                    time.monotonic() - started,
                    request,
                )
                return
            if option == UNLIMITED_SVG:
                from PIL import Image, ImageOps

                if self.services.run_unlimited_svg is None:
                    raise H3Error("Unlimited-SVG worker is not configured.")
                checked_temp = validate_unlimited_svg_temperature(temperature)
                actual_seed = int(seed)
                if actual_seed < 0 and checked_temp > 0.0:
                    actual_seed = random.randrange(0, 2**63 - 1)
                with Image.open(source) as still:
                    source_width, source_height = ImageOps.exif_transpose(still).size
                mode_note = "greedy" if checked_temp == 0.0 else f"temp {checked_temp:g}"
                yield self.gallery_media_progress_result(
                    f"Converting `{source.name}` to SVG with {UNLIMITED_SVG} ({mode_note})"
                )
                output_token = uuid.uuid4().hex
                output_dir = (self._runtime().output_dir / "h3" / "input_upscale").resolve()
                output_dir.mkdir(parents=True, exist_ok=True)
                result = output_dir / f"unlimited_svg_{output_token}_gallery.svg"
                preview_dir = (self._runtime().thumbnail_root / "live_svg").resolve()
                preview_path = preview_dir / f"live_{output_token}.svg"
                runner = self.services.run_unlimited_svg
                target_fn = getattr(runner, "side_effect", None)
                inspect_target = target_fn if callable(target_fn) else runner
                try:
                    params = inspect.signature(inspect_target).parameters
                    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                except (TypeError, ValueError):
                    params, has_varkw = {}, False
                run_kwargs: dict[str, Any] = {
                    "input_path": source,
                    "output_path": result,
                    "temperature": checked_temp,
                    "seed": actual_seed,
                    "force_offload": bool(force_offload),
                }
                progress_queue: queue.Queue[str] = queue.Queue()
                if has_varkw or "report" in params:
                    run_kwargs["report"] = lambda msg: progress_queue.put(str(msg))
                if has_varkw or "preview_path" in params:
                    run_kwargs["preview_path"] = preview_path

                current_job = CURRENT_JOB.get()
                if current_job is not None:
                    current_job.live_preview_path = str(preview_path)

                outcome: dict[str, Any] = {}
                ctx = contextvars.copy_context()

                def _run_svg():
                    try:
                        outcome["reply"] = runner(**run_kwargs)
                    except BaseException as exc:
                        outcome["error"] = exc

                thread = threading.Thread(
                    target=lambda: ctx.run(_run_svg),
                    name="unlimited-svg-run",
                    daemon=True,
                )
                thread.start()
                try:
                    while thread.is_alive() or not progress_queue.empty():
                        latest_msg: str | None = None
                        try:
                            latest_msg = progress_queue.get(timeout=0.25)
                            while True:
                                latest_msg = progress_queue.get_nowait()
                        except queue.Empty:
                            pass
                        if latest_msg:
                            yield self.gallery_media_progress_result(latest_msg)
                    thread.join()
                    if "error" in outcome:
                        raise outcome["error"]
                    reply = outcome.get("reply")
                finally:
                    if current_job is not None:
                        current_job.live_preview_path = None
                    preview_path.unlink(missing_ok=True)
                    preview_path.with_name(f"{preview_path.stem}.tmp.svg").unlink(missing_ok=True)
                out_w = int((reply or {}).get("width") or source_width)
                out_h = int((reply or {}).get("height") or source_height)
                self.services.write_snapshot(
                    result,
                    {
                        "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex],
                        "family": UNLIMITED_SVG,
                        "settings": {
                            "source": source.name,
                            "source_resolution": f"{source_width}×{source_height}",
                            "target_resolution": f"{out_w}×{out_h}",
                            "model": "baidu/Unlimited-SVG",
                            "method": UNLIMITED_SVG,
                            "temperature": checked_temp,
                            "seed": actual_seed if checked_temp > 0.0 else "deterministic",
                        },
                    },
                )
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Image",
                    result,
                    UNLIMITED_SVG,
                    time.monotonic() - started,
                    request,
                )
                return
            cq_image = option == LTX25_CQ_IMAGE_ENHANCER
            relay = option in RELAYVSR_OPTIONS
            kandinsky_img = option in KANDINSKY_IMAGESR_OPTIONS
            if option not in (
                {SEEDVR2_UPSCALE, LTX25_CQ_IMAGE_ENHANCER}
                | set(RELAYVSR_OPTIONS)
                | set(KANDINSKY_IMAGESR_OPTIONS)
            ):
                raise H3Error(
                    f"Unsupported image enhancement method: {option}"
                )
            if kandinsky_img:
                from PIL import Image, ImageOps

                family = option
                if kandinsky_model not in KANDINSKY_IMAGESR_MODEL_CHOICES:
                    raise H3Error(f"Unknown Kandinsky ImageSR model: {kandinsky_model}")
                model_name = f"Kandinsky ImageSR 2.0 ({kandinsky_model})"
                creativity_level = int(creativity)
                if not 0 <= creativity_level <= 8:
                    raise H3Error("Kandinsky ImageSR creativity must be between 0 and 8.")
                with Image.open(source) as still:
                    source_width, source_height = ImageOps.exif_transpose(still).size
                check_kandinsky_imagesr_size(option, source_width, source_height)
                scale_by = KANDINSKY_IMAGESR_OPTIONS[option]
                target_width, target_height = source_width * scale_by, source_height * scale_by
            elif relay:
                from PIL import Image, ImageOps

                family = model_name = option
                with Image.open(source) as still:
                    source_width, source_height = ImageOps.exif_transpose(still).size
                check_relayvsr_size(option, source_width, source_height)
                scale_by = RELAYVSR_OPTIONS[option]
                target_width, target_height = source_width * scale_by, source_height * scale_by
            else:
                family = "CQ image enhancement" if cq_image else "SeedVR2 image upscale"
                model_name = "LTX-2.5 Dev INT8 + CQ image LoRA" if cq_image else seedvr2_model
                try:
                    frame_width, frame_height = UPSCALE_RESOLUTION_PRESETS[str(upscale_resolution)]
                except KeyError as exc:
                    raise H3Error(f"Unknown upscale resolution preset: {upscale_resolution}") from exc
                source_width, source_height, target_width, target_height, scale_by = (
                    self.services.input_image_upscale_dimensions(source, frame_width, frame_height)
                )
            if cq_image:
                scale_by = min(frame_width / source_width, frame_height / source_height)
                target_width = max(1, min(frame_width, round(source_width * scale_by)))
                target_height = max(1, min(frame_height, round(source_height * scale_by)))
            if scale_by <= 1.0 and not cq_image and not kandinsky_img:
                raise H3Error(
                    f"`{source.name}` is already {source_width}×{source_height}; choose a larger target resolution."
                )
            actual_seed = (
                random.randrange(0, 2**63 - 1)
                if int(seed) < 0
                else int(seed)
            )
            yield self.gallery_media_progress_result(
                f"Preparing `{source.name}` for {family}"
            )
            if kandinsky_img:
                from h3_gpu import comfy_enabled, supports_local_gpu

                if not comfy_enabled() and supports_local_gpu("kandinsky_imagesr_flash"):
                    dit_key = KANDINSKY_IMAGESR_MODEL_CHOICES[kandinsky_model]
                    from h3_app.imaging import kandinsky_imagesr as local_kandinsky

                    if force_offload:
                        yield self.gallery_media_progress_result(
                            f"Unloading resident models before {family}"
                        )
                        from h3_app.gpu_runtime import release_local_gpu_workers

                        release_local_gpu_workers()
                    precision = local_kandinsky.DIT_KEY_TO_PRECISION.get(dit_key)
                    if precision is None:
                        raise H3Error(
                            f"{kandinsky_model} is not supported on local Workshop GPU."
                        )
                    label = local_kandinsky.variant_label(precision)
                    yield self.gallery_media_progress_result(
                        f"Running {family} locally on GPU ({label}) · creativity {creativity_level}"
                    )
                    output_token = uuid.uuid4().hex
                    runtime = self._runtime()
                    out_map = local_kandinsky.upscale_images(
                        [("gallery", source)],
                        scale=float(scale_by),
                        creativity=float(creativity_level),
                        precision=precision,
                        runtime=runtime,
                        free_gpu=None,
                        output_dir=Path(runtime.output_dir) / "h3" / "input_upscale",
                        output_token=output_token,
                    )
                    result = str(out_map["gallery"])
                    snapshot_settings: dict[str, Any] = {
                        "source": source.name,
                        "source_resolution": f"{source_width}×{source_height}",
                        "target_resolution": f"{target_width}×{target_height}",
                        "model": f"{label} · Local GPU",
                        "method": option,
                        "creativity": creativity_level,
                    }
                    self.services.write_snapshot(
                        result,
                        {
                            "job_id": f"local-kandinsky-{output_token[:8]}",
                            "family": family,
                            "settings": snapshot_settings,
                        },
                    )
                    progress(1, desc="Complete")
                    yield self.gallery_media_processed_result(
                        "Image",
                        result,
                        option,
                        time.monotonic() - started,
                        request,
                    )
                    return

            runtime = self._runtime() if hasattr(self.services, "_runtime_config") else None
            use_tela_image_upscale = (
                runtime is not None
                and (relay or (not kandinsky_img and not cq_image))
                and can_route_upscaler_to_tela(option, runtime, seedvr2_model=seedvr2_model)[0]
            )
            if not use_tela_image_upscale:
                available = set(self.services.object_info())
                if kandinsky_img:
                    required = required_kandinsky_imagesr_nodes(kandinsky_model)
                elif relay:
                    required = required_relayvsr_nodes(image=True)
                elif cq_image:
                    required = required_cq_image_enhance_nodes()
                else:
                    required = required_seedvr2_image_upscale_nodes()
                missing = required - available
                if missing:
                    raise H3Error(
                        f"{family} requires current ComfyUI nodes: "
                        + ", ".join(sorted(missing))
                    )
            models = None
            if kandinsky_img:
                downloaded = self.services.ensure_model_keys(kandinsky_imagesr_model_keys(option, kandinsky_model))
            elif relay:
                downloaded = self.services.ensure_model_keys(relayvsr_model_keys(option))
            elif cq_image:
                downloaded = self.services.ensure_cq_image_enhance_models()
            else:
                models = self.services.load_model_config()
                downloaded = self.services.ensure_seedvr2_upscale_models(models, seedvr2_model)
            if downloaded:
                yield self.gallery_media_progress_result(
                    f"{family} models downloaded"
                )
            if force_offload:
                yield self.gallery_media_progress_result(
                    f"Unloading resident models before {family}"
                )
                self.services.unload_comfy_models()
            if use_tela_image_upscale:
                output_token = uuid.uuid4().hex
                target_png = (Path(runtime.output_dir) / "h3" / "input_upscale" / f"{output_token}_gallery.png").resolve()
                scale_factor = RELAYVSR_OPTIONS[option] if relay else scale_by
                timings = StageTimings(family, started, f"Upscaling image with {family} (Tela)")
                gen = shared_tela_server(runtime).run_cli_render(
                    lambda binary, pending: build_upscaler_tela_command(
                        binary,
                        runtime,
                        option=option,
                        source_path=source,
                        output_path=pending,
                        seed=actual_seed,
                        scale=scale_factor,
                        seedvr2_model=seedvr2_model,
                        is_image=True,
                    ),
                    target_png,
                    stage_label=f"Upscaling image with {family} (Tela)",
                    detail=f"{target_width}×{target_height}",
                    started=started,
                    timings=timings,
                    progress=progress,
                )
                try:
                    while True:
                        update = next(gen)
                        yield self.gallery_media_progress_result(update.status)
                except StopIteration as stop:
                    result = stop.value
                finally:
                    timings.finish()
                self.services.write_snapshot(
                    result,
                    {
                        "source_asset_ids": [
                            uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex
                        ],
                        "backend": "tela",
                        "settings": {
                            "backend": "tela",
                            "source": source.name,
                            "method": option,
                            "seed": actual_seed,
                            "source_resolution": f"{source_width}×{source_height}",
                            "target_resolution": f"{target_width}×{target_height}",
                            **({"seedvr2_model": seedvr2_model} if not relay else {}),
                        },
                    },
                )
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Image",
                    result,
                    option,
                    time.monotonic() - started,
                    request,
                )
                return

            staged = self.services.stage_file(
                str(source), "gallery_image_upscale", reuse=True
            )
            output_token = uuid.uuid4().hex
            if cq_image:
                output_token = f"cq_image_{output_token}"
            if kandinsky_img:
                graph = build_kandinsky_imagesr_graph(
                    option=option,
                    source_images=[("gallery", staged)],
                    creativity=creativity_level,
                    model_choice=kandinsky_model,
                    output_token=output_token,
                )
            elif relay:
                graph = build_relayvsr_graph(
                    option=option, source=staged, seed=actual_seed, image=True,
                    output_token=output_token,
                )
            elif cq_image:
                graph = self.services.build_cq_image_enhance_graph(
                    source_image=staged, seed=actual_seed,
                    target_width=target_width, target_height=target_height,
                    output_token=output_token,
                )
            else:
                graph = self.services.build_seedvr2_image_upscale_graph(
                    source_images=[("gallery", staged, scale_by)],
                    seed=actual_seed, models=models, model_choice=seedvr2_model,
                    output_token=output_token,
                )
            queued_at = time.time()
            prompt_id = self.services.submit_prompt(
                graph, str(uuid.uuid4())
            )
            yield self.gallery_media_progress_result(
                f"{family} queued · job `{prompt_id}`"
                + (f" · creativity {creativity_level}" if kandinsky_img else f" · seed {actual_seed}")
            )
            for (
                stage,
                completed,
                total,
                step,
                step_total,
            ) in self.services.poll_comfy_progress(prompt_id, graph):
                if step is not None and step_total:
                    progress((step, step_total), desc=stage)
                elif total:
                    progress((completed, total), desc=stage)
                yield self.gallery_media_progress_result(
                    progress_status(
                        stage,
                        started=started,
                        completed_nodes=completed,
                        total_nodes=total,
                        step=step,
                        step_total=step_total,
                        configured_steps=(8 if cq_image else 1) if step is not None else None,
                        detail=f"{family} job `{prompt_id}`",
                    )
                )
            history = self.services.wait_for_history(prompt_id)
            result = self.services.resolve_seedvr2_input_upscale_outputs(
                history, queued_at, output_token, ["gallery"]
            )["gallery"]
            snapshot_settings: dict[str, Any] = {
                "source": source.name,
                "source_resolution": f"{source_width}×{source_height}",
                "target_resolution": f"{target_width}×{target_height}",
                "model": model_name,
                "method": option,
            }
            if kandinsky_img:
                snapshot_settings["creativity"] = creativity_level
            else:
                snapshot_settings["seed"] = actual_seed
            self.services.write_snapshot(
                result,
                {
                    "job_id": prompt_id,
                    "family": family,
                    "settings": snapshot_settings,
                },
            )
            progress(1, desc="Complete")
            yield self.gallery_media_processed_result(
                "Image",
                result,
                option,
                time.monotonic() - started,
                request,
            )
        except Exception as exc:
            record_failure(exc)
            yield self.gallery_media_progress_result(
                error_markdown("Layer decomposition failed" if option == LAYER_DECOMPOSITION
                               else "Image enhancement failed", exc)
            )

    def postprocess_selected_gallery_media(
        self,
        mode: str,
        selected_media: str | None,
        option: str,
        seed: int,
        seedvr2_model: str,
        ltx25_model: str,
        ltx25_prompt: str,
        force_offload: bool,
        upscale_resolution: str,
        request: gr.Request,
        progress=gr.Progress(track_tqdm=False),
        *, h3_refinement=None,
    ):
        """Dispatch gallery enhancement according to the active media library."""
        media_mode = self.gallery_media_mode(mode)
        if media_mode == "Audio":
            yield self.gallery_media_progress_result(
                "Audio gallery outputs are available for playback and download."
            )
            return
        if media_mode == "Image":
            creativity = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY
            kandinsky_model = DEFAULT_KANDINSKY_IMAGESR_MODEL
            if option in KANDINSKY_IMAGESR_OPTIONS:
                raw_prompt = str(ltx25_prompt or "").strip()
                if raw_prompt.isdigit():
                    creativity = int(raw_prompt)
                elif raw_prompt.startswith("{"):
                    try:
                        parsed = json.loads(raw_prompt)
                    except (TypeError, ValueError):
                        parsed = {}
                    if isinstance(parsed, dict):
                        if "creativity" in parsed:
                            creativity = int(parsed["creativity"])
                        if parsed.get("model"):
                            kandinsky_model = str(parsed["model"])
            temperature = UNLIMITED_SVG_DEFAULT_TEMPERATURE
            if option == UNLIMITED_SVG and str(ltx25_prompt or "").strip():
                temperature = validate_unlimited_svg_temperature(str(ltx25_prompt).strip())
            yield from self.postprocess_selected_gallery_image(
                selected_media,
                option,
                seed,
                seedvr2_model,
                force_offload,
                upscale_resolution,
                request,
                progress,
                creativity=creativity,
                kandinsky_model=kandinsky_model,
                temperature=temperature,
                layer_settings=ltx25_prompt if option in (LAYER_DECOMPOSITION, KANDINSKY3D_3D) else "",
            )
            return
        yield from self._postprocess_selected_video(
            selected_media,
            option,
            seed,
            seedvr2_model,
            ltx25_model,
            ltx25_prompt,
            force_offload,
            upscale_resolution,
            request,
            progress,
            h3_refinement=h3_refinement,
        )

    def upscale_selected_input_images(
        self,
        selected_slots: Iterable[str],
        model_choice: str,
        seed: int,
        force_offload: bool,
        frame_width: int,
        frame_height: int,
        first_image: Any,
        last_image: Any,
        ref_image_1: Any,
        ref_image_2: Any,
        ref_image_3: Any,
        ref_image_4: Any,
        ref_image_5: Any,
        ref_image_6: Any,
        ref_image_7: Any,
        ref_image_8: Any,
        ref_image_9: Any,
        progress=gr.Progress(track_tqdm=False),
    ):
        """Upscale selected H3 stills and replace their UI values."""
        slot_labels = list(INPUT_IMAGE_UPSCALE_SLOTS)
        slot_keys = [
            "first",
            "last",
            *(f"picture_{index}" for index in range(1, MAX_REFERENCE_IMAGES + 1)),
        ]
        image_values = (
            first_image,
            last_image,
            ref_image_1,
            ref_image_2,
            ref_image_3,
            ref_image_4,
            ref_image_5,
            ref_image_6,
            ref_image_7,
            ref_image_8,
            ref_image_9,
        )
        selected = list(dict.fromkeys((str(value) for value in selected_slots or [])))
        if not selected:
            raise gr.Error("Select at least one start, end, or reference image to upscale.")
        unknown = sorted(set(selected) - set(slot_labels))
        if unknown:
            raise gr.Error("Unknown input image selection: " + ", ".join(unknown))
        values_by_label = dict(zip(slot_labels, image_values))
        keys_by_label = dict(zip(slot_labels, slot_keys))
        kandinsky = model_choice in INPUT_IMAGE_KANDINSKY_OPTIONS
        kandinsky_staged: list[tuple[str, str]] = []
        staged: list[tuple[str, str, float]] = []
        unchanged_results: dict[str, Path] = {}
        dimension_notes: list[str] = []
        for label in selected:
            paths = normalize_paths(values_by_label[label])
            if not paths:
                raise gr.Error(f"Upload {label} before selecting it for upscaling.")
            source_path = Path(paths[0]).resolve()
            slot_key = keys_by_label[label]
            if kandinsky:
                from PIL import Image, ImageOps

                try:
                    with Image.open(source_path) as still:
                        width, height = ImageOps.exif_transpose(still).size
                    check_kandinsky_imagesr_size(model_choice, width, height)
                except Exception as exc:
                    raise gr.Error(f"Could not prepare {label}: {exc}") from exc
                scale = INPUT_IMAGE_KANDINSKY_SCALES[model_choice]
                kandinsky_staged.append(
                    (
                        slot_key,
                        self.services.stage_file(str(source_path), "input_image_upscale", reuse=True),
                    )
                )
                dimension_notes.append(f"{label}: {width}×{height} → {width * scale}×{height * scale}")
                continue
            try:
                source_width, source_height, dest_width, dest_height, scale_by = (
                    self.services.input_image_upscale_dimensions(
                        str(source_path), frame_width, frame_height
                    )
                )
            except Exception as exc:
                raise gr.Error(f"Could not prepare {label}: {exc}") from exc
            if scale_by > 1.0:
                staged.append(
                    (
                        slot_key,
                        self.services.stage_file(str(source_path), "input_image_upscale", reuse=True),
                        scale_by,
                    )
                )
                dimension_notes.append(
                    f"{label}: {source_width}×{source_height} → {dest_width}×{dest_height}"
                )
            else:
                unchanged_results[slot_key] = source_path
                dimension_notes.append(f"{label}: {source_width}×{source_height} unchanged")
        generated_keys = {slot_key for slot_key, _path in kandinsky_staged} | {
            slot_key for slot_key, _path, _scale in staged
        }
        results = dict(unchanged_results)
        try:
            if kandinsky and kandinsky_staged:
                from h3_gpu import comfy_enabled, supports_local_gpu

                if not comfy_enabled() and supports_local_gpu("kandinsky_imagesr_flash"):
                    from h3_app.catalog import KANDINSKY_IMAGESR_FLASH_2X, KANDINSKY_IMAGESR_FLASH_4X
                    from h3_app.imaging import kandinsky_imagesr as local_kandinsky

                    if force_offload:
                        progress(0, desc="Unloading resident models")
                        from h3_app.gpu_runtime import release_local_gpu_workers

                        release_local_gpu_workers()
                    progress(0.2, desc=f"Upscaling inputs locally with {model_choice}")
                    runtime = self._runtime()
                    resolved_sources = [
                        (
                            slot_key,
                            Path(path) if Path(path).is_file() else (Path(runtime.input_dir) / path),
                        )
                        for slot_key, path in kandinsky_staged
                    ]
                    local_prec = (
                        "int8"
                        if model_choice in (KANDINSKY_IMAGESR_FLASH_2X, KANDINSKY_IMAGESR_FLASH_4X)
                        else "4b_int8"
                    )
                    out_map = local_kandinsky.upscale_images(
                        resolved_sources,
                        scale=float(INPUT_IMAGE_KANDINSKY_SCALES[model_choice]),
                        creativity=float(KANDINSKY_IMAGESR_DEFAULT_CREATIVITY),
                        precision=local_prec,
                        runtime=runtime,
                        free_gpu=None,
                        output_dir=Path(runtime.output_dir) / "h3" / "input_upscale",
                    )
                    results.update({k: str(v) for k, v in out_map.items()})
                else:
                    progress(0, desc=f"Checking {model_choice}")
                    available = set(self.services.object_info())
                    missing = required_kandinsky_imagesr_nodes(model_choice) - available
                    if missing:
                        raise H3Error(
                            f"{model_choice} requires current ComfyUI nodes: "
                            + ", ".join(sorted(missing))
                        )
                    self.services.ensure_model_keys(kandinsky_imagesr_model_keys(model_choice))
                    if force_offload:
                        progress(0, desc="Unloading resident models")
                        self.services.unload_comfy_models()
                    output_token = uuid.uuid4().hex
                    graph = build_kandinsky_imagesr_graph(
                        option=model_choice,
                        source_images=kandinsky_staged,
                        creativity=KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
                        output_token=output_token,
                    )
                    client_id = str(uuid.uuid4())
                    queued_at = time.time()
                    prompt_id = self.services.submit_prompt(graph, client_id)
                    for stage, completed, total, step, step_total in self.services.poll_comfy_progress(
                        prompt_id, graph
                    ):
                        if step is not None and step_total:
                            progress((step, step_total), desc=f"Upscaling inputs: {stage}")
                        elif total:
                            progress((completed, total), desc=f"Upscaling inputs: {stage}")
                    history = self.services.wait_for_history(prompt_id)
                    results.update(
                        self.services.resolve_seedvr2_input_upscale_outputs(
                            history, queued_at, output_token, generated_keys
                        )
                    )
            elif staged:
                actual_seed = random.randrange(0, 2**63 - 1) if int(seed) < 0 else int(seed)
                runtime = self._runtime() if hasattr(self.services, "_runtime_config") else None
                use_tela_input = (
                    runtime is not None
                    and can_route_upscaler_to_tela(SEEDVR2_UPSCALE, runtime, seedvr2_model=model_choice)[0]
                )
                progress(0, desc="Checking SeedVR2 input upscaler")
                if not use_tela_input:
                    available = set(self.services.object_info())
                    missing = required_seedvr2_image_upscale_nodes() - available
                    if missing:
                        raise H3Error(
                            "SeedVR2 input upscaling requires current ComfyUI nodes: "
                            + ", ".join(sorted(missing))
                        )
                models = self.services.load_model_config()
                self.services.ensure_seedvr2_upscale_models(models, model_choice)
                if force_offload and not use_tela_input:
                    progress(0, desc="Unloading resident models")
                    self.services.unload_comfy_models()
                output_token = uuid.uuid4().hex
                if use_tela_input:
                    from h3_app.status import StageTimings

                    total_items = len(staged)
                    for idx, (slot_key, staged_path, scale_by) in enumerate(staged, 1):
                        src_path = (
                            Path(staged_path)
                            if Path(staged_path).is_file()
                            else (Path(runtime.input_dir) / staged_path)
                        )
                        target_png = (
                            Path(runtime.output_dir)
                            / "h3"
                            / "input_upscale"
                            / f"{output_token}_{slot_key}.png"
                        ).resolve()
                        timings = StageTimings(
                            f"SeedVR2 {model_choice}",
                            time.monotonic(),
                            f"Upscaling input {idx}/{total_items} (Tela)",
                        )
                        gen = shared_tela_server(runtime).run_cli_render(
                            lambda binary, pending, src=src_path, sc=scale_by: build_upscaler_tela_command(
                                binary,
                                runtime,
                                option=SEEDVR2_UPSCALE,
                                source_path=src,
                                output_path=pending,
                                seed=actual_seed,
                                scale=sc,
                                seedvr2_model=model_choice,
                                is_image=True,
                            ),
                            target_png,
                            stage_label=f"Upscaling input {idx}/{total_items} with SeedVR2 {model_choice} (Tela)",
                            started=time.monotonic(),
                            timings=timings,
                            progress=progress,
                        )
                        try:
                            while True:
                                next(gen)
                        except StopIteration as stop:
                            results[slot_key] = str(stop.value)
                        finally:
                            timings.finish()
                else:
                    graph = self.services.build_seedvr2_image_upscale_graph(
                        source_images=staged,
                        seed=actual_seed,
                        models=models,
                        model_choice=model_choice,
                        output_token=output_token,
                    )
                    client_id = str(uuid.uuid4())
                    queued_at = time.time()
                    prompt_id = self.services.submit_prompt(graph, client_id)
                    for stage, completed, total, step, step_total in self.services.poll_comfy_progress(
                        prompt_id, graph
                    ):
                        if step is not None and step_total:
                            progress((step, step_total), desc=f"Upscaling inputs: {stage}")
                        elif total:
                            progress((completed, total), desc=f"Upscaling inputs: {stage}")
                    history = self.services.wait_for_history(prompt_id)
                    results.update(
                        self.services.resolve_seedvr2_input_upscale_outputs(
                            history, queued_at, output_token, generated_keys
                        )
                    )
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(f"Input image upscaling failed: {exc}") from exc
        component_updates: list[Any] = []
        downloads: list[str] = []
        for slot_key in slot_keys:
            if slot_key in generated_keys:
                path = str(results[slot_key])
                component_updates.append(gr.update(value=path))
            else:
                component_updates.append(gr.update())
            if slot_key in results:
                downloads.append(str(results[slot_key]))
        progress(1, desc="Input images ready")
        summary = (
            f"Upscaled {len(kandinsky_staged)} selected inputs with {model_choice}."
            if kandinsky else
            f"Fit selected images into a {int(frame_width)}×{int(frame_height)} frame: {len(staged)} upscaled with "
            f"SeedVR2 {model_choice}, {len(unchanged_results)} already large enough. Aspect ratios were preserved."
        ) + "\n\n" + "  \n".join(dimension_notes)
        return (*component_updates, downloads, summary)
