"""Lip-sync post-processing for completed video dubs (window planning, H3/worker render, assembly)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Iterator, Sequence
from uuid import uuid4

from h3_models import H3_TEXT_ENCODER_CHOICES, MODEL_SPECS

from h3_app.audio.pcm import encode_wav
from h3_app.errors import H3Error
from h3_app.generation.services import GenerationServices, ModelsServices
from h3_app.jobs import JobCancelled, check_cancelled
from h3_app.media_tools import has_encoder, probe_video_metadata
from h3_app.refinement import resolve_face_refinement
from h3_app.workflows.lip_sync import (
    DEFAULT_AUTO_FEATHER,
    DEFAULT_AUTO_STRENGTH,
    DEFAULT_CROP_SIZE,
    DEFAULT_LIP_SYNC_CROP_FACTOR,
    FPS,
    MAX_FRAMES,
    build_auto_lip_sync_graph,
    build_lip_sync_graph,
    snap_h3_frames,
    validate_lip_sync_window,
)

from . import lip_sync_runtime
from .alignment import FITTED_AUDIO_RATE
from .lip_sync_match import (
    ActiveSpeakerScanner,
    FaceTrack,
    Shot,
    ShotSpeakerAssignment,
    SourceScan,
    TrackObservation,
    assign_speakers_to_shots,
    get_or_scan_source,
    resolve_uncertain_with_gemini_decision,
    uncertain_assignments,
    video_fingerprint,
)
from .lip_sync_plan import (
    DEFAULT_CONTEXT_SECONDS,
    DEFAULT_LATENTSYNC_GUIDANCE,
    DEFAULT_LATENTSYNC_STEPS,
    DEFAULT_LIP_SYNC_ENGINE,
    DEFAULT_MAX_FACE_SIZE,
    DEFAULT_MAX_GAP_SECONDS,
    DEFAULT_MAX_WINDOW_SECONDS,
    DEFAULT_MIN_FACE_SIZE,
    DEFAULT_MUSETALK_BBOX_SHIFT,
    DEFAULT_SHOT_THRESHOLD,
    LIP_SYNC_ENGINES,
    LipSyncWindow,
    OVERRIDES_FILE,
    PLAN_FILE,
    REPORT_FILE,
    TAKE_ORIGINAL,
    TAKES_DIR,
    TAKES_FILE,
    WINDOW_CACHE_DIR,
    _NO_FACE_MARKERS,
    _assignment_from_dict,
    _plan_assignments,
    _plan_cuts,
    _plan_shots,
    _reviewed_windows,
    _save_lip_sync_plan,
    build_lip_sync_plan_payload,
    detect_lip_sync_plan,
    detect_shot_cuts,
    filter_lip_sync_windows,
    fitted_dialogue,
    load_lip_sync_plan,
    load_manual_overrides,
    plan_lip_sync_windows,
    resolve_lip_sync_crop_size,
    revise_lip_sync_plan,
    save_manual_overrides,
    validate_face_size_range,
    validate_lip_sync_engine,
    validate_lip_sync_options,
)
from .lip_sync_splice import (
    _build_splice_filter_graph,
    _extract_window_slice,
    assemble_lip_sync_video,
    build_shot_preview_clip,
    lip_sync_take_preview_path,
)
from .lip_sync_takes import (
    _format_clock,
    _is_no_face_error,
    _plan_shot_bounds,
    _record_shot_take,
    _save_lip_sync_report,
    _settings_snapshot,
    _short_error,
    _store_cached_window,
    _takes_dir,
    _window_cache_dir,
    _window_location,
    clear_lip_sync_history_takes,
    delete_lip_sync_shot_take,
    load_lip_sync_takes,
    parse_shot_key,
    save_lip_sync_takes,
    select_lip_sync_shot_take,
    shot_key_str,
    window_cache_key,
)
from .pipeline import blocking

def _engine_options(
    engine: str,
    *,
    feather: int,
    bbox_shift: int,
    inference_steps: int,
    guidance_scale: float,
) -> dict[str, Any]:
    if engine == "musetalk":
        return {"feather": int(feather), "bbox_shift": int(bbox_shift)}
    if engine == "latentsync":
        return {
            "feather": int(feather),
            "inference_steps": int(inference_steps),
            "guidance_scale": round(float(guidance_scale), 4),
        }
    return {}


def _render_window_via_worker(
    *,
    engine: str,
    window: LipSyncWindow,
    slice_path: Path,
    wav_path: Path,
    output_path: Path,
    feather: int,
    seed: int,
    bbox_shift: int,
    inference_steps: int,
    guidance_scale: float,
    runtime: Any,
    free_gpu: Any,
    hf_token: str | None,
    report: Callable[[str], None],
) -> Path:
    payload: dict[str, Any] = {
        "video_path": str(slice_path),
        "audio_path": str(wav_path),
        "output_path": str(output_path),
        "source_frames": window.source_frames,
        "fps": FPS,
        "active_start_frame": window.active_start_frame,
        "active_end_frame": window.active_end_frame,
        "face_target": list(window.face_target) if window.face_target is not None else None,
        "feather": int(feather),
    }
    if engine == "musetalk":
        payload["bbox_shift"] = int(bbox_shift)
    else:
        payload.update(
            seed=int(seed),
            inference_steps=int(inference_steps),
            guidance_scale=float(guidance_scale),
        )
    reply = lip_sync_runtime.run(
        f"render_{engine}",
        payload,
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    rendered = Path(reply.get("output_path") or output_path)
    if not rendered.is_file():
        raise H3Error(f"Lip-sync worker completed {engine}, but its output could not be located.")
    return rendered


def _h3_text_encoder_choice(models, refinement: dict[str, Any], filename: str) -> str | None:
    if "text_encoder" in refinement:
        return str(refinement["text_encoder"])
    configured = models.text_encoders or {}
    for label, key in H3_TEXT_ENCODER_CHOICES.items():
        if filename == (configured.get(label) or MODEL_SPECS[key].local_name):
            return label
    return None


def _prepare_h3_lip_sync_models(services: ModelsServices, models, refinement: dict[str, Any]) -> None:
    """Provision the H3 checkpoint, LoRA, text encoder, VAEs, and adapters used by lip sync."""
    config = resolve_face_refinement(refinement, models)
    settings = config["settings"]
    mode = settings["mode"]
    profile_key = models.profile_key(settings["model_profile"])
    services.ensure_profile_model(profile_key, models.profile(profile_key), mode)
    if config["lora"]:
        services.ensure_turbo_lora(models, config["variant"], mode)
    text_encoder_choice = _h3_text_encoder_choice(models, refinement, config["text_encoder"])
    if text_encoder_choice is not None:
        services.ensure_h3_text_encoder(models, text_encoder_choice)
    services.ensure_base_video_vae(models)
    services.ensure_audio_vae(models)
    encoder, decoder = settings["video_encoder"], settings["lightvae_decoder"]
    if encoder != "Original" or decoder != "none":
        services.ensure_lightvae(encoder, decoder)
    if settings["use_sol_vae"]:
        services.ensure_int8_video_vae(models, sol=True)
    elif settings["use_lynnreal_vae"]:
        services.ensure_int8_video_vae(models, lynnreal=True)
    elif settings["use_int8_vae"]:
        services.ensure_int8_video_vae(models)
    if settings["semantic_bridge"] and settings["semantic_bridge_alpha"]:
        services.ensure_h3_semantic_bridge()
    if str(settings["attention_mode"]).lower() == "veda":
        services.ensure_h3_veda_predictor(mode)


def _render_window_via_comfy(
    *,
    index: int,
    total: int,
    window: LipSyncWindow,
    slice_path: Path,
    wav_path: Path,
    services: GenerationServices,
    models: Any,
    config: dict[str, Any],
    crop_size: int,
    seed: int,
    strength: float,
    feather: int,
) -> Iterator[str]:
    staged_video = services.media.stage_file(str(slice_path), "lip_sync")
    staged_dialogue = services.media.stage_file(str(wav_path), "lip_sync")
    client_id = uuid4().hex
    graph = build_auto_lip_sync_graph(
        video=staged_video,
        dialogue=staged_dialogue,
        frames=window.render_frames,
        models=models,
        refinement=config,
        output_prefix=f"dubbing/.lip-sync-window/{client_id}",
        crop_size=crop_size,
        seed=seed,
        strength=strength,
        active_start=window.active_start_frame,
        active_end=window.active_end_frame,
        face_target=window.face_target,
        feather=feather,
    )
    yield f"Rendering lip-sync window {index}/{total}"
    check_cancelled()
    queued_at = time.time()
    prompt_id = services.execution.submit_prompt(graph, client_id)
    for stage, _completed, _total, _step, _step_total in services.execution.poll_comfy_progress(prompt_id, graph):
        check_cancelled()
        yield f"Window {index}/{total}: {stage}"
    rendered_path = services.media.resolve_output(services.execution.wait_for_history(prompt_id), queued_at)
    check_cancelled()
    if not rendered_path.name.startswith(f"{client_id}_"):
        raise H3Error(f"Window {index}/{total} finished, but its output could not be located.")
    return rendered_path


def render_dub_lip_sync(
    *,
    dub: Path,
    services: GenerationServices | None,
    speaker: str | None = None,
    refinement: dict[str, Any] | None = None,
    crop_size: int = DEFAULT_CROP_SIZE,
    strength: float = DEFAULT_AUTO_STRENGTH,
    feather: int = DEFAULT_AUTO_FEATHER,
    seed: int = 0,
    output: Path | None = None,
    shot_threshold: float = DEFAULT_SHOT_THRESHOLD,
    scanner: ActiveSpeakerScanner | None = None,
    manual_overrides: dict[tuple[int, str], int | None] | None = None,
    visual_speakers: Sequence[dict[str, Any]] | None = None,
    use_cache: bool = True,
    scan_cache_dir: Path | None = None,
    gemini_api_key: str | None = None,
    reviewed_plan: dict[str, Any] | None = None,
    source_video: Path | None = None,
    min_face_size: float | None = None,
    max_face_size: float | None = None,
    engine: str = DEFAULT_LIP_SYNC_ENGINE,
    bbox_shift: int = DEFAULT_MUSETALK_BBOX_SHIFT,
    inference_steps: int = DEFAULT_LATENTSYNC_STEPS,
    guidance_scale: float = DEFAULT_LATENTSYNC_GUIDANCE,
    runtime: Any = None,
    free_gpu: Any = None,
    hf_token: str | None = None,
) -> Iterator[str | Path]:
    """Automatically scan shots, match speakers, render lip-sync patches (cached per window), and assemble MP4."""
    check_cancelled()
    engine = validate_lip_sync_engine(engine)
    validated_options = validate_lip_sync_options(
        bbox_shift=bbox_shift,
        inference_steps=inference_steps,
        guidance_scale=guidance_scale,
    )
    bbox_shift = validated_options["bbox_shift"]
    inference_steps = validated_options["inference_steps"]
    guidance_scale = validated_options["guidance_scale"]
    min_size, max_size = validate_face_size_range(min_face_size, max_face_size)
    if reviewed_plan is None:
        for update in detect_lip_sync_plan(
            dub=dub, services=services, shot_threshold=shot_threshold, scanner=scanner,
            manual_overrides=manual_overrides, visual_speakers=visual_speakers,
            scan_cache_dir=scan_cache_dir, gemini_api_key=gemini_api_key, source_video=source_video,
        ):
            if isinstance(update, dict):
                reviewed_plan = update
            else:
                yield update
    else:
        yield "Using reviewed face assignments"
    assignments = _plan_assignments(reviewed_plan)
    backend = reviewed_plan["backend"]
    if reviewed_plan.get("window_version") == 5 and "windows" in reviewed_plan:
        windows = [LipSyncWindow(**w) for w in reviewed_plan["windows"] if speaker is None or w["speaker"] == speaker]
    else:
        windows = _reviewed_windows(dub, reviewed_plan, assignments, visual_speakers=visual_speakers, speaker=speaker)
    if not windows:
        raise H3Error("No confident on-screen speaking windows were found for lip sync.")
    total_before_filter = len(windows)
    windows = filter_lip_sync_windows(windows, min_face_size=min_size, max_face_size=max_size)
    filtered_windows = total_before_filter - len(windows)
    if not windows:
        raise H3Error("No speaking windows fall within the selected face size range. Widen the range or manually select a face.")
    if filtered_windows > 0:
        yield f"Filtered {filtered_windows} window(s) outside face size range ({len(windows)} to render)"

    is_h3 = engine == "h3"
    models = None
    free_gpu_cb = None
    h3_models_ready = False
    if is_h3:
        if services is None:
            raise H3Error("Generation services are required for H3 lip sync.")
        lip_sync_runtime.stop()
        models = services.models.load_model_config()
    else:
        if runtime is None:
            raise H3Error("Lip sync runtime is not configured.")
        free_gpu_cb = free_gpu or (services.models.unload_comfy_models if services is not None else (lambda: None))

    rendered_windows: list[tuple[LipSyncWindow, Path]] = []
    cached_hits = 0
    skipped_windows = 0
    failed_windows: list[dict[str, Any]] = []
    cache_dir = _window_cache_dir(dub)
    plan_w, plan_h = reviewed_plan.get("width"), reviewed_plan.get("height")
    video_size = (int(plan_w), int(plan_h)) if plan_w and plan_h else None

    with TemporaryDirectory(prefix="h3-lip-sync-auto-") as directory:
        work_dir = Path(directory)
        total = len(windows)
        for index, window in enumerate(windows, start=1):
            check_cancelled()
            frame_count = window.render_frames if is_h3 else window.source_frames
            dialogue = fitted_dialogue(dub, window.speaker, window.first_frame, frame_count, allow_silence=True)
            config = {
                **(refinement or {}),
                "_source_duration": frame_count / FPS,
                "_feather": int(feather),
            }
            options = None if is_h3 else _engine_options(
                engine,
                feather=feather,
                bbox_shift=bbox_shift,
                inference_steps=inference_steps,
                guidance_scale=guidance_scale,
            )
            effective_crop_size = resolve_lip_sync_crop_size(window, video_size, crop_size) if is_h3 else 0
            window_seed = seed + window.first_frame
            cache_path = None
            if use_cache:
                key = window_cache_key(
                    dub,
                    window,
                    dialogue,
                    crop_size=effective_crop_size,
                    strength=strength if is_h3 else 0.0,
                    seed=window_seed,
                    refinement=config,
                    engine=engine,
                    engine_options=options,
                )
                cache_path = cache_dir / f"{key}.mp4"
                if cache_path.is_file() and cache_path.stat().st_size > 0:
                    cached_hits += 1
                    yield f"Reusing cached window {index}/{total}"
                    rendered_windows.append((window, cache_path))
                    continue

            yield f"Preparing lip-sync window {index}/{total} ({_window_location(window)})"
            if is_h3 and not h3_models_ready:
                assert services is not None
                yield "Preparing H3 lip-sync models"
                check_cancelled()
                _prepare_h3_lip_sync_models(services.models, models, config)
                services.models.ensure_model_keys(("face_yolov8m",))
                h3_models_ready = True

            try:
                wav_path = work_dir / f"window_{index:03d}.wav"
                wav_path.write_bytes(encode_wav(dialogue, FITTED_AUDIO_RATE))
                slice_path = _extract_window_slice(dub, window, work_dir / f"window_{index:03d}.mp4", pad=is_h3)
                if is_h3:
                    assert services is not None
                    rendered_path = yield from _render_window_via_comfy(
                        index=index,
                        total=total,
                        window=window,
                        slice_path=slice_path,
                        wav_path=wav_path,
                        services=services,
                        models=models,
                        config=config,
                        crop_size=effective_crop_size,
                        seed=window_seed,
                        strength=strength,
                        feather=feather,
                    )
                else:
                    status = f"Rendering lip-sync window {index}/{total} ({engine})"
                    yield status
                    check_cancelled()
                    rendered_path = yield from blocking(status, lambda report: _render_window_via_worker(
                        engine=engine,
                        window=window,
                        slice_path=slice_path,
                        wav_path=wav_path,
                        output_path=work_dir / f"rendered_{index:03d}.mp4",
                        feather=feather,
                        seed=window_seed,
                        bbox_shift=bbox_shift,
                        inference_steps=inference_steps,
                        guidance_scale=guidance_scale,
                        runtime=runtime,
                        free_gpu=free_gpu_cb,
                        hf_token=hf_token,
                        report=report,
                    ))
                    check_cancelled()
            except JobCancelled:
                raise
            except Exception as exc:
                if _is_no_face_error(exc):
                    skipped_windows += 1
                    yield f"Window {index}/{total} ({_window_location(window)}): no face detected, keeping original frames"
                    continue
                reason = _short_error(exc)
                failed_windows.append({
                    "window_index": index,
                    "shot_index": window.shot_index,
                    "speaker": window.speaker,
                    "start": round(float(window.start), 3),
                    "end": round(float(window.end), 3),
                    "error": reason,
                })
                print(
                    f"[Lip Sync] Window {index}/{total} ({_window_location(window)}) failed: {reason}",
                    flush=True,
                )
                yield f"Window {index}/{total} ({_window_location(window)}) failed: {reason} — keeping original frames"
                continue

            if cache_path is not None:
                try:
                    rendered_path = _store_cached_window(rendered_path, cache_path)
                except OSError:
                    pass
            rendered_windows.append((window, rendered_path))

        if not rendered_windows:
            if failed_windows:
                first = failed_windows[0]
                loc = (
                    f"Shot {first['shot_index'] + 1} "
                    f"({_format_clock(first['start'])}–{_format_clock(first['end'])}, {first['speaker']})"
                )
                extra = f" (+{len(failed_windows) - 1} more)" if len(failed_windows) > 1 else ""
                raise H3Error(f"Lip sync failed on {loc}{extra}: {first['error']}")
            raise H3Error("No faces were detected in any speaking window for lip sync.")
        yield "Assembling the lip-synced video"
        check_cancelled()
        destination = output or dub.with_name(f"{dub.stem}.lipsync.mp4")
        assembled = assemble_lip_sync_video(dub, rendered_windows, destination)
        _save_lip_sync_report(
            dub, output=assembled, backend=backend, engine=engine,
            total_windows=len(windows), cached_windows=cached_hits,
            skipped_windows=skipped_windows, assignments=assignments,
            failed_windows=failed_windows, filtered_windows=filtered_windows,
            face_size_range=(min_size, max_size),
        )
        try:
            registry = load_lip_sync_takes(dub)
            shot_bounds = _plan_shot_bounds(reviewed_plan)
            grouped: dict[tuple[int, str], list[tuple[LipSyncWindow, Path]]] = {}
            for win, rpath in rendered_windows:
                if rpath.parent == cache_dir and rpath.is_file():
                    grouped.setdefault((win.shot_index, win.speaker), []).append((win, rpath))
            settings_snapshot = _settings_snapshot(
                engine,
                strength=strength,
                feather=feather,
                bbox_shift=bbox_shift,
                inference_steps=inference_steps,
                guidance_scale=guidance_scale,
            )
            shot_takes_map: dict[str, str] = {}
            for (s_idx, spk), win_list in grouped.items():
                assign = assignments.get((s_idx, spk))
                bounds = shot_bounds.get(s_idx)
                take = _record_shot_take(
                    dub,
                    registry,
                    shot_index=s_idx,
                    speaker=spk,
                    engine=engine,
                    settings=settings_snapshot,
                    track_id=assign.track_id if assign is not None else None,
                    shot_windows=win_list,
                    shot_start=bounds[0] if bounds else None,
                    shot_end=bounds[1] if bounds else None,
                    build_preview=True,
                    force_new=False,
                )
                shot_takes_map[shot_key_str(s_idx, spk)] = take["id"]
            registry["assembled"] = {
                "output": assembled.name,
                "at": time.time(),
                "shot_takes": shot_takes_map,
            }
            save_lip_sync_takes(dub, registry)
        except Exception:
            pass
    yield assembled


def render_lip_sync_shots(
    *,
    dub: Path,
    shot_keys: Sequence[str | tuple[int, str]],
    services: GenerationServices | None,
    reviewed_plan: dict[str, Any] | None = None,
    refinement: dict[str, Any] | None = None,
    crop_size: int = DEFAULT_CROP_SIZE,
    strength: float = DEFAULT_AUTO_STRENGTH,
    feather: int = DEFAULT_AUTO_FEATHER,
    seed: int = 0,
    fresh: bool = True,
    engine: str = DEFAULT_LIP_SYNC_ENGINE,
    bbox_shift: int = DEFAULT_MUSETALK_BBOX_SHIFT,
    inference_steps: int = DEFAULT_LATENTSYNC_STEPS,
    guidance_scale: float = DEFAULT_LATENTSYNC_GUIDANCE,
    runtime: Any = None,
    free_gpu: Any = None,
    hf_token: str | None = None,
) -> Iterator[str | dict[str, Any]]:
    """Render lip-sync takes for only the selected shot(s), saving preview clips without full assembly."""
    check_cancelled()
    engine = validate_lip_sync_engine(engine)
    validated_options = validate_lip_sync_options(
        bbox_shift=bbox_shift,
        inference_steps=inference_steps,
        guidance_scale=guidance_scale,
    )
    bbox_shift = validated_options["bbox_shift"]
    inference_steps = validated_options["inference_steps"]
    guidance_scale = validated_options["guidance_scale"]

    parsed_keys: list[tuple[int, str]] = []
    seen_keys: set[tuple[int, str]] = set()
    for raw in shot_keys or ():
        key = parse_shot_key(raw)
        if key not in seen_keys:
            seen_keys.add(key)
            parsed_keys.append(key)
    if not parsed_keys:
        raise H3Error("Select at least one shot to render.")

    plan = reviewed_plan or load_lip_sync_plan(dub)
    if plan is None:
        raise H3Error("Detect faces and speakers before rendering shot takes.")
    assignments = _plan_assignments(plan)
    if plan.get("window_version") == 5 and "windows" in plan:
        all_windows = [LipSyncWindow(**w) for w in plan["windows"]]
    else:
        all_windows = _reviewed_windows(dub, plan, assignments)

    windows_by_key: dict[tuple[int, str], list[LipSyncWindow]] = {}
    for win in all_windows:
        k = (win.shot_index, win.speaker)
        if k in seen_keys:
            windows_by_key.setdefault(k, []).append(win)

    ordered_shot_keys = [k for k in parsed_keys if windows_by_key.get(k)]
    if not ordered_shot_keys:
        if all(
            (a := assignments.get(k)) is not None
            and a.status not in ("uncertain", "off_screen")
            and (a.track_id is not None or a.face_center is not None)
            for k in parsed_keys
        ):
            raise H3Error("Selected shot(s) have no non-overlapping dubbed speaking frames to render in this shot.")
        raise H3Error("Selected shot(s) have no on-screen speaking windows. Assign a visible face first.")

    is_h3 = engine == "h3"
    models = None
    free_gpu_cb = None
    h3_models_ready = False
    if is_h3:
        if services is None:
            raise H3Error("Generation services are required for H3 lip sync.")
        lip_sync_runtime.stop()
        models = services.models.load_model_config()
    else:
        if runtime is None:
            raise H3Error("Lip sync runtime is not configured.")
        free_gpu_cb = free_gpu or (services.models.unload_comfy_models if services is not None else (lambda: None))

    registry = load_lip_sync_takes(dub)
    cache_dir = _window_cache_dir(dub)
    plan_w, plan_h = plan.get("width"), plan.get("height")
    video_size = (int(plan_w), int(plan_h)) if plan_w and plan_h else None
    shot_bounds = _plan_shot_bounds(plan)
    settings_snapshot = _settings_snapshot(
        engine,
        strength=strength,
        feather=feather,
        bbox_shift=bbox_shift,
        inference_steps=inference_steps,
        guidance_scale=guidance_scale,
    )

    total_shots = len(ordered_shot_keys)
    rendered_shots: list[dict[str, Any]] = []
    failed_windows: list[dict[str, Any]] = []

    with TemporaryDirectory(prefix="h3-lip-sync-shots-") as directory:
        work_dir = Path(directory)
        for shot_pos, (s_idx, spk) in enumerate(ordered_shot_keys, start=1):
            check_cancelled()
            s_key = shot_key_str(s_idx, spk)
            yield {"shot_key": s_key, "state": "rendering"}
            existing_entry = registry.get("shots", {}).get(s_key) or {}
            next_num = int(existing_entry.get("next_number") or (len(existing_entry.get("takes") or ()) + 1))
            shot_wins = windows_by_key[(s_idx, spk)]
            shot_rendered: list[tuple[LipSyncWindow, Path]] = []
            first_failure = len(failed_windows)

            for w_idx, window in enumerate(shot_wins, start=1):
                check_cancelled()
                frame_count = window.render_frames if is_h3 else window.source_frames
                dialogue = fitted_dialogue(dub, window.speaker, window.first_frame, frame_count, allow_silence=True)
                config = {
                    **(refinement or {}),
                    "_source_duration": frame_count / FPS,
                    "_feather": int(feather),
                }
                options = None if is_h3 else _engine_options(
                    engine,
                    feather=feather,
                    bbox_shift=bbox_shift,
                    inference_steps=inference_steps,
                    guidance_scale=guidance_scale,
                )
                effective_crop_size = resolve_lip_sync_crop_size(window, video_size, crop_size) if is_h3 else 0
                window_seed = seed + window.first_frame + (next_num * 1009 if fresh else 0)
                key = window_cache_key(
                    dub,
                    window,
                    dialogue,
                    crop_size=effective_crop_size,
                    strength=strength if is_h3 else 0.0,
                    seed=window_seed,
                    refinement=config,
                    engine=engine,
                    engine_options=options,
                )
                cache_path = cache_dir / f"{key}.mp4"
                if not fresh and cache_path.is_file() and cache_path.stat().st_size > 0:
                    yield f"Shot {s_idx + 1} ({shot_pos}/{total_shots}): reusing cached window"
                    shot_rendered.append((window, cache_path))
                    continue

                yield f"Rendering Shot {s_idx + 1} ({shot_pos}/{total_shots}, {_window_location(window)})"
                if is_h3 and not h3_models_ready:
                    assert services is not None
                    yield "Preparing H3 lip-sync models"
                    check_cancelled()
                    _prepare_h3_lip_sync_models(services.models, models, config)
                    services.models.ensure_model_keys(("face_yolov8m",))
                    h3_models_ready = True

                try:
                    wav_path = work_dir / f"shot_{s_idx}_{w_idx}.wav"
                    wav_path.write_bytes(encode_wav(dialogue, FITTED_AUDIO_RATE))
                    slice_path = _extract_window_slice(dub, window, work_dir / f"shot_{s_idx}_{w_idx}.mp4", pad=is_h3)
                    if is_h3:
                        assert services is not None
                        rendered_path = yield from _render_window_via_comfy(
                            index=shot_pos,
                            total=total_shots,
                            window=window,
                            slice_path=slice_path,
                            wav_path=wav_path,
                            services=services,
                            models=models,
                            config=config,
                            crop_size=effective_crop_size,
                            seed=window_seed,
                            strength=strength,
                            feather=feather,
                        )
                    else:
                        status = f"Rendering Shot {s_idx + 1} ({shot_pos}/{total_shots}, {engine})"
                        yield status
                        check_cancelled()
                        rendered_path = yield from blocking(status, lambda report: _render_window_via_worker(
                            engine=engine,
                            window=window,
                            slice_path=slice_path,
                            wav_path=wav_path,
                            output_path=work_dir / f"rendered_{s_idx}_{w_idx}.mp4",
                            feather=feather,
                            seed=window_seed,
                            bbox_shift=bbox_shift,
                            inference_steps=inference_steps,
                            guidance_scale=guidance_scale,
                            runtime=runtime,
                            free_gpu=free_gpu_cb,
                            hf_token=hf_token,
                            report=report,
                        ))
                        check_cancelled()
                except JobCancelled:
                    raise
                except Exception as exc:
                    reason = _short_error(exc)
                    failed_windows.append({
                        "shot_index": window.shot_index,
                        "speaker": window.speaker,
                        "start": round(float(window.start), 3),
                        "end": round(float(window.end), 3),
                        "error": reason,
                    })
                    yield f"Shot {s_idx + 1} ({_window_location(window)}) failed: {reason}"
                    continue

                rendered_path = _store_cached_window(rendered_path, cache_path)
                shot_rendered.append((window, rendered_path))

            if shot_rendered:
                yield f"Building preview clip for Shot {s_idx + 1} ({shot_pos}/{total_shots})"
                assign = assignments.get((s_idx, spk))
                bounds = shot_bounds.get(s_idx)
                take = _record_shot_take(
                    dub,
                    registry,
                    shot_index=s_idx,
                    speaker=spk,
                    engine=engine,
                    settings=settings_snapshot,
                    track_id=assign.track_id if assign is not None else None,
                    shot_windows=shot_rendered,
                    shot_start=bounds[0] if bounds else None,
                    shot_end=bounds[1] if bounds else None,
                    build_preview=True,
                    force_new=fresh,
                )
                save_lip_sync_takes(dub, registry)
                rendered_shots.append({"shot_key": s_key, "shot_index": s_idx, "speaker": spk, "take": take})
                yield {"shot_key": s_key, "state": "rendered"}
            else:
                yield {"shot_key": s_key, "state": "failed", "error": failed_windows[first_failure]["error"]}

    if not rendered_shots:
        if failed_windows:
            first = failed_windows[0]
            raise H3Error(f"Shot {first['shot_index'] + 1} failed: {first['error']}")
        raise H3Error("No shot takes were rendered.")

    yield {"rendered_shots": rendered_shots, "failed_windows": failed_windows, "takes": registry}


def assemble_lip_sync_from_takes(
    *,
    dub: Path,
    output: Path | None = None,
) -> Iterator[str | Path]:
    """Fast-splice the full lip-synced MP4 using each shot's active take (no GPU rendering)."""
    check_cancelled()
    registry = load_lip_sync_takes(dub)
    plan = load_lip_sync_plan(dub)
    cache_dir = _window_cache_dir(dub)
    rendered_windows: list[tuple[LipSyncWindow, Path]] = []
    shot_takes_map: dict[str, str] = {}
    engines_used: set[str] = set()

    for s_key, entry in sorted((registry.get("shots") or {}).items()):
        if not isinstance(entry, dict):
            continue
        active_id = str(entry.get("active_take_id") or TAKE_ORIGINAL)
        if active_id == TAKE_ORIGINAL:
            continue
        take = next((tk for tk in entry.get("takes") or () if tk.get("id") == active_id), None)
        if not take:
            continue
        win_pairs: list[tuple[LipSyncWindow, Path]] = []
        valid = True
        for item in take.get("windows") or ():
            cache_name = item.get("cache_file")
            win_data = item.get("window")
            if not cache_name or not isinstance(win_data, dict):
                valid = False
                break
            cpath = cache_dir / str(cache_name)
            if not cpath.is_file():
                valid = False
                break
            win_pairs.append((LipSyncWindow(**win_data), cpath))
        if valid and win_pairs:
            rendered_windows.extend(win_pairs)
            shot_takes_map[s_key] = active_id
            if take.get("engine"):
                engines_used.add(str(take["engine"]))

    if not rendered_windows:
        raise H3Error("No active shot takes to assemble. Render at least one shot take first.")

    prev_map = (registry.get("assembled") or {}).get("shot_takes") or {}
    changed_count = sum(
        1 for k in (set(shot_takes_map) | set(prev_map))
        if shot_takes_map.get(k) != prev_map.get(k)
    )
    if prev_map and changed_count > 0:
        yield f"Assembling full video (patching {changed_count} changed shot(s), reusing {max(0, len(shot_takes_map) - changed_count)} cached)"
    else:
        yield f"Assembling full video from {len(shot_takes_map)} active shot take(s)"
    check_cancelled()
    destination = output or dub.with_name(f"{dub.stem}.lipsync.mp4")
    assembled = assemble_lip_sync_video(dub, rendered_windows, destination)
    registry["assembled"] = {
        "output": assembled.name,
        "at": time.time(),
        "shot_takes": shot_takes_map,
    }
    save_lip_sync_takes(dub, registry)
    assignments = _plan_assignments(plan) if plan else {}
    engine_label = next(iter(engines_used)) if len(engines_used) == 1 else "mixed"
    _save_lip_sync_report(
        dub,
        output=assembled,
        backend=(plan or {}).get("backend", "takes"),
        engine=engine_label,
        total_windows=len(rendered_windows),
        cached_windows=len(rendered_windows),
        skipped_windows=0,
        assignments=assignments,
        failed_windows=[],
    )
    yield assembled


def render_lip_sync_preview(*, dub: Path, speaker: str, first_frame: int, crop: Path, mask: Path,
                            services: GenerationServices, refinement: dict[str, Any] | None = None,
                            strength: float = 0.4) -> Iterator[str | Path]:
    """Run the single-window prototype on a supplied 24 fps face crop and grayscale mask.

    The crop and mask start at ``first_frame`` on the dub's 24 fps timeline, share
    its H3-grid frame count, and use the same crop coordinates. The output is a
    crop preview with fitted speech.
    """
    yield "Checking the lip-sync window"
    check_cancelled()
    picture = services.media.probe_video_metadata(crop)
    matte = services.media.probe_video_metadata(mask)
    width, height, frames = picture.width, picture.height, picture.frame_count
    validate_lip_sync_window(width, height, frames, strength)
    if (picture.fps != FPS or matte.fps != FPS
            or (matte.width, matte.height, matte.frame_count) != (width, height, frames)):
        raise H3Error("The face crop and mouth mask must have matching dimensions and frame counts at 24 fps.")
    dialogue = fitted_dialogue(dub, speaker, first_frame, frames)
    models = services.models.load_model_config()
    config = {**(refinement or {}), "_source_duration": frames / FPS}
    yield "Preparing H3 lip-sync models"
    check_cancelled()
    _prepare_h3_lip_sync_models(services.models, models, config)
    client_id = uuid4().hex
    with TemporaryDirectory(prefix="h3-lip-sync-") as directory:
        wav = Path(directory) / "dialogue.wav"
        wav.write_bytes(encode_wav(dialogue, FITTED_AUDIO_RATE))
        staged_dialogue = services.media.stage_file(str(wav), "lip_sync")
    graph = build_lip_sync_graph(
        crop=services.media.stage_file(str(crop), "lip_sync"),
        mask=services.media.stage_file(str(mask), "lip_sync"), dialogue=staged_dialogue,
        width=width, height=height, frames=frames, models=models, refinement=config,
        output_prefix=f"dubbing/.lip-sync-preview/{client_id}", strength=strength,
    )
    yield "Rendering the H3 mouth patch"
    check_cancelled()
    queued_at = time.time()
    prompt_id = services.execution.submit_prompt(graph, client_id)
    for stage, _completed, _total, _step, _step_total in services.execution.poll_comfy_progress(prompt_id, graph):
        check_cancelled()
        yield stage
    output = services.media.resolve_output(services.execution.wait_for_history(prompt_id), queued_at)
    check_cancelled()
    if not output.name.startswith(f"{client_id}_"):
        raise H3Error("The render finished, but its lip-sync preview could not be located.")
    yield output
