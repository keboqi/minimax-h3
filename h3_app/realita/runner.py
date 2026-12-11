"""Run SenseNova-Realita V1.0 streaming avatar jobs through local ComfyUI."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import uuid
from typing import Any, Callable, Iterable, Mapping

import requests

from h3_app.comfy import ComfyClient
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.execution import ExecutionRunner
from h3_app.jobs import JOBS
from h3_app.model_service import ensure_models, load_model_config
from h3_app.outputs import OutputContext, resolve_output
from h3_app.workflows.realita import (
    DEFAULT_MODE,
    DEFAULT_RESOLUTION,
    FPS,
    MODE_REFA2V,
    MODE_REFA2VA,
    REALITA_DEFAULT_STEPS,
    REALITA_MODEL_FILENAME,
    REALITA_MODEL_KEY,
    build_motion_prompt_rows,
    build_realita_graph,
    compute_realita_canvas,
    normalize_realita_mode,
    normalize_realita_resolution,
    required_realita_nodes,
    snap_realita_frames,
)
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_models import MODEL_SPECS


def _probe_image_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as img:
            w, h = img.size
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        pass
    return None


def _stage_comfy_input(src: Path, input_dir: Path, subdir: str = "realita") -> str:
    """Copy a local media file into ComfyUI's input directory and return its relative name."""
    if not src.is_file():
        raise H3Error(f"Input file not found: {src}")
    dest_dir = Path(input_dir) / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    suffix = src.suffix.lower() or ".bin"
    dest = dest_dir / f"{digest}{suffix}"
    if not dest.is_file():
        shutil.copyfile(src, dest)
    return f"{subdir}/{dest.name}"


def _resolve_stock_h3_components(runtime: RuntimeConfig) -> tuple[str, str, str, list[str]]:
    """Resolve stock MiniMax-H3 text encoder, video VAE, and audio VAE filenames.

    Returns ``(text_encoder_name, video_vae_name, audio_vae_name, missing_model_keys)``.
    """
    models_root = Path(runtime.comfy_dir) / "models"
    missing_keys: list[str] = [REALITA_MODEL_KEY]

    text_encoder_name = ""
    video_vae_name = ""
    audio_vae_name = ""

    try:
        cfg = load_model_config(runtime=runtime)
        text_encoder_name = str(cfg.text_encoder or "")
        video_vae_name = str(cfg.video_vae or "")
        audio_vae_name = str(cfg.audio_vae or "")
    except Exception:
        pass

    # Prefer any already-installed stock H3 text encoder on disk.
    te_candidates = (
        ("text_encoder_int8", MODEL_SPECS["text_encoder_int8"].local_name),
        ("text_encoder", MODEL_SPECS["text_encoder"].local_name),
        ("text_encoder_bf16", MODEL_SPECS["text_encoder_bf16"].local_name),
    )
    if text_encoder_name and (models_root / "text_encoders" / text_encoder_name).is_file():
        pass
    else:
        found_te = next(
            (name for _, name in te_candidates if (models_root / "text_encoders" / name).is_file()),
            None,
        )
        if found_te:
            text_encoder_name = found_te
        else:
            text_encoder_name = MODEL_SPECS["text_encoder_int8"].local_name
            missing_keys.append("text_encoder_int8")

    vae_candidates = (
        ("video_vae", MODEL_SPECS["video_vae"].local_name),
        ("video_vae_int8", MODEL_SPECS["video_vae_int8"].local_name),
    )
    if video_vae_name and (models_root / "vae" / video_vae_name).is_file():
        pass
    else:
        found_vae = next(
            (name for _, name in vae_candidates if (models_root / "vae" / name).is_file()),
            None,
        )
        if found_vae:
            video_vae_name = found_vae
        else:
            video_vae_name = MODEL_SPECS["video_vae"].local_name
            missing_keys.append("video_vae")

    default_audio_vae = MODEL_SPECS["audio_vae"].local_name
    if not audio_vae_name or not (models_root / "vae" / audio_vae_name).is_file():
        audio_vae_name = default_audio_vae
        if not (models_root / "vae" / audio_vae_name).is_file():
            missing_keys.append("audio_vae")

    return text_encoder_name, video_vae_name, audio_vae_name, missing_keys


def run_realita_avatar(
    *,
    image_path: str | Path,
    audio_path: str | Path | None,
    mux_audio_path: str | Path | None = None,
    output_path: str | Path,
    global_prompt: str = "",
    prompt_timeline: Iterable[Mapping[str, Any]] | None = None,
    duration: float = 10.0,
    mode: str = DEFAULT_MODE,
    resolution: str = DEFAULT_RESOLUTION,
    seed: int = 42,
    steps: int = REALITA_DEFAULT_STEPS,
    runtime: RuntimeConfig,
    free_gpu: Callable[[], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute SenseNova-Realita V1.0 streaming avatar generation via ComfyUI."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)

    resolved_mode = normalize_realita_mode(mode)
    resolved_res = normalize_realita_resolution(resolution)
    portrait = Path(image_path)
    if not portrait.is_file():
        raise H3Error(f"Character portrait not found: {portrait}")

    audio_file = Path(audio_path) if audio_path else None
    if resolved_mode in {MODE_REFA2V, MODE_REFA2VA} and (audio_file is None or not audio_file.is_file()):
        label = "driving audio track" if resolved_mode == MODE_REFA2V else "reference voice audio clip"
        raise H3Error(f"Add a {label} before generating with SenseNova-Realita ({resolved_mode.upper()}).")

    # Stop any active Vidu S3 server so ComfyUI has full GPU VRAM.
    try:
        from h3_app.vidu_s3 import stop as stop_vidu_s3

        stop_vidu_s3()
    except Exception:
        pass
    if callable(free_gpu):
        try:
            free_gpu()
        except Exception:
            pass

    if on_progress:
        on_progress("Checking ComfyUI SenseNova-Realita streaming nodes…")

    client = ComfyClient(runtime.comfy_url, timeout=runtime.request_timeout)
    try:
        available_nodes = set(client.object_info())
    except requests.RequestException as exc:
        raise H3Error(f"ComfyUI is not reachable at {runtime.comfy_url}: {exc}") from exc

    motion_rows = build_motion_prompt_rows(prompt_timeline)
    use_nvenc = "H3SaveVideoNVENC" in available_nodes
    required = required_realita_nodes(
        mode=resolved_mode,
        has_motion_prompts=bool(motion_rows),
        use_nvenc=use_nvenc,
    )
    missing_nodes = sorted(required - available_nodes)
    if missing_nodes:
        raise H3Error(
            "SenseNova-Realita streaming nodes are not loaded in ComfyUI "
            f"(missing: {', '.join(missing_nodes)}). "
            "Re-run setup_h3.py (or rebuild the Modal image) and restart ComfyUI."
        )

    text_encoder_name, video_vae_name, audio_vae_name, model_keys = _resolve_stock_h3_components(runtime)
    if on_progress:
        on_progress("Ensuring SenseNova-Realita V1.0 & MiniMax-H3 weights…")
    ensure_models(
        tuple(model_keys),
        runtime=runtime,
        log_prefix="[realita-on-demand]",
    )

    width, height = compute_realita_canvas(resolved_res, _probe_image_size(portrait))
    frames = snap_realita_frames(duration)

    staged_portrait = _stage_comfy_input(portrait, runtime.input_dir)
    staged_driving = (
        _stage_comfy_input(audio_file, runtime.input_dir)
        if resolved_mode == MODE_REFA2V and audio_file is not None
        else None
    )
    staged_mux = (
        _stage_comfy_input(Path(mux_audio_path), runtime.input_dir)
        if resolved_mode == MODE_REFA2V and mux_audio_path and Path(mux_audio_path).is_file()
        else staged_driving
    )
    staged_ref_audio = (
        _stage_comfy_input(audio_file, runtime.input_dir)
        if resolved_mode == MODE_REFA2VA and audio_file is not None
        else None
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"h3/{out_path.stem}"

    graph = build_realita_graph(
        portrait_image=staged_portrait,
        global_prompt=global_prompt,
        motion_prompts=motion_rows,
        mode=resolved_mode,
        driving_audio=staged_driving,
        mux_audio=staged_mux,
        reference_audio=staged_ref_audio,
        width=width,
        height=height,
        frames=frames,
        seed=int(seed),
        steps=int(steps),
        model_name=REALITA_MODEL_FILENAME,
        text_encoder_name=text_encoder_name,
        video_vae_name=video_vae_name,
        audio_vae_name=audio_vae_name,
        output_prefix=prefix,
        available_nodes=available_nodes,
    )

    if on_progress:
        on_progress(
            f"Streaming SenseNova-Realita ({resolved_mode.upper()} · {width}×{height} · {frames} frames)…"
        )

    runner = ExecutionRunner(config=runtime, client=client, coordinator=JOBS)
    prompt_id = runner.submit(graph, client_id=f"realita-{uuid.uuid4().hex[:10]}")
    submission = prompt_id.submission
    for update in submission.progress():
        if on_progress and update.stage:
            if update.step is not None and update.total_steps:
                on_progress(f"SenseNova-Realita · {update.stage} ({update.step}/{update.total_steps})")
            else:
                on_progress(f"SenseNova-Realita · {update.stage}")

    history = submission.history()
    produced = resolve_output(
        history,
        submission.queued_at,
        context=OutputContext(runtime, submission.output_token),
    )
    if produced.resolve() != out_path.resolve():
        shutil.copy2(produced, out_path)

    return {
        "path": str(out_path),
        "width": width,
        "height": height,
        "fps": FPS,
        "frames": frames,
        "mode": resolved_mode,
    }
