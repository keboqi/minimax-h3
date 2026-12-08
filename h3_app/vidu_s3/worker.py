"""Standalone entry point: run ONLY with the isolated Vidu S3 Python 3.14 interpreter.

Implements single-GPU staged inference for both Vidu S3-Editing and Vidu S3-Avatar
using upstream ``engine`` classes with ``cp_group=None``, ``tp_group=None``,
``pipeline_parallel=False``, and ``parallel=False`` (no 4-GPU torchrun required).

Stages run sequentially on ``cuda:0`` with full VRAM release between stages so:
- Mini (INT8, or BF16 on B300) fits comfortably on 80–288 GB GPUs.
- Pro (W4A8 MoE) fits on H200 / B200 / B300 (and is selectable on 96 GB).

The parent imports lightweight helpers from ``policy.py``; keep heavy torch/engine
imports strictly inside functions here.
"""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

# The isolated Python 3.14 interpreter launches this file directly by path with
# PYTHONPATH scrubbed, so add the repository root before any repo imports and
# load sibling policy.py directly without executing h3_app/vidu_s3/__init__.py.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_policy():
    existing = sys.modules.get("h3_app.vidu_s3.policy") or sys.modules.get("vidu_s3_policy")
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location("vidu_s3_policy", Path(__file__).with_name("policy.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not locate sibling policy.py for Vidu S3 worker.")
    module = importlib.util.module_from_spec(spec)
    sys.modules["vidu_s3_policy"] = module
    spec.loader.exec_module(module)
    return module


policy = _load_policy()
from h3_requirements import (
    VIDU_S3_HF_REPO,
    VIDU_S3_TEXT_ENCODER_REPO,
    VIDU_S3_VIDEO_VAE_FILE,
    VIDU_S3_VIDEO_VAE_REPO,
    VIDU_S3_WAV2VEC_REPO,
)


def download(models_dir: str, task: str, variant: str = "mini", precision: str = "quantized") -> None:
    """Download only the checkpoints needed for ``task`` + ``variant`` into ``models_dir/vidu_s3``."""
    from huggingface_hub import hf_hub_download, snapshot_download

    task = policy.normalize_task(task)
    variant = policy.normalize_variant(variant)
    if precision not in policy.PRECISIONS:
        precision = policy.PRECISION_QUANTIZED
    models = Path(models_dir)
    repo_root = policy.repo_dir(models)
    repo_root.mkdir(parents=True, exist_ok=True)

    backbone_sub = "bf16" if precision == policy.PRECISION_BF16 else "quantized"
    patterns = [
        f"{task}-{variant}/backbone/{backbone_sub}/*",
        f"refiner/{task}/quantized/*",
        "lightvae/decoder.safetensors",
        "lightvae/config.json",
    ]
    if task == policy.TASK_AVATAR:
        patterns.extend(("audio_vae/config.json", "audio_vae/model.safetensors"))

    print(f"[vidu-s3] Downloading {VIDU_S3_HF_REPO} ({task}-{variant}, {backbone_sub})…", file=sys.stderr, flush=True)
    snapshot_download(
        VIDU_S3_HF_REPO,
        allow_patterns=patterns,
        local_dir=str(repo_root),
    )

    te_dir = policy.text_encoder_dir(models)
    if not ((te_dir / "config.json").is_file() and policy.has_safetensors_bundle(te_dir)):
        print(f"[vidu-s3] Downloading text encoder {VIDU_S3_TEXT_ENCODER_REPO}…", file=sys.stderr, flush=True)
        te_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            VIDU_S3_TEXT_ENCODER_REPO,
            allow_patterns=["*.json", "*.model", "model*.safetensors"],
            local_dir=str(te_dir),
        )

    vae_file = policy.video_vae_path(models)
    if not vae_file.is_file():
        print(f"[vidu-s3] Downloading Wan2.2 VAE ({VIDU_S3_VIDEO_VAE_REPO})…", file=sys.stderr, flush=True)
        vae_file.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            VIDU_S3_VIDEO_VAE_REPO,
            VIDU_S3_VIDEO_VAE_FILE,
            local_dir=str(vae_file.parent),
        )

    if task == policy.TASK_AVATAR:
        w2v_dir = policy.wav2vec_dir(models)
        if not ((w2v_dir / "config.json").is_file() and policy.has_safetensors_bundle(w2v_dir)):
            print(f"[vidu-s3] Downloading Wav2Vec2 ({VIDU_S3_WAV2VEC_REPO})…", file=sys.stderr, flush=True)
            w2v_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                VIDU_S3_WAV2VEC_REPO,
                allow_patterns=["config.json", "preprocessor_config.json", "model*.safetensors"],
                local_dir=str(w2v_dir),
            )

    if not policy.weights_ready(models, task, variant, precision):
        raise RuntimeError(
            f"Vidu S3 {task}-{variant} ({precision}) download completed, but required model files are still missing."
        )


def _clear_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _move_nested_tensors(obj: Any, device) -> Any:
    """Recursively move/clone nested tensors (preserving namedtuples, dataclasses, lists, dicts)."""
    import torch

    if obj is None or isinstance(obj, (int, float, str, bool)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device, copy=True)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_move_nested_tensors(v, device) for v in obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return type(obj)(**{f.name: _move_nested_tensors(getattr(obj, f.name), device) for f in dataclasses.fields(obj)})
    if isinstance(obj, tuple):
        return tuple(_move_nested_tensors(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_nested_tensors(v, device) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_nested_tensors(v, device) for k, v in obj.items()}
    return obj


def _snapshot_avatar_backbone(bb_model, *, variant: str, segment_index: int, start_time: float) -> dict[str, Any]:
    """Capture the exact rolling KV state of Mini (dense) or Pro (MoE) Avatar backbone to CPU."""
    is_pro = variant == policy.VARIANT_PRO
    payload: dict[str, Any] = {
        "version": 1,
        "variant": variant,
        "kind": "moe" if is_pro else "dense",
        "segment_index": int(segment_index),
        "start_time": float(start_time),
        "chunk_index": int(bb_model.chunk_index),
        "grid": tuple(bb_model.grid) if bb_model.grid is not None else None,
        "pending_i0_video_kv": _move_nested_tensors(getattr(bb_model, "pending_i0_video_kv", None), "cpu"),
        "generator_state": bb_model.generator.get_state().clone() if bb_model.generator is not None else None,
    }
    if is_pro:
        payload["history"] = _move_nested_tensors(bb_model.history, "cpu")
    else:
        payload["cache"] = _move_nested_tensors(bb_model.cache, "cpu")
    return payload


def _restore_avatar_backbone(bb_model, state: dict[str, Any], device, *, variant: str, seed_override: int | None = None) -> int:
    """Restore a saved Avatar backbone rolling KV snapshot onto ``device`` and return ``chunk_index``."""
    import torch

    if state.get("variant") != variant:
        raise ValueError(
            f"KV checkpoint was saved with Vidu S3 {state.get('variant')!r}, "
            f"which cannot be restored on {variant!r}."
        )
    bb_model.reset()
    bb_model.chunk_index = int(state["chunk_index"])
    bb_model.grid = tuple(state["grid"]) if state.get("grid") is not None else None
    bb_model.pending_i0_video_kv = _move_nested_tensors(state.get("pending_i0_video_kv"), device)
    gen = torch.Generator(device="cpu")
    if seed_override is not None:
        gen.manual_seed(int(seed_override))
    elif state.get("generator_state") is not None:
        gen.set_state(state["generator_state"].clone())
    else:
        gen.manual_seed(42)
    bb_model.generator = gen
    if variant == policy.VARIANT_PRO:
        bb_model.history = _move_nested_tensors(state["history"], device)
        bb_model.caption_cache = []
        bb_model.avatar_reference_inputs = None
        bb_model.avatar_reference_cache = []
    else:
        bb_model.cache = _move_nested_tensors(state["cache"], device)
    return int(state["chunk_index"])


def _init_single_gpu_wvae(vae, device) -> None:
    """Initialize upstream ``WVAEProcessor`` on a single GPU without invoking ``torch.distributed``."""
    vae.device = str(device)
    vae.parallel = False
    vae.model = vae._build_model(vae.dtype, device, False)


def _load_editing_video_frames(video: Path, resolution: str, frame_limit: int | None):
    from io import BytesIO
    from imageio_ffmpeg import get_ffmpeg_exe
    from PIL import Image
    import torch
    from engine.apps.media import editing_resolution

    ffmpeg = get_ffmpeg_exe()
    first_png = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(video), "-an", "-frames:v", "1",
        "-f", "image2pipe", "-c:v", "png", "pipe:1",
    ])
    with Image.open(BytesIO(first_png)) as image:
        source_width, source_height = image.size
    height, width = editing_resolution(resolution, source_width, source_height)
    command = [ffmpeg, "-v", "error", "-xerror", "-i", str(video), "-an", "-vf", "fps=24:round=up"]
    if frame_limit is not None:
        command.extend(["-frames:v", str(frame_limit)])
    command.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    frame_bytes = source_height * source_width * 3
    batches = []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        assert decoder.stdout is not None
        while data := decoder.stdout.read(8 * frame_bytes):
            if len(data) % frame_bytes:
                raise ValueError("Editing source did not produce complete frames at 24 fps.")
            frames = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, source_height, source_width, 3)
            frames = frames.permute(0, 3, 1, 2).float()
            frames = torch.nn.functional.interpolate(
                frames, size=(height, width), mode="bilinear", align_corners=False, antialias=True,
            )
            batches.append(frames.div_(127.5).sub_(1))
        if returncode := decoder.wait():
            raise subprocess.CalledProcessError(returncode, command)
    if not batches:
        raise ValueError("Editing source did not produce complete frames at 24 fps.")
    return torch.cat(batches).permute(1, 0, 2, 3).unsqueeze(0), height, width


def _source_has_audio(video: Path) -> bool:
    import av

    try:
        with av.open(str(video)) as container:
            return any(stream.type == "audio" for stream in container.streams)
    except Exception:
        return False


def _save_editing_output(
    frames_tensor,
    expected_frames: int,
    source_video: Path,
    output_path: Path,
    keep_audio: bool,
    *,
    audio_start: float = 0.0,
) -> dict:
    from imageio_ffmpeg import get_ffmpeg_exe
    from engine.apps.media import frames_from_video, save_video

    frames_tensor = frames_tensor[:expected_frames]
    video_frames = frames_from_video(frames_tensor.permute(1, 0, 2, 3).unsqueeze(0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = int(video_frames.shape[1]), int(video_frames.shape[2])

    if keep_audio and source_video.is_file() and _source_has_audio(source_video):
        with tempfile.TemporaryDirectory(prefix="vidu-s3-edit-", dir=output_path.parent) as tmp:
            silent = Path(tmp) / "video.mp4"
            save_video(video_frames, silent, fps=policy.FPS)
            audio_inputs = ["-ss", f"{max(0.0, float(audio_start)):.6f}", "-i", str(source_video)] if audio_start > 1e-4 else ["-i", str(source_video)]
            subprocess.run([
                get_ffmpeg_exe(), "-v", "error", "-y",
                "-i", str(silent), *audio_inputs,
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                "-movflags", "+faststart", str(output_path),
            ], check=True)
    else:
        save_video(video_frames, output_path, fps=policy.FPS)
    return {"output": str(output_path), "width": width, "height": height, "frames": expected_frames, "fps": policy.FPS}


def _save_avatar_output(
    frames_tensor,
    expected_frames: int,
    mux_audio_path: Path | None,
    driving_audio_tensor,
    output_path: Path,
) -> dict:
    from imageio_ffmpeg import get_ffmpeg_exe
    import soundfile as sf
    import torch
    from engine.apps.media import frames_from_video, save_video

    frames_tensor = frames_tensor[:expected_frames]
    video_frames = frames_from_video(frames_tensor.permute(1, 0, 2, 3).unsqueeze(0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = int(video_frames.shape[1]), int(video_frames.shape[2])

    with tempfile.TemporaryDirectory(prefix="vidu-s3-avatar-", dir=output_path.parent) as tmp:
        tmp_dir = Path(tmp)
        silent = tmp_dir / "video.mp4"
        save_video(video_frames, silent, fps=policy.FPS)
        if mux_audio_path is not None and mux_audio_path.is_file():
            # Optional full mix muxing (e.g. Song full track while lip-sync used isolated vocals).
            audio_input = str(mux_audio_path)
            ffmpeg_cmd = [
                get_ffmpeg_exe(), "-v", "error", "-y",
                "-i", str(silent), "-i", audio_input,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac",
                "-t", f"{expected_frames / policy.FPS:.6f}",
                "-movflags", "+faststart", str(output_path),
            ]
        else:
            audio = torch.cat((driving_audio_tensor.new_zeros(1, 2, 2000), driving_audio_tensor), dim=-1)
            audio = audio[..., :expected_frames * 2000]
            wav_path = tmp_dir / "audio.wav"
            sf.write(wav_path, audio[0].T.numpy(), 48000, subtype="PCM_16")
            ffmpeg_cmd = [
                get_ffmpeg_exe(), "-v", "error", "-y",
                "-i", str(silent), "-i", str(wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac",
                "-t", f"{expected_frames / policy.FPS:.6f}",
                "-movflags", "+faststart", str(output_path),
            ]
        subprocess.run(ffmpeg_cmd, check=True)
    return {"output": str(output_path), "width": width, "height": height, "frames": expected_frames, "fps": policy.FPS}


class Worker:
    """Single-GPU staged inference worker for Vidu S3 Editing and Avatar."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self._active_label: str | None = None

    @property
    def loaded(self) -> list[str]:
        return [self._active_label] if self._active_label else []

    def _emit(self, emit, message: str) -> None:
        if emit is not None:
            emit(message)

    def _encode_prompts(self, prompts: list[str], device, emit) -> list[tuple[Any, Any]]:
        from engine.text_encoder import T5GemmaTextEncoder

        self._emit(emit, "Stage 1/4 · Encoding prompts with T5Gemma-9B…")
        te = T5GemmaTextEncoder(
            str(policy.text_encoder_dir(self.models_dir)),
            device=str(device),
            dtype="bf16",
            pipeline_parallel=False,
            tensor_parallel=False,
        )
        try:
            hidden, mask = te.encode(prompts[0] if len(prompts) == 1 else prompts, return_attention_mask=True)
            hidden, mask = hidden.cpu(), mask.cpu()
            encoded = []
            for idx in range(len(prompts)):
                tokens = int(mask[idx].sum().item())
                encoded.append((hidden[idx:idx + 1, :tokens].clone(), mask[idx:idx + 1, :tokens].clone()))
            del hidden, mask
            return encoded
        finally:
            te.release()
            del te
            _clear_cuda()

    def _decode_draft_latents(self, windows: list[Any], device, emit, *, stage_label: str = "Stage 4/4") -> Any:
        import torch
        from engine.video_vae.wvae.wvae_processor import WVAEProcessor

        self._emit(emit, f"{stage_label} · Fast draft 1× decode with LightVAE (skipping 2× Refiner)…")
        vae_dec = WVAEProcessor(
            str(policy.video_vae_path(self.models_dir)),
            parallel=False,
            use_light_decoder=True,
            studentPath=str(policy.lightvae_path(self.models_dir)),
            pruning_rate=0.75,
            use_ema=True,
            decoder_only=True,
            dtype="bf16",
        )
        _init_single_gpu_wvae(vae_dec, device)
        decoded = []
        try:
            total_windows = len(windows)
            for idx, window in enumerate(windows):
                if idx == 0 or (idx + 1) % 4 == 0 or idx + 1 == total_windows:
                    self._emit(emit, f"{stage_label} · Draft decoding chunk {idx + 1}/{total_windows}…")
                frames = vae_dec.streaming_decode_chunk(window[0].to(device))
                decoded.append(frames.cpu())
            vae_dec.streaming_decode_finish()
        finally:
            vae_dec.release()
            del vae_dec
            _clear_cuda()
        return torch.cat(decoded)

    def _refine_editing_latents(self, low_res: list[Any], seed: int, rf_path: Path, device, emit, *, stage_label: str = "Stage 4/4") -> Any:
        import torch
        from engine.transformer import ViduS3EditingRefinerRequest, build_vidu_s3_model
        from engine.video_vae.wvae.wvae_processor import WVAEProcessor

        self._emit(emit, f"{stage_label} · Refining to 2× HD and decoding video…")
        vae_dec = WVAEProcessor(
            str(policy.video_vae_path(self.models_dir)),
            parallel=False,
            use_light_decoder=True,
            studentPath=str(policy.lightvae_path(self.models_dir)),
            pruning_rate=0.75,
            use_ema=True,
            decoder_only=False,
            dtype="bf16",
        )
        _init_single_gpu_wvae(vae_dec, device)
        rf_model = build_vidu_s3_model({
            "role": "refiner",
            "path": str(rf_path),
            "gemm_backend": policy.refiner_gemm_backend(policy.PRECISION_QUANTIZED),
            "device": device,
            "dtype": "bf16",
        }, task=policy.TASK_EDITING)
        decoded = []
        try:
            reference = None
            start = 0
            total_windows = len(low_res)
            for idx, window in enumerate(low_res):
                if idx == 0 or (idx + 1) % 4 == 0 or idx + 1 == total_windows:
                    self._emit(emit, f"{stage_label} · Refining & decoding chunk {idx + 1}/{total_windows}…")
                rf_req = ViduS3EditingRefinerRequest(window, reference, start, seed)
                refined = rf_model.infer(rf_req).video_latent
                frames = vae_dec.streaming_decode_chunk(refined[0])
                if idx + 1 < total_windows:
                    reference = vae_dec.encode_single_image(frames[-1:]).transpose(1, 2)
                decoded.append(frames.cpu())
                start += window.shape[2]
            vae_dec.streaming_decode_finish()
        finally:
            vae_dec.release()
            rf_model.release()
            del vae_dec, rf_model
            _clear_cuda()
        return torch.cat(decoded)

    def _refine_avatar_latents(
        self,
        low_res: list[Any],
        hr_reference: Any,
        audio_ref: Any,
        seed: int,
        rf_path: Path,
        device,
        emit,
        *,
        stage_label: str = "Stage 4/4",
    ) -> Any:
        import torch
        from engine.transformer import ViduS3AvatarRefinerRequest, build_vidu_s3_model
        from engine.video_vae.wvae.wvae_processor import WVAEProcessor

        self._emit(emit, f"{stage_label} · Refining Avatar frames to 2× HD and decoding…")
        vae_dec = WVAEProcessor(
            str(policy.video_vae_path(self.models_dir)),
            parallel=False,
            use_light_decoder=True,
            studentPath=str(policy.lightvae_path(self.models_dir)),
            pruning_rate=0.75,
            use_ema=True,
            decoder_only=False,
            dtype="bf16",
        )
        _init_single_gpu_wvae(vae_dec, device)
        rf_model = build_vidu_s3_model({
            "role": "refiner",
            "path": str(rf_path),
            "gemm_backend": policy.refiner_gemm_backend(policy.PRECISION_QUANTIZED),
            "device": device,
            "dtype": "bf16",
        }, task=policy.TASK_AVATAR)
        decoded = []
        try:
            windows = [torch.cat(low_res[:2], dim=2), *low_res[2:]]
            reference = hr_reference
            start = 0
            total_windows = len(windows)
            for idx, window in enumerate(windows):
                if idx == 0 or (idx + 1) % 4 == 0 or idx + 1 == total_windows:
                    self._emit(emit, f"{stage_label} · Refining & decoding chunk {idx + 1}/{total_windows}…")
                audio_start = 8 + idx * 25
                rf_req = ViduS3AvatarRefinerRequest(
                    video_latent=window,
                    audio_ref=audio_ref[..., audio_start:audio_start + 25],
                    reference_latent=reference,
                    latent_start=start,
                    seed=seed,
                )
                refined = rf_model.infer(rf_req).video_latent
                frames = vae_dec.streaming_decode_chunk(refined[0])
                if idx + 1 < total_windows:
                    reference = vae_dec.encode_single_image(frames[-1:]).transpose(1, 2)
                decoded.append(frames.cpu())
                start += window.shape[2]
            vae_dec.streaming_decode_finish()
        finally:
            vae_dec.release()
            rf_model.release()
            del vae_dec, rf_model
            _clear_cuda()
        return torch.cat(decoded)

    def run_editing(self, request: dict, *, emit=None) -> dict:
        import torch
        from engine.apps.checkpoint_manifest import read_export_manifest
        from engine.apps.media import load_editing_reference
        from engine.transformer import (
            ViduS3EditingBackboneRequest,
            build_vidu_s3_model,
        )
        from engine.video_vae.wvae.wvae_processor import WVAEProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("Vidu S3-Editing requires an available CUDA GPU.")
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)

        variant = policy.normalize_variant(request.get("variant"))
        precision = request.get("precision") or policy.PRECISION_QUANTIZED
        resolution = policy.normalize_resolution(request.get("resolution"))
        seed = int(request.get("seed", 42))
        video_path = Path(str(request["video_path"]))
        output_path = Path(str(request["output_path"]))
        fallback_refs = [str(Path(p)) for p in (request.get("reference_images") or []) if p][:policy.MAX_EDITING_REFERENCES]
        duration = float(request["duration"]) if request.get("duration") is not None else None
        keep_audio = bool(request.get("keep_audio", True))
        draft = bool(request.get("draft", False))
        draft_latent_raw = request.get("draft_latent_path")
        draft_latent_path = Path(str(draft_latent_raw)) if draft_latent_raw else None
        patch_latent_raw = request.get("patch_draft_latent_path")
        patch_latent_path = Path(str(patch_latent_raw)) if patch_latent_raw else None
        patch_seg_raw = request.get("patch_segment_index")
        patch_seg_idx = int(patch_seg_raw) if patch_seg_raw is not None else None

        raw_timeline = request.get("edit_timeline")
        if raw_timeline:
            edit_timeline = policy.normalize_editing_timeline(raw_timeline, duration, fallback_references=fallback_refs)
        else:
            prompt = str(request.get("prompt") or "").strip()
            edit_timeline = policy.normalize_editing_timeline(prompt, duration, fallback_references=fallback_refs)
        if patch_seg_idx is not None and not 0 <= patch_seg_idx < len(edit_timeline):
            raise ValueError(f"Patch segment index {patch_seg_idx} is out of range for {len(edit_timeline)} segment(s).")

        bb_path = policy.backbone_dir(self.models_dir, policy.TASK_EDITING, variant, precision)
        rf_path = policy.refiner_dir(self.models_dir, policy.TASK_EDITING)
        read_export_manifest(bb_path, policy.TASK_EDITING, variant)
        if not draft:
            read_export_manifest(rf_path, policy.TASK_EDITING, "refiner")

        self._active_label = f"vidu_s3_editing_{variant}"
        try:
            with torch.inference_mode():
                existing_low_res: list[torch.Tensor] | None = None
                if patch_latent_path is not None and patch_seg_idx is not None:
                    if not patch_latent_path.is_file():
                        raise FileNotFoundError(f"Cached draft latent not found for partial patch: {patch_latent_path}")
                    prev_bundle = torch.load(patch_latent_path, map_location="cpu", weights_only=False)
                    if prev_bundle.get("task") != policy.TASK_EDITING:
                        raise ValueError("Cached latent bundle is not a Vidu S3-Editing draft.")
                    existing_low_res = list(prev_bundle["low_res"])

                # Stage 1: Prompt encoding (only target segment when patching in place)
                unique_prompts: list[str] = []
                prompt_to_idx: dict[str, int] = {}
                seg_prompt_indices: list[int] = []
                for idx_s, seg in enumerate(edit_timeline):
                    if patch_seg_idx is not None and idx_s != patch_seg_idx:
                        seg_prompt_indices.append(-1)
                        continue
                    text = seg["prompt"]
                    if text not in prompt_to_idx:
                        prompt_to_idx[text] = len(unique_prompts)
                        unique_prompts.append(text)
                    seg_prompt_indices.append(prompt_to_idx[text])
                encoded_prompts = self._encode_prompts(unique_prompts, device, emit)

                # Stage 2: Load video + unique per-segment references and encode via Wan2.2 VAE
                self._emit(emit, "Stage 2/4 · Encoding source video and segment references…")
                frame_limit = max(1, round(duration * policy.FPS)) if duration is not None else None
                pixels, height, width = _load_editing_video_frames(video_path, resolution, frame_limit)
                expected_frames = int(pixels.shape[2])
                inference_frames = max(9, expected_frames)
                inference_frames += (1 - inference_frames) % 4
                if padding := inference_frames - expected_frames:
                    last_frame = pixels[:, :, -1:].expand(-1, -1, padding, -1, -1)
                    pixels = torch.cat((pixels, last_frame), dim=2)

                unique_ref_paths: list[str] = []
                for idx_s, seg in enumerate(edit_timeline):
                    if patch_seg_idx is not None and idx_s != patch_seg_idx:
                        continue
                    for ref in seg.get("references") or ():
                        if ref and ref not in unique_ref_paths:
                            unique_ref_paths.append(ref)
                ref_pixels_by_path = {p: load_editing_reference(Path(p), resolution) for p in unique_ref_paths}

                vae = WVAEProcessor(str(policy.video_vae_path(self.models_dir)), encoder_only=True, parallel=False, dtype="bf16")
                _init_single_gpu_wvae(vae, device)
                try:
                    source_latent = vae.encode_only(pixels).transpose(1, 2).cpu()
                    ref_latents_by_path = {
                        p: vae.encode_single_image(rp.to(device)).transpose(1, 2).cpu()
                        for p, rp in ref_pixels_by_path.items()
                    }
                finally:
                    vae.release()
                    del vae, pixels, ref_pixels_by_path
                    _clear_cuda()

                seg_ref_latents = [
                    tuple(ref_latents_by_path[p] for p in (seg.get("references") or ()) if p in ref_latents_by_path)
                    for seg in edit_timeline
                ]

                # Stage 3: Backbone (full clip OR patch only chunks belonging to patch_seg_idx)
                seg_count = len(edit_timeline)
                chunks = int(source_latent.shape[2])
                if existing_low_res is not None and len(existing_low_res) != chunks:
                    raise ValueError(
                        f"Cached draft has {len(existing_low_res)} chunks, but current clip has {chunks} chunks. "
                        "Keep the same resolution and clip range when patching a single segment."
                    )
                if patch_seg_idx is not None and existing_low_res is not None:
                    self._emit(emit, f"Stage 3/4 · Regenerating ONLY segment {patch_seg_idx + 1}/{seg_count} (keeping other chunks cached)…")
                else:
                    self._emit(
                        emit,
                        f"Stage 3/4 · Running Vidu S3-Editing ({variant.title()}) backbone"
                        + (f" ({seg_count} timed segments)…" if seg_count > 1 else "…"),
                    )
                bb_model = build_vidu_s3_model({
                    "role": "backbone",
                    "variant": variant,
                    "path": str(bb_path),
                    "device": device,
                    "dtype": "bf16",
                    "gemm_backend": policy.backbone_gemm_backend(variant, precision),
                }, task=policy.TASK_EDITING)
                low_res: list[torch.Tensor] = list(existing_low_res) if existing_low_res is not None else []
                try:
                    active_seg_idx: int | None = None
                    for idx in range(chunks):
                        seg_idx = policy.resolve_editing_segment_index(edit_timeline, idx)
                        if patch_seg_idx is not None and existing_low_res is not None and seg_idx != patch_seg_idx:
                            continue
                        chunk_source = source_latent[:, :, idx:idx + 1]
                        switching = active_seg_idx is None or seg_idx != active_seg_idx
                        if switching:
                            active_seg_idx = seg_idx
                            prompt_hidden, prompt_mask = encoded_prompts[seg_prompt_indices[seg_idx]]
                            refs = seg_ref_latents[seg_idx] or (chunk_source,)
                            req = ViduS3EditingBackboneRequest(
                                source_latent=chunk_source,
                                prompt=prompt_hidden,
                                prompt_mask=prompt_mask,
                                reference_latents=refs,
                                seed=seed,
                                video_latent_size=(height // 16, width // 16),
                                mode="prefill",
                            )
                        else:
                            req = ViduS3EditingBackboneRequest(
                                source_latent=chunk_source,
                                seed=seed,
                                video_latent_size=(height // 16, width // 16),
                                mode="decode",
                            )
                        if idx == 0 or switching or (idx + 1) % 4 == 0 or idx + 1 == chunks:
                            seg_note = f" (segment {seg_idx + 1}/{seg_count})" if seg_count > 1 else ""
                            self._emit(emit, f"Stage 3/4 · Editing backbone chunk {idx + 1}/{chunks}{seg_note}…")
                        out = bb_model.infer(req)
                        if existing_low_res is not None and patch_seg_idx is not None:
                            low_res[idx] = out.video_latent.cpu()
                        else:
                            low_res.append(out.video_latent.cpu())
                finally:
                    bb_model.release()
                    del bb_model
                    _clear_cuda()

                # Stage 4: Either fast 1x Draft decode (+ save latent bundle) or full 2x Refiner decode
                saved_latent: str | None = None
                if draft:
                    if draft_latent_path is not None:
                        draft_latent_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "version": 1,
                                "task": policy.TASK_EDITING,
                                "low_res": [t.cpu() for t in low_res],
                                "expected_frames": expected_frames,
                                "seed": seed,
                                "width": width,
                                "height": height,
                                "variant": variant,
                                "resolution": resolution,
                            },
                            draft_latent_path,
                        )
                        saved_latent = str(draft_latent_path)
                    all_frames = self._decode_draft_latents(low_res, device, emit)
                    self._emit(emit, "Encoding fast 1× Draft H.264 MP4…")
                else:
                    all_frames = self._refine_editing_latents(low_res, seed, rf_path, device, emit)
                    self._emit(emit, "Encoding final 2× HD H.264 MP4…")
                result = _save_editing_output(all_frames, expected_frames, video_path, output_path, keep_audio)
                result["draft"] = draft
                if saved_latent:
                    result["draft_latent"] = saved_latent
                return result
        finally:
            self._active_label = None
            _clear_cuda()

    def refine_editing(self, request: dict, *, emit=None) -> dict:
        import torch
        from engine.apps.checkpoint_manifest import read_export_manifest

        if not torch.cuda.is_available():
            raise RuntimeError("Vidu S3-Editing Refine requires an available CUDA GPU.")
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)

        latent_path = Path(str(request["draft_latent_path"]))
        if not latent_path.is_file():
            raise FileNotFoundError(f"Saved draft latent was not found: {latent_path}")
        video_path = Path(str(request["video_path"]))
        output_path = Path(str(request["output_path"]))
        keep_audio = bool(request.get("keep_audio", True))
        audio_start = float(request.get("audio_start") or 0.0)

        rf_path = policy.refiner_dir(self.models_dir, policy.TASK_EDITING)
        read_export_manifest(rf_path, policy.TASK_EDITING, "refiner")

        self._active_label = "vidu_s3_editing_refiner"
        try:
            with torch.inference_mode():
                self._emit(emit, "Loading cached draft latents (skipping Backbone)…")
                bundle = torch.load(latent_path, map_location="cpu", weights_only=False)
                if bundle.get("task") != policy.TASK_EDITING:
                    raise ValueError("Cached latent bundle is not a Vidu S3-Editing draft.")
                low_res = bundle["low_res"]
                expected_frames = int(bundle["expected_frames"])
                seed = int(request.get("seed") if request.get("seed") is not None else bundle.get("seed", 42))
                all_frames = self._refine_editing_latents(low_res, seed, rf_path, device, emit, stage_label="Refine 2× HD")
                self._emit(emit, "Encoding refined 2× HD H.264 MP4…")
                result = _save_editing_output(
                    all_frames, expected_frames, video_path, output_path, keep_audio, audio_start=audio_start,
                )
                result["draft"] = False
                result["refined_from"] = str(latent_path)
                return result
        finally:
            self._active_label = None
            _clear_cuda()

    def run_avatar(self, request: dict, *, emit=None) -> dict:
        from dataclasses import replace
        import torch
        from engine.apps.checkpoint_manifest import read_export_manifest
        from engine.apps import media as engine_media
        from engine.apps.media import (
            frames_for_duration,
            load_audio,
            load_avatar_reference,
            load_image,
            resolve_resolution,
        )
        from engine.audio_vae import DacAudioVAE
        from engine.transformer import (
            ViduS3AvatarBackboneRequest,
            ViduS3AvatarRefinerRequest,
            build_vidu_s3_model,
        )
        from engine.video_vae.wvae.wvae_processor import WVAEProcessor
        from engine.wav2vec import Wav2Vec2Encoder

        if not torch.cuda.is_available():
            raise RuntimeError("Vidu S3-Avatar requires an available CUDA GPU.")
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)

        variant = policy.normalize_variant(request.get("variant"))
        precision = request.get("precision") or policy.PRECISION_QUANTIZED
        resolution = policy.normalize_resolution(request.get("resolution"))
        seed = int(request.get("seed", 42))
        duration = policy.normalize_avatar_duration(request.get("duration"))
        image_path = Path(str(request["image_path"]))
        audio_path = Path(str(request["audio_path"]))
        mux_audio_raw = request.get("mux_audio_path")
        mux_audio_path = Path(str(mux_audio_raw)) if mux_audio_raw else None
        output_path = Path(str(request["output_path"]))
        draft = bool(request.get("draft", False))
        draft_latent_raw = request.get("draft_latent_path")
        draft_latent_path = Path(str(draft_latent_raw)) if draft_latent_raw else None
        save_checkpoints = bool(request.get("save_checkpoints", False))
        kv_dir_raw = request.get("kv_checkpoint_dir")
        kv_dir = Path(str(kv_dir_raw)) if (save_checkpoints and kv_dir_raw) else None
        resume_kv_raw = request.get("resume_kv_path")
        resume_kv_path = Path(str(resume_kv_raw)) if resume_kv_raw else None
        resume_draft_raw = request.get("resume_draft_latent_path")
        resume_draft_path = Path(str(resume_draft_raw)) if resume_draft_raw else None
        resume_from_kv_dir_raw = request.get("resume_from_kv_dir")
        resume_from_kv_dir = Path(str(resume_from_kv_dir_raw)) if resume_from_kv_dir_raw else None

        timeline = policy.normalize_prompt_timeline(request.get("prompt_timeline") or request.get("prompt") or "", duration)
        ref_timeline = policy.normalize_reference_timeline(request.get("reference_timeline"), duration)

        bb_path = policy.backbone_dir(self.models_dir, policy.TASK_AVATAR, variant, precision)
        rf_path = policy.refiner_dir(self.models_dir, policy.TASK_AVATAR)
        read_export_manifest(bb_path, policy.TASK_AVATAR, variant)
        if not draft:
            read_export_manifest(rf_path, policy.TASK_AVATAR, "refiner")

        self._active_label = f"vidu_s3_avatar_{variant}"
        try:
            with torch.inference_mode():
                # Stage 1: Prompt timeline encoding
                prompts = [seg["prompt"] for seg in timeline]
                encoded_prompts = self._encode_prompts(prompts, device, emit)
                captions = [
                    {
                        "start": float(seg["time_range"][0]),
                        "end": float(seg["time_range"][1]),
                        "hidden": encoded_prompts[idx][0],
                        "mask": encoded_prompts[idx][1],
                    }
                    for idx, seg in enumerate(timeline)
                ]

                # Stage 2: Audio feature extraction + Portrait/Reference VAE encoding
                self._emit(emit, "Stage 2/4 · Encoding portrait, references, and driving audio…")
                height, width = resolve_resolution(resolution, image_path)
                pixels = load_image(image_path, height, width)
                hr_image = load_image(image_path, 2 * height, 2 * width)
                ref_paths = list(dict.fromkeys(p for ev in ref_timeline for p in ev["images"]))
                ref_pixels = {p: load_avatar_reference(Path(p), resolution) for p in ref_paths}

                audio = load_audio(audio_path)
                samples = round(48000 * duration)
                if audio.shape[-1] < samples:
                    # Pad trailing silence cleanly if user picked a duration slightly longer than audio.
                    pad = samples - audio.shape[-1]
                    audio = torch.cat((audio, audio.new_zeros(*audio.shape[:-1], pad)), dim=-1)
                else:
                    audio = audio[..., :samples]

                dac = DacAudioVAE.from_config({
                    "path": str(policy.audio_vae_dir(self.models_dir)),
                    "device": "cpu",
                    "dtype": "fp32",
                })
                speech = Wav2Vec2Encoder(str(policy.wav2vec_dir(self.models_dir)), device="cpu", dtype="bf16")
                try:
                    build_avatar_audio = getattr(engine_media, "_build_avatar_audio")
                    features = build_avatar_audio(audio, duration, dac, speech, torch.device("cpu"))
                finally:
                    dac.release()
                    speech.release()
                    del dac, speech
                audio_ref, speech_cond = features[:, :64], features[:, 64:]
                expected_frames = frames_for_duration(duration)

                vae = WVAEProcessor(str(policy.video_vae_path(self.models_dir)), encoder_only=True, parallel=False, dtype="bf16")
                _init_single_gpu_wvae(vae, device)
                try:
                    source_latent = vae.encode_single_image(pixels.to(device)).transpose(1, 2).cpu()
                    hr_reference = vae.encode_single_image(hr_image.to(device)).transpose(1, 2).cpu()
                    ref_latents = {
                        p: vae.encode_single_image(rp.to(device)).transpose(1, 2).cpu()
                        for p, rp in ref_pixels.items()
                    }
                finally:
                    vae.release()
                    del vae, pixels, hr_image, ref_pixels
                    _clear_cuda()

                # Stage 3: Backbone (full pass OR seamless KV-cache resume from a saved beat checkpoint)
                chunks = 1 + round(duration * 2)
                resume_chunk = 0
                prefix_low_res: list[torch.Tensor] = []
                resume_state: dict[str, Any] | None = None
                saved_checkpoints: list[dict[str, Any]] = []
                if resume_kv_path is not None and resume_draft_path is not None:
                    if not resume_kv_path.is_file() or not resume_draft_path.is_file():
                        raise FileNotFoundError("Saved Avatar KV checkpoint or draft latent file was not found.")
                    resume_state = torch.load(resume_kv_path, map_location="cpu", weights_only=False)
                    resume_bundle = torch.load(resume_draft_path, map_location="cpu", weights_only=False)
                    resume_chunk = int(resume_state["chunk_index"])
                    if resume_chunk <= 0 or resume_chunk >= chunks:
                        raise ValueError(f"Checkpoint chunk {resume_chunk} is outside clip chunks (0..{chunks - 1}).")
                    prefix_low_res = list(resume_bundle["low_res"][:resume_chunk])
                    self._emit(
                        emit,
                        f"Stage 3/4 · Resuming Vidu S3-Avatar ({variant.title()}) seamlessly from chunk {resume_chunk}/{chunks}…",
                    )
                else:
                    self._emit(emit, f"Stage 3/4 · Running Vidu S3-Avatar ({variant.title()}) backbone…")

                if kv_dir is not None:
                    kv_dir.mkdir(parents=True, exist_ok=True)
                    if resume_from_kv_dir is not None and resume_from_kv_dir.is_dir() and resume_chunk > 0:
                        for prior in sorted(resume_from_kv_dir.glob("seg_*.kv.pt")):
                            meta_chunk_seg = int(prior.stem.split("_")[1].split(".")[0])
                            dest = kv_dir / prior.name
                            if dest.resolve() != prior.resolve():
                                shutil.copy2(prior, dest)
                            if resume_state and meta_chunk_seg <= int(resume_state.get("segment_index", 0)):
                                saved_checkpoints.append({
                                    "segment_index": meta_chunk_seg,
                                    "path": str(dest),
                                })

                bb_model = build_vidu_s3_model({
                    "role": "backbone",
                    "variant": variant,
                    "path": str(bb_path),
                    "device": device,
                    "dtype": "bf16",
                    "gemm_backend": policy.backbone_gemm_backend(variant, precision),
                }, task=policy.TASK_AVATAR)
                low_res: list[torch.Tensor] = list(prefix_low_res)
                try:
                    caption_idx = 0
                    prev_caption: int | None = None
                    ref_iter = iter(ref_timeline)
                    next_ref = next(ref_iter, None)
                    active_refs: tuple[Any, ...] = ()

                    if resume_state is not None:
                        _restore_avatar_backbone(bb_model, resume_state, device, variant=variant, seed_override=seed)
                        resume_time = max(0, resume_chunk - 1) * 0.5
                        while caption_idx + 1 < len(captions) and captions[caption_idx + 1]["start"] <= resume_time:
                            caption_idx += 1
                        while next_ref is not None and next_ref["start"] <= resume_time:
                            active_refs = tuple(ref_latents[p] for p in next_ref["images"])
                            next_ref = next(ref_iter, None)
                        req = ViduS3AvatarBackboneRequest(
                            prompt=captions[caption_idx]["hidden"],
                            prompt_mask=captions[caption_idx]["mask"],
                            audio_ref=audio_ref,
                            speech_cond=speech_cond,
                            resolution=(height, width),
                            duration=duration,
                            seed=seed,
                            references=active_refs,
                            mode="decode",
                            cache_references=True,
                        )
                    else:
                        caption = captions[0]
                        req = ViduS3AvatarBackboneRequest(
                            prompt=caption["hidden"],
                            prompt_mask=caption["mask"],
                            audio_ref=audio_ref,
                            speech_cond=speech_cond,
                            resolution=(height, width),
                            duration=duration,
                            seed=seed,
                            cond_video_latent=source_latent,
                            mode="prefill",
                            cache_references=True,
                        )

                    for idx in range(resume_chunk, chunks):
                        prompt_time = max(0, idx - 1) * 0.5
                        while caption_idx + 1 < len(captions) and captions[caption_idx + 1]["start"] <= prompt_time:
                            caption_idx += 1
                        # Save opt-in KV checkpoint right before the first chunk of each beat >= 1
                        if (
                            kv_dir is not None
                            and idx > 0
                            and caption_idx > 0
                            and caption_idx != prev_caption
                            and not (resume_state is not None and idx == resume_chunk)
                        ):
                            ckpt_file = kv_dir / f"seg_{caption_idx}.kv.pt"
                            torch.save(
                                _snapshot_avatar_backbone(
                                    bb_model, variant=variant, segment_index=caption_idx, start_time=prompt_time,
                                ),
                                ckpt_file,
                            )
                            saved_checkpoints.append({
                                "segment_index": caption_idx,
                                "chunk_index": idx,
                                "start": round(prompt_time, 3),
                                "path": str(ckpt_file),
                            })
                        caption = captions[caption_idx]
                        if caption_idx == prev_caption:
                            req = replace(req, prompt=None, prompt_mask=None)
                        else:
                            req = replace(req, prompt=caption["hidden"], prompt_mask=caption["mask"])
                            prev_caption = caption_idx
                        ref_change = None
                        while next_ref is not None and next_ref["start"] <= prompt_time:
                            ref_change = next_ref
                            next_ref = next(ref_iter, None)
                        if ref_change is not None:
                            req = replace(req, references=tuple(ref_latents[p] for p in ref_change["images"]))
                        if idx == resume_chunk or (idx + 1) % 4 == 0 or idx + 1 == chunks:
                            self._emit(emit, f"Stage 3/4 · Avatar backbone chunk {idx + 1}/{chunks} ({prompt_time:.1f}s)…")
                        out = bb_model.infer(req)
                        low_res.append(out.video_latent.cpu())
                        req = replace(req, mode="decode")
                finally:
                    bb_model.release()
                    del bb_model
                    _clear_cuda()

                # Stage 4: Fast 1x Draft decode (+ save latent bundle) or full 2x Refiner decode
                saved_latent: str | None = None
                if (draft or save_checkpoints) and draft_latent_path is not None:
                    draft_latent_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "version": 1,
                            "task": policy.TASK_AVATAR,
                            "low_res": [t.cpu() for t in low_res],
                            "hr_reference": hr_reference.cpu(),
                            "audio_ref": audio_ref.cpu(),
                            "driving_audio": audio.cpu(),
                            "mux_audio_path": str(mux_audio_path) if mux_audio_path else None,
                            "expected_frames": expected_frames,
                            "duration": duration,
                            "seed": seed,
                            "width": width,
                            "height": height,
                            "variant": variant,
                            "resolution": resolution,
                        },
                        draft_latent_path,
                    )
                    saved_latent = str(draft_latent_path)
                if draft:
                    windows = [torch.cat(low_res[:2], dim=2), *low_res[2:]]
                    all_frames = self._decode_draft_latents(windows, device, emit)
                    self._emit(emit, "Muxing fast 1× Draft Avatar H.264 MP4 + audio…")
                else:
                    all_frames = self._refine_avatar_latents(low_res, hr_reference, audio_ref, seed, rf_path, device, emit)
                    self._emit(emit, "Muxing final 2× HD Avatar H.264 MP4 + audio…")
                result = _save_avatar_output(all_frames, expected_frames, mux_audio_path, audio, output_path)
                result["draft"] = draft
                if saved_latent:
                    result["draft_latent"] = saved_latent
                if kv_dir is not None and saved_checkpoints:
                    result["kv_dir"] = str(kv_dir)
                    result["kv_checkpoints"] = saved_checkpoints
                return result
        finally:
            self._active_label = None
            _clear_cuda()

    def refine_avatar(self, request: dict, *, emit=None) -> dict:
        import torch
        from engine.apps.checkpoint_manifest import read_export_manifest

        if not torch.cuda.is_available():
            raise RuntimeError("Vidu S3-Avatar Refine requires an available CUDA GPU.")
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)

        latent_path = Path(str(request["draft_latent_path"]))
        if not latent_path.is_file():
            raise FileNotFoundError(f"Saved Avatar draft latent was not found: {latent_path}")
        output_path = Path(str(request["output_path"]))
        rf_path = policy.refiner_dir(self.models_dir, policy.TASK_AVATAR)
        read_export_manifest(rf_path, policy.TASK_AVATAR, "refiner")

        self._active_label = "vidu_s3_avatar_refiner"
        try:
            with torch.inference_mode():
                self._emit(emit, "Loading cached Avatar draft latents (skipping Backbone)…")
                bundle = torch.load(latent_path, map_location="cpu", weights_only=False)
                if bundle.get("task") != policy.TASK_AVATAR:
                    raise ValueError("Cached latent bundle is not a Vidu S3-Avatar draft.")
                low_res = bundle["low_res"]
                hr_reference = bundle["hr_reference"]
                audio_ref = bundle["audio_ref"]
                driving_audio = bundle["driving_audio"]
                mux_raw = request.get("mux_audio_path") or bundle.get("mux_audio_path")
                mux_audio_path = Path(str(mux_raw)) if mux_raw else None
                expected_frames = int(bundle["expected_frames"])
                seed = int(request.get("seed") if request.get("seed") is not None else bundle.get("seed", 42))
                all_frames = self._refine_avatar_latents(
                    low_res, hr_reference, audio_ref, seed, rf_path, device, emit, stage_label="Refine 2× HD",
                )
                self._emit(emit, "Muxing refined 2× HD Avatar H.264 MP4 + audio…")
                result = _save_avatar_output(all_frames, expected_frames, mux_audio_path, driving_audio, output_path)
                result["draft"] = False
                result["refined_from"] = str(latent_path)
                return result
        finally:
            self._active_label = None
            _clear_cuda()

    def handle(self, request: dict, *, emit=None) -> dict:
        op = request.get("op")
        if op == "editing":
            return self.run_editing(request, emit=emit)
        if op == "refine_editing":
            return self.refine_editing(request, emit=emit)
        if op == "avatar":
            return self.run_avatar(request, emit=emit)
        if op == "refine_avatar":
            return self.refine_avatar(request, emit=emit)
        if op == "ping":
            return {"loaded": self.loaded}
        raise ValueError(f"Unknown Vidu S3 worker request: {op!r}")


def serve(models_dir: str, requests=None, replies=None) -> None:
    from h3_app.workers.protocol import serve_worker

    serve_worker(Worker, models_dir, requests, replies)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        if len(sys.argv) < 4:
            raise SystemExit("Usage: worker.py download <models_dir> <task> [variant] [precision]")
        download(
            sys.argv[2],
            sys.argv[3],
            sys.argv[4] if len(sys.argv) > 4 else policy.DEFAULT_VARIANT,
            sys.argv[5] if len(sys.argv) > 5 else policy.PRECISION_QUANTIZED,
        )
    elif cmd == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {cmd!r}")
