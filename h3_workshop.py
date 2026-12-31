"""Prism Workshop: full Prism Studio UI/UX plus Models manager on CPU without ComfyUI or a GPU."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from threading import RLock
from functools import partial

from h3_models import (
    DEFAULT_LTX25_MODEL,
    DEFAULT_MUSIC3_MODEL,
    DEFAULT_QWEN_IMAGE21_MODEL,
    DEFAULT_QWEN_IMAGE21_TEXT_ENCODER,
    DEFAULT_YUE2_MODEL,
    LTX25_ICLORA_MODEL_KEYS,
    LTX25_MODEL_CHOICES,
    LTX25_SHARED_MODEL_KEYS,
    MODEL_SPECS,
    MUSIC3_MODEL_CHOICES,
    MUSIC3_SHARED_MODEL_KEYS,
    PRELOAD_MODEL_KEYS,
    QWEN_IMAGE21_MODEL_CHOICES,
    QWEN_IMAGE21_TEXT_ENCODER_CHOICES,
    RECAVSR_MODEL_KEYS,
    DEFAULT_FIBO2_PRECISION,
    DEFAULT_IDEOGRAM46_MODEL,
    DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    DEFAULT_MOSS_IMAGE_MODEL,
    FIBO2_MODEL_CHOICES,
    FIBO2_TEXT_ENCODERS,
    IDEOGRAM46_MODEL_CHOICES,
    IDEOGRAM46_TEXT_ENCODER_CHOICES,
    DEFAULT_MOSS_IMAGE_TEXT_ENCODER,
    DEFAULT_MOSS_IMAGE_VAE,
    MOSS_IMAGE_MODEL_CHOICES,
    MOSS_IMAGE_TEXT_ENCODER_CHOICES,
    MOSS_IMAGE_TURBO_MODES,
    MOSS_IMAGE_VAE_CHOICES,
    YUE2_MODEL_CHOICES,
    build_model_config,
    model_file_size,
    model_size_matches_manifest,
    model_manifest_key,
    model_manifest_lock,
    read_json,
    sync_models,
    write_json_atomic,
)
from h3_model_catalog import (
    MING_IMAGE_LAYER_MODEL_KEYS,
    MING_IMAGE_MODEL_KEYS,
    NEMOTRON_IMAGE_MODEL_KEYS,
    SOUNDSTAGE_DEPTH_MODEL_KEYS,
    SOUNDSTAGE_DEPTH_FOCAL_KEY,
)


AUDIO_TOOLS_FAMILY = "Qwen VoiceDesign / Stable Audio"


@dataclass(frozen=True)
class SnapshotSpec:
    """A whole Hugging Face repository that its runtime downloads on first use."""

    family: str
    repo_id: str
    description: str
    # Each callable takes the models root, so the manager and runtime share one layout.
    path: Callable[[Path], Path]
    ready: Callable[[Path], bool]
    download: Callable[[Path], None]


def _audio_tools_path(model: str, root: Path) -> Path:
    from h3_app import audio_tools

    if model == "voice_design":
        return audio_tools.voice_design_cache(root)
    return audio_tools.stable_audio_dir(root)


def _audio_tools_ready(model: str, root: Path) -> bool:
    from h3_app import audio_tools

    return audio_tools.weights_ready(model, root)


def _audio_tools_download(model: str, root: Path) -> None:
    from h3_app import audio_tools

    # Stable Audio is gated; huggingface_hub reads HF_TOKEN from the Modal Secret.
    audio_tools.download(model, str(root))


def _drama3_settings(root: Path, checkpoint: str = "fp8"):
    from h3_app.drama3.serving.server import ServerSettings

    # Match the GPU endpoint's H3_DRAMA3_SGLANG_MODELS and H3_DRAMA3_SGLANG_DATA.
    return ServerSettings(venv=Path(), data_dir=root.parent / "drama3-serving",
                          model_root=root / "drama3_serving", checkpoint=checkpoint)


def _drama3_path(checkpoint: str, root: Path) -> Path:
    return _drama3_settings(root, checkpoint).model_dir


def _drama3_ready(checkpoint: str, root: Path) -> bool:
    return (_drama3_path(checkpoint, root) / ".h3-complete").is_file()


def _drama3_download(checkpoint: str, root: Path) -> None:
    from h3_app.drama3.serving.server import ensure_model

    ensure_model(_drama3_settings(root, checkpoint), token=os.environ.get("HF_TOKEN"),
                 log=lambda message: print(f"[workshop] {message}", flush=True))


def _drama3_spec(checkpoint: str, description: str) -> SnapshotSpec:
    from h3_app.drama3.serving.server import CHECKPOINTS

    pin = CHECKPOINTS[checkpoint]
    return SnapshotSpec(
        "Drama 3", pin.repo, f"{description} (~{pin.download_gb:.0f} GB)",
        partial(_drama3_path, checkpoint), partial(_drama3_ready, checkpoint),
        partial(_drama3_download, checkpoint),
    )


def _haru_path(checkpoint: str, root: Path) -> Path:
    from h3_app.podcast import haru_serving

    _, folder, _ = haru_serving.HARU_CHECKPOINTS[checkpoint]
    return root / "haru_serving" / folder


def _haru_ready(checkpoint: str, root: Path) -> bool:
    from h3_app.podcast import haru_serving

    return (_haru_path(checkpoint, root) / haru_serving.HARU_COMPLETE_MARKER).is_file()


def _haru_download(checkpoint: str, root: Path) -> None:
    from h3_app.podcast import haru_serving

    haru_serving.ensure_haru_checkpoint_local(
        checkpoint,
        root,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _haru_spec(checkpoint: str, description: str) -> SnapshotSpec:
    from h3_app.podcast import haru_serving

    repo_id, _folder, gb = haru_serving.HARU_CHECKPOINTS[checkpoint]
    return SnapshotSpec(
        "Podcast (Haru)",
        repo_id,
        f"{description} (~{gb:.0f} GB)",
        partial(_haru_path, checkpoint),
        partial(_haru_ready, checkpoint),
        partial(_haru_download, checkpoint),
    )


def _vidu_s3_path(task: str, variant: str, root: Path) -> Path:
    from h3_app import vidu_s3

    return vidu_s3.backbone_dir(root, task, variant)


def _vidu_s3_ready(task: str, variant: str, root: Path) -> bool:
    from h3_app import vidu_s3

    return vidu_s3.weights_ready(root, task, variant)


def _vidu_s3_download(task: str, variant: str, root: Path) -> None:
    from h3_app import vidu_s3

    vidu_s3.ensure_vidu_s3_models_local(
        root,
        task,
        variant,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _vidu_s3_spec(task: str, variant: str, description: str) -> SnapshotSpec:
    from h3_app import vidu_s3

    gb = vidu_s3.CHECKPOINT_SIZES_GB[(task, variant)]
    return SnapshotSpec(
        "Vidu S3",
        "GensPI/Vidu-S3",
        f"{description} (~{gb:.0f} GB + shared T5Gemma/VAE)",
        partial(_vidu_s3_path, task, variant),
        partial(_vidu_s3_ready, task, variant),
        partial(_vidu_s3_download, task, variant),
    )


def _vidu_s3_text_encoder_path(root: Path) -> Path:
    from h3_app.vidu_s3 import policy

    return policy.text_encoder_dir(root)


def _vidu_s3_text_encoder_ready(root: Path) -> bool:
    from h3_app.vidu_s3 import policy

    return policy.has_safetensors_bundle(policy.text_encoder_dir(root))


def _vidu_s3_text_encoder_download(root: Path) -> None:
    from huggingface_hub import snapshot_download
    from h3_requirements import VIDU_S3_TEXT_ENCODER_REPO

    target = _vidu_s3_text_encoder_path(root)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(VIDU_S3_TEXT_ENCODER_REPO, local_dir=str(target), token=os.environ.get("HF_TOKEN") or None)


def _vidu_s3_video_vae_path(root: Path) -> Path:
    from h3_app.vidu_s3 import policy

    return policy.video_vae_path(root).parent


def _vidu_s3_video_vae_ready(root: Path) -> bool:
    from h3_app.vidu_s3 import policy

    vae = policy.video_vae_path(root)
    return vae.is_file() and vae.stat().st_size > 1_000_000


def _vidu_s3_video_vae_download(root: Path) -> None:
    from huggingface_hub import hf_hub_download
    from h3_requirements import VIDU_S3_VIDEO_VAE_FILE, VIDU_S3_VIDEO_VAE_REPO

    target = _vidu_s3_video_vae_path(root)
    target.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        VIDU_S3_VIDEO_VAE_REPO,
        VIDU_S3_VIDEO_VAE_FILE,
        local_dir=str(target),
        token=os.environ.get("HF_TOKEN") or None,
    )


def _vidu_s3_wav2vec_path(root: Path) -> Path:
    from h3_app.vidu_s3 import policy

    return policy.wav2vec_dir(root)


def _vidu_s3_wav2vec_ready(root: Path) -> bool:
    from h3_app.vidu_s3 import policy

    target = policy.wav2vec_dir(root)
    return (target / "config.json").is_file() and any(
        (target / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")
    )


def _vidu_s3_wav2vec_download(root: Path) -> None:
    from huggingface_hub import snapshot_download
    from h3_requirements import VIDU_S3_WAV2VEC_REPO

    target = _vidu_s3_wav2vec_path(root)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(VIDU_S3_WAV2VEC_REPO, local_dir=str(target), token=os.environ.get("HF_TOKEN") or None)


def _s2pro_settings(root: Path):
    from h3_app.audio.serving.s2pro import S2ProSettings

    return S2ProSettings(
        script_dir=Path(),
        data_dir=root.parent / "s2pro-serving",
        model_root=root / "s2pro_serving",
    )


def _s2pro_path(root: Path) -> Path:
    return _s2pro_settings(root).model_dir


def _s2pro_ready(root: Path) -> bool:
    from h3_requirements import S2_PRO_HF_REVISION

    marker = _s2pro_path(root) / ".h3-complete"
    return marker.is_file() and marker.read_text(encoding="utf-8").strip() == S2_PRO_HF_REVISION


def _s2pro_download(root: Path) -> None:
    from h3_app.audio.serving.s2pro import ensure_s2pro_model

    ensure_s2pro_model(
        _s2pro_settings(root),
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _zonos3_path(precision: str, root: Path) -> Path:
    return root / "zonos3_serving" / f"zonos3_native_{precision}"


def _zonos3_ready(precision: str, root: Path) -> bool:
    return (_zonos3_path(precision, root) / ".h3-complete").is_file()


def _zonos3_download(precision: str, root: Path) -> None:
    from types import SimpleNamespace
    from h3_app.audio.serving.zonos3_client import ensure_zonos3_native_weights_local
    from h3_requirements import ZONOS3_HF_REPO

    ensure_zonos3_native_weights_local(
        SimpleNamespace(comfy_dir=root.parent),
        ZONOS3_HF_REPO,
        precision,
        hf_token=os.environ.get("HF_TOKEN"),
        progress=lambda message: print(f"[workshop] {message}", flush=True),
        ram=False,
    )


def _amphion_path(folder: str, root: Path) -> Path:
    return root / "amphionlive_serving" / folder


def _amphion_ready(folder: str, root: Path) -> bool:
    return (_amphion_path(folder, root) / ".h3-complete").is_file()


def _amphion_download(checkpoint: str, root: Path) -> None:
    from h3_app.podcast import amphion_serving

    amphion_serving.ensure_amphion_assets_local(
        checkpoint,
        root,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _amphion_component_download(repo_id: str, folder: str, allow_patterns: list[str] | None, size_gb: float, root: Path) -> None:
    from h3_app.podcast import amphion_serving

    amphion_serving._download_hf_snapshot(
        repo_id,
        _amphion_path(folder, root),
        allow_patterns=allow_patterns,
        size_gb=size_gb,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _amphion_spec(checkpoint: str, description: str) -> SnapshotSpec:
    from h3_app.podcast import amphion_serving

    repo_id, folder, gb = amphion_serving.AMPHION_CHECKPOINTS[checkpoint]
    return SnapshotSpec(
        "Podcast (AmphionLive)",
        repo_id,
        f"{description} (~{gb:.0f} GiB VRAM)",
        partial(_amphion_path, folder),
        partial(_amphion_ready, folder),
        partial(_amphion_download, checkpoint),
    )


def _fish_realtime_path(repo_id: str, revision: str, root: Path) -> Path:
    return root / "fish_realtime_serving" / f"{repo_id.replace('/', '--')}--{revision[:12]}"


def _fish_realtime_ready(repo_id: str, revision: str, root: Path) -> bool:
    marker = _fish_realtime_path(repo_id, revision, root) / ".h3-complete"
    return marker.is_file() and marker.read_text(encoding="utf-8").strip() == revision


def _fish_realtime_download(repo_id: str, revision: str, size_gb: float, root: Path) -> None:
    from h3_app.podcast import fish_realtime_serving

    fish_realtime_serving._download_hf_repo(
        repo_id,
        revision,
        _fish_realtime_path(repo_id, revision, root),
        size_gb=size_gb,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _unlimited_svg_path(root: Path) -> Path:
    from h3_app import unlimited_svg

    return unlimited_svg.bundle_dir(root)


def _unlimited_svg_ready(root: Path) -> bool:
    from h3_app import unlimited_svg

    return unlimited_svg.weights_ready(root)


def _unlimited_svg_download(root: Path) -> None:
    from h3_app import unlimited_svg

    unlimited_svg.download(str(root))


def _kandinsky3d_geo_path(root: Path) -> Path:
    from h3_app import kandinsky3d

    return kandinsky3d.geo_bundle_dir(root)


def _kandinsky3d_geo_ready(root: Path) -> bool:
    from h3_app import kandinsky3d

    return kandinsky3d.geo_weights_ready(root)


def _kandinsky3d_geo_download(root: Path) -> None:
    from h3_app import kandinsky3d

    kandinsky3d.download_geo(root, token=os.environ.get("HF_TOKEN"))


def _kandinsky3d_tex_path(root: Path) -> Path:
    from h3_app import kandinsky3d

    return kandinsky3d.tex_bundle_dir(root)


def _kandinsky3d_tex_ready(root: Path) -> bool:
    from h3_app import kandinsky3d

    return kandinsky3d.tex_weights_ready(root)


def _kandinsky3d_tex_download(root: Path) -> None:
    from h3_app import kandinsky3d

    kandinsky3d.download_tex(root, token=os.environ.get("HF_TOKEN"))


def _kandinsky3d_dino_path(root: Path) -> Path:
    from h3_app import kandinsky3d

    return kandinsky3d.dino_bundle_dir(root)


def _kandinsky3d_dino_ready(root: Path) -> bool:
    from h3_app import kandinsky3d

    return kandinsky3d.dino_weights_ready(root)


def _kandinsky3d_dino_download(root: Path) -> None:
    from h3_app import kandinsky3d

    kandinsky3d.download_dino(root, token=os.environ.get("HF_TOKEN"))


def _cohere_transcribe_path(root: Path) -> Path:
    from h3_app.dubbing import cohere_transcribe

    return cohere_transcribe.bundle_dir(root)


def _cohere_transcribe_ready(root: Path) -> bool:
    from h3_app.dubbing import cohere_transcribe

    return cohere_transcribe.weights_ready(root)


def _cohere_transcribe_download(root: Path) -> None:
    from h3_app.dubbing import cohere_transcribe

    cohere_transcribe.download(str(root))


def _dubbing_moss_path(model_key: str, root: Path) -> Path:
    from h3_app.dubbing import moss

    return moss.model_dir(root / "dubbing" / "moss", moss.MODELS[model_key])


def _dubbing_moss_ready(model_key: str, root: Path) -> bool:
    return (_dubbing_moss_path(model_key, root) / ".h3-complete").is_file()


def _dubbing_moss_download(model_key: str, root: Path) -> None:
    from h3_app.dubbing import moss

    model = moss.MODELS[model_key]
    moss.ensure_model(
        _dubbing_moss_path(model_key, root),
        model=model,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _dubbing_nemotron_settings(root: Path):
    from h3_app.dubbing.nemotron import NemotronSettings

    return NemotronSettings(
        data_dir=root.parent / "nemotron-serving",
        model_root=root / "dubbing" / "nemotron",
    )


def _dubbing_nemotron_path(root: Path) -> Path:
    return _dubbing_nemotron_settings(root).model_dir


def _dubbing_nemotron_ready(root: Path) -> bool:
    return (_dubbing_nemotron_path(root) / ".h3-complete").is_file()


def _dubbing_nemotron_download(root: Path) -> None:
    from h3_app.dubbing.nemotron import ensure_model

    ensure_model(
        _dubbing_nemotron_settings(root),
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _dubbing_hf_cache_path(repo_id: str, root: Path) -> Path:
    return root / "dubbing" / "hf" / "hub" / f"models--{repo_id.replace('/', '--')}"


def _dubbing_hf_cache_ready(repo_id: str, root: Path) -> bool:
    snapshots = _dubbing_hf_cache_path(repo_id, root) / "snapshots"
    if not snapshots.is_dir():
        return False
    try:
        return any(child.is_dir() and any(child.iterdir()) for child in snapshots.iterdir())
    except OSError:
        return False


def _dubbing_hf_cache_download(
    repo_id: str,
    root: Path,
    *,
    revision: str | None = None,
    files: tuple[str, ...] | None = None,
) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    cache_dir = root / "dubbing" / "hf" / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    if files:
        for filename in files:
            hf_hub_download(repo_id, filename, revision=revision, cache_dir=str(cache_dir), token=token)
    else:
        kwargs = {"repo_id": repo_id, "cache_dir": str(cache_dir), "token": token}
        if revision:
            kwargs["revision"] = revision
        snapshot_download(**kwargs)


def _dubbing_hf_spec(
    repo_id: str,
    description: str,
    *,
    revision: str | None = None,
    files: tuple[str, ...] | None = None,
) -> SnapshotSpec:
    return SnapshotSpec(
        "Dubbing",
        repo_id,
        description,
        partial(_dubbing_hf_cache_path, repo_id),
        partial(_dubbing_hf_cache_ready, repo_id),
        partial(_dubbing_hf_cache_download, repo_id, revision=revision, files=files),
    )


def _dubbing_separator_path(root: Path) -> Path:
    return root / "dubbing" / "audio-separator"


def _dubbing_separator_ready(root: Path) -> bool:
    from h3_app.dubbing.tools_worker import SEPARATOR_MODELS

    folder = _dubbing_separator_path(root)
    return folder.is_dir() and any((folder / fname).is_file() for fname in SEPARATOR_MODELS.values())


def _dubbing_separator_download(root: Path) -> None:
    raise RuntimeError("Audio-Separator checkpoints download automatically on first vocal separation run.")


def _dubbing_align_path(root: Path) -> Path:
    return root / "dubbing" / "align-models"


def _dubbing_align_ready(root: Path) -> bool:
    folder = _dubbing_align_path(root)
    return folder.is_dir() and any(folder.rglob("*"))


def _dubbing_align_download(root: Path) -> None:
    raise RuntimeError("Desert Ant Labs Align models download automatically on first timestamp refinement run.")


def _lip_sync_path(subfolder: str, root: Path) -> Path:
    return root / "dubbing" / "lip_sync" / subfolder


def _musetalk_ready(root: Path) -> bool:
    models_dir = _lip_sync_path("musetalk_v15", root) / "models"
    return (
        (models_dir / "musetalkV15" / "unet.pth").is_file()
        and (models_dir / "sd-vae-ft-mse" / "config.json").is_file()
        and (models_dir / "whisper" / "config.json").is_file()
        and (models_dir / "face-parse-bisent" / "79999_iter.pth").is_file()
    )


def _musetalk_download(root: Path) -> None:
    from h3_app.dubbing import lip_sync_worker

    lip_sync_worker._ensure_musetalk_weights(
        lip_sync_worker.models_root(root),
        lambda message: print(f"[workshop] {message}", flush=True),
    )


def _latentsync_ready(root: Path) -> bool:
    base = _lip_sync_path("latentsync_16", root)
    return (
        (base / "latentsync_unet.pt").is_file()
        and (base / "whisper" / "tiny.pt").is_file()
        and (base / "sd-vae-ft-mse" / "config.json").is_file()
    )


def _latentsync_download(root: Path) -> None:
    from h3_app.dubbing import lip_sync_worker

    lip_sync_worker._ensure_latentsync_weights(
        lip_sync_worker.models_root(root),
        lambda message: print(f"[workshop] {message}", flush=True),
    )


def _tbdub_ready(root: Path) -> bool:
    base = _lip_sync_path("tbdub", root)
    return (
        (base / "config.json").is_file()
        and (base / "Wan2.2_VAE.safetensors").is_file()
        and (
            (base / "tbdub_student.safetensors").is_file()
            or (base / "tbdub_teacher.safetensors").is_file()
        )
    )


def _tbdub_download(mode: str, root: Path) -> None:
    from h3_app.dubbing import lip_sync_worker

    lip_sync_worker._ensure_tbdub_weights(
        lip_sync_worker.models_root(root),
        mode,
        lambda message: print(f"[workshop] {message}", flush=True),
    )


def _snapshot_specs() -> dict[str, SnapshotSpec]:
    from h3_app.dubbing import diarization, moss, nemotron, tools_worker
    from h3_app.dubbing.cohere_transcribe import MODEL_ID as COHERE_MODEL_ID
    from h3_app.dubbing.lip_sync_worker import LATENTSYNC_REPO_ID, MUSETALK_REPO_ID, TBDUB_REPO_ID
    from h3_app.podcast import amphion_serving
    from h3_requirements import (
        FISH_REALTIME_ATD_HF_REPO,
        FISH_REALTIME_ATD_HF_REVISION,
        FISH_REALTIME_THINKER_HF_REPO,
        FISH_REALTIME_THINKER_HF_REVISION,
        KANDINSKY3D_DINO_HF_REPO,
        KANDINSKY3D_GEO_HF_REPO,
        KANDINSKY3D_TEX_HF_REPO,
        S2_PRO_HF_REPO,
        UNLIMITED_SVG_HF_REPO,
        VIDU_S3_TEXT_ENCODER_REPO,
        VIDU_S3_VIDEO_VAE_REPO,
        VIDU_S3_WAV2VEC_REPO,
        ZONOS3_HF_REPO,
    )

    return {
        "drama3_nvfp4_checkpoint": _drama3_spec(
            "nvfp4", "Drama 3 standalone NVFP4 checkpoint (default for unified h3-serve)",
        ),
        "drama3_fp8_checkpoint": _drama3_spec(
            "fp8", "Drama 3 official FP8 checkpoint for unified h3-serve",
        ),
        "s2pro_sglang_checkpoint": SnapshotSpec(
            "Fish Audio S2-Pro",
            S2_PRO_HF_REPO,
            "Fish Audio S2-Pro 4.5B Dual-AR TTS for unified h3-serve (~9.1 GB)",
            _s2pro_path,
            _s2pro_ready,
            _s2pro_download,
        ),
        "zonos3_small_nvfp4": SnapshotSpec(
            "ZONOS3-Small",
            ZONOS3_HF_REPO,
            "Zyphra ZONOS3-Small native zonos3/ NVFP4 checkpoint for unified h3-serve (~38 GB)",
            partial(_zonos3_path, "nvfp4"),
            partial(_zonos3_ready, "nvfp4"),
            partial(_zonos3_download, "nvfp4"),
        ),
        "zonos3_small": SnapshotSpec(
            "ZONOS3-Small",
            ZONOS3_HF_REPO,
            "Zyphra ZONOS3-Small native zonos3/ BF16 checkpoint for unified h3-serve (~121 GB)",
            partial(_zonos3_path, "bf16"),
            partial(_zonos3_ready, "bf16"),
            partial(_zonos3_download, "bf16"),
        ),
        "qwen_voice_design": SnapshotSpec(
            AUDIO_TOOLS_FAMILY, "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen3-TTS VoiceDesign (unified h3-serve)",
            partial(_audio_tools_path, "voice_design"), partial(_audio_tools_ready, "voice_design"),
            partial(_audio_tools_download, "voice_design"),
        ),
        "stable_audio3_medium": SnapshotSpec(
            AUDIO_TOOLS_FAMILY, "stabilityai/stable-audio-3-medium", "Stable Audio 3 Medium (gated · unified h3-serve)",
            partial(_audio_tools_path, "stable_audio"), partial(_audio_tools_ready, "stable_audio"),
            partial(_audio_tools_download, "stable_audio"),
        ),
        "haru_122b_nvfp4": _haru_spec("nvfp4", "Haru-122B-A10B-Preview NVFP4 for Podcast Mode (unified h3-serve)"),
        "haru_4b": _haru_spec("4b", "Haru-4B lightweight checkpoint for Podcast Mode (unified h3-serve)"),
        "haru_122b_bf16": _haru_spec("bf16", "Haru-122B-A10B-Preview BF16 full-precision checkpoint (unified h3-serve)"),
        "amphionlive_9b": _amphion_spec("9b", "AmphionLive-1.0 9B Thinker for Podcast Mode"),
        "amphionlive_4b": _amphion_spec("4b", "AmphionLive-1.0 4B Thinker for Podcast Mode"),
        "amphionlive_1_7b": _amphion_spec("1.7b", "AmphionLive-1.0 1.7B Thinker for Podcast Mode"),
        "amphionlive_0_6b": _amphion_spec("0.6b", "AmphionLive-1.0 0.6B lightweight Thinker for Podcast Mode"),
        "amphionlive_talker": SnapshotSpec(
            "Podcast (AmphionLive)",
            amphion_serving.AMPHION_TALKER_REPO,
            "AmphionLive-1.0 shared Talker vocoder (~5 GB)",
            partial(_amphion_path, "amphionlive-1.0-talker"),
            partial(_amphion_ready, "amphionlive-1.0-talker"),
            partial(
                _amphion_component_download,
                amphion_serving.AMPHION_TALKER_REPO,
                "amphionlive-1.0-talker",
                None,
                5.0,
            ),
        ),
        "amphionlive_encoder": SnapshotSpec(
            "Podcast (AmphionLive)",
            amphion_serving.AMPHION_ENCODER_REPO,
            "Nemotron 3.5 0.6B streaming ASR encoder for AmphionLive (~1.2 GB)",
            partial(_amphion_path, "nemotron-3.5-asr-streaming-0.6b"),
            partial(_amphion_ready, "nemotron-3.5-asr-streaming-0.6b"),
            partial(
                _amphion_component_download,
                amphion_serving.AMPHION_ENCODER_REPO,
                "nemotron-3.5-asr-streaming-0.6b",
                [amphion_serving.AMPHION_ENCODER_FILE],
                1.2,
            ),
        ),
        "fish_realtime_thinker": SnapshotSpec(
            "Podcast (Fish Realtime1-Mini)",
            FISH_REALTIME_THINKER_HF_REPO,
            "Fish Audio Realtime1-Mini 35B-A3B Thinker (~72 GB)",
            partial(_fish_realtime_path, FISH_REALTIME_THINKER_HF_REPO, FISH_REALTIME_THINKER_HF_REVISION),
            partial(_fish_realtime_ready, FISH_REALTIME_THINKER_HF_REPO, FISH_REALTIME_THINKER_HF_REVISION),
            partial(_fish_realtime_download, FISH_REALTIME_THINKER_HF_REPO, FISH_REALTIME_THINKER_HF_REVISION, 72.0),
        ),
        "fish_realtime_atd": SnapshotSpec(
            "Podcast (Fish Realtime1-Mini)",
            FISH_REALTIME_ATD_HF_REPO,
            "Fish Audio Realtime1-Mini 4.86B ATD companion (~9.8 GB)",
            partial(_fish_realtime_path, FISH_REALTIME_ATD_HF_REPO, FISH_REALTIME_ATD_HF_REVISION),
            partial(_fish_realtime_ready, FISH_REALTIME_ATD_HF_REPO, FISH_REALTIME_ATD_HF_REVISION),
            partial(_fish_realtime_download, FISH_REALTIME_ATD_HF_REPO, FISH_REALTIME_ATD_HF_REVISION, 9.8),
        ),
        "minicpm_o_nvfp4": SnapshotSpec(
            "Podcast (MiniCPM-o 5.5)",
            "Xylolabs/MiniCPM-o-5_5-NVFP4",
            "MiniCPM-o 5.5 NVFP4 mixed precision + Token2wav (~25.5 GB)",
            lambda root: root / "minicpm_o_serving" / "Xylolabs--MiniCPM-o-5_5-NVFP4",
            lambda root: (root / "minicpm_o_serving" / "Xylolabs--MiniCPM-o-5_5-NVFP4" / ".h3-complete").is_file(),
            lambda root: __import__(
                "h3_app.podcast.minicpm_serving", fromlist=["ensure_minicpm_checkpoint_local"]
            ).ensure_minicpm_checkpoint_local("Xylolabs/MiniCPM-o-5_5-NVFP4", root),
        ),
        "vidu_s3_editing_mini": _vidu_s3_spec("editing", "mini", "Vidu S3-Editing Mini (INT8, default single-GPU)"),
        "vidu_s3_editing_pro": _vidu_s3_spec("editing", "pro", "Vidu S3-Editing Pro (W4A8 MoE, H200/B200/B300)"),
        "vidu_s3_avatar_mini": _vidu_s3_spec("avatar", "mini", "Vidu S3-Avatar Mini (INT8, default single-GPU)"),
        "vidu_s3_avatar_pro": _vidu_s3_spec("avatar", "pro", "Vidu S3-Avatar Pro (W4A8 MoE, H200/B200/B300)"),
        "vidu_s3_text_encoder": SnapshotSpec(
            "Vidu S3",
            VIDU_S3_TEXT_ENCODER_REPO,
            "T5Gemma 9B-9B PrefixLM text encoder shared by Vidu S3 (gated)",
            _vidu_s3_text_encoder_path,
            _vidu_s3_text_encoder_ready,
            _vidu_s3_text_encoder_download,
        ),
        "vidu_s3_video_vae": SnapshotSpec(
            "Vidu S3",
            VIDU_S3_VIDEO_VAE_REPO,
            "Wan2.2 TI2V-5B Video VAE shared by Vidu S3",
            _vidu_s3_video_vae_path,
            _vidu_s3_video_vae_ready,
            _vidu_s3_video_vae_download,
        ),
        "vidu_s3_wav2vec": SnapshotSpec(
            "Vidu S3",
            VIDU_S3_WAV2VEC_REPO,
            "Wav2Vec2 Base 960h audio encoder for Vidu S3 Avatar",
            _vidu_s3_wav2vec_path,
            _vidu_s3_wav2vec_ready,
            _vidu_s3_wav2vec_download,
        ),
        "unlimited_svg": SnapshotSpec(
            "Unlimited-SVG",
            UNLIMITED_SVG_HF_REPO,
            "Baidu Unlimited-SVG BF16 raster-to-vector model",
            _unlimited_svg_path,
            _unlimited_svg_ready,
            _unlimited_svg_download,
        ),
        "kandinsky3d_geo": SnapshotSpec(
            "Kandinsky3D",
            KANDINSKY3D_GEO_HF_REPO,
            "Kandinsky3D Geometry two-stage Image-to-3D mesh checkpoint (~18 GB)",
            _kandinsky3d_geo_path,
            _kandinsky3d_geo_ready,
            _kandinsky3d_geo_download,
        ),
        "kandinsky3d_tex": SnapshotSpec(
            "Kandinsky3D",
            KANDINSKY3D_TEX_HF_REPO,
            "Kandinsky3D Texture six-view PBR albedo + metallic-roughness checkpoint (~14 GB)",
            _kandinsky3d_tex_path,
            _kandinsky3d_tex_ready,
            _kandinsky3d_tex_download,
        ),
        "kandinsky3d_dino": SnapshotSpec(
            "Kandinsky3D",
            KANDINSKY3D_DINO_HF_REPO,
            "DINOv3 ViT-H+/16 image encoder required by Kandinsky3D Geometry (gated; falls back to jaychempan/dinov3 while unapproved)",
            _kandinsky3d_dino_path,
            _kandinsky3d_dino_ready,
            _kandinsky3d_dino_download,
        ),
        "dubbing_cohere_transcribe": SnapshotSpec(
            "Dubbing",
            COHERE_MODEL_ID,
            "Cohere Transcribe 2.0 ASR checkpoint (14 languages)",
            _cohere_transcribe_path,
            _cohere_transcribe_ready,
            _cohere_transcribe_download,
        ),
        "dubbing_moss_official": SnapshotSpec(
            "Dubbing",
            moss.MODELS["official"].repo,
            "OpenMOSS MOSS-Transcribe-Diarize official checkpoint (~1.9 GB)",
            partial(_dubbing_moss_path, "official"),
            partial(_dubbing_moss_ready, "official"),
            partial(_dubbing_moss_download, "official"),
        ),
        "dubbing_moss_ja_nsfw": SnapshotSpec(
            "Dubbing",
            moss.MODELS["ja-nsfw"].repo,
            "MOSS-Transcribe-Diarize Japanese (JA-NSFW) checkpoint (~1.9 GB)",
            partial(_dubbing_moss_path, "ja-nsfw"),
            partial(_dubbing_moss_ready, "ja-nsfw"),
            partial(_dubbing_moss_download, "ja-nsfw"),
        ),
        "dubbing_nemotron_transcribe": SnapshotSpec(
            "Dubbing",
            nemotron.MODEL_REPO,
            "NVIDIA Nemotron 3.5 Transcribe 30B-A4B NVFP4 (~20 GB, Blackwell)",
            _dubbing_nemotron_path,
            _dubbing_nemotron_ready,
            _dubbing_nemotron_download,
        ),
        "dubbing_qwen3_asr": _dubbing_hf_spec(
            tools_worker.ASR_ID,
            "Qwen3-ASR 1.7B speech recognition for Dubbing",
        ),
        "dubbing_qwen3_aligner": _dubbing_hf_spec(
            tools_worker.ALIGNER_ID,
            "Qwen3-ForcedAligner 0.6B word alignment for Dubbing",
        ),
        "dubbing_hymt_translator": _dubbing_hf_spec(
            tools_worker.TRANSLATOR_ID,
            "Tencent Hy-MT2 1.8B local translation for Dubbing",
        ),
        "dubbing_nemotron_diarization": _dubbing_hf_spec(
            diarization.NEMOTRON_DIARIZATION_MODEL_ID,
            "NVIDIA Nemotron 3 Diarization (up to 8 speakers)",
        ),
        "dubbing_wespeaker": _dubbing_hf_spec(
            diarization.WESPEAKER_MODEL_ID,
            "WeSpeaker ResNet34-LM speaker voice embeddings",
        ),
        "dubbing_voice_isolator": _dubbing_hf_spec(
            tools_worker.VOICE_ISOLATOR_REPO,
            "Inworld Voice Isolator speech denoiser",
        ),
        "dubbing_sr_corrnet_2spk": _dubbing_hf_spec(
            tools_worker.OVERLAP_MODELS[2][0],
            "SR-CorrNet 2-speaker overlap speech separator",
            revision=tools_worker.OVERLAP_MODELS[2][1],
            files=("config.yaml", "model.pt"),
        ),
        "dubbing_sr_corrnet_3spk": _dubbing_hf_spec(
            tools_worker.OVERLAP_MODELS[3][0],
            "SR-CorrNet 2–3 speaker overlap speech separator",
            revision=tools_worker.OVERLAP_MODELS[3][1],
            files=("config.yaml", "model.pt"),
        ),
        "dubbing_sr_corrnet_5spk": _dubbing_hf_spec(
            tools_worker.OVERLAP_MODELS[4][0],
            "SR-CorrNet 2–5 speaker overlap speech separator",
            revision=tools_worker.OVERLAP_MODELS[4][1],
            files=("config.yaml", "model.pt"),
        ),
        "dubbing_audio_separator": SnapshotSpec(
            "Dubbing",
            "python-audio-separator (UVR-MDX-NET / BS-Roformer / Mel-Band-Roformer)",
            "Vocal / backing separation checkpoints",
            _dubbing_separator_path,
            _dubbing_separator_ready,
            _dubbing_separator_download,
        ),
        "dubbing_align": SnapshotSpec(
            "Dubbing",
            "@desert-ant-labs/align",
            "Desert Ant Labs Align acoustic word timestamp models",
            _dubbing_align_path,
            _dubbing_align_ready,
            _dubbing_align_download,
        ),
        "dubbing_musetalk_v15": SnapshotSpec(
            "Dubbing (Lip-Sync)",
            MUSETALK_REPO_ID,
            "MuseTalk 1.5 lip-sync weights + SD-VAE + Whisper-tiny + BiSeNet",
            partial(_lip_sync_path, "musetalk_v15"),
            _musetalk_ready,
            _musetalk_download,
        ),
        "dubbing_latentsync_16": SnapshotSpec(
            "Dubbing (Lip-Sync)",
            LATENTSYNC_REPO_ID,
            "ByteDance LatentSync 1.6 lip-sync U-Net + Whisper + SD-VAE",
            partial(_lip_sync_path, "latentsync_16"),
            _latentsync_ready,
            _latentsync_download,
        ),
        "dubbing_tbdub": SnapshotSpec(
            "Dubbing (Lip-Sync)",
            TBDUB_REPO_ID,
            "TBDub V1.1 lip-sync DiT + Wan2.2 VAE + HuBERT + Face Landmarker",
            partial(_lip_sync_path, "tbdub"),
            _tbdub_ready,
            partial(_tbdub_download, "student"),
        ),
    }


SNAPSHOT_SPECS = _snapshot_specs()


def _directory_size(path: Path) -> int:
    """Count regular files once; the Hugging Face cache links snapshots to blobs."""
    total = 0
    for folder, _dirs, files in os.walk(path):
        for name in files:
            file = os.path.join(folder, name)
            if not os.path.islink(file):
                try:
                    total += os.path.getsize(file)
                except FileNotFoundError:
                    continue
    return total


def _catalog_location(key: str, root: Path = Path("models")) -> tuple[str, str]:
    """Folder and file (or repository directory) shown for one catalog entry."""
    if key in MODEL_SPECS:
        return MODEL_SPECS[key].folder, MODEL_SPECS[key].local_name
    relative = SNAPSHOT_SPECS[key].path(root).relative_to(root)
    folder = relative.parent.as_posix()
    return ("" if folder == "." else folder), relative.name + "/"


def catalog_groups() -> dict[str, tuple[str, ...]]:
    """Group every model and its adapters under the family that uses them."""
    prefixes = {
        "MiniMax H3": (),
        "Local LLM (Basalt)": ("basalt_",),
        "Qwen Image 2.1": ("qwen_image21_",),
        "LTX 2.5": ("ltx25_",),
        "Music 3": ("music3_",),
        "YuE2": ("yue2_",),
        "ACE Music V1 Flash": ("ace_music_flash_",),
        "FLUX 3 Image Klein": ("flux3_",),
        "MOSS-Image": ("moss_image_",),
        "Fibo 2.0": ("fibo2_",),
        "Ideogram 4.6 Dev": ("ideogram46_",),
        "Unlimited-SVG": (),
        "Drama 3": ("drama3_",),
        "Fish Audio S2-Pro": (),
        "ZONOS3-Small": (),
        AUDIO_TOOLS_FAMILY: (),
        "Podcast (Haru)": (),
        "Podcast (AmphionLive)": (),
        "Podcast (Fish Realtime1-Mini)": (),
        "Vidu S3": (),
        "Dubbing": (),
        "Dubbing (Lip-Sync)": (),
        "SeedVR2": ("seedvr2_",),
        "RelayVSR": ("relayvsr_",),
        "ReCaVSR": ("recavsr_",),
        "Kandinsky 6.0 VSR": ("kandinsky_vsr_",),
        "Kandinsky ImageSR 2.0": ("kandinsky_imagesr_",),
    }
    groups: dict[str, list[str]] = {family: [] for family in prefixes}
    additional_families = {
        "Soundstage": (
            "soundstage_sam31",
            *SOUNDSTAGE_DEPTH_MODEL_KEYS.values(),
            SOUNDSTAGE_DEPTH_FOCAL_KEY,
            "soundstage_moge3_vitg",
        ),
        "Remake / Face Refine": (
            "remake_swap_lora",
            "remake_edit_lora",
            "face_yolov8m",
        ),
        "Ming Image": (*MING_IMAGE_MODEL_KEYS, *MING_IMAGE_LAYER_MODEL_KEYS),
        "Nemotron Image": NEMOTRON_IMAGE_MODEL_KEYS,
    }
    groups.update({family: [] for family in additional_families})
    families_by_key = {
        key: family for family, keys in additional_families.items() for key in keys
    }
    for key in MODEL_SPECS:
        family = families_by_key.get(key) or next(
            (name for name, starts in prefixes.items() if starts and key.startswith(starts)),
            "MiniMax H3",
        )
        groups.setdefault(family, []).append(key)
    for key, spec in SNAPSHOT_SPECS.items():
        groups.setdefault(spec.family, []).append(key)
    return {family: tuple(keys) for family, keys in groups.items()}


def model_presets() -> dict[str, tuple[str, ...]]:
    qwen = (
        QWEN_IMAGE21_MODEL_CHOICES[DEFAULT_QWEN_IMAGE21_MODEL],
        QWEN_IMAGE21_TEXT_ENCODER_CHOICES[DEFAULT_QWEN_IMAGE21_TEXT_ENCODER],
        "qwen_image21_vae",
    )
    ltx = (LTX25_MODEL_CHOICES[DEFAULT_LTX25_MODEL], *LTX25_SHARED_MODEL_KEYS)
    moss = (
        MOSS_IMAGE_MODEL_CHOICES[DEFAULT_MOSS_IMAGE_MODEL],
        MOSS_IMAGE_TEXT_ENCODER_CHOICES[DEFAULT_MOSS_IMAGE_TEXT_ENCODER],
        MOSS_IMAGE_VAE_CHOICES[DEFAULT_MOSS_IMAGE_VAE],
    )
    fibo = (FIBO2_MODEL_CHOICES["Dev"][DEFAULT_FIBO2_PRECISION], FIBO2_TEXT_ENCODERS["generate"], "flux3_vae")
    ideogram46 = (
        IDEOGRAM46_MODEL_CHOICES[DEFAULT_IDEOGRAM46_MODEL],
        IDEOGRAM46_TEXT_ENCODER_CHOICES[DEFAULT_IDEOGRAM46_TEXT_ENCODER],
        "flux3_vae",
        "ideogram46_magic_prompt_lora",
    )
    return {
        "MiniMax H3 defaults": tuple(dict.fromkeys((
            *PRELOAD_MODEL_KEYS, "turbo_lora", "turbo_fusion_8step_full_lora",
            "video_vae_int8", "semantic_bridge_v1", *RECAVSR_MODEL_KEYS,
        ))),
        "Qwen Image 2.1 defaults": qwen,
        "Qwen Image 2.1 + Turbo LoRAs": (
            *qwen, "qwen_image21_official_turbo_lora",
            "qwen_image21_lightning_lora",
            "qwen_image21_pruna_v02_lora", "qwen_image21_pruna_v02_upsampled_lora",
            "qwen_image21_pruna_v01_5_lora", "qwen_image21_pruna_v01_8_lora",
            "qwen_image21_viggle_v02_lora", "qwen_image21_viggle_v03_lora",
        ),
        "LTX 2.5 defaults": ltx,
        "LTX 2.5 + IC-LoRAs": (*ltx, *LTX25_ICLORA_MODEL_KEYS),
        "Music 3 defaults": (
            MUSIC3_MODEL_CHOICES[DEFAULT_MUSIC3_MODEL], *MUSIC3_SHARED_MODEL_KEYS,
        ),
        "YuE2 defaults": (YUE2_MODEL_CHOICES[DEFAULT_YUE2_MODEL],),
        "FLUX 3 defaults": ("flux3_nvfp4", "flux3_text_encoder", "flux3_vae", "flux3_upsampler"),
        "MOSS-Image defaults": moss,
        "MOSS-Image + Turbo LoRAs": (
            *moss, *dict.fromkeys(key for key, _steps in MOSS_IMAGE_TURBO_MODES.values()),
        ),
        "Fibo 2.0 defaults": fibo,
        "Fibo 2.0 + editing": (
            *fibo, FIBO2_MODEL_CHOICES["Edit Turbo"][DEFAULT_FIBO2_PRECISION], FIBO2_TEXT_ENCODERS["edit"],
        ),
        "Ideogram 4.6 Dev defaults": ideogram46,
        "Drama 3 NVFP4 checkpoint (default)": ("drama3_nvfp4_checkpoint",),
        "Drama 3 FP8 checkpoint": ("drama3_fp8_checkpoint",),
        "Fish Audio S2-Pro": ("s2pro_sglang_checkpoint",),
        "ZONOS3-Small NVFP4": ("zonos3_small_nvfp4",),
        "ZONOS3-Small BF16": ("zonos3_small",),
        "Qwen VoiceDesign + Stable Audio": ("qwen_voice_design", "stable_audio3_medium"),
        "Podcast Haru-122B NVFP4": ("haru_122b_nvfp4",),
        "Podcast Haru-4B": ("haru_4b",),
        "Podcast AmphionLive 9B": ("amphionlive_9b", "amphionlive_talker", "amphionlive_encoder"),
        "Podcast AmphionLive 4B": ("amphionlive_4b", "amphionlive_talker", "amphionlive_encoder"),
        "Podcast Fish Realtime1-Mini + S2-Pro": ("fish_realtime_thinker", "fish_realtime_atd", "s2pro_sglang_checkpoint"),
        "Podcast MiniCPM-o 5.5 NVFP4": ("minicpm_o_nvfp4",),
        "Vidu S3 Editing Mini (default)": ("vidu_s3_editing_mini",),
        "Vidu S3 Avatar Mini (default)": ("vidu_s3_avatar_mini",),
        "Vidu S3 Editing Pro (H200/B200/B300)": ("vidu_s3_editing_pro",),
        "Vidu S3 Avatar Pro (H200/B200/B300)": ("vidu_s3_avatar_pro",),
        "Unlimited-SVG": ("unlimited_svg",),
        "Kandinsky3D (Geometry + DINOv3 + PBR Texture)": ("kandinsky3d_geo", "kandinsky3d_dino", "kandinsky3d_tex"),
        "Kandinsky3D Geometry only": ("kandinsky3d_geo", "kandinsky3d_dino"),
        "Dubbing (Cohere + MOSS + Nemotron Diarization)": (
            "dubbing_cohere_transcribe",
            "dubbing_moss_official",
            "dubbing_nemotron_diarization",
            "dubbing_wespeaker",
        ),
        "Dubbing Lip-Sync (MuseTalk 1.5)": ("dubbing_musetalk_v15",),
        "Dubbing Lip-Sync (LatentSync 1.6)": ("dubbing_latentsync_16",),
        "Dubbing Lip-Sync (TBDub V1.1)": ("dubbing_tbdub",),
    }


def preset_selection(names) -> list[str]:
    presets = model_presets()
    return list(dict.fromkeys(key for name in (names or []) for key in presets[name]))


@dataclass
class ModelBatch:
    message: str
    rows: list[list]
    failed: tuple[str, ...] = ()


class ModelManager:
    def __init__(self, data: Path, volume):
        self.data = Path(data)
        self.root = self.data / "models"
        self.manifest = self.data / "h3_model_manifest.json"
        self.config = self.data / "h3_models.json"
        self.volume = volume
        # One model operation at a time; each commits what it changed.
        self.lock = RLock()
        self._snapshot_sizes: dict[str, int] = {}

    @staticmethod
    def identity(key):
        return model_manifest_key(MODEL_SPECS[key]) if key in MODEL_SPECS else key

    def _keys(self, keys) -> tuple[str, ...]:
        selected = tuple(dict.fromkeys(keys or []))
        unknown = set(selected) - MODEL_SPECS.keys() - SNAPSHOT_SPECS.keys()
        if unknown:
            raise ValueError("Unknown models: " + ", ".join(sorted(unknown)))
        # Some profiles refer to the same physical checkpoint. Manage it once.
        unique = {}
        for key in selected:
            unique.setdefault(self.identity(key), key)
        return tuple(unique.values())

    def _path(self, key: str, *, resolved_root: Path | None = None) -> Path:
        if key in SNAPSHOT_SPECS:
            path = SNAPSHOT_SPECS[key].path(self.root)
        else:
            spec = MODEL_SPECS[key]
            path = self.root / spec.folder / spec.local_name
        root = resolved_root or self.root.resolve()
        resolved = path.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("Model path escapes the models directory")
        return path

    def _inventory(self, *, measure_snapshots=False):
        manifest = read_json(self.manifest, {"files": {}})
        if not isinstance(manifest, dict):
            manifest = {"files": {}}
        rows = []
        root = self.root.resolve()
        sizes = {}
        for key, spec in MODEL_SPECS.items():
            try:
                identity = self.identity(key)
                if identity not in sizes:
                    sizes[identity] = model_file_size(self._path(key, resolved_root=root))
                size = sizes[identity]
                if size is None:
                    state = "Missing"
                elif model_size_matches_manifest(manifest, spec, size):
                    state = "Installed"
                else:
                    state = "Unverified / incomplete"
            except OSError:
                state, size = "Unavailable", None
            rows.append([key, spec.folder, spec.local_name, state, size or 0, spec.repo_id])
        for key, spec in SNAPSHOT_SPECS.items():
            folder, name = _catalog_location(key, self.root)
            try:
                path = self._path(key, resolved_root=root)
                if not path.is_dir():
                    self._snapshot_sizes.pop(key, None)
                    state, size = "Missing", 0
                else:
                    if measure_snapshots:
                        self._snapshot_sizes[key] = _directory_size(path)
                    size = self._snapshot_sizes.get(key)
                    state = "Installed" if spec.ready(self.root) else "Unverified / incomplete"
            except OSError:
                state, size = "Unavailable", None
            rows.append([key, folder, name, state, size, spec.repo_id])
        return rows

    def refresh(self, *, measure_snapshots: bool = False):
        with self.lock:
            return self._inventory(measure_snapshots=measure_snapshots)

    def download(self, keys, progress=lambda *_args, **_kwargs: None):
        selected = self._keys(keys)
        with self.lock:
            if not selected:
                return ModelBatch("Select models to download.", self._inventory())
            for key in selected:
                self._path(key)
            failures = {}
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                if not self.config.exists():
                    write_json_atomic(self.config, build_model_config(self.manifest.name))
                    self.volume.commit()
                for index, key in enumerate(selected):
                    progress(index / len(selected), desc=f"Checking / downloading {key}")
                    try:
                        if key in SNAPSHOT_SPECS:
                            self._snapshot_sizes.pop(key, None)
                            # The runtime's own downloader keeps its layout and completion marker.
                            SNAPSHOT_SPECS[key].download(self.root)
                            path = self._path(key)
                            if path.is_dir():
                                self._snapshot_sizes[key] = _directory_size(path)
                        else:
                            # One worker keeps resource use modest on default CPU/RAM.
                            # Each file retains the shared resumable/version-aware logic.
                            sync_models(
                                root=self.root, manifest_path=self.manifest,
                                model_keys=(key,), download_workers=1, metadata_workers=1,
                                log_prefix="[workshop]",
                            )
                    except Exception as exc:
                        failures[key] = str(exc)
                    # Completed files survive a later timeout or container stop.
                    self.volume.commit()
            finally:
                # Preserve successful files even if another download failed.
                self.volume.commit()
            progress(1, desc="Batch complete")
            status = f"Download complete. {len(selected) - len(failures)}/{len(selected)} items succeeded."
            if failures:
                status += "\n\nFailed\n" + "\n".join(f"{key}: {error}" for key, error in failures.items())
            return ModelBatch(status, self._inventory(), tuple(failures))

    def removal_targets(self, keys):
        return tuple((key, self._path(key)) for key in self._keys(keys))

    def review_removal(self, keys):
        with self.lock:
            targets = self.removal_targets(keys)
            signature = self.removal_signature(targets)
            entries = []
            for key, path in targets:
                if key in SNAPSHOT_SPECS:
                    size = _directory_size(path) if path.is_dir() else 0
                else:
                    size = path.stat().st_size if path.is_file() else 0
                entries.append((key, path.relative_to(self.root).as_posix(), size))
            return signature, entries

    @staticmethod
    def removal_signature(targets):
        # A download can replace a reviewed file while the user is deciding.
        signature = []
        for key, path in targets:
            try:
                info = path.stat()
                stamp = (info.st_ino, info.st_size, info.st_mtime_ns)
            except FileNotFoundError:
                stamp = None
            signature.append((key, str(path.resolve()), stamp))
        return tuple(signature)

    def remove(self, keys, confirmed, *, reviewed=None):
        selected = self._keys(keys)
        with self.lock:
            if not selected or not confirmed:
                return ModelBatch("Select models and review removal first.", self._inventory())
            # Validate every destination before changing any files.
            paths = self.removal_targets(selected)
            if reviewed is not None and self.removal_signature(paths) != reviewed:
                return ModelBatch("Selection changed. Review removal again.", self._inventory())
            removed, absent, failures = [], [], {}
            with model_manifest_lock(self.manifest):
                manifest = read_json(self.manifest, {"schema_version": 1, "files": {}})
                if not isinstance(manifest, dict):
                    manifest = {"schema_version": 1, "files": {}}
                if not isinstance(manifest.get("files"), dict):
                    manifest["files"] = {}
                try:
                    for key, path in paths:
                        try:
                            if key in SNAPSHOT_SPECS:
                                self._snapshot_sizes.pop(key, None)
                                shutil.rmtree(path)
                            else:
                                path.unlink()
                        except FileNotFoundError as exc:
                            if path.exists():
                                failures[key] = str(exc)
                                continue
                            absent.append(key)
                        except OSError as exc:
                            failures[key] = str(exc)
                            continue
                        else:
                            removed.append(key)
                        if key in MODEL_SPECS:
                            manifest["files"].pop(model_manifest_key(MODEL_SPECS[key]), None)
                finally:
                    write_json_atomic(self.manifest, manifest)
                    # Persist whatever was removed, even after a mid-batch error.
                    self.volume.commit()
            sections = [f"Removed {len(removed)} · Already absent {len(absent)} · Failed {len(failures)}"]
            if removed:
                sections.append("Removed\n" + "\n".join(removed))
            if absent:
                sections.append("Already absent\n" + "\n".join(absent))
            if failures:
                sections.append("Failed\n" + "\n".join(f"{key}: {error}" for key, error in failures.items()))
            return ModelBatch("\n\n".join(sections), self._inventory(), tuple(failures))


TITLE = "Prism Workshop"


def build_ui(manager: ModelManager | None, media=None, *, commit_workspace_import: bool = True):
    """Full Prism Studio UI on CPU; when ``manager`` is given, System → Models & Engines manages the shared volume."""
    from h3_ui import application as studio_app

    runtime, store = media if media is not None else (None, None)
    on_import = (
        manager.volume.commit
        if commit_workspace_import and manager is not None and manager.volume is not None
        else None
    )
    ui = studio_app.build_ui(
        runtime=runtime,
        store=store,
        model_manager=manager,
        model_groups=catalog_groups() if manager is not None else None,
        model_presets=model_presets() if manager is not None else None,
        on_workspace_import=on_import,
    )
    return ui.queue(default_concurrency_limit=1, max_size=8)


def _build_models(tab, manager: ModelManager):
    from h3_ui.workshop_models import build_catalog

    build_catalog(tab, manager, catalog_groups(), model_presets())


def _install_dubbing_reload(app, queue, volume) -> None:
    """Refresh the Modal mount while no Workshop request or task is using it."""
    from asyncio import Event, wait_for
    from logging import getLogger

    from fastapi import HTTPException
    from starlette.concurrency import run_in_threadpool

    from h3_app.workspace_activity import idle_workspace

    active_requests = 0
    drained = Event()
    drained.set()
    ready = Event()
    ready.set()
    busy = "Workshop is using the shared volume. Try refreshing when the current work finishes."

    class VolumeRequests:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            nonlocal active_requests
            if scope["type"] not in ("http", "websocket"):
                return await self.app(scope, receive, send)
            await ready.wait()
            path = scope.get("path", "")
            # The queue relay can keep an idle heartbeat or spare socket open for
            # the life of the page. Queued work is checked separately below.
            if (scope["type"] == "websocket" or scope.get("method") == "GET") and (
                path == "/gradio_api/queue/data" or path.startswith("/gradio_api/heartbeat/")
            ):
                return await self.app(scope, receive, send)
            active_requests += 1
            if active_requests > 1:
                drained.clear()
            try:
                await self.app(scope, receive, send)
            finally:
                active_requests -= 1
                if active_requests <= 1:
                    drained.set()

    def reload_if_idle():
        with idle_workspace() as idle:
            if not idle:
                raise HTTPException(status_code=409, detail=busy)
            try:
                volume.reload()
            except Exception as exc:
                getLogger(__name__).warning("Shared volume reload failed", exc_info=True)
                raise HTTPException(
                    status_code=503, detail="Could not reload the shared volume. Try refreshing again."
                ) from exc

    @app.post("/dubbing/api/reload-volume", include_in_schema=False)
    @app.post("/podcast/api/reload-volume", include_in_schema=False)
    @app.post("/avatar/api/reload-volume", include_in_schema=False)
    @app.post("/remake/api/reload-volume", include_in_schema=False)
    async def reload_volume():
        if not ready.is_set() or len(queue) or any(queue.active_jobs):
            raise HTTPException(status_code=409, detail=busy)
        ready.clear()
        try:
            try:
                await wait_for(drained.wait(), timeout=2)
            except TimeoutError as exc:
                raise HTTPException(status_code=409, detail=busy) from exc
            # A request completing during the drain may have submitted work.
            if len(queue) or any(queue.active_jobs):
                raise HTTPException(status_code=409, detail=busy)
            await run_in_threadpool(reload_if_idle)
        finally:
            ready.set()
        return {"reloaded": True}

    app.state.dubbing_volume_reload = True
    app.state.podcast_volume_reload = True
    app.state.commit_volume = volume.commit
    app.add_middleware(VolumeRequests)


def _warm_host_textures(runtime) -> None:
    try:
        from h3_app.virtual_hosts.store import VirtualHostStore

        result = VirtualHostStore.for_runtime(runtime).prepare_compact_library()
        for failure in result["failures"]:
            print(f"[workshop] Compact textures skipped for {failure['id']}: {failure['error']}", flush=True)
    except Exception as exc:
        print(f"[workshop] Could not prepare compact host textures: {exc}", flush=True)


def _server(ui, runtime, *, host: str, port: int, volume=None):
    """The main application's file routes around ``ui``, without ComfyUI."""
    import uvicorn

    from h3_app import server as server_routes
    from h3_app.catalog import (
        AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, LTX25_WORKFLOWS, UVICORN_WEBSOCKET_OPTIONS, VIDEO_EXTENSIONS,
    )
    from h3_ui.styles import H3_SETUP_CSS, H3_WORKSPACE_CSS

    if volume is not None:
        ui.h3_routes = (*ui.h3_routes, partial(_install_dubbing_reload, queue=ui._queue, volume=volume))
    app = server_routes.build_server(
        ui,
        [str(runtime.output_dir.resolve()), str(runtime.outputs_dir.resolve())],
        server_routes.ServerConfig(
            # No ComfyUI runs here; its proxy routes report it as unavailable.
            runtime.comfy_url, runtime.output_dir, runtime.outputs_dir, LTX25_WORKFLOWS,
            runtime.workflow_dir, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS,
            AUDIO_EXTENSIONS, H3_SETUP_CSS + H3_WORKSPACE_CSS, runtime.gallery_thumbnails_dir,
        ),
    )
    from threading import Thread
    from h3_app.workspace_activity import workspace_task

    Thread(target=workspace_task(_warm_host_textures), args=(runtime,), name="workshop-host-textures", daemon=True).start()
    return uvicorn.Server(uvicorn.Config(
        app, host=host, port=port, log_level="warning",
        proxy_headers=True, forwarded_allow_ips="*", **UVICORN_WEBSOCKET_OPTIONS,
    ))


def link_studio_media(runtime) -> None:
    """Resolve Studio's saved absolute media paths in the CPU-only Workshop too.

    Studio links ComfyUI's input/output to the shared volume. Saved projects and
    provenance can retain those aliases, even though Workshop installs no ComfyUI.
    Never replace an existing directory or a link to another location.
    """
    for name, shared in (("input", runtime.input_dir), ("output", runtime.output_dir)):
        alias = runtime.comfy_dir / name
        shared = Path(shared).resolve()
        if alias.resolve() == shared:
            continue
        if alias.exists() or alias.is_symlink():
            raise RuntimeError(f"Workshop media path {alias} already exists and does not point to {shared}.")
        shared.mkdir(parents=True, exist_ok=True)
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(shared, target_is_directory=True)


def _start_private_project_transfer(runtime, store, on_imported=None):
    state = store.database.parent / "tailscale-workshop.state"
    has_saved_state = isinstance(state, Path) and state.is_file() and state.stat().st_size > 0
    if not (os.getenv("tailscale_persistent") or os.getenv("TAILSCALE_PERSISTENT")) and not has_saved_state:
        return

    from fastapi import FastAPI
    from h3_app.project_transfer.tailscale import start_workshop
    from h3_ui.project_transfer import install_project_transfer_routes

    private_app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    install_project_transfer_routes(
        private_app, store=store, runtime_config=lambda: runtime,
        on_imported=on_imported, private_workshop=True,
    )
    start_workshop(private_app, state, on_ready=on_imported)


def serve(data: Path, volume, *, port: int, script_dir: Path, workspace_data: Path | None = None) -> None:
    """Serve the full CPU Studio UI and model manager on the shared Modal volume, without ComfyUI."""
    import threading
    from dataclasses import replace

    from h3_app.workspace_store import WorkspaceStore
    from h3_ui.media_console import media_runtime

    os.environ["H3_CPU_ONLY"] = "1"
    os.environ.setdefault("H3_LOCAL_GPU", "0")
    manager = ModelManager(data, volume)
    runtime = media_runtime(data, script_dir)
    if workspace_data is not None:
        workspace_data = workspace_data.resolve()
        if workspace_data.is_relative_to(Path(data).resolve()) or Path(data).resolve().is_relative_to(workspace_data):
            raise ValueError("The local Workshop workspace must be separate from the deployment volume.")
        runtime = replace(
            runtime,
            input_root=workspace_data / "input",
            output_root=workspace_data / "output",
            outputs_dir=workspace_data / "output",
        )
        os.environ["GRADIO_OUTPUT_DIR"] = str(runtime.outputs_dir)
        os.environ["H3_WORKSPACE_DIR"] = str(workspace_data / "h3-workspace")
        os.environ.pop("H3_MODAL_COMMIT_VOLUME", None)
    for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    link_studio_media(runtime)
    store = WorkspaceStore((workspace_data or Path(data)) / "h3-workspace")
    ui = build_ui(manager, (runtime, store), commit_workspace_import=workspace_data is None)
    volume.commit()
    if workspace_data is None:
        _start_private_project_transfer(runtime, store, volume.commit)
    server = _server(ui, runtime, host="0.0.0.0", port=port, volume=volume if workspace_data is None else None)
    threading.Thread(target=server.run, name="workshop", daemon=True).start()


def main() -> None:
    """Serve the full CPU Studio UI on Colab/local without models or ComfyUI.

    Uses the Studio's folders and workspace store (run_h3.sh exports COMFY_DIR and
    GRADIO_OUTPUT_DIR), and the same Gradio Share / Cloudflare public URL settings.
    """
    import threading

    from gradio import networking as gradio_networking

    from h3_app.config import RuntimeConfig
    from h3_app.public_url import launch_cloudflare, public_url_settings, start_gradio_share, stop_cloudflare
    from h3_app.workspace_store import default_store

    previous_cpu_only = os.environ.get("H3_CPU_ONLY")
    previous_local_gpu = os.environ.get("H3_LOCAL_GPU")
    script_dir = Path(__file__).resolve().parent
    if not os.getenv("MODAL_ENVIRONMENT"):
        from h3_runtime import apply_standalone_dotenv

        apply_standalone_dotenv(script_dir)
    os.environ["H3_CPU_ONLY"] = "1"
    os.environ.setdefault("H3_LOCAL_GPU", "auto")
    try:
        from h3_gpu import local_gpu_summary

        gpu_info = local_gpu_summary()
        if gpu_info["workshop_assist"]:
            label = f"{gpu_info['gpu_name']} ({gpu_info['vram_mib']} MiB)" if gpu_info["gpu_name"] else "forced"
            print(
                f"[workshop] Local GPU assist enabled: {label} — "
                "VoiceDesign, Stable Audio, Dub/ASR tools, Kandinsky ImageSR Flash",
                flush=True,
            )
        runtime = RuntimeConfig.from_environment(script_dir)
        for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        store = default_store(runtime.outputs_dir)
        ui = build_ui(None, (runtime, store))
        _start_private_project_transfer(runtime, store)
        port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
        server = _server(ui, runtime, host=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"), port=port)
        cloudflare_enabled, share_enabled = public_url_settings()
        cache_dir = script_dir / ".cache" / "cloudflared"
        stopped = threading.Event()
        tunnel = None

        def publish():
            nonlocal tunnel
            while not server.started:
                if stopped.wait(0.1):
                    return
            print(f"[workshop] {TITLE} is ready at http://127.0.0.1:{port}", flush=True)
            if cloudflare_enabled:
                tunnel = launch_cloudflare(port, cache_dir=cache_dir, stop=stopped)
            if share_enabled and not stopped.is_set():
                share_url = start_gradio_share(
                    lambda: gradio_networking.setup_tunnel(
                        local_host="127.0.0.1", local_port=port, share_token=ui.share_token,
                        share_server_address=getattr(ui, "share_server_address", None),
                        share_server_tls_certificate=getattr(ui, "share_server_tls_certificate", None),
                    ),
                    stop=stopped,
                )
                if share_url is None and tunnel is None and not stopped.is_set():
                    print("[workshop] Gradio Share is unavailable; opening a Cloudflare URL instead", flush=True)
                    tunnel = launch_cloudflare(port, cache_dir=cache_dir, stop=stopped)

        publisher = threading.Thread(target=publish, name="workshop-public-url", daemon=True)
        publisher.start()
        try:
            # uvicorn handles SIGINT/SIGTERM in the main thread and returns on shutdown.
            server.run()
        finally:
            stopped.set()
            publisher.join()
            stop_cloudflare(tunnel)
    finally:
        if previous_cpu_only is None:
            os.environ.pop("H3_CPU_ONLY", None)
        else:
            os.environ["H3_CPU_ONLY"] = previous_cpu_only
        if previous_local_gpu is None:
            os.environ.pop("H3_LOCAL_GPU", None)
        else:
            os.environ["H3_LOCAL_GPU"] = previous_local_gpu


if __name__ == "__main__":
    main()
