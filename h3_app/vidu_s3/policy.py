"""Pure policy, GPU guidance, checkpoint layout, and timeline validation for Vidu S3."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from h3_gpu import gpu_profile, is_b300, is_large_vram_gpu

FPS = 24
TASK_EDITING = "editing"
TASK_AVATAR = "avatar"
TASKS = (TASK_EDITING, TASK_AVATAR)

VARIANT_MINI = "mini"
VARIANT_PRO = "pro"
DEFAULT_VARIANT = VARIANT_MINI
VARIANTS = (VARIANT_MINI, VARIANT_PRO)

PRECISION_QUANTIZED = "quantized"
PRECISION_BF16 = "bf16"
DEFAULT_PRECISION = PRECISION_QUANTIZED
PRECISIONS = (PRECISION_QUANTIZED, PRECISION_BF16)

DEFAULT_RESOLUTION = "512"
RESOLUTION_PRESETS: tuple[tuple[str, str], ...] = (
    ("384", "384 backbone → ~768 output (fast / lower VRAM)"),
    ("512", "512 backbone → ~1080p output (default)"),
    ("768", "768 backbone → ~1536 output (high detail)"),
    ("480p", "480p backbone → ~960p output"),
    ("540p", "540p backbone → ~1080p output"),
    ("720p", "720p backbone → ~1440p output"),
)
RESOLUTION_VALUES = frozenset(key for key, _ in RESOLUTION_PRESETS)

MAX_EDITING_REFERENCES = 2
MAX_AVATAR_ACTIVE_REFERENCES = 3
MIN_AVATAR_DURATION_S = 1.0
MAX_AVATAR_DURATION_S = 120.0
DEFAULT_AVATAR_DURATION_S = 10.0

EDITING_SECTIONS: tuple[str, ...] = (
    "Multimodal Input Description",
    "Visual Style",
    "Static Description",
    "Retention Analysis",
    "Shot Overview",
    "Frame Overlays",
)

AVATAR_SECTIONS: tuple[str, ...] = (
    "Multimodal Input Description",
    "Visual Style",
    "Static Description",
    "Retention Analysis",
    "Shot Overview",
    "Dynamic Description",
    "Frame Overlays",
)

# Approximate single-GPU download sizes (GB) for quantized checkpoints.
CHECKPOINT_SIZES_GB: dict[tuple[str, str], float] = {
    (TASK_EDITING, VARIANT_MINI): 16.8 + 7.9,
    (TASK_EDITING, VARIANT_PRO): 76.1 + 7.9,
    (TASK_AVATAR, VARIANT_MINI): 24.5 + 15.6,
    (TASK_AVATAR, VARIANT_PRO): 82.8 + 15.6,
}
SHARED_CHECKPOINT_SIZES_GB: dict[str, float] = {
    "text_encoder": 18.0,
    "video_vae": 1.4,
    "lightvae": 0.3,
    "audio": 0.9,
}

RECOMMENDED_PRO_PROFILES = frozenset({"h200", "b200", "b300"})

ATTRIBUTION_TEXT = "Powered by Vidu S3"
LICENSE_SUMMARY = (
    "Vidu S3 Community Model License Agreement (attribution required; watermarks preserved; "
    "check Excluded Territories / commercial thresholds before public hosting)."
)


@dataclass(frozen=True)
class VariantGuidance:
    variant: str
    label: str
    recommended: bool
    supported: bool
    gemm_backend: str
    approx_backbone_gb: float
    approx_refiner_gb: float
    note: str


@dataclass(frozen=True)
class PromptSegment:
    start: float
    end: float
    prompt: str


@dataclass(frozen=True)
class ReferenceEvent:
    start: float
    images: tuple[str, ...]


def normalize_task(task: str | None) -> str:
    value = str(task or "").strip().lower()
    if value not in TASKS:
        raise ValueError(f"Unsupported Vidu S3 task: {task!r}. Choose 'editing' or 'avatar'.")
    return value


def normalize_variant(variant: str | None) -> str:
    value = str(variant or DEFAULT_VARIANT).strip().lower()
    if value not in VARIANTS:
        raise ValueError(f"Unsupported Vidu S3 variant: {variant!r}. Choose 'mini' or 'pro'.")
    return value


def normalize_precision(precision: str | None, *, variant: str = VARIANT_MINI, env: Mapping[str, str] | None = None) -> str:
    raw = str(precision or "").strip().lower()
    if not raw or raw == "auto":
        # Mini defaults to quantized INT8 on RTX PRO 6000 / A100 / H100 / H200 / B200,
        # and BF16 on B300 where Prism Studio avoids INT8 linear dispatch.
        if variant == VARIANT_MINI and (is_b300() if env is None else gpu_profile(env) == "b300"):
            return PRECISION_BF16
        return PRECISION_QUANTIZED
    if raw not in PRECISIONS:
        raise ValueError(f"Unsupported Vidu S3 precision: {precision!r}. Choose 'quantized' or 'bf16'.")
    if variant == VARIANT_PRO and raw == PRECISION_BF16:
        raise ValueError("Vidu S3 Pro single-GPU inference requires the W4A8 quantized checkpoint.")
    return raw


def normalize_resolution(resolution: str | None) -> str:
    value = str(resolution or DEFAULT_RESOLUTION).strip()
    if value not in RESOLUTION_VALUES:
        raise ValueError(
            f"Unsupported Vidu S3 resolution preset: {resolution!r}. "
            f"Choose one of: {', '.join(key for key, _ in RESOLUTION_PRESETS)}."
        )
    return value


def normalize_avatar_duration(duration: float | int | None) -> float:
    raw = float(DEFAULT_AVATAR_DURATION_S if duration is None else duration)
    if not math.isfinite(raw) or raw < MIN_AVATAR_DURATION_S:
        raise ValueError(f"Avatar duration must be at least {MIN_AVATAR_DURATION_S:.1f} seconds.")
    # Vidu S3 Avatar requires positive 0.5-second increments (12-frame chunks at 24 fps).
    snapped = round(raw * 2.0) / 2.0
    snapped = max(MIN_AVATAR_DURATION_S, min(MAX_AVATAR_DURATION_S, snapped))
    return snapped


def backbone_gemm_backend(variant: str, precision: str = PRECISION_QUANTIZED) -> str:
    variant = normalize_variant(variant)
    if precision == PRECISION_BF16:
        return "bf16"
    return "w4a8" if variant == VARIANT_PRO else "int8"


def refiner_gemm_backend(precision: str = PRECISION_QUANTIZED) -> str:
    return "bf16" if precision == PRECISION_BF16 else "int8"


def vram_guidance(
    task: str,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[VariantGuidance, VariantGuidance]:
    """Return single-GPU guidance for Mini (default) and Pro variants on the active GPU profile."""
    task = normalize_task(task)
    profile = gpu_profile(env)
    large = is_large_vram_gpu(env)
    b300 = profile == "b300"
    mini_gb = 16.8 if task == TASK_EDITING else 24.5
    pro_gb = 76.1 if task == TASK_EDITING else 82.8
    refiner_gb = 7.9 if task == TASK_EDITING else 15.6

    mini_note = (
        f"Default single-GPU model (~{mini_gb:.1f} GB backbone + {refiner_gb:.1f} GB refiner, staged). "
        + ("Auto-uses BF16 backbone on B300 to avoid INT8 dispatch." if b300 else "Fits all supported GPUs (80–288 GB).")
    )
    if large:
        pro_note = (
            f"125B–133B MoE W4A8 (~{pro_gb:.1f} GB backbone + {refiner_gb:.1f} GB refiner, staged). "
            f"Recommended on {profile.upper()}."
        )
    elif profile == "default":
        pro_note = (
            f"MoE W4A8 (~{pro_gb:.1f} GB backbone). Tight on 96 GB RTX PRO 6000; "
            "H200 (141 GB), B200 (192 GB), or B300 (288 GB) is recommended."
        )
    else:
        pro_note = (
            f"MoE W4A8 (~{pro_gb:.1f} GB backbone). Too large for 80 GB {profile.upper()} without OOM risk; "
            "use Mini here or deploy on H200 / B200 / B300."
        )

    return (
        VariantGuidance(
            variant=VARIANT_MINI,
            label="Mini (Dense · Default)",
            recommended=True,
            supported=True,
            gemm_backend="bf16" if b300 else "int8",
            approx_backbone_gb=mini_gb,
            approx_refiner_gb=refiner_gb,
            note=mini_note,
        ),
        VariantGuidance(
            variant=VARIANT_PRO,
            label="Pro (MoE W4A8 · H200/B200/B300)",
            recommended=large,
            supported=True,
            gemm_backend="w4a8",
            approx_backbone_gb=pro_gb,
            approx_refiner_gb=refiner_gb,
            note=pro_note,
        ),
    )


def load_headroom_mib(task: str, variant: str) -> float:
    """Minimum free VRAM (MiB) requested before starting a single-GPU Vidu S3 stage."""
    task = normalize_task(task)
    variant = normalize_variant(variant)
    if variant == VARIANT_PRO:
        return (86 if task == TASK_AVATAR else 80) * 1024
    return (30 if task == TASK_AVATAR else 24) * 1024


# ---------------------------------------------------------------------------
# Checkpoint directory layout under ComfyUI/models/vidu_s3/
# ---------------------------------------------------------------------------

def root_dir(models_dir: Path | str) -> Path:
    return Path(models_dir) / "vidu_s3"


def repo_dir(models_dir: Path | str) -> Path:
    return root_dir(models_dir) / "Vidu-S3"


def text_encoder_dir(models_dir: Path | str) -> Path:
    return root_dir(models_dir) / "t5gemma-9b-9b-prefixlm-it"


def video_vae_path(models_dir: Path | str) -> Path:
    return root_dir(models_dir) / "video_vae" / "Wan2.2_VAE.pth"


def lightvae_path(models_dir: Path | str) -> Path:
    return repo_dir(models_dir) / "lightvae" / "decoder.safetensors"


def wav2vec_dir(models_dir: Path | str) -> Path:
    return root_dir(models_dir) / "wav2vec2-base-960h"


def audio_vae_dir(models_dir: Path | str) -> Path:
    return repo_dir(models_dir) / "audio_vae"


def backbone_dir(models_dir: Path | str, task: str, variant: str, precision: str = PRECISION_QUANTIZED) -> Path:
    task = normalize_task(task)
    variant = normalize_variant(variant)
    sub = "bf16" if precision == PRECISION_BF16 else "quantized"
    return repo_dir(models_dir) / f"{task}-{variant}" / "backbone" / sub


def refiner_dir(models_dir: Path | str, task: str) -> Path:
    task = normalize_task(task)
    # Upstream hosts quantized refiner weights (bf16 subfolder only contains a README placeholder).
    return repo_dir(models_dir) / "refiner" / task / "quantized"


def has_safetensors_bundle(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (OSError, KeyError, ValueError, TypeError):
            return False
        return bool(shards) and all((directory / name).is_file() for name in shards)
    return (directory / "model.safetensors").is_file()


def weights_ready(
    models_dir: Path | str,
    task: str,
    variant: str = DEFAULT_VARIANT,
    precision: str = PRECISION_QUANTIZED,
) -> bool:
    """True when all checkpoints required to run ``task``/``variant`` offline exist locally."""
    task = normalize_task(task)
    variant = normalize_variant(variant)
    root = Path(models_dir)
    te = text_encoder_dir(root)
    if not ((te / "config.json").is_file() and has_safetensors_bundle(te)):
        return False
    if not ((te / "tokenizer.json").is_file() or (te / "tokenizer.model").is_file()):
        return False
    if not video_vae_path(root).is_file() or not lightvae_path(root).is_file():
        return False
    bb = backbone_dir(root, task, variant, precision)
    rf = refiner_dir(root, task)
    if not ((bb / "config.json").is_file() and (bb / "export_manifest.json").is_file() and has_safetensors_bundle(bb)):
        return False
    if not ((rf / "config.json").is_file() and (rf / "export_manifest.json").is_file() and has_safetensors_bundle(rf)):
        return False
    if task == TASK_AVATAR:
        w2v = wav2vec_dir(root)
        avae = audio_vae_dir(root)
        if not ((w2v / "config.json").is_file() and (w2v / "preprocessor_config.json").is_file() and has_safetensors_bundle(w2v)):
            return False
        if not ((avae / "config.json").is_file() and (avae / "model.safetensors").is_file()):
            return False
    return True


# ---------------------------------------------------------------------------
# Prompt section & timeline validation (pure Python, no torch dependency)
# ---------------------------------------------------------------------------

def missing_editing_sections(prompt: str) -> tuple[str, ...]:
    """Return any of Vidu S3-Editing's six required Markdown sections absent from ``prompt``."""
    text = str(prompt or "")
    missing = []
    for name in EDITING_SECTIONS:
        pattern = rf"(?im)^\s*(?:#+\s*)?{re.escape(name)}\s*:?\s*$"
        inline_pattern = rf"(?im)^\s*(?:#+\s*)?{re.escape(name)}\s*:"
        if not (re.search(pattern, text) or re.search(inline_pattern, text)):
            missing.append(name)
    return tuple(missing)


def missing_avatar_sections(prompt: str) -> tuple[str, ...]:
    """Return any of Vidu S3-Avatar's seven required Markdown sections absent from ``prompt``."""
    text = str(prompt or "")
    missing = []
    for name in AVATAR_SECTIONS:
        pattern = rf"(?im)^\s*(?:#+\s*)?{re.escape(name)}\s*:?\s*$"
        inline_pattern = rf"(?im)^\s*(?:#+\s*)?{re.escape(name)}\s*:"
        if not (re.search(pattern, text) or re.search(inline_pattern, text)):
            missing.append(name)
    return tuple(missing)


def normalize_prompt_timeline(
    segments_or_text: str | Sequence[Mapping[str, Any]],
    duration: float,
) -> list[dict[str, Any]]:
    """Validate and normalize an Avatar prompt timeline into ``[{"time_range": [s, e], "prompt": "..."}]``."""
    duration = normalize_avatar_duration(duration)
    if isinstance(segments_or_text, str):
        raw = segments_or_text.strip()
        if not raw:
            raise ValueError("Write a prompt or prompt timeline for the Avatar performance.")
        if raw.startswith(("[", "{")):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Prompt timeline is not valid JSON: {exc}") from exc
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                raise ValueError("Prompt timeline JSON must be a list of segments.")
            segments_or_text = parsed
        else:
            return [{"time_range": [0.0, duration], "prompt": raw}]

    if not segments_or_text:
        raise ValueError("Add at least one prompt segment.")

    normalized: list[PromptSegment] = []
    prev_end: float | None = None
    for idx, item in enumerate(segments_or_text):
        if not isinstance(item, Mapping):
            raise ValueError(f"Prompt segment {idx + 1} must be an object.")
        if "time_range" in item and isinstance(item["time_range"], (list, tuple)) and len(item["time_range"]) == 2:
            start, end = float(item["time_range"][0]), float(item["time_range"][1])
        elif "start" in item and "end" in item:
            start, end = float(item["start"]), float(item["end"])
        else:
            raise ValueError(f"Prompt segment {idx + 1} needs start/end or time_range.")
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Prompt segment {idx + 1} has an empty prompt.")
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"Prompt segment {idx + 1} has an invalid range [{start}, {end}].")
        if prev_end is not None and start < prev_end - 1e-6:
            raise ValueError(f"Prompt segment {idx + 1} overlaps the previous segment.")
        prev_end = end
        normalized.append(PromptSegment(start, end, prompt))

    if normalized[0].start > 1e-6:
        normalized[0] = PromptSegment(0.0, normalized[0].end, normalized[0].prompt)
    if normalized[-1].end < duration:
        tail = normalized[-1]
        normalized[-1] = PromptSegment(tail.start, duration, tail.prompt)

    clamped = [
        {"time_range": [round(seg.start, 3), round(min(seg.end, duration), 3)], "prompt": seg.prompt}
        for seg in normalized
        if seg.start < duration
    ]
    if not clamped:
        raise ValueError(f"Prompt timeline has no segment covering 0–{duration:.1f}s.")
    return clamped


def normalize_reference_timeline(
    events: Sequence[Mapping[str, Any]] | None,
    duration: float,
) -> list[dict[str, Any]]:
    """Validate Avatar reference-image timeline ``[{"start": 0.0, "images": [...]}]``."""
    duration = normalize_avatar_duration(duration)
    if not events:
        return []
    result: list[dict[str, Any]] = []
    prev_start = -1.0
    for idx, item in enumerate(events):
        if not isinstance(item, Mapping):
            raise ValueError(f"Reference event {idx + 1} must be an object.")
        start = float(item.get("start", 0.0))
        if not math.isfinite(start) or start < 0 or start <= prev_start:
            raise ValueError(f"Reference event {idx + 1} needs a nonnegative, strictly increasing start time.")
        raw_images = item.get("images")
        if raw_images is None:
            raw_images = []
        if not isinstance(raw_images, (list, tuple)) or len(raw_images) > MAX_AVATAR_ACTIVE_REFERENCES:
            raise ValueError(
                f"Reference event {idx + 1} accepts at most {MAX_AVATAR_ACTIVE_REFERENCES} active images."
            )
        images = [str(p).strip() for p in raw_images if str(p or "").strip()]
        prev_start = start
        if start < duration:
            result.append({"start": round(start, 3), "images": images})
    return result
