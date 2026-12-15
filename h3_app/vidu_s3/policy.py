"""Pure policy, GPU guidance, checkpoint layout, and timeline validation for Vidu S3."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import time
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


@dataclass(frozen=True)
class EditingSegment:
    start: float
    end: float
    prompt: str
    references: tuple[str, ...] = ()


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

    mini_recommended = True
    mini_supported = True
    if profile == "l4":
        if task == TASK_AVATAR:
            mini_recommended = False
            mini_supported = False
            mini_note = (
                f"Avatar Mini (~{mini_gb:.1f} GB backbone + {refiner_gb:.1f} GB refiner, staged) "
                "exceeds 24 GB L4 VRAM; deploy on L40S (48 GB) or larger."
            )
        else:
            mini_note = (
                f"Default single-GPU model (~{mini_gb:.1f} GB backbone + {refiner_gb:.1f} GB refiner, staged). "
                "Fits tight on 24 GB L4; use Fast draft (1×) for short clips."
            )
    elif profile == "l40s":
        mini_note = (
            f"Default single-GPU model (~{mini_gb:.1f} GB backbone + {refiner_gb:.1f} GB refiner, staged). "
            "Fits 48 GB L40S."
        )
    else:
        mini_note = (
            f"Default single-GPU model (~{mini_gb:.1f} GB backbone + {refiner_gb:.1f} GB refiner, staged). "
            + ("Auto-uses BF16 backbone on B300 to avoid INT8 dispatch." if b300 else "Fits all supported GPUs (48–288 GB).")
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
        vram_label = {"l4": "24 GB", "l40s": "48 GB"}.get(profile, "80 GB")
        pro_note = (
            f"MoE W4A8 (~{pro_gb:.1f} GB backbone). Too large for {vram_label} {profile.upper()} without OOM risk; "
            "use Mini here or deploy on H200 / B200 / B300."
        )

    return (
        VariantGuidance(
            variant=VARIANT_MINI,
            label="Mini (Dense · Default)",
            recommended=mini_recommended,
            supported=mini_supported,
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


def refiner_headroom_mib(task: str) -> float:
    """Minimum free VRAM (MiB) requested before running Stage 4 Refiner-only on cached draft latents."""
    task = normalize_task(task)
    return (18 if task == TASK_AVATAR else 12) * 1024


def drafts_dir(output_dir: Path | str) -> Path:
    """Directory storing reusable Vidu S3 draft latent bundles (.pt) and opt-in KV checkpoints."""
    path = Path(output_dir) / "vidu_s3" / "drafts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def kv_checkpoint_dir(output_dir: Path | str, stem: str) -> Path:
    """Per-take directory storing opt-in Avatar beat KV-cache checkpoints."""
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(stem or "take")).strip("_") or "take"
    return drafts_dir(output_dir) / f"kv_{safe}"


def draft_cache_stats(output_dir: Path | str) -> dict[str, Any]:
    """Return file count and size (bytes / MB) of cached Vidu S3 draft latents and KV checkpoints."""
    root = Path(output_dir) / "vidu_s3" / "drafts"
    if not root.is_dir():
        return {"files": 0, "bytes": 0, "mb": 0.0}
    total_files = 0
    total_bytes = 0
    for item in root.rglob("*"):
        if item.is_file():
            total_files += 1
            try:
                total_bytes += item.stat().st_size
            except OSError:
                pass
    return {"files": total_files, "bytes": total_bytes, "mb": round(total_bytes / (1024 * 1024), 1)}


def remove_draft_artifacts(
    output_dir: Path | str,
    *,
    draft_latent: Path | str | None = None,
    kv_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Safely remove a specific draft .pt file and/or KV checkpoint directory inside ``drafts_dir``."""
    root = (Path(output_dir) / "vidu_s3" / "drafts").resolve()
    removed = 0
    freed = 0
    if draft_latent:
        p = Path(str(draft_latent)).resolve()
        if root in p.parents and p.is_file():
            try:
                freed += p.stat().st_size
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    if kv_dir:
        d = Path(str(kv_dir)).resolve()
        if root in d.parents and d.is_dir():
            for child in d.rglob("*"):
                if child.is_file():
                    try:
                        freed += child.stat().st_size
                        removed += 1
                    except OSError:
                        pass
            shutil.rmtree(d, ignore_errors=True)
    return {"deleted_files": removed, "freed_bytes": freed, "freed_mb": round(freed / (1024 * 1024), 1)}


def clear_draft_cache(output_dir: Path | str, *, max_age_seconds: float | None = None) -> dict[str, Any]:
    """Delete cached Vidu S3 draft latents and KV checkpoints (all, or only older than ``max_age_seconds``)."""
    root = Path(output_dir) / "vidu_s3" / "drafts"
    if not root.is_dir():
        return {"deleted_files": 0, "freed_bytes": 0, "freed_mb": 0.0}
    now = time.time()
    deleted = 0
    freed = 0
    for child in list(root.iterdir()):
        try:
            if max_age_seconds is not None and (now - child.stat().st_mtime) < max_age_seconds:
                continue
        except OSError:
            continue
        if child.is_file():
            try:
                freed += child.stat().st_size
                child.unlink(missing_ok=True)
                deleted += 1
            except OSError:
                pass
        elif child.is_dir():
            for f in child.rglob("*"):
                if f.is_file():
                    try:
                        freed += f.stat().st_size
                        deleted += 1
                    except OSError:
                        pass
            shutil.rmtree(child, ignore_errors=True)
    return {"deleted_files": deleted, "freed_bytes": freed, "freed_mb": round(freed / (1024 * 1024), 1)}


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


_IMAGE_TAG_RE = re.compile(r"<Image(\d+)>", re.IGNORECASE)
_LOCAL_TIME_RE = re.compile(r"At\s+0(?:\.0)?\s*[-–]\s*(\d+(?:\.\d+)?)\s*seconds?\b", re.IGNORECASE)


def active_references_at(
    reference_timeline: Sequence[Mapping[str, Any]] | None,
    timestamp: float,
) -> list[str]:
    """Return the active reference image paths at global ``timestamp`` seconds."""
    if not reference_timeline:
        return []
    t = float(timestamp)
    events = sorted(
        (
            (float(ev.get("start", 0.0)), [str(p).strip() for p in (ev.get("images") or ()) if str(p or "").strip()])
            for ev in reference_timeline
            if isinstance(ev, Mapping)
        ),
        key=lambda item: item[0],
    )
    active: list[str] = []
    for start, imgs in events:
        if start <= t + 1e-6:
            active = imgs[:MAX_AVATAR_ACTIVE_REFERENCES]
        else:
            break
    return active


def validate_editing_prompt(prompt: str, *, reference_count: int = 0) -> list[str]:
    """Return concise validation warnings for a Vidu S3-Editing six-section prompt."""
    text = str(prompt or "")
    warnings: list[str] = []
    missing = missing_editing_sections(text)
    if missing:
        warnings.append("missing " + ", ".join(missing))
    max_allowed = max(0, int(reference_count))
    bad_tags = sorted({int(m.group(1)) for m in _IMAGE_TAG_RE.finditer(text) if int(m.group(1)) > max_allowed or int(m.group(1)) < 1})
    if bad_tags:
        tag_str = ", ".join(f"<Image{n}>" for n in bad_tags)
        if max_allowed == 0:
            warnings.append(f"mentions {tag_str} despite 0 active reference images (TV2V)")
        else:
            warnings.append(f"mentions out-of-range reference tag(s) {tag_str} (only {max_allowed} attached)")
    return warnings


def validate_avatar_segment(prompt: str, *, duration: float, active_ref_count: int = 0) -> list[str]:
    """Return concise validation warnings for one Vidu S3-Avatar seven-section segment prompt."""
    text = str(prompt or "")
    warnings: list[str] = []
    missing = missing_avatar_sections(text)
    if missing:
        warnings.append("missing " + ", ".join(missing))
    max_allowed = max(0, int(active_ref_count))
    bad_tags = sorted({int(m.group(1)) for m in _IMAGE_TAG_RE.finditer(text) if int(m.group(1)) > max_allowed or int(m.group(1)) < 1})
    if bad_tags:
        tag_str = ", ".join(f"<Image{n}>" for n in bad_tags)
        if max_allowed == 0:
            warnings.append(f"mentions {tag_str} despite 0 active references in this beat")
        else:
            warnings.append(f"mentions out-of-range {tag_str} (only {max_allowed} active)")
    m_time = _LOCAL_TIME_RE.search(text)
    if not m_time:
        warnings.append(f"Dynamic Description should open with 'At 0.0-{duration:.1f} seconds,'")
    else:
        stated = float(m_time.group(1))
        if abs(stated - float(duration)) > 0.6:
            warnings.append(f"local time 'At 0.0-{stated:.1f}s' differs from beat length {duration:.1f}s")
    return warnings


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


def editing_chunk_time(chunk_idx: int, *, fps: int = FPS) -> float:
    """Return the starting timestamp (seconds) of causal Wan2.2 VAE latent chunk ``chunk_idx``."""
    idx = max(0, int(chunk_idx))
    if idx == 0:
        return 0.0
    # Causal 4x temporal VAE: chunk 0 = frame 0; chunk k >= 1 covers frames [1 + 4*(k-1) .. 4*k].
    return (1 + 4 * (idx - 1)) / float(fps)


def normalize_editing_timeline(
    segments_or_prompt: str | Sequence[Mapping[str, Any]],
    duration: float | None = None,
    *,
    fallback_references: Sequence[str | Path] = (),
) -> list[dict[str, Any]]:
    """Validate and normalize a Vidu S3-Editing timed segment list.

    Each returned item has ``{"time_range": [start, end], "prompt": "...", "references": [p1, p2]}``
    where ``references`` holds 0–2 image paths active solely for that segment.
    """
    clip_duration = float(duration) if duration is not None and math.isfinite(float(duration)) and float(duration) > 0 else None
    fallback_refs = [str(Path(p)) if isinstance(p, Path) else str(p).strip() for p in fallback_references if str(p or "").strip()]
    if len(fallback_refs) > MAX_EDITING_REFERENCES:
        raise ValueError(f"Vidu S3-Editing accepts at most {MAX_EDITING_REFERENCES} active reference images per segment.")

    if isinstance(segments_or_prompt, str):
        raw = segments_or_prompt.strip()
        if not raw:
            raise ValueError("Vidu S3-Editing requires a non-empty edit prompt.")
        end = round(clip_duration, 3) if clip_duration is not None else 0.0
        return [{"time_range": [0.0, end], "prompt": raw, "references": fallback_refs}]

    if not segments_or_prompt:
        raise ValueError("Add at least one timed edit segment.")

    normalized: list[EditingSegment] = []
    prev_end: float | None = None
    for idx, item in enumerate(segments_or_prompt):
        if not isinstance(item, Mapping):
            raise ValueError(f"Edit segment {idx + 1} must be an object.")
        if "time_range" in item and isinstance(item["time_range"], (list, tuple)) and len(item["time_range"]) == 2:
            start, end = float(item["time_range"][0]), float(item["time_range"][1])
        elif "start" in item and "end" in item:
            start, end = float(item["start"]), float(item["end"])
        else:
            raise ValueError(f"Edit segment {idx + 1} needs start/end or time_range.")
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Edit segment {idx + 1} has an empty prompt.")
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"Edit segment {idx + 1} has an invalid range [{start}, {end}].")
        if prev_end is not None and start < prev_end - 1e-6:
            raise ValueError(f"Edit segment {idx + 1} overlaps the previous segment.")

        raw_refs = item.get("references")
        if raw_refs is None:
            raw_refs = item.get("reference_images")
        if raw_refs is None:
            refs: tuple[str, ...] = ()
        else:
            if not isinstance(raw_refs, (list, tuple)):
                raise ValueError(f"Edit segment {idx + 1} references must be a list.")
            cleaned_refs = [str(Path(p)) if isinstance(p, Path) else str(p).strip() for p in raw_refs if str(p or "").strip()]
            if len(cleaned_refs) > MAX_EDITING_REFERENCES:
                raise ValueError(
                    f"Edit segment {idx + 1} has {len(cleaned_refs)} references; at most {MAX_EDITING_REFERENCES} are allowed per segment."
                )
            refs = tuple(cleaned_refs)

        prev_end = end
        normalized.append(EditingSegment(start, end, prompt, refs))

    if normalized[0].start > 1e-6:
        first = normalized[0]
        normalized[0] = EditingSegment(0.0, first.end, first.prompt, first.references)
    if clip_duration is not None and normalized[-1].end < clip_duration:
        tail = normalized[-1]
        normalized[-1] = EditingSegment(tail.start, clip_duration, tail.prompt, tail.references)

    out: list[dict[str, Any]] = []
    for seg in normalized:
        if clip_duration is not None and seg.start >= clip_duration:
            continue
        seg_end = min(seg.end, clip_duration) if clip_duration is not None else seg.end
        if seg_end <= seg.start:
            continue
        out.append({
            "time_range": [round(seg.start, 3), round(seg_end, 3)],
            "prompt": seg.prompt,
            "references": list(seg.references),
        })
    if not out:
        raise ValueError("Edit timeline has no segment covering the selected video range.")
    return out


def resolve_editing_segment_index(timeline: Sequence[Mapping[str, Any]], chunk_idx: int, *, fps: int = FPS) -> int:
    """Return the active segment index in ``timeline`` for latent chunk ``chunk_idx``."""
    if len(timeline) <= 1:
        return 0
    t = editing_chunk_time(chunk_idx, fps=fps)
    chosen = 0
    for idx, seg in enumerate(timeline):
        tr = seg.get("time_range") or [0.0, 0.0]
        start = float(tr[0])
        if t + 1e-6 >= start:
            chosen = idx
        else:
            break
    return chosen
