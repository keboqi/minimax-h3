"""The System page and its JSON API, outside Gradio, as Media, Image and Song are.

Provides GPU backend & VRAM monitoring, VRAM unloading, global Drama 3 serving settings,
session-scoped temporary Gemini API key management, local project management, remote
project import, 30s-cached local model readiness, engine capabilities, and maintenance.
The Gradio view stays built but unseen for published API and contract tests.
"""

from __future__ import annotations

from contextlib import contextmanager

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import threading
from threading import RLock
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlencode
import uuid

from fastapi import Body, FastAPI, Request
import httpx

import h3_models
from h3_app.capabilities import ENGINES
from h3_app.backend_actions import backend_action, endpoint_label
from h3_app.jobs import JOBS, JobCancelled
from h3_app.drama3.serving.config import (
    BACKEND_CHOICES,
    BACKEND_DRAMA3_SERVE,
    apply_drama3_settings_update,
    describe_drama3_settings,
    load_drama3_settings,
    model_choices_for_backend,
)
from h3_app.errors import H3Error
from h3_app.llm import basalt as llm_basalt, config as llm_config, decisions, gemini
from h3_app.project_transfer import (
    CONFLICT_MODES,
    KIND_LABELS,
    PROJECT_KINDS,
    build_auth_headers,
    clear_local_project_history_takes,
    clear_local_projects_history_takes,
    delete_local_project,
    fetch_remote_projects,
    format_import_summary_headline,
    import_remote_projects,
    list_local_projects,
    normalize_server_url,
    normalize_storyboard_takes,
    parse_clear_takes_request,
    rename_local_project,
    resolve_project_thumbnail,
)
from h3_gpu import (
    CPU_ONLY_MESSAGE,
    is_a100,
    is_cpu_only,
    local_gpu_summary,
    runtime_capabilities,
)
from h3_app.project_transfer import tailscale
from h3_app.project_transfer.remote import (
    TransferCancelToken,
    apply_transfer_result_to_item,
    build_transfer_progress_items,
    push_remote_projects,
)

from ..job_admission import execute_accepted
from ..page_fields import plain
from ..page_routes import (
    IMMUTABLE_MEDIA_CACHE,
    conditional_response,
    file_response,
    file_version,
    install_static_page,
    not_found,
    owner_of,
    session_of,
)
from ..page_runs import Run, Runs, guarded

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {"app.js": "application/javascript", "app.css": "text/css"}
ROUTE = "/system"
API = f"{ROUTE}/api"

UNLOAD, SCAN, IMPORT, MODELS_OP = "unload", "scan", "import", "models"
BUSY = {
    UNLOAD: "A VRAM release is already running.",
    SCAN: "A historical media scan is already running.",
    IMPORT: "A project import is already running.",
    MODELS_OP: "A model download is already running.",
}
MODEL_CACHE_TTL = 30.0
_TASK_DISPLAY = {"TTS": "Soundstage", "Dub": "Dubbing"}
_KIND_ORDER = {kind: index for index, kind in enumerate(PROJECT_KINDS)}
_FAMILY_PREFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Drama 3", ("drama3_",)),
    ("LTX 2.5", ("ltx25_",)),
    ("Qwen Image 2.1", ("qwen_image21_",)),
    ("FLUX 3", ("flux3_",)),
    ("MOSS-Image", ("moss_image_",)),
    ("Fibo 2.0", ("fibo2_",)),
    ("Ming-Image 0.2 Design-Layer", ("ming_image_layer_",)),
    ("Ming-Image 0.2 Design", ("ming_image_",)),
    ("Nemotron-Labs-Image 30B", ("nemotron_image_",)),
    ("Ideogram 4.6 Dev", ("ideogram46_",)),
    ("Music 3", ("music3_",)),
    ("YuE2", ("yue2_",)),
    ("ACE Music V1 Flash", ("ace_music_flash_",)),
    ("SeedVR2", ("seedvr2_",)),
    ("Soundstage / Remake", ("soundstage_", "remake_", "face_")),
    ("RelayVSR", ("relayvsr_",)),
    ("ReCaVSR", ("recavsr_",)),
    ("Kandinsky 6.0 VSR", ("kandinsky_vsr_",)),
    ("Kandinsky ImageSR 2.0", ("kandinsky_imagesr_",)),
    ("Local LLM (Basalt)", ("basalt_",)),
)
_FAMILY_ORDER = (
    "MiniMax H3",
    "Local LLM (Basalt)",
    "Drama 3",
    "Fish Audio S2-Pro",
    "ZONOS3-Small",
    "Qwen VoiceDesign / Stable Audio",
    "Podcast (Haru)",
    "Podcast (AmphionLive)",
    "Podcast (Fish Realtime1-Mini)",
    "Vidu S3",
    "Dubbing",
    "Dubbing (Lip-Sync)",
    "LTX 2.5",
    "Qwen Image 2.1",
    "FLUX 3",
    "MOSS-Image",
    "Fibo 2.0",
    "Ming-Image 0.2 Design-Layer",
    "Ming-Image 0.2 Design",
    "Nemotron-Labs-Image 30B",
    "Ideogram 4.6 Dev",
    "Unlimited-SVG",
    "Kandinsky3D",
    "Music 3",
    "YuE2",
    "ACE Music V1 Flash",
    "SeedVR2",
    "Soundstage / Remake",
    "RelayVSR",
    "ReCaVSR",
    "Kandinsky 6.0 VSR",
    "Kandinsky ImageSR 2.0",
)
_VRAM_FREE_RE = re.compile(r"([\d.]+)\s*/\s*([\d.]+)\s*GiB VRAM free")
_VRAM_TOTAL_RE = re.compile(r"([\d.]+)\s*GiB VRAM")
_PROFILE_RE = re.compile(r"^\*\*(.+?)\*\*\s*(?:[·|:]\s*)?(.*)$")
_DRAMA3_ERROR_MARKER = "\n\n**Could not apply change:** "
_BACKEND_DESC = {
    BACKEND_DRAMA3_SERVE: (
        "Fast start · Parallel",
        "Unified single-process h3-serve PyTorch/Triton engine for Drama 3 NVFP4 / FP8 with fast bulk loading, prefix caching, and continuous batching.",
    ),
}
_REMOTE_THUMB_MAX_BYTES = 2 * 1024 * 1024
_ALLOWED_THUMB_MIMES = frozenset({"image/webp", "image/jpeg", "image/png"})
_MAX_REMOTE_TARGETS_PER_OWNER = 8
_RemoteTarget = tuple[str, dict[str, str], str | None]

RUNTIME_UNIFIED = "h3_serve"
RUNTIME_TELA = "tela"
RUNTIME_COMFYUI = "comfyui"
RUNTIME_SELFHOST = "selfhost"
RUNTIME_CLOUD = "cloud"

RUNTIME_LABELS: dict[str, str] = {
    RUNTIME_UNIFIED: "Unified h3-serve",
    RUNTIME_TELA: "Tela",
    RUNTIME_COMFYUI: "ComfyUI",
    RUNTIME_SELFHOST: "Self-hosted",
    RUNTIME_CLOUD: "Cloud API",
}

_TELA_MODEL_FAMILIES = frozenset({
    "MiniMax H3",
    "Ideogram 4.6 Dev",
    "RelayVSR",
    "SeedVR2",
})
_TELA_MODEL_KEY_PREFIXES = ("remake_",)
_TELA_ENGINE_IDS = frozenset({
    "h3",
    "storyboard",
    "remake",
    "ideogram46",
})
_TELA_MODE_META: dict[str, tuple[str, str]] = {
    "auto": (
        "Recommended",
        "Auto-routes compatible MiniMax H3, Storyboard, Viggle Remake, Ideogram 4.6, H3-Image, and VSR jobs to Tela on RTX PRO 6000 (sm_120) with ComfyUI fallback.",
    ),
    "tela": (
        "Native sm_120",
        "Prefer the Tela CUDA sidecar; surfaces an explicit compatibility notice when a job requires ComfyUI-only features.",
    ),
    "comfyui": (
        "Workflows only",
        "Route all video, image, and upscaling jobs to ComfyUI and keep Tela idle (releases any loaded Tela VRAM).",
    ),
}

_UNIFIED_FAMILIES = frozenset({
    "Drama 3",
    "Fish Audio S2-Pro",
    "ZONOS3-Small",
    "Qwen VoiceDesign / Stable Audio",
    "Podcast (Haru)",
    "Podcast (AmphionLive)",
    "Podcast (Fish Realtime1-Mini)",
    "Dubbing",
    "Unlimited-SVG",
    "Kandinsky ImageSR 2.0",
    "Kandinsky3D",
})
_SELFHOST_FAMILIES = frozenset({
    "Local LLM (Basalt)",
    "Vidu S3",
    "Dubbing (Lip-Sync)",
})
_UNIFIED_KEY_PREFIXES = (
    "soundstage_sam31",
    "soundstage_depthpro2_",
    "soundstage_moge3_",
)
_SELFHOST_KEYS = frozenset({
    "dubbing_audio_separator",
    "dubbing_align",
})

_ENGINE_RUNTIME: dict[str, str] = {
    # Unified h3-serve engines
    "drama3": RUNTIME_UNIFIED,
    "podcast": RUNTIME_UNIFIED,
    "dub": RUNTIME_UNIFIED,
    # ComfyUI workflow engines
    "h3": RUNTIME_COMFYUI,
    "ltx": RUNTIME_COMFYUI,
    "qwen": RUNTIME_COMFYUI,
    "flux3": RUNTIME_COMFYUI,
    "moss_image": RUNTIME_COMFYUI,
    "fibo2": RUNTIME_COMFYUI,
    "ming_image": RUNTIME_COMFYUI,
    "nemotron_image": RUNTIME_COMFYUI,
    "ideogram46": RUNTIME_COMFYUI,
    "music": RUNTIME_COMFYUI,
    "yue2": RUNTIME_COMFYUI,
    "ace_music_flash": RUNTIME_COMFYUI,
    "remake": RUNTIME_COMFYUI,
    "storyboard": RUNTIME_COMFYUI,
    # Self-hosted dedicated workers
    "avatar": RUNTIME_SELFHOST,
    # Cloud API engines
    "gpt_image": RUNTIME_CLOUD,
    "nano_banana": RUNTIME_CLOUD,
    "mai_image": RUNTIME_CLOUD,
}

_SERVE_RUNNER_CATALOG: tuple[dict[str, str], ...] = (
    # Speech & Audio
    {"kind": "drama3", "label": "Drama 3", "group": "Speech & Audio", "detail": "NVFP4 / FP8 multi-speaker TTS & sound effects"},
    {"kind": "s2pro", "label": "Fish Audio S2-Pro", "group": "Speech & Audio", "detail": "Zero-shot voice cloning & expressive TTS"},
    {"kind": "zonos3", "label": "ZONOS3-Small", "group": "Speech & Audio", "detail": "Native NVFP4 / Q8 / BF16 audio-language omni"},
    {"kind": "qwen_voice", "label": "Qwen3-TTS VoiceDesign", "group": "Speech & Audio", "detail": "Prompt-guided synthetic voice design"},
    {"kind": "stable_audio3", "label": "Stable Audio 3", "group": "Speech & Audio", "detail": "Text-to-SFX and ambient audio generation"},
    {"kind": "voice_isolator", "label": "Voice Isolator v1.5", "group": "Speech & Audio", "detail": "Inworld speech denoising & isolation"},
    {"kind": "sr_corrnet", "label": "SR-CorrNet", "group": "Speech & Audio", "detail": "Single-channel speaker separation"},
    {"kind": "wespeaker", "label": "WeSpeaker ResNet34", "group": "Speech & Audio", "detail": "Speaker embeddings & voice matching"},
    # ASR & Translation
    {"kind": "qwen_asr", "label": "Qwen3-ASR 1.7B", "group": "ASR & Translation", "detail": "Multilingual speech transcription"},
    {"kind": "qwen_aligner", "label": "Qwen3-ForcedAligner", "group": "ASR & Translation", "detail": "Word-level timestamp alignment"},
    {"kind": "cohere_transcribe", "label": "Cohere Transcribe 2.0", "group": "ASR & Translation", "detail": "High-accuracy multilingual ASR"},
    {"kind": "nemotron_transcribe", "label": "Nemotron 3.5 Transcribe", "group": "ASR & Translation", "detail": "30B-A4B NVFP4 ASR"},
    {"kind": "nemotron_diar", "label": "Nemotron 3 Diarization", "group": "ASR & Translation", "detail": "Multi-speaker diarization"},
    {"kind": "moss", "label": "MOSS-Transcribe-Diarize", "group": "ASR & Translation", "detail": "Joint transcription & diarization"},
    {"kind": "hymt2", "label": "Hy-MT2 1.8B", "group": "ASR & Translation", "detail": "Fast local subtitle & dialogue translation"},
    # Duplex & Podcast
    {"kind": "haru", "label": "Haru Duplex", "group": "Duplex & Podcast", "detail": "122B NVFP4 / 4B conversational podcast engine"},
    {"kind": "amphion_live", "label": "AmphionLive 1.0", "group": "Duplex & Podcast", "detail": "Full-duplex RNNT ASR + live talker"},
    {"kind": "fish_realtime", "label": "Fish Realtime1-Mini", "group": "Duplex & Podcast", "detail": "Real-time thinker + ATD podcast engine"},
    {"kind": "minicpm_o", "label": "MiniCPM-o 5.5", "group": "Duplex & Podcast", "detail": "NVFP4 omni full-duplex vision + audio + zero-ONNX Token2wav"},
    # Vision, Geometry & Vector
    {"kind": "kandinsky_imagesr", "label": "Kandinsky ImageSR 2.0", "group": "Vision & Geometry", "detail": "4B & Flash super-resolution"},
    {"kind": "kandinsky3d_geo", "label": "Kandinsky3D Geometry", "group": "Vision & Geometry", "detail": "Two-stage Image-to-3D watertight GLB mesh"},
    {"kind": "kandinsky3d_tex", "label": "Kandinsky3D PBR Texture", "group": "Vision & Geometry", "detail": "Six-view CogView4 PBR albedo & metallic-roughness baking"},
    {"kind": "sam31", "label": "SAM 3.1", "group": "Vision & Geometry", "detail": "Multiplex segmentation & mask regions"},
    {"kind": "depth_pro2", "label": "Depth Pro 2", "group": "Vision & Geometry", "detail": "Metric depth & focal estimation"},
    {"kind": "moge3", "label": "MoGe-3", "group": "Vision & Geometry", "detail": "Surface normal & 3D geometry"},
    {"kind": "unlimited_svg", "label": "Unlimited-SVG", "group": "Vision & Geometry", "detail": "Vector SVG generation"},
)


def model_family(key: str) -> str:
    """Classify a ``MODEL_SPECS`` key under its user-facing engine family."""
    for family, prefixes in _FAMILY_PREFIXES:
        if key.startswith(prefixes):
            return family
    return "MiniMax H3"


def model_runtime(key: str, family: str | None = None) -> str:
    """Classify a model key / family into its serving runtime tier."""
    if key in _SELFHOST_KEYS:
        return RUNTIME_SELFHOST
    if key.startswith(_UNIFIED_KEY_PREFIXES):
        return RUNTIME_UNIFIED
    resolved_family = family or model_family(key)
    if resolved_family in _SELFHOST_FAMILIES:
        return RUNTIME_SELFHOST
    if resolved_family in _UNIFIED_FAMILIES:
        return RUNTIME_UNIFIED
    return RUNTIME_COMFYUI


def model_supports_tela(key: str, family: str | None = None) -> bool:
    """Return True when a ComfyUI-hosted model checkpoint is also accelerated by the Tela sidecar."""
    if model_runtime(key, family) != RUNTIME_COMFYUI:
        return False
    if key.startswith(_TELA_MODEL_KEY_PREFIXES):
        return True
    resolved_family = family or model_family(key)
    return resolved_family in _TELA_MODEL_FAMILIES


def _snapshot_dir_size(path: Path) -> int:
    """Count regular non-symlink file sizes inside a snapshot model directory."""
    total = 0
    for folder, _dirs, files in os.walk(path):
        for name in files:
            file_path = os.path.join(folder, name)
            if not os.path.islink(file_path):
                try:
                    total += os.path.getsize(file_path)
                except OSError:
                    continue
    return total


def _remove_snapshot_dirs(
    root: Path,
    snapshot_specs: Mapping[str, Any],
    keys: Sequence[str],
) -> dict[str, Any]:
    resolved_root = root.resolve()
    removed: list[str] = []
    absent: list[str] = []
    bytes_freed = 0
    for key in dict.fromkeys(keys):
        spec = snapshot_specs[key]
        snap_path = Path(spec.path(root))
        resolved_snap = snap_path.resolve()
        if resolved_snap == resolved_root or not resolved_snap.is_relative_to(resolved_root):
            raise H3Error(f"Snapshot model path escapes models directory: {key}")
        if not snap_path.exists():
            absent.append(key)
            continue
        size = _snapshot_dir_size(snap_path) if snap_path.is_dir() else 0
        if snap_path.is_symlink() or snap_path.is_file():
            snap_path.unlink(missing_ok=True)
        else:
            shutil.rmtree(snap_path)
        removed.append(key)
        bytes_freed += size
    return {
        "removed": removed,
        "removed_count": len(removed),
        "absent": absent,
        "absent_count": len(absent),
        "bytes_freed": bytes_freed,
        "message": (
            f"Removed {len(removed)} model(s) ({bytes_freed / 1024**3:.2f} GiB freed)."
            if removed
            else "No downloaded models matched."
        ),
    }


def _merge_removal_outcomes(
    file_outcome: dict[str, Any] | None,
    snap_outcome: dict[str, Any] | None,
) -> dict[str, Any]:
    if file_outcome is None and snap_outcome is None:
        return {
            "removed": [],
            "removed_count": 0,
            "absent": [],
            "absent_count": 0,
            "bytes_freed": 0,
            "message": "No downloaded models matched.",
        }
    if snap_outcome is None:
        return dict(file_outcome or {})
    if file_outcome is None:
        return dict(snap_outcome)
    removed = list(file_outcome.get("removed", ())) + list(snap_outcome.get("removed", ()))
    absent = list(file_outcome.get("absent", ())) + list(snap_outcome.get("absent", ()))
    bytes_freed = int(file_outcome.get("bytes_freed", 0)) + int(snap_outcome.get("bytes_freed", 0))
    return {
        **file_outcome,
        "removed": removed,
        "removed_count": len(removed),
        "absent": absent,
        "absent_count": len(absent),
        "bytes_freed": bytes_freed,
        "message": (
            f"Removed {len(removed)} model(s) ({bytes_freed / 1024**3:.2f} GiB freed)."
            if removed
            else (file_outcome.get("message") or "No downloaded models matched.")
        ),
    }


def engine_entries() -> list[dict[str, Any]]:
    """Return structured engine capability descriptors matching ``h3_app.capabilities.ENGINES``."""
    items: list[dict[str, Any]] = []
    for engine in ENGINES:
        tasks = [_TASK_DISPLAY.get(task, task) for task in engine.tasks]
        if "Video" in engine.tasks:
            group = "video"
        elif "Image" in engine.tasks:
            group = "image"
        elif "Audio / Music" in engine.tasks:
            group = "audio"
        else:
            group = "production"
        runtime = _ENGINE_RUNTIME.get(engine.id, RUNTIME_COMFYUI)
        items.append(
            {
                "id": engine.id,
                "label": engine.label,
                "tasks": tasks,
                "tasks_display": " · ".join(tasks),
                "group": group,
                "runtime": runtime,
                "runtime_label": RUNTIME_LABELS.get(runtime, runtime),
                "tela_supported": engine.id in _TELA_ENGINE_IDS,
                "description": engine.description,
            }
        )
    return items


def _cap_value(raw: str | None) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return "—"
    if cleaned.lower() in {"available", "unavailable"}:
        return cleaned.capitalize()
    return cleaned


_CAPABILITY_KEYS = frozenset({"sparse", "dense", "memory", "firstblockcache", "easycache"})
_COMFY_DEVICE_PREFIX_RE = re.compile(r"^(?:cuda|rocm|mps|xpu|cpu)(?::\d+)?\s+", re.IGNORECASE)
_COMFY_ALLOCATOR_SUFFIX_RE = re.compile(r"\s*:\s*[^:]+$")


def _clean_gpu_name(raw_name: str) -> str:
    """Normalize ComfyUI device strings like ``cuda:0 NVIDIA B200 : cudaMallocAsync``."""
    name = str(raw_name or "").strip()
    if not name:
        return "unknown GPU"
    match = _COMFY_DEVICE_PREFIX_RE.match(name)
    if match:
        stripped = name[match.end() :].strip()
        stripped = _COMFY_ALLOCATOR_SUFFIX_RE.sub("", stripped).strip()
        if stripped:
            return stripped
    return name


def parse_backend_status(detail: str, *, cpu_only: bool | None = None) -> dict[str, Any]:
    """Parse ``backend_status()`` text into structured GPU, VRAM, capability and profile fields."""
    raw = str(detail or "").strip()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    first = lines[0] if lines else ""
    is_local_studio_mode = first.startswith("Local Studio")
    if is_local_studio_mode:
        headline = first.split(" — ", 1)[0]
        parts = [part.strip() for part in headline.split(" · ") if part.strip()]
        gpu = None
        for part in parts[1:]:
            if "GiB VRAM" in part or part.lower().startswith("no local cuda gpu"):
                continue
            gpu = _clean_gpu_name(part)
            break
        vram: dict[str, Any] | None = None
        free_match = _VRAM_FREE_RE.search(headline)
        if free_match:
            free_gib = float(free_match.group(1))
            total_gib = float(free_match.group(2))
            used_gib = max(0.0, round(total_gib - free_gib, 1))
            vram = {
                "free_gib": free_gib,
                "total_gib": total_gib,
                "used_gib": used_gib,
                "used_pct": round((used_gib / total_gib) * 100.0, 1) if total_gib > 0 else 0.0,
            }
        else:
            total_match = _VRAM_TOTAL_RE.search(headline)
            if total_match:
                total_gib = float(total_match.group(1))
                vram = {"free_gib": None, "total_gib": total_gib, "used_gib": None, "used_pct": None}
        return {
            "mode": "local_studio",
            "status_label": "Local Studio",
            "headline": headline,
            "message": raw,
            "gpu": gpu,
            "vram": vram,
            "can_open_comfyui": False,
            "can_unload_vram": gpu is not None,
            "capabilities": [
                {"label": "ComfyUI", "value": "Not attached"},
                {"label": "Memory profile", "value": "Local GPU workers" if gpu else "CPU only"},
            ],
            "profiles": [],
            "raw": raw,
        }

    is_local_gpu_workshop = first.startswith("Workshop + Local GPU")
    is_cpu = (
        first.startswith(("CPU Workshop", "CPU UI preview", "Workshop + Local GPU"))
        or (is_cpu_only() if cpu_only is None else bool(cpu_only))
    )

    if is_cpu:
        return {
            "mode": "workshop",
            "status_label": "Workshop · Local GPU" if is_local_gpu_workshop else "CPU Workshop",
            "headline": (
                first.split(" — ", 1)[0]
                if is_local_gpu_workshop
                else "CPU Workshop · No GPU backend attached"
            ),
            "message": raw or CPU_ONLY_MESSAGE,
            "gpu": None,
            "vram": None,
            "can_open_comfyui": False,
            "can_unload_vram": is_local_gpu_workshop,
            "capabilities": [
                {"label": "Sparse attention", "value": "—"},
                {"label": "Dense attention", "value": "—"},
                {"label": "Memory profile", "value": "Local GPU assist" if is_local_gpu_workshop else "CPU only"},
                {"label": "FirstBlockCache", "value": "Unavailable"},
                {"label": "EasyCache", "value": "Unavailable"},
                {"label": "H3 Accelerator", "value": "Unavailable"},
                {"label": "Spectrum accelerator", "value": "Unavailable"},
            ],
            "profiles": [],
            "raw": raw,
        }

    if first.startswith("Connected"):
        parts = [part.strip() for part in first.split(" · ") if part.strip()]
        gpu = "unknown GPU"
        gpu_part_index: int | None = None
        for idx, part in enumerate(parts[1:], start=1):
            if "GiB VRAM" in part:
                continue
            if ":" in part and part.split(":", 1)[0].strip().lower() in _CAPABILITY_KEYS:
                continue
            gpu = _clean_gpu_name(part)
            gpu_part_index = idx
            break

        vram: dict[str, Any] | None = None
        free_match = _VRAM_FREE_RE.search(first)
        if free_match:
            free_gib = float(free_match.group(1))
            total_gib = float(free_match.group(2))
            used_gib = max(0.0, round(total_gib - free_gib, 1))
            used_pct = round((used_gib / total_gib) * 100.0, 1) if total_gib > 0 else 0.0
            vram = {
                "free_gib": free_gib,
                "total_gib": total_gib,
                "used_gib": used_gib,
                "used_pct": used_pct,
            }
        else:
            total_match = _VRAM_TOTAL_RE.search(first)
            if total_match:
                vram = {
                    "free_gib": None,
                    "total_gib": float(total_match.group(1)),
                    "used_gib": None,
                    "used_pct": None,
                }

        kv: dict[str, str] = {}
        for idx, part in enumerate(parts[1:], start=1):
            if idx == gpu_part_index:
                continue
            if ":" in part:
                k, v = part.split(":", 1)
                kv[k.strip().lower()] = v.strip()

        accelerator = "Unavailable"
        spectrum = "Unavailable"
        profiles: list[dict[str, str]] = []
        for line in lines[1:]:
            match = _PROFILE_RE.match(line)
            if match:
                name = match.group(1).strip()
                info = match.group(2).replace("`", "").strip()
                if name.lower() == "h3 accelerator":
                    accelerator = _cap_value(info)
                elif name.lower() == "spectrum accelerator":
                    spectrum = _cap_value(info)
                else:
                    profiles.append({"name": name, "detail": info})
            else:
                profiles.append({"name": "Diagnostic", "detail": line.replace("`", "")})

        capabilities = [
            {"label": "Sparse attention", "value": _cap_value(kv.get("sparse"))},
            {"label": "Dense attention", "value": _cap_value(kv.get("dense"))},
            {"label": "Memory profile", "value": _cap_value(kv.get("memory"))},
            {"label": "FirstBlockCache", "value": _cap_value(kv.get("firstblockcache"))},
            {"label": "EasyCache", "value": _cap_value(kv.get("easycache"))},
            {"label": "H3 Accelerator", "value": accelerator},
            {"label": "Spectrum accelerator", "value": spectrum},
        ]
        return {
            "mode": "studio",
            "status_label": "Ready",
            "headline": f"Connected · {gpu}",
            "message": first,
            "gpu": gpu,
            "vram": vram,
            "can_open_comfyui": True,
            "can_unload_vram": True,
            "capabilities": capabilities,
            "profiles": profiles,
            "raw": raw,
        }

    return {
        "mode": "attention",
        "status_label": "Backend needs attention",
        "headline": first or "Backend unavailable",
        "message": raw or "Backend unavailable",
        "gpu": None,
        "vram": None,
        "can_open_comfyui": True,
        "can_unload_vram": False,
        "capabilities": [
            {"label": "Sparse attention", "value": "—"},
            {"label": "Dense attention", "value": "—"},
            {"label": "Memory profile", "value": "—"},
            {"label": "FirstBlockCache", "value": "Unavailable"},
            {"label": "EasyCache", "value": "Unavailable"},
            {"label": "H3 Accelerator", "value": "Unavailable"},
            {"label": "Spectrum accelerator", "value": "Unavailable"},
        ],
        "profiles": [],
        "raw": raw,
    }


def _project_entries(
    items: Sequence[Mapping[str, Any]], *, remote_token: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Format a listing in source order. Only local listings omit the remote token."""
    remote = remote_token is not None
    route = "remote/thumbnail" if remote else "thumbnail"
    counts = {"all": len(items), **{kind: 0 for kind in PROJECT_KINDS}}
    projects = []
    for item in items:
        kind = str(item.get("kind") or "")
        if remote or kind in counts:
            counts[kind] = counts.get(kind, 0) + 1
        entry = {**item, "kind_label": KIND_LABELS.get(kind, kind.title())}
        if item.get("has_thumbnail") and item.get("id") and (not remote or remote_token):
            params = {"token": remote_token} if remote_token else {}
            params.update(kind=kind, id=str(item["id"]))
            version = str(item.get("thumb_version") or "").strip()
            if version:
                params["v"] = version
            entry["thumbnail_url"] = f"{API}/projects/{route}?{urlencode(params)}"
        projects.append(entry)
    return projects, counts


def _fetch_remote_thumbnail(
    target: _RemoteTarget, kind: str, project_id: str, version: str
) -> tuple[bytes, str]:
    base_url, headers, proxy = target
    params = {"kind": kind, "id": project_id}
    if version:
        params["v"] = version
    try:
        with httpx.Client(timeout=8.0, **tailscale.http_client_options(proxy)) as client:
            with client.stream(
                "GET", f"{base_url}/api/projects/transfer/thumbnail", params=params, headers=headers
            ) as response:
                mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if response.status_code != 200 or mime not in _ALLOWED_THUMB_MIMES:
                    raise not_found()
                content = bytearray()
                for chunk in response.iter_bytes():
                    if len(content) + len(chunk) > _REMOTE_THUMB_MAX_BYTES:
                        raise not_found()
                    content.extend(chunk)
    except httpx.HTTPError as exc:
        raise not_found() from exc
    if not content:
        raise not_found()
    return bytes(content), mime


def _format_import_summary(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No projects were imported."
    return f"{format_import_summary_headline(results)}."


@dataclass(frozen=True)
class SystemPageServices:
    """Application services consumed by the standalone System page."""

    backend_status: Callable[[], str]
    unload_all_models: Callable[[], tuple[str, str]]
    store: Any
    runtime_config: Callable[[], Any]
    index: Callable[[], Any] | None = None
    model_specs: Mapping[str, Any] = ()  # type: ignore[assignment]
    snapshot_specs: Mapping[str, Any] = ()  # type: ignore[assignment]
    models_root: Callable[[], Path] = lambda: Path("models")
    on_changed: Callable[[], None] | None = None
    api_get: Callable[..., Any] | None = None
    api_post: Callable[..., Any] | None = None
    model_manager: Any = None
    model_groups: Mapping[str, Sequence[str]] | None = None
    model_presets: Mapping[str, Sequence[str]] | None = None
    serve_manager: Callable[[], Any] | None = None
    tela_server: Callable[[], Any] | None = None
    backend_snapshot: Callable | None = None


@dataclass
class SystemRun(Run):
    """Long System operation (unload, scan, project import, model download) exposed to polling."""

    results: list[dict[str, Any]] | None = None
    backend: dict[str, Any] | None = None
    direction: str | None = None
    peer_id: str | None = None
    url: str | None = None
    progress: float | None = None
    items: list[dict[str, Any]] | None = None
    failed: list[str] | None = None
    cancel: TransferCancelToken | None = field(default=None, repr=False, compare=False)

    def public(self, scene_id=None) -> dict[str, Any]:
        items_snapshot = [dict(item) for item in self.items] if self.items is not None else None
        return {
            **super().public(scene_id),
            "results": self.results,
            "backend": self.backend,
            "direction": self.direction,
            "peer_id": self.peer_id,
            "url": self.url,
            "progress": self.progress,
            "items": items_snapshot,
            "failed": list(self.failed) if self.failed is not None else None,
        }


class SystemPageState:
    """Server-side state and actions for ``/system/``."""

    @classmethod
    def from_bootstrap(
        cls,
        catalog,
        services,
        *,
        store,
        index: Callable[[], Any] | None,
        model_specs: Mapping[str, Any],
        snapshot_specs: Mapping[str, Any] = (),
        model_manager: Any = None,
        model_groups: Mapping[str, Sequence[str]] | None = None,
        model_presets: Mapping[str, Sequence[str]] | None = None,
        on_changed: Callable[[], None] | None = None,
    ) -> SystemPageState:
        runtime_fn = getattr(services.engine_deps, "runtime_config", None)
        if runtime_fn is None:
            def runtime_fn():
                return None
        return cls(
            SystemPageServices(
                backend_status=services.backend_status,
                backend_snapshot=getattr(services, "backend_snapshot", None),
                unload_all_models=services.unload_all_models,
                store=store,
                runtime_config=runtime_fn,
                index=index,
                model_specs=model_specs,
                snapshot_specs=snapshot_specs,
                models_root=lambda: catalog.COMFY_DIR / "models",
                on_changed=on_changed,
                api_get=getattr(services, "api_get", None),
                api_post=getattr(services, "api_post", None),
                model_manager=model_manager,
                model_groups=model_groups,
                model_presets=model_presets,
            )
        )

    def __init__(self, services: SystemPageServices):
        self.services = services
        self.lock = RLock()
        self._models_cache: dict[str, Any] | None = None
        self._models_checked_at = 0.0
        self._model_review: tuple[str, Any] | None = None
        self._managed_meta_cache: dict[str, Any] | None = None
        self._remote_targets: dict[str, dict[str, _RemoteTarget]] = {}

    def backend(self) -> dict[str, Any]:
        from h3_app.gpu_runtime import worker_states

        snapshot = self.services.backend_snapshot
        data = dict(snapshot()) if snapshot else parse_backend_status(self.services.backend_status())
        if data["gpu"]:
            data["gpu"] = _clean_gpu_name(data["gpu"])
        return {**data, "workers": worker_states()}

    def _resolve_serve_manager(self):
        if self.services.serve_manager is not None:
            return self.services.serve_manager()
        from h3_app.serve.client import active_h3_serve

        return active_h3_serve()

    def _resolve_tela_server(self):
        if self.services.tela_server is not None:
            return self.services.tela_server()
        from h3_app.tela_sidecar import active_tela_server

        return active_tela_server()

    def tela_status(self) -> dict[str, Any]:
        """Inspect live Tela hybrid sidecar state and H3 backend mode without auto-starting it."""
        from h3_app.tela_sidecar import (
            DEFAULT_TELA_PORT,
            H3_BACKEND_CHOICES,
            H3_BACKEND_COMFYUI,
            TELA_CAPABILITIES,
            TELA_VERSION,
            bundled_tela_archive_is_available,
            get_h3_backend_mode,
            tela_binary_exists,
            tela_hardware_available,
            tela_routing_enabled,
        )

        runtime = self.services.runtime_config()
        cpu_only = is_cpu_only()
        mode = get_h3_backend_mode(runtime)
        mode_labels = {val: label for label, val in H3_BACKEND_CHOICES}
        mode_label = mode_labels.get(mode, mode.title())

        if runtime is not None:
            hw_avail, hw_reason = tela_hardware_available(runtime)
            routing_on, routing_reason = tela_routing_enabled(runtime)
            binary_installed = tela_binary_exists(runtime)
            bundled_available = bundled_tela_archive_is_available(runtime)
        else:
            hw_avail, hw_reason = False, "Runtime configuration unavailable"
            routing_on, routing_reason = False, hw_reason
            binary_installed = False
            bundled_available = False

        raw_port = os.environ.get("H3_TELA_PORT", "").strip()
        try:
            port = int(raw_port) if raw_port else int(DEFAULT_TELA_PORT)
        except ValueError:
            port = int(DEFAULT_TELA_PORT)
        base_url = f"http://127.0.0.1:{port}"

        srv = self._resolve_tela_server()
        health = None
        is_running = False
        vram_loaded = False
        jobs_in_progress = jobs_queued = 0
        if srv is not None:
            port = int(getattr(srv, "port", port) or port)
            base_url = str(getattr(srv, "base_url", base_url) or base_url)
            if srv.running():
                is_running = True
                health = srv.health(timeout=1.0)
                if isinstance(health, dict):
                    vram_loaded = bool(health.get("vram_loaded", False))
                    jobs_in_progress = int(health.get("jobs_in_progress", 0) or 0)
                    jobs_queued = int(health.get("jobs_queued", 0) or 0)

        if cpu_only:
            state = "disabled"
            state_label = "Disabled (CPU Workshop)"
        elif is_running and (not health or "jobs_in_progress" not in health):
            state, state_label = "unreachable", "Health unavailable"
        elif is_running:
            if jobs_in_progress or jobs_queued:
                state = "running"
                state_label = f"Running ({jobs_in_progress} active, {jobs_queued} queued)"
            elif vram_loaded:
                state = "running"
                state_label = "Running (VRAM loaded)"
            else:
                state = "idle"
                state_label = "Running (VRAM free)"
        elif mode == H3_BACKEND_COMFYUI:
            state = "bypassed"
            state_label = "Bypassed (ComfyUI mode)"
        elif not hw_avail and not routing_on:
            state = "unavailable"
            state_label = "Unavailable"
        else:
            state = "standby"
            state_label = "Standby (starts on demand)"

        controllable = state in {"running", "idle"} and not (jobs_in_progress or jobs_queued)
        modes = [
            {
                "id": val,
                "label": label,
                "badge": _TELA_MODE_META.get(val, ("", ""))[0],
                "description": _TELA_MODE_META.get(val, ("", ""))[1],
            }
            for label, val in H3_BACKEND_CHOICES
        ]

        return {
            "engine": "tela",
            "version": TELA_VERSION,
            "mode": mode,
            "mode_label": mode_label,
            "modes": modes,
            "state": state,
            "state_label": state_label,
            "port": port,
            "base_url": base_url,
            "cpu_only": cpu_only,
            "hardware_available": hw_avail,
            "hardware_reason": hw_reason,
            "routing_enabled": routing_on,
            "routing_reason": routing_reason,
            "binary_installed": binary_installed,
            "bundled_available": bundled_available,
            "running": is_running,
            "vram_loaded": vram_loaded,
            "jobs_in_progress": jobs_in_progress,
            "jobs_queued": jobs_queued,
            "ownership": "managed" if is_running else "none",
            "activity": jobs_in_progress if health else None,
            "last_error": state_label if state == "unreachable" else None,
            "actions": (["free", "stop"] if vram_loaded else ["stop"]) if controllable else [],
            "can_control": controllable,
            "can_free_vram": controllable and vram_loaded,
            "capabilities": {k: list(v) for k, v in TELA_CAPABILITIES.items()},
        }

    def update_tela_mode(self, mode: str) -> dict[str, Any]:
        """Switch the shared H3 / Tela execution backend preference (`auto`, `tela`, or `comfyui`)."""
        from h3_app.tela_sidecar import H3_BACKEND_CHOICES, set_h3_backend_mode

        chosen = set_h3_backend_mode(mode, runtime=self.services.runtime_config())
        if self.services.on_changed is not None:
            self.services.on_changed()
        labels = {val: label for label, val in H3_BACKEND_CHOICES}
        label = labels.get(chosen, chosen)
        return {
            "tela": self.tela_status(),
            "message": f"Tela / H3 backend preference set to {label}.",
        }

    def tela_action(self, action: str) -> dict[str, Any]:
        """Run a lifecycle action (`free`, `stop`) on the managed Tela sidecar."""
        result = backend_action("Tela", self._resolve_tela_server, action)
        return {**result, "tela": self.tela_status()}

    def serve_status(self) -> dict[str, Any]:
        """Inspect live unified `h3-serve` daemon state without auto-starting it."""
        from h3_app.serve import DEFAULT_H3_SERVE_HOST, DEFAULT_H3_SERVE_PORT

        remote_url = os.environ.get("H3_SERVE_URL", "").strip().rstrip("/")
        raw_port = os.environ.get("H3_SERVE_PORT", "").strip()
        try:
            port = int(raw_port) if raw_port else DEFAULT_H3_SERVE_PORT
        except ValueError:
            port = DEFAULT_H3_SERVE_PORT
        base_url = remote_url or f"http://{DEFAULT_H3_SERVE_HOST}:{port}"
        is_remote = bool(remote_url)
        cpu_only = is_cpu_only()

        mgr = self._resolve_serve_manager()
        if mgr is not None and getattr(mgr, "settings", None) is not None:
            base_url = mgr.base_url
            port = int(getattr(mgr.settings, "port", port) or port)
            is_remote = bool(getattr(mgr.settings, "endpoint_url", ""))

        managed = bool(mgr and not is_remote and mgr.running())
        runners = [dict(item) for item in _SERVE_RUNNER_CATALOG]
        base_payload: dict[str, Any] = {
            "engine": "h3-serve",
            "ownership": "remote" if is_remote else "managed" if managed else "none",
            "actions": [],
            "activity": None,
            "last_error": None,
            "state": "standby",
            "state_label": "Standby (starts on demand)",
            "base_url": endpoint_label(base_url),
            "port": port,
            "is_remote": is_remote,
            "cpu_only": cpu_only,
            "device": None,
            "free_vram_mib": None,
            "total_vram_mib": None,
            "loaded_models": [],
            "ready_count": 0,
            "sleeping_count": 0,
            "runner_count": len(runners),
            "runners": runners,
            "can_control": False,
        }
        if cpu_only and not is_remote:
            base_payload["state"] = "disabled"
            base_payload["state_label"] = "Disabled (CPU Workshop)"
            return base_payload

        health: dict[str, Any] | None = None
        if mgr is not None:
            health = mgr.health_info(timeout=1.0)
        elif is_remote:
            try:
                with httpx.Client(timeout=1.0) as client:
                    resp = client.get(f"{base_url}/health")
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict):
                            health = data
            except Exception:
                health = None

        if health is None:
            if is_remote or managed:
                base_payload["state"] = "unreachable"
                base_payload["state_label"] = "Remote unreachable" if is_remote else "Health unavailable"
                base_payload["last_error"] = base_payload["state_label"]
            return base_payload

        raw_models = health.get("models") if isinstance(health.get("models"), dict) else {}
        loaded_models: list[dict[str, Any]] = []
        ready_count = 0
        sleeping_count = 0
        for mid in sorted(raw_models):
            info = raw_models.get(mid)
            if not isinstance(info, dict):
                continue
            mstate = str(info.get("state") or "unloaded").strip().lower()
            if mstate == "unloaded":
                continue
            if mstate == "ready":
                ready_count += 1
            elif mstate == "sleeping":
                sleeping_count += 1
            loaded_models.append(
                {
                    "id": str(mid),
                    "state": mstate,
                    "footprint_mib": info.get("footprint_mib") or info.get("estimated_footprint_mib"),
                    "active_requests": int(info.get("active_requests") or info.get("active_leases") or 0),
                }
            )

        all_sleeping = bool(health.get("sleeping")) or (sleeping_count > 0 and ready_count == 0)
        if is_remote:
            state = "sleeping" if all_sleeping else "remote"
            state_label = (
                f"Remote · {sleeping_count} sleeping"
                if all_sleeping
                else (f"Remote · {ready_count} ready" if ready_count else "Remote ready")
            )
        elif all_sleeping:
            state = "sleeping"
            state_label = f"Sleeping ({sleeping_count} in RAM)"
        elif ready_count > 0:
            state = "running"
            state_label = f"Running ({ready_count} ready)"
        else:
            state = "running"
            state_label = "Running (idle)"

        activity = sum(item["active_requests"] for item in loaded_models)
        if not managed and not is_remote:
            state_label += " (externally managed)"
        base_payload.update(
            {
                "state": state,
                "state_label": state_label,
                "device": health.get("device"),
                "free_vram_mib": health.get("free_vram_mib"),
                "total_vram_mib": health.get("total_vram_mib"),
                "loaded_models": loaded_models,
                "ready_count": ready_count,
                "sleeping_count": sleeping_count,
                "can_control": managed,
                "ownership": "remote" if is_remote else "managed" if managed else "external",
                "activity": activity,
                "actions": (["sleep", "wake", "unload"] + ([] if activity else ["stop"])) if managed else [],
            }
        )
        return base_payload

    def serve_action(self, action: str, model: str | None = None) -> dict[str, Any]:
        """Run a lifecycle action (`sleep`, `wake`, `unload`, `stop`) on the managed `h3-serve` daemon."""
        result = backend_action("h3-serve", self._resolve_serve_manager, action, str(model or "").strip() or None)
        return {**result, "serve": self.serve_status()}

    def drama3(self) -> dict[str, Any]:
        cfg = load_drama3_settings(self.services.store)
        models = [
            {"id": value, "label": label}
            for label, value in model_choices_for_backend(cfg.backend)
        ]
        backends = [
            {
                "id": value,
                "label": label,
                "badge": _BACKEND_DESC.get(value, ("", ""))[0],
                "description": _BACKEND_DESC.get(value, ("", ""))[1],
            }
            for label, value in BACKEND_CHOICES
        ]
        summary_md = describe_drama3_settings(cfg)
        return {
            "backend": cfg.backend,
            "backend_label": cfg.backend_label,
            "model": cfg.active_model_key,
            "model_label": cfg.active_model_label,
            "show_comfy_experts": False,
            "backends": backends,
            "models": models,
            "experts_choices": [],
            "summary": summary_md,
            "summary_plain": plain(summary_md),
            "is_a100": is_a100(),
        }

    def update_drama3(self, backend: str, model: str, comfy_experts: str = "") -> dict[str, Any]:
        _saved, status_md = apply_drama3_settings_update(
            backend, model, comfy_experts, store=self.services.store
        )
        error: str | None = None
        if _DRAMA3_ERROR_MARKER in status_md:
            _, detail = status_md.split(_DRAMA3_ERROR_MARKER, 1)
            error = plain(detail)
        elif self.services.on_changed is not None:
            self.services.on_changed()
        return {"drama3": self.drama3(), "error": error}

    def llm(self, owner: str | None = None) -> dict[str, Any]:
        cfg = llm_config.load_llm_settings(self.services.store)
        runtime = self.services.runtime_config()
        basalt_status = llm_basalt.basalt_runtime_status(runtime, cfg)
        if basalt_status.get("base_url"):
            basalt_status["base_url"] = endpoint_label(basalt_status["base_url"])
        return llm_config.system_llm_payload(cfg, owner=owner, basalt_runtime=basalt_status)

    def update_llm(self, body: dict[str, Any], owner: str | None = None) -> dict[str, Any]:
        _saved, error = llm_config.apply_llm_settings_update(body, store=self.services.store)
        if not error and self.services.on_changed is not None:
            self.services.on_changed()
        return {"llm": self.llm(owner), "error": error}

    def _register_remote_target(
        self,
        owner: str,
        base_url: str,
        headers: Mapping[str, str] | None = None,
        proxy: str | None = None,
    ) -> str:
        token = uuid.uuid4().hex
        normalized_url = normalize_server_url(base_url)
        clean_headers = dict(headers or {})
        with self.lock:
            bucket = self._remote_targets.setdefault(owner, {})
            bucket[token] = (normalized_url, clean_headers, proxy)
            while len(bucket) > _MAX_REMOTE_TARGETS_PER_OWNER:
                oldest = next(iter(bucket))
                bucket.pop(oldest, None)
        return token

    def resolve_remote_target(
        self, owner: str, token: str
    ) -> _RemoteTarget | None:
        if not token:
            return None
        with self.lock:
            bucket = self._remote_targets.get(owner)
            if not bucket:
                return None
            return bucket.get(token)

    def local_projects(self) -> dict[str, Any]:
        items = list_local_projects(self.services.store, self.services.runtime_config())
        projects, counts = _project_entries(items)
        return {"projects": projects, "counts": counts}

    def rename_project(self, kind: str, project_id: str, name: str) -> dict[str, Any]:
        outcome = rename_local_project(
            kind,
            project_id,
            name,
            store=self.services.store,
            runtime=self.services.runtime_config(),
            on_changed=self.services.on_changed,
        )
        return {"outcome": outcome, **self.local_projects()}

    def delete_project(self, kind: str, project_id: str) -> dict[str, Any]:
        outcome = delete_local_project(
            kind,
            project_id,
            store=self.services.store,
            runtime=self.services.runtime_config(),
            on_changed=self.services.on_changed,
        )
        return {"outcome": outcome, **self.local_projects()}

    def clear_project_takes(self, kind: str, project_id: str) -> dict[str, Any]:
        outcome = clear_local_project_history_takes(
            kind,
            project_id,
            store=self.services.store,
            runtime=self.services.runtime_config(),
            on_changed=self.services.on_changed,
        )
        return {"outcome": outcome, **self.local_projects()}

    def clear_projects_takes(self, items: Sequence[tuple[str, str]]) -> dict[str, Any]:
        outcome = clear_local_projects_history_takes(
            items,
            store=self.services.store,
            runtime=self.services.runtime_config(),
            on_changed=self.services.on_changed,
        )
        return {"outcome": outcome, **self.local_projects()}

    def format_remote_projects(
        self,
        data: Mapping[str, Any],
        *,
        owner: str,
        base_url: str,
        headers: Mapping[str, str] | None = None,
        proxy: str | None = None,
        force_push: bool = False,
    ) -> dict[str, Any]:
        raw_projects = [
            item
            for item in data.get("projects", ())
            if isinstance(item, dict) and item.get("kind") and item.get("id")
        ]
        token = (
            self._register_remote_target(owner, base_url, headers=headers, proxy=proxy)
            if any(item.get("has_thumbnail") for item in raw_projects)
            else ""
        )
        projects, counts = _project_entries(raw_projects, remote_token=token)
        projects.sort(
            key=lambda item: (
                _KIND_ORDER.get(str(item.get("kind") or ""), len(_KIND_ORDER)),
                str(item.get("kind") or ""),
            )
        )
        out: dict[str, Any] = {
            "app": data.get("app") or "remote server",
            "push": True
            if force_push
            else bool(data.get("push") or data.get("private_workshop") or "schema_version" not in data),
            "projects": projects,
            "counts": counts,
        }
        if "private_workshop" in data:
            out["private_workshop"] = data["private_workshop"]
        return out

    def remote_projects(
        self, url: str, modal_key: str = "", modal_secret: str = "", *, owner: str = "local"
    ) -> dict[str, Any]:
        headers = build_auth_headers(modal_key, modal_secret)
        data = fetch_remote_projects(url, headers=headers)
        return self.format_remote_projects(
            data, owner=owner, base_url=url, headers=headers
        )

    def _manifest_path(self) -> Path | None:
        runtime = self.services.runtime_config()
        if runtime is not None and getattr(runtime, "models_config", None) is not None:
            return Path(runtime.models_config).parent / "h3_model_manifest.json"
        return Path(self.services.models_root()).parent / "h3_model_manifest.json"

    def _managed_catalog_meta(self) -> dict[str, Any]:
        if self._managed_meta_cache is not None:
            return self._managed_meta_cache
        manager = self.services.model_manager
        groups = dict(self.services.model_groups or {})
        presets = {str(name): list(keys) for name, keys in dict(self.services.model_presets or {}).items()}
        families = {key: family for family, keys in groups.items() for key in keys}
        aliases: dict[Any, list[str]] = {}
        for key in families:
            aliases.setdefault(manager.identity(key), []).append(key)
        canonical = {key: keys[0] for keys in aliases.values() for key in keys}
        uses: dict[str, list[str]] = {key: [] for key in canonical.values()}
        for name, keys in presets.items():
            for key in manager._keys(keys):
                cid = canonical.get(key, key)
                uses.setdefault(cid, []).append(name)
        ordered_families = list(dict.fromkeys(families.values()))
        self._managed_meta_cache = {
            "families": families,
            "canonical": canonical,
            "uses": uses,
            "presets": presets,
            "ordered_families": ordered_families,
        }
        return self._managed_meta_cache

    def _build_managed_inventory(self, rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
        meta = self._managed_catalog_meta()
        items: list[dict[str, Any]] = []
        seen_families: set[str] = set()
        seen_canonical_bytes: set[str] = set()
        installed_count = 0
        missing_count = 0
        incomplete_count = 0
        unavailable_count = 0
        total_bytes = 0
        has_unmeasured = False
        runtime_counts = {
            "all": 0,
            RUNTIME_UNIFIED: 0,
            RUNTIME_TELA: 0,
            RUNTIME_COMFYUI: 0,
            RUNTIME_SELFHOST: 0,
        }
        for row in rows:
            key, folder, name, state, size, repo = row
            path = "/".join(part for part in (str(folder or ""), str(name or "")) if part)
            family = meta["families"].get(key) or model_family(key)
            runtime = model_runtime(key, family)
            tela_supported = model_supports_tela(key, family)
            runtime_counts["all"] += 1
            runtime_counts[runtime] = runtime_counts.get(runtime, 0) + 1
            if tela_supported:
                runtime_counts[RUNTIME_TELA] += 1
            seen_families.add(family)
            canonical_id = meta["canonical"].get(key, key)
            uses = meta["uses"].get(canonical_id, [])
            is_installed = state == "Installed"
            is_incomplete = state == "Unverified / incomplete"
            is_missing = state == "Missing"
            is_unavailable = state == "Unavailable"
            present = is_installed or is_incomplete
            if is_installed:
                installed_count += 1
            elif is_incomplete:
                incomplete_count += 1
            elif is_missing:
                missing_count += 1
            else:
                unavailable_count += 1
            if present:
                if size is None:
                    has_unmeasured = True
                elif canonical_id not in seen_canonical_bytes:
                    seen_canonical_bytes.add(canonical_id)
                    total_bytes += int(size)
            items.append(
                {
                    "key": key,
                    "canonical_id": canonical_id,
                    "family": family,
                    "runtime": runtime,
                    "runtime_label": RUNTIME_LABELS.get(runtime, runtime),
                    "tela_supported": tela_supported,
                    "folder": str(folder or ""),
                    "file": str(name or ""),
                    "path": path,
                    "repo": str(repo or ""),
                    "state": str(state),
                    "present": present,
                    "installed": is_installed,
                    "size_bytes": None if size is None else int(size),
                    "uses": list(uses),
                }
            )
        ordered_families = [f for f in meta["ordered_families"] if f in seen_families] + sorted(
            seen_families - set(meta["ordered_families"])
        )
        return {
            "managed": True,
            "items": items,
            "present_count": installed_count,
            "missing_count": missing_count,
            "incomplete_count": incomplete_count,
            "unavailable_count": unavailable_count,
            "total_count": len(items),
            "total_bytes": total_bytes,
            "has_unmeasured": has_unmeasured,
            "families": ordered_families,
            "runtime_counts": runtime_counts,
            "presets": meta["presets"],
            "cached_seconds": int(MODEL_CACHE_TTL),
            "checked_at": time.time(),
        }

    def models_inventory(self, *, refresh: bool = False, measure: bool = False) -> dict[str, Any]:
        with self.lock:
            now_mono = time.monotonic()
            if (
                self._models_cache is not None
                and not refresh
                and not measure
                and now_mono - self._models_checked_at < MODEL_CACHE_TTL
            ):
                return self._models_cache

            if self.services.model_manager is not None:
                rows = self.services.model_manager.refresh(measure_snapshots=bool(measure))
                payload = self._build_managed_inventory(rows)
                self._models_cache = payload
                self._models_checked_at = now_mono
                return payload

            root = Path(self.services.models_root())
            resolved_root = root.resolve()
            items: list[dict[str, Any]] = []
            seen_families: set[str] = set()
            seen_files: set[str] = set()
            present_count = 0
            total_bytes = 0
            runtime_counts = {
                "all": 0,
                RUNTIME_UNIFIED: 0,
                RUNTIME_TELA: 0,
                RUNTIME_COMFYUI: 0,
                RUNTIME_SELFHOST: 0,
            }
            for key, spec in dict(self.services.model_specs).items():
                path = root / spec.folder / spec.local_name
                size_bytes = 0
                try:
                    if path.is_file():
                        size_bytes = int(path.stat().st_size)
                except OSError:
                    size_bytes = 0
                present = size_bytes > 0
                if present:
                    present_count += 1
                    rel_path = f"{spec.folder}/{spec.local_name}"
                    if rel_path not in seen_files:
                        seen_files.add(rel_path)
                        total_bytes += size_bytes
                family = model_family(key)
                runtime = model_runtime(key, family)
                tela_supported = model_supports_tela(key, family)
                runtime_counts["all"] += 1
                runtime_counts[runtime] = runtime_counts.get(runtime, 0) + 1
                if tela_supported:
                    runtime_counts[RUNTIME_TELA] += 1
                seen_families.add(family)
                items.append(
                    {
                        "key": key,
                        "family": family,
                        "runtime": runtime,
                        "runtime_label": RUNTIME_LABELS.get(runtime, runtime),
                        "tela_supported": tela_supported,
                        "folder": spec.folder,
                        "file": spec.local_name,
                        "path": f"{spec.folder}/{spec.local_name}",
                        "repo": str(getattr(spec, "repo_id", "") or ""),
                        "present": present,
                        "size_bytes": size_bytes if present else 0,
                    }
                )
            for key, spec in dict(self.services.snapshot_specs).items():
                try:
                    snap_path = Path(spec.path(root))
                    resolved_snap = snap_path.resolve()
                    if resolved_snap == resolved_root or not resolved_snap.is_relative_to(resolved_root):
                        continue
                    rel = snap_path.relative_to(root)
                except (OSError, ValueError):
                    continue
                folder = "" if rel.parent.as_posix() == "." else rel.parent.as_posix()
                file_label = rel.name + "/"
                rel_path = f"{folder}/{file_label}" if folder else file_label
                size_bytes = 0
                present = False
                try:
                    if snap_path.is_dir():
                        size_bytes = _snapshot_dir_size(snap_path)
                        present = bool(spec.ready(root)) or size_bytes > 0
                except OSError:
                    size_bytes = 0
                    present = False
                if present:
                    present_count += 1
                    if rel_path not in seen_files:
                        seen_files.add(rel_path)
                        total_bytes += size_bytes
                family = str(getattr(spec, "family", "") or model_family(key))
                runtime = model_runtime(key, family)
                tela_supported = model_supports_tela(key, family)
                runtime_counts["all"] += 1
                runtime_counts[runtime] = runtime_counts.get(runtime, 0) + 1
                if tela_supported:
                    runtime_counts[RUNTIME_TELA] += 1
                seen_families.add(family)
                items.append(
                    {
                        "key": key,
                        "family": family,
                        "runtime": runtime,
                        "runtime_label": RUNTIME_LABELS.get(runtime, runtime),
                        "tela_supported": tela_supported,
                        "folder": folder,
                        "file": file_label,
                        "path": rel_path,
                        "repo": str(getattr(spec, "repo_id", "") or ""),
                        "present": present,
                        "size_bytes": size_bytes if present else 0,
                    }
                )
            total_count = len(items)
            ordered_families = [f for f in _FAMILY_ORDER if f in seen_families] + sorted(
                seen_families - set(_FAMILY_ORDER)
            )
            payload = {
                "managed": False,
                "items": items,
                "present_count": present_count,
                "missing_count": total_count - present_count,
                "incomplete_count": 0,
                "unavailable_count": 0,
                "total_count": total_count,
                "total_bytes": total_bytes,
                "has_unmeasured": False,
                "families": ordered_families,
                "runtime_counts": runtime_counts,
                "presets": {},
                "cached_seconds": int(MODEL_CACHE_TTL),
                "checked_at": time.time(),
            }
            self._models_cache = payload
            self._models_checked_at = now_mono
            return payload

    def review_models_removal(self, keys: Sequence[str]) -> dict[str, Any]:
        manager = self.services.model_manager
        if manager is None:
            raise H3Error("Managed model removal review is not available in this mode.")
        cleaned = [str(k).strip() for k in keys if str(k).strip()]
        if not cleaned:
            raise H3Error("Select models first.")
        try:
            signature, entries = manager.review_removal(cleaned)
        except ValueError as exc:
            raise H3Error(str(exc)) from exc
        meta = self._managed_catalog_meta()
        token = uuid.uuid4().hex
        total_bytes = sum(int(entry[2]) for entry in entries)
        lines = [f"Remove {len(entries)} items ({total_bytes / 1024**3:.3f} GiB)?"]
        structured: list[dict[str, Any]] = []
        for key, rel_path, size in entries:
            cid = meta["canonical"].get(key, key)
            names = meta["uses"].get(cid, [])
            suffix = f" · Used by {', '.join(names)}" if names else ""
            lines.append(f"{rel_path} · {size / 1024**3:.3f} GiB{suffix}")
            structured.append(
                {
                    "key": key,
                    "path": rel_path,
                    "size_bytes": int(size),
                    "uses": list(names),
                }
            )
        with self.lock:
            self._model_review = (token, signature)
        return {
            "token": token,
            "review": "\n".join(lines),
            "entries": structured,
            "total_bytes": total_bytes,
        }

    def remove_models(self, keys: Sequence[str], *, token: str | None = None) -> dict[str, Any]:
        cleaned = [str(k).strip() for k in keys if str(k).strip()]
        if not cleaned:
            raise H3Error("Select at least one model to remove.")
        if self.services.model_manager is not None:
            with self.lock:
                review = self._model_review
                if not review or not token or token != review[0]:
                    raise H3Error("Review removal again before confirming.")
                reviewed_sig = review[1]
                self._model_review = None
            try:
                result = self.services.model_manager.remove(cleaned, True, reviewed=reviewed_sig)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            with self.lock:
                self._models_cache = self._build_managed_inventory(result.rows)
                self._models_checked_at = time.monotonic()
                models_payload = self._models_cache
            return {
                "outcome": {
                    "message": result.message,
                    "failed": list(result.failed),
                    "failed_count": len(result.failed),
                },
                "models": models_payload,
            }
        file_specs = dict(self.services.model_specs)
        snap_specs = dict(self.services.snapshot_specs)
        unknown = sorted(set(cleaned) - set(file_specs) - set(snap_specs))
        if unknown:
            raise H3Error("Unknown model keys: " + ", ".join(unknown))
        file_keys = [k for k in cleaned if k in file_specs]
        snap_keys = [k for k in cleaned if k in snap_specs]
        root = Path(self.services.models_root())
        file_outcome: dict[str, Any] | None = None
        if file_keys:
            try:
                file_outcome = h3_models.remove_models(
                    root=root,
                    manifest_path=self._manifest_path(),
                    model_keys=file_keys,
                    model_specs=file_specs,
                )
            except (KeyError, ValueError) as exc:
                raise H3Error(str(exc)) from exc
        snap_outcome = _remove_snapshot_dirs(root, snap_specs, snap_keys) if snap_keys else None
        outcome = _merge_removal_outcomes(file_outcome, snap_outcome)
        with self.lock:
            self._models_cache = None
        if (outcome["removed_count"] > 0 or outcome["bytes_freed"] > 0) and self.services.on_changed is not None:
            self.services.on_changed()
        return {"outcome": outcome, "models": self.models_inventory(refresh=True)}

    def clear_models(self, *, family: str | None = None, clear_caches: bool = True) -> dict[str, Any]:
        family_filter = str(family or "").strip()
        file_specs = dict(self.services.model_specs)
        snap_specs = dict(self.services.snapshot_specs)
        root = Path(self.services.models_root())
        if family_filter and family_filter.lower() != "all":
            file_keys = [key for key in file_specs if model_family(key) == family_filter]
            snap_keys = [key for key, spec in snap_specs.items() if str(getattr(spec, "family", "")) == family_filter]
            if not file_keys and not snap_keys:
                raise H3Error(f"Unknown model family: {family_filter}")
            file_outcome = (
                h3_models.remove_models(
                    root=root,
                    manifest_path=self._manifest_path(),
                    model_keys=file_keys,
                    clear_all=False,
                    clear_download_caches=False,
                    model_specs=file_specs,
                )
                if file_keys
                else None
            )
            snap_outcome = _remove_snapshot_dirs(root, snap_specs, snap_keys) if snap_keys else None
            outcome = _merge_removal_outcomes(file_outcome, snap_outcome)
        else:
            file_outcome = h3_models.remove_models(
                root=root,
                manifest_path=self._manifest_path(),
                clear_all=True,
                clear_download_caches=bool(clear_caches),
                model_specs=file_specs,
            )
            snap_outcome = _remove_snapshot_dirs(root, snap_specs, list(snap_specs)) if snap_specs else None
            outcome = _merge_removal_outcomes(file_outcome, snap_outcome)
        with self.lock:
            self._models_cache = None
        if (outcome["removed_count"] > 0 or outcome["bytes_freed"] > 0) and self.services.on_changed is not None:
            self.services.on_changed()
        return {"outcome": outcome, "models": self.models_inventory(refresh=True)}

    def engines(self) -> list[dict[str, Any]]:
        return engine_entries()

    @staticmethod
    def _serialize_job(job, now: float) -> dict[str, Any]:
        safe_ledger = [
            {key: value for key, value in entry.items() if key != "graph_json"}
            for entry in job.ledger
        ]
        failed = sorted(job.failed_variants)
        retryable = bool(
            job.finished_at
            and job.callback
            and failed
            and all(i in job.variant_seeds for i in failed)
            and not any(entry.get("state") == "submission_unknown" for entry in job.ledger)
        )
        sources = [
            {"index": i, "label": f"Variant {i + 1}"}
            for i, path in job.recoverable_sources.items()
            if Path(path).is_file()
        ]
        outputs = [
            {
                "index": idx,
                "name": Path(path).name,
                "url": f"{API}/jobs/{job.id}/output/{idx}",
            }
            for idx, path in enumerate(job.outputs)
            if Path(path).is_file()
        ]
        elapsed_s = max(0, int((job.finished_at or now) - job.created_at))
        return {
            "id": job.id,
            "short_id": job.id[:8],
            "family": job.family,
            "state": job.state,
            "stage": str(job.stage or ""),
            "error": str(job.error or ""),
            "created_at": job.created_at,
            "finished_at": job.finished_at,
            "elapsed_s": elapsed_s,
            "output_count": len(job.outputs),
            "outputs": outputs,
            "ledger": safe_ledger,
            "can_cancel": job.finished_at is None,
            "failed_variants": [{"index": i, "label": f"Variant {i + 1}"} for i in failed],
            "can_retry": retryable,
            "recoverable_sources": sources,
            "can_retry_finishing": bool(sources) and bool(job.finishing_callbacks) and job.finished_at is not None,
        }

    def jobs_snapshot(self, owner: str) -> dict[str, Any]:
        now = time.time()
        jobs = JOBS.list_owned(owner)
        queued = sum(1 for j in jobs if j.state == "queued")
        active = sum(1 for j in jobs if j.finished_at is None and j.state != "queued")
        completed = sum(1 for j in jobs if j.state == "completed")
        needs_attention = sum(1 for j in jobs if j.state in {"failed", "submission_unknown", "recovering"})
        cancelled = sum(1 for j in jobs if j.state == "cancelled")
        return {
            "jobs": [self._serialize_job(job, now) for job in jobs],
            "counts": {
                "queued": queued,
                "active": active,
                "completed": completed,
                "needs_attention": needs_attention,
                "cancelled": cancelled,
                "total": len(jobs),
            },
        }

    def _owned_job(self, owner: str, job_id: str):
        try:
            return JOBS.owned(owner, job_id)
        except (KeyError, PermissionError, ValueError) as exc:
            raise H3Error(str(exc)) from exc

    def cancel_job(self, owner: str, job_id: str) -> dict[str, Any]:
        job = self._owned_job(owner, job_id)
        message = JOBS.cancel(owner, job.family, self.services.api_get, self.services.api_post, job_id=job.id)
        return {"message": str(message or "Cancellation requested."), **self.jobs_snapshot(owner)}

    @staticmethod
    def _spawn_job_execution(job_id: str, session) -> None:
        def _worker():
            try:
                for _ in execute_accepted(job_id, session):
                    pass
            except JobCancelled:
                pass
            except Exception:
                pass

        threading.Thread(target=_worker, name=f"h3-job-retry-{job_id[:8]}", daemon=True).start()

    def retry_job(self, owner: str, job_id: str, variants: Sequence[int], session) -> dict[str, Any]:
        self._owned_job(owner, job_id)
        try:
            new_job = JOBS.retry(owner, job_id, variants=[int(v) for v in variants])
        except ValueError as exc:
            raise H3Error(str(exc)) from exc
        self._spawn_job_execution(new_job.id, session)
        return {
            "job_id": new_job.id,
            "message": f"Retrying job {new_job.id[:8]}…",
            **self.jobs_snapshot(owner),
        }

    def retry_finishing(self, owner: str, job_id: str, index: int, session) -> dict[str, Any]:
        source_job = self._owned_job(owner, job_id)
        if source_job.finished_at is None:
            raise H3Error("Wait for generation to finish before retrying finishing.")
        try:
            callback, path = source_job.retry_finishing(int(index))
        except (KeyError, ValueError) as exc:
            raise H3Error(str(exc)) from exc
        new_job = JOBS.accept(
            owner,
            "h3-finishing",
            [path],
            callback=callback,
            media_indices=(0,),
            output_indices=(0,),
            key=uuid.uuid4().hex,
            retry_of=job_id,
        )
        new_job.variant = int(index)
        if int(index) in source_job.variant_seeds:
            new_job.variant_seeds[int(index)] = source_job.variant_seeds[int(index)]
        entries = [entry for entry in source_job.ledger if entry.get("variant") == int(index)]
        new_job.replay_ledger = entries[source_job.finishing_offsets.get(int(index), len(entries)):]
        self._spawn_job_execution(new_job.id, session)
        return {
            "job_id": new_job.id,
            "message": f"Retrying finishing ({new_job.id[:8]})…",
            **self.jobs_snapshot(owner),
        }

    def recovery_key(self, owner: str) -> str:
        if owner.startswith("api:"):
            raise H3Error("Open the workspace in a browser to create a durable recovery key.")
        return JOBS.store.recovery_key(owner)

    def reconcile_jobs(self, owner: str) -> dict[str, Any]:
        if self.services.api_get is None:
            raise H3Error("Backend history is unavailable. No work was replayed.")
        try:
            JOBS.reconcile(owner, self.services.api_get)
        except Exception as exc:
            raise H3Error(f"Backend history is unavailable: {exc}. No work was replayed.") from exc
        return {
            "message": "Backend history reconciled. Unknown submissions require manual review before a new request.",
            **self.jobs_snapshot(owner),
        }


def install_system_page(app: FastAPI, *, pages: SystemPageState) -> SystemPageState:
    """Mount ``/system/`` and ``/system/api/*`` on ``app``."""
    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)
    import_runs: Runs | None = None
    import_runs = Runs(
        BUSY[IMPORT],
        blocked=lambda _run: (
            BUSY[IMPORT]
            if import_runs is not None and any(r.finished_at is None for r in import_runs.items.values())
            else None
        ),
    )
    runs = {
        UNLOAD: Runs(BUSY[UNLOAD]),
        SCAN: Runs(BUSY[SCAN]),
        IMPORT: import_runs,
        MODELS_OP: Runs(BUSY[MODELS_OP]),
    }

    def _owner(request: Request) -> str:
        try:
            return owner_of(request)
        except (ValueError, AttributeError):
            return "local"

    def run_payloads(owner: str) -> dict[str, Any]:
        return {
            kind: run.public(kind) if (run := runs[kind].latest(owner, kind)) else None
            for kind in runs
        }

    def start(run: SystemRun, work: Callable[[SystemRun], None]) -> dict[str, Any]:
        runs[run.kind].start(run, work)
        return {"runs": run_payloads(run.owner)}

    def zonos3_settings() -> dict[str, Any]:
        from h3_app.audio.serving import (
            BACKEND_CHOICES as ZONOS3_BACKEND_CHOICES,
            PRECISION_CHOICES as ZONOS3_PRECISION_CHOICES,
            load_zonos3_settings,
        )
        from h3_app.audio.serving.config import MODEL_CHOICES as ZONOS3_MODEL_CHOICES

        cfg = load_zonos3_settings()
        return {
            "backend": cfg.backend,
            "backend_label": cfg.backend_label,
            "precision": cfg.precision,
            "active_model_label": cfg.active_model_label,
            "port": cfg.port,
            "url": cfg.url,
            "api_key_set": bool(cfg.api_key),
            "devices": cfg.devices,
            "max_streams": cfg.max_streams,
            "kv_pages": cfg.kv_pages,
            "model_id": cfg.model_id,
            "backends": [{"key": k, "label": label} for label, k in ZONOS3_BACKEND_CHOICES],
            "precisions": [{"key": k, "label": label} for label, k in ZONOS3_PRECISION_CHOICES],
            "models": [{"key": k, "label": label} for label, k in ZONOS3_MODEL_CHOICES],
        }

    def session(owner: str) -> dict[str, Any]:
        return {"runs": run_payloads(owner), "tailscale_projects": tailscale.client_enabled()}

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = _owner(request)
        with gemini.owner_context(owner):
            return {
                "backend": pages.backend(),
                "serve": pages.serve_status(),
                "tela": pages.tela_status(),
                "drama3": pages.drama3(),
                "zonos3_small": zonos3_settings(),
                "llm": pages.llm(owner),
                "gemini_key": gemini.session_key_status(owner),
                "decision": decisions.decision_status(owner=owner, store=pages.services.store),
                "openai_key": llm_config.session_openai_key_status(owner),
                "hf_token": h3_models.session_hf_token_status(owner),
                "projects": pages.local_projects(),
                "models": pages.models_inventory(),
                "engines": pages.engines(),
                "jobs": pages.jobs_snapshot(owner),
                "cpu_only": is_cpu_only(),
                "local_gpu": local_gpu_summary(),
                "capabilities": runtime_capabilities(),
                **session(owner),
            }

    @app.get("/api/llm/active", include_in_schema=False)
    @guarded
    def read_active_llm(request: Request):
        owner = _owner(request)
        with gemini.owner_context(owner):
            return {"llm": llm_config.active_llm_payload(owner=owner)}

    @app.get(f"{API}/session", include_in_schema=False)
    @guarded
    def read_session(request: Request):
        return session(_owner(request))

    @app.get(f"{API}/backend", include_in_schema=False)
    @guarded
    def backend(request: Request):
        with gemini.owner_context(_owner(request)):
            return {"backend": pages.backend()}

    @app.get(f"{API}/serve", include_in_schema=False)
    @guarded
    def read_serve(request: Request):
        _owner(request)
        return {"serve": pages.serve_status()}

    @app.post(f"{API}/serve/sleep", include_in_schema=False)
    @guarded
    def sleep_serve(request: Request, body: dict = Body(default_factory=dict)):
        _owner(request)
        model = str(body.get("model") or "").strip() or None if isinstance(body, dict) else None
        return pages.serve_action("sleep", model=model)

    @app.post(f"{API}/serve/wake", include_in_schema=False)
    @guarded
    def wake_serve(request: Request, body: dict = Body(default_factory=dict)):
        _owner(request)
        model = str(body.get("model") or "").strip() or None if isinstance(body, dict) else None
        return pages.serve_action("wake", model=model)

    @app.post(f"{API}/serve/unload", include_in_schema=False)
    @guarded
    def unload_serve(request: Request, body: dict = Body(default_factory=dict)):
        _owner(request)
        model = str(body.get("model") or "").strip() or None if isinstance(body, dict) else None
        return pages.serve_action("unload", model=model)

    @app.post(f"{API}/serve/stop", include_in_schema=False)
    @guarded
    def stop_serve(request: Request):
        _owner(request)
        return pages.serve_action("stop")

    @app.get(f"{API}/tela", include_in_schema=False)
    @guarded
    def read_tela(request: Request):
        _owner(request)
        return {"tela": pages.tela_status()}

    @app.post(f"{API}/tela/mode", include_in_schema=False)
    @guarded
    def update_tela_mode(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid Tela backend mode request.")
        _owner(request)
        return pages.update_tela_mode(str(body.get("mode") or ""))

    @app.post(f"{API}/tela/free", include_in_schema=False)
    @guarded
    def free_tela(request: Request):
        _owner(request)
        return pages.tela_action("free")

    @app.post(f"{API}/tela/stop", include_in_schema=False)
    @guarded
    def stop_tela(request: Request):
        _owner(request)
        return pages.tela_action("stop")

    @app.post(f"{API}/unload", include_in_schema=False)
    @guarded
    def unload(request: Request):
        owner = _owner(request)
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)

        def work(run: SystemRun):
            message, detail = pages.services.unload_all_models()
            cleaned = plain(message)
            run.status = cleaned
            run.message = cleaned
            run.backend = pages.backend() if pages.services.backend_snapshot else parse_backend_status(detail)
            run.revision += 1

        return start(SystemRun(owner, UNLOAD, UNLOAD, status="Unloading models and freeing VRAM…"), work)

    @app.get(f"{API}/drama3", include_in_schema=False)
    @guarded
    def read_drama3(request: Request):
        with gemini.owner_context(_owner(request)):
            return {"drama3": pages.drama3()}

    @app.post(f"{API}/drama3", include_in_schema=False)
    @guarded
    def update_drama3(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid Drama 3 request body.")
        with gemini.owner_context(_owner(request)):
            return pages.update_drama3(
                str(body.get("backend") or ""),
                str(body.get("model") or ""),
                str(body.get("comfy_experts") or ""),
            )

    @app.get(f"{API}/zonos3", include_in_schema=False)
    @guarded
    def read_zonos3(request: Request):
        _owner(request)
        return {"zonos3_small": zonos3_settings()}

    @app.post(f"{API}/zonos3", include_in_schema=False)
    @guarded
    def update_zonos3(request: Request, body: dict = Body(...)):
        from h3_app.audio.serving import Zonos3ServingSettings, load_zonos3_settings, save_zonos3_settings

        if not isinstance(body, dict):
            raise H3Error("Invalid ZONOS3-Small request body.")
        _owner(request)
        existing = load_zonos3_settings()
        raw_key = body.get("api_key")
        api_key = existing.api_key if raw_key is None else str(raw_key)
        saved = save_zonos3_settings(
            Zonos3ServingSettings(
                backend=str(body.get("backend") or existing.backend),
                precision=str(body.get("precision") or existing.precision),
                url=str(body.get("url") if "url" in body else existing.url),
                port=int(body.get("port") or existing.port),
                api_key=api_key,
                devices=str(body.get("devices") or existing.devices),
                max_streams=int(body.get("max_streams") or existing.max_streams),
                kv_pages=int(body.get("kv_pages") or existing.kv_pages),
                model_id=str(body.get("model_id") or existing.model_id),
            )
        )
        return {
            "backend": saved.backend,
            "backend_label": saved.backend_label,
            "precision": saved.precision,
            "active_model_label": saved.active_model_label,
            "port": saved.port,
            "url": saved.url,
            "api_key_set": bool(saved.api_key),
            "devices": saved.devices,
            "max_streams": saved.max_streams,
            "kv_pages": saved.kv_pages,
            "model_id": saved.model_id,
        }

    @app.get(f"{API}/llm", include_in_schema=False)
    @guarded
    def read_llm(request: Request):
        owner = _owner(request)
        with gemini.owner_context(owner):
            return {"llm": pages.llm(owner)}

    @app.post(f"{API}/llm", include_in_schema=False)
    @guarded
    def update_llm(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid LLM settings request body.")
        owner = _owner(request)
        with gemini.owner_context(owner):
            return pages.update_llm(body, owner)

    @contextmanager
    def basalt_control(owner):
        with JOBS.try_backend_action() as acquired:
            if not acquired:
                raise H3Error("GPU busy. Retry after the current job completes.")
            with gemini.owner_context(owner):
                yield

    @app.post(f"{API}/llm/basalt/wake", include_in_schema=False)
    @guarded
    def wake_basalt(request: Request):
        owner = _owner(request)
        with basalt_control(owner):
            runtime = pages.services.runtime_config()
            if runtime is None:
                raise H3Error("Runtime configuration is unavailable.")
            cfg = llm_config.load_llm_settings(pages.services.store)
            llm_basalt.wake_basalt_server(runtime, cfg)
            return {"llm": pages.llm(owner), "message": f"Basalt ({cfg.basalt_model_short_label}) is awake and ready."}

    @app.post(f"{API}/llm/basalt/sleep", include_in_schema=False)
    @guarded
    def sleep_basalt(request: Request):
        owner = _owner(request)
        with basalt_control(owner):
            slept = llm_basalt.sleep_basalt_server(local_only=False)
            return {
                "llm": pages.llm(owner),
                "message": "Basalt put to sleep and VRAM released." if slept else "Basalt is not currently running.",
            }

    @app.post(f"{API}/llm/basalt/stop", include_in_schema=False)
    @guarded
    def stop_basalt(request: Request):
        owner = _owner(request)
        with basalt_control(owner):
            if llm_basalt.BasaltServerConfig.from_settings(llm_config.load_llm_settings(pages.services.store)).is_remote:
                raise H3Error("Cannot stop an externally managed Basalt endpoint.")
            llm_basalt.stop_basalt_server()
            return {"llm": pages.llm(owner), "message": "Basalt stopped and VRAM/RAM released."}

    @app.get(f"{API}/openai-key", include_in_schema=False)
    @guarded
    def get_openai_key(request: Request):
        owner = _owner(request)
        return {"openai_key": llm_config.session_openai_key_status(owner)}

    @app.post(f"{API}/openai-key", include_in_schema=False)
    @guarded
    def save_openai_key(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid OpenAI API key request.")
        owner = _owner(request)
        api_key = str(body.get("api_key") or "").strip()
        llm_config.set_session_openai_key(owner, api_key)
        return {
            "openai_key": llm_config.session_openai_key_status(owner),
            "llm": pages.llm(owner),
            "message": (
                "Session OpenAI API key saved in server memory for this browser session."
                if api_key
                else "Session OpenAI API key cleared."
            ),
        }

    @app.delete(f"{API}/openai-key", include_in_schema=False)
    @guarded
    def clear_openai_key(request: Request):
        owner = _owner(request)
        llm_config.clear_session_openai_key(owner)
        return {
            "openai_key": llm_config.session_openai_key_status(owner),
            "llm": pages.llm(owner),
            "message": "Session OpenAI API key cleared.",
        }

    @app.get(f"{API}/gemini-key", include_in_schema=False)
    @guarded
    def get_gemini_key(request: Request):
        owner = _owner(request)
        with gemini.owner_context(owner):
            return {
                "gemini_key": gemini.session_key_status(owner),
                "decision": decisions.decision_status(owner=owner, store=pages.services.store),
            }

    @app.post(f"{API}/gemini-key", include_in_schema=False)
    @guarded
    def save_gemini_key(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid Gemini API key request.")
        owner = _owner(request)
        api_key = str(body.get("api_key") or "").strip()
        gemini.set_session_key(owner, api_key)
        with gemini.owner_context(owner):
            decision = decisions.decision_status(owner=owner, store=pages.services.store)
        return {
            "gemini_key": gemini.session_key_status(owner),
            "decision": decision,
            "message": (
                "Session Gemini API key saved in server memory for this browser session."
                if api_key
                else "Session Gemini API key cleared."
            ),
        }

    @app.delete(f"{API}/gemini-key", include_in_schema=False)
    @guarded
    def clear_gemini_key(request: Request):
        owner = _owner(request)
        gemini.clear_session_key(owner)
        with gemini.owner_context(owner):
            decision = decisions.decision_status(owner=owner, store=pages.services.store)
        return {
            "gemini_key": gemini.session_key_status(owner),
            "decision": decision,
            "message": "Session Gemini API key cleared.",
        }

    @app.get(f"{API}/decision", include_in_schema=False)
    @guarded
    def get_decision_settings(request: Request):
        owner = _owner(request)
        with gemini.owner_context(owner):
            return {"decision": decisions.decision_status(owner=owner, store=pages.services.store)}

    @app.post(f"{API}/decision", include_in_schema=False)
    @guarded
    def update_decision_settings(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid Decision settings request body.")
        owner = _owner(request)
        current = decisions.load_decision_settings(store=pages.services.store)
        if "enabled" in body or "tier" in body:
            if "enabled" in body:
                raw_enabled = body["enabled"]
                if isinstance(raw_enabled, bool):
                    enabled = raw_enabled
                elif isinstance(raw_enabled, str) and raw_enabled.strip().lower() in ("true", "false", "1", "0"):
                    enabled = raw_enabled.strip().lower() in ("true", "1")
                else:
                    raise H3Error("Decision 'enabled' must be true or false.")
            else:
                enabled = current.enabled
            if "tier" in body:
                raw_tier = str(body.get("tier") or "").strip().lower()
                if raw_tier not in decisions.TIERS:
                    raise H3Error(f"Decision tier must be one of: {', '.join(decisions.TIERS)}.")
                tier = raw_tier
            else:
                tier = current.tier
            decisions.save_decision_settings(
                decisions.DecisionSettings(enabled=enabled, tier=tier),
                store=pages.services.store,
            )
            if pages.services.on_changed is not None:
                pages.services.on_changed()
        if body.get("reset_usage"):
            decisions.reset_budget()
        with gemini.owner_context(owner):
            status = decisions.decision_status(owner=owner, store=pages.services.store)
        return {
            "decision": status,
            "message": (
                "Decision telemetry counters reset."
                if body.get("reset_usage") and "enabled" not in body and "tier" not in body
                else "Gemini Decision settings saved."
            ),
        }

    @app.get(f"{API}/hf-token", include_in_schema=False)
    @guarded
    def get_hf_token(request: Request):
        owner = _owner(request)
        return {"hf_token": h3_models.session_hf_token_status(owner)}

    @app.post(f"{API}/hf-token", include_in_schema=False)
    @guarded
    def save_hf_token(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid Hugging Face token request.")
        owner = _owner(request)
        raw = body.get("token") if "token" in body else (body.get("hf_token") if "hf_token" in body else body.get("api_key"))
        token = str(raw or "").strip()
        try:
            h3_models.set_session_hf_token(owner, token)
        except ValueError as exc:
            raise H3Error(str(exc)) from exc
        return {
            "hf_token": h3_models.session_hf_token_status(owner),
            "message": (
                "Session Hugging Face token saved in server memory for this browser session."
                if token
                else "Session Hugging Face token cleared."
            ),
        }

    @app.delete(f"{API}/hf-token", include_in_schema=False)
    @guarded
    def clear_hf_token(request: Request):
        owner = _owner(request)
        h3_models.clear_session_hf_token(owner)
        return {
            "hf_token": h3_models.session_hf_token_status(owner),
            "message": "Session Hugging Face token cleared.",
        }

    @app.get(f"{API}/projects", include_in_schema=False)
    @guarded
    def projects(request: Request):
        _owner(request)
        return pages.local_projects()

    @app.get(f"{API}/projects/thumbnail", include_in_schema=False)
    def project_thumbnail(kind: str, id: str, request: Request, v: str = ""):
        _owner(request)
        resolved = resolve_project_thumbnail(
            kind, id, store=pages.services.store, runtime=pages.services.runtime_config()
        )
        if resolved is None:
            raise not_found()
        thumb_path, mime, source_ver = resolved
        return file_response(
            thumb_path,
            request=request,
            media_type=mime,
            version=file_version(thumb_path),
            accepted_versions=(source_ver,) if source_ver else (),
            unversioned_cache="private, no-cache",
        )

    @app.get(f"{API}/projects/remote/thumbnail", include_in_schema=False)
    def project_remote_thumbnail(token: str, kind: str, id: str, request: Request, v: str = ""):
        owner = _owner(request)
        if kind not in PROJECT_KINDS or not id:
            raise not_found()
        target = pages.resolve_remote_target(owner, token)
        if target is None:
            raise not_found()
        content, mime = _fetch_remote_thumbnail(target, kind, id, v)
        return conditional_response(
            request,
            content,
            media_type=mime,
            cache_control=IMMUTABLE_MEDIA_CACHE if v else "private, max-age=300",
        )

    @app.post(f"{API}/projects/rename", include_in_schema=False)
    @guarded
    def project_rename(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid rename request.")
        _owner(request)
        kind = str(body.get("kind") or "")
        project_id = str(body.get("id") or "")
        new_name = str(body.get("name") or "")
        if not kind or not project_id:
            raise H3Error("Specify project kind and id.")
        return pages.rename_project(kind, project_id, new_name)

    @app.post(f"{API}/projects/delete", include_in_schema=False)
    @guarded
    def project_delete(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid delete request.")
        _owner(request)
        kind = str(body.get("kind") or "")
        project_id = str(body.get("id") or "")
        if not kind or not project_id:
            raise H3Error("Specify project kind and id.")
        return pages.delete_project(kind, project_id)

    @app.post(f"{API}/projects/clear-takes", include_in_schema=False)
    @guarded
    def project_clear_takes(request: Request, body: dict = Body(...)):
        _owner(request)
        mode, selections = parse_clear_takes_request(body)
        if mode == "batch":
            return pages.clear_projects_takes(selections)
        kind, project_id = selections[0]
        return pages.clear_project_takes(kind, project_id)

    @app.post(f"{API}/projects/remote", include_in_schema=False)
    @guarded
    def project_remote(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote server request.")
        owner = _owner(request)
        if peer_id := str(body.get("peer_id") or ""):
            peer, proxy = tailscale.peer_target(peer_id)
            data = fetch_remote_projects(peer.url, proxy=proxy, timeout=8)
            if data.get("private_workshop") is not True:
                raise H3Error("This Tailscale peer is not serving private Workshop project transfers.")
            return pages.format_remote_projects(
                data, owner=owner, base_url=peer.url, proxy=proxy, force_push=True
            )
        return pages.remote_projects(
            str(body.get("url") or ""),
            str(body.get("modal_key") or ""),
            str(body.get("modal_secret") or ""),
            owner=owner,
        )

    @app.get(f"{API}/projects/tailscale", include_in_schema=False)
    @guarded
    def project_tailscale(request: Request):
        _owner(request)
        peers = tailscale.client().peers(refresh=True) if tailscale.client_enabled() else []
        return {
            "peers": [
                {
                    "id": peer.id,
                    "name": peer.name,
                    "direct": bool(getattr(peer, "direct", False)),
                    "relay": str(getattr(peer, "relay", "") or ""),
                }
                for peer in peers
            ]
        }

    @app.post(f"{API}/projects/import", include_in_schema=False)
    @guarded
    def project_import(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid import request.")
        owner = _owner(request)
        url = str(body.get("url") or "").strip()
        peer_id = str(body.get("peer_id") or "")
        direction = str(body.get("direction") or "pull")
        if direction not in {"pull", "push"}:
            raise H3Error(f"Unsupported transfer direction: {direction!r}")
        if not peer_id and not url:
            raise H3Error("Enter a remote server URL or select a Tailscale Workshop.")
        raw_items = body.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise H3Error("Select at least one project to import.")
        selections: list[tuple[str, str] | tuple[str, str, str]] = []
        progress_seed: list[tuple[str, str, str | None]] = []
        for entry in raw_items:
            if not isinstance(entry, dict) or not entry.get("kind") or not entry.get("id"):
                raise H3Error("Each item must specify kind and id.")
            kind = str(entry["kind"])
            project_id = str(entry["id"])
            if entry.get("name"):
                name = str(entry["name"])
                selections.append((kind, project_id, name))
                progress_seed.append((kind, project_id, name))
            else:
                selections.append((kind, project_id))
                progress_seed.append((kind, project_id, None))
        initial_items = build_transfer_progress_items(progress_seed)
        conflict = str(body.get("conflict") or "rename")
        if conflict not in CONFLICT_MODES:
            raise H3Error(f"Unsupported conflict mode: {conflict!r}")
        storyboard_takes = normalize_storyboard_takes(body.get("storyboard_takes"))
        headers = build_auth_headers(
            str(body.get("modal_key") or ""),
            str(body.get("modal_secret") or ""),
        ) if not peer_id else {}

        batch_noun = (
            "virtual hosts"
            if all(item["kind"] == "virtual_host" for item in initial_items)
            else ("items" if any(item["kind"] == "virtual_host" for item in initial_items) else "projects")
        )
        cancel_token = TransferCancelToken()

        def work(run: SystemRun):
            def on_progress(fraction: float | None, desc: str) -> None:
                if fraction is not None:
                    current = run.progress if run.progress is not None else 0.0
                    run.progress = max(current, min(1.0, max(0.0, float(fraction))))
                run.status = str(desc or (f"Pushing {batch_noun}…" if direction == "push" else f"Importing {batch_noun}…"))
                run.revision += 1

            def on_progress_update(snapshot: dict[str, Any]) -> None:
                frac = snapshot.get("progress")
                if frac is not None:
                    current = run.progress if run.progress is not None else 0.0
                    run.progress = max(current, min(1.0, max(0.0, float(frac))))
                if snapshot.get("status"):
                    run.status = str(snapshot["status"])
                if isinstance(snapshot.get("items"), list):
                    run.items = snapshot["items"]
                run.revision += 1

            target = url
            transport = {}
            if peer_id:
                peer, proxy = tailscale.peer_target(peer_id)
                target = peer.url
                transport["proxy"] = proxy
            if direction == "push":
                results = push_remote_projects(
                    target, selections, store=pages.services.store, runtime=pages.services.runtime_config(),
                    conflict=conflict, storyboard_takes=storyboard_takes,
                    headers=headers, progress=lambda status: on_progress(None, status),
                    on_progress_update=on_progress_update, cancel=cancel_token, **transport,
                )
            else:
                results = import_remote_projects(
                    target, selections, store=pages.services.store, runtime=pages.services.runtime_config(),
                    conflict=conflict, headers=headers, progress=on_progress,
                    on_progress_update=on_progress_update, owner=owner,
                    on_imported=pages.services.on_changed, storyboard_takes=storyboard_takes,
                    cancel=cancel_token, **transport,
                )
            final_items = list(run.items or initial_items)
            for idx, res in enumerate(results):
                if idx < len(final_items) and isinstance(res, dict):
                    final_items[idx] = apply_transfer_result_to_item(final_items[idx], res, direction=direction)
            summary = _format_import_summary(results)
            if direction == "push":
                summary = summary.replace("Import finished", "Push finished", 1)
            run.items = final_items
            run.progress = 1.0
            run.results = results
            run.message = summary
            run.status = summary
            run.revision += 1

        initial_status = (
            f"Pushing {len(selections)} {batch_noun}…"
            if direction == "push" and len(selections) > 1
            else (
                f"Importing {len(selections)} {batch_noun}…"
                if direction == "pull" and len(selections) > 1
                else "Connecting to remote server…"
            )
        )
        return start(SystemRun(
            owner, IMPORT, IMPORT, status=initial_status,
            direction=direction, peer_id=peer_id or None, url=None if peer_id else url,
            progress=0.0, items=initial_items, cancel=cancel_token,
        ), work)

    @app.post(f"{API}/projects/import/cancel", include_in_schema=False)
    @guarded
    def project_import_cancel(request: Request, body: dict = Body(default_factory=dict)):
        if not isinstance(body, dict):
            raise H3Error("Invalid abort request.")
        owner = _owner(request)
        active_run = runs[IMPORT].active(owner, IMPORT, IMPORT)
        if active_run is None or not isinstance(active_run, SystemRun) or active_run.cancel is None:
            return {"runs": run_payloads(owner)}
        terminal = {"done", "up_to_date", "skipped", "cancelled", "failed"}
        raw_index = body.get("index")
        if raw_index is not None and not body.get("all"):
            try:
                idx = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise H3Error("Invalid project index to abort.") from exc
            active_run.cancel.cancel_item(idx)
            if active_run.items and 0 <= idx < len(active_run.items):
                updated = [dict(item) for item in active_run.items]
                if updated[idx].get("state") not in terminal:
                    updated[idx]["phase"] = "Aborting…"
                    updated[idx]["detail"] = "Stopping transfer…"
                active_run.items = updated
        else:
            active_run.cancel.cancel_all()
            if active_run.items:
                updated = [dict(item) for item in active_run.items]
                for item in updated:
                    if item.get("state") not in terminal:
                        item["phase"] = "Aborting…"
                        item["detail"] = "Stopping transfer…"
                active_run.items = updated
            active_run.status = "Aborting transfer…"
        active_run.revision += 1
        return {"runs": run_payloads(owner)}

    @app.get(f"{API}/models", include_in_schema=False)
    @guarded
    def models(request: Request, refresh: bool = False, measure: bool = False):
        _owner(request)
        return pages.models_inventory(refresh=bool(refresh), measure=bool(measure))

    @app.post(f"{API}/models/review", include_in_schema=False)
    @guarded
    def models_review(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid model review request.")
        _owner(request)
        raw_keys = body.get("keys")
        if raw_keys is None and body.get("key") is not None:
            raw_keys = [body.get("key")]
        if not isinstance(raw_keys, list):
            raise H3Error("Specify model keys to review.")
        return pages.review_models_removal([str(item) for item in raw_keys])

    @app.post(f"{API}/models/download", include_in_schema=False)
    @guarded
    def models_download(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid model download request.")
        owner = _owner(request)
        manager = pages.services.model_manager
        if manager is None:
            raise H3Error("Model downloads are managed in Workshop mode.")
        raw_keys = body.get("keys")
        if not isinstance(raw_keys, list) or not raw_keys:
            raise H3Error("Select models first.")
        keys = [str(item).strip() for item in raw_keys if str(item).strip()]
        if not keys:
            raise H3Error("Select models first.")
        try:
            selected = manager._keys(keys)
        except ValueError as exc:
            raise H3Error(str(exc)) from exc

        def work(run: SystemRun):
            def on_progress(fraction: float, desc: str = "") -> None:
                run.progress = min(1.0, max(0.0, float(fraction)))
                if desc:
                    run.status = str(desc)
                run.revision += 1

            result = manager.download(selected, progress=on_progress)
            with pages.lock:
                pages._models_cache = pages._build_managed_inventory(result.rows)
                pages._models_checked_at = time.monotonic()
            run.progress = 1.0
            run.message = result.message
            run.status = result.message
            run.failed = list(result.failed)
            run.revision += 1

        return start(
            SystemRun(
                owner,
                MODELS_OP,
                MODELS_OP,
                status=f"Checking / downloading {len(selected)} model{'s' if len(selected) != 1 else ''}…",
                progress=0.0,
            ),
            work,
        )

    @app.post(f"{API}/models/remove", include_in_schema=False)
    @guarded
    def models_remove(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid model removal request.")
        _owner(request)
        raw_keys = body.get("keys")
        if raw_keys is None and body.get("key") is not None:
            raw_keys = [body.get("key")]
        if not isinstance(raw_keys, list):
            raise H3Error("Specify model keys to remove.")
        token = str(body.get("token") or "") or None
        return pages.remove_models([str(item) for item in raw_keys], token=token)

    @app.post(f"{API}/models/clear", include_in_schema=False)
    @guarded
    def models_clear(request: Request, body: dict = Body(default_factory=dict)):
        if not isinstance(body, dict):
            raise H3Error("Invalid model clear request.")
        _owner(request)
        return pages.clear_models(
            family=body.get("family"),
            clear_caches=bool(body.get("clear_caches", True)),
        )

    @app.get(f"{API}/engines", include_in_schema=False)
    @guarded
    def engines(request: Request):
        _owner(request)
        return {"engines": pages.engines()}

    @app.get(f"{API}/jobs", include_in_schema=False)
    @guarded
    def read_jobs(request: Request):
        owner = _owner(request)
        return pages.jobs_snapshot(owner)

    @app.get(f"{API}/jobs/recovery-key", include_in_schema=False)
    @guarded
    def read_recovery_key(request: Request):
        owner = _owner(request)
        return {"recovery_key": pages.recovery_key(owner)}

    @app.post(f"{API}/jobs/reconcile", include_in_schema=False)
    @guarded
    def reconcile_jobs(request: Request):
        owner = _owner(request)
        return pages.reconcile_jobs(owner)

    @app.get(f"{API}/jobs/{{job_id}}/output/{{index}}", include_in_schema=False)
    def read_job_output(job_id: str, index: int, request: Request):
        owner = _owner(request)
        try:
            job = JOBS.owned(owner, job_id)
        except (KeyError, PermissionError, ValueError) as exc:
            raise not_found() from exc
        if index < 0 or index >= len(job.outputs):
            raise not_found()
        path = job.outputs[index]
        return file_response(
            path,
            request=request,
            version=file_version(path),
            unversioned_cache="private, max-age=3600",
            filename=Path(path).name,
        )

    @app.post(f"{API}/jobs/{{job_id}}/cancel", include_in_schema=False)
    @guarded
    def cancel_job(job_id: str, request: Request):
        owner = _owner(request)
        return pages.cancel_job(owner, job_id)

    @app.post(f"{API}/jobs/{{job_id}}/retry", include_in_schema=False)
    @guarded
    def retry_job(job_id: str, request: Request, body: dict = Body(default_factory=dict)):
        if not isinstance(body, dict):
            raise H3Error("Invalid retry request.")
        owner = _owner(request)
        variants = body.get("variants")
        if not isinstance(variants, list):
            raise H3Error("Specify failed variants to retry.")
        return pages.retry_job(owner, job_id, variants, session_of(request))

    @app.post(f"{API}/jobs/{{job_id}}/retry-finishing", include_in_schema=False)
    @guarded
    def retry_job_finishing(job_id: str, request: Request, body: dict = Body(default_factory=dict)):
        if not isinstance(body, dict):
            raise H3Error("Invalid finishing retry request.")
        owner = _owner(request)
        if body.get("variant") is None:
            raise H3Error("Specify a source variant to retry finishing.")
        return pages.retry_finishing(owner, job_id, int(body["variant"]), session_of(request))

    @app.post(f"{API}/scan", include_in_schema=False)
    @guarded
    def scan(request: Request):
        owner = _owner(request)
        if pages.services.index is None or pages.services.index() is None:
            raise H3Error("Media index maintenance is unavailable.")

        def work(run: SystemRun):
            for message in pages.services.index().rebuild():
                cleaned = plain(message)
                run.status = cleaned
                run.message = cleaned
                run.revision += 1

        return start(SystemRun(owner, SCAN, SCAN, status="Scanning historical media…"), work)

    @app.get(f"{API}/run", include_in_schema=False)
    @guarded
    def read_runs(request: Request):
        return {"runs": run_payloads(_owner(request))}

    return pages
