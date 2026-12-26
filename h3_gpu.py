"""Lightweight GPU deployment policy, usable before Torch is installed.

Launchers detect the assigned GPU and export H3_GPU_PROFILE to setup,
background downloaders, ComfyUI and the UI. Imports never initialize CUDA.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
import re
import subprocess
import sys


CPU_ONLY_ENV = "H3_CPU_ONLY"
LOCAL_GPU_ENV = "H3_LOCAL_GPU"
LOCAL_STUDIO_ENV = "H3_LOCAL_STUDIO"
COMFY_ENABLED_ENV = "H3_COMFY_ENABLED"
CPU_ONLY_MESSAGE = (
    "No GPU backend is attached to this CPU Workshop endpoint. "
    "Open the GPU Studio endpoint (h3) to run GPU generation."
)
LOCAL_STUDIO_NO_COMFY_MESSAGE = (
    "ComfyUI is not attached in Local Studio mode. "
    "Start with ComfyUI enabled (--comfy / H3_COMFY_ENABLED=1) or open full GPU Studio."
)
LOCAL_GPU_CAPABILITIES: frozenset[str] = frozenset({
    "voice_design",
    "stable_audio",
    "dub_tools",
    "cohere_transcribe",
    "diarization",
    "kandinsky_imagesr_flash",
    "unlimited_svg",
})


@dataclass(frozen=True)
class CapabilitySpec:
    """Hardware and backend requirements for one runtime capability."""

    min_vram_mib: int = 0
    requires_comfy: bool = False
    linux_only: bool = False
    label: str = ""


CAPABILITY_SPECS: dict[str, CapabilitySpec] = {
    # Lightweight local-GPU Python workers (run without ComfyUI on Windows & Linux)
    "diarization": CapabilitySpec(min_vram_mib=3 * 1024, label="Speaker Diarization"),
    "dub_tools": CapabilitySpec(min_vram_mib=4 * 1024, label="Dubbing / ASR / Align Tools"),
    "voice_design": CapabilitySpec(min_vram_mib=6 * 1024, label="Qwen3-TTS VoiceDesign"),
    "cohere_transcribe": CapabilitySpec(min_vram_mib=7 * 1024, label="Cohere Transcribe 2.0"),
    "kandinsky_imagesr_flash": CapabilitySpec(min_vram_mib=7 * 1024, label="Kandinsky ImageSR Flash"),
    "stable_audio": CapabilitySpec(min_vram_mib=8 * 1024, label="Stable Audio 3 Medium"),
    "unlimited_svg": CapabilitySpec(min_vram_mib=10 * 1024, label="Unlimited-SVG"),
    # Linux Native / SGLang-Omni / vLLM local servers (remote endpoint URLs remain available anywhere)
    "drama3_serve": CapabilitySpec(min_vram_mib=26 * 1024, linux_only=True, label="Drama 3 (Native drama3-serve)"),
    "drama3_sglang": CapabilitySpec(min_vram_mib=16 * 1024, linux_only=True, label="Drama 3 (SGLang-Omni)"),
    "s2pro_local": CapabilitySpec(min_vram_mib=16 * 1024, linux_only=True, label="Fish S2 Pro (Local)"),
    "moss_asr": CapabilitySpec(min_vram_mib=18 * 1024, linux_only=True, label="MOSS ASR"),
    "nemotron_asr": CapabilitySpec(min_vram_mib=20 * 1024, linux_only=True, label="Nemotron ASR"),
    "haru_local": CapabilitySpec(min_vram_mib=20 * 1024, linux_only=True, label="Podcast Haru (Local)"),
    "basalt_local": CapabilitySpec(min_vram_mib=16 * 1024, linux_only=True, label="Basalt Local LLM"),
    "zonos3_small": CapabilitySpec(min_vram_mib=40 * 1024, linux_only=True, label="ZONOS3-Small (CuTe DSL / Remote)"),
    "vidu_s3": CapabilitySpec(min_vram_mib=24 * 1024, linux_only=True, label="Vidu S3"),
    # ComfyUI-backed engines (unlock automatically when ComfyUI is attached + VRAM fits)
    "comfy": CapabilitySpec(min_vram_mib=8 * 1024, requires_comfy=True, label="ComfyUI"),
    "kandinsky_comfy": CapabilitySpec(min_vram_mib=16 * 1024, requires_comfy=True, label="Kandinsky ImageSR (ComfyUI)"),
    "image_local": CapabilitySpec(min_vram_mib=16 * 1024, requires_comfy=True, label="Local Image Models"),
    "music_gen": CapabilitySpec(min_vram_mib=16 * 1024, requires_comfy=True, label="Local Music Generation"),
    "video_gen": CapabilitySpec(min_vram_mib=24 * 1024, requires_comfy=True, label="Local Video Generation"),
    "lip_sync": CapabilitySpec(min_vram_mib=24 * 1024, requires_comfy=True, label="Lip Sync"),
    "soundstage_geometry": CapabilitySpec(min_vram_mib=12 * 1024, requires_comfy=True, label="Soundstage Masks & Depth"),
}

_LOCAL_GPU_CACHE: tuple[bool, tuple[str, int] | None] = (False, None)
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _flag(source: Mapping[str, str], name: str) -> str:
    return str(source.get(name, "")).strip().lower()


def is_cpu_only(env: Mapping[str, str] | None = None) -> bool:
    """True when serving the Workshop UI without a ComfyUI/datacenter Studio backend."""
    source = os.environ if env is None else env
    return _flag(source, CPU_ONLY_ENV) in _TRUTHY


def is_local_studio(env: Mapping[str, str] | None = None) -> bool:
    """True when running Prism Studio locally with capability-gated hardware support."""
    source = os.environ if env is None else env
    if is_cpu_only(source):
        return False
    return _flag(source, LOCAL_STUDIO_ENV) in _TRUTHY


def comfy_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when a ComfyUI backend is attached to this process."""
    source = os.environ if env is None else env
    if is_cpu_only(source):
        return False
    raw = _flag(source, COMFY_ENABLED_ENV)
    if raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    # Local Studio defaults to no ComfyUI unless explicitly enabled with H3_COMFY_ENABLED=1.
    return not is_local_studio(source)


def has_full_studio(env: Mapping[str, str] | None = None) -> bool:
    """True when running full GPU Studio (neither CPU Workshop nor Local Studio)."""
    source = os.environ if env is None else env
    return not is_cpu_only(source) and not is_local_studio(source) and comfy_enabled(source)


def detect_local_gpu(*, refresh: bool = False) -> tuple[str, int] | None:
    """Return ``(gpu_name, total_vram_mib)`` for local GPU 0 via ``nvidia-smi``, or ``None``."""
    global _LOCAL_GPU_CACHE
    checked, cached = _LOCAL_GPU_CACHE
    if checked and not refresh:
        return cached
    detected: tuple[str, int] | None = None
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits", "-i", "0"],
            text=True, timeout=10, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if rows:
            name, _, memory = rows[0].partition(",")
            gpu_name = name.strip()
            vram_mib = int(float(memory.strip().split()[0]))
            if gpu_name and vram_mib > 0:
                detected = (gpu_name, vram_mib)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        detected = None
    _LOCAL_GPU_CACHE = (True, detected)
    return detected


def reset_local_gpu_cache() -> None:
    """Clear the cached ``nvidia-smi`` probe (primarily for tests)."""
    global _LOCAL_GPU_CACHE
    _LOCAL_GPU_CACHE = (False, None)


def has_local_gpu(env: Mapping[str, str] | None = None) -> bool:
    """True when a local CUDA GPU is available for Studio or lightweight Workshop workers.

    In full Studio mode (neither ``H3_CPU_ONLY`` nor ``H3_LOCAL_STUDIO``), always returns ``True``.
    In Local Studio mode (``H3_LOCAL_STUDIO=1``), returns ``True`` when a local NVIDIA GPU is
    detected (or ``H3_LOCAL_GPU=1``) unless explicitly disabled with ``H3_LOCAL_GPU=0``.
    In Workshop mode (``H3_CPU_ONLY=1``), returns ``True`` only when ``H3_LOCAL_GPU`` is
    explicitly enabled (``1``/``true``/``yes``/``on``) or ``auto`` with a detected local
    NVIDIA GPU. Remote CPU Workshop endpoints leave ``H3_LOCAL_GPU`` unset or ``0``.
    """
    source = os.environ if env is None else env
    if has_full_studio(source):
        return True
    raw = _flag(source, LOCAL_GPU_ENV)
    if raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    if raw == "auto" or is_local_studio(source):
        return detect_local_gpu() is not None
    return False


def _effective_vram_mib(env: Mapping[str, str] | None = None, vram_mib: int | None = None) -> int:
    if vram_mib is not None:
        return max(0, int(vram_mib))
    info = detect_local_gpu()
    if info is not None:
        return info[1]
    source = os.environ if env is None else env
    # When H3_LOCAL_GPU=1 is explicitly forced (e.g., tests or containers without nvidia-smi),
    # assume a 12 GiB consumer card so lightweight capabilities remain enabled.
    if _flag(source, LOCAL_GPU_ENV) in _TRUTHY:
        return 12 * 1024
    return 0


def supports_capability(
    capability: str,
    env: Mapping[str, str] | None = None,
    *,
    vram_mib: int | None = None,
    platform: str | None = None,
) -> bool:
    """True when ``capability`` is supported by the active hardware, OS, and attached backends."""
    source = os.environ if env is None else env
    if has_full_studio(source):
        return True
    if not has_local_gpu(source):
        return False
    spec = CAPABILITY_SPECS.get(capability)
    if spec is None:
        return False
    if is_cpu_only(source) and capability not in LOCAL_GPU_CAPABILITIES:
        return False
    if spec.requires_comfy and not comfy_enabled(source):
        return False
    active_platform = sys.platform if platform is None else platform
    if spec.linux_only and not str(active_platform).startswith("linux"):
        return False
    effective_vram = _effective_vram_mib(source, vram_mib)
    if spec.min_vram_mib > 0 and effective_vram < spec.min_vram_mib:
        return False
    return True


def supports_local_gpu(capability: str | None = None, env: Mapping[str, str] | None = None) -> bool:
    """True when ``capability`` can run on the active Studio GPU or local Workshop/Studio GPU."""
    source = os.environ if env is None else env
    if has_full_studio(source):
        return True
    if not has_local_gpu(source):
        return False
    if capability is None:
        return True
    return supports_capability(capability, source)


def supports_local_assist(capability: str, env: Mapping[str, str] | None = None) -> bool:
    """True only when Local Studio or Workshop+Local GPU explicitly enables ``capability``."""
    source = os.environ if env is None else env
    if not (is_local_studio(source) or is_cpu_only(source)):
        return False
    return supports_capability(capability, source)


def unavailable_backend_message(env: Mapping[str, str] | None = None) -> str:
    """User-facing explanation when a ComfyUI/full-Studio feature is blocked."""
    return CPU_ONLY_MESSAGE if is_cpu_only(env) else LOCAL_STUDIO_NO_COMFY_MESSAGE


def runtime_capabilities(
    env: Mapping[str, str] | None = None,
    *,
    vram_mib: int | None = None,
    platform: str | None = None,
) -> dict[str, object]:
    """Structured hardware/backend capability snapshot for UI boot payloads and System views."""
    source = os.environ if env is None else env
    full = has_full_studio(source)
    comfy = comfy_enabled(source)
    local_gpu = has_local_gpu(source)
    cpu_only = is_cpu_only(source)
    local_studio = is_local_studio(source)
    info = detect_local_gpu() if local_gpu and not full else None
    effective_vram = info[1] if info else (vram_mib or 0)
    active_platform = sys.platform if platform is None else platform

    if full:
        mode = "studio"
    elif local_studio:
        mode = "local_studio"
    elif cpu_only and local_gpu:
        mode = "workshop_gpu"
    else:
        mode = "workshop"

    def can(cap: str) -> bool:
        return supports_capability(cap, source, vram_mib=vram_mib, platform=active_platform)

    features = {
        "voice_design": can("voice_design"),
        "stable_audio": can("stable_audio"),
        "dub_tools": can("dub_tools"),
        "cohere_transcribe": can("cohere_transcribe"),
        "diarization": can("diarization"),
        "kandinsky_imagesr_flash": can("kandinsky_imagesr_flash"),
        "unlimited_svg": can("unlimited_svg"),
        "tts_dub": can("drama3_serve") or can("drama3_sglang") or can("s2pro_local") or can("zonos3_small"),
        "zonos3_small": can("zonos3_small"),
        "drama3_local": can("drama3_serve") or can("drama3_sglang") or can("comfy"),
        "lip_sync": can("lip_sync"),
        "moss_asr": can("moss_asr"),
        "nemotron_asr": can("nemotron_asr"),
        "music_gen": can("music_gen"),
        "video_gen": can("video_gen"),
        "image_local": can("image_local"),
        "podcast_local": can("haru_local"),
        "basalt_local": can("basalt_local"),
        "vidu_s3": can("vidu_s3"),
        "soundstage_geometry": can("soundstage_geometry"),
    }
    return {
        "mode": mode,
        "full_studio": full,
        "local_studio": local_studio,
        "cpu_only": cpu_only,
        "comfy": comfy,
        "local_gpu": local_gpu,
        "linux_servers": bool(full or (local_gpu and str(active_platform).startswith("linux"))),
        "gpu_name": info[0] if info else "",
        "vram_mib": int(effective_vram),
        "features": features,
    }


def local_gpu_summary(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """Structured status for UI boot payloads and local Workshop/Studio startup logs."""
    source = os.environ if env is None else env
    enabled = has_local_gpu(source)
    info = detect_local_gpu() if enabled else None
    enabled_caps = (
        sorted(cap for cap in LOCAL_GPU_CAPABILITIES if supports_capability(cap, source))
        if enabled
        else []
    )
    return {
        "enabled": enabled,
        "workshop_assist": bool((is_cpu_only(source) or is_local_studio(source)) and enabled),
        "local_studio": is_local_studio(source),
        "comfy": comfy_enabled(source),
        "gpu_name": info[0] if info else "",
        "vram_mib": info[1] if info else 0,
        "capabilities": enabled_caps,
    }


DATACENTER_PROFILES = frozenset({"l4", "l40s", "a100", "h100", "h200", "b200", "b300"})
NO_NVENC_PROFILES = frozenset({"a100", "h100", "h200", "b200", "b300"})
LARGE_VRAM_PROFILES = frozenset({"h200", "b200", "b300"})

HARU_DEFAULT_CONTEXT_TOKENS = 32768
HARU_CONTEXT_PRESETS: tuple[tuple[int, str], ...] = (
    (8192, "8K (~18 min · low VRAM)"),
    (16384, "16K (~36 min · compact)"),
    (32768, "32K (~72 min · default / 96 GB peak)"),
    (65536, "64K (~2.4 hr · H200 / B200 / B300)"),
    (131072, "128K (~4.8 hr · H200 / B200 / B300)"),
    (262144, "256K (~9.7 hr · B200 / B300 peak)"),
)
HARU_CONTEXT_TOKENS: tuple[int, ...] = tuple(tokens for tokens, _ in HARU_CONTEXT_PRESETS)


def gpu_profile(env: Mapping[str, str] | None = None) -> str:
    """Policy selected by the launcher; no hardware queries during imports."""
    source = os.environ if env is None else env
    profile = str(source.get("H3_GPU_PROFILE", "")).strip().lower()
    return profile if profile in DATACENTER_PROFILES else "default"


def is_l4() -> bool:
    return gpu_profile() == "l4"


def is_l40s() -> bool:
    return gpu_profile() == "l40s"


def is_a100() -> bool:
    return gpu_profile() == "a100"


def is_b300() -> bool:
    return gpu_profile() == "b300"


def is_large_vram_gpu(env: Mapping[str, str] | None = None) -> bool:
    """True on high-VRAM datacenter GPUs (H200, B200, B300) with ample VRAM headroom."""
    return gpu_profile(env) in LARGE_VRAM_PROFILES


def supports_nvfp4() -> bool:
    return gpu_profile() in {"default", "b200", "b300"}


def uses_pytorch_attention(env: Mapping[str, str] | None = None) -> bool:
    # Only the RTX profile has the pinned SM120 attention stack.
    return gpu_profile(env) != "default"


def default_stage_model_offload() -> bool:
    return gpu_profile() in {"l4", "l40s", "a100", "h100"}


def requires_bf16_stage_offload() -> bool:
    return not is_large_vram_gpu()


def default_text_encoder() -> str:
    return "NVFP4 / AWQ" if supports_nvfp4() else "INT8 ConvRot"


def default_flux3_model() -> str:
    return "NVFP4 (Blackwell)" if supports_nvfp4() else "INT8 ConvRot (lower VRAM)"


def default_drama3_checkpoint() -> str:
    return "nvfp4"


def haru_max_context_tokens(
    env: Mapping[str, str] | None = None,
    *,
    gpu_total_gib: float | None = None,
) -> int:
    """Maximum safe Haru ``max_model_len`` for the active GPU profile or VRAM tier.

    L4 (24 GB) peaks at 16K (for Haru-4B). L40S (48 GB), RTX PRO 6000 (96 GB, ``default``),
    and 80 GB A100/H100 peak at 32K. H200 (141 GB) peaks at 128K; B200/B300 (180–288 GB)
    unlock the full 256K (262,144) architectural limit.
    """
    profile = gpu_profile(env)
    if profile in {"b200", "b300"}:
        return 262144
    if profile == "h200":
        return 131072
    if profile == "l4":
        return 16384
    if profile in {"l40s", "a100", "h100"}:
        return 32768
    if gpu_total_gib is not None:
        if gpu_total_gib >= 175.0:
            return 262144
        if gpu_total_gib >= 130.0:
            return 131072
        if gpu_total_gib < 30.0:
            return 16384
    return HARU_DEFAULT_CONTEXT_TOKENS


def normalize_haru_context_tokens(
    value: object,
    *,
    default: int = HARU_DEFAULT_CONTEXT_TOKENS,
) -> int:
    """Parse a Haru context window (integer tokens or ``32k``/``128k`` shorthand) into ``[8192, 262144]``."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        raw = int(round(value))
    else:
        text = str(value).strip().lower().replace(",", "").replace("_", "")
        if not text:
            return default
        if text.endswith("k") and text[:-1].replace(".", "", 1).isdigit():
            raw = int(round(float(text[:-1]) * 1024))
        else:
            try:
                raw = int(round(float(text)))
            except ValueError:
                return default
    if raw <= 0:
        return default
    return max(HARU_CONTEXT_TOKENS[0], min(HARU_CONTEXT_TOKENS[-1], raw))


def clamp_haru_context_tokens(
    value: object,
    env: Mapping[str, str] | None = None,
    *,
    gpu_total_gib: float | None = None,
    enforce_gpu_cap: bool = True,
) -> int:
    """Normalize a Haru context length and optionally cap it to the active GPU's VRAM peak."""
    tokens = normalize_haru_context_tokens(value)
    if not enforce_gpu_cap:
        return tokens
    return min(tokens, haru_max_context_tokens(env, gpu_total_gib=gpu_total_gib))


def haru_context_options(
    env: Mapping[str, str] | None = None,
    *,
    gpu_total_gib: float | None = None,
    include_locked: bool = False,
) -> list[dict[str, object]]:
    """Return UI context-window presets annotated with whether the active GPU supports each tier."""
    peak = haru_max_context_tokens(env, gpu_total_gib=gpu_total_gib)
    options: list[dict[str, object]] = []
    for tokens, label in HARU_CONTEXT_PRESETS:
        supported = tokens <= peak
        if include_locked or supported:
            options.append({
                "tokens": tokens,
                "minutes": round(tokens / 450.0, 1),
                "label": label,
                "supported": supported,
            })
    return options


def attention_choices() -> list[str]:
    return (["PyTorch", "SLA", "Auto"] if uses_pytorch_attention() else
            ["Sage 2", "Kitchen", "SLA", "Veda", "Sol-Attn", "Auto"])


def normalize_attention_mode(mode: str) -> str:
    """Keep API aliases and browser choices consistent with the dense backend."""
    label = {
        "dense": "Kitchen", "kitchen": "Kitchen", "comfy-kitchen": "Kitchen",
        "sage": "Sage 2", "sage 2": "Sage 2", "sage2": "Sage 2",
        "sla": "SLA", "sla attention": "SLA", "sparse-linear": "SLA",
        "sol-attn": "Sol-Attn", "sol": "Sol-Attn", "sparse": "Sol-Attn",
        "auto": "Auto", "veda": "Veda", "pytorch": "PyTorch",
    }.get(str(mode).strip().lower(), str(mode).strip())
    if label in {"Kitchen", "PyTorch"}:
        return "PyTorch" if uses_pytorch_attention() else "Kitchen"
    return label


def migrate_h3_gpu_values(values: dict) -> None:
    """Adapt a working copy of saved H3 settings to the current device."""
    if not supports_nvfp4():
        if values.get("text_encoder") == "NVFP4 / AWQ":
            values["text_encoder"] = default_text_encoder()
        if values.get("seedvr2_model") == "7B NVFP4":
            values["seedvr2_model"] = "7B INT8"
    attention = values.get("attention_mode")
    if isinstance(attention, str):
        attention = normalize_attention_mode(attention)
        if uses_pytorch_attention() and attention not in attention_choices():
            attention = "SLA"
        values["attention_mode"] = attention


def validate_attention_mode(mode: str) -> str:
    label = normalize_attention_mode(mode)
    if uses_pytorch_attention() and label not in attention_choices():
        raise ValueError(f"{gpu_profile().upper()} supports SLA, PyTorch or Auto attention. Select one of those modes.")
    return label


def detect_profile(*, colab: bool = False) -> str:
    """Validate Colab assignments using the same detector as Terminal launches."""
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=15, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        rows = []
    if len(rows) == 1:
        name, _, memory = rows[0].partition(",")
        if re.search(r"\bA100\b", name.upper()):
            try:
                enough_memory = int(memory.strip().split()[0]) >= 38000
            except (ValueError, IndexError):
                enough_memory = False
            if enough_memory or not colab:
                return "a100"
        elif match := re.search(r"\b(L4|L40S|H100|H200|B200|B300)\b", name.upper()):
            return match.group(1).lower()
        elif "RTX PRO 6000" in name.upper():
            return "default"
    if colab:
        raise ValueError("The Studio needs RTX PRO 6000, L4, L40S, A100 (40 GB or 80 GB), H100, H200, B200 or B300. Select a supported GPU or use Workshop.")
    return "default"


def verify_cuda13_driver(profile: str, *, colab: bool = False) -> None:
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=15,
        ).strip().splitlines()[0]
        version = tuple(int(part) for part in driver.split("."))
        if (version + (0, 0, 0))[:3] < (580, 65, 6):
            guidance = "Reconnect to a newer Colab runtime." if colab else "Update the NVIDIA driver and retry."
            raise SystemExit(f"{profile.upper()} needs NVIDIA driver 580.65.06 or newer for this CUDA 13 runtime. {guidance}")
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise SystemExit(f"Cannot verify {profile.upper()} CUDA 13 driver compatibility: {exc}") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colab", action="store_true", help="Require a supported single-GPU Colab assignment")
    args = parser.parse_args()
    try:
        profile = detect_profile(colab=args.colab)
        if profile != "default":
            verify_cuda13_driver(profile, colab=args.colab)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(profile)
