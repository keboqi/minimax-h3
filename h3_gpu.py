"""Lightweight GPU deployment policy, usable before Torch is installed.

Launchers detect the assigned GPU and export H3_GPU_PROFILE to setup,
background downloaders, ComfyUI and the UI. Imports never initialize CUDA.
"""
from __future__ import annotations

from collections.abc import Mapping
import os
import re
import subprocess


CPU_ONLY_ENV = "H3_CPU_ONLY"
LOCAL_GPU_ENV = "H3_LOCAL_GPU"
CPU_ONLY_MESSAGE = (
    "No GPU backend is attached to this CPU Workshop endpoint. "
    "Open the GPU Studio endpoint (h3) to run GPU generation."
)
LOCAL_GPU_CAPABILITIES: frozenset[str] = frozenset({
    "voice_design",
    "stable_audio",
    "dub_tools",
    "cohere_transcribe",
    "diarization",
    "kandinsky_imagesr_flash",
})

_LOCAL_GPU_CACHE: tuple[bool, tuple[str, int] | None] = (False, None)


def is_cpu_only(env: Mapping[str, str] | None = None) -> bool:
    """True when serving the full UI without a ComfyUI/datacenter Studio backend."""
    source = os.environ if env is None else env
    return str(source.get(CPU_ONLY_ENV, "")).strip().lower() in {"1", "true", "yes", "on"}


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
    """True when a local CUDA GPU is available for lightweight Workshop workers.

    In full Studio mode (``H3_CPU_ONLY`` unset), always returns ``True``.
    In Workshop mode (``H3_CPU_ONLY=1``), returns ``True`` only when ``H3_LOCAL_GPU`` is
    explicitly enabled (``1``/``true``/``yes``/``on``) or ``auto`` with a detected local
    NVIDIA GPU. Remote CPU Workshop endpoints leave ``H3_LOCAL_GPU`` unset or ``0``.
    """
    if not is_cpu_only(env):
        return True
    source = os.environ if env is None else env
    raw = str(source.get(LOCAL_GPU_ENV, "")).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw == "auto":
        return detect_local_gpu() is not None
    return False


def supports_local_gpu(capability: str | None = None, env: Mapping[str, str] | None = None) -> bool:
    """True when ``capability`` can run on the active Studio GPU or local Workshop GPU."""
    if not is_cpu_only(env):
        return True
    if not has_local_gpu(env):
        return False
    if capability is None:
        return True
    return capability in LOCAL_GPU_CAPABILITIES


def local_gpu_summary(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """Structured status for UI boot payloads and local Workshop startup logs."""
    enabled = has_local_gpu(env)
    info = detect_local_gpu() if enabled else None
    return {
        "enabled": enabled,
        "workshop_assist": bool(is_cpu_only(env) and enabled),
        "gpu_name": info[0] if info else "",
        "vram_mib": info[1] if info else 0,
        "capabilities": sorted(LOCAL_GPU_CAPABILITIES) if enabled else [],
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
    return "int4" if gpu_profile() in {"l4", "l40s", "a100"} else "fp8"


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
