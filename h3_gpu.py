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
CPU_ONLY_MESSAGE = (
    "No GPU backend is attached to this CPU Workshop endpoint. "
    "Open a GPU Studio endpoint (h3, h3-video, or h3-soundstage) to run GPU generation."
)


def is_cpu_only() -> bool:
    """True when serving the full UI without a GPU or ComfyUI backend."""
    return os.environ.get(CPU_ONLY_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


DATACENTER_PROFILES = frozenset({"a100", "h100", "h200", "b200", "b300"})
LARGE_VRAM_PROFILES = frozenset({"h200", "b200", "b300"})


def gpu_profile(env: Mapping[str, str] | None = None) -> str:
    """Policy selected by the launcher; no hardware queries during imports."""
    source = os.environ if env is None else env
    profile = str(source.get("H3_GPU_PROFILE", "")).strip().lower()
    return profile if profile in DATACENTER_PROFILES else "default"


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
    return gpu_profile() in {"a100", "h100"}


def requires_bf16_stage_offload() -> bool:
    return not is_large_vram_gpu()


def default_text_encoder() -> str:
    return "NVFP4 / AWQ" if supports_nvfp4() else "INT8 ConvRot"


def default_flux3_model() -> str:
    return "NVFP4 (Blackwell)" if supports_nvfp4() else "INT8 ConvRot (lower VRAM)"


def default_drama3_checkpoint() -> str:
    return "int4" if is_a100() else "fp8"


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
                enough_memory = int(memory.strip().split()[0]) >= 75000
            except (ValueError, IndexError):
                enough_memory = False
            if enough_memory or not colab:
                return "a100"
        elif match := re.search(r"\b(H100|H200|B200|B300)\b", name.upper()):
            return match.group(1).lower()
        elif "RTX PRO 6000" in name.upper():
            return "default"
    if colab:
        raise ValueError("The Studio needs RTX PRO 6000, A100 80 GB, H100, H200, B200 or B300. Select a supported GPU or use Workshop.")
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
