"""Managed Sfumato Tela hybrid sidecar for MiniMax H3 on RTX PRO 6000 (`sm_120`).

Implements Option B (Hybrid Sidecar: `tela serve` + ComfyUI) scoped specifically to
MiniMax H3 (`T2VA`, `FL2VA`, `Ref2VA`) on RTX PRO 6000 (`gpu_profile() == "default"`):
  1. Uses the same Turbo adapter as ComfyUI (including `LightX2V Turbo Fusion v1.0 / 8-step Full`
     for the `Balanced` preset) with `:fold` loading and 2-stage native latent upscaling.
  2. Builds Tela from pinned source with the `http.cpp` RAII `Grant` fix for 2-stage `Ref2VA`
     in `tela serve`, and retains automatic fallback to `tela render` CLI subprocess execution
     specifically if `tela serve` ever returns `"cannot upgrade shared ledger gate"`.
  3. Enforces exclusive VRAM handoff (no co-residency): unloads ComfyUI VRAM before running
     Tela, and unloads Tela VRAM (`POST /free`) before any ComfyUI job runs.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Generator, Mapping
import uuid

import requests

from h3_app.tela_install import (
    _python_nvidia_lib_dirs as _python_nvidia_lib_dirs,
    apply_tela_serve_ref_grant_patch as apply_tela_serve_ref_grant_patch,
    bundled_tela_archive_is_available as bundled_tela_archive_is_available,
    bundled_tela_archive_path as bundled_tela_archive_path,
    default_tela_dir as default_tela_dir,
    prepare_tela_runtime as prepare_tela_runtime,
    tela_binary_exists as tela_binary_exists,
    tela_binary_path as tela_binary_path,
    tela_install_is_ready as tela_install_is_ready,
)
from h3_app.tela_routing import (
    H3_BACKEND_AUTO as H3_BACKEND_AUTO,
    H3_BACKEND_COMFYUI as H3_BACKEND_COMFYUI,
    H3_BACKEND_TELA as H3_BACKEND_TELA,
    _PIKA_KNOTS as _PIKA_KNOTS,
    _tela_compatible as _tela_compatible,
    compute_stage2_denoise as compute_stage2_denoise,
    describe_tela_adaptations as describe_tela_adaptations,
    resolve_effective_execution as resolve_effective_execution,
    resolve_storyboard_extend_video as resolve_storyboard_extend_video,
    resolve_tela_checkpoint_key as resolve_tela_checkpoint_key,
    resolve_tela_latent_upscaler_choice as resolve_tela_latent_upscaler_choice,
    resolve_tela_text_quant as resolve_tela_text_quant,
    resolve_tela_video_vae_keys as resolve_tela_video_vae_keys,
)
from h3_app import gpu_runtime
from h3_app.catalog import (
    DMAD_4STEP_LORA,
    DMAD_8STEP_LORA,
    PIKA_FLEX,
    RELAYVSR_OPTIONS,
    SEEDVR2_UPSCALE,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import CURRENT_JOB, JOBS, JobCancelled, check_cancelled
from h3_app.media_tools import has_encoder, libx264_preset
from h3_app.policy import (
    normalize_result_format,
    turbo_sigma_shifts,
)
from h3_app.status import StageTimings, progress_status
from h3_gpu import CPU_ONLY_MESSAGE, comfy_enabled, gpu_profile, is_cpu_only
from h3_models import (
    MODEL_SPECS,
    SEEDVR2_MODEL_CHOICES,
)
from h3_requirements import (
    TELA_VERSION as TELA_VERSION,
)

DEFAULT_TELA_PORT = int(os.getenv("H3_TELA_PORT", "8192") or "8192")
TELA_STARTUP_TIMEOUT_S = float(os.getenv("H3_TELA_STARTUP_TIMEOUT", "120") or "120")
TELA_POLL_INTERVAL_S = float(os.getenv("H3_TELA_POLL_SECONDS", "0.25") or "0.25")
LEDGER_GATE_BUG_SUBSTRING = "cannot upgrade shared ledger gate"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

H3_BACKEND_CHOICES: tuple[tuple[str, str], ...] = (
    ("Auto", H3_BACKEND_AUTO),
    ("Tela", H3_BACKEND_TELA),
    ("ComfyUI", H3_BACKEND_COMFYUI),
)
_VALID_BACKEND_MODES = frozenset({H3_BACKEND_AUTO, H3_BACKEND_TELA, H3_BACKEND_COMFYUI})
_BACKEND_SETTINGS_FILENAME = "h3_backend_settings.json"
_BACKEND_OVERRIDE_MEM: str | None = None
_BACKEND_LOCK = threading.Lock()

TELA_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "supported": (
        "Conditioning modes: Text to video (T2VA), First / last frame (FL2VA), Reference media (Ref2VA: up to 9 images, 3 videos, 3 audios)",
        "Long clips & Storyboard: Up to 60 s single clips (1,433 frames via sliding context windows), plus Storyboard Opening, Fresh cut, and 'Continues scene N' (22/39/56-frame overlap via native Tela --extend)",
        "Viggle Remake: Swap & Edit with 2-stage 2× latent upscale (:denoise refine), held-frame window continuations (--extend), and unpinned >14.4 s context windows",
        "Image engines: Ideogram 4.6 Dev (INT8/BF16, Snapback, 2/3-step Turbo LoRAs when Magic Prompt is off) and MiniMax-H3-Image (when prompt expansion is off)",
        "Upscalers: RelayVSR (2× / 4×) and SeedVR2 (3B / 7B INT8 & FP16) for video and image upscaling",
        "Base models: Quality & Speed (run via Official INT8 ConvRot), Singularity v1.3 / V2 / V3 / V3 R32 LoRA (INT8), Original (BF16)",
        "Sampling: LightX2V / Turbo Fusion (4/8-step, default for Balanced), Pika H3 Flex (6-step LCM), DMAD (4/8-step), PDMD (4-step), Normal 25-step (with LiteCa step caching)",
        "Features: 2-stage 2× Native Latent Upscale (BF16/FP16), automatic legacy VAE mapping (CrispVAE/TRT/LynnReal/LightVAE → native INT8 Video VAE), CodecOPSD, Silent Acting LoRA, and ComfyUI post-upscale / Face refine handoff",
    ),
    "comfyui_only": (
        "Viggle Remake pinned >345-frame (>14.4 s) context-windowed runs (Tela rejects --window-frames with --keyframe-until > 0)",
        "Ideogram 4.6 Magic Prompt, MiniMax-H3-Image prompt expansion, and SeedVR2 MXFP8 / NVFP4 quantizations",
        "10Eros v1.0 baked hybrid Turbo checkpoints and Larry v4-600 EMA custom sampler",
        "Qwen3.5 9B projection text encoder and FL2VA optional voice-reference audio slots",
        "Temporal 4× motion-de-smear latent upscaler and H3 Regenerate 2K Stage-2 refiner",
        "Cross-adapter Stage-2 refinement LoRA switching (when Stage-2 LoRA differs from generation LoRA)",
    ),
}

TELA_SEEDVR2_QUANT_MAP: dict[str, str] = {
    "7B FP16": "fp16",
    "7B INT8": "int8",
    "3B FP16": "fp16",
    "3B INT8": "int8",
    "7B Sharp FP16": "fp16",
}

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", "none", "disabled"})


_COMFY_VRAM_RELEASER: Callable[[float], None] | None = None
_RELEASER_LOCK = threading.Lock()


def configure_comfy_vram_releaser(releaser: Callable[[float], None] | None) -> None:
    """Register the host application's synchronous ComfyUI VRAM releaser (`free_comfy_vram`)."""
    global _COMFY_VRAM_RELEASER
    with _RELEASER_LOCK:
        _COMFY_VRAM_RELEASER = releaser


def _backend_settings_path(runtime: RuntimeConfig | None = None) -> Path | None:
    ws_dir = os.getenv("H3_WORKSPACE_DIR", "").strip()
    if ws_dir:
        return Path(ws_dir).expanduser().resolve() / _BACKEND_SETTINGS_FILENAME
    out_dir = getattr(runtime, "outputs_dir", None) or getattr(runtime, "output_dir", None)
    if out_dir is not None:
        return Path(out_dir).resolve() / ".h3-page" / _BACKEND_SETTINGS_FILENAME
    script_dir = getattr(runtime, "script_dir", None)
    if script_dir is not None:
        return Path(script_dir).resolve() / "h3" / _BACKEND_SETTINGS_FILENAME
    return None


def _normalize_backend_mode(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    if val in _VALID_BACKEND_MODES:
        return val
    if val in _FALSY or val == "comfy":
        return H3_BACKEND_COMFYUI
    if val in _TRUTHY or val in {"strict", "tela_only", "tela-only"}:
        return H3_BACKEND_TELA
    return H3_BACKEND_AUTO


def get_h3_backend_mode(
    runtime: RuntimeConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the active H3 backend preference (`'auto'`, `'tela'`, or `'comfyui'`)."""
    if env is not None and "H3_BACKEND_MODE" in env:
        return _normalize_backend_mode(env.get("H3_BACKEND_MODE"))
    if env is not None and "H3_TELA_ENABLED" in env:
        raw = str(env.get("H3_TELA_ENABLED", "")).strip().lower()
        if raw in _FALSY:
            return H3_BACKEND_COMFYUI
        if raw in {"tela", "strict", "tela_only"}:
            return H3_BACKEND_TELA
        return H3_BACKEND_AUTO

    with _BACKEND_LOCK:
        if _BACKEND_OVERRIDE_MEM in _VALID_BACKEND_MODES:
            return str(_BACKEND_OVERRIDE_MEM)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            path = _backend_settings_path(runtime)
            if path is not None and path.is_file():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    saved = str(payload.get("mode", "")).strip().lower()
                    if saved in _VALID_BACKEND_MODES:
                        return saved
                except (OSError, ValueError, TypeError, AttributeError):
                    pass

    source = os.environ if env is None else env
    if "H3_BACKEND_MODE" in source:
        return _normalize_backend_mode(source.get("H3_BACKEND_MODE"))
    raw_env = str(source.get("H3_TELA_ENABLED", "auto")).strip().lower()
    if raw_env in _FALSY:
        return H3_BACKEND_COMFYUI
    if raw_env in {"tela", "strict", "tela_only"}:
        return H3_BACKEND_TELA
    return H3_BACKEND_AUTO


def set_h3_backend_mode(mode: str, runtime: RuntimeConfig | None = None) -> str:
    """Persist and apply the H3 backend preference (`'auto'`, `'tela'`, or `'comfyui'`)."""
    global _BACKEND_OVERRIDE_MEM
    cleaned = str(mode or "").strip().lower()
    if cleaned not in _VALID_BACKEND_MODES:
        raise H3Error(f"Backend must be one of: {', '.join(val for _, val in H3_BACKEND_CHOICES)}.")
    with _BACKEND_LOCK:
        _BACKEND_OVERRIDE_MEM = cleaned
        if "PYTEST_CURRENT_TEST" not in os.environ or runtime is not None:
            path = _backend_settings_path(runtime)
            if path is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps({"mode": cleaned}, indent=2) + "\n", encoding="utf-8")
                    tmp.replace(path)
                except OSError:
                    pass
    if cleaned == H3_BACKEND_COMFYUI:
        free_tela_vram()
    return cleaned


def reset_h3_backend_mode_for_tests() -> None:
    global _BACKEND_OVERRIDE_MEM
    with _BACKEND_LOCK:
        _BACKEND_OVERRIDE_MEM = None


def tela_hardware_available(
    runtime: RuntimeConfig,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Return `(available, reason)` for Tela sidecar hardware/runtime availability (ignoring ComfyUI mode toggle)."""
    source = os.environ if env is None else env
    allow_any_gpu = str(source.get("H3_TELA_ALLOW_ANY_GPU", "")).strip().lower() in _TRUTHY
    profile = gpu_profile(source)
    if profile != "default" and not allow_any_gpu:
        return False, f"Tela sidecar targets RTX PRO 6000 (sm_120), current GPU profile is '{profile}'"
    raw = str(source.get("H3_TELA_ENABLED", "auto")).strip().lower()
    if raw in _TRUTHY:
        return True, "H3_TELA_ENABLED=1"
    if tela_binary_exists(runtime):
        return True, "Tela sm_120 binary installed on RTX PRO 6000"
    allow_bundled_in_pytest = str(source.get("H3_TELA_ALLOW_BUNDLED_AUTO", "")).strip().lower() in _TRUTHY
    if ("PYTEST_CURRENT_TEST" not in os.environ or allow_bundled_in_pytest) and bundled_tela_archive_is_available(runtime):
        return True, "Bundled Tela sm_120 runtime ready on RTX PRO 6000"
    return False, "Tela binary not installed"


def tela_routing_enabled(
    runtime: RuntimeConfig,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Return `(enabled, reason)` for Tela sidecar routing on the current GPU profile and backend preference."""
    mode = get_h3_backend_mode(runtime, env=env)
    if mode == H3_BACKEND_COMFYUI:
        return False, "Backend set to ComfyUI"
    return _routing_enabled(mode, tela_hardware_available(runtime, env=env), env)


def _routing_enabled(mode, hardware, env):
    if mode == H3_BACKEND_COMFYUI:
        return False, "Backend set to ComfyUI"
    source = os.environ if env is None else env
    raw = str(source.get("H3_TELA_ENABLED", "auto")).strip().lower()
    if raw in _FALSY and mode != H3_BACKEND_TELA:
        return False, "H3_TELA_ENABLED is disabled"
    avail, reason = hardware
    if avail:
        return True, reason
    if mode == H3_BACKEND_TELA:
        # Allow explicit UI 'Tela' selection on RTX PRO 6000 to unpack or build on demand.
        profile = gpu_profile(source)
        allow_any_gpu = str(source.get("H3_TELA_ALLOW_ANY_GPU", "")).strip().lower() in _TRUTHY
        if profile == "default" or allow_any_gpu:
            return True, "Backend explicitly set to Tela"
    return False, reason


@dataclass(frozen=True)
class BackendRoutingContext:
    """One preference and hardware snapshot per request or storyboard refresh."""

    mode: str
    hardware: tuple[bool, str]
    enabled: tuple[bool, str]


def backend_routing_context(runtime: RuntimeConfig, *, env: Mapping[str, str] | None = None) -> BackendRoutingContext:
    mode = get_h3_backend_mode(runtime, env=env)
    hardware = tela_hardware_available(runtime, env=env)
    return BackendRoutingContext(mode, hardware, _routing_enabled(mode, hardware, env))


def can_route_to_tela(
    request: Any,
    runtime: RuntimeConfig,
    *,
    requested_values: Mapping[str, Any] | None = None,
    storyboard: Any = None,
    storyboard_outputs: dict[str, str] | None = None,
    remake: Any = None,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Check whether an H3 generation request can run on Tela instead of ComfyUI."""
    enabled, reason = tela_routing_enabled(runtime, env=env)
    if not enabled:
        return False, reason
    return _tela_compatible(request, runtime, requested_values, storyboard, remake)


def can_route_ideogram46_to_tela(
    request: Any,
    runtime: RuntimeConfig,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Check whether an Ideogram 4.6 Dev request can run on Tela."""
    enabled, reason = tela_routing_enabled(runtime, env=env)
    if not enabled:
        return False, reason
    if bool(getattr(request, "magic_prompt", False)):
        return False, "Ideogram 4.6 Magic Prompt uses ComfyUI (turn Magic Prompt Off to use Tela)"
    return True, "Eligible for Tela sidecar"


def can_route_h3_image_to_tela(
    request: Any,
    runtime: RuntimeConfig,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Check whether a MiniMax-H3-Image request can run on Tela."""
    enabled, reason = tela_routing_enabled(runtime, env=env)
    if not enabled:
        return False, reason
    if bool(getattr(request, "expand_prompt", False)):
        return False, "MiniMax H3 Image prompt expansion uses ComfyUI (turn Expand Prompt Off to use Tela)"
    return True, "Eligible for Tela sidecar"


def can_route_upscaler_to_tela(
    option: str,
    runtime: RuntimeConfig,
    *,
    seedvr2_model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Check whether a RelayVSR (2x/4x) or SeedVR2 (3B/7B INT8/FP16) upscale can run on Tela."""
    enabled, reason = tela_routing_enabled(runtime, env=env)
    if not enabled:
        return False, reason
    if option in RELAYVSR_OPTIONS:
        return True, "Eligible for Tela RelayVSR"
    if option == SEEDVR2_UPSCALE:
        choice = str(seedvr2_model or "").strip()
        if choice in TELA_SEEDVR2_QUANT_MAP:
            return True, f"Eligible for Tela SeedVR2 ({choice})"
        return False, f"SeedVR2 {choice or 'model'} quantization uses ComfyUI"
    return False, f"{option} uses ComfyUI"


def _describe_simple_backend_routing(
    runtime: RuntimeConfig | None,
    *,
    compatible: tuple[bool, str],
    eligible_reason: str = "Native sm_120 C++/CUDA execution",
    env: Mapping[str, str] | None = None,
    context: BackendRoutingContext | None = None,
) -> dict[str, Any]:
    """Describe Tela vs ComfyUI routing for single-check models (Ideogram 4.6, H3-Image, Upscalers)."""
    if context is None:
        if runtime is None:
            mode = get_h3_backend_mode(None, env=env)
            hw_ok, hw_reason = False, "Tela sidecar unavailable"
            enabled, en_reason = False, hw_reason
        else:
            context = backend_routing_context(runtime, env=env)
            mode = context.mode
            hw_ok, hw_reason = context.hardware
            enabled, en_reason = context.enabled
    else:
        mode = context.mode
        hw_ok, hw_reason = context.hardware
        enabled, en_reason = context.enabled

    eligible = enabled
    reason = en_reason
    if eligible:
        eligible, reason = compatible
    blocked = mode == H3_BACKEND_TELA and not eligible
    if mode == H3_BACKEND_COMFYUI:
        headline = "ComfyUI (selected)"
        reason = "Backend manually set to ComfyUI."
    elif eligible:
        headline = "Tela C++ sidecar"
        reason = eligible_reason
    elif blocked:
        headline = "Incompatible with Tela-only mode"
        reason = f"{reason}. Switch Backend to Auto or ComfyUI, or change that setting."
    else:
        headline = "ComfyUI (auto fallback)" if hw_ok else "ComfyUI"
        if not hw_ok:
            reason = hw_reason
    active_backend = H3_BACKEND_TELA if eligible or blocked else H3_BACKEND_COMFYUI
    return {
        "mode": mode,
        "active_backend": active_backend,
        "blocked": blocked,
        "tela_available": hw_ok or eligible,
        "headline": headline,
        "reason": reason,
    }


def describe_ideogram46_backend_routing(
    request: Any,
    runtime: RuntimeConfig | None,
    *,
    env: Mapping[str, str] | None = None,
    context: BackendRoutingContext | None = None,
) -> dict[str, Any]:
    """Describe the execution backend for an Ideogram 4.6 Dev request."""
    compat = (
        (False, "Ideogram 4.6 Magic Prompt uses ComfyUI (turn Magic Prompt Off to use Tela)")
        if bool(getattr(request, "magic_prompt", False))
        else (True, "Eligible for Tela sidecar")
    )
    return _describe_simple_backend_routing(
        runtime,
        compatible=compat,
        eligible_reason="Native sm_120 C++/CUDA execution (Ideogram 4.6)",
        env=env,
        context=context,
    )


def describe_h3_image_backend_routing(
    request: Any,
    runtime: RuntimeConfig | None,
    *,
    env: Mapping[str, str] | None = None,
    context: BackendRoutingContext | None = None,
) -> dict[str, Any]:
    """Describe the execution backend for a MiniMax-H3-Image request."""
    compat = (
        (False, "MiniMax H3 Image prompt expansion uses ComfyUI (turn Expand Prompt Off to use Tela)")
        if bool(getattr(request, "expand_prompt", False))
        else (True, "Eligible for Tela sidecar")
    )
    return _describe_simple_backend_routing(
        runtime,
        compatible=compat,
        eligible_reason="Native sm_120 C++/CUDA execution (MiniMax H3 Image)",
        env=env,
        context=context,
    )


def describe_upscaler_backend_routing(
    option: str,
    runtime: RuntimeConfig | None,
    *,
    seedvr2_model: str | None = None,
    env: Mapping[str, str] | None = None,
    context: BackendRoutingContext | None = None,
) -> dict[str, Any]:
    """Describe the execution backend for RelayVSR or SeedVR2 upscaling."""
    if option in RELAYVSR_OPTIONS:
        compat = (True, "Eligible for Tela RelayVSR")
        ok_reason = f"Native sm_120 C++/CUDA execution ({option})"
    elif option == SEEDVR2_UPSCALE:
        choice = str(seedvr2_model or "").strip()
        if choice in TELA_SEEDVR2_QUANT_MAP:
            compat = (True, f"Eligible for Tela SeedVR2 ({choice})")
            ok_reason = f"Native sm_120 C++/CUDA execution (SeedVR2 {choice})"
        else:
            compat = (False, f"SeedVR2 {choice or 'model'} quantization uses ComfyUI")
            ok_reason = ""
    else:
        compat = (False, f"{option} uses ComfyUI")
        ok_reason = ""
    return _describe_simple_backend_routing(
        runtime,
        compatible=compat,
        eligible_reason=ok_reason or "Native sm_120 C++/CUDA execution",
        env=env,
        context=context,
    )


def describe_h3_backend_routing(
    request: Any,
    runtime: RuntimeConfig,
    *,
    requested_values: Mapping[str, Any] | None = None,
    storyboard: Any = None,
    storyboard_outputs: dict[str, str] | None = None,
    remake: Any = None,
    env: Mapping[str, str] | None = None,
    context: BackendRoutingContext | None = None,
) -> dict[str, Any]:
    """Describe the backend using the same eligibility rules as generation."""
    context = context or backend_routing_context(runtime, env=env)
    mode = context.mode
    hw_ok, hw_reason = context.hardware
    eligible, reason = context.enabled
    if eligible:
        eligible, reason = _tela_compatible(request, runtime, requested_values, storyboard, remake)
    blocked = mode == H3_BACKEND_TELA and not eligible
    adaptations = []
    if mode == H3_BACKEND_COMFYUI:
        headline = "ComfyUI (selected)"
        reason = "Backend manually set to ComfyUI."
    elif eligible:
        headline = "Tela C++ sidecar"
        adaptations = describe_tela_adaptations(request, requested_values=requested_values, storyboard=storyboard)
        reason = " · ".join(adaptations) if adaptations else "Native sm_120 C++/CUDA execution"
    elif blocked:
        headline = "Incompatible with Tela-only mode"
        reason = f"{reason}. Switch Backend to Auto or ComfyUI, or change that setting."
    else:
        headline = "ComfyUI (auto fallback)" if hw_ok else "ComfyUI"
        if not hw_ok:
            reason = hw_reason
    active_backend = H3_BACKEND_TELA if eligible or blocked else H3_BACKEND_COMFYUI
    effective = resolve_effective_execution(
        request,
        active_backend=active_backend,
        blocked=blocked,
        requested_values=requested_values,
    )
    return {
        "mode": mode,
        "active_backend": active_backend,
        "blocked": blocked,
        "tela_available": hw_ok or eligible,
        "headline": headline,
        "reason": reason,
        "adaptations": adaptations,
        "effective": effective,
        "capabilities": {k: list(v) for k, v in TELA_CAPABILITIES.items()},
    }


@dataclass(frozen=True)
class TelaServerKey:
    """Engine-level flags passed at `tela serve` startup (`HttpPolicy::deny` over HTTP)."""

    models_dir: str
    text_encoder: str
    video_vae: str
    video_vae_decode: str | None
    audio_vae: str
    dit_quant: str
    text_quant: str
    vae_dec_quant: str
    attn_fp4: bool
    video_codec: str
    video_preset: str

    def cli_args(self) -> list[str]:
        args = [
            "--models",
            self.models_dir,
            "--text-encoder",
            self.text_encoder,
            "--video-vae",
            self.video_vae,
            "--audio-vae",
            self.audio_vae,
            "--quant",
            f"dit={self.dit_quant}",
            "--quant",
            f"text={self.text_quant}",
            "--quant",
            f"vae-video-dec={self.vae_dec_quant}",
        ]
        if self.video_vae_decode:
            args.extend(["--video-vae-decode", self.video_vae_decode])
        if self.attn_fp4:
            args.extend(["--quant", "attn=fp4"])
        if self.video_codec:
            args.extend(["--video-codec", self.video_codec])
        if self.video_preset:
            args.extend(["--video-preset", self.video_preset])
        return args


@dataclass(frozen=True)
class TelaRenderPlan:
    server_key: TelaServerKey
    model_filename: str
    prompt: str
    stage1_width: int
    stage1_height: int
    output_width: int
    output_height: int
    frames: int
    seed: int
    steps: int
    cfg: float
    sampler: str
    loras: tuple[str, ...]
    options: tuple[str, ...]
    refs: tuple[str, ...]
    result_format: str
    output_prefix: str | None = None
    is_two_stage_ref2va: bool = False
    prefer_cli: bool = False

    @property
    def spark_on(self) -> bool:
        return "spark=on" in self.options

    def http_video_payload(self) -> dict[str, Any]:
        has_knots = any(opt.startswith("knots=") for opt in self.options)
        payload: dict[str, Any] = {
            "model": self.model_filename,
            "prompt": self.prompt,
            "size": f"{self.stage1_width}x{self.stage1_height}",
            "frames": int(self.frames),
            "seed": int(self.seed),
            "cfg": float(self.cfg),
            "sampler": self.sampler,
        }
        if not has_knots:
            payload["steps"] = int(self.steps)
        if self.loras:
            payload["lora"] = list(self.loras)
        if self.options:
            payload["options"] = list(self.options)
        if self.refs:
            payload["refs"] = list(self.refs)
        return payload

    def cli_render_command(self, binary: Path, out_mp4: Path) -> list[str]:
        has_knots = any(opt.startswith("knots=") for opt in self.options)
        cmd = [
            str(binary),
            "render",
            "--offline",
            "--preview",
            "off",
            "--metadata",
            "none",
            *self.server_key.cli_args(),
            "--checkpoint",
            self.model_filename,
            "--prompt",
            self.prompt,
            "--size",
            f"{self.stage1_width}x{self.stage1_height}",
            "--frames",
            str(int(self.frames)),
            "--seed",
            str(int(self.seed)),
            "--cfg",
            f"{self.cfg:g}",
            "--sampler",
            self.sampler,
        ]
        if not has_knots:
            cmd.extend(["--steps", str(int(self.steps))])
        for lora in self.loras:
            cmd.extend(["--lora", lora])
        for opt in self.options:
            key, _, val = opt.partition("=")
            cmd.extend([f"--{key}", val])
        for ref in self.refs:
            cmd.extend(["--ref", ref])
        cmd.extend(["-o", str(out_mp4)])
        return cmd


def _resolve_model_path(runtime: RuntimeConfig, model_key: str) -> Path:
    spec = MODEL_SPECS[model_key]
    return (runtime.comfy_dir / "models" / spec.folder / spec.local_name).resolve()


def _resolve_input_media_path(raw: str, runtime: RuntimeConfig) -> Path:
    candidate = Path(str(raw).strip())
    if candidate.is_absolute():
        return candidate
    input_dir = getattr(runtime, "input_dir", None)
    if input_dir is not None:
        staged = Path(input_dir) / candidate
        if staged.is_file():
            return staged.resolve()
    return candidate.resolve()


def build_ideogram46_tela_command(
    binary: Path,
    runtime: RuntimeConfig,
    *,
    prompt: str,
    model_key: str,
    text_encoder_key: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    reference_paths: tuple[Path | str, ...] = (),
    snapback: bool = True,
    lora_keys: tuple[str, ...] = (),
    output_path: Path,
) -> list[str]:
    """Build a `tela render` command for Ideogram 4.6 Dev T2I or multi-ref editing."""
    models_dir = (runtime.comfy_dir / "models").resolve()
    dit_path = _resolve_model_path(runtime, model_key)
    te_path = _resolve_model_path(runtime, text_encoder_key)
    vae_path = _resolve_model_path(runtime, "flux3_vae")
    dit_quant = "bf16" if "bf16" in model_key else "int8"
    te_quant = "bf16" if "bf16" in text_encoder_key else "int8"
    cmd = [
        str(binary),
        "render",
        "--offline",
        "--preview",
        "off",
        "--metadata",
        "none",
        "--models",
        str(models_dir),
        "--checkpoint",
        str(dit_path),
        "--text-encoder",
        str(te_path),
        "--vae",
        str(vae_path),
        "--quant",
        f"dit={dit_quant}",
        "--quant",
        f"text={te_quant}",
        "--sampler",
        "euler",
        "--steps",
        str(int(steps)),
        "--cfg",
        "1.0",
        "--size",
        f"{int(width)}x{int(height)}",
        "--seed",
        str(int(seed)),
    ]
    if lora_keys:
        for lora_key in lora_keys:
            cmd.extend(["--lora", f"{_resolve_model_path(runtime, lora_key)}:1:fold"])
    else:
        cmd.extend(["--lora", "none"])
    if reference_paths:
        for ref in reference_paths:
            cmd.extend(["--ref", str(Path(ref).resolve())])
        cmd.extend(["--snapback", "on" if snapback else "off"])
    cmd.extend(["--prompt", prompt, "-o", str(output_path)])
    return cmd


def build_h3_image_tela_command(
    binary: Path,
    runtime: RuntimeConfig,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    reference_paths: tuple[Path | str, ...] = (),
    output_path: Path,
) -> list[str]:
    """Build a `tela render` command for MiniMax-H3-Image T2I or multi-ref editing."""
    models_dir = (runtime.comfy_dir / "models").resolve()
    dit_path = _resolve_model_path(runtime, "h3_image_dit")
    te_path = _resolve_model_path(runtime, "text_encoder_int8")
    vae_path = _resolve_model_path(runtime, "h3_image_vae")
    cmd = [
        str(binary),
        "render",
        "--offline",
        "--preview",
        "off",
        "--metadata",
        "none",
        "--models",
        str(models_dir),
        "--checkpoint",
        str(dit_path),
        "--text-encoder",
        str(te_path),
        "--image-vae",
        str(vae_path),
        "--quant",
        "dit=int8",
        "--quant",
        "text=int8",
        "--lora",
        "none",
        "--sampler",
        "euler",
        "--steps",
        "6",
        "--cfg",
        "1.0",
        "--size",
        f"{int(width)}x{int(height)}",
        "--frames",
        "1",
        "--seed",
        str(int(seed)),
    ]
    for ref in reference_paths:
        cmd.extend(["--ref", str(Path(ref).resolve())])
    cmd.extend(["--prompt", prompt, "-o", str(output_path)])
    return cmd


def build_upscaler_tela_command(
    binary: Path,
    runtime: RuntimeConfig,
    *,
    option: str,
    source_path: Path | str,
    output_path: Path,
    seed: int,
    scale: int | float = 2,
    seedvr2_model: str | None = None,
    is_image: bool = False,
) -> list[str]:
    """Build a standalone `tela render -i <src> --upscaler <spec>` command for RelayVSR or SeedVR2."""
    models_dir = (runtime.comfy_dir / "models").resolve()
    if option in RELAYVSR_OPTIONS:
        relay_scale = RELAYVSR_OPTIONS[option]
        dit_path = _resolve_model_path(runtime, f"relayvsr_{relay_scale}x_dit")
        vae_path = _resolve_model_path(runtime, f"relayvsr_{relay_scale}x_vae")
        upscaler_spec = f"{dit_path}:x{relay_scale}:vae={vae_path}:quant=int8:seed={int(seed)}"
    elif option == SEEDVR2_UPSCALE:
        choice = str(seedvr2_model or "").strip()
        if choice not in TELA_SEEDVR2_QUANT_MAP:
            raise H3Error(f"SeedVR2 {choice} is not supported on Tela.")
        dit_path = _resolve_model_path(runtime, SEEDVR2_MODEL_CHOICES[choice])
        vae_path = _resolve_model_path(runtime, "seedvr2_vae")
        quant = TELA_SEEDVR2_QUANT_MAP[choice]
        scale_val = max(1.0, float(scale))
        scale_str = str(int(scale_val)) if scale_val.is_integer() else f"{scale_val:g}"
        upscaler_spec = f"{dit_path}:x{scale_str}:vae={vae_path}:quant={quant}:seed={int(seed)}"
    else:
        raise H3Error(f"Upscaler {option} is not supported on Tela.")

    cmd = [
        str(binary),
        "render",
        "--offline",
        "--preview",
        "off",
        "--metadata",
        "none",
        "--models",
        str(models_dir),
        "-i",
        str(Path(source_path).resolve()),
        "--upscaler",
        upscaler_spec,
    ]
    if not is_image:
        is_rtx_default = gpu_profile() == "default"
        use_nvenc = is_rtx_default and has_encoder("h264_nvenc")
        cmd.extend([
            "--video-codec",
            "h264_nvenc" if use_nvenc else "libx264",
            "--video-preset",
            "p4" if use_nvenc else libx264_preset("fast"),
        ])
    cmd.extend(["-o", str(output_path)])
    return cmd


def build_tela_render_plan(
    request: Any,
    prepared: Any,
    runtime: RuntimeConfig,
    *,
    dit_quant: str,
    text_quant: str,
    video_vae_name: str,
    video_vae_decode_name: str | None,
    vae_dec_quant: str,
    output_prefix: str | None = None,
    storyboard: Any = None,
    remake: Any = None,
) -> TelaRenderPlan:
    """Construct the deterministic `TelaRenderPlan` for `tela serve` and `tela render` fallback."""
    if remake is not None:
        from h3_app.remake.model import KEYFRAME_UNTIL, STEPS as REMAKE_STEPS, refine_tail_steps

        remake_lora = MODEL_SPECS[remake.lora_key].local_name
        loras_remake = (f"{remake_lora}:1:fold",)
        sigma_vals = [float(part.strip()) for part in str(remake.sigmas).split(",") if part.strip()]
        knots_csv = ",".join(f"{val:g}" for val in sigma_vals)
        has_active_pins = any(pin is not None for pin in getattr(remake, "pins", ()))
        keyframe_until = KEYFRAME_UNTIL if has_active_pins else 0.0
        options_remake: list[str] = [
            "remake=on",
            f"keyframe-until={keyframe_until:g}",
            "audio=forced",
            f"knots={knots_csv}",
        ]
        if getattr(remake, "pins", ()):
            pins_csv = ",".join("none" if pin is None else str(int(pin)) for pin in remake.pins)
            options_remake.append(f"pins={pins_csv}")

        has_upscale = bool(request.finishing.latent_upscale and getattr(prepared, "latent_upscale_model_name", None))
        stage1_w = int(getattr(prepared, "latent_source_width", prepared.resolved_width) if has_upscale else prepared.resolved_width)
        stage1_h = int(getattr(prepared, "latent_source_height", prepared.resolved_height) if has_upscale else prepared.resolved_height)
        if has_upscale:
            refine_steps = refine_tail_steps(
                remake.sigmas,
                int(request.finishing.latent_upscale_refine_steps),
            )
            idx = max(0, min(len(sigma_vals) - 2, len(sigma_vals) - 1 - int(refine_steps)))
            denoise = round(float(sigma_vals[idx]), 6)
            options_remake.append(
                f"latent-upscaler={prepared.latent_upscale_model_name}:x2"
                f":denoise={denoise:g}:steps={refine_steps}:sampler=euler"
            )

        if getattr(remake, "held_frames", None):
            held_path = _resolve_input_media_path(remake.held_frames, runtime)
            options_remake.append(f"extend={held_path}:head:no-audio:soft")

        cw = getattr(prepared, "context_windows", None)
        if cw:
            options_remake.append(f"window-frames={int(cw['context_length'])}")
            options_remake.append(f"window-overlap={int(cw['context_overlap'])}")

        attn_label = str(prepared.plan.effective.sampling.attention_mode).strip().lower()
        spark_on = attn_label not in {"kitchen", "pytorch", "dense"}
        options_remake.append("spark=on" if spark_on else "spark=off")
        if spark_on:
            options_remake.append("spark-min-rows=8192")
        refs_remake = (
            str(_resolve_input_media_path(remake.source_video, runtime)),
            *(str(_resolve_input_media_path(pic, runtime)) for pic in remake.pictures),
        )
        is_rtx_default = gpu_profile() == "default"
        use_nvenc = is_rtx_default and has_encoder("h264_nvenc")
        server_key = TelaServerKey(
            models_dir=str((runtime.comfy_dir / "models").resolve()),
            text_encoder=prepared.selected_text_encoder,
            video_vae=video_vae_name,
            video_vae_decode=video_vae_decode_name,
            audio_vae=prepared.models.audio_vae,
            dit_quant=dit_quant,
            text_quant=text_quant,
            vae_dec_quant=vae_dec_quant,
            attn_fp4=is_rtx_default,
            video_codec="h264_nvenc" if use_nvenc else "libx264",
            video_preset="p4" if use_nvenc else libx264_preset("fast"),
        )
        return TelaRenderPlan(
            server_key=server_key,
            model_filename=prepared.selected_model,
            prompt=request.media.prompt,
            stage1_width=stage1_w,
            stage1_height=stage1_h,
            output_width=int(prepared.resolved_width),
            output_height=int(prepared.resolved_height),
            frames=int(remake.frames),
            seed=int(prepared.actual_seed),
            steps=int(REMAKE_STEPS),
            cfg=1.0,
            sampler="euler",
            loras=loras_remake,
            options=tuple(options_remake),
            refs=refs_remake,
            result_format="Video",
            output_prefix=remake.output_prefix or output_prefix,
            is_two_stage_ref2va=bool(has_upscale and refs_remake),
            prefer_cli=False,
        )
    use_turbo = str(prepared.plan.effective.generation_mode).strip().lower() == "turbo"
    use_pika = use_turbo and prepared.selected_turbo == PIKA_FLEX
    sampler = "lcm" if use_pika else "euler"
    cfg = 1.0
    shifts = (
        turbo_sigma_shifts(prepared.selected_turbo, prepared.turbo_lora_name)
        if use_turbo
        else None
    )
    if shifts is not None:
        video_shift, audio_shift = float(shifts[0]), float(shifts[1])
    elif use_turbo:
        video_shift = 12.0
        audio_shift = (
            2.0
            if prepared.selected_turbo in {DMAD_4STEP_LORA, DMAD_8STEP_LORA}
            else 3.0
        )
    else:
        video_shift, audio_shift = 6.0, 3.0

    loras: list[str] = []
    if use_turbo and prepared.turbo_lora_name:
        strength = float(prepared.turbo_strength)
        loras.append(f"{prepared.turbo_lora_name}:{strength:g}:fold")
    if prepared.singularity_r32:
        r32_name = MODEL_SPECS["singularity_v3_r32_lora"].local_name
        loras.append(f"{r32_name}:1.0:fold")
    if prepared.silent_acting_lora_name:
        loras.append(f"{prepared.silent_acting_lora_name}:{float(prepared.silent_acting_strength):g}")
    # Tela rejects `--ref-tokens codec` on windowed runs that include a guide video.
    allow_codecopsd = bool(
        prepared.effective_codecopsd
        and not (prepared.context_windows and prepared.refs_v)
    )
    if allow_codecopsd:
        codec_name = MODEL_SPECS["codecopsd_ref2va_v1_lora"].local_name
        loras.append(f"{codec_name}:1.0:ref")

    result_format = normalize_result_format(request.output.result_format)
    options: list[str] = [f"shift={video_shift:g}/{audio_shift:g}"]
    if result_format in {"Video", "Audio"}:
        options.append("audio=generate")
    if use_pika:
        knots = ",".join(f"{k:g}" if k in {0.0, 1.0} else f"{k:.6f}".rstrip("0").rstrip(".") for k in _PIKA_KNOTS)
        options.append(f"knots={knots}")
    if not use_turbo and int(prepared.effective_steps) >= 10 and not prepared.context_windows:
        options.append("step-cache=liteca")

    has_upscale = bool(request.finishing.latent_upscale and prepared.latent_upscale_model_name)
    stage1_w = int(prepared.latent_source_width if has_upscale else prepared.resolved_width)
    stage1_h = int(prepared.latent_source_height if has_upscale else prepared.resolved_height)
    if has_upscale:
        refine_steps = int(request.finishing.latent_upscale_refine_steps)
        denoise = compute_stage2_denoise(
            use_pika=use_pika,
            steps=prepared.effective_steps,
            refine_steps=refine_steps,
            video_shift=video_shift,
        )
        options.append(
            f"latent-upscaler={prepared.latent_upscale_model_name}:x2"
            f":denoise={denoise:g}:steps={refine_steps}:sampler={sampler}"
        )

    extend_info = resolve_storyboard_extend_video(storyboard, runtime)
    if extend_info is not None:
        ext_path, overlap = extend_info
        use_soft = bool(has_upscale or overlap != 39 or prepared.context_windows)
        suffix = f":{overlap}:tail:soft" if use_soft else f":{overlap}:tail"
        options.append(f"extend={ext_path}{suffix}")

    refs: list[str] = []
    mode = str(request.media.mode).strip()
    if mode == "First / last frame":
        if request.media.first_image:
            options.append(f"first-frame={Path(request.media.first_image).resolve()}")
        if request.media.last_image:
            options.append(f"last-frame={Path(request.media.last_image).resolve()}")
    elif mode == "Reference media":
        for item in (*prepared.refs_i, *prepared.refs_v, *prepared.refs_a):
            refs.append(str(Path(item).resolve()))
        if allow_codecopsd:
            if str(request.sampling.codecopsd_pruning).strip().lower() == "priority":
                options.append(f"ref-tokens=codec:{int(request.sampling.codecopsd_drop_rate)}")
            else:
                options.append("ref-tokens=codec")
            options.append(f"ref-vlm-drop={'on' if request.sampling.codecopsd_vlm_drop else 'off'}")

    if prepared.context_windows:
        cw = prepared.context_windows
        options.append(f"window-frames={int(cw['context_length'])}")
        options.append(f"window-overlap={int(cw['context_overlap'])}")

    attn_label = str(prepared.plan.effective.sampling.attention_mode).strip().lower()
    spark_on = attn_label not in {"kitchen", "pytorch", "dense"}
    # Tela 0.6.1 only inherits family-specific serve options after a successful
    # startup probe. Make the job authoritative, including an explicit dense
    # override, and reuse the same options for the CLI fallback.
    options.append("spark=on" if spark_on else "spark=off")
    if spark_on:
        options.append("spark-min-rows=8192")
    is_rtx_default = gpu_profile() == "default"
    use_nvenc = is_rtx_default and has_encoder("h264_nvenc")
    server_key = TelaServerKey(
        models_dir=str((runtime.comfy_dir / "models").resolve()),
        text_encoder=prepared.selected_text_encoder,
        video_vae=video_vae_name,
        video_vae_decode=video_vae_decode_name,
        audio_vae=prepared.models.audio_vae,
        dit_quant=dit_quant,
        text_quant=text_quant,
        vae_dec_quant=vae_dec_quant,
        attn_fp4=is_rtx_default,
        video_codec="h264_nvenc" if use_nvenc else "libx264",
        video_preset="p4" if use_nvenc else libx264_preset("fast"),
    )
    return TelaRenderPlan(
        server_key=server_key,
        model_filename=prepared.selected_model,
        prompt=request.media.prompt,
        stage1_width=stage1_w,
        stage1_height=stage1_h,
        output_width=int(prepared.resolved_width),
        output_height=int(prepared.resolved_height),
        frames=int(prepared.generation_frames),
        seed=int(prepared.actual_seed),
        steps=int(prepared.effective_steps),
        cfg=cfg,
        sampler=sampler,
        loras=tuple(loras),
        options=tuple(options),
        refs=tuple(refs),
        result_format=result_format,
        output_prefix=output_prefix,
        is_two_stage_ref2va=bool(has_upscale and mode == "Reference media" and refs),
    )


def _wait_local_port_closed(port: int, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.15):
                pass
        except OSError:
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.15)


def release_comfy_vram_for_tela(
    runtime: RuntimeConfig,
    *,
    unload_prompt_rewriter: Callable[[], Any] | None = None,
    timeout: float = 60.0,
) -> None:
    """Enforce exclusive VRAM handoff before Tela loads weights onto GPU 0 (no co-residency)."""
    from h3_app.llm.basalt import sleep_basalt_server

    if unload_prompt_rewriter is not None:
        unload_prompt_rewriter()
    gpu_runtime.release_local_gpu_workers(keep="tela", strict=True)
    sleep_basalt_server()

    if not comfy_enabled():
        return

    from .comfy import ComfyClient, verified_release

    client = ComfyClient(runtime.comfy_url, runtime.request_timeout)
    with _RELEASER_LOCK:
        releaser = _COMFY_VRAM_RELEASER

    def unload(*, timeout):
        client.post("/api/free", json={"unload_models": True, "free_memory": True}, timeout=timeout)

    if releaser is not None:
        releaser(timeout)
    else:
        verified_release(client.get, unload, check_cancelled, timeout=timeout, fast_path=True)


class contextlib_null:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _extract_tela_error(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        if payload.get("message"):
            return str(payload["message"])
    return fallback


class ManagedTelaServer:
    """Lifecycle manager, HTTP `/v1/videos` client, and `tela render` CLI fallback runner."""

    def __init__(self, runtime: RuntimeConfig, *, port: int = DEFAULT_TELA_PORT):
        self.runtime = runtime
        self.port = int(port)
        self.server_key: TelaServerKey | None = None
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self._session = requests.Session()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def data_dir(self) -> Path:
        root = Path(os.getenv("H3_TELA_DATA") or self.runtime.comfy_dir.parent / "tela-serving")
        root.mkdir(parents=True, exist_ok=True)
        return root

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def health(self, *, timeout: float = 1.5) -> dict[str, Any] | None:
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=timeout)
            if resp.ok:
                data = resp.json()
                return data if isinstance(data, dict) else None
        except (requests.RequestException, ValueError):
            pass
        return None

    def log_tail(self, lines: int = 25) -> str:
        if self.log_path is None:
            return ""
        try:
            text = ANSI_RE.sub("", self.log_path.read_text(encoding="utf-8", errors="replace"))
            return "\n".join(text.splitlines()[-lines:])
        except OSError:
            return ""

    def _child_env(self, binary: Path | None = None) -> dict[str, str]:
        env = dict(os.environ)
        if os.name == "posix":
            ld_paths: list[str] = []
            if binary is not None:
                lib_dir = binary.resolve().parent.parent / "lib"
                if lib_dir.is_dir():
                    ld_paths.append(str(lib_dir))
            for nv_lib_dir in _python_nvidia_lib_dirs():
                ld_paths.append(str(nv_lib_dir))
            if ld_paths:
                existing = env.get("LD_LIBRARY_PATH", "")
                if existing:
                    ld_paths.append(existing)
                env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(ld_paths))
        if not shutil.which("ffmpeg"):
            try:
                import imageio_ffmpeg

                exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
                if exe.is_file():
                    shim_dir = self.data_dir / "bin"
                    shim_dir.mkdir(parents=True, exist_ok=True)
                    shim = shim_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
                    if not shim.exists():
                        try:
                            shim.symlink_to(exe)
                        except OSError:
                            shutil.copy2(exe, shim)
                    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
            except Exception:
                pass
        return env

    def ensure_started(
        self, server_key: TelaServerKey, *, checkpoint: str, report: Callable[[str], None] = lambda _m: None,
    ) -> Path:
        """Start (or restart on engine-flag change) `tela serve --start-free`."""
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        binary = prepare_tela_runtime(self.runtime, log=report)
        with self._lock:
            if self.running() and self.server_key == server_key:
                info = self.health(timeout=1.5)
                if info and info.get("ready"):
                    return binary
            if self.running():
                self.stop()

            work_dir = self.data_dir / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            logs_dir = self.data_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = logs_dir / f"tela_serve_{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log = self.log_path.open("a", encoding="utf-8")

            cmd = [
                str(binary),
                "serve",
                "--listen",
                f"127.0.0.1:{self.port}",
                "--allow-local-paths",
                "--start-free",
                # Probe the first job's H3 family instead of Tela's bundled preset.
                # Each HTTP job still selects its own checkpoint.
                "--checkpoint",
                checkpoint,
                "--offline",
                "--work-dir",
                str(work_dir),
                *server_key.cli_args(),
            ]
            popen_kwargs: dict[str, Any] = {
                "cwd": str(binary.parent.parent),
                "stdout": self._log,
                "stderr": subprocess.STDOUT,
                "env": self._child_env(binary),
            }
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True
            elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

            report(f"Starting Tela sidecar on {self.base_url}…")
            self.process = subprocess.Popen(cmd, **popen_kwargs)
            self.server_key = server_key

            deadline = time.monotonic() + TELA_STARTUP_TIMEOUT_S
            while time.monotonic() < deadline:
                check_cancelled()
                if self.process.poll() is not None:
                    code = self.process.returncode
                    tail = self.log_tail(25)
                    self.stop()
                    raise H3Error(
                        f"Tela server exited during startup (code {code})."
                        + (f"\n{tail}" if tail else "")
                    )
                info = self.health(timeout=1.0)
                if info and info.get("ready"):
                    return binary
                time.sleep(0.25)

            tail = self.log_tail(25)
            self.stop()
            raise H3Error(
                f"Tela server did not become ready within {TELA_STARTUP_TIMEOUT_S:g}s."
                + (f"\n{tail}" if tail else "")
            )

    def idle_action(self, action: str) -> str:
        with self._lock:
            if not self.running():
                return "idle"
            info = self.health(timeout=1.0)
            if not info or info.get("jobs_in_progress") is None:
                return "unavailable"
            if info["jobs_in_progress"] or info.get("jobs_queued"):
                return "busy"
            if action == "stop":
                proc = self.process
                if not self.stop():
                    return "idle"
                return "ok" if proc.poll() is not None else "unavailable"
            if action != "free":
                raise ValueError(action)
            if info.get("vram_loaded") is False:
                return "idle"
            try:
                response = self._session.post(f"{self.base_url}/free", json={}, timeout=30.0)
                if response.status_code == 409:
                    return "busy"
                if response.ok:
                    return "ok"
            except requests.RequestException:
                pass
            return "unavailable"

    def free_vram(self) -> bool:
        result = self.idle_action("free")
        if result in {"busy", "unavailable"}:
            raise H3Error(f"Tela VRAM release {result}. Retry when the sidecar is idle.")
        return result == "ok"

    def stop(self) -> bool:
        """Terminate the managed `tela serve` process and release all VRAM and host RAM."""
        with self._lock:
            proc = self.process
            self.process = None
            self.server_key = None
            was_running = False
            if proc is not None:
                was_running = proc.poll() is None
                pgid = proc.pid if (os.name == "posix" and isinstance(proc.pid, int) and proc.pid > 0) else None
                if was_running:
                    try:
                        if pgid is not None:
                            os.killpg(pgid, signal.SIGTERM)
                        else:
                            proc.terminate()
                        proc.wait(timeout=10)
                    except Exception:
                        try:
                            if pgid is not None:
                                os.killpg(pgid, signal.SIGKILL)
                            else:
                                proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                _wait_local_port_closed(self.port, timeout_s=5.0)
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None
            return was_running

    def _target_video_path(self, plan: TelaRenderPlan, token: str) -> Path:
        stamp = int(time.time())
        nonce = (token or uuid.uuid4().hex)[:8]
        if plan.output_prefix:
            rel = Path(f"{plan.output_prefix}_{nonce}.mp4")
        else:
            rel = Path("h3") / f"tela_{stamp}_{nonce}.mp4"
        dest = (self.runtime.output_dir / rel).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    def _convert_video_to_mp3(self, video_path: Path, token: str) -> Path:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            try:
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = None
        if not ffmpeg:
            raise H3Error("FFmpeg is required to extract Audio output from Tela renders.")
        stamp = int(time.time())
        nonce = (token or uuid.uuid4().hex)[:8]
        audio_dest = (self.runtime.output_dir / "audio" / f"h3_tela_{stamp}_{nonce}.mp3").resolve()
        audio_dest.parent.mkdir(parents=True, exist_ok=True)
        pending = audio_dest.with_suffix(".mp3.partial")
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(video_path),
                    "-vn",
                    "-acodec",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    "-f",
                    "mp3",
                    str(pending),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            pending.replace(audio_dest)
        finally:
            pending.unlink(missing_ok=True)
            video_path.unlink(missing_ok=True)
        return audio_dest

    @staticmethod
    def _parse_cli_progress_line(line: str) -> tuple[int | None, int | None, str | None]:
        """Extract step/total or phase label from a Tela CLI stderr log line."""
        clean = ANSI_RE.sub("", line).strip()
        if not clean:
            return None, None, None
        m = re.search(r"\bwindow_step\b.*?\bwindow=(\d+)/(\d+)\b.*?\bstep=(\d+)/(\d+)\b", clean)
        if m:
            win, win_total, step, step_total = (int(m.group(i)) for i in range(1, 5))
            if win_total > 0 and step_total > 0:
                overall = max(1, min(win_total * step_total, (win - 1) * step_total + step))
                return overall, win_total * step_total, f"Window {win}/{win_total} · step {step}/{step_total}"
        m = re.search(r"\bstep_cache\b.*?\bstep=(\d+)/(\d+)\b", clean)
        if m:
            step_idx, step_total = int(m.group(1)), int(m.group(2))
            if step_total > 0:
                return max(1, min(step_total, step_idx + 1)), step_total, None
        tag, _, _rest = clean.partition(" ")
        if tag == "text_encoder":
            return None, None, "Encoding prompt"
        if tag == "dit_load":
            return None, None, "Loading DiT weights"
        if tag == "latent_upscaler":
            return None, None, "Latent upscaling"
        if tag == "decode":
            return None, None, "Decoding video"
        return None, None, None

    def _exec_cli_render(
        self,
        binary: Path,
        cmd: list[str],
        pending: Path,
        target_path: Path,
        *,
        error_label: str = "Tela render CLI",
        started: float | None = None,
        progress: Callable[..., Any] | None = None,
        detail: str = "",
        heartbeat_s: float = 1.0,
    ) -> Generator[GenerationUpdate, None, Path]:
        env = self._child_env(binary)
        env["TELA_OVERWRITE"] = "1"
        popen_kwargs: dict[str, Any] = {
            "cwd": str(binary.parent.parent),
            "stderr": subprocess.STDOUT,
            "env": env,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        # A PIPE drained only after poll() can stall a verbose render indefinitely;
        # tailing a temp log file avoids pipe backpressure while still streaming progress.
        with tempfile.TemporaryDirectory(prefix="tela_cli_") as tmp_dir:
            log_path = Path(tmp_dir) / "cli.log"
            with log_path.open("wb") as writer:
                proc = subprocess.Popen(cmd, stdout=writer, **popen_kwargs)
                try:
                    deadline = time.monotonic() + float(self.runtime.generation_timeout)
                    last_emit = time.monotonic()
                    buf = ""
                    cur_step: int | None = None
                    cur_total: int | None = None
                    cur_phase: str | None = None
                    with log_path.open("rb") as reader:
                        while proc.poll() is None:
                            check_cancelled()
                            now = time.monotonic()
                            if now >= deadline:
                                raise H3Error(
                                    f"{error_label} timed out after {self.runtime.generation_timeout:.0f} seconds"
                                )
                            changed = False
                            chunk = reader.read()
                            if chunk:
                                buf += chunk.decode("utf-8", errors="replace")
                                lines = buf.splitlines(keepends=True)
                                if lines and not lines[-1].endswith(("\n", "\r")):
                                    buf = lines.pop()
                                else:
                                    buf = ""
                                for raw_line in lines:
                                    step, total, phase = self._parse_cli_progress_line(raw_line)
                                    if step is not None and total is not None and (step, total) != (cur_step, cur_total):
                                        cur_step, cur_total = step, total
                                        changed = True
                                    if phase is not None and phase != cur_phase:
                                        cur_phase = phase
                                        changed = True
                            if started is not None and (changed or (now - last_emit) >= heartbeat_s):
                                last_emit = now
                                combined_detail = " · ".join(p for p in (detail, cur_phase) if p)
                                if progress is not None and cur_step is not None and cur_total:
                                    progress((cur_step, cur_total), desc=error_label)
                                yield GenerationUpdate(
                                    None,
                                    progress_status(
                                        error_label,
                                        started=started,
                                        step=cur_step,
                                        step_total=cur_total,
                                        detail=combined_detail,
                                    ),
                                )
                            time.sleep(TELA_POLL_INTERVAL_S)
                    if proc.returncode != 0:
                        raw_bytes = log_path.read_bytes()[-65536:]
                        output_log = raw_bytes.decode("utf-8", errors="replace")
                        tail = "\n".join(ANSI_RE.sub("", output_log).strip().splitlines()[-20:])
                        raise H3Error(f"{error_label} failed (exit {proc.returncode}):\n{tail}")
                    if not pending.is_file() or not pending.stat().st_size:
                        raise H3Error(f"{error_label} completed, but no output file was written.")
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    pending.replace(target_path)
                    return target_path
                finally:
                    if proc.poll() is None:
                        self._terminate_subprocess(proc)
                    pending.unlink(missing_ok=True)

    def run_cli_render(
        self,
        build_cmd: Callable[[Path, Path], list[str]],
        target_path: Path,
        *,
        stage_label: str,
        detail: str = "",
        started: float,
        timings: StageTimings,
        progress: Callable[..., Any],
        unload_prompt_rewriter: Callable[[], Any] | None = None,
    ) -> Generator[GenerationUpdate, None, Path]:
        """Run a standalone `tela render` CLI job with exclusive VRAM handoff."""
        timings.transition("Releasing ComfyUI VRAM for Tela")
        release_comfy_vram_for_tela(
            self.runtime,
            unload_prompt_rewriter=unload_prompt_rewriter,
        )
        self.free_vram()
        binary = prepare_tela_runtime(self.runtime)
        timings.transition(stage_label)
        progress(0, desc=stage_label)
        yield GenerationUpdate(
            None,
            progress_status(stage_label, started=started, detail=detail),
        )
        target_path = Path(target_path).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        pending = target_path.with_name(f"{target_path.stem}.partial{target_path.suffix}")
        pending.unlink(missing_ok=True)
        cmd = build_cmd(binary, pending)
        return (
            yield from self._exec_cli_render(
                binary,
                cmd,
                pending,
                target_path,
                error_label=stage_label,
                started=started,
                progress=progress,
                detail=detail,
            )
        )

    def _run_cli_fallback(
        self,
        binary: Path,
        plan: TelaRenderPlan,
        target_mp4: Path,
        *,
        started: float,
        timings: StageTimings,
        progress: Callable[..., Any],
        stage_label: str = "Running Tela render CLI fallback (2-stage Ref2VA)",
    ) -> Generator[GenerationUpdate, None, Path]:
        """Run `tela render` CLI subprocess for CLI-preferred plans or `tela serve` fallback."""
        self.free_vram()
        timings.transition(stage_label)
        progress(0, desc=stage_label)
        detail = f"{plan.output_width}×{plan.output_height} · {plan.frames} frames"
        yield GenerationUpdate(
            None,
            progress_status(
                stage_label,
                started=started,
                detail=detail,
            ),
        )
        pending = target_mp4.with_name(f"{target_mp4.stem}.partial.mp4")
        pending.unlink(missing_ok=True)
        cmd = plan.cli_render_command(binary, pending)
        return (
            yield from self._exec_cli_render(
                binary,
                cmd,
                pending,
                target_mp4,
                error_label=stage_label,
                started=started,
                progress=progress,
                detail=detail,
            )
        )

    @staticmethod
    def _terminate_subprocess(proc: subprocess.Popen) -> None:
        pgid = proc.pid if (os.name == "posix" and isinstance(proc.pid, int) and proc.pid > 0) else None
        if proc.poll() is None:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    if pgid is not None:
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass

    def render(
        self,
        plan: TelaRenderPlan,
        *,
        started: float,
        timings: StageTimings,
        progress: Callable[..., Any],
        unload_prompt_rewriter: Callable[[], Any] | None = None,
    ) -> Generator[GenerationUpdate, None, tuple[Path, str, str]]:
        """Execute `plan` via `tela serve` (with automatic `tela render` CLI fallback on ledger-gate bug).

        Returns `(saved_path, video_job_id, execution_mode)` where `execution_mode` is
        `"tela_serve"` or `"tela_cli_fallback"`.
        """
        timings.transition("Releasing ComfyUI VRAM for Tela")
        release_comfy_vram_for_tela(
            self.runtime,
            unload_prompt_rewriter=unload_prompt_rewriter,
        )
        binary = prepare_tela_runtime(self.runtime) if plan.prefer_cli else self.ensure_started(
            plan.server_key, checkpoint=plan.model_filename
        )
        job = CURRENT_JOB.get()
        token = uuid.uuid4().hex
        if job is not None:
            job.output_token = token

        target_mp4 = self._target_video_path(plan, token)
        if plan.prefer_cli:
            check_cancelled()
            target_mp4 = yield from self._run_cli_fallback(
                binary,
                plan,
                target_mp4,
                started=started,
                timings=timings,
                progress=progress,
                stage_label="Generating video (Tela CLI)",
            )
            video_id = f"tela_cli_{token[:8]}"
            mode = "tela_cli"
        else:
            video_id = yield from self._render_http(
                plan, target_mp4, started=started, timings=timings, progress=progress,
            )
            mode = "tela_serve"
            if video_id is None:
                check_cancelled()
                target_mp4 = yield from self._run_cli_fallback(
                    binary, plan, target_mp4, started=started, timings=timings, progress=progress,
                )
                video_id = f"tela_cli_{token[:8]}"
                mode = "tela_cli_fallback"
        output = self._convert_video_to_mp3(target_mp4, token) if plan.result_format == "Audio" else target_mp4
        return output, video_id, mode

    def _render_http(
        self,
        plan: TelaRenderPlan,
        target_mp4: Path,
        *,
        started: float,
        timings: StageTimings,
        progress: Callable[..., Any],
    ) -> Generator[GenerationUpdate, None, str | None]:
        """Return the saved video ID, or None only for the two-stage ledger bug."""
        job = CURRENT_JOB.get()
        payload = plan.http_video_payload()
        timings.transition("Submitting to Tela sidecar")
        resp = self._session.post(
            f"{self.base_url}/v1/videos",
            json=payload,
            timeout=min(30.0, float(self.runtime.request_timeout)),
        )
        if not resp.ok:
            try:
                err_body = resp.json()
            except ValueError:
                err_body = None
            err_msg = _extract_tela_error(err_body, resp.text.strip()[:500])
            if LEDGER_GATE_BUG_SUBSTRING in err_msg and plan.is_two_stage_ref2va:
                return None
            raise H3Error(f"Tela sidecar rejected video request (HTTP {resp.status_code}): {err_msg}")

        video_id = str(resp.json().get("id") or "").strip()
        if not video_id:
            raise H3Error("Tela accepted the request without a video ID.")
        timings.label = f"Tela job {video_id}"
        timings.transition("Generating video and audio (Tela)")
        progress(0, desc="Queued in Tela sidecar")

        deadline = time.monotonic() + float(self.runtime.generation_timeout)
        last_pct: int | None = None
        while time.monotonic() < deadline:
            try:
                check_cancelled()
            except JobCancelled:
                # Immediately delete if still queued, else restart sidecar to abort GPU kernel.
                try:
                    del_resp = self._session.delete(f"{self.base_url}/v1/videos/{video_id}", timeout=2.0)
                    if del_resp.status_code == 409:
                        self.stop()
                except requests.RequestException:
                    self.stop()
                raise

            poll_resp = self._session.get(
                f"{self.base_url}/v1/videos/{video_id}",
                timeout=min(15.0, float(self.runtime.request_timeout)),
            )
            if not poll_resp.ok:
                raise H3Error(
                    f"Tela job status check failed for {video_id} (HTTP {poll_resp.status_code}): "
                    f"{poll_resp.text.strip()[:300]}"
                )
            record = poll_resp.json()
            status = str(record.get("status") or "").lower()
            pct = record.get("progress")
            if isinstance(pct, (int, float)):
                pct_int = max(0, min(100, int(round(float(pct)))))
                if pct_int != last_pct:
                    last_pct = pct_int
                    if job is not None:
                        job.state = "running"
                        job.stage = "Generating video and audio (Tela)"
                    progress((pct_int, 100), desc="Generating video and audio (Tela)")
                    yield GenerationUpdate(
                        None,
                        progress_status(
                            "Generating video and audio (Tela)",
                            started=started,
                            step=pct_int,
                            step_total=100,
                            detail=f"Job `{video_id}`",
                        ),
                    )
            if status == "completed":
                break
            if status in {"failed", "cancelled", "canceled"}:
                err_msg = _extract_tela_error(record, f"Tela job {video_id} {status}")
                try:
                    self._session.delete(f"{self.base_url}/v1/videos/{video_id}", timeout=5.0)
                except requests.RequestException:
                    pass
                if LEDGER_GATE_BUG_SUBSTRING in err_msg and plan.is_two_stage_ref2va:
                    return None
                raise H3Error(f"Tela generation failed: {err_msg}")

            time.sleep(TELA_POLL_INTERVAL_S)
        else:
            self.stop()
            raise H3Error(f"Tela generation timed out after {self.runtime.generation_timeout:.0f} seconds")

        timings.transition("Saving Tela output")
        pending = target_mp4.with_suffix(".mp4.partial")
        pending.unlink(missing_ok=True)
        try:
            with self._session.get(
                f"{self.base_url}/v1/videos/{video_id}/content",
                stream=True,
                timeout=min(120.0, float(self.runtime.generation_timeout)),
            ) as content_resp:
                if not content_resp.ok:
                    raise H3Error(
                        f"Could not download completed Tela artifact {video_id} "
                        f"(HTTP {content_resp.status_code})"
                    )
                with pending.open("wb") as handle:
                    for chunk in content_resp.iter_content(chunk_size=1024 * 1024):
                        check_cancelled()
                        if chunk:
                            handle.write(chunk)
            if not pending.stat().st_size:
                raise H3Error(f"Tela returned an empty video for {video_id}.")
            pending.replace(target_mp4)
        finally:
            pending.unlink(missing_ok=True)
            try:
                self._session.delete(f"{self.base_url}/v1/videos/{video_id}", timeout=5.0)
            except requests.RequestException:
                pass
        return video_id


_TELA_SERVER: ManagedTelaServer | None = None
_TELA_LOCK = threading.Lock()


def _on_gpu_claim(family: str) -> None:
    """Release Tela VRAM whenever a non-H3 GPU job or explicit unload claims the GPU."""
    if family == "unload":
        server = active_tela_server()
        if server and server.idle_action("stop") in {"busy", "unavailable"}:
            raise H3Error("Cannot unload Tela while busy or unreachable.")
    elif family not in {"h3", "storyboard"}:
        free_tela_vram()


def shared_tela_server(runtime: RuntimeConfig) -> ManagedTelaServer:
    """Return the process-wide `ManagedTelaServer` instance and register GPU handoff hooks."""
    global _TELA_SERVER
    gpu_runtime.register_vram_releaser(free_tela_vram, name="tela")
    JOBS.add_gpu_claim_hook(_on_gpu_claim)
    port = int(os.getenv("H3_TELA_PORT", str(DEFAULT_TELA_PORT)) or str(DEFAULT_TELA_PORT))
    with _TELA_LOCK:
        if _TELA_SERVER is None or _TELA_SERVER.port != port:
            if _TELA_SERVER is not None:
                _TELA_SERVER.stop()
            _TELA_SERVER = ManagedTelaServer(runtime, port=port)
        else:
            _TELA_SERVER.runtime = runtime
        return _TELA_SERVER


def active_tela_server() -> ManagedTelaServer | None:
    with _TELA_LOCK:
        return _TELA_SERVER


def free_tela_vram() -> None:
    """Synchronously release Tela sidecar VRAM (`POST /free`) before ComfyUI or other engines run."""
    with _TELA_LOCK:
        srv = _TELA_SERVER
    if srv is not None:
        srv.free_vram()


def stop_tela_server() -> bool:
    """Stop the managed Tela sidecar process completely; returns True if it was running."""
    with _TELA_LOCK:
        srv = _TELA_SERVER
    if srv is not None:
        return srv.stop()
    return False


atexit.register(stop_tela_server)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Provision or inspect the Tela H3 sidecar runtime.")
    parser.add_argument("--prepare", action="store_true", help="Build or download the pinned Tela binary.")
    parser.add_argument("--force", action="store_true", help="Force re-installation of Tela.")
    args = parser.parse_args(argv)
    script_dir = Path(__file__).resolve().parents[1]
    runtime = RuntimeConfig.from_environment(script_dir)
    if args.prepare:
        binary = prepare_tela_runtime(runtime, force=args.force)
        print(f"[tela] Ready: {binary}")
    else:
        enabled, reason = tela_routing_enabled(runtime)
        print(json.dumps({"enabled": enabled, "reason": reason, "binary": str(tela_binary_path(script_dir=script_dir))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
