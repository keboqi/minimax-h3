"""Global ZONOS3-Small serving settings shared across `/audio/`, Soundstage, Dubbing, and `/system/`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import subprocess
import sys

from h3_app.errors import H3Error
from h3_app.jobs import JOBS

BACKEND_ZONOS3_SERVE = "zonos3_serve"
BACKEND_VLLM_OMNI = "vllm_omni"
BACKEND_SGLANG_OMNI = "sglang_omni"
BACKEND_REMOTE = "remote"
BACKENDS = (BACKEND_ZONOS3_SERVE, BACKEND_VLLM_OMNI, BACKEND_SGLANG_OMNI, BACKEND_REMOTE)
BACKEND_CHOICES = (
    ("Native zonos3-serve (CuTe DSL · H100 / H200 / RTX PRO 6000 NVFP4)", BACKEND_ZONOS3_SERVE),
    ("vLLM-Omni (1-GPU NVFP4A16 · RTX PRO 6000 / Blackwell / A100)", BACKEND_VLLM_OMNI),
    ("SGLang-Omni (OpenAI-compatible endpoint)", BACKEND_SGLANG_OMNI),
    ("Remote URL / Zyphra Cloud API", BACKEND_REMOTE),
)

PRECISION_NVFP4 = "nvfp4"
PRECISION_Q8 = "q8"
PRECISION_BF16 = "bf16"
PRECISIONS = (PRECISION_NVFP4, PRECISION_Q8, PRECISION_BF16)
PRECISION_CHOICES = (
    ("NVFP4 (default · ~38 GB disk / ~40 GiB weights · 1× GPU)", PRECISION_NVFP4),
    ("Q8 / INT8 (~73 GiB VRAM · 1× GPU, near-BF16)", PRECISION_Q8),
    ("BF16 (~140 GiB VRAM · 2× GPU)", PRECISION_BF16),
)

SETTINGS_KEY = "zonos3_small.serving"
DEFAULT_ZONOS3_PORT = 8098
DEFAULT_ZONOS3_MODEL_ID = "Zyphra/ZONOS3-Small"
DEFAULT_ZONOS3_NVFP4_MODEL_ID = "garyswansrs/ZONOS3-Small-NVFP4"
MODEL_CHOICES = (
    ("garyswansrs/ZONOS3-Small-NVFP4 (Pre-quantized NVFP4A16 · 38 GB · 1-GPU)", DEFAULT_ZONOS3_NVFP4_MODEL_ID),
    ("Zyphra/ZONOS3-Small (Official · native NVFP4 / Q8 / BF16)", DEFAULT_ZONOS3_MODEL_ID),
)
DEFAULT_ZONOS3_MAX_STREAMS = 16
DEFAULT_ZONOS3_KV_PAGES = 1024

_COMPUTE_CAP_CACHE: dict[tuple[str, str | None, str | None], tuple[int, int]] = {}


def visible_device_ids(devices: str) -> str:
    """Compose logical device selection with the visibility mask inherited by the worker."""
    selected = [part.strip() for part in devices.split(",")]
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return ",".join(selected)
    visible = [part.strip() for part in mask.split(",")]
    if any(not i.isdecimal() or int(i) >= len(visible) or visible[int(i)] in ("", "-1") for i in selected):
        raise H3Error(f"ZONOS3-Small devices {devices!r} are unavailable under CUDA_VISIBLE_DEVICES={mask!r}.")
    return ",".join(visible[int(i)] for i in selected)


def detect_gpu_compute_cap(devices: str = "0", *, refresh: bool = False) -> tuple[int, int] | None:
    """Probe the selected devices in CUDA order without initializing CUDA in the app process."""
    ids = visible_device_ids(devices)
    key = (ids, os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("CUDA_DEVICE_ORDER"))
    if not refresh and key in _COMPUTE_CAP_CACHE:
        return _COMPUTE_CAP_CACHE[key]
    _COMPUTE_CAP_CACHE.pop(key, None)
    # CUDA ordinals can differ from nvidia-smi indices, even without a visibility mask.
    probe = """
import ctypes as c
import sys
cuda = c.CDLL("libcuda.so.1")
if cuda.cuInit(0):
    sys.exit(1)
for ordinal in range(int(sys.argv[1])):
    dev, major, minor = c.c_int(), c.c_int(), c.c_int()
    if cuda.cuDeviceGet(c.byref(dev), ordinal) or cuda.cuDeviceComputeCapability(c.byref(major), c.byref(minor), dev):
        sys.exit(1)
    print(f"{major.value}.{minor.value}")
"""
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", probe, str(len(ids.split(",")))],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ids},
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", ids],
                text=True, timeout=5, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return None
    try:
        caps = [tuple(map(int, line.strip().split("."))) for line in out.splitlines()]
    except ValueError:
        return None
    if len(caps) != len(ids.split(",")) or any(len(cap) != 2 for cap in caps):
        return None
    # A native multi-device worker requires Hopper on every selected device.
    detected = next((cap for cap in caps if cap != (9, 0)), caps[0])
    _COMPUTE_CAP_CACHE[key] = detected
    return detected


def is_hopper_gpu(*, refresh: bool = False) -> bool:
    """True when GPU 0 is NVIDIA Hopper (``sm_90`` — H100 / H200)."""
    return detect_gpu_compute_cap(refresh=refresh) == (9, 0)


def supports_sm120_native(cap: tuple[int, int] | None, precision: str, devices: str) -> bool:
    return cap == (12, 0) and precision == PRECISION_NVFP4 and "," not in devices


def recommended_local_backend(precision: str = PRECISION_NVFP4, devices: str = "0") -> str:
    if not sys.platform.startswith("linux"):
        return BACKEND_REMOTE
    cap = detect_gpu_compute_cap(devices)
    if cap is None or cap == (9, 0) or supports_sm120_native(cap, precision, devices):
        return BACKEND_ZONOS3_SERVE
    return BACKEND_VLLM_OMNI


@dataclass(frozen=True)
class Zonos3ServingSettings:
    backend: str = BACKEND_ZONOS3_SERVE
    precision: str = PRECISION_NVFP4
    url: str = ""
    port: int = DEFAULT_ZONOS3_PORT
    api_key: str = ""
    devices: str = "0"
    max_streams: int = DEFAULT_ZONOS3_MAX_STREAMS
    kv_pages: int = DEFAULT_ZONOS3_KV_PAGES
    model_id: str = DEFAULT_ZONOS3_MODEL_ID

    @property
    def backend_label(self) -> str:
        if self.backend == BACKEND_VLLM_OMNI:
            return "vLLM-Omni"
        if self.backend == BACKEND_SGLANG_OMNI:
            return "SGLang-Omni"
        if self.backend == BACKEND_REMOTE:
            return "Remote / Cloud"
        return f"zonos3-serve ({self.precision})"

    @property
    def native_artifact(self) -> str:
        # The saved vLLM preset can survive switching backends in the audio panel.
        raw = self.model_id.strip()
        if not raw or raw.lower() in {DEFAULT_ZONOS3_MODEL_ID.lower(), DEFAULT_ZONOS3_NVFP4_MODEL_ID.lower()}:
            return DEFAULT_ZONOS3_MODEL_ID
        return raw

    @property
    def resolved_vllm_model_id(self) -> str:
        """Checkpoint repo/path used by vLLM-Omni (auto-selects pre-quantized NVFP4A16 for nvfp4)."""
        raw = str(self.model_id or "").strip()
        if not raw or raw.lower() in {DEFAULT_ZONOS3_MODEL_ID.lower(), DEFAULT_ZONOS3_NVFP4_MODEL_ID.lower()}:
            if self.precision == PRECISION_NVFP4:
                return DEFAULT_ZONOS3_NVFP4_MODEL_ID
            return DEFAULT_ZONOS3_MODEL_ID
        return raw

    @property
    def active_model_label(self) -> str:
        repo = self.model_id or DEFAULT_ZONOS3_MODEL_ID
        if self.backend == BACKEND_ZONOS3_SERVE:
            return f"{self.native_artifact} ({self.precision})"
        if self.backend == BACKEND_VLLM_OMNI:
            vllm_repo = self.resolved_vllm_model_id
            mode = (
                "BF16 2-GPU"
                if self.precision == PRECISION_BF16
                else ("NVFP4 1-GPU" if self.precision == PRECISION_NVFP4 else "INT8 1-GPU")
            )
            return f"{vllm_repo} (vLLM-Omni {mode})"
        if self.backend == BACKEND_SGLANG_OMNI:
            return f"{repo} (SGLang-Omni BF16)"
        return repo

    @property
    def resolved_url(self) -> str:
        if self.url.strip():
            return self.url.strip().rstrip("/")
        return f"http://127.0.0.1:{int(self.port)}"

    @property
    def is_remote(self) -> bool:
        return self.backend in (BACKEND_REMOTE, BACKEND_SGLANG_OMNI) or bool(self.url.strip())


def _normalize_backend(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    if value in {"zonos3", "zonos3_serve", "native", "cute"}:
        return BACKEND_ZONOS3_SERVE
    if value in {"vllm", "vllm_omni", "vllm-omni"}:
        return BACKEND_VLLM_OMNI
    if value in {"sglang", "sglang_omni", "sgl_omni", "sgl-omni"}:
        return BACKEND_SGLANG_OMNI
    if value in {"remote", "cloud", "zyphra", "api"}:
        return BACKEND_REMOTE
    return recommended_local_backend()


def _normalize_precision(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    return value if value in PRECISIONS else PRECISION_NVFP4


def _clamp_int(raw: object, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(raw)))
    except (TypeError, ValueError):
        return default


def default_zonos3_settings() -> Zonos3ServingSettings:
    env = os.environ
    url = str(env.get("H3_ZONOS3_URL") or env.get("ZYPHRA_API_URL") or "").strip()
    api_key = str(env.get("H3_ZONOS3_API_KEY") or env.get("ZYPHRA_API_KEY") or "").strip()
    precision = _normalize_precision(env.get("H3_ZONOS3_PRECISION") or PRECISION_NVFP4)
    devices = str(env.get("H3_ZONOS3_DEVICES") or "0").strip() or "0"
    # Keep the configured default stable even when setup runs before the GPU is visible.
    # The managed launcher resolves hardware-specific fallbacks at startup.
    default_backend = BACKEND_REMOTE if url else BACKEND_ZONOS3_SERVE
    return Zonos3ServingSettings(
        backend=_normalize_backend(env.get("H3_ZONOS3_BACKEND") or default_backend),
        precision=precision,
        url=url,
        port=_clamp_int(env.get("H3_ZONOS3_PORT"), DEFAULT_ZONOS3_PORT, 1024, 65535),
        api_key=api_key,
        devices=devices,
        max_streams=_clamp_int(env.get("H3_ZONOS3_MAX_STREAMS"), DEFAULT_ZONOS3_MAX_STREAMS, 1, 64),
        kv_pages=_clamp_int(env.get("H3_ZONOS3_KV_PAGES"), DEFAULT_ZONOS3_KV_PAGES, 128, 8192),
        model_id=str(env.get("H3_ZONOS3_MODEL_ID") or DEFAULT_ZONOS3_MODEL_ID).strip() or DEFAULT_ZONOS3_MODEL_ID,
    )


def load_zonos3_settings(store=None) -> Zonos3ServingSettings:
    defaults = default_zonos3_settings()
    target = JOBS.store if store is None else store
    payload: dict = {}
    if target is not None and hasattr(target, "get_setting"):
        raw = target.get_setting(SETTINGS_KEY)
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except (TypeError, ValueError):
                payload = {}
    return Zonos3ServingSettings(
        backend=_normalize_backend(payload.get("backend") or defaults.backend),
        precision=_normalize_precision(payload.get("precision") or defaults.precision),
        url=str(payload.get("url") if "url" in payload else defaults.url).strip(),
        port=_clamp_int(payload.get("port"), defaults.port, 1024, 65535),
        api_key=str(payload.get("api_key") if "api_key" in payload else defaults.api_key).strip(),
        devices=str(payload.get("devices") or defaults.devices).strip() or "0",
        max_streams=_clamp_int(payload.get("max_streams"), defaults.max_streams, 1, 64),
        kv_pages=_clamp_int(payload.get("kv_pages"), defaults.kv_pages, 128, 8192),
        model_id=str(payload.get("model_id") or defaults.model_id).strip() or DEFAULT_ZONOS3_MODEL_ID,
    )


def validate_zonos3_settings(settings: Zonos3ServingSettings) -> Zonos3ServingSettings:
    if settings.backend not in BACKENDS:
        raise H3Error(f"Unsupported ZONOS3-Small backend: {settings.backend!r}.")
    if settings.precision not in PRECISIONS:
        raise H3Error(f"Unsupported ZONOS3-Small precision: {settings.precision!r}.")
    if not (1024 <= int(settings.port) <= 65535):
        raise H3Error("ZONOS3-Small port must be between 1024 and 65535.")
    if not (1 <= int(settings.max_streams) <= 64):
        raise H3Error("ZONOS3-Small max_streams must be between 1 and 64.")
    if not (128 <= int(settings.kv_pages) <= 8192):
        raise H3Error("ZONOS3-Small kv_pages must be between 128 and 8192.")
    url = settings.url.strip()
    if url and not (url.startswith("http://") or url.startswith("https://")):
        raise H3Error("ZONOS3-Small URL must start with http:// or https://.")
    return Zonos3ServingSettings(
        backend=settings.backend,
        precision=settings.precision,
        url=url,
        port=int(settings.port),
        api_key=settings.api_key.strip(),
        devices=settings.devices.strip() or "0",
        max_streams=int(settings.max_streams),
        kv_pages=int(settings.kv_pages),
        model_id=settings.model_id.strip() or DEFAULT_ZONOS3_MODEL_ID,
    )


def save_zonos3_settings(settings: Zonos3ServingSettings, store=None) -> Zonos3ServingSettings:
    validated = validate_zonos3_settings(settings)
    target = JOBS.store if store is None else store
    if target is not None and hasattr(target, "set_setting"):
        target.set_setting(
            SETTINGS_KEY,
            json.dumps(
                {
                    "backend": validated.backend,
                    "precision": validated.precision,
                    "url": validated.url,
                    "port": validated.port,
                    "api_key": validated.api_key,
                    "devices": validated.devices,
                    "max_streams": validated.max_streams,
                    "kv_pages": validated.kv_pages,
                    "model_id": validated.model_id,
                }
            ),
        )
    return validated


__all__ = [
    "BACKENDS",
    "BACKEND_CHOICES",
    "BACKEND_REMOTE",
    "BACKEND_SGLANG_OMNI",
    "BACKEND_VLLM_OMNI",
    "BACKEND_ZONOS3_SERVE",
    "DEFAULT_ZONOS3_KV_PAGES",
    "DEFAULT_ZONOS3_MAX_STREAMS",
    "DEFAULT_ZONOS3_MODEL_ID",
    "DEFAULT_ZONOS3_PORT",
    "PRECISIONS",
    "PRECISION_BF16",
    "PRECISION_CHOICES",
    "PRECISION_NVFP4",
    "PRECISION_Q8",
    "SETTINGS_KEY",
    "Zonos3ServingSettings",
    "default_zonos3_settings",
    "detect_gpu_compute_cap",
    "is_hopper_gpu",
    "load_zonos3_settings",
    "recommended_local_backend",
    "save_zonos3_settings",
    "validate_zonos3_settings",
]
