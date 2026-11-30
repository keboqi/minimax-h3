"""Global Breeze-TTS-2 serving settings shared across `/audio/`, Soundstage, Dubbing, and `/system/`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os

from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_models import BREEZE_TTS2_COMFY_MODELS, DEFAULT_BREEZE_TTS2_COMFY_MODEL

BACKEND_VLLM_OMNI = "vllm_omni"
BACKEND_SGLANG_OMNI = "sglang_omni"
BACKEND_COMFYUI = "comfyui"
BACKENDS = (BACKEND_VLLM_OMNI, BACKEND_SGLANG_OMNI, BACKEND_COMFYUI)
BACKEND_CHOICES = (
    ("vLLM-Omni (parallel, streaming)", BACKEND_VLLM_OMNI),
    ("SGLang-Omni (compatible Omni endpoint)", BACKEND_SGLANG_OMNI),
    ("ComfyUI (sequential, INT8/BF16)", BACKEND_COMFYUI),
)
SETTINGS_KEY = "breeze_tts2.serving"
DEFAULT_OMNI_PORT = 8099


@dataclass(frozen=True)
class BreezeServingSettings:
    backend: str = BACKEND_VLLM_OMNI
    comfy_model: str = DEFAULT_BREEZE_TTS2_COMFY_MODEL
    omni_url: str = ""
    omni_port: int = DEFAULT_OMNI_PORT
    sleep_mode: str = "auto"

    @property
    def backend_label(self) -> str:
        if self.backend == BACKEND_COMFYUI:
            return "ComfyUI"
        if self.backend == BACKEND_SGLANG_OMNI:
            return "SGLang-Omni"
        return "vLLM-Omni"

    @property
    def active_model_label(self) -> str:
        if self.backend == BACKEND_COMFYUI:
            return BREEZE_TTS2_COMFY_MODELS.get(self.comfy_model, self.comfy_model)
        return "BF16 — BreezeBlue/Breeze-TTS-2 (~7.5 GB)"

    @property
    def resolved_omni_url(self) -> str:
        if self.omni_url.strip():
            return self.omni_url.strip().rstrip("/")
        return f"http://127.0.0.1:{int(self.omni_port)}"


def _normalize_backend(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    return value if value in BACKENDS else BACKEND_VLLM_OMNI


def _normalize_comfy_model(raw: str | None) -> str:
    value = str(raw or "").strip()
    return value if value in BREEZE_TTS2_COMFY_MODELS else DEFAULT_BREEZE_TTS2_COMFY_MODEL


def _normalize_sleep_mode(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    return value if value in {"auto", "off"} else "auto"


def default_breeze_settings() -> BreezeServingSettings:
    env = os.environ
    port_raw = env.get("H3_BREEZE_OMNI_PORT") or str(DEFAULT_OMNI_PORT)
    try:
        port = int(port_raw)
    except ValueError:
        port = DEFAULT_OMNI_PORT
    return BreezeServingSettings(
        backend=_normalize_backend(env.get("H3_BREEZE_BACKEND") or BACKEND_VLLM_OMNI),
        comfy_model=_normalize_comfy_model(env.get("H3_BREEZE_COMFY_MODEL") or DEFAULT_BREEZE_TTS2_COMFY_MODEL),
        omni_url=str(env.get("H3_BREEZE_OMNI_URL") or "").strip(),
        omni_port=port,
        sleep_mode=_normalize_sleep_mode(env.get("H3_BREEZE_SLEEP") or "auto"),
    )


def load_breeze_settings(store=None) -> BreezeServingSettings:
    defaults = default_breeze_settings()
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
    try:
        port = int(payload.get("omni_port") or defaults.omni_port)
    except (TypeError, ValueError):
        port = defaults.omni_port
    return BreezeServingSettings(
        backend=_normalize_backend(payload.get("backend") or defaults.backend),
        comfy_model=_normalize_comfy_model(payload.get("comfy_model") or defaults.comfy_model),
        omni_url=str(payload.get("omni_url") if "omni_url" in payload else defaults.omni_url).strip(),
        omni_port=max(1024, min(65535, port)),
        sleep_mode=_normalize_sleep_mode(payload.get("sleep_mode") or defaults.sleep_mode),
    )


def validate_breeze_settings(settings: BreezeServingSettings) -> BreezeServingSettings:
    if settings.backend not in BACKENDS:
        raise H3Error(f"Unsupported Breeze-TTS-2 backend: {settings.backend!r}.")
    if settings.comfy_model not in BREEZE_TTS2_COMFY_MODELS:
        raise H3Error(f"Unsupported ComfyUI Breeze-TTS-2 checkpoint: {settings.comfy_model!r}.")
    if settings.sleep_mode not in {"auto", "off"}:
        raise H3Error("Breeze-TTS-2 sleep mode must be 'auto' or 'off'.")
    if not (1024 <= int(settings.omni_port) <= 65535):
        raise H3Error("Breeze-TTS-2 Omni port must be between 1024 and 65535.")
    return settings


def save_breeze_settings(settings: BreezeServingSettings, store=None) -> BreezeServingSettings:
    validated = validate_breeze_settings(settings)
    target = JOBS.store if store is None else store
    if target is not None and hasattr(target, "set_setting"):
        target.set_setting(
            SETTINGS_KEY,
            json.dumps(
                {
                    "backend": validated.backend,
                    "comfy_model": validated.comfy_model,
                    "omni_url": validated.omni_url,
                    "omni_port": validated.omni_port,
                    "sleep_mode": validated.sleep_mode,
                },
                sort_keys=True,
            ),
        )
    return validated
