"""Global Drama 3 serving configuration shared across `/audio/`, Soundstage, Dubbing, and `/system/`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os

from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_gpu import default_drama3_checkpoint, is_a100, is_l4
from h3_models import DEFAULT_DRAMA3_COMFY_MODEL, DRAMA3_COMFY_MODELS
from h3_requirements import DRAMA3_NVFP4_HF_REPO

BACKEND_DRAMA3_SERVE = "drama3_serve"
BACKEND_SGLANG = "sglang"
BACKEND_COMFYUI = "comfyui"
BACKENDS = (BACKEND_DRAMA3_SERVE, BACKEND_SGLANG, BACKEND_COMFYUI)
BACKEND_CHOICES = (
    ("Native drama3-serve (fast start · parallel NVFP4)", BACKEND_DRAMA3_SERVE),
    ("SGLang-Omni (parallel)", BACKEND_SGLANG),
    ("ComfyUI (sequential, RAM offload)", BACKEND_COMFYUI),
)

DEFAULT_DRAMA3_NVFP4_MODEL_ID = DRAMA3_NVFP4_HF_REPO
NATIVE_CHECKPOINTS = ("nvfp4", "fp8")
SGLANG_CHECKPOINTS = ("nvfp4", "fp8", "int4")

NATIVE_MODEL_CHOICES_ALL = (
    ("NVFP4 — dangvansam/drama-3-nvfp4 (~24 GB, default)", "nvfp4"),
    ("FP8 — fishaudio/drama-3 (~41.5 GB)", "fp8"),
)
SGLANG_MODEL_CHOICES_ALL = (
    ("NVFP4 — dangvansam/drama-3-nvfp4 (~24 GB, default)", "nvfp4"),
    ("FP8 — fishaudio/drama-3 (~41.5 GB)", "fp8"),
    ("INT4 — fishaudio/drama-3-int4 (~24 GB)", "int4"),
)
COMFY_EXPERTS_CHOICES = (
    ("In VRAM (fastest, ~25–39 GB VRAM)", "in VRAM"),
    ("In RAM (offloaded experts)", "in RAM"),
)
COMFY_EXPERTS_MODES = ("in VRAM", "in RAM")
SETTINGS_KEY = "drama3.serving"


def native_model_choices() -> list[tuple[str, str]]:
    """Return Native drama3-serve checkpoint choices supported on this GPU profile."""
    if is_a100():
        return [choice for choice in NATIVE_MODEL_CHOICES_ALL if choice[1] != "fp8"]
    return list(NATIVE_MODEL_CHOICES_ALL)


def sglang_model_choices() -> list[tuple[str, str]]:
    """Return SGLang-Omni Drama 3 checkpoint choices supported on this GPU profile."""
    if is_a100():
        return [choice for choice in SGLANG_MODEL_CHOICES_ALL if choice[1] != "fp8"]
    return list(SGLANG_MODEL_CHOICES_ALL)


def comfy_model_choices() -> list[tuple[str, str]]:
    """Return Drama-3-ComfyUI quantized checkpoint choices."""
    return [(label, key) for key, label in DRAMA3_COMFY_MODELS.items()]


def model_choices_for_backend(backend: str) -> list[tuple[str, str]]:
    """Return dropdown choices for the active Drama 3 serving backend."""
    if backend == BACKEND_COMFYUI:
        return comfy_model_choices()
    if backend == BACKEND_SGLANG:
        return sglang_model_choices()
    return native_model_choices()


@dataclass(frozen=True)
class Drama3GlobalSettings:
    """Global Drama 3 backend and model selection persisted in WorkspaceStore."""

    backend: str = BACKEND_DRAMA3_SERVE
    sglang_checkpoint: str = "nvfp4"
    comfy_model: str = DEFAULT_DRAMA3_COMFY_MODEL
    comfy_experts: str = "in VRAM"
    native_checkpoint: str = "nvfp4"

    @property
    def backend_label(self) -> str:
        if self.backend == BACKEND_COMFYUI:
            return "ComfyUI"
        if self.backend == BACKEND_SGLANG:
            return "SGLang-Omni"
        return f"drama3-serve ({self.native_checkpoint})"

    @property
    def active_model_key(self) -> str:
        if self.backend == BACKEND_COMFYUI:
            return self.comfy_model
        if self.backend == BACKEND_SGLANG:
            return self.sglang_checkpoint
        return self.native_checkpoint

    @property
    def active_model_label(self) -> str:
        if self.backend == BACKEND_COMFYUI:
            return DRAMA3_COMFY_MODELS.get(self.comfy_model, self.comfy_model)
        if self.backend == BACKEND_SGLANG:
            return dict((value, label) for label, value in SGLANG_MODEL_CHOICES_ALL).get(
                self.sglang_checkpoint, self.sglang_checkpoint.upper()
            )
        return dict((value, label) for label, value in NATIVE_MODEL_CHOICES_ALL).get(
            self.native_checkpoint, self.native_checkpoint.upper()
        )


def _normalize_backend(raw: str | None, *, default: str = BACKEND_DRAMA3_SERVE) -> str:
    value = str(raw or "").strip().lower()
    if value in {"drama3_serve", "drama3-serve", "native"}:
        return BACKEND_DRAMA3_SERVE
    if value in {"sglang", "sglang_omni", "sglang-omni"}:
        return BACKEND_SGLANG
    if value in {"comfyui", "comfy"}:
        return BACKEND_COMFYUI
    return default


def _normalize_native_checkpoint(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    if value in {"dangvansam/drama-3-nvfp4", "drama-3-nvfp4", "nvfp4"}:
        return "nvfp4"
    if value in {"fishaudio/drama-3", "drama-3", "fp8"}:
        return "fp8"
    default = default_drama3_checkpoint()
    return default if default in NATIVE_CHECKPOINTS else "nvfp4"


def _normalize_sglang_checkpoint(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    if value in {"dangvansam/drama-3-nvfp4", "drama-3-nvfp4", "nvfp4"}:
        return "nvfp4"
    if value in {"fishaudio/drama-3", "drama-3", "fp8"}:
        return "fp8"
    if value in {"fishaudio/drama-3-int4", "drama-3-int4", "int4"}:
        return "int4"
    return default_drama3_checkpoint()


def _normalize_comfy_model(raw: str | None) -> str:
    value = str(raw or "").strip()
    return value if value in DRAMA3_COMFY_MODELS else DEFAULT_DRAMA3_COMFY_MODEL


def _normalize_comfy_experts(raw: str | None) -> str:
    value = str(raw or "").strip()
    for mode in COMFY_EXPERTS_MODES:
        if value.casefold() == mode.casefold():
            return mode
    return "in VRAM"


def default_drama3_settings() -> Drama3GlobalSettings:
    """Resolve Drama 3 global defaults from environment variables and GPU profile."""
    env = os.environ
    l4 = is_l4()
    default_backend = BACKEND_COMFYUI if l4 else BACKEND_DRAMA3_SERVE
    default_comfy_model = "drama3_comfy_w4a8" if l4 else DEFAULT_DRAMA3_COMFY_MODEL
    default_comfy_experts = "in RAM" if l4 else "in VRAM"
    backend = _normalize_backend(env.get("H3_DRAMA3_BACKEND") or default_backend, default=default_backend)
    shared_ckpt = env.get("H3_DRAMA3_CHECKPOINT") or default_drama3_checkpoint()
    native_checkpoint = _normalize_native_checkpoint(
        env.get("H3_DRAMA3_NATIVE_CHECKPOINT") or env.get("H3_DRAMA3_MODEL_ID") or shared_ckpt
    )
    sglang_checkpoint = _normalize_sglang_checkpoint(
        env.get("H3_DRAMA3_SGLANG_CHECKPOINT") or shared_ckpt
    )
    comfy_model = _normalize_comfy_model(env.get("H3_DRAMA3_COMFY_MODEL") or default_comfy_model)
    comfy_experts = _normalize_comfy_experts(env.get("H3_DRAMA3_COMFY_EXPERTS") or default_comfy_experts)
    return Drama3GlobalSettings(
        backend=backend,
        sglang_checkpoint=sglang_checkpoint,
        comfy_model=comfy_model,
        comfy_experts=comfy_experts,
        native_checkpoint=native_checkpoint,
    )


def _read_store_payload(store) -> dict:
    target = JOBS.store if store is None else store
    if target is None or not hasattr(target, "get_setting"):
        return {}
    raw = target.get_setting(SETTINGS_KEY)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def has_persisted_sglang_checkpoint(store=None) -> str | None:
    """Return persisted SGLang checkpoint override if explicitly saved in the store."""
    payload = _read_store_payload(store)
    value = str(payload.get("sglang_checkpoint") or "").strip().lower()
    return value if value in SGLANG_CHECKPOINTS else None


def has_persisted_native_checkpoint(store=None) -> str | None:
    """Return persisted Native drama3-serve checkpoint override if explicitly saved in the store."""
    payload = _read_store_payload(store)
    value = str(payload.get("native_checkpoint") or "").strip().lower()
    return value if value in NATIVE_CHECKPOINTS else None


def load_drama3_settings(store=None, *, coerce_a100: bool = True) -> Drama3GlobalSettings:
    """Load persisted Drama 3 global settings overlaid onto environment/GPU defaults."""
    defaults = default_drama3_settings()
    payload = _read_store_payload(store)
    backend = _normalize_backend(payload.get("backend") or defaults.backend, default=defaults.backend)
    native_checkpoint = _normalize_native_checkpoint(
        payload.get("native_checkpoint") or defaults.native_checkpoint
    )
    sglang_checkpoint = _normalize_sglang_checkpoint(
        payload.get("sglang_checkpoint") or defaults.sglang_checkpoint
    )
    if coerce_a100 and is_a100():
        if native_checkpoint == "fp8":
            native_checkpoint = "nvfp4"
        if sglang_checkpoint == "fp8":
            sglang_checkpoint = "nvfp4"
    comfy_model = _normalize_comfy_model(payload.get("comfy_model") or defaults.comfy_model)
    comfy_experts = _normalize_comfy_experts(payload.get("comfy_experts") or defaults.comfy_experts)
    return Drama3GlobalSettings(
        backend=backend,
        sglang_checkpoint=sglang_checkpoint,
        comfy_model=comfy_model,
        comfy_experts=comfy_experts,
        native_checkpoint=native_checkpoint,
    )


def validate_drama3_settings(settings: Drama3GlobalSettings) -> Drama3GlobalSettings:
    """Validate backend, model, and GPU compatibility constraints."""
    if settings.backend not in BACKENDS:
        raise H3Error(f"Unsupported Drama 3 backend: {settings.backend!r}.")
    if settings.native_checkpoint not in NATIVE_CHECKPOINTS:
        raise H3Error(f"Unsupported Native drama3-serve checkpoint: {settings.native_checkpoint!r}.")
    if settings.sglang_checkpoint not in SGLANG_CHECKPOINTS:
        raise H3Error(f"Unsupported SGLang-Omni Drama 3 checkpoint: {settings.sglang_checkpoint!r}.")
    if settings.comfy_model not in DRAMA3_COMFY_MODELS:
        raise H3Error(f"Unsupported ComfyUI Drama 3 model: {settings.comfy_model!r}.")
    if settings.comfy_experts not in COMFY_EXPERTS_MODES:
        raise H3Error(f"Unsupported ComfyUI expert placement: {settings.comfy_experts!r}.")
    if is_a100() and (
        (settings.backend == BACKEND_SGLANG and settings.sglang_checkpoint == "fp8")
        or (settings.backend == BACKEND_DRAMA3_SERVE and settings.native_checkpoint == "fp8")
    ):
        raise H3Error(
            "Drama 3's FP8 checkpoint requires an SM89+ GPU and cannot run on A100. "
            "Switch to NVFP4 (dangvansam/drama-3-nvfp4), SGLang-Omni INT4, or ComfyUI Drama 3 in System -> Drama 3."
        )
    return settings


def save_drama3_settings(settings: Drama3GlobalSettings, store=None) -> Drama3GlobalSettings:
    """Validate and persist global Drama 3 settings into WorkspaceStore."""
    validated = validate_drama3_settings(settings)
    target = JOBS.store if store is None else store
    if target is not None and hasattr(target, "set_setting"):
        target.set_setting(
            SETTINGS_KEY,
            json.dumps(
                {
                    "backend": validated.backend,
                    "native_checkpoint": validated.native_checkpoint,
                    "sglang_checkpoint": validated.sglang_checkpoint,
                    "comfy_model": validated.comfy_model,
                    "comfy_experts": validated.comfy_experts,
                },
                sort_keys=True,
            ),
        )
    return validated


def describe_drama3_settings(settings: Drama3GlobalSettings) -> str:
    """Format a concise Markdown summary of active Drama 3 serving settings."""
    if settings.backend == BACKEND_COMFYUI:
        return (
            f"Active Drama 3 backend: **ComfyUI** · **{settings.active_model_label}** · "
            f"experts **{settings.comfy_experts}** (sequential chunk generation, fast start). "
            "Applies to Soundstage, Voice Design, and Dubbing."
        )
    if settings.backend == BACKEND_SGLANG:
        return (
            f"Active Drama 3 backend: **SGLang-Omni** · **{settings.active_model_label}** "
            "(parallel batch generation). Applies to Soundstage, Voice Design, and Dubbing."
        )
    return (
        f"Active Drama 3 backend: **Native drama3-serve** · **{settings.active_model_label}** "
        "(fast bulk startup, prefix-cached parallel batch generation). "
        "Applies to Soundstage, Voice Design, and Dubbing."
    )


def apply_drama3_settings_update(
    backend: str,
    model: str,
    comfy_experts: str,
    *,
    store=None,
) -> tuple[Drama3GlobalSettings, str]:
    """Apply a UI change to global Drama 3 settings, stopping active local servers when their config changes."""
    from . import server as drama3_server

    previous = load_drama3_settings(store)
    target_backend = _normalize_backend(backend, default=previous.backend) if str(backend or "").strip() else previous.backend
    native_checkpoint = previous.native_checkpoint
    sglang_checkpoint = previous.sglang_checkpoint
    comfy_model = previous.comfy_model
    raw_model = str(model or "").strip()
    norm_model = raw_model.lower()
    if target_backend == BACKEND_DRAMA3_SERVE and norm_model in NATIVE_CHECKPOINTS:
        native_checkpoint = norm_model
    elif target_backend == BACKEND_SGLANG and norm_model in SGLANG_CHECKPOINTS:
        sglang_checkpoint = norm_model
    elif target_backend == BACKEND_COMFYUI and raw_model in DRAMA3_COMFY_MODELS:
        comfy_model = raw_model
    experts = comfy_experts if comfy_experts in COMFY_EXPERTS_MODES else previous.comfy_experts
    candidate = Drama3GlobalSettings(
        backend=target_backend,
        sglang_checkpoint=sglang_checkpoint,
        comfy_model=comfy_model,
        comfy_experts=experts,
        native_checkpoint=native_checkpoint,
    )
    error_note = ""
    try:
        saved = save_drama3_settings(candidate, store=store)
    except H3Error as exc:
        saved = previous
        error_note = f"\n\n**Could not apply change:** {exc}"
    else:
        backend_changed = saved.backend != previous.backend
        sglang_changed = saved.sglang_checkpoint != previous.sglang_checkpoint
        native_changed = saved.native_checkpoint != previous.native_checkpoint
        if (
            (previous.backend == BACKEND_SGLANG and (backend_changed or sglang_changed))
            or (previous.backend == BACKEND_DRAMA3_SERVE and (backend_changed or native_changed))
        ):
            drama3_server.stop_all()
    return saved, describe_drama3_settings(saved) + error_note
