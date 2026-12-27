"""Global Drama 3 serving configuration shared across `/audio/`, Soundstage, Dubbing, and `/system/`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os

from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_gpu import default_drama3_checkpoint, is_a100
from h3_requirements import DRAMA3_NVFP4_HF_REPO

BACKEND_DRAMA3_SERVE = "drama3_serve"
BACKENDS = (BACKEND_DRAMA3_SERVE,)
BACKEND_CHOICES = (
    ("Unified h3-serve (fast start · parallel NVFP4 / FP8)", BACKEND_DRAMA3_SERVE),
)

DEFAULT_DRAMA3_NVFP4_MODEL_ID = DRAMA3_NVFP4_HF_REPO
NATIVE_CHECKPOINTS = ("nvfp4", "fp8")

NATIVE_MODEL_CHOICES_ALL = (
    ("NVFP4 — dangvansam/drama-3-nvfp4 (~24 GB, default)", "nvfp4"),
    ("FP8 — fishaudio/drama-3 (~41.5 GB)", "fp8"),
)
SETTINGS_KEY = "drama3.serving"


def native_model_choices() -> list[tuple[str, str]]:
    """Return unified `h3-serve` Drama 3 checkpoint choices supported on this GPU profile."""
    if is_a100():
        return [choice for choice in NATIVE_MODEL_CHOICES_ALL if choice[1] != "fp8"]
    return list(NATIVE_MODEL_CHOICES_ALL)


def model_choices_for_backend(backend: str = BACKEND_DRAMA3_SERVE) -> list[tuple[str, str]]:
    """Return dropdown choices for Drama 3 serving (`h3-serve`)."""
    del backend
    return native_model_choices()


@dataclass(frozen=True)
class Drama3GlobalSettings:
    """Global Drama 3 backend and model selection persisted in WorkspaceStore."""

    backend: str = BACKEND_DRAMA3_SERVE
    native_checkpoint: str = "nvfp4"

    @property
    def backend_label(self) -> str:
        return f"h3-serve ({self.native_checkpoint})"

    @property
    def active_model_key(self) -> str:
        return self.native_checkpoint

    @property
    def active_model_label(self) -> str:
        return dict((value, label) for label, value in NATIVE_MODEL_CHOICES_ALL).get(
            self.native_checkpoint, self.native_checkpoint.upper()
        )


def _normalize_backend(raw: str | None, *, default: str = BACKEND_DRAMA3_SERVE) -> str:
    value = str(raw or "").strip().lower()
    if value in {
        "drama3_serve",
        "drama3-serve",
        "h3_serve",
        "h3-serve",
        "native",
        "sglang",
        "sglang_omni",
        "sglang-omni",
        "comfyui",
        "comfy",
    }:
        return BACKEND_DRAMA3_SERVE
    return default


def _normalize_native_checkpoint(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    if value in {"dangvansam/drama-3-nvfp4", "drama-3-nvfp4", "nvfp4"}:
        return "nvfp4"
    if value in {"fishaudio/drama-3", "drama-3", "fp8"}:
        return "fp8"
    default = default_drama3_checkpoint()
    return default if default in NATIVE_CHECKPOINTS else "nvfp4"


def default_drama3_settings() -> Drama3GlobalSettings:
    """Resolve Drama 3 global defaults from environment variables and GPU profile."""
    env = os.environ
    backend = _normalize_backend(env.get("H3_DRAMA3_BACKEND"), default=BACKEND_DRAMA3_SERVE)
    shared_ckpt = env.get("H3_DRAMA3_CHECKPOINT") or default_drama3_checkpoint()
    native_checkpoint = _normalize_native_checkpoint(
        env.get("H3_DRAMA3_NATIVE_CHECKPOINT") or env.get("H3_DRAMA3_MODEL_ID") or shared_ckpt
    )
    if is_a100() and native_checkpoint == "fp8":
        native_checkpoint = "nvfp4"
    return Drama3GlobalSettings(
        backend=backend,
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


def has_persisted_native_checkpoint(store=None) -> str | None:
    """Return persisted Drama 3 checkpoint override if explicitly saved in the store."""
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
    if coerce_a100 and is_a100() and native_checkpoint == "fp8":
        native_checkpoint = "nvfp4"
    return Drama3GlobalSettings(
        backend=backend,
        native_checkpoint=native_checkpoint,
    )


def validate_drama3_settings(settings: Drama3GlobalSettings) -> Drama3GlobalSettings:
    """Validate backend, model, and GPU compatibility constraints."""
    if settings.backend not in BACKENDS:
        raise H3Error(f"Unsupported Drama 3 backend: {settings.backend!r}.")
    if settings.native_checkpoint not in NATIVE_CHECKPOINTS:
        raise H3Error(f"Unsupported Drama 3 checkpoint: {settings.native_checkpoint!r}.")
    if is_a100() and settings.native_checkpoint == "fp8":
        raise H3Error(
            "Drama 3's FP8 checkpoint requires an SM89+ GPU and cannot run on A100. "
            "Switch to NVFP4 (dangvansam/drama-3-nvfp4) in System -> Drama 3."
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
                },
                sort_keys=True,
            ),
        )
    return validated


def describe_drama3_settings(settings: Drama3GlobalSettings) -> str:
    """Format a concise Markdown summary of active Drama 3 serving settings."""
    return (
        f"Active Drama 3 backend: **Unified h3-serve** · **{settings.active_model_label}** "
        "(fast bulk startup, prefix-cached parallel batch generation). "
        "Applies to Soundstage, Voice Design, and Dubbing."
    )


def apply_drama3_settings_update(
    backend: str,
    model: str,
    comfy_experts: str = "",
    *,
    store=None,
) -> tuple[Drama3GlobalSettings, str]:
    """Apply a UI change to global Drama 3 settings, stopping active local servers when their config changes."""
    del comfy_experts
    from . import server as drama3_server

    previous = load_drama3_settings(store)
    target_backend = (
        _normalize_backend(backend, default=previous.backend)
        if str(backend or "").strip()
        else previous.backend
    )
    native_checkpoint = previous.native_checkpoint
    norm_model = str(model or "").strip().lower()
    if norm_model in NATIVE_CHECKPOINTS:
        native_checkpoint = norm_model
    candidate = Drama3GlobalSettings(
        backend=target_backend,
        native_checkpoint=native_checkpoint,
    )
    error_note = ""
    try:
        saved = save_drama3_settings(candidate, store=store)
    except H3Error as exc:
        saved = previous
        error_note = f"\n\n**Could not apply change:** {exc}"
    else:
        if saved.backend != previous.backend or saved.native_checkpoint != previous.native_checkpoint:
            drama3_server.stop_all()
    return saved, describe_drama3_settings(saved) + error_note
