"""Global LLM configuration persisted in WorkspaceStore and session-scoped OpenAI keys."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import threading
from typing import Any

from h3_app.catalog import (
    DEFAULT_GEMINI_PROMPT_MODEL,
    DEFAULT_OPENAI_PROMPT_MODEL,
    GEMINI_PROMPT_MODELS,
    OPENAI_PROMPT_MODELS,
)
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_models import (
    BASALT_LLM_ALIASES,
    BASALT_LLM_MODELS,
    DEFAULT_BASALT_LLM_MODEL,
)

from . import gemini

PROVIDER_GEMINI = "gemini"
PROVIDER_BASALT = "basalt"
PROVIDER_OPENAI = "openai"
PROVIDERS = (PROVIDER_GEMINI, PROVIDER_BASALT, PROVIDER_OPENAI)

PROVIDER_LABELS: dict[str, str] = {
    PROVIDER_GEMINI: "Gemini",
    PROVIDER_BASALT: "Local (Basalt)",
    PROVIDER_OPENAI: "OpenAI-compatible",
}

PROVIDER_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    PROVIDER_GEMINI: (
        "Hosted",
        "Text, images, video, and audio via the Gemini API. Uses the session Gemini key, GEMINI_FREE_API_KEY for light models, or GEMINI_API_KEY.",
    ),
    PROVIDER_BASALT: (
        "Local GPU",
        "Runs Qwen4-35B-A3B or Muse-Glimmer-1.5-30B NVFP4 locally on Blackwell via Basalt with vision/video support and automatic VRAM sleep/wake.",
    ),
    PROVIDER_OPENAI: (
        "Custom API",
        "Official OpenAI, Azure AI Foundry, OpenRouter, or any OpenAI-compatible chat endpoint.",
    ),
}

BASALT_BACKEND_LABEL = PROVIDER_LABELS[PROVIDER_BASALT]
SETTINGS_KEY = "llm.global"
DEFAULT_BASALT_PORT = 8095
DEFAULT_BASALT_IDLE_SLEEP_SECONDS = 180
DEFAULT_BASALT_MAX_CONTEXT = 32768
BASALT_CONTEXT_PRESETS: tuple[tuple[int, str], ...] = (
    (8192, "8K (compact VRAM)"),
    (16384, "16K"),
    (32768, "32K (default)"),
    (65536, "64K"),
    (131072, "128K"),
    (262144, "256K"),
)
BASALT_CONTEXT_VALUES = tuple(tokens for tokens, _ in BASALT_CONTEXT_PRESETS)
BASALT_SLEEP_MODES = ("auto", "off")
BASALT_REASONING_MODES = ("off", "low", "high")
BASALT_REASONING_CHOICES: tuple[tuple[str, str], ...] = (
    ("Off (fastest, best for structured prompts & JSON)", "off"),
    ("Low (light reasoning)", "low"),
    ("High (deep reasoning)", "high"),
)

_BASALT_SHORT_LABELS: dict[str, str] = {
    "basalt_qwen4_35b_uncensored": "Qwen4-35B-A3B Uncensored NVFP4",
    "basalt_qwen4_35b_official": "Qwen4-35B-A3B Official NVFP4",
    "basalt_muse_glimmer_15_30b": "Muse-Glimmer-1.5-30B NVFP4",
}

_openai_session_lock = threading.Lock()
_openai_session_keys: dict[str, str] = {}


def set_session_openai_key(owner: str, key: str | None) -> None:
    """Store an in-memory temporary OpenAI-compatible key for ``owner`` (never written to disk)."""
    normalized_owner = str(owner or "").strip()
    if not normalized_owner:
        raise H3Error("A valid browser session is required to store a session OpenAI API key.")
    cleaned = str(key or "").strip()
    with _openai_session_lock:
        if cleaned:
            _openai_session_keys[normalized_owner] = cleaned
        else:
            _openai_session_keys.pop(normalized_owner, None)


def clear_session_openai_key(owner: str) -> None:
    """Remove any in-memory session OpenAI-compatible key for ``owner``."""
    normalized_owner = str(owner or "").strip()
    if not normalized_owner:
        return
    with _openai_session_lock:
        _openai_session_keys.pop(normalized_owner, None)


def session_openai_key(owner: str | None = None) -> str:
    """Return the in-memory session OpenAI-compatible key for ``owner`` or the current context."""
    target = str(owner).strip() if owner is not None else (gemini.current_owner() or "")
    if not target:
        return ""
    with _openai_session_lock:
        return _openai_session_keys.get(target, "")


def session_openai_key_status(owner: str | None = None) -> dict[str, Any]:
    """Non-secret summary of the active OpenAI-compatible API key source for ``owner``."""
    saved = session_openai_key(owner)
    env_set = bool(os.getenv("OPENAI_API_KEY", "").strip())
    active_source = "session" if saved else ("env" if env_set else "none")
    return {
        "session_set": bool(saved),
        "env_set": env_set,
        "active_source": active_source,
        "masked": gemini.mask_key(saved) if saved else "",
    }


def normalize_provider(raw: str | None, *, default: str = PROVIDER_GEMINI) -> str:
    """Map UI labels, legacy backend strings, or provider IDs to a canonical provider key."""
    value = str(raw or "").strip().lower()
    if value in {"", "global", "system", "default"}:
        return default
    if value in {PROVIDER_GEMINI, "gemini api"}:
        return PROVIDER_GEMINI
    if value in {PROVIDER_BASALT, "local (basalt)", "local basalt", "local-basalt", "local_basalt", "basalt local"}:
        return PROVIDER_BASALT
    if value in {PROVIDER_OPENAI, "openai-compatible", "openai compatible", "lightning ai"}:
        return PROVIDER_OPENAI
    return default


def is_basalt_backend(raw: str | None) -> bool:
    value = str(raw or "").strip().lower()
    return value in {PROVIDER_BASALT, "local (basalt)", "local basalt", "local-basalt", "local_basalt", "basalt local"}


def is_global_backend(raw: str | None) -> bool:
    return str(raw or "").strip().lower() in {"", "global", "system", "default"}


def _normalize_gemini_model(raw: str | None) -> str:
    value = str(raw or "").strip()
    return value if value in GEMINI_PROMPT_MODELS else DEFAULT_GEMINI_PROMPT_MODEL


def _normalize_basalt_model(raw: str | None) -> str:
    value = str(raw or "").strip()
    if value in BASALT_LLM_MODELS:
        return value
    low = value.lower()
    for key, alias in BASALT_LLM_ALIASES.items():
        if low == alias.lower():
            return key
    if "muse" in low or "glimmer" in low:
        return "basalt_muse_glimmer_15_30b"
    if "uncensored" in low or "delamain" in low or "benthecarman" in low:
        return "basalt_qwen4_35b_uncensored"
    if "official" in low or "jesdga" in low:
        return "basalt_qwen4_35b_official"
    return DEFAULT_BASALT_LLM_MODEL


def _normalize_sleep_mode(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    return value if value in BASALT_SLEEP_MODES else "auto"


def _normalize_reasoning(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    return value if value in BASALT_REASONING_MODES else "off"


def _normalize_int(raw: Any, default: int, *, minimum: int, maximum: int) -> int:
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


@dataclass(frozen=True)
class LLMGlobalSettings:
    """Global LLM provider, model, and Basalt runtime settings persisted in WorkspaceStore."""

    provider: str = PROVIDER_GEMINI
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL
    basalt_model: str = DEFAULT_BASALT_LLM_MODEL
    basalt_url: str = ""
    basalt_bin: str = ""
    basalt_port: int = DEFAULT_BASALT_PORT
    basalt_sleep_mode: str = "auto"
    basalt_idle_sleep_seconds: int = DEFAULT_BASALT_IDLE_SLEEP_SECONDS
    basalt_max_context: int = DEFAULT_BASALT_MAX_CONTEXT
    basalt_reasoning: str = "off"
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL
    openai_base_url: str = ""

    @property
    def provider_label(self) -> str:
        return PROVIDER_LABELS.get(self.provider, "Gemini")

    @property
    def backend_name(self) -> str:
        """Canonical prompt-writer backend name (`Gemini`, `Local (Basalt)`, or `OpenAI-compatible`)."""
        return self.provider_label

    @property
    def basalt_alias(self) -> str:
        return BASALT_LLM_ALIASES.get(self.basalt_model, self.basalt_model)

    @property
    def basalt_model_label(self) -> str:
        return BASALT_LLM_MODELS.get(self.basalt_model, self.basalt_model)

    @property
    def basalt_model_short_label(self) -> str:
        return _BASALT_SHORT_LABELS.get(self.basalt_model, self.basalt_model)

    @property
    def resolved_basalt_url(self) -> str:
        if self.basalt_url.strip():
            return self.basalt_url.strip().rstrip("/")
        return f"http://127.0.0.1:{int(self.basalt_port)}"

    @property
    def active_model_id(self) -> str:
        if self.provider == PROVIDER_BASALT:
            return self.basalt_model
        if self.provider == PROVIDER_OPENAI:
            return self.openai_model
        return self.gemini_model

    @property
    def active_model_label(self) -> str:
        if self.provider == PROVIDER_BASALT:
            return self.basalt_model_label
        if self.provider == PROVIDER_OPENAI:
            return self.openai_model
        return self.gemini_model

    @property
    def active_model_short_label(self) -> str:
        if self.provider == PROVIDER_BASALT:
            return self.basalt_model_short_label
        if self.provider == PROVIDER_OPENAI:
            return self.openai_model
        return self.gemini_model

    @property
    def summary_short(self) -> str:
        return f"{self.provider_label} · {self.active_model_short_label}"


def default_llm_settings() -> LLMGlobalSettings:
    """Resolve global LLM defaults from environment variables (Gemini default; Basalt defaults to Official-NVFP4)."""
    env = os.environ
    provider = normalize_provider(env.get("H3_LLM_PROVIDER"), default=PROVIDER_GEMINI)
    gemini_model = _normalize_gemini_model(env.get("H3_GEMINI_MODEL") or DEFAULT_GEMINI_PROMPT_MODEL)
    basalt_model = _normalize_basalt_model(env.get("H3_BASALT_MODEL") or DEFAULT_BASALT_LLM_MODEL)
    basalt_url = str(env.get("H3_BASALT_URL") or "").strip()
    basalt_bin = str(env.get("H3_BASALT_BIN") or "").strip()
    basalt_port = _normalize_int(env.get("H3_BASALT_PORT"), DEFAULT_BASALT_PORT, minimum=1024, maximum=65535)
    basalt_sleep_mode = _normalize_sleep_mode(env.get("H3_BASALT_SLEEP") or "auto")
    basalt_idle_sleep = _normalize_int(
        env.get("H3_BASALT_IDLE_SLEEP"),
        DEFAULT_BASALT_IDLE_SLEEP_SECONDS,
        minimum=0,
        maximum=86400,
    )
    basalt_max_context = _normalize_int(
        env.get("H3_BASALT_MAX_CONTEXT"),
        DEFAULT_BASALT_MAX_CONTEXT,
        minimum=4096,
        maximum=1048576,
    )
    basalt_reasoning = _normalize_reasoning(env.get("H3_BASALT_REASONING") or "off")
    openai_model = str(env.get("OPENAI_MODEL") or "").strip() or DEFAULT_OPENAI_PROMPT_MODEL
    openai_base_url = str(env.get("OPENAI_BASE_URL") or "").strip()
    return LLMGlobalSettings(
        provider=provider,
        gemini_model=gemini_model,
        basalt_model=basalt_model,
        basalt_url=basalt_url,
        basalt_bin=basalt_bin,
        basalt_port=basalt_port,
        basalt_sleep_mode=basalt_sleep_mode,
        basalt_idle_sleep_seconds=basalt_idle_sleep,
        basalt_max_context=basalt_max_context,
        basalt_reasoning=basalt_reasoning,
        openai_model=openai_model,
        openai_base_url=openai_base_url,
    )


def _read_store_payload(store) -> dict[str, Any]:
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


def load_llm_settings(store=None) -> LLMGlobalSettings:
    """Load persisted global LLM settings overlaid onto environment defaults."""
    defaults = default_llm_settings()
    payload = _read_store_payload(store)
    if not payload:
        return defaults
    saved_openai_model = str(payload.get("openai_model") or "").strip()
    if not saved_openai_model or (
        saved_openai_model == DEFAULT_OPENAI_PROMPT_MODEL and defaults.openai_model != DEFAULT_OPENAI_PROMPT_MODEL
    ):
        openai_model = defaults.openai_model
    else:
        openai_model = saved_openai_model
    return LLMGlobalSettings(
        provider=normalize_provider(payload.get("provider"), default=defaults.provider),
        gemini_model=_normalize_gemini_model(payload.get("gemini_model") or defaults.gemini_model),
        basalt_model=_normalize_basalt_model(payload.get("basalt_model") or defaults.basalt_model),
        basalt_url=str(payload["basalt_url"] if "basalt_url" in payload else defaults.basalt_url).strip(),
        basalt_bin=str(payload["basalt_bin"] if "basalt_bin" in payload else defaults.basalt_bin).strip(),
        basalt_port=_normalize_int(payload.get("basalt_port"), defaults.basalt_port, minimum=1024, maximum=65535),
        basalt_sleep_mode=_normalize_sleep_mode(payload.get("basalt_sleep_mode") or defaults.basalt_sleep_mode),
        basalt_idle_sleep_seconds=_normalize_int(
            payload["basalt_idle_sleep_seconds"]
            if "basalt_idle_sleep_seconds" in payload
            else defaults.basalt_idle_sleep_seconds,
            defaults.basalt_idle_sleep_seconds,
            minimum=0,
            maximum=86400,
        ),
        basalt_max_context=_normalize_int(
            payload.get("basalt_max_context"),
            defaults.basalt_max_context,
            minimum=4096,
            maximum=1048576,
        ),
        basalt_reasoning=_normalize_reasoning(payload.get("basalt_reasoning") or defaults.basalt_reasoning),
        openai_model=openai_model,
        openai_base_url=str(payload.get("openai_base_url") or defaults.openai_base_url).strip(),
    )


def validate_llm_settings(settings: LLMGlobalSettings) -> LLMGlobalSettings:
    """Validate global LLM settings before persistence."""
    if settings.provider not in PROVIDERS:
        raise H3Error(f"Unsupported LLM provider: {settings.provider!r}.")
    if settings.gemini_model not in GEMINI_PROMPT_MODELS:
        raise H3Error(f"Unsupported Gemini model: {settings.gemini_model!r}.")
    if settings.basalt_model not in BASALT_LLM_MODELS:
        raise H3Error(f"Unsupported Basalt local LLM model: {settings.basalt_model!r}.")
    if settings.basalt_sleep_mode not in BASALT_SLEEP_MODES:
        raise H3Error("Basalt sleep mode must be 'auto' or 'off'.")
    if settings.basalt_reasoning not in BASALT_REASONING_MODES:
        raise H3Error("Basalt reasoning effort must be 'off', 'low', or 'high'.")
    if not (1024 <= int(settings.basalt_port) <= 65535):
        raise H3Error("Basalt port must be between 1024 and 65535.")
    if not (0 <= int(settings.basalt_idle_sleep_seconds) <= 86400):
        raise H3Error("Basalt idle sleep timeout must be between 0 and 86400 seconds.")
    if not (4096 <= int(settings.basalt_max_context) <= 1048576):
        raise H3Error("Basalt max context must be between 4096 and 1048576 tokens.")
    if not str(settings.openai_model or "").strip():
        raise H3Error("OpenAI-compatible model name cannot be empty.")
    return settings


def save_llm_settings(settings: LLMGlobalSettings, store=None) -> LLMGlobalSettings:
    """Validate and persist global LLM settings into WorkspaceStore."""
    validated = validate_llm_settings(settings)
    target = JOBS.store if store is None else store
    if target is not None and hasattr(target, "set_setting"):
        target.set_setting(
            SETTINGS_KEY,
            json.dumps(
                {
                    "provider": validated.provider,
                    "gemini_model": validated.gemini_model,
                    "basalt_model": validated.basalt_model,
                    "basalt_url": validated.basalt_url,
                    "basalt_bin": validated.basalt_bin,
                    "basalt_port": validated.basalt_port,
                    "basalt_sleep_mode": validated.basalt_sleep_mode,
                    "basalt_idle_sleep_seconds": validated.basalt_idle_sleep_seconds,
                    "basalt_max_context": validated.basalt_max_context,
                    "basalt_reasoning": validated.basalt_reasoning,
                    "openai_model": validated.openai_model,
                    "openai_base_url": validated.openai_base_url,
                },
                sort_keys=True,
            ),
        )
    return validated


def describe_llm_settings(settings: LLMGlobalSettings) -> str:
    """Concise human-readable summary of the active global LLM."""
    if settings.provider == PROVIDER_BASALT:
        mode = (
            f"remote ({settings.resolved_basalt_url})"
            if settings.basalt_url
            else (
                f"auto-sleep after {settings.basalt_idle_sleep_seconds}s"
                if settings.basalt_sleep_mode == "auto" and settings.basalt_idle_sleep_seconds > 0
                else ("auto-sleep on GPU handoff" if settings.basalt_sleep_mode == "auto" else "sleep off")
            )
        )
        ctx_k = settings.basalt_max_context // 1024
        return (
            f"Active LLM: **Local (Basalt)** · **{settings.basalt_model_short_label}** · "
            f"{ctx_k}K context · {mode}. Applies across all prompt writers, Storyboard, Soundstage, Podcast, and Dubbing text tasks."
        )
    if settings.provider == PROVIDER_OPENAI:
        endpoint = settings.openai_base_url or os.getenv("OPENAI_BASE_URL", "").strip() or "official OpenAI API"
        return (
            f"Active LLM: **OpenAI-compatible** · **{settings.openai_model}** ({endpoint}). "
            "Applies across all prompt writers, Storyboard, Soundstage, Podcast, and Dubbing text tasks."
        )
    return (
        f"Active LLM: **Gemini** · **{settings.gemini_model}**. "
        "Applies across all prompt writers, Storyboard, Soundstage, Podcast, Dubbing, and multimodal reviews."
    )


def active_llm_payload(
    settings: LLMGlobalSettings | None = None,
    *,
    owner: str | None = None,
) -> dict[str, Any]:
    """Compact summary payload shared with every workspace page so they display the active System LLM."""
    cfg = settings or load_llm_settings()
    return {
        "provider": cfg.provider,
        "provider_label": cfg.provider_label,
        "backend_name": cfg.backend_name,
        "model": cfg.active_model_id,
        "model_label": cfg.active_model_label,
        "model_short": cfg.active_model_short_label,
        "summary": cfg.summary_short,
        "gemini_model": cfg.gemini_model,
        "basalt_model": cfg.basalt_model,
        "openai_model": cfg.openai_model,
        "supports_images": True,
        "supports_video": cfg.provider in (PROVIDER_GEMINI, PROVIDER_BASALT),
        "supports_audio": cfg.provider == PROVIDER_GEMINI,
        "is_local": cfg.provider == PROVIDER_BASALT and not bool(cfg.basalt_url),
        "gemini_key_ready": gemini.session_key_status(owner)["active_source"] != "none",
        "openai_key_ready": session_openai_key_status(owner)["active_source"] != "none",
    }


def system_llm_payload(
    settings: LLMGlobalSettings | None = None,
    *,
    owner: str | None = None,
    basalt_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full LLM configuration + catalog choices payload for the System page."""
    cfg = settings or load_llm_settings()
    providers = [
        {
            "id": pid,
            "label": PROVIDER_LABELS[pid],
            "badge": PROVIDER_DESCRIPTIONS[pid][0],
            "description": PROVIDER_DESCRIPTIONS[pid][1],
        }
        for pid in PROVIDERS
    ]
    basalt_models = [
        {
            "id": key,
            "label": label,
            "short_label": _BASALT_SHORT_LABELS.get(key, key),
            "alias": BASALT_LLM_ALIASES.get(key, key),
            "default": key == DEFAULT_BASALT_LLM_MODEL,
        }
        for key, label in BASALT_LLM_MODELS.items()
    ]
    summary_md = describe_llm_settings(cfg)
    return {
        **active_llm_payload(cfg, owner=owner),
        "basalt_url": cfg.basalt_url,
        "basalt_bin": cfg.basalt_bin,
        "basalt_port": cfg.basalt_port,
        "basalt_sleep_mode": cfg.basalt_sleep_mode,
        "basalt_idle_sleep_seconds": cfg.basalt_idle_sleep_seconds,
        "basalt_max_context": cfg.basalt_max_context,
        "basalt_reasoning": cfg.basalt_reasoning,
        "openai_base_url": cfg.openai_base_url,
        "providers": providers,
        "gemini_models": list(GEMINI_PROMPT_MODELS),
        "basalt_models": basalt_models,
        "openai_models": list(OPENAI_PROMPT_MODELS),
        "context_presets": [{"tokens": tok, "label": label} for tok, label in BASALT_CONTEXT_PRESETS],
        "reasoning_choices": [{"id": val, "label": label} for label, val in BASALT_REASONING_CHOICES],
        "summary_md": summary_md,
        "summary_plain": summary_md.replace("**", ""),
        "openai_key": session_openai_key_status(owner),
        "basalt_status": basalt_runtime,
    }


def apply_llm_settings_update(
    updates: dict[str, Any],
    *,
    store=None,
) -> tuple[LLMGlobalSettings, str | None]:
    """Apply a partial System UI update to global LLM settings, restarting/stopping Basalt if needed."""
    previous = load_llm_settings(store)
    raw = dict(updates or {})
    provider = (
        normalize_provider(raw["provider"], default=previous.provider)
        if "provider" in raw
        else previous.provider
    )
    candidate = LLMGlobalSettings(
        provider=provider,
        gemini_model=_normalize_gemini_model(raw.get("gemini_model") if "gemini_model" in raw else previous.gemini_model),
        basalt_model=_normalize_basalt_model(raw.get("basalt_model") if "basalt_model" in raw else previous.basalt_model),
        basalt_url=str(raw["basalt_url"] if "basalt_url" in raw else previous.basalt_url).strip(),
        basalt_bin=str(raw["basalt_bin"] if "basalt_bin" in raw else previous.basalt_bin).strip(),
        basalt_port=_normalize_int(
            raw.get("basalt_port") if "basalt_port" in raw else previous.basalt_port,
            previous.basalt_port,
            minimum=1024,
            maximum=65535,
        ),
        basalt_sleep_mode=_normalize_sleep_mode(
            raw.get("basalt_sleep_mode") if "basalt_sleep_mode" in raw else previous.basalt_sleep_mode
        ),
        basalt_idle_sleep_seconds=_normalize_int(
            raw.get("basalt_idle_sleep_seconds")
            if "basalt_idle_sleep_seconds" in raw
            else previous.basalt_idle_sleep_seconds,
            previous.basalt_idle_sleep_seconds,
            minimum=0,
            maximum=86400,
        ),
        basalt_max_context=_normalize_int(
            raw.get("basalt_max_context") if "basalt_max_context" in raw else previous.basalt_max_context,
            previous.basalt_max_context,
            minimum=4096,
            maximum=1048576,
        ),
        basalt_reasoning=_normalize_reasoning(
            raw.get("basalt_reasoning") if "basalt_reasoning" in raw else previous.basalt_reasoning
        ),
        openai_model=str(raw.get("openai_model") if "openai_model" in raw else previous.openai_model).strip()
        or DEFAULT_OPENAI_PROMPT_MODEL,
        openai_base_url=str(
            raw["openai_base_url"] if "openai_base_url" in raw else previous.openai_base_url
        ).strip(),
    )
    try:
        saved = save_llm_settings(candidate, store=store)
    except H3Error as exc:
        return previous, str(exc)

    basalt_changed = (
        saved.provider != previous.provider
        or saved.basalt_model != previous.basalt_model
        or saved.basalt_url != previous.basalt_url
        or saved.basalt_bin != previous.basalt_bin
        or saved.basalt_port != previous.basalt_port
        or saved.basalt_sleep_mode != previous.basalt_sleep_mode
        or saved.basalt_idle_sleep_seconds != previous.basalt_idle_sleep_seconds
        or saved.basalt_max_context != previous.basalt_max_context
    )
    if basalt_changed:
        from . import basalt as basalt_runtime

        basalt_runtime.stop_basalt_server()
    return saved, None
