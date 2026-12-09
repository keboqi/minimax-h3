"""Unified LLM completion facade routing seamlessly to Gemini, Local (Basalt), or OpenAI-compatible.

Every LLM caller in H3 (prompt writers, Storyboard, Soundstage, Podcast, Dubbing text tasks,
Ming layer planning, Breeze script adaptation) calls through this module so global System settings
apply uniformly across the entire workspace, while still honoring explicit overrides from
legacy callers or unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import requests

from h3_app.catalog import GEMINI_PROMPT_MODELS
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error

from . import basalt, gemini, media_type, openai_compatible, repair_json, strip_code_fence
from .config import (
    LLMGlobalSettings,
    PROVIDER_BASALT,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    is_global_backend,
    load_llm_settings,
    normalize_provider,
)


def _resolve_runtime(runtime: RuntimeConfig | None = None) -> RuntimeConfig:
    if isinstance(runtime, RuntimeConfig):
        return runtime
    try:
        from h3_ui.application import _runtime_config

        return _runtime_config()
    except Exception:
        return RuntimeConfig.from_environment(Path(__file__).resolve().parents[2])


@dataclass(frozen=True)
class ResolvedTarget:
    provider: str
    model: str
    model_label: str
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str | None = None
    allow_server_key_for_url: bool = False
    settings: LLMGlobalSettings | None = None


def resolve_target(
    *,
    backend: str | None = None,
    gemini_model: str | None = None,
    gemini_api_key: str = "",
    openai_model: str | None = None,
    openai_api_key: str = "",
    openai_base_url: str | None = None,
    settings: LLMGlobalSettings | None = None,
) -> ResolvedTarget:
    """Resolve the active LLM provider and model from global System settings or explicit overrides."""
    cfg = settings or load_llm_settings()
    use_global = is_global_backend(backend)
    provider = cfg.provider if use_global else normalize_provider(backend, default=cfg.provider)

    if provider == PROVIDER_BASALT:
        return ResolvedTarget(
            provider=PROVIDER_BASALT,
            model=cfg.basalt_alias,
            model_label=cfg.basalt_model_short_label,
            settings=cfg,
        )
    if provider == PROVIDER_OPENAI:
        resolved_model = (
            cfg.openai_model
            if use_global
            else (str(openai_model or "").strip() or cfg.openai_model)
        )
        explicit_url = str(openai_base_url or "").strip() if not use_global else ""
        configured_url = explicit_url or cfg.openai_base_url or None
        return ResolvedTarget(
            provider=PROVIDER_OPENAI,
            model=openai_compatible.model(resolved_model),
            model_label=openai_compatible.model(resolved_model),
            openai_api_key="" if use_global else str(openai_api_key or "").strip(),
            openai_base_url=configured_url,
            # System-configured URLs may use server OPENAI_API_KEY; ad-hoc UI URLs still require a key.
            allow_server_key_for_url=not bool(explicit_url),
            settings=cfg,
        )
    chosen_gemini = (
        cfg.gemini_model
        if use_global
        else (str(gemini_model or "").strip() or cfg.gemini_model)
    )
    return ResolvedTarget(
        provider=PROVIDER_GEMINI,
        model=chosen_gemini,
        model_label=chosen_gemini,
        gemini_api_key="" if use_global else str(gemini_api_key or "").strip(),
        settings=cfg,
    )


def _media_noun(path: Path) -> str:
    mime = media_type(Path(path))
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("audio/"):
        return "audio"
    return "image"


def complete(
    *,
    system_prompt: str,
    user_text: str,
    media: Sequence[tuple[str, Path]] = (),
    backend: str | None = None,
    gemini_model: str | None = None,
    gemini_api_key: str = "",
    openai_model: str | None = None,
    openai_api_key: str = "",
    openai_base_url: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    json_output: bool = False,
    timeout: float = 600.0,
    action: str = "LLM generation",
    runtime: RuntimeConfig | None = None,
    free_gpu: Callable[[], object] | None = None,
    report: Callable[[str], None] | None = None,
    settings: LLMGlobalSettings | None = None,
    skip_audio_for_non_gemini: bool = False,
) -> tuple[str, str]:
    """Execute one unified text or multimodal completion; returns ``(reply_text, model_label)``."""
    target = resolve_target(
        backend=backend,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        settings=settings,
    )
    attachments = [(label, Path(path)) for label, path in media]

    if target.provider == PROVIDER_BASALT:
        active_media: list[tuple[str, Path]] = []
        for label, path in attachments:
            mime = media_type(path)
            if mime.startswith("audio/"):
                if skip_audio_for_non_gemini:
                    continue
                raise H3Error(
                    f"Local Basalt (Qwen4-35B-A3B) does not process audio files ({label}). "
                    "Switch to Gemini in System -> LLM for audio inputs."
                )
            active_media.append((label, path))
        srv = basalt.shared_basalt_server(_resolve_runtime(runtime), target.settings)
        reply = srv.complete(
            system_prompt=system_prompt,
            user_text=user_text,
            media=active_media,
            temperature=temperature,
            max_tokens=max_tokens,
            json_output=json_output,
            timeout=timeout,
            free_gpu=free_gpu,
            report=report or (lambda _m: None),
        )
        return strip_code_fence(reply), target.model_label

    if target.provider == PROVIDER_OPENAI:
        key = openai_compatible.api_key(
            target.openai_api_key,
            target.openai_base_url,
            allow_server_key_for_url=target.allow_server_key_for_url,
        )
        active_media = []
        for label, path in attachments:
            if openai_compatible.is_image(path):
                active_media.append((label, path))
            elif skip_audio_for_non_gemini and media_type(path).startswith("audio/"):
                continue
            else:
                raise H3Error("OpenAI-compatible prompt enhancement supports images only.")
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for label, path in active_media:
            content.extend((
                {"type": "text", "text": f"The next uploaded image is {label}."},
                openai_compatible.image_part(path),
            ))
        reply = openai_compatible.complete(
            key,
            target.model,
            system_prompt,
            content,
            target.openai_base_url,
            temperature=temperature,
            json_output=json_output,
        )
        return strip_code_fence(reply), target.model_label

    # Gemini
    if target.model not in GEMINI_PROMPT_MODELS:
        raise H3Error(f"Unsupported Gemini prompt model: {target.model}")
    key = gemini.api_key(target.gemini_api_key, model=target.model)
    parts: list[dict[str, Any]] = [{"text": user_text}]
    gen_config: dict[str, Any] = {
        "temperature": 0.6 if temperature is None else float(temperature),
        "maxOutputTokens": int(max_tokens) if max_tokens is not None else 16384,
    }
    if json_output:
        gen_config["responseMimeType"] = "application/json"
    try:
        with gemini.Session(key) as session:
            for label, path in attachments:
                noun = _media_noun(path)
                parts.append({"text": f"The next uploaded {noun} is {label}."})
                parts.append(session.file_part(path))
            payload = session.generate(
                target.model,
                parts,
                system_prompt=system_prompt or None,
                generation_config=gen_config,
                timeout=timeout,
                action=action,
            )
    except requests.RequestException as exc:
        raise H3Error(f"Gemini {action} failed: {exc}") from exc
    reply = strip_code_fence(gemini.reply_text(payload))
    if not reply:
        raise H3Error(f"Gemini returned no text ({gemini.empty_reply_reason(payload)}).")
    return reply, target.model_label


def complete_json(**kwargs: Any) -> tuple[Any, str]:
    """Run ``complete(..., json_output=True)`` and parse/repair the returned JSON value."""
    kwargs["json_output"] = True
    raw, model_label = complete(**kwargs)
    parsed = repair_json(raw)
    if parsed is None:
        raise H3Error(f"{model_label} did not return valid JSON.")
    return parsed, model_label
