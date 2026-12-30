"""Shared prompt-writer plumbing: uploaded media, system prompts and the Gemini/OpenAI-compatible request."""

from __future__ import annotations

import base64
from pathlib import Path
import re
from typing import Any, Iterable

import requests

from h3_app.catalog import GEMINI_PROMPT_MODELS, DEFAULT_OPENAI_PROMPT_MODEL
from h3_app.errors import H3Error
from h3_app.llm import client as llm_client, gemini, media_type, openai_compatible, strip_code_fence
from h3_app.llm.config import (
    PROVIDER_BASALT,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    is_basalt_backend,
    is_global_backend,
    load_llm_settings,
)


def uploaded_media_path(value: Any) -> Path | None:
    """Resolve filepath values returned by Gradio media components."""
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        candidate = Path(value)
    elif isinstance(value, dict):
        raw = value.get("path") or value.get("name")
        candidate = Path(raw) if raw else None
    elif isinstance(value, (tuple, list)) and value:
        # Older Gradio Video versions may return (video_path, subtitles_path).
        return uploaded_media_path(value[0])
    else:
        raw = getattr(value, "path", None) or getattr(value, "name", None)
        candidate = Path(raw) if raw else None
    if candidate is None or not candidate.is_file():
        raise H3Error(f"Prompt-enhancer media file does not exist: {candidate}")
    return candidate


def active_prompt_media(
    mode: str,
    first_image: Any,
    last_image: Any,
    reference_images: Iterable[Any],
    reference_videos: Iterable[Any],
    reference_audios: Iterable[Any],
) -> list[tuple[str, Path]]:
    media: list[tuple[str, Path]] = []
    if mode == "First / last frame":
        frame_values = []
        if first_image is not None:
            frame_values.append(("<Picture 1> (first frame)", first_image))
        if last_image is not None:
            picture_number = 2 if first_image is not None else 1
            frame_values.append(
                (f"<Picture {picture_number}> (last frame)", last_image)
            )
        for label, value in frame_values:
            path = uploaded_media_path(value) if value is not None else None
            if path is not None:
                media.append((label, path))
        return media
    if mode != "Reference media":
        return media
    groups = (
        ("Picture", reference_images),
        ("Video", reference_videos),
        ("Audio", reference_audios),
    )
    for prefix, values in groups:
        for index, value in enumerate(values, 1):
            path = uploaded_media_path(value) if value is not None else None
            if path is not None:
                media.append((f"<{prefix} {index}>", path))
    return media


_SYSTEM_PROMPT_CACHE: dict[Path, tuple[int, int, str]] = {}


def read_system_prompt(system_path: Path, target: str) -> str:
    if not system_path.is_file():
        raise H3Error(f"Missing {target} system prompt: {system_path}")
    resolved = system_path.resolve()
    stat = resolved.stat()
    cached = _SYSTEM_PROMPT_CACHE.get(resolved)
    if cached is not None and cached[:2] == (stat.st_mtime_ns, stat.st_size):
        system_prompt = cached[2]
    else:
        system_prompt = resolved.read_text(encoding="utf-8").strip()
        if system_prompt:
            _SYSTEM_PROMPT_CACHE[resolved] = (stat.st_mtime_ns, stat.st_size, system_prompt)
    if not system_prompt:
        raise H3Error(f"{target} system prompt is empty.")
    return system_prompt


_H3_SECTION_RE = re.compile(
    r"<!--\s*H3_SECTION:\s*([A-Z0-9_]+)_START\s*-->\s*(.*?)\s*<!--\s*H3_SECTION:\s*\1_END\s*-->",
    re.DOTALL,
)


def read_h3_system_prompt(
    system_path: Path,
    *,
    mode: str | None = None,
    include_output_packaging: bool = True,
) -> str:
    """Read ``prompts/prompt.txt`` and return only the sections relevant to ``mode`` and task.

    Custom plain-text prompt files without ``<!-- H3_SECTION: ... -->`` markers are returned
    unchanged so user-customized guidelines and test fixtures continue to work as-is.
    """
    raw = read_system_prompt(system_path, "MiniMax H3")
    if "<!-- H3_SECTION:" not in raw:
        return raw
    sections = {match.group(1): match.group(2).strip() for match in _H3_SECTION_RE.finditer(raw)}
    if "CORE" not in sections:
        return re.sub(r"<!--\s*H3_SECTION:[^>]*-->\s*", "", raw).strip()

    normalized_mode = str(mode or "").strip()
    selected = ["CORE"]
    if normalized_mode == "Text to video":
        if include_output_packaging:
            selected.append("OUTPUT_RAW")
        selected.append("EXAMPLES_T2VA")
    elif normalized_mode == "First / last frame":
        selected.append("BASE_MODE")
        if include_output_packaging:
            selected.append("OUTPUT_RAW")
        selected.append("EXAMPLES_FL2VA")
    elif normalized_mode == "Reference media":
        selected.append("REF2VA")
        if include_output_packaging:
            selected.append("OUTPUT_RAW")
        selected.append("EXAMPLES_REF2VA")
    else:
        selected.extend(("BASE_MODE", "REF2VA"))
        if include_output_packaging:
            selected.append("OUTPUT_RAW")
        selected.extend(("EXAMPLES_T2VA", "EXAMPLES_FL2VA", "EXAMPLES_REF2VA"))

    return "\n\n---\n\n".join(sections[key] for key in selected if sections.get(key))


def _format_user_request(
    target: str,
    rough_prompt: str,
    context: str,
    request_text: str | None,
    *,
    empty_fallback: str = "(No text supplied; infer only from the images.)",
) -> str:
    extra_context = str(context or "").strip()
    if request_text is not None:
        return f"{request_text}\n\n{extra_context}" if extra_context else request_text
    context_block = f"{context}\n" if context else ""
    return (
        f"Create the final {target} prompt from the following user input.\n"
        f"{context_block}User text:\n"
        f"{rough_prompt or empty_fallback}"
    )


def _media_noun(path: Path) -> str:
    mime = media_type(Path(path))
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("audio/"):
        return "audio"
    return "image"


def media_paths(media_values: Iterable[tuple[str, Any]]) -> list[tuple[str, Path]]:
    media: list[tuple[str, Path]] = []
    for label, value in media_values:
        if value is not None:
            path = uploaded_media_path(value)
            if path is not None:
                media.append((label, path))
    return media


def write_prompt(
    *,
    prompt: str,
    model: str,
    temporary_api_key: str,
    target: str,
    system_path: Path,
    media_values: Iterable[tuple[str, Any]],
    context: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    temperature: float | None = None,
    request_text: str | None = None,
    json_output: bool = False,
    system_prompt_override: str | None = None,
    inline_still: bool = False,
) -> tuple[str, str]:
    """Generate a model-specific prompt from text and optional media inputs.

    ``request_text`` replaces the generic wrapper when a writer prompt expects
    the request in its own format, such as FLUX 3's TARGET CANVAS line; any
    non-empty ``context`` (e.g. validation retry feedback) is appended cleanly.
    """
    using_global = is_global_backend(backend)
    if using_global:
        global_cfg = load_llm_settings()
        if global_cfg.provider == PROVIDER_BASALT:
            backend = "Local (Basalt)"
        elif global_cfg.provider == PROVIDER_OPENAI:
            backend = "OpenAI-compatible"
            openai_model = global_cfg.openai_model
            openai_base_url = global_cfg.openai_base_url or None
            openai_api_key = ""
        else:
            backend = "Gemini"
            model = global_cfg.gemini_model
            temporary_api_key = ""
    if is_basalt_backend(backend):
        return write_prompt_basalt(
            prompt=prompt,
            request_text=request_text,
            target=target,
            system_path=system_path,
            media_values=media_values,
            context=context,
            temperature=temperature,
            json_output=json_output,
            system_prompt_override=system_prompt_override,
        )
    if backend == "OpenAI-compatible":
        return write_prompt_openai(
            prompt=prompt,
            model=openai_model,
            request_text=request_text,
            temporary_api_key=openai_api_key,
            temporary_url=openai_base_url,
            target=target,
            system_path=system_path,
            media_values=media_values,
            context=context,
            temperature=temperature,
            json_output=json_output,
            system_prompt_override=system_prompt_override,
            allow_server_key_for_url=using_global,
        )
    if backend != "Gemini":
        return str(prompt or ""), f"Prompt enhancement failed: unsupported backend {backend!r}."
    try:
        if model not in GEMINI_PROMPT_MODELS:
            raise H3Error(f"Unsupported Gemini prompt model: {model}")
        key = gemini.api_key(temporary_api_key, model=model)
        system_prompt = (
            system_prompt_override.strip()
            if system_prompt_override is not None
            else read_system_prompt(system_path, target)
        )
        if not system_prompt:
            raise H3Error(f"{target} system prompt is empty.")
        media = media_paths(media_values)
        rough_prompt = str(prompt or "").strip()
        if not rough_prompt and not media:
            raise H3Error("Enter a prompt or upload an image before enhancing.")
        parts: list[dict[str, Any]] = [
            {"text": _format_user_request(target, rough_prompt, context, request_text)}
        ]
        gen_config: dict[str, Any] = {
            "temperature": 0.6 if temperature is None else float(temperature),
            "maxOutputTokens": 16384,
        }
        if json_output:
            gen_config["responseMimeType"] = "application/json"
        with gemini.Session(key) as session:
            for label, path in media:
                noun = _media_noun(path)
                parts.append({"text": f"The next uploaded {noun} is {label}."})
                # A single small grounding image fits in generateContent. Keep
                # original pixels and avoid separate file upload and deletion.
                mime = media_type(path)
                if (inline_still and len(media) == 1 and mime in ("image/jpeg", "image/png", "image/webp")
                        and path.stat().st_size <= 4 * 1024 * 1024):
                    parts.append({"inlineData": {
                        "mimeType": mime, "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                    }})
                else:
                    parts.append(session.file_part(path))
            payload = session.generate(
                model,
                parts,
                system_prompt=system_prompt,
                generation_config=gen_config,
            )
        enhanced = strip_code_fence(gemini.reply_text(payload))
        if not enhanced:
            raise H3Error(
                f"Gemini returned no enhanced prompt ({gemini.empty_reply_reason(payload)})."
            )
        return (
            enhanced,
            f"Enhanced {target} prompt with {model} using {len(media)} image(s).",
        )
    except (H3Error, requests.RequestException, OSError, ValueError) as exc:
        return str(prompt or ""), f"Prompt enhancement failed: {exc}"


def write_prompt_openai(
    *,
    prompt: str,
    model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    request_text: str | None = None,
    temporary_api_key: str,
    temporary_url: str | None = None,
    target: str,
    system_path: Path,
    media_values: Iterable[tuple[str, Any]],
    context: str,
    temperature: float | None = None,
    json_output: bool = False,
    system_prompt_override: str | None = None,
    allow_server_key_for_url: bool = False,
) -> tuple[str, str]:
    """Use the OpenAI-compatible endpoint with a target-specific prompt and images."""
    try:
        model = openai_compatible.model(model)
        key = openai_compatible.api_key(
            temporary_api_key, temporary_url, allow_server_key_for_url=allow_server_key_for_url
        )
        system_prompt = (
            system_prompt_override.strip()
            if system_prompt_override is not None
            else read_system_prompt(system_path, target)
        )
        if not system_prompt:
            raise H3Error(f"{target} system prompt is empty.")
        media = media_paths(media_values)
        if not all(openai_compatible.is_image(path) for _label, path in media):
            raise H3Error("OpenAI-compatible prompt enhancement supports images only.")
        rough_prompt = str(prompt or "").strip()
        if not rough_prompt and not media:
            raise H3Error("Enter a prompt or upload an image before enhancing.")

        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": _format_user_request(target, rough_prompt, context, request_text),
        }]
        for label, path in media:
            content.extend((
                {"type": "text", "text": f"The next uploaded image is {label}."},
                openai_compatible.image_part(path),
            ))
        enhanced = strip_code_fence(
            openai_compatible.complete(
                key,
                model,
                system_prompt,
                content,
                temporary_url,
                temperature=temperature,
                json_output=json_output,
            )
        )
        if not enhanced:
            raise H3Error("The OpenAI-compatible model returned no enhanced prompt.")
        return (
            enhanced,
            f"Enhanced {target} prompt with {model} "
            f"using {len(media)} image(s).",
        )
    except (H3Error, OSError, ValueError) as exc:
        return str(prompt or ""), f"Prompt enhancement failed: {exc}"


def write_prompt_basalt(
    *,
    prompt: str,
    request_text: str | None = None,
    target: str,
    system_path: Path,
    media_values: Iterable[tuple[str, Any]],
    context: str,
    temperature: float | None = None,
    json_output: bool = False,
    system_prompt_override: str | None = None,
) -> tuple[str, str]:
    """Use the managed local Basalt server (Qwen4-35B-A3B NVFP4) with text, images, and video."""
    try:
        system_prompt = (
            system_prompt_override.strip()
            if system_prompt_override is not None
            else read_system_prompt(system_path, target)
        )
        if not system_prompt:
            raise H3Error(f"{target} system prompt is empty.")
        media = media_paths(media_values)
        rough_prompt = str(prompt or "").strip()
        if not rough_prompt and not media:
            raise H3Error("Enter a prompt or upload an image before enhancing.")
        user_text = _format_user_request(target, rough_prompt, context, request_text)
        enhanced, model_label = llm_client.complete(
            system_prompt=system_prompt,
            user_text=user_text,
            media=media,
            backend="Local (Basalt)",
            temperature=0.6 if temperature is None else float(temperature),
            json_output=json_output,
            action=f"{target} prompt generation",
        )
        if not enhanced:
            raise H3Error("Local Basalt returned no enhanced prompt.")
        return (
            enhanced,
            f"Enhanced {target} prompt with {model_label} using {len(media)} media file(s).",
        )
    except (H3Error, requests.RequestException, OSError, ValueError) as exc:
        return str(prompt or ""), f"Prompt enhancement failed: {exc}"
