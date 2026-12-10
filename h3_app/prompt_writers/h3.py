"""MiniMax H3 prompt writers: local 8B, Gemini and OpenAI-compatible, with FL2VA voice labels."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import requests

from h3_app.catalog import (
    DEFAULT_IMAGE_FRAMES,
    DEFAULT_RESULT_FORMAT,
    GEMINI_PROMPT_MODELS,
    DEFAULT_OPENAI_PROMPT_MODEL,
    MAX_REFERENCE_AUDIOS,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.llm import client as llm_client, gemini, media_type, openai_compatible, strip_code_fence
from h3_app.llm.config import (
    PROVIDER_BASALT,
    PROVIDER_OPENAI,
    is_basalt_backend,
    is_global_backend,
    load_llm_settings,
)
from h3_app.policy import (
    active_fl2va_voice_references,
    normalize_result_format,
    validate_image_frame_count,
)
from h3_prompt_rewriter import resolution_for_size as local_prompt_resolution
from h3_prompt_rewriter import rewrite_prompt as rewrite_local_h3_prompt
from h3_prompt_rewriter import task_for_inputs as local_prompt_task
from . import common


_INJECTED_CONTEXT_SEPARATOR = "\n\nUser prompt:\n"


def _split_writer_context(prompt: str) -> tuple[str, str]:
    """Separate application-supplied context (voice slots, continuation) from untrusted user text."""
    text = str(prompt or "")
    if _INJECTED_CONTEXT_SEPARATOR in text:
        prefix, user_part = text.split(_INJECTED_CONTEXT_SEPARATOR, 1)
        if prefix.strip():
            return prefix.strip(), user_part.strip()
    return "", text.strip()


def _prepare_h3_hosted_request(
    *,
    prompt: str,
    mode: str,
    first_image: Any,
    last_image: Any,
    ref_images: tuple[Any, ...],
    ref_videos: tuple[Any, ...],
    ref_audios: tuple[Any, ...],
    duration: float,
    width: int,
    height: int,
    result_format: str,
    image_frames: int,
    runtime: RuntimeConfig,
    continuation_media: Path | None,
    continuation_label: str,
    empty_input_error: str,
    empty_fallback: str,
) -> tuple[str, list[tuple[str, Path]], str]:
    system_prompt = common.read_h3_system_prompt(runtime.prompt_system_path, mode=mode)
    media = common.active_prompt_media(
        mode, first_image, last_image, ref_images, ref_videos, ref_audios,
    )
    if continuation_media is not None:
        media.append((continuation_label, continuation_media))
    writer_context, rough_prompt = _split_writer_context(prompt)
    if not rough_prompt and not media:
        raise H3Error(empty_input_error)

    normalized_result = normalize_result_format(result_format)
    timing_request = (
        f"Requested image frames: {validate_image_frame_count(image_frames)}"
        if normalized_result == "Image"
        else f"Requested duration: {float(duration):.2f} seconds"
    )
    header_lines = [
        "Create the final MiniMax H3 prompt from the following user request.",
        f"UI mode: {mode}",
        f"Result format: {normalized_result}",
        timing_request,
    ]
    if normalized_result != "Audio":
        header_lines.append(f"Requested output: {int(width)}x{int(height)}")
    if writer_context:
        header_lines.append(f"Writer context:\n{writer_context}")
    header_lines.append(f"User text:\n{rough_prompt or empty_fallback}")
    return system_prompt, media, "\n".join(header_lines)


def _enhance_h3_prompt_with_gemini(
    prompt: str,
    model: str,
    temporary_api_key: str,
    mode: str,
    first_image: Any,
    last_image: Any,
    ref_image_1: Any,
    ref_image_2: Any,
    ref_image_3: Any,
    ref_image_4: Any,
    ref_image_5: Any,
    ref_image_6: Any,
    ref_image_7: Any,
    ref_image_8: Any,
    ref_image_9: Any,
    ref_video_1: Any,
    ref_video_2: Any,
    ref_video_3: Any,
    ref_audio_1: Any,
    ref_audio_2: Any,
    ref_audio_3: Any,
    duration: float,
    width: int,
    height: int,
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_frames: int = DEFAULT_IMAGE_FRAMES,
    *,
    runtime: RuntimeConfig,
    continuation_media: Path | None = None,
) -> tuple[str, str]:
    """Generate or enhance an H3 prompt from the active text and media inputs."""
    try:
        if model not in GEMINI_PROMPT_MODELS:
            raise H3Error(f"Unsupported Gemini prompt model: {model}")
        key = gemini.api_key(temporary_api_key, model=model)
        system_prompt, media, request_text = _prepare_h3_hosted_request(
            prompt=prompt,
            mode=mode,
            first_image=first_image,
            last_image=last_image,
            ref_images=(
                ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                ref_image_6, ref_image_7, ref_image_8, ref_image_9,
            ),
            ref_videos=(ref_video_1, ref_video_2, ref_video_3),
            ref_audios=(ref_audio_1, ref_audio_2, ref_audio_3),
            duration=duration,
            width=width,
            height=height,
            result_format=result_format,
            image_frames=image_frames,
            runtime=runtime,
            continuation_media=continuation_media,
            continuation_label="the preceding storyboard scene's video (continuation context)",
            empty_input_error="Enter a prompt or upload media before enhancing.",
            empty_fallback="(No text supplied; infer only from the media.)",
        )
        parts: list[dict[str, Any]] = [{"text": request_text}]
        with gemini.Session(key) as session:
            for label, path in media:
                parts.append({"text": f"The next uploaded file is {label}."})
                parts.append(session.file_part(path))
            payload = session.generate(
                model,
                parts,
                system_prompt=system_prompt,
                generation_config={"temperature": 0.6, "maxOutputTokens": 16384},
            )
        enhanced = strip_code_fence(gemini.reply_text(payload))
        if not enhanced:
            raise H3Error(
                f"Gemini returned no enhanced prompt ({gemini.empty_reply_reason(payload)})."
            )
        return (
            enhanced,
            f"Enhanced with {model} using {len(media)} media file(s).",
        )
    except (H3Error, requests.RequestException, OSError, ValueError) as exc:
        return str(prompt or ""), f"Prompt enhancement failed: {exc}"


def _enhance_h3_prompt_with_openai(
    prompt: str,
    temporary_api_key: str,
    mode: str,
    first_image: Any,
    last_image: Any,
    ref_image_1: Any,
    ref_image_2: Any,
    ref_image_3: Any,
    ref_image_4: Any,
    ref_image_5: Any,
    ref_image_6: Any,
    ref_image_7: Any,
    ref_image_8: Any,
    ref_image_9: Any,
    ref_video_1: Any,
    ref_video_2: Any,
    ref_video_3: Any,
    ref_audio_1: Any,
    ref_audio_2: Any,
    ref_audio_3: Any,
    duration: float,
    width: int,
    height: int,
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_frames: int = DEFAULT_IMAGE_FRAMES,
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    *,
    runtime: RuntimeConfig,
    continuation_media: Path | None = None,
    allow_server_key_for_url: bool = False,
) -> tuple[str, str]:
    """Generate or enhance an H3 prompt through an OpenAI-compatible chat API."""
    try:
        openai_model = openai_compatible.model(openai_model)
        key = openai_compatible.api_key(
            temporary_api_key, openai_base_url, allow_server_key_for_url=allow_server_key_for_url
        )
        system_prompt, media, request_text = _prepare_h3_hosted_request(
            prompt=prompt,
            mode=mode,
            first_image=first_image,
            last_image=last_image,
            ref_images=(
                ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                ref_image_6, ref_image_7, ref_image_8, ref_image_9,
            ),
            ref_videos=(ref_video_1, ref_video_2, ref_video_3),
            ref_audios=(ref_audio_1, ref_audio_2, ref_audio_3),
            duration=duration,
            width=width,
            height=height,
            result_format=result_format,
            image_frames=image_frames,
            runtime=runtime,
            continuation_media=continuation_media,
            continuation_label="the final frame of the preceding storyboard scene (continuation context)",
            empty_input_error="Enter a prompt or upload an image before enhancing.",
            empty_fallback="(No text supplied; infer only from the images.)",
        )
        unsupported = [label for label, path in media if not openai_compatible.is_image(path)]
        if unsupported:
            raise H3Error(
                "OpenAI-compatible prompt enhancement supports text and images; use "
                "Gemini for active video or audio references ("
                + ", ".join(unsupported)
                + ")."
            )
        content: list[dict[str, Any]] = [{"type": "text", "text": request_text}]
        for label, path in media:
            content.extend(
                (
                    {"type": "text", "text": f"The next image is {label}."},
                    openai_compatible.image_part(path),
                )
            )
        enhanced = strip_code_fence(
            openai_compatible.complete(key, openai_model, system_prompt, content, openai_base_url)
        )
        if not enhanced:
            raise H3Error("The OpenAI-compatible model returned no enhanced prompt.")
        return (
            enhanced,
            f"Enhanced with {openai_model} using {len(media)} image(s).",
        )
    except (H3Error, OSError, ValueError) as exc:
        return str(prompt or ""), f"OpenAI-compatible prompt enhancement failed: {exc}"


def _enhance_h3_prompt_with_basalt(
    prompt: str,
    mode: str,
    first_image: Any,
    last_image: Any,
    ref_image_1: Any,
    ref_image_2: Any,
    ref_image_3: Any,
    ref_image_4: Any,
    ref_image_5: Any,
    ref_image_6: Any,
    ref_image_7: Any,
    ref_image_8: Any,
    ref_image_9: Any,
    ref_video_1: Any,
    ref_video_2: Any,
    ref_video_3: Any,
    ref_audio_1: Any,
    ref_audio_2: Any,
    ref_audio_3: Any,
    duration: float,
    width: int,
    height: int,
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_frames: int = DEFAULT_IMAGE_FRAMES,
    *,
    runtime: RuntimeConfig,
    continuation_media: Path | None = None,
) -> tuple[str, str]:
    """Generate or enhance an H3 prompt through the managed local Basalt server (text, images, video)."""
    try:
        system_prompt, media, request_text = _prepare_h3_hosted_request(
            prompt=prompt,
            mode=mode,
            first_image=first_image,
            last_image=last_image,
            ref_images=(
                ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                ref_image_6, ref_image_7, ref_image_8, ref_image_9,
            ),
            ref_videos=(ref_video_1, ref_video_2, ref_video_3),
            ref_audios=(ref_audio_1, ref_audio_2, ref_audio_3),
            duration=duration,
            width=width,
            height=height,
            result_format=result_format,
            image_frames=image_frames,
            runtime=runtime,
            continuation_media=continuation_media,
            continuation_label="the preceding storyboard scene's video (continuation context)",
            empty_input_error="Enter a prompt or upload media before enhancing.",
            empty_fallback="(No text supplied; infer only from the media.)",
        )
        audio_labels = [label for label, path in media if media_type(path).startswith("audio/")]
        visual_media = [(label, path) for label, path in media if not media_type(path).startswith("audio/")]
        if audio_labels:
            request_text += (
                "\nNote: The following audio references are attached as generation voice/sound slots only "
                "(their audio waveforms are not provided to the writer; preserve their tags verbatim without "
                "claiming to have heard them): " + ", ".join(audio_labels)
            )
        enhanced, model_label = llm_client.complete(
            system_prompt=system_prompt,
            user_text=request_text,
            media=visual_media,
            backend="Local (Basalt)",
            temperature=0.6,
            runtime=runtime,
            action="H3 prompt generation",
        )
        if not enhanced:
            raise H3Error("Local Basalt returned no enhanced prompt.")
        return (
            enhanced,
            f"Enhanced with {model_label} using {len(visual_media)} media file(s).",
        )
    except (H3Error, requests.RequestException, OSError, ValueError) as exc:
        return str(prompt or ""), f"Local Basalt prompt enhancement failed: {exc}"


def _strip_synthetic_continuation_frame_labels(
    result: tuple[str, str], *, original_mode: str, has_last_image: bool
) -> tuple[str, str]:
    """Remove or renumber alignment labels added only because continuation supplied a first frame."""
    enhanced, status = result
    if "failed" in status.lower():
        return result
    if original_mode == "Text to video" and not has_last_image:
        cleaned = re.sub(
            r"^For the target video,\s*at 0\.00 seconds[^\n]*\n+",
            "",
            enhanced,
            count=1,
        ).lstrip()
        return (cleaned or enhanced), status
    if original_mode == "First / last frame" and has_last_image:
        cleaned = re.sub(
            r"^How the reference pictures align with the target video\s*[—-]\s*"
            r"<?Picture 1>?\s*\(from \[?Shot 1\]?\)\s*aligns with the 0\.00-second mark of the target video;\s*"
            r"<?Picture 2>?\s*\(from \[?(Shot \d+)\]?\)\s*aligns with the ([^\n]+)",
            r"How the reference pictures align with the target video — <Picture 1> (from [\1]) aligns with the \2",
            enhanced,
            count=1,
        )
        cleaned = re.sub(r"<?Picture 2>?", "<Picture 1>", cleaned)
        return cleaned, status
    return result


def fl2va_prompt_voice_context(prompt: str, mode: str, *slots: Any):
    """Describe voice labels to writers without exposing audio files or paths."""
    if mode != "First / last frame":
        return "", set(), set()
    references = active_fl2va_voice_references(mode, *slots)
    mentioned = set(re.findall(r"<Audio\s+(\d+)>", prompt, flags=re.IGNORECASE))
    allowed = (
        {str(i) for i in range(1, len(references) + 1)} if references else mentioned
    )
    if mentioned - allowed or any(
        not 1 <= int(i) <= MAX_REFERENCE_AUDIOS for i in mentioned
    ):
        raise H3Error(
            "The prompt names a FL2VA audio tag without a matching voice slot."
        )
    if not allowed:
        return "", set(), set()
    labels = ", ".join(f"<Audio {i}>" for i in sorted(allowed, key=int))
    context = (
        "FL2VA voice-reference context for this rewrite:\n"
        f"Available voice labels: {labels}. "
        "These are voice-timbre references for generation; their audio is not provided "
        "to the prompt writer. Do not claim to have heard them or invent their vocal "
        "qualities or transcript. Preserve every audio tag already in the user's "
        "prompt, its exact speaker assignment, and all dialogue verbatim. "
        "Do not renumber tags or introduce labels outside the available set. "
        "For unused labels, assign a speaker only when the user's intent makes that "
        "association clear. Retain exact first/last-frame anchoring and the "
        "I2VA/FL2VA/L2VA task; audio references do not change it to Ref2VA. "
        "Generate new dialogue in the referenced voice; do not request source "
        "audio playback or reuse. Return only the enhanced prompt."
    )
    return context, allowed, mentioned


def enhance_h3_prompt(
    prompt: str,
    backend: str,
    local_base_model: str,
    local_max_new_tokens: int,
    local_temperature: float,
    local_top_p: float,
    local_greedy: bool,
    local_seed: int,
    gemini_model: str,
    gemini_api_key: str,
    openai_api_key: str,
    mode: str,
    first_image: Any,
    last_image: Any,
    ref_image_1: Any,
    ref_image_2: Any,
    ref_image_3: Any,
    ref_image_4: Any,
    ref_image_5: Any,
    ref_image_6: Any,
    ref_image_7: Any,
    ref_image_8: Any,
    ref_image_9: Any,
    ref_video_1: Any,
    ref_video_2: Any,
    ref_video_3: Any,
    ref_audio_1: Any,
    ref_audio_2: Any,
    ref_audio_3: Any,
    duration: float,
    width: int,
    height: int,
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_frames: int = DEFAULT_IMAGE_FRAMES,
    fl2va_audio_1: Any = None,
    fl2va_audio_2: Any = None,
    fl2va_audio_3: Any = None,
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    *,
    runtime: RuntimeConfig,
    continuation_context: str = "",
    continuation_media: Path | None = None,
) -> tuple[str, str]:
    """Dispatch H3 prompt enhancement to the selected prompt-writer backend."""
    original_prompt = str(prompt or "")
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
            gemini_model = global_cfg.gemini_model
            gemini_api_key = ""
    if normalize_result_format(result_format) == "Image" and (
        backend in {"Gemini", "OpenAI-compatible"} or is_basalt_backend(backend)
    ):
        from .h3_image import enhance_h3_image_prompt

        try:
            media = common.active_prompt_media(
                mode, first_image, last_image,
                (ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                 ref_image_6, ref_image_7, ref_image_8, ref_image_9),
                (ref_video_1, ref_video_2, ref_video_3), (ref_audio_1, ref_audio_2, ref_audio_3),
            )
            if any(not label.startswith("<Picture ") for label, _ in media):
                raise H3Error("H3 Image prompt assistance accepts image references only.")
            return enhance_h3_image_prompt(
                original_prompt, gemini_model, gemini_api_key, [path for _, path in media], width, height,
                backend, openai_api_key, openai_model, openai_base_url, runtime=runtime,
            )
        except (H3Error, OSError, ValueError) as exc:
            return original_prompt, f"Prompt enhancement failed: {exc}"
    try:
        voice_context, allowed_tags, required_tags = fl2va_prompt_voice_context(
            original_prompt, mode, fl2va_audio_1, fl2va_audio_2, fl2va_audio_3
        )
    except H3Error as exc:
        return original_prompt, f"Prompt enhancement failed: {exc}"
    context = "\n\n".join(filter(None, (voice_context, continuation_context)))
    if context:
        prompt = context + "\n\nUser prompt:\n" + original_prompt

    def finish(result):
        if not context:
            return result
        enhanced, status = result
        if enhanced == prompt or "failed" in status.lower():
            return original_prompt, status
        if not voice_context:
            return result
        actual_tags = set(re.findall(r"<Audio\s+(\d+)>", enhanced, flags=re.IGNORECASE))
        if required_tags - actual_tags or actual_tags - allowed_tags:
            return original_prompt, (
                "Prompt enhancement failed: the writer changed the FL2VA audio labels. "
                "Your original prompt was preserved; retry to keep speaker references intact."
            )
        return enhanced, status

    if is_basalt_backend(backend):
        return finish(
            _enhance_h3_prompt_with_basalt(
                prompt,
                mode,
                first_image,
                last_image,
                ref_image_1,
                ref_image_2,
                ref_image_3,
                ref_image_4,
                ref_image_5,
                ref_image_6,
                ref_image_7,
                ref_image_8,
                ref_image_9,
                ref_video_1,
                ref_video_2,
                ref_video_3,
                ref_audio_1,
                ref_audio_2,
                ref_audio_3,
                duration,
                width,
                height,
                result_format,
                image_frames,
                runtime=runtime,
                continuation_media=continuation_media,
            )
        )
    if backend == "Gemini":
        return finish(
            _enhance_h3_prompt_with_gemini(
                prompt,
                gemini_model,
                gemini_api_key,
                mode,
                first_image,
                last_image,
                ref_image_1,
                ref_image_2,
                ref_image_3,
                ref_image_4,
                ref_image_5,
                ref_image_6,
                ref_image_7,
                ref_image_8,
                ref_image_9,
                ref_video_1,
                ref_video_2,
                ref_video_3,
                ref_audio_1,
                ref_audio_2,
                ref_audio_3,
                duration,
                width,
                height,
                result_format,
                image_frames,
                runtime=runtime,
                continuation_media=continuation_media,
                allow_server_key_for_url=using_global,
            )
        )
    if backend == "OpenAI-compatible":
        return finish(
            _enhance_h3_prompt_with_openai(
                prompt,
                openai_api_key,
                mode,
                first_image,
                last_image,
                ref_image_1,
                ref_image_2,
                ref_image_3,
                ref_image_4,
                ref_image_5,
                ref_image_6,
                ref_image_7,
                ref_image_8,
                ref_image_9,
                ref_video_1,
                ref_video_2,
                ref_video_3,
                ref_audio_1,
                ref_audio_2,
                ref_audio_3,
                duration,
                width,
                height,
                result_format,
                image_frames,
                openai_model,
                openai_base_url,
                runtime=runtime,
                continuation_media=continuation_media,
                allow_server_key_for_url=using_global,
            )
        )
    if backend != "Local MiniMax-H3 8B":
        return (
            original_prompt,
            f"Prompt enhancement failed: unsupported backend {backend!r}.",
        )
    try:
        if normalize_result_format(result_format) != "Video":
            raise H3Error("The local 8B writer supports H3 audio-video prompts only.")
        rough_prompt = str(prompt or "").strip()
        if not original_prompt.strip():
            raise H3Error("Enter a text prompt before enhancing locally.")
        numeric_duration = float(duration)
        if not numeric_duration.is_integer():
            raise H3Error(
                "The local 8B writer was trained for whole-second durations; "
                "choose an integer duration from 4 to 15 seconds."
            )
        original_mode = mode
        original_first_image = first_image
        if continuation_context and mode in {"Text to video", "First / last frame"}:
            if continuation_media is not None:
                first_image = continuation_media
                mode = "First / last frame"
            elif first_image is None and last_image is None:
                mode = "Text to video"
        task = local_prompt_task(mode, first_image, last_image)
        resolution = local_prompt_resolution(width, height, task)
        rewritten = rewrite_local_h3_prompt(
            prompt=rough_prompt,
            task=task,
            resolution=resolution,
            duration=int(numeric_duration),
            first_frame=first_image,
            last_frame=last_image,
            base_model=local_base_model,
            max_new_tokens=int(local_max_new_tokens),
            temperature=float(local_temperature),
            top_p=float(local_top_p),
            greedy=bool(local_greedy),
            seed=int(local_seed),
        )
        if continuation_context and continuation_media is not None and original_first_image is None:
            rewritten = _strip_synthetic_continuation_frame_labels(
                rewritten, original_mode=original_mode, has_last_image=last_image is not None,
            )
        return finish(rewritten)
    except (H3Error, OSError, RuntimeError, ValueError) as exc:
        return original_prompt, f"Local prompt enhancement failed: {exc}"
