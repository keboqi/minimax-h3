"""Nano Banana and MAI-Image generation through hosted APIs."""

import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from pathlib import Path
from queue import Empty, SimpleQueue
import uuid

from PIL import Image, ImageOps
import requests

from h3_app.errors import H3Error
from h3_app.hosted_image import (
    DEFAULT_ASPECT_RATIO, DEFAULT_NANO_BANANA_BACKGROUND, DEFAULT_NANO_BANANA_GROUNDING,
    DEFAULT_NANO_BANANA_TASK, DEFAULT_NANO_BANANA_THINKING, GEMINI_FLASH_LITE, GEMINI_NANO_BANANA_3,
    HOSTED_IMAGE_PROVIDERS, MAI_IMAGE, NANO_BANANA, hosted_image_dimensions, is_nano_banana_3,
    validate_hosted_image_settings,
)
from h3_app.jobs import JobCancelled, check_cancelled, record_failure
from h3_app.llm import gemini
from h3_app.provenance import write_snapshot

from .gpt_image import (
    GptImageRateLimiter, _encode_reference_file, _extract_image_bytes, _rate_limit_delay, _save_png,
)
from .results import GenerationUpdate

RATE_LIMITERS = {engine: GptImageRateLimiter(limit=provider.requests_per_minute)
                 for engine, provider in HOSTED_IMAGE_PROVIDERS.items()}


def _save_svg(raw_bytes: bytes, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.tmp.svg")
    try:
        temporary.write_bytes(raw_bytes)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_hard_mask(references) -> None:
    if len(references) < 2:
        raise H3Error("Hard mask edit requires Image 1 as the base image and Image 2 as a matching-size PNG mask.")
    try:
        with Image.open(references[0]) as base:
            base_size = ImageOps.exif_transpose(base).size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise H3Error("Could not read Image 1 (base image) for hard mask editing.") from exc
    try:
        with Image.open(references[1]) as mask:
            if (mask.format or "").upper() != "PNG":
                raise H3Error("Hard mask edit requires Image 2 to be a lossless PNG mask.")
            mask_size = mask.size
            if mask_size != base_size:
                raise H3Error(
                    f"Hard mask edit requires Image 2 ({mask_size[0]}×{mask_size[1]}) to match "
                    f"Image 1's dimensions ({base_size[0]}×{base_size[1]})."
                )
            _, brightest = mask.convert("L").getextrema()
            if brightest <= 127:
                raise H3Error("Hard mask edit requires at least one white pixel (> 127) in Image 2 to mark the editable region.")
    except H3Error:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise H3Error("Could not read Image 2 (PNG mask) for hard mask editing.") from exc


def _gemini_image(
    endpoint, model, prompt, resolution, references,
    *, aspect_ratio=DEFAULT_ASPECT_RATIO,
    task=DEFAULT_NANO_BANANA_TASK,
    background=DEFAULT_NANO_BANANA_BACKGROUND,
    thinking_level=DEFAULT_NANO_BANANA_THINKING,
    grounding=DEFAULT_NANO_BANANA_GROUNDING,
):
    nb3 = model == GEMINI_NANO_BANANA_3
    active_task = task if nb3 else DEFAULT_NANO_BANANA_TASK
    if active_task == "upscale":
        parts = [{"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}}
                 for _, data, mime in references]
    elif active_task == "hard_mask":
        parts = []
        for idx, (_, data, mime) in enumerate(references):
            part = {"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}}
            if idx == 0:
                part["imageMetadata"] = {"referenceType": "BASE_IMAGE"}
            elif idx == 1:
                part["imageMetadata"] = {"referenceType": "MASK"}
            parts.append(part)
        parts.append({"text": prompt})
    else:
        parts = [{"text": prompt}]
        parts.extend({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}}
                     for _, data, mime in references)

    if active_task == "upscale":
        image_config = {"task": "UPSCALE", "imageSize": resolution}
    else:
        image_config = {"aspectRatio": aspect_ratio}
        if model != GEMINI_FLASH_LITE:
            image_config["imageSize"] = resolution
        if nb3:
            if active_task == "svg_layering":
                image_config["task"] = "SVG_LAYERING"
            if background in ("transparent", "opaque"):
                image_config["background"] = background.upper()

    needs_text_modality = nb3 and (
        active_task in ("svg_layering", "hard_mask")
        or (active_task != "upscale" and grounding != "off")
    )
    generation_config = {
        "responseModalities": ["TEXT", "IMAGE"] if needs_text_modality else ["IMAGE"],
        "imageConfig": image_config,
    }
    if nb3 and active_task != "upscale":
        generation_config["thinkingConfig"] = {"thinkingLevel": str(thinking_level).upper()}

    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation_config}
    if nb3 and active_task not in ("upscale", "svg_layering") and grounding != "off":
        search_types = {"webSearch": {}}
        if grounding == "web_image":
            search_types["imageSearch"] = {}
        body["tools"] = [{"googleSearch": {"searchTypes": search_types}}]

    response = requests.post(
        f"{endpoint.url}/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": endpoint.api_key},
        json=body,
        timeout=600,
    )
    if response.status_code == 429:
        response.raise_for_status()
    if not response.ok:
        raise gemini.error(response, "image generation")
    payload = response.json()
    outputs = []
    for candidate in payload.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            if part.get("thought"):
                continue
            image = part.get("inlineData") or part.get("inline_data") or {}
            if image.get("data"):
                mime = str(image.get("mimeType") or image.get("mime_type") or "image/png")
                outputs.append((base64.b64decode(image["data"]), mime))
    if not outputs:
        raise H3Error(f"Gemini returned no image ({gemini.empty_reply_reason(payload)}).")
    if len(outputs) == 1 and "svg" not in outputs[0][1].lower():
        return outputs[0][0]
    return outputs


def _foundry_error(response):
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        detail = error.get("message") if isinstance(error, dict) else (error or payload.get("message") or payload.get("detail"))
        if isinstance(detail, str) and detail.strip():
            return H3Error(f"MAI-Image failed (HTTP {response.status_code}): {detail.strip()}")
    return H3Error(f"MAI-Image request failed (HTTP {response.status_code}).")


def _mai_image(endpoint, model, prompt, resolution, references, *, aspect_ratio=DEFAULT_ASPECT_RATIO):
    from openai import OpenAI

    width, height = hosted_image_dimensions(MAI_IMAGE, resolution, aspect_ratio)
    if endpoint.url.lower().endswith("/mai/v1"):
        # Foundry exposes its MAI-specific endpoint at this path.
        operation = "edits" if references else "generations"
        fields = {"model": model, "prompt": prompt}
        if references:
            # Foundry exposes explicit dimensions on generations. Edits take framing in the prompt.
            fields["prompt"] = f"{prompt}\n\nFrame the result at {aspect_ratio} ({width}×{height})."
            request = {"data": fields, "files": [("image", image) for image in references]}
        else:
            request = {"json": {**fields, "width": width, "height": height}}
        response = requests.post(f"{endpoint.url}/images/{operation}",
                                 headers={"api-key": endpoint.api_key}, timeout=600, **request)
        if response.status_code == 429:
            response.raise_for_status()
        if not response.ok:
            raise _foundry_error(response)
        items = response.json().get("data") or []
        if not items or not items[0].get("b64_json"):
            raise H3Error("MAI-Image returned no image.")
        return base64.b64decode(items[0]["b64_json"])
    with OpenAI(base_url=endpoint.url, api_key=endpoint.api_key, timeout=600, max_retries=0) as client:
        fields = {"model": model, "prompt": prompt, "size": f"{width}x{height}", "n": 1}
        if references:
            image = references[0] if len(references) == 1 else references
            response = client.images.edit(image=image, **fields)
        else:
            response = client.images.generate(**fields)
    return _extract_image_bytes(response, label="MAI-Image")


def generate_hosted_image(
    engine, model, resolution, batch_count, prompt, references, runtime,
    *, aspect_ratio=DEFAULT_ASPECT_RATIO,
    task=DEFAULT_NANO_BANANA_TASK,
    background=DEFAULT_NANO_BANANA_BACKGROUND,
    thinking_level=DEFAULT_NANO_BANANA_THINKING,
    grounding=DEFAULT_NANO_BANANA_GROUNDING,
):
    endpoint = validate_hosted_image_settings(
        engine, model, resolution, batch_count,
        aspect_ratio=aspect_ratio, task=task, background=background,
        thinking_level=thinking_level, grounding=grounding,
    )
    provider = HOSTED_IMAGE_PROVIDERS[engine]
    nb3 = is_nano_banana_3(engine, model)
    active_task = task if nb3 else DEFAULT_NANO_BANANA_TASK
    prompt = "" if active_task == "upscale" else str(prompt or "").strip()
    if active_task == "upscale":
        if not references:
            raise H3Error("Direct upscale requires 1 to 14 reference images.")
    elif not prompt:
        raise H3Error("Write an image prompt or edit instruction.")
    if len(references) > provider.max_references:
        raise H3Error(f"{provider.label} supports up to {provider.max_references} reference images per edit.")
    if active_task == "hard_mask":
        _validate_hard_mask(references)
    limiter = RATE_LIMITERS[engine]
    generate = _gemini_image if engine == NANO_BANANA else _mai_image
    job_id = uuid.uuid4().hex
    notices = SimpleQueue()
    count = int(batch_count)

    if active_task == "upscale":
        yield GenerationUpdate(None, f"{model} · Upscaling {len(references)} image(s) to {resolution}…")
    else:
        yield GenerationUpdate(None, f"{model} · Preparing {count} image request(s) at {resolution} · {aspect_ratio}…")
    encoded = [_encode_reference_file(path) for path in references]

    def run_one(index):
        for attempt in range(3):
            # Use a single quota key per provider across all models and concurrent jobs.
            limiter.acquire(endpoint.url, engine, api_key=endpoint.api_key,
                            on_wait=lambda delay: notices.put(f"{provider.label} · Waiting {delay:.0f}s for quota"))
            check_cancelled()
            try:
                if nb3:
                    raw = generate(
                        endpoint, model, prompt, resolution, encoded,
                        aspect_ratio=aspect_ratio, task=active_task, background=background,
                        thinking_level=thinking_level, grounding=grounding,
                    )
                else:
                    raw = generate(endpoint, model, prompt, resolution, encoded, aspect_ratio=aspect_ratio)
                break
            except Exception as exc:
                delay = _rate_limit_delay(exc)
                if delay is None:
                    raise
                limiter.defer(endpoint.url, engine, delay, api_key=endpoint.api_key)
                if attempt == 2:
                    response = getattr(exc, "response", None)
                    if isinstance(exc, requests.HTTPError) and response is not None:
                        raise (gemini.error(response, "image generation")
                               if engine == NANO_BANANA else _foundry_error(response)) from exc
                    raise
        check_cancelled()
        items = [(raw, "image/png")] if isinstance(raw, (bytes, bytearray)) else list(raw)
        rasters = [item for item in items if "svg" not in item[1].lower()]
        svgs = [item for item in items if "svg" in item[1].lower()]
        ordered = [*rasters, *svgs]
        base_settings = {
            "model": model, "resolution": resolution,
            "batch_count": count, "variant_index": index, "reference_count": len(references),
        }
        if active_task != "upscale":
            base_settings["aspect_ratio"] = aspect_ratio
        if nb3:
            base_settings["task"] = active_task
            if active_task != "upscale":
                base_settings["background"] = background
                base_settings["thinking_level"] = thinking_level
            if active_task not in ("upscale", "svg_layering"):
                base_settings["grounding"] = grounding

        saved: list[str] = []
        stem = f"{engine}_{job_id}_{index + 1:05d}"
        for part_index, (data, mime) in enumerate(ordered):
            is_svg = "svg" in mime.lower()
            same_kind = svgs if is_svg else rasters
            suffix_part = f"_part{part_index + 1:02d}" if len(same_kind) > 1 else ""
            if is_svg:
                target = runtime.output_dir / f"{stem}{suffix_part}.svg"
                _save_svg(data, target)
                write_snapshot(target, {"job_id": job_id, "family": provider.label, "settings": {
                    **base_settings, "format": "svg", "part_index": part_index,
                }})
            else:
                target = runtime.output_dir / f"{stem}{suffix_part}.png"
                width, height = _save_png(data, target)
                part_meta = {"part_index": part_index} if len(ordered) > 1 else {}
                write_snapshot(target, {"job_id": job_id, "family": provider.label, "settings": {
                    **base_settings, "width": width, "height": height, **part_meta,
                }})
            saved.append(str(target))
        return saved

    def flatten(mapping):
        return [path for key in sorted(mapping) for path in mapping[key]]

    executor = ThreadPoolExecutor(max_workers=count, thread_name_prefix=engine)
    outputs = {}
    errors = []
    try:
        pending = {executor.submit(copy_context().run, run_one, index): index for index in range(count)}
        while pending:
            check_cancelled()
            done, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            try:
                while True:
                    yield GenerationUpdate(None, notices.get_nowait())
            except Empty:
                pass
            for future in done:
                index = pending.pop(future)
                try:
                    outputs[index] = future.result()
                except JobCancelled:
                    raise
                except Exception as exc:
                    errors.append(exc)
                    yield GenerationUpdate(flatten(outputs) or None,
                                           f"{count - len(pending)}/{count} · {model} failed: {exc}")
                else:
                    yield GenerationUpdate(flatten(outputs),
                                           f"{model} · Completed {len(outputs)}/{count} requests")
    except JobCancelled as exc:
        record_failure(exc)
        raise
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    paths = flatten(outputs)
    if errors:
        record_failure(errors[0])
        yield GenerationUpdate(paths, f"Error: {model} · {errors[0]}")
    else:
        yield GenerationUpdate(paths, f"{model} · Generated {len(paths)} output(s) at {resolution}")
