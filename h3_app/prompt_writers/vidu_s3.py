"""Prompt writers for Vidu S3-Editing (6-section) and Vidu S3-Avatar (7-section timeline)."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from h3_app.catalog import DEFAULT_OPENAI_PROMPT_MODEL
from h3_app.config import RuntimeConfig
from h3_app.llm.client import resolve_target
from h3_app.llm.config import PROVIDER_BASALT, PROVIDER_GEMINI
from h3_app.vidu_s3 import (
    AVATAR_SECTIONS,
    EDITING_SECTIONS,
    RecapState,
    format_continuity_context,
    missing_avatar_sections,
    missing_editing_sections,
    normalize_avatar_duration,
    normalize_prompt_timeline,
    plan_segment_boundaries,
)

from . import common

_FENCE_RE = re.compile(r"^```(?:json|markdown|text)?\s*|\s*```$", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def vidu_s3_editing_context(
    *,
    duration: float | None = None,
    width: int | None = None,
    height: int | None = None,
    reference_count: int = 0,
    time_range: Sequence[float] | None = None,
    segment_index: int | None = None,
    segment_total: int | None = None,
    previous_prompt: str = "",
) -> str:
    lines = [
        f"Edit mode: {'IV2V (reference-image-guided)' if reference_count else 'TV2V (text-only, no <ImageN> labels)'}",
        f"Active reference images for this segment: {reference_count} (max 2)",
        "Required sections, in order: " + ", ".join(EDITING_SECTIONS),
    ]
    if time_range and len(time_range) == 2:
        start, end = float(time_range[0]), float(time_range[1])
        seg_label = (
            f"Segment {segment_index}/{segment_total}"
            if segment_index and segment_total and segment_total > 1
            else "Active segment"
        )
        lines.append(
            f"{seg_label} window: [{start:.2f}s, {end:.2f}s] within the selected clip. "
            "Bind ONLY the active reference images attached to this segment as <Image1>/<Image2>."
        )
    if duration is not None and duration > 0:
        lines.append(f"Selected video duration: {duration:.2f} seconds (24 fps)")
    if width and height:
        lines.append(f"Source video dimensions: {width}x{height}")
    if previous_prompt and previous_prompt.strip():
        snippet = previous_prompt.strip()[:900]
        lines.append(
            "Previous segment prompt (maintain identity/style continuity unless this segment intentionally changes it):\n"
            + snippet
        )
    return "\n".join(lines)


def enhance_vidu_s3_editing_prompt(
    request: str,
    source_clip: Any,
    reference_images: Sequence[Any],
    *,
    duration: float | None = None,
    width: int | None = None,
    height: int | None = None,
    time_range: Sequence[float] | None = None,
    segment_index: int | None = None,
    segment_total: int | None = None,
    previous_prompt: str = "",
    model: str,
    temporary_api_key: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    runtime: RuntimeConfig,
) -> tuple[str, str]:
    """Generate a Vidu S3-Editing six-section English prompt from request + video + 0–2 references."""
    target_provider = resolve_target(backend=backend).provider
    reads_video = target_provider in {PROVIDER_GEMINI, PROVIDER_BASALT}
    refs = [path for path in reference_images if path][:2]
    media: list[tuple[str, Any]] = []
    if reads_video and source_clip:
        media.append(("<Video1>, the reference source video", source_clip))
    for idx, path in enumerate(refs, 1):
        media.append((f"<Image{idx}>, editing reference image {idx}", path))

    prompt, status = common.write_prompt(
        prompt=request,
        model=model,
        temporary_api_key=temporary_api_key,
        target="Vidu S3 Editing",
        system_path=runtime.prompt_systems["Vidu S3 Editing"],
        backend=backend,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        openai_base_url=openai_base_url,
        media_values=media,
        context=vidu_s3_editing_context(
            duration=duration,
            width=width,
            height=height,
            reference_count=len(refs),
            time_range=time_range,
            segment_index=segment_index,
            segment_total=segment_total,
            previous_prompt=previous_prompt,
        ),
    )
    prompt = _strip_fences(prompt)
    if "failed" in status.lower():
        return prompt, status
    if not reads_video and source_clip:
        status += " This service can't read video, so it only saw your instructions and reference images."
    missing = missing_editing_sections(prompt)
    if missing:
        status += " Check this prompt: missing " + ", ".join(missing) + "."
    return prompt, status


def enhance_vidu_s3_editing_timeline(
    segments: Sequence[Mapping[str, Any]],
    source_clip: Any,
    *,
    duration: float | None = None,
    width: int | None = None,
    height: int | None = None,
    model: str,
    temporary_api_key: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    runtime: RuntimeConfig,
) -> tuple[list[dict[str, Any]], str]:
    """Generate per-segment 6-section Vidu S3-Editing prompts with each segment's own 0–2 references."""
    if not segments:
        return [], "Add at least one edit segment first."
    results: list[dict[str, Any]] = []
    warnings: list[str] = []
    prev_prompt = ""
    total = len(segments)
    for idx, seg in enumerate(segments, 1):
        tr = seg.get("time_range") or [seg.get("start", 0.0), seg.get("end", duration or 0.0)]
        req_text = str(seg.get("request") or seg.get("prompt") or "").strip()
        refs = [p for p in (seg.get("references") or ()) if p][:2]
        prompt, status = enhance_vidu_s3_editing_prompt(
            req_text,
            source_clip,
            refs,
            duration=duration,
            width=width,
            height=height,
            time_range=tr,
            segment_index=idx,
            segment_total=total,
            previous_prompt=prev_prompt,
            model=model,
            temporary_api_key=temporary_api_key,
            backend=backend,
            openai_api_key=openai_api_key,
            openai_model=openai_model,
            openai_base_url=openai_base_url,
            runtime=runtime,
        )
        if "failed" in status.lower():
            return results, f"Segment {idx}/{total} failed: {status}"
        if "missing " in status.lower():
            warnings.append(f"Seg {idx}: {status}")
        prev_prompt = prompt
        results.append({
            "time_range": [float(tr[0]), float(tr[1])],
            "prompt": prompt,
            "references": list(refs),
            "status": status,
        })
    summary = f"Wrote 6-section prompts for {len(results)} timed segment(s)."
    if warnings:
        summary += " " + " ".join(warnings)
    return results, summary


def vidu_s3_avatar_context(
    *,
    duration: float,
    reference_timeline: Sequence[Mapping[str, Any]] = (),
    source_kind: str = "upload",
    continuity: RecapState | None = None,
) -> str:
    duration = normalize_avatar_duration(duration)
    ref_times = [float(ev.get("start", 0.0)) for ev in reference_timeline if ev.get("images")]
    planned = plan_segment_boundaries(duration, reference_times=ref_times)
    lines = [
        f"Total duration: {duration:.1f} seconds (24 fps).",
        "Suggested segment boundaries (seconds): " + ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in planned),
        "Required sections per segment: " + ", ".join(AVATAR_SECTIONS),
    ]
    if source_kind == "podcast":
        lines.append(
            "Audio source is a podcast track: during pauses/silent turns, describe attentive listening "
            "with relaxed closed lips, subtle nods, and natural breathing."
        )
    elif source_kind == "song":
        lines.append(
            "Audio source is a singing track: describe expressive musical performance, rhythm-matched "
            "head/shoulder phrasing, and natural singing mouth articulation without writing lyrics."
        )
    elif source_kind == "soundstage":
        lines.append(
            "Audio source is a Soundstage voice performance: match emotional shifts and dramatic pacing "
            "with natural gestures and expressive framing."
        )
    if reference_timeline:
        lines.append("Scheduled reference image changes (global timestamps):")
        for ev in reference_timeline:
            start = float(ev.get("start", 0.0))
            imgs = ev.get("images") or []
            if imgs:
                labels = ", ".join(f"<Image{i}>" for i in range(1, len(imgs) + 1))
                lines.append(f"- At {start:.1f}s: activate {labels} ({len(imgs)} image(s))")
            else:
                lines.append(f"- At {start:.1f}s: clear active reference images")
    if continuity is not None:
        block = format_continuity_context(continuity)
        if block:
            lines.append("Carry-over visual baseline:\n" + block)
    return "\n".join(lines)


def enhance_vidu_s3_avatar_prompt(
    brief: str,
    portrait: Any,
    *,
    duration: float,
    reference_timeline: Sequence[Mapping[str, Any]] = (),
    source_kind: str = "upload",
    continuity: RecapState | None = None,
    model: str,
    temporary_api_key: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    runtime: RuntimeConfig,
) -> tuple[list[dict[str, Any]], str]:
    """Generate a structured Vidu S3-Avatar JSON timeline from brief + portrait + reference timeline."""
    duration = normalize_avatar_duration(duration)
    media: list[tuple[str, Any]] = []
    if portrait:
        media.append(("Initial Avatar portrait (define in Static Description, never as <Image1>)", portrait))
    seen_refs: list[str] = []
    for ev in reference_timeline:
        for img in ev.get("images") or ():
            if img and img not in seen_refs:
                seen_refs.append(str(img))
    for idx, path in enumerate(seen_refs[:6], 1):
        media.append((f"Scheduled reference image #{idx} (bound per segment as <ImageN>)", path))

    raw, status = common.write_prompt(
        prompt=brief or "Natural talking-avatar performance matching the audio pacing and expression.",
        model=model,
        temporary_api_key=temporary_api_key,
        target="Vidu S3 Avatar",
        system_path=runtime.prompt_systems["Vidu S3 Avatar"],
        backend=backend,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        openai_base_url=openai_base_url,
        media_values=media,
        context=vidu_s3_avatar_context(
            duration=duration,
            reference_timeline=reference_timeline,
            source_kind=source_kind,
            continuity=continuity,
        ),
    )
    cleaned = _strip_fences(raw)
    if "failed" in status.lower():
        return [], status

    # Extract JSON array even if the LLM wrapped it with stray text.
    candidate = cleaned
    if not candidate.startswith("["):
        start_idx = candidate.find("[")
        end_idx = candidate.rfind("]")
        if start_idx >= 0 and end_idx > start_idx:
            candidate = candidate[start_idx:end_idx + 1]

    try:
        segments = normalize_prompt_timeline(candidate, duration)
    except ValueError:
        # Graceful fallback: wrap plain text as a single segment so the user never loses the LLM output.
        segments = [{"time_range": [0.0, duration], "prompt": cleaned}]
        status += " Returned as a single segment (could not parse multi-segment JSON)."

    incomplete = [
        idx + 1 for idx, seg in enumerate(segments) if missing_avatar_sections(seg["prompt"])
    ]
    if incomplete:
        status += f" Check segment(s) {', '.join(map(str, incomplete))} for missing seven-section headers."
    return segments, status
