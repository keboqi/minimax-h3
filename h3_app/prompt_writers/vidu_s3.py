"""Prompt writers for Vidu S3-Editing (6-section) and Vidu S3-Avatar (7-section timeline).

Supports three explicit authoring modes (`generate`, `rewrite`, `refine`) across both
full timelines and targeted segment/beat selections, with RecapState left-boundary
continuity, right-neighbor transition previews, explicit per-segment `<ImageN>` slot
manifests, and strict post-validation.
"""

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
    active_references_at,
    extract_recap_from_segment,
    format_continuity_context,
    normalize_avatar_duration,
    normalize_prompt_timeline,
    plan_segment_boundaries,
    summarize_segment_preview,
    validate_avatar_segment,
    validate_editing_prompt,
)

from . import common

_FENCE_RE = re.compile(r"^```(?:json|markdown|text)?\s*|\s*```$", re.IGNORECASE)
VALID_MODES = frozenset({"generate", "rewrite", "refine"})


def _strip_fences(text: str) -> str:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def resolve_prompt_mode(
    mode: str | None,
    *,
    has_existing: bool,
    has_feedback: bool = False,
) -> str:
    """Resolve `generate | rewrite | refine` (inferring cleanly when `mode` is omitted or `auto`)."""
    raw = str(mode or "auto").strip().lower()
    if raw in VALID_MODES:
        if raw == "refine" and not has_existing:
            return "generate"
        return raw
    if has_existing and has_feedback:
        return "refine"
    if has_existing:
        return "rewrite"
    return "generate"


def _describe_ref_slot_changes(
    current_refs: Sequence[str],
    previous_refs: Sequence[str] = (),
) -> list[str]:
    """Produce explicit per-slot `<ImageN>` status lines so the VLM never hallucinates stale tags."""
    cur = [str(r).strip() for r in current_refs if str(r or "").strip()]
    prev = [str(r).strip() for r in previous_refs if str(r or "").strip()]
    if not cur:
        if prev:
            return ["Active references for this segment: NONE (earlier segment references are cleared; do NOT mention <Image1> or <Image2>)."]
        return ["Active references for this segment: NONE (TV2V; do NOT mention <Image1> or <Image2>)."]
    lines = [f"Active reference slots for this segment ({len(cur)}):"]
    for idx, ref in enumerate(cur, 1):
        if idx <= len(prev):
            status = "carried_over (same image)" if prev[idx - 1] == ref else "replaced (new image in this slot)"
        else:
            status = "newly_attached"
        lines.append(f"- <Image{idx}>: {status}")
    return lines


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
    current_prompt: str = "",
    next_prompt: str = "",
    previous_references: Sequence[str] = (),
    current_references: Sequence[str] = (),
    mode: str = "auto",
    feedback: str = "",
    partial_regen: bool = False,
) -> str:
    resolved_mode = resolve_prompt_mode(
        mode,
        has_existing=bool(str(current_prompt or "").strip()),
        has_feedback=bool(str(feedback or "").strip()),
    )
    ref_list = [str(r) for r in current_references if r]
    effective_ref_count = len(ref_list) if ref_list else int(reference_count or 0)
    lines = [
        f"Task mode: {resolved_mode.upper()}",
        f"Edit mode: {'IV2V (reference-image-guided)' if effective_ref_count else 'TV2V (text-only, no <ImageN> labels)'}",
        f"Active reference images for this segment: {effective_ref_count} (max 2)",
        "Required sections, in order: " + ", ".join(EDITING_SECTIONS),
    ]
    if ref_list or previous_references:
        lines.extend(_describe_ref_slot_changes(ref_list, previous_references))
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
    if partial_regen:
        lines.append(
            "Partial-regen continuity lock: ENABLED. Only this segment will be re-rendered in place inside a cached "
            "clip; strictly match global visual style, lighting, framing, and unedited identities with neighboring segments."
        )
    if previous_prompt and previous_prompt.strip():
        recap = extract_recap_from_segment(previous_prompt)
        recap_block = format_continuity_context(recap)
        if recap_block:
            lines.append("Previous segment continuity (preserve persistent identity/style unless intentionally changed):\n" + recap_block)
        else:
            lines.append("Previous segment continuity:\n" + previous_prompt.strip()[:700])
    if next_prompt and next_prompt.strip():
        preview = summarize_segment_preview(next_prompt)
        if preview:
            lines.append(
                "Next segment preview (ensure this segment exits smoothly into the following segment without jarring style or wardrobe jumps):\n"
                + preview
            )
    if current_prompt and current_prompt.strip() and resolved_mode in {"refine", "rewrite"}:
        header = (
            "Existing segment prompt (SOURCE OF TRUTH — apply ONLY the minimal surgical edits requested; keep untouched sections verbatim):"
            if resolved_mode == "refine"
            else "Existing segment prompt (for reference while rewriting with the new creative direction):"
        )
        lines.append(header + "\n" + current_prompt.strip()[:3000])
    if feedback and feedback.strip():
        lines.append("Refinement instruction:\n" + feedback.strip())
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
    current_prompt: str = "",
    next_prompt: str = "",
    previous_references: Sequence[str] = (),
    mode: str = "auto",
    feedback: str = "",
    partial_regen: bool = False,
    model: str,
    temporary_api_key: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    runtime: RuntimeConfig,
) -> tuple[str, str]:
    """Generate, rewrite, or refine a Vidu S3-Editing six-section English prompt."""
    target_provider = resolve_target(backend=backend).provider
    reads_video = target_provider in {PROVIDER_GEMINI, PROVIDER_BASALT}
    refs = [path for path in reference_images if path][:2]
    media: list[tuple[str, Any]] = []
    if reads_video and source_clip:
        media.append(("<Video1>, the reference source video", source_clip))
    for idx, path in enumerate(refs, 1):
        media.append((f"<Image{idx}>, editing reference image {idx} (active in this segment)", path))

    resolved_mode = resolve_prompt_mode(
        mode,
        has_existing=bool(str(current_prompt or "").strip()),
        has_feedback=bool(str(feedback or "").strip()),
    )
    user_text = str(request or "").strip()
    if resolved_mode == "refine" and feedback.strip():
        user_text = (
            f"Refine the existing six-section prompt with this change: {feedback.strip()}"
            + (f"\nOriginal edit brief: {user_text}" if user_text else "")
        )
    elif not user_text:
        user_text = (
            "Apply the visual edit from the attached references cleanly."
            if refs
            else "Apply the requested visual edit smoothly while preserving subject identity and motion."
        )

    prompt, status = common.write_prompt(
        prompt=user_text,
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
            current_prompt=current_prompt,
            next_prompt=next_prompt,
            previous_references=previous_references,
            current_references=[str(p) for p in refs],
            mode=resolved_mode,
            feedback=feedback,
            partial_regen=partial_regen,
        ),
    )
    prompt = _strip_fences(prompt)
    if "failed" in status.lower():
        return prompt, status
    if not reads_video and source_clip:
        status += " This service can't read video, so it only saw your instructions and reference images."
    issues = validate_editing_prompt(prompt, reference_count=len(refs))
    if issues:
        status += " Check this prompt: " + "; ".join(issues) + "."
    return prompt, status


def enhance_vidu_s3_editing_timeline(
    segments: Sequence[Mapping[str, Any]],
    source_clip: Any,
    *,
    duration: float | None = None,
    width: int | None = None,
    height: int | None = None,
    target_indices: Sequence[int] | None = None,
    mode: str = "auto",
    feedback: str = "",
    partial_regen: bool = False,
    model: str,
    temporary_api_key: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    runtime: RuntimeConfig,
) -> tuple[list[dict[str, Any]], str]:
    """Generate, rewrite, or refine all or selected Vidu S3-Editing timed segments."""
    if not segments:
        return [], "Add at least one edit segment first."
    total = len(segments)
    if target_indices is not None:
        selected = {int(i) for i in target_indices if 0 <= int(i) < total}
        if not selected:
            return [], "Select at least one valid edit segment."
    else:
        selected = set(range(total))

    results: list[dict[str, Any]] = []
    warnings: list[str] = []
    updated_count = 0
    for idx, seg in enumerate(segments):
        tr = seg.get("time_range") or [seg.get("start", 0.0), seg.get("end", duration or 0.0)]
        tr_clean = [float(tr[0]), float(tr[1])]
        refs = [p for p in (seg.get("references") or ()) if p][:2]
        existing_prompt = str(seg.get("prompt") or "").strip()
        req_text = str(seg.get("request") or "").strip()

        if idx not in selected:
            results.append({
                "time_range": tr_clean,
                "request": req_text,
                "prompt": existing_prompt,
                "references": list(refs),
                "status": "kept",
            })
            continue

        prev_prompt = results[idx - 1]["prompt"] if idx > 0 else ""
        prev_refs = results[idx - 1]["references"] if idx > 0 else ()
        next_prompt = str(segments[idx + 1].get("prompt") or "") if idx + 1 < total else ""
        seg_feedback = str(seg.get("feedback") or feedback or "").strip()
        seg_mode = resolve_prompt_mode(
            seg.get("mode") or mode,
            has_existing=bool(existing_prompt),
            has_feedback=bool(seg_feedback),
        )
        prompt, status = enhance_vidu_s3_editing_prompt(
            req_text or existing_prompt,
            source_clip,
            refs,
            duration=duration,
            width=width,
            height=height,
            time_range=tr_clean,
            segment_index=idx + 1,
            segment_total=total,
            previous_prompt=prev_prompt,
            current_prompt=existing_prompt,
            next_prompt=next_prompt,
            previous_references=prev_refs,
            mode=seg_mode,
            feedback=seg_feedback,
            partial_regen=partial_regen or (target_indices is not None and len(selected) < total),
            model=model,
            temporary_api_key=temporary_api_key,
            backend=backend,
            openai_api_key=openai_api_key,
            openai_model=openai_model,
            openai_base_url=openai_base_url,
            runtime=runtime,
        )
        if "failed" in status.lower():
            return results, f"Segment {idx + 1}/{total} failed: {status}"
        if "check this prompt:" in status.lower():
            warnings.append(f"Seg {idx + 1}: {status}")
        updated_count += 1
        results.append({
            "time_range": tr_clean,
            "request": req_text,
            "prompt": prompt,
            "references": list(refs),
            "status": status,
        })

    verb = "Refined" if mode == "refine" else "Wrote"
    scope = f"{total}" if updated_count == total else f"{updated_count} of {total}"
    summary = f"{verb} 6-section prompts for {scope} timed segment(s)."
    if warnings:
        summary += " " + " ".join(warnings)
    return results, summary


def _coerce_avatar_base_timeline(
    existing_timeline: Sequence[Mapping[str, Any]] | None,
    duration: float,
    reference_timeline: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Return a chronological list of beat dicts (allowing empty prompts during planning/refinement)."""
    if existing_timeline:
        out: list[dict[str, Any]] = []
        for seg in existing_timeline:
            if not isinstance(seg, Mapping):
                continue
            tr = seg.get("time_range")
            if isinstance(tr, (list, tuple)) and len(tr) == 2:
                start, end = float(tr[0]), float(tr[1])
            else:
                start, end = float(seg.get("start", 0.0)), float(seg.get("end", duration))
            out.append({
                "time_range": [round(start, 3), round(end, 3)],
                "prompt": str(seg.get("prompt") or "").strip(),
            })
        if out:
            return out
    ref_times = [float(ev.get("start", 0.0)) for ev in reference_timeline if ev.get("images")]
    return [
        {"time_range": [a, b], "prompt": ""}
        for a, b in plan_segment_boundaries(duration, reference_times=ref_times)
    ]


def vidu_s3_avatar_context(
    *,
    duration: float,
    reference_timeline: Sequence[Mapping[str, Any]] = (),
    source_kind: str = "upload",
    continuity: RecapState | None = None,
    mode: str = "auto",
    existing_timeline: Sequence[Mapping[str, Any]] | None = None,
    target_indices: Sequence[int] | None = None,
    next_preview: str = "",
    feedback: str = "",
    partial_regen: bool = False,
) -> str:
    duration = normalize_avatar_duration(duration)
    base_timeline = _coerce_avatar_base_timeline(existing_timeline, duration, reference_timeline)
    targeted = sorted({int(i) for i in target_indices if 0 <= int(i) < len(base_timeline)}) if target_indices is not None else []
    has_existing = any(
        bool(base_timeline[i].get("prompt"))
        for i in (targeted if targeted else range(len(base_timeline)))
    )
    resolved_mode = resolve_prompt_mode(
        mode,
        has_existing=has_existing,
        has_feedback=bool(str(feedback or "").strip()),
    )

    lines = [
        f"Task mode: {resolved_mode.upper()}",
        f"Total duration: {duration:.1f} seconds (24 fps).",
        "Required sections per segment: " + ", ".join(AVATAR_SECTIONS),
    ]
    if targeted:
        lines.append(
            f"Target segments ONLY (output a JSON array with EXACTLY {len(targeted)} item(s) in this order, "
            "keeping each locked time_range unchanged):"
        )
        for idx in targeted:
            seg = base_timeline[idx]
            a, b = float(seg["time_range"][0]), float(seg["time_range"][1])
            active_refs = active_references_at(reference_timeline, a)
            ref_labels = ", ".join(f"<Image{k}>" for k in range(1, len(active_refs) + 1)) if active_refs else "None"
            lines.append(
                f"- Beat {idx + 1} [{a:.1f}s, {b:.1f}s] (length {b - a:.1f}s -> open Dynamic Description with "
                f"'At 0.0-{b - a:.1f} seconds, '): Active References = {ref_labels}"
            )
    else:
        ref_times = [float(ev.get("start", 0.0)) for ev in reference_timeline if ev.get("images")]
        planned = (
            [(float(s["time_range"][0]), float(s["time_range"][1])) for s in base_timeline]
            if (existing_timeline and resolved_mode == "refine")
            else plan_segment_boundaries(duration, reference_times=ref_times)
        )
        lines.append("Suggested segment boundaries (seconds): " + ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in planned))
        for idx, (a, b) in enumerate(planned, 1):
            active_refs = active_references_at(reference_timeline, a)
            if active_refs:
                labels = ", ".join(f"<Image{k}>" for k in range(1, len(active_refs) + 1))
                lines.append(f"- Beat {idx} [{a:.1f}s, {b:.1f}s]: Active References = {labels}")
            elif reference_timeline:
                lines.append(f"- Beat {idx} [{a:.1f}s, {b:.1f}s]: Active References = None")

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
                lines.append(f"- At {start:.1f}s: clear active reference images (write None in Multimodal Input Description & Retention Analysis)")

    if partial_regen:
        lines.append(
            "Partial-regen KV continuity lock: ENABLED. Earlier beats are frozen in cached KV state; strictly carry "
            "forward persistent identity, wardrobe, props, environment, and framing from the Carry-over visual baseline "
            "and smoothly release the prior ending posture at 0.0s."
        )
    if continuity is not None:
        block = format_continuity_context(continuity)
        if block:
            lines.append("Carry-over visual baseline:\n" + block)
    if next_preview and next_preview.strip():
        lines.append(
            "Next segment preview (bridge the exit of the last target beat smoothly into this following beat):\n"
            + next_preview.strip()
        )
    if resolved_mode in {"refine", "rewrite"} and has_existing:
        show_indices = targeted if targeted else list(range(len(base_timeline)))
        header = (
            "Existing prompt(s) (SOURCE OF TRUTH — apply ONLY the minimal surgical changes requested; keep untouched sections intact):"
            if resolved_mode == "refine"
            else "Existing prompt(s) (reference only while rewriting with the new creative direction):"
        )
        lines.append(header)
        for idx in show_indices:
            seg = base_timeline[idx]
            if seg.get("prompt"):
                a, b = float(seg["time_range"][0]), float(seg["time_range"][1])
                lines.append(f"--- Beat {idx + 1} [{a:.1f}s, {b:.1f}s] ---\n{seg['prompt'][:2400]}")
    if feedback and feedback.strip():
        lines.append("Refinement instruction:\n" + feedback.strip())
    return "\n".join(lines)


def _extract_json_array(cleaned: str) -> str:
    if cleaned.startswith("["):
        return cleaned
    start_idx = cleaned.find("[")
    end_idx = cleaned.rfind("]")
    if start_idx >= 0 and end_idx > start_idx:
        return cleaned[start_idx:end_idx + 1]
    return cleaned


def enhance_vidu_s3_avatar_prompt(
    brief: str,
    portrait: Any,
    *,
    duration: float,
    reference_timeline: Sequence[Mapping[str, Any]] = (),
    source_kind: str = "upload",
    continuity: RecapState | None = None,
    mode: str = "auto",
    existing_timeline: Sequence[Mapping[str, Any]] | None = None,
    target_indices: Sequence[int] | None = None,
    feedback: str = "",
    partial_regen: bool = False,
    model: str,
    temporary_api_key: str,
    backend: str = "Gemini",
    openai_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_base_url: str | None = None,
    runtime: RuntimeConfig,
) -> tuple[list[dict[str, Any]], str]:
    """Generate, rewrite, or refine a full or targeted Vidu S3-Avatar JSON timeline."""
    duration = normalize_avatar_duration(duration)
    base_timeline = _coerce_avatar_base_timeline(existing_timeline, duration, reference_timeline)
    targeted: list[int] | None = None
    if target_indices is not None:
        targeted = sorted({int(i) for i in target_indices if 0 <= int(i) < len(base_timeline)})
        if not targeted:
            return base_timeline, "Select at least one valid beat to rewrite or refine."

    # Build left-boundary RecapState from preceding beats when targeting Beat 2+.
    effective_continuity = continuity
    if effective_continuity is None and targeted and targeted[0] > 0:
        recap: RecapState | None = None
        for idx in range(targeted[0]):
            seg = base_timeline[idx]
            if seg.get("prompt"):
                refs_here = active_references_at(reference_timeline, float(seg["time_range"][0]))
                recap = extract_recap_from_segment(seg["prompt"], previous=recap, active_references=refs_here)
        effective_continuity = recap

    next_preview = ""
    if targeted and targeted[-1] + 1 < len(base_timeline):
        nxt = base_timeline[targeted[-1] + 1]
        if nxt.get("prompt"):
            next_preview = summarize_segment_preview(nxt["prompt"])

    # Attach portrait + slot-explicit active reference images (scoped to target beats when targeted).
    media: list[tuple[str, Any]] = []
    if portrait:
        media.append(("Initial Avatar portrait (define in Static Description, NEVER as <Image1>)", portrait))

    attached_count = 0
    if targeted:
        seen_target_media: set[tuple[int, str]] = set()
        for idx in targeted:
            seg = base_timeline[idx]
            a, b = float(seg["time_range"][0]), float(seg["time_range"][1])
            for slot_idx, path in enumerate(active_references_at(reference_timeline, a), 1):
                key = (slot_idx, path)
                if key in seen_target_media or attached_count >= 6:
                    continue
                seen_target_media.add(key)
                attached_count += 1
                media.append((f"<Image{slot_idx}> active in Beat {idx + 1} [{a:.1f}s–{b:.1f}s]", path))
    else:
        seen_global: set[tuple[int, str]] = set()
        for ev in reference_timeline:
            ts = float(ev.get("start", 0.0))
            for slot_idx, path in enumerate(ev.get("images") or (), 1):
                if not path:
                    continue
                key = (slot_idx, str(path))
                if key in seen_global or attached_count >= 6:
                    continue
                seen_global.add(key)
                attached_count += 1
                media.append((f"<Image{slot_idx}> scheduled starting at {ts:.1f}s", path))

    has_existing = any(
        bool(base_timeline[i].get("prompt"))
        for i in (targeted if targeted is not None else range(len(base_timeline)))
    )
    resolved_mode = resolve_prompt_mode(
        mode,
        has_existing=has_existing,
        has_feedback=bool(str(feedback or "").strip()),
    )
    user_brief = str(brief or "").strip()
    if resolved_mode == "refine" and feedback.strip():
        user_prompt = (
            f"Apply this targeted refinement: {feedback.strip()}"
            + (f"\nOverall direction brief: {user_brief}" if user_brief else "")
        )
    else:
        user_prompt = user_brief or "Natural talking-avatar performance matching the audio pacing and expression."

    raw, status = common.write_prompt(
        prompt=user_prompt,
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
            continuity=effective_continuity,
            mode=resolved_mode,
            existing_timeline=base_timeline,
            target_indices=targeted,
            next_preview=next_preview,
            feedback=feedback,
            partial_regen=partial_regen or bool(targeted and targeted[0] > 0),
        ),
    )
    cleaned = _strip_fences(raw)
    if "failed" in status.lower():
        return ([] if targeted is None else base_timeline), status

    candidate = _extract_json_array(cleaned)

    if targeted is not None:
        # Splice only the requested target beats back into base_timeline with locked time_ranges.
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list) or not parsed:
                raise ValueError("Expected non-empty JSON array of target segments.")
        except (ValueError, TypeError):
            if len(targeted) == 1 and cleaned:
                parsed = [{"time_range": base_timeline[targeted[0]]["time_range"], "prompt": cleaned}]
            else:
                return base_timeline, status + " Could not parse targeted JSON segments; existing timeline kept."

        spliced = [dict(seg) for seg in base_timeline]
        for pos, target_idx in enumerate(targeted):
            if pos >= len(parsed) or not isinstance(parsed[pos], Mapping):
                continue
            new_prompt = str(parsed[pos].get("prompt") or "").strip()
            if new_prompt:
                spliced[target_idx] = {
                    "time_range": list(base_timeline[target_idx]["time_range"]),
                    "prompt": new_prompt,
                }
        segments = spliced
        check_indices = targeted
    else:
        try:
            segments = normalize_prompt_timeline(candidate, duration)
        except ValueError:
            segments = [{"time_range": [0.0, duration], "prompt": cleaned}]
            status += " Returned as a single segment (could not parse multi-segment JSON)."
        check_indices = list(range(len(segments)))

    issue_notes: list[str] = []
    for idx in check_indices:
        seg = segments[idx]
        tr = seg.get("time_range") or [0.0, duration]
        seg_len = max(0.5, float(tr[1]) - float(tr[0]))
        active_cnt = len(active_references_at(reference_timeline, float(tr[0])))
        issues = validate_avatar_segment(seg.get("prompt") or "", duration=seg_len, active_ref_count=active_cnt)
        if issues:
            issue_notes.append(f"Beat {idx + 1}: " + "; ".join(issues))
    if issue_notes:
        status += " Check " + " | ".join(issue_notes) + "."
    return segments, status
