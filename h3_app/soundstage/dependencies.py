"""Dependency-aware surgical regeneration DAG across Project Draft, Performance, and Render Specification.

Computes minimal, content-addressed invalidation sets at passage, subject, and shot granularity so
editing one sentence, one shot prompt, a BGM track, or a @character anchor rebuilds only affected
downstream nodes while preserving all untouched audio, stills, geometry, VFX, HyperFrames, and B-roll.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any

from h3_app.soundstage.music_state import applied_music, desired_music, music_mix_id
from h3_app.soundstage.visual_plan import mentions, subjects

_ACOUSTIC_TAG_RE = re.compile(r"</?(?:room|pan|near|far|sound|parallel|together|pause)\b[^>]*>", re.IGNORECASE)
_TAG_ONLY_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def _digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _normalize_spoken_line(text: str) -> str:
    cleaned = _TAG_ONLY_RE.sub(" ", str(text or ""))
    return _SPACE_RE.sub(" ", cleaned).strip()


def _parse_draft_lines(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Split draft script into ordered dialogue entries with raw & spoken-only digests."""
    raw_text = str(data.get("text") or "")
    lines: list[dict[str, Any]] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        speaker = ""
        body = stripped
        if ":" in stripped and not stripped.startswith("<"):
            head, rest = stripped.split(":", 1)
            if head.strip() and len(head.strip()) <= 48:
                speaker = head.strip()
                body = rest.strip()
        spoken = _normalize_spoken_line(body)
        acoustic = " ".join(_ACOUSTIC_TAG_RE.findall(body))
        lines.append(
            {
                "index": len(lines),
                "speaker": speaker,
                "raw": stripped,
                "spoken": spoken,
                "acoustic": acoustic,
                "spoken_digest": _digest({"speaker": speaker.casefold(), "spoken": spoken}),
                "acoustic_digest": _digest(acoustic),
            }
        )
    return lines


def _parse_performance_lines(mix_settings: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(mix_settings, dict):
        return []
    out: list[dict[str, Any]] = []
    for chunk_idx, chunk in enumerate(mix_settings.get("chunks") or ()):
        if not isinstance(chunk, dict):
            continue
        speaker = str(chunk.get("name") or f"Speaker {chunk.get('speaker', 0)}").strip()
        take_key = str(chunk.get("take") or "")
        sub_lines = chunk.get("lines") if isinstance(chunk.get("lines"), list) and chunk.get("lines") else [chunk]
        for sub in sub_lines:
            spoken = _normalize_spoken_line(str(sub.get("text") or ""))
            if not spoken:
                continue
            out.append(
                {
                    "index": len(out),
                    "chunk_index": chunk_idx,
                    "take": take_key,
                    "speaker": speaker,
                    "spoken": spoken,
                    "spoken_digest": _digest({"speaker": speaker.casefold(), "spoken": spoken}),
                }
            )
    return out


@dataclass
class InvalidationPlan:
    """Exact downstream work required to bring Performance and Render Spec into sync with Project Draft."""

    speech_takes_stale: list[int] = field(default_factory=list)
    speech_alignments_stale: list[int] = field(default_factory=list)
    avatar_tracks_stale: bool = False
    cpu_remix_needed: bool = False
    music_mix_needed: bool = False
    retime_stills_needed: bool = False
    portraits_stale: list[str] = field(default_factory=list)
    shots_redraw_stale: list[str] = field(default_factory=list)
    shots_geometry_stale: list[str] = field(default_factory=list)
    shots_vfx_stale: list[str] = field(default_factory=list)
    shots_hyperframe_changed: list[str] = field(default_factory=list)
    shots_video_preserved: list[str] = field(default_factory=list)
    export_stale: bool = False
    preserved: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def gpu_jobs_required(self) -> list[str]:
        jobs: list[str] = []
        if self.speech_takes_stale:
            jobs.append("speech_takes")
        if self.portraits_stale:
            jobs.append("portraits")
        if self.shots_redraw_stale:
            jobs.append("draw_stills")
        if self.shots_geometry_stale:
            jobs.append("geometry")
        return jobs

    @property
    def is_clean(self) -> bool:
        return not (
            self.speech_takes_stale
            or self.cpu_remix_needed
            or self.music_mix_needed
            or self.retime_stills_needed
            or self.portraits_stale
            or self.shots_redraw_stale
            or self.shots_geometry_stale
            or self.shots_vfx_stale
            or self.shots_hyperframe_changed
            or self.export_stale
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean": self.is_clean,
            "gpu_jobs_required": self.gpu_jobs_required,
            "speech_takes_stale": list(self.speech_takes_stale),
            "speech_alignments_stale": list(self.speech_alignments_stale),
            "avatar_tracks_stale": self.avatar_tracks_stale,
            "cpu_remix_needed": self.cpu_remix_needed,
            "music_mix_needed": self.music_mix_needed,
            "retime_stills_needed": self.retime_stills_needed,
            "portraits_stale": list(self.portraits_stale),
            "shots_redraw_stale": list(self.shots_redraw_stale),
            "shots_geometry_stale": list(self.shots_geometry_stale),
            "shots_vfx_stale": list(self.shots_vfx_stale),
            "shots_hyperframe_changed": list(self.shots_hyperframe_changed),
            "shots_video_preserved": list(self.shots_video_preserved),
            "export_stale": self.export_stale,
            "preserved": dict(self.preserved),
            "reasons": list(self.reasons),
        }


def compute_invalidation_plan(
    draft: dict[str, Any],
    *,
    mix_settings: dict[str, Any] | None = None,
    stills_record: dict[str, Any] | None = None,
    export_meta: dict[str, Any] | None = None,
) -> InvalidationPlan:
    """Compute the exact minimal surgical rebuild plan between Draft, Performance, and Render Spec."""
    plan = InvalidationPlan()

    # 1. Dialogue / speech / acoustics diff (Draft vs Performance)
    draft_lines = _parse_draft_lines(draft)
    perf_lines = _parse_performance_lines(mix_settings)
    if perf_lines:
        prev_script = str((mix_settings or {}).get("text") or "")
        prev_lines = _parse_draft_lines({"text": prev_script}) if prev_script else []
        max_len = max(len(draft_lines), len(perf_lines))
        untouched_takes: list[int] = []
        for idx in range(max_len):
            d_line = draft_lines[idx] if idx < len(draft_lines) else None
            p_line = perf_lines[idx] if idx < len(perf_lines) else None
            prev_raw = prev_lines[idx] if idx < len(prev_lines) else None
            if d_line is None or p_line is None:
                plan.speech_takes_stale.append(idx)
                plan.speech_alignments_stale.append(idx)
            elif d_line["spoken_digest"] != p_line["spoken_digest"]:
                plan.speech_takes_stale.append(idx)
                plan.speech_alignments_stale.append(idx)
            else:
                untouched_takes.append(idx)
                if prev_raw is not None and d_line["acoustic_digest"] != prev_raw["acoustic_digest"]:
                    plan.cpu_remix_needed = True
        if plan.speech_takes_stale:
            plan.avatar_tracks_stale = True
            plan.cpu_remix_needed = True
            plan.retime_stills_needed = True
            plan.export_stale = True
            plan.reasons.append(
                f"Dialogue changed on {len(plan.speech_takes_stale)} line(s); "
                f"preserving {len(untouched_takes)} untouched speech take(s) and all visual art."
            )
        elif plan.cpu_remix_needed:
            plan.export_stale = True
            plan.reasons.append("Acoustic/spatial/SFX staging changed; CPU remix only (0 GPU seconds).")
        plan.preserved["speech_takes"] = untouched_takes
    elif draft_lines:
        plan.speech_takes_stale = [line["index"] for line in draft_lines]
        plan.speech_alignments_stale = list(plan.speech_takes_stale)
        plan.avatar_tracks_stale = True
        plan.cpu_remix_needed = True
        plan.reasons.append("Project has not been spoken yet.")

    # 2. Music underscore diff (completely decoupled from dry speech, dry-take avatar tracks, and visuals)
    desired_id = music_mix_id(desired_music(draft))
    applied_id = music_mix_id(applied_music(draft))
    if mix_settings and desired_id != applied_id:
        plan.music_mix_needed = True
        plan.export_stale = True
        plan.reasons.append("Background music settings or track changed; stem composite only.")

    # 3. Shot plan / @character portraits / stills / VFX / HyperFrames / B-roll diff
    visual_plan_wrap = draft.get("visual_plan") if isinstance(draft.get("visual_plan"), dict) else {}
    vplan = visual_plan_wrap.get("plan") if isinstance(visual_plan_wrap.get("plan"), dict) else {}
    shots = vplan.get("shots") if isinstance(vplan.get("shots"), list) else []
    stills_by_id: dict[str, dict[str, Any]] = {}
    portraits_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(stills_record, dict):
        for s_idx, item in enumerate(stills_record.get("shots") or ()):
            if isinstance(item, dict):
                sid = str(item.get("id") or f"shot_{s_idx + 1}")
                stills_by_id[sid] = item
        if isinstance(stills_record.get("portraits"), dict):
            portraits_by_key = stills_record["portraits"]

    subj_map = subjects(vplan) if vplan else {}
    shot_mentions = mentions(vplan) if shots else []

    changed_subjects: set[str] = set()
    for key, (_kind, anchor) in subj_map.items():
        saved_portrait = portraits_by_key.get(key)
        if saved_portrait is not None:
            saved_anchor = str(saved_portrait.get("anchor") or saved_portrait.get("prompt") or "")
            if saved_anchor and saved_anchor.strip() != str(anchor or "").strip():
                changed_subjects.add(key)
                plan.portraits_stale.append(key)

    manual_stacks = draft.get("video_effect_stacks") if isinstance(draft.get("video_effect_stacks"), dict) else {}
    preserved_stills: list[str] = []

    for idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        sid = str(shot.get("id") or f"shot_{idx + 1}")
        mode = str(shot.get("mode") or "image")
        video = shot.get("video") if isinstance(shot.get("video"), dict) else {}
        if video.get("enabled") and video.get("state") == "ready" and video.get("media_file"):
            plan.shots_video_preserved.append(sid)

        if mode == "motion":
            preserved_stills.append(sid)
            continue

        still = stills_by_id.get(sid)
        mentioned = set(shot_mentions[idx]) if idx < len(shot_mentions) else set()
        prompt_changed = still is None or str(still.get("prompt") or "").strip() != str(shot.get("prompt") or "").strip()
        subject_changed = bool(mentioned & changed_subjects)

        if prompt_changed or subject_changed:
            plan.shots_redraw_stale.append(sid)
            plan.shots_geometry_stale.append(sid)
            stack_entry = manual_stacks.get(sid) if isinstance(manual_stacks.get(sid), dict) else {}
            if not stack_entry.get("manual"):
                plan.shots_vfx_stale.append(sid)
            plan.export_stale = True
        else:
            preserved_stills.append(sid)

        # HyperFrame revision changes never trigger image/depth/SAM GPU work.
        hf = shot.get("hyperframe") if isinstance(shot.get("hyperframe"), dict) else None
        if hf and still is not None and still.get("hyperframe_revision") is not None:
            if int(hf.get("revision") or 0) != int(still.get("hyperframe_revision") or 0):
                plan.shots_hyperframe_changed.append(sid)
                plan.export_stale = True

    if plan.portraits_stale:
        plan.reasons.append(
            f"@character anchor changed for {', '.join(plan.portraits_stale)}; "
            f"marking only {len(plan.shots_redraw_stale)} referencing shot(s) for redraw."
        )
    elif plan.shots_redraw_stale:
        plan.reasons.append(
            f"{len(plan.shots_redraw_stale)} shot image prompt(s) changed; "
            f"preserving {len(preserved_stills)} untouched still(s), all audio, and B-roll."
        )

    # 4. Render Spec delivery metadata diff (subtitles / avatar style -> export stale only, 0 GPU seconds)
    if isinstance(export_meta, dict) and export_meta:
        render_keys = (
            "video_subtitle_style",
            "video_subtitle_size",
            "video_avatar_size",
            "video_avatar_hold",
            "video_dialogue_opacity",
            "video_subtitle_translation_language",
            "video_subtitle_translation_display",
            "video_subtitle_bilingual_order",
            "video_subtitle_secondary_size",
            "video_subtitle_auto_split",
        )
        for key in render_keys:
            if key in export_meta and draft.get(key) is not None and export_meta[key] != draft.get(key):
                plan.export_stale = True
                plan.reasons.append(f"Render setting {key} changed; re-export only (0 GPU seconds).")
                break

    plan.preserved["stills"] = preserved_stills
    plan.preserved["videos"] = list(plan.shots_video_preserved)
    return plan
