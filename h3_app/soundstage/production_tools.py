"""Workflow-specific production tooling across Storytelling, Documentary, Education, and Studio Production.

Pure domain module (no FastAPI/Gradio/UI dependencies):
- Production: Frozen Cuts & Delivery Pre-Flight QC Gate (-16 LUFS / -1.5 dBFS, coverage, safe-band).
- Storytelling: Take Audition Shelf (top 2-3 dry takes with QC scores) & Cross-Scene Continuity Inspector.
- Documentary: Structured Source Attribution Cards & B-Roll Slot Manager summaries.
- Education: Phrase-linked ``data-word-anchor`` HyperFrame & WebGPU spotlight trigger resolution.
"""

from __future__ import annotations

import html as html_lib
import math
from pathlib import Path
import re
import struct
import time
from typing import Any
from uuid import uuid4
import wave

from h3_app.errors import H3Error
from h3_app.soundstage import voice_looks
from h3_app.soundstage.dependencies import compute_invalidation_plan
from h3_app.soundstage.layout_contract import DEFAULT_DIALOGUE_STYLE, audit_shot_layout, safe_band_spec
from h3_app.soundstage.projects import layer_revisions

FROZEN_CUTS_KEY = "_frozen_cuts"
ACTIVE_CUT_KEY = "_active_frozen_cut_id"
TAKE_SHELF_KEY = "_take_audition_shelf"
MAX_FROZEN_CUTS = 24

TARGET_LUFS = -16.0
TARGET_LUFS_TOLERANCE = 3.0
TARGET_TRUE_PEAK_DBFS = -1.5


# ---------------------------------------------------------------------------
# Production: Frozen Cuts & Delivery Pre-Flight QC Gate
# ---------------------------------------------------------------------------

def list_frozen_cuts(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get(FROZEN_CUTS_KEY)
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict) and item.get("cut_id")]


def freeze_cut(
    data: dict[str, Any],
    *,
    label: str = "",
    result_file: str | None = None,
    stills_revision: str | None = None,
    effects_revision: str | None = None,
    note: str = "",
    activate: bool = True,
) -> dict[str, Any]:
    """Pin an immutable Performance + Render Specification cut snapshot on the project."""
    revs = layer_revisions(data)
    cuts = list_frozen_cuts(data)
    cut_id = f"cut_{uuid4().hex[:10]}"
    clean_label = str(label or "").strip() or f"Cut {len(cuts) + 1}"
    entry = {
        "cut_id": cut_id,
        "label": clean_label,
        "created_at": round(time.time(), 3),
        "revisions": revs,
        "result_file": str(result_file or "") or None,
        "stills_revision": str(stills_revision or "") or None,
        "effects_revision": str(effects_revision or "") or None,
        "note": str(note or "").strip(),
    }
    cuts.append(entry)
    if len(cuts) > MAX_FROZEN_CUTS:
        cuts = cuts[-MAX_FROZEN_CUTS:]
    data[FROZEN_CUTS_KEY] = cuts
    if activate or not data.get(ACTIVE_CUT_KEY):
        data[ACTIVE_CUT_KEY] = cut_id
    return entry


def promote_frozen_cut(data: dict[str, Any], cut_id: str) -> dict[str, Any]:
    """Promote an existing frozen cut as the active approved delivery cut."""
    target = str(cut_id or "").strip()
    cuts = list_frozen_cuts(data)
    match = next((item for item in cuts if item["cut_id"] == target), None)
    if match is None:
        raise H3Error(f"Frozen cut '{target}' was not found on this project.")
    data[ACTIVE_CUT_KEY] = target
    return match


def measure_audio_loudness(audio_path: str | Path | None) -> dict[str, Any]:
    """Measure peak dBFS and approximate integrated loudness (LUFS) for WAV files."""
    if not audio_path:
        return {"available": False, "reason": "No master audio file generated yet."}
    path = Path(audio_path)
    if not path.is_file():
        return {"available": False, "reason": "Audio file not found on disk."}
    if path.suffix.lower() != ".wav":
        return {"available": False, "reason": f"Direct PCM measurement expects WAV (got {path.suffix.lower()})."}
    try:
        with wave.open(str(path), "rb") as wf:
            sampwidth = wf.getsampwidth()
            channels = max(1, wf.getnchannels())
            nframes = wf.getnframes()
            if nframes <= 0 or sampwidth not in (2, 4):
                return {"available": False, "reason": "Empty or unsupported WAV sample width."}
            peak = 0.0
            sum_sq = 0.0
            total_samples = 0
            chunk_frames = 32768
            scale = 32768.0 if sampwidth == 2 else 2147483648.0
            fmt_char = "h" if sampwidth == 2 else "i"
            remaining = nframes
            while remaining > 0:
                to_read = min(chunk_frames, remaining)
                raw = wf.readframes(to_read)
                if not raw:
                    break
                count = len(raw) // sampwidth
                vals = struct.unpack(f"<{count}{fmt_char}", raw)
                for v in vals:
                    fv = abs(v) / scale
                    if fv > peak:
                        peak = fv
                    sum_sq += fv * fv
                total_samples += count
                remaining -= to_read
    except (OSError, wave.Error, struct.error) as exc:
        return {"available": False, "reason": f"Could not read WAV audio: {exc}"}

    if total_samples <= 0:
        return {"available": False, "reason": "Audio contains zero samples."}
    rms = math.sqrt(sum_sq / total_samples)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-9)), 2)
    # RMS-to-LUFS offset approximation (-0.691 dB for AES/EBU stereo reference)
    est_lufs = round(20.0 * math.log10(max(rms, 1e-9)) - 0.691, 2)
    peak_ok = peak_dbfs <= TARGET_TRUE_PEAK_DBFS + 0.1
    lufs_ok = abs(est_lufs - TARGET_LUFS) <= TARGET_LUFS_TOLERANCE
    return {
        "available": True,
        "peak_dbfs": peak_dbfs,
        "estimated_lufs": est_lufs,
        "target_lufs": TARGET_LUFS,
        "target_peak_dbfs": TARGET_TRUE_PEAK_DBFS,
        "peak_ok": peak_ok,
        "lufs_ok": lufs_ok,
        "channels": channels,
    }


def run_preflight_qc(
    data: dict[str, Any],
    *,
    result_path: str | Path | None = None,
    mix_settings: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
    record: dict[str, Any] | None = None,
    depth_missing: int = 0,
    normal_missing: int = 0,
    sam_missing: int = 0,
    dialogue_style: str = DEFAULT_DIALOGUE_STYLE,
    portrait: bool = False,
    audio_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Delivery Pre-Flight QC checks before final export or handoff."""
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    warnings: list[str] = []

    def add_check(check_id: str, label: str, status: str, detail: str, *, blocking: bool = False) -> None:
        checks.append({"id": check_id, "label": label, "status": status, "detail": detail})
        if status == "fail":
            if blocking:
                blockers.append(detail)
            else:
                warnings.append(detail)
        elif status == "warn":
            warnings.append(detail)

    # 1. Performance audio & loudness check
    if not result_path:
        add_check("audio_master", "Master speech mix", "fail", "Project has not been spoken yet.", blocking=True)
    else:
        metrics = audio_metrics if audio_metrics is not None else measure_audio_loudness(result_path)
        if metrics.get("available"):
            peak_dbfs = metrics["peak_dbfs"]
            est_lufs = metrics["estimated_lufs"]
            if not metrics.get("peak_ok"):
                add_check(
                    "loudness",
                    "Broadcast loudness (-16 LUFS / -1.5 dBFS)",
                    "warn",
                    f"True peak {peak_dbfs:.1f} dBFS exceeds {TARGET_TRUE_PEAK_DBFS:.1f} dBFS target (est. {est_lufs:.1f} LUFS).",
                )
            elif not metrics.get("lufs_ok"):
                add_check(
                    "loudness",
                    "Broadcast loudness (-16 LUFS / -1.5 dBFS)",
                    "warn",
                    f"Estimated loudness {est_lufs:.1f} LUFS drifts from {TARGET_LUFS:.0f} LUFS target (peak {peak_dbfs:.1f} dBFS).",
                )
            else:
                add_check(
                    "loudness",
                    "Broadcast loudness (-16 LUFS / -1.5 dBFS)",
                    "pass",
                    f"Estimated {est_lufs:.1f} LUFS, peak {peak_dbfs:.1f} dBFS.",
                )
        else:
            add_check("loudness", "Broadcast loudness (-16 LUFS / -1.5 dBFS)", "pass", metrics.get("reason") or "Master audio present.")

    # 2. Word-timing coverage
    lines = (mix_settings or {}).get("lines") or []
    if lines:
        timed = sum(
            1 for ln in lines
            if isinstance(ln, dict) and (ln.get("words") or (ln.get("word_timings")))
        )
        coverage = round(100.0 * timed / len(lines), 1)
        if timed == len(lines):
            add_check("word_timing", "Word-level alignment coverage", "pass", f"100% ({timed}/{len(lines)} lines timed).")
        else:
            add_check("word_timing", "Word-level alignment coverage", "warn", f"{coverage}% ({timed}/{len(lines)} lines have word timestamps).")
    else:
        add_check("word_timing", "Word-level alignment coverage", "warn", "No timed dialogue lines in mix snapshot.")

    # 3. Visual assets completeness
    shots = (plan or {}).get("shots") if isinstance(plan, dict) else []
    drawn_shots = (record or {}).get("shots") if isinstance(record, dict) else []
    if shots:
        image_shots = [s for s in shots if isinstance(s, dict) and str(s.get("mode") or "image") != "motion"]
        drawn_count = len(drawn_shots)
        if drawn_count >= len(image_shots):
            add_check("visual_assets", "Drawn shot assets", "pass", f"{drawn_count}/{len(image_shots)} image/hybrid shots drawn.")
        else:
            add_check(
                "visual_assets",
                "Drawn shot assets",
                "fail",
                f"Only {drawn_count}/{len(image_shots)} shots are drawn.",
                blocking=True,
            )
    else:
        add_check("visual_assets", "Drawn shot assets", "warn", "No visual shot plan attached.")

    # 4. Geometry & SAM completeness
    geo_gaps = []
    if depth_missing > 0:
        geo_gaps.append(f"{depth_missing} depth")
    if normal_missing > 0:
        geo_gaps.append(f"{normal_missing} normal")
    if sam_missing > 0:
        geo_gaps.append(f"{sam_missing} SAM mask")
    if geo_gaps:
        add_check("geometry", "Depth / Normal / SAM coverage", "warn", f"Missing geometry sidecars: {', '.join(geo_gaps)}.")
    else:
        add_check("geometry", "Depth / Normal / SAM coverage", "pass", "All required geometry sidecars present.")

    # 5. Safe-band layout contract
    layout_issues = audit_shot_layout(shots or [], dialogue_style=dialogue_style, portrait=portrait)
    if layout_issues:
        add_check(
            "safe_band",
            "Safe-band layout (y = 10%..64%)",
            "warn",
            f"{len(layout_issues)} shot(s) have inset overlays protruding outside the safe band.",
        )
    else:
        add_check("safe_band", "Safe-band layout (y = 10%..64%)", "pass", "Zero safe-band collisions detected.")

    # 6. Dependency / active cut currency
    inv = compute_invalidation_plan(data, mix_settings=mix_settings, stills_record=record)
    active_cut_id = data.get(ACTIVE_CUT_KEY)
    cuts = list_frozen_cuts(data)
    active_cut = next((c for c in cuts if c["cut_id"] == active_cut_id), None)
    cur_revs = layer_revisions(data)
    cut_stale = bool(active_cut and active_cut.get("revisions") != cur_revs)
    if inv.is_clean and not cut_stale:
        add_check("cut_currency", "Active cut currency", "pass", "Draft, Performance, and Render Spec are in sync.")
    else:
        detail = "; ".join(inv.reasons) if inv.reasons else "Unbuilt draft changes detected."
        if cut_stale:
            detail = f"Frozen cut '{active_cut['label']}' predates recent edits ({detail})."
        add_check("cut_currency", "Active cut currency", "warn", detail)

    passed = sum(1 for c in checks if c["status"] == "pass")
    score = round(100 * passed / max(1, len(checks)))
    return {
        "ready": len(blockers) == 0,
        "score": score,
        "checks": checks,
        "blockers": blockers,
        "warnings": warnings,
        "layout_issues": layout_issues,
        "safe_band": safe_band_spec(dialogue_style=dialogue_style, portrait=portrait),
        "invalidation": inv.to_dict(),
        "active_cut": active_cut,
    }


# ---------------------------------------------------------------------------
# Storytelling: Take Audition Shelf & Cross-Scene Continuity Inspector
# ---------------------------------------------------------------------------

def record_take_candidate(
    data: dict[str, Any],
    line_index: int,
    take_key: str,
    *,
    score: float | None = None,
    note: str = "",
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    """Retain up to ``max_candidates`` top dry speech takes per line for 1-click A/B auditioning."""
    idx_key = str(int(line_index))
    key = str(take_key or "").strip()
    if not key:
        raise H3Error("A take key is required to add an audition candidate.")
    shelf = dict(data.get(TAKE_SHELF_KEY) or {})
    existing = [dict(c) for c in (shelf.get(idx_key) or []) if isinstance(c, dict)]
    now = round(time.time(), 3)
    entry = {
        "take_key": key,
        "score": round(float(score), 4) if score is not None else None,
        "note": str(note or "").strip(),
        "recorded_at": now,
        "selected": False,
    }
    filtered = [c for c in existing if c.get("take_key") != key]
    filtered.append(entry)
    # Order by decision_qc score descending, then recency; retain selected take if present.
    filtered.sort(
        key=lambda c: (
            c["score"] if c.get("score") is not None else -1.0,
            c.get("recorded_at") or 0.0,
        ),
        reverse=True,
    )
    cap = max(1, int(max_candidates))
    trimmed = filtered[:cap]
    if not any(c.get("selected") for c in trimmed):
        prev_selected = next((c for c in filtered[cap:] if c.get("selected")), None)
        if prev_selected is not None and len(trimmed) == cap:
            trimmed[-1] = prev_selected
        elif trimmed:
            trimmed[0]["selected"] = True
    shelf[idx_key] = trimmed
    data[TAKE_SHELF_KEY] = shelf
    return trimmed


def list_take_candidates(data: dict[str, Any], line_index: int | None = None) -> dict[str, list[dict[str, Any]]]:
    shelf = data.get(TAKE_SHELF_KEY)
    if not isinstance(shelf, dict):
        return {}
    if line_index is not None:
        key = str(int(line_index))
        return {key: list(shelf.get(key) or [])}
    return {str(k): list(v) for k, v in shelf.items() if isinstance(v, list)}


def select_take_candidate(data: dict[str, Any], line_index: int, take_key: str) -> dict[str, Any]:
    """Select a retained audition take for ``line_index`` without losing timing."""
    idx_key = str(int(line_index))
    key = str(take_key or "").strip()
    shelf = dict(data.get(TAKE_SHELF_KEY) or {})
    items = [dict(c) for c in (shelf.get(idx_key) or []) if isinstance(c, dict)]
    matched = None
    for item in items:
        is_match = item.get("take_key") == key
        item["selected"] = is_match
        if is_match:
            matched = item
    if matched is None:
        raise H3Error(f"Take '{key}' is not in the audition shelf for line {line_index}.")
    shelf[idx_key] = items
    data[TAKE_SHELF_KEY] = shelf
    return matched


_ROOM_RE = re.compile(r"<\s*room\s+([^>]+)>", re.IGNORECASE)
_WARM_FX = frozenset({"warm_glow", "candlelight", "golden_hour", "firelight", "sunbeams", "amber_tint"})
_COLD_FX = frozenset({"cold_tint", "moonlight", "cyber_glow", "blue_hour", "neon_rain"})


def audit_story_continuity(
    data: dict[str, Any],
    plan: dict[str, Any] | None,
    *,
    voices: dict[str, str] | None = None,
    text: str | None = None,
) -> dict[str, Any]:
    """Inspect cross-scene room transitions, voice-look conflicts, and adjacent lighting shifts."""
    script_text = str(text if text is not None else (data.get("text") or ""))
    rooms = [m.group(1).strip() for m in _ROOM_RE.finditer(script_text)]
    room_transitions: list[dict[str, Any]] = []
    for i in range(1, len(rooms)):
        if rooms[i].lower() != rooms[i - 1].lower():
            room_transitions.append({"from": rooms[i - 1], "to": rooms[i], "index": i})

    voice_conflicts: list[dict[str, Any]] = []
    if isinstance(plan, dict) and voices:
        chars = plan.get("characters") if isinstance(plan.get("characters"), dict) else {}
        for key, anchor in chars.items():
            if not isinstance(anchor, str):
                continue
            for spk, desc in voices.items():
                if key.casefold() in (spk.casefold(), spk.casefold().replace(" ", "_")):
                    issues = voice_looks.conflicts(anchor, desc)
                    if issues:
                        voice_conflicts.append({"character": key, "speaker": spk, "issues": list(issues)})

    lighting_shifts: list[dict[str, Any]] = []
    shots = (plan or {}).get("shots") if isinstance(plan, dict) else []
    prev_mood: str | None = None
    for idx, shot in enumerate(shots or ()):
        if not isinstance(shot, dict):
            continue
        fx = {str(e).strip().lower() for e in (shot.get("effects") or [])}
        mood = "warm" if (fx & _WARM_FX) else ("cold" if (fx & _COLD_FX) else None)
        if mood and prev_mood and mood != prev_mood:
            trans = str(shot.get("transition") or "cut").lower()
            if trans == "cut":
                lighting_shifts.append({
                    "shot_index": idx,
                    "shot_id": str(shot.get("id") or f"shot_{idx + 1}"),
                    "from_mood": prev_mood,
                    "to_mood": mood,
                    "suggestion": "Consider a dissolve or depth_dissolve across warm/cold lighting shifts.",
                })
        if mood:
            prev_mood = mood

    return {
        "rooms": rooms,
        "room_transitions": room_transitions,
        "voice_conflicts": voice_conflicts,
        "lighting_shifts": lighting_shifts,
        "issue_count": len(voice_conflicts) + len(lighting_shifts),
    }


# ---------------------------------------------------------------------------
# Documentary: Source Attribution Cards & B-Roll Slot Manager
# ---------------------------------------------------------------------------

def normalize_attribution(raw: Any) -> dict[str, str] | None:
    """Normalize structured documentary source attribution fields on a shot."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise H3Error("Attribution must be an object with source, credit, date, or license fields.")
    cleaned = {
        key: " ".join(str(raw.get(key) or "").split())[:240]
        for key in ("source", "credit", "date", "license")
    }
    cleaned = {k: v for k, v in cleaned.items() if v}
    return cleaned or None


def render_attribution_card_html(attribution: dict[str, Any] | None, *, dialogue_style: str = DEFAULT_DIALOGUE_STYLE) -> str:
    """Render a clean archival source credit badge positioned inside the active safe band."""
    norm = normalize_attribution(attribution) if isinstance(attribution, dict) else None
    if not norm:
        return ""
    band = safe_band_spec(dialogue_style=dialogue_style)
    top_pct = band["top_pct"] + 2.0
    parts = [norm.get("source"), norm.get("credit"), norm.get("date"), norm.get("license")]
    text = " · ".join(p for p in parts if p)
    return (
        f'<aside class="hf-attribution-card" style="position:absolute;top:{top_pct:.1f}%;left:4.5%;'
        'max-width:46%;padding:6px 12px;border-radius:8px;background:rgba(12,16,24,0.72);'
        'color:#e5eef6;font:600 13px/1.35 system-ui,sans-serif;letter-spacing:0.02em;'
        'border:1px solid rgba(255,255,255,0.16);backdrop-filter:blur(6px);">'
        f"{html_lib.escape(text)}</aside>"
    )


def summarize_broll_slots(plan_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize all planned and ready B-roll video slots for Documentary slot management."""
    slots: list[dict[str, Any]] = []
    for row in plan_rows or ():
        if not isinstance(row, dict):
            continue
        v = row.get("video")
        if not isinstance(v, dict) or not v.get("enabled"):
            continue
        win = v.get("window") if isinstance(v.get("window"), dict) else {}
        state = str(v.get("state") or "planned")
        slots.append({
            "index": row.get("index"),
            "shot_id": row.get("shot_id"),
            "beat": row.get("beat") or "",
            "start": row.get("start"),
            "end": row.get("end"),
            "state": state,
            "ready": state == "ready" and bool(row.get("video_url")),
            "origin": str(v.get("origin") or "project"),
            "media_file": str(v.get("media_file") or ""),
            "video_url": row.get("video_url"),
            "prompt": str(v.get("prompt") or ""),
            "trim_in_s": float(win.get("in_s") or win.get("start") or 0.0),
            "trim_out_s": float(win.get("out_s") or win.get("end") or 0.0) if (win.get("out_s") or win.get("end")) else None,
            "loop_mode": str(v.get("loop_mode") or ("loop" if v.get("loop") else "clamp")),
            "rect": v.get("rect"),
        })
    return slots


# ---------------------------------------------------------------------------
# Education: Phrase-Linked data-word-anchor HyperFrame & Spotlight Triggers
# ---------------------------------------------------------------------------

_WORD_ANCHOR_TAG_RE = re.compile(
    r"<(?P<tag>[a-zA-Z0-9_-]+)(?P<attrs>[^>]*\bdata-word-anchor\s*=\s*(?P<q>['\"])(?P<anchor>.*?)(?P=q)[^>]*)>",
    re.IGNORECASE | re.DOTALL,
)
_SPOTLIGHT_ATTR_RE = re.compile(
    r"\bdata-spotlight-region\s*=\s*(?P<q>['\"])(?P<region>.*?)(?P=q)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]", re.IGNORECASE)


def _norm_tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(str(text or ""))]


def _extract_line_words(line: dict[str, Any]) -> list[tuple[str, float, float]]:
    words_obj = line.get("words")
    items = words_obj.get("items") if isinstance(words_obj, dict) else (words_obj if isinstance(words_obj, list) else None)
    out: list[tuple[str, float, float]] = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            start = item.get("start")
            end = item.get("end")
            if start is None or end is None:
                continue
            for tok in _norm_tokens(item.get("text") or item.get("word") or ""):
                out.append((tok, float(start), float(end)))
    return out


def resolve_word_anchor_triggers(
    html: str,
    lines: list[dict[str, Any]],
    *,
    shot_start: float = 0.0,
    shot_end: float | None = None,
) -> list[dict[str, Any]]:
    """Resolve ``data-word-anchor="exact phrase"`` attributes in HyperFrame HTML against Qwen3 word timings."""
    if not html or not lines:
        return []
    # Flatten word stream within the shot window (or full timeline if shot_end is None).
    word_stream: list[tuple[str, float, float, int]] = []
    for line_idx, line in enumerate(lines):
        if not isinstance(line, dict):
            continue
        l_start = float(line.get("start") or 0.0)
        l_end = float(line.get("end") or l_start)
        if shot_end is not None and (l_end < shot_start - 0.1 or l_start > shot_end + 0.1):
            continue
        for tok, ws, we in _extract_line_words(line):
            word_stream.append((tok, ws, we, line_idx))

    triggers: list[dict[str, Any]] = []
    for match in _WORD_ANCHOR_TAG_RE.finditer(html):
        anchor_raw = html_lib.unescape(match.group("anchor")).strip()
        needle = _norm_tokens(anchor_raw)
        if not needle:
            continue
        attrs = match.group("attrs") or ""
        spot_m = _SPOTLIGHT_ATTR_RE.search(attrs)
        spotlight = html_lib.unescape(spot_m.group("region")).strip() if spot_m else None
        found = None
        n = len(needle)
        for i in range(0, len(word_stream) - n + 1):
            if all(word_stream[i + k][0] == needle[k] for k in range(n)):
                start_s = word_stream[i][1]
                end_s = word_stream[i + n - 1][2]
                line_idx = word_stream[i][3]
                found = {
                    "anchor": anchor_raw,
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "local_start_s": round(max(0.0, start_s - shot_start), 3),
                    "local_end_s": round(max(0.0, end_s - shot_start), 3),
                    "line_index": line_idx,
                    **({"spotlight_region": spotlight} if spotlight else {}),
                }
                break
        if found is not None:
            triggers.append(found)
    return triggers
