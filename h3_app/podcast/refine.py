"""Step 4 AI Auto-Cut & Refine: LLM transcript analysis + sample-locked dual-stem audio splicing.

Analyzes isolated word-level ASR timelines (`host_a.wav` + `host_b.wav`) to detect repetition loops,
off-topic hallucinations, aborted stutters, trailing cutoffs, and awkward dead-air stalls, then
non-destructively splices both stems (or spot-mutes one overlapping host) with quiet-valley snapping
and cosine crossfades while keeping words, SFX anchors, and timeline durations sample-locked.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np

from h3_app.audio import pcm
from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL
from h3_app.errors import H3Error

from . import planner
from . import post
from .schema import (
    FRAME_SAMPLES,
    SAMPLE_RATE_NATIVE,
    archive_current_scene_take,
    clamp,
    resolve_project_file,
    resolve_scene_index,
    scene_stems_signature,
)
from .speakers import load_mono_24k

REFINE_CATEGORIES = (
    "repetition",
    "hallucination",
    "stutter",
    "dead_air",
    "bad_ending",
    "clutter",
)
REFINE_ACTIONS = ("delete_both", "mute_host", "trim_silence")

# Safety ceiling: AI auto-cut may never delete more than 60% of a chapter's total duration.
MAX_CUT_RATIO = 0.60
MIN_SURVIVING_SECONDS = 4.0
DEFAULT_DEAD_AIR_GAP_MS = 1600
DEFAULT_TRIM_KEEP_MS = 450
MIN_CUT_SPAN_MS = 220

_SENTENCE_END_PUNCT_RE = re.compile(r"[.!?。！？…]+[\"'”’)\]]*$")
_CLAUSE_BREAK_PUNCT_RE = re.compile(r"[,;—–，、；：]+$")


REFINE_SYSTEM_PROMPT = """You are a precision podcast audio editor refining an already-recorded two-host full-duplex chapter.
You receive:
1. The planned chapter beats (so you know what topics and takeaways belong in the episode).
2. The exact chronologically ordered spoken clauses (`c_0`, `c_1`, ...) transcribed independently from isolated Host A and Host B stems, with millisecond timestamps and `[OVERLAP]` flags when both hosts speak simultaneously.
3. Any long mutual silence gaps (`g_0`, `g_1`, ...) marked `[DEAD_AIR]`.

Your job is to propose surgical cuts that make the chapter tighter, cleaner, and broadcast-ready while preserving natural conversational chemistry.

WHAT TO CUT:
1. `repetition`: Repeated sentences, echoed takeaways, circular agreement loops, or repeated sign-offs (e.g. "Bye! Talk soon!" repeated 3 times — keep the FIRST clean delivery, cut the redundant repeats).
2. `hallucination`: Random off-topic tangents, stray foreign words, or nonsensical artifacts that do not belong to the chapter.
3. `stutter`: Broken false starts or aborted restarts where the same host immediately restarts the sentence cleanly (cut the broken false start, keep the clean delivery).
4. `bad_ending`: Abrupt unfinished fragments or garbled trailing words at the very end of the chapter.
5. `dead_air`: Awkward long mutual silence stalls (`g_k` >= 1.8 s) — trim down to ~450 ms of natural studio pause using `trim_silence`.
6. `clutter`: Clearly broken/accidental filler or echoed crosstalk that ruins clarity.

CRITICAL EDITING RULES:
- **Prefer `mute_host` over `delete_both` whenever a bad clause has `[OVERLAP]` with clean speech from the other host!** `mute_host` silently erases only the offending host's stem while keeping the other host's good audio completely intact.
- Use `delete_both` when cutting time from both hosts together (repetitions, loops, stutters, off-topic spans where the other host is NOT delivering an important line you want to keep).
- NEVER cut brief natural backchannels ("yeah", "haha", "right", "mm-hmm", "totally", "对", "没错") unless they are part of a stuck loop.
- NEVER cut the ONLY delivery of a planned beat — preserve every key point and fact at least once.
- If the chapter is already clean with no meaningful repeats or defects, return an empty `"cuts": []` list! Do NOT invent unnecessary cuts.
- Group consecutive bad clauses that form one continuous cut into a single cut entry (`clause_ids: ["c_12", "c_13"]`).

Respond with ONLY valid JSON (no markdown commentary outside the JSON) matching this exact schema:
{
  "summary": "One concise sentence summarizing what was cleaned (or 'Chapter is already clean — no cuts needed.').",
  "cuts": [
    {
      "action": "delete_both",
      "clause_ids": ["c_14", "c_15"],
      "category": "repetition",
      "reason": "Both hosts repeat the same 10B active experts takeaway just stated in c_10-c_11."
    },
    {
      "action": "mute_host",
      "speaker": "host_b",
      "clause_ids": ["c_19"],
      "category": "hallucination",
      "reason": "Off-topic tangent overlapping Host A's clean closing line."
    },
    {
      "action": "trim_silence",
      "gap_id": "g_0",
      "keep_ms": 450,
      "category": "dead_air",
      "reason": "Tighten 3.2s dead-air pause to a natural studio beat."
    }
  ]
}"""


def _join_words(words: Sequence[dict[str, Any]]) -> str:
    return post._join_tokens_naturally([str(w.get("word") or "") for w in words])


def build_scene_clauses(
    words: Sequence[dict[str, Any]],
    *,
    duration_ms: int = 0,
    pause_split_ms: int = 420,
    max_words_per_clause: int = 18,
    dead_air_gap_ms: int = DEFAULT_DEAD_AIR_GAP_MS,
) -> dict[str, Any]:
    """Segment isolated dual-stem words into speaker-coherent clauses (`c_0..`) and mutual silence gaps (`g_0..`)."""
    ordered = sorted(
        [w for w in (words or []) if isinstance(w, dict) and str(w.get("word") or "").strip()],
        key=lambda w: (int(w.get("start_ms") or 0), 0 if w.get("speaker") == "host_a" else 1),
    )
    if not ordered:
        return {"clauses": [], "gaps": [], "duration_ms": max(0, int(duration_ms))}

    inferred_end = max(int(w.get("end_ms") or w.get("start_ms") or 0) for w in ordered)
    eff_dur_ms = max(int(duration_ms or 0), inferred_end)

    by_speaker: dict[str, list[dict[str, Any]]] = {"host_a": [], "host_b": []}
    for w in ordered:
        role = "host_b" if str(w.get("speaker") or "") == "host_b" else "host_a"
        by_speaker[role].append(w)

    raw_clauses: list[dict[str, Any]] = []
    for role in ("host_a", "host_b"):
        stream = by_speaker[role]
        bucket: list[dict[str, Any]] = []

        def _flush_bucket() -> None:
            if not bucket:
                return
            s_ms = int(bucket[0].get("start_ms") or 0)
            e_ms = max(int(w.get("end_ms") or w.get("start_ms") or s_ms) for w in bucket)
            raw_clauses.append({
                "speaker": role,
                "start_ms": s_ms,
                "end_ms": max(s_ms + 30, e_ms),
                "start_word_id": str(bucket[0].get("id") or ""),
                "end_word_id": str(bucket[-1].get("id") or ""),
                "word_ids": [str(w.get("id") or "") for w in bucket if w.get("id")],
                "text": _join_words(bucket),
            })

        for w in stream:
            if bucket:
                prev = bucket[-1]
                prev_end = int(prev.get("end_ms") or prev.get("start_ms") or 0)
                cur_start = int(w.get("start_ms") or 0)
                gap = cur_start - prev_end
                prev_tok = str(prev.get("word") or "").strip()
                hit_sentence_end = len(bucket) >= 3 and bool(_SENTENCE_END_PUNCT_RE.search(prev_tok))
                hit_soft_limit = len(bucket) >= max(8, max_words_per_clause - 4) and bool(
                    _CLAUSE_BREAK_PUNCT_RE.search(prev_tok)
                )
                hit_hard_limit = len(bucket) >= max_words_per_clause
                if gap >= pause_split_ms or hit_sentence_end or hit_soft_limit or hit_hard_limit:
                    _flush_bucket()
                    bucket = []
            bucket.append(w)
        _flush_bucket()

    raw_clauses.sort(key=lambda c: (c["start_ms"], 0 if c["speaker"] == "host_a" else 1, c["end_ms"]))

    # Flag clauses that overlap with the opposite speaker by >= 80 ms so the editor knows when to spot-mute.
    clauses: list[dict[str, Any]] = []
    for idx, cl in enumerate(raw_clauses):
        other_role = "host_b" if cl["speaker"] == "host_a" else "host_a"
        ovl_ms = 0
        for ow in by_speaker[other_role]:
            os0 = int(ow.get("start_ms") or 0)
            oe0 = int(ow.get("end_ms") or os0)
            if os0 >= cl["end_ms"]:
                break
            if oe0 <= cl["start_ms"]:
                continue
            ovl_ms += max(0, min(cl["end_ms"], oe0) - max(cl["start_ms"], os0))
        clauses.append({
            "clause_id": f"c_{idx}",
            **cl,
            "overlaps_other": ovl_ms >= 80,
            "overlap_ms": ovl_ms,
        })

    # Compute merged speech intervals across both hosts to locate genuine mutual dead-air gaps.
    speech_intervals: list[list[int]] = []
    for w in ordered:
        s0 = int(w.get("start_ms") or 0)
        e0 = max(s0 + 30, int(w.get("end_ms") or (s0 + 100)))
        if speech_intervals and s0 <= speech_intervals[-1][1] + 60:
            speech_intervals[-1][1] = max(speech_intervals[-1][1], e0)
        else:
            speech_intervals.append([s0, e0])

    gaps: list[dict[str, Any]] = []
    if speech_intervals:
        # Leading dead air
        if speech_intervals[0][0] >= dead_air_gap_ms:
            gaps.append({
                "gap_id": f"g_{len(gaps)}",
                "start_ms": 0,
                "end_ms": speech_intervals[0][0],
                "duration_ms": speech_intervals[0][0],
                "position": "leading",
            })
        # Internal mutual silence gaps
        for i in range(len(speech_intervals) - 1):
            gs = speech_intervals[i][1]
            ge = speech_intervals[i + 1][0]
            if ge - gs >= dead_air_gap_ms:
                gaps.append({
                    "gap_id": f"g_{len(gaps)}",
                    "start_ms": gs,
                    "end_ms": ge,
                    "duration_ms": ge - gs,
                    "position": "internal",
                })
        # Trailing dead air
        trail = eff_dur_ms - speech_intervals[-1][1]
        if trail >= max(2000, dead_air_gap_ms):
            gaps.append({
                "gap_id": f"g_{len(gaps)}",
                "start_ms": speech_intervals[-1][1],
                "end_ms": eff_dur_ms,
                "duration_ms": trail,
                "position": "trailing",
            })

    return {"clauses": clauses, "gaps": gaps, "duration_ms": eff_dur_ms}


def build_refine_prompt(
    project: dict[str, Any],
    scene_index: int,
    *,
    clauses_data: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a compact, clause-indexed prompt for the AI Auto-Cut editor."""
    scene = resolve_scene_index(project, scene_index)
    words = scene.get("words") or []
    if not words:
        raise H3Error(
            f'Chapter "{scene["scene_id"]}" has no aligned words yet. Run Phase A · Align Words first.'
        )
    dur_samples = int(scene.get("duration_samples") or 0)
    dur_ms = int(round(dur_samples * 1000.0 / SAMPLE_RATE_NATIVE)) if dur_samples > 0 else 0
    seg = clauses_data if clauses_data is not None else build_scene_clauses(words, duration_ms=dur_ms)
    clauses = seg["clauses"]
    gaps = seg["gaps"]
    eff_dur_s = round(seg["duration_ms"] / 1000.0, 1)

    speakers = project.get("speakers") if isinstance(project.get("speakers"), dict) else {}
    name_a = str((speakers.get("host_a") or {}).get("name") or "Host A").strip()
    name_b = str((speakers.get("host_b") or {}).get("name") or "Host B").strip()

    lines: list[str] = [
        f"Episode: {project.get('title') or 'Untitled Podcast'}",
        f"Chapter: {scene['scene_id']} — {scene.get('title') or scene['scene_id']} ({eff_dur_s}s, target {scene.get('target_duration_s', 120)}s)",
        f"Hosts: host_a = {name_a}, host_b = {name_b}",
    ]

    beats = scene.get("display_script") or []
    if beats:
        lines.append("")
        lines.append("Planned chapter beats (keep at least one clean delivery of each beat):")
        for idx, b in enumerate(beats, start=1):
            who = name_b if b.get("speaker") == "host_b" else name_a
            cue = f" ({b['cue']})" if b.get("cue") else ""
            lines.append(f"{idx}. {who}{cue}: {b.get('text') or ''}")

    decision = scene.get("decision") if isinstance(scene.get("decision"), dict) else None
    if decision and decision.get("status"):
        flags = decision.get("flags") or []
        loop_txt = str(decision.get("repetition_sample") or "").strip()
        if flags or loop_txt:
            lines.append("")
            hint_parts = [f"score {decision.get('overall_score')}/100"]
            if flags:
                hint_parts.append("flags: " + ", ".join(str(f) for f in flags[:6]))
            if loop_txt:
                hint_parts.append(f'repeated phrase hint: "{loop_txt[:120]}"')
            lines.append("Prior QC signal: " + " | ".join(hint_parts))

    # Interleave clauses and dead-air gaps chronologically so the editor reads the true pacing.
    timeline_items: list[tuple[int, int, str]] = []
    for cl in clauses:
        who_tag = f"{cl['speaker']} ({name_b if cl['speaker'] == 'host_b' else name_a})"
        ovl_tag = " [OVERLAP]" if cl["overlaps_other"] else ""
        s_sec = cl["start_ms"] / 1000.0
        e_sec = cl["end_ms"] / 1000.0
        timeline_items.append((
            cl["start_ms"],
            0,
            f"{cl['clause_id']} [{who_tag} @ {s_sec:.1f}s-{e_sec:.1f}s | {cl['start_word_id']}..{cl['end_word_id']}]{ovl_tag}: {cl['text']}",
        ))
    for g in gaps:
        s_sec = g["start_ms"] / 1000.0
        e_sec = g["end_ms"] / 1000.0
        d_sec = g["duration_ms"] / 1000.0
        timeline_items.append((
            g["start_ms"],
            1,
            f"{g['gap_id']} [DEAD_AIR {g['position']} @ {s_sec:.1f}s-{e_sec:.1f}s | {d_sec:.1f}s silence]",
        ))
    timeline_items.sort(key=lambda item: (item[0], item[1]))

    lines.append("")
    lines.append("Isolated dual-stem transcript timeline:")
    lines.extend(line for _, _, line in timeline_items)

    user_block = "\n".join(lines).strip()
    return f"{REFINE_SYSTEM_PROMPT}\n\n---\n\n{user_block}", seg


def _other_host_overlap_ms(
    words: Sequence[dict[str, Any]],
    *,
    other_role: str,
    start_ms: int,
    end_ms: int,
    excluded_word_ids: set[str],
) -> int:
    ovl = 0
    for w in words:
        if w.get("speaker") != other_role:
            continue
        wid = str(w.get("id") or "")
        if wid and wid in excluded_word_ids:
            continue
        s0 = int(w.get("start_ms") or 0)
        e0 = int(w.get("end_ms") or s0)
        if e0 <= start_ms or s0 >= end_ms:
            continue
        ovl += max(0, min(end_ms, e0) - max(start_ms, s0))
    return ovl


def parse_refine_reply(
    raw_text: str,
    scene: dict[str, Any],
    clauses_data: dict[str, Any],
) -> dict[str, Any]:
    """Validate and resolve LLM-proposed cuts into safe, exact word/millisecond operations."""
    data = planner._extract_json_object(raw_text)
    raw_cuts = data.get("cuts")
    if raw_cuts is None:
        raw_cuts = []
    if not isinstance(raw_cuts, list):
        raise H3Error('The AI Auto-Cut JSON reply must include a "cuts" list.')

    summary = " ".join(str(data.get("summary") or "").split()).strip()[:280]
    words = [w for w in (scene.get("words") or []) if isinstance(w, dict)]
    word_by_id = {str(w.get("id") or ""): w for w in words if w.get("id")}
    clause_by_id = {c["clause_id"]: c for c in (clauses_data.get("clauses") or [])}
    gap_by_id = {g["gap_id"]: g for g in (clauses_data.get("gaps") or [])}
    dur_ms = max(1, int(clauses_data.get("duration_ms") or 0))

    # First pass: collect all targeted word IDs per speaker so we know which overlapping speech is also being cut.
    resolved_raw: list[dict[str, Any]] = []
    for item in raw_cuts:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "delete_both").strip().lower()
        if action in {"cut", "delete", "remove", "cut_both"}:
            action = "delete_both"
        elif action in {"mute", "mute_speaker", "silence_host"}:
            action = "mute_host"
        elif action in {"silence", "trim", "trim_gap"}:
            action = "trim_silence"
        if action not in REFINE_ACTIONS:
            continue

        category = str(item.get("category") or "repetition").strip().lower()
        if category not in REFINE_CATEGORIES:
            category = "dead_air" if action == "trim_silence" else "repetition"
        reason = " ".join(str(item.get("reason") or "").split()).strip()[:220]

        if action == "trim_silence":
            gid = str(item.get("gap_id") or "").strip()
            gap = gap_by_id.get(gid)
            if gap is None:
                continue
            keep_ms = int(round(clamp(float(item.get("keep_ms") or DEFAULT_TRIM_KEEP_MS), 250.0, 900.0)))
            if gap["position"] == "leading":
                cut_s = 0
                cut_e = max(0, gap["end_ms"] - keep_ms)
            elif gap["position"] == "trailing":
                cut_s = min(dur_ms, gap["start_ms"] + keep_ms)
                cut_e = dur_ms
            else:
                half = keep_ms // 2
                cut_s = gap["start_ms"] + half
                cut_e = gap["end_ms"] - (keep_ms - half)
            if cut_e - cut_s < 350:
                continue
            resolved_raw.append({
                "action": "delete_both",
                "speaker": "both",
                "start_ms": cut_s,
                "end_ms": cut_e,
                "category": "dead_air",
                "reason": reason or f"Trim {gap['duration_ms'] / 1000.0:.1f}s dead-air pause to {keep_ms}ms.",
                "text": f"[Dead air · {gap['duration_ms'] / 1000.0:.1f}s → {keep_ms / 1000.0:.2f}s]",
                "word_ids": [],
                "clause_ids": [],
                "is_silence_trim": True,
            })
            continue

        # Clause-based or word-ID-based cut/mute
        matched_clauses: list[dict[str, Any]] = []
        raw_cids = item.get("clause_ids")
        if isinstance(raw_cids, str) and raw_cids.strip():
            raw_cids = [raw_cids.strip()]
        if isinstance(raw_cids, list):
            for cid in raw_cids:
                cl = clause_by_id.get(str(cid).strip())
                if cl is not None and cl not in matched_clauses:
                    matched_clauses.append(cl)
        if not matched_clauses and item.get("clause_id"):
            cl = clause_by_id.get(str(item.get("clause_id")).strip())
            if cl is not None:
                matched_clauses.append(cl)

        if matched_clauses:
            matched_clauses.sort(key=lambda c: c["start_ms"])
            cut_s = min(c["start_ms"] for c in matched_clauses)
            cut_e = max(c["end_ms"] for c in matched_clauses)
            wids: list[str] = []
            for c in matched_clauses:
                wids.extend(c["word_ids"])
            speakers_in_cut = {c["speaker"] for c in matched_clauses}
            snippet = " / ".join(c["text"] for c in matched_clauses if c["text"])[:220]
            cids_used = [c["clause_id"] for c in matched_clauses]
        else:
            sw = word_by_id.get(str(item.get("start_word_id") or "").strip())
            ew = word_by_id.get(str(item.get("end_word_id") or "").strip())
            if sw is not None and ew is not None:
                cut_s = min(int(sw["start_ms"]), int(ew["start_ms"]))
                cut_e = max(int(sw["end_ms"]), int(ew["end_ms"]))
                spk_filter = str(item.get("speaker") or "").strip().lower()
                picked = [
                    w for w in words
                    if int(w["start_ms"]) >= cut_s
                    and int(w["end_ms"]) <= cut_e
                    and (spk_filter not in {"host_a", "host_b"} or w["speaker"] == spk_filter)
                ]
                wids = [str(w["id"]) for w in picked if w.get("id")]
                speakers_in_cut = {w["speaker"] for w in picked}
                snippet = _join_words(picked)[:220]
                cids_used = []
            else:
                continue

        if cut_e - cut_s < MIN_CUT_SPAN_MS:
            continue

        req_speaker = str(item.get("speaker") or "").strip().lower()
        if action == "mute_host":
            if req_speaker not in {"host_a", "host_b"}:
                if len(speakers_in_cut) == 1:
                    req_speaker = next(iter(speakers_in_cut))
                else:
                    action = "delete_both"
                    req_speaker = "both"
        else:
            req_speaker = "both"

        resolved_raw.append({
            "action": action,
            "speaker": req_speaker,
            "start_ms": max(0, cut_s),
            "end_ms": min(dur_ms, cut_e),
            "category": category,
            "reason": reason or "Remove redundant or broken segment.",
            "text": snippet,
            "word_ids": wids,
            "clause_ids": cids_used,
            "speakers_in_cut": speakers_in_cut,
            "is_silence_trim": False,
        })

    # Second pass: protect overlapping clean speech from the opposite host.
    all_targeted_wids: set[str] = set()
    for r in resolved_raw:
        all_targeted_wids.update(r["word_ids"])

    safe_cuts: list[dict[str, Any]] = []
    for r in resolved_raw:
        action = r["action"]
        speaker = r["speaker"]
        spks = r.get("speakers_in_cut") or set()
        if action == "delete_both" and not r.get("is_silence_trim") and len(spks) == 1:
            only_spk = next(iter(spks))
            other_spk = "host_b" if only_spk == "host_a" else "host_a"
            ovl = _other_host_overlap_ms(
                words,
                other_role=other_spk,
                start_ms=r["start_ms"],
                end_ms=r["end_ms"],
                excluded_word_ids=all_targeted_wids,
            )
            if ovl >= 150:
                action = "mute_host"
                speaker = only_spk
        safe_cuts.append({
            "action": action,
            "speaker": speaker,
            "start_ms": r["start_ms"],
            "end_ms": r["end_ms"],
            "category": r["category"],
            "reason": r["reason"],
            "text": r["text"],
            "word_ids": r["word_ids"],
            "clause_ids": r["clause_ids"],
        })

    # Sort chronologically and deduplicate/merge overlapping cuts of the same type.
    safe_cuts.sort(key=lambda c: (c["start_ms"], c["end_ms"]))
    merged: list[dict[str, Any]] = []
    for c in safe_cuts:
        if (
            merged
            and merged[-1]["action"] == c["action"]
            and merged[-1]["speaker"] == c["speaker"]
            and c["start_ms"] <= merged[-1]["end_ms"] + 120
        ):
            prev = merged[-1]
            prev["end_ms"] = max(prev["end_ms"], c["end_ms"])
            prev["word_ids"] = list(dict.fromkeys([*prev["word_ids"], *c["word_ids"]]))
            prev["clause_ids"] = list(dict.fromkeys([*prev["clause_ids"], *c["clause_ids"]]))
            if c["text"] and c["text"] not in prev["text"]:
                prev["text"] = f"{prev['text']} / {c['text']}"[:240]
            if c["reason"] and c["reason"] not in prev["reason"]:
                prev["reason"] = f"{prev['reason']} {c['reason']}"[:240]
        else:
            merged.append(dict(c))

    # Enforce safety ceiling: never allow `delete_both` cuts to remove > 60% of chapter duration.
    max_removable_ms = max(0, min(int(dur_ms * MAX_CUT_RATIO), dur_ms - int(MIN_SURVIVING_SECONDS * 1000)))
    total_removed_ms = 0
    final_cuts: list[dict[str, Any]] = []
    truncated = False
    for c in merged:
        span_ms = max(0, c["end_ms"] - c["start_ms"])
        if span_ms < MIN_CUT_SPAN_MS:
            continue
        if c["action"] == "delete_both":
            if total_removed_ms + span_ms > max_removable_ms:
                truncated = True
                continue
            total_removed_ms += span_ms
        final_cuts.append({
            "cut_id": f"cut_{len(final_cuts) + 1:02d}",
            "enabled": True,
            "action": c["action"],
            "speaker": c["speaker"],
            "start_ms": c["start_ms"],
            "end_ms": c["end_ms"],
            "duration_ms": span_ms,
            "category": c["category"],
            "reason": c["reason"],
            "text": c["text"],
            "word_ids": c["word_ids"],
            "clause_ids": c["clause_ids"],
        })

    if not summary:
        if final_cuts:
            summary = f"Found {len(final_cuts)} suggested edit(s) saving ~{total_removed_ms / 1000.0:.1f}s."
        else:
            summary = "Chapter looks clean — no repeats or broken segments detected."
    if truncated:
        summary = f"{summary} (Capped at {int(MAX_CUT_RATIO * 100)}% max duration reduction for safety.)"

    return {
        "scene_id": scene["scene_id"],
        "summary": summary,
        "cuts": final_cuts,
        "original_duration_s": round(dur_ms / 1000.0, 2),
        "removed_s": round(total_removed_ms / 1000.0, 2),
        "estimated_duration_s": round(max(0.0, (dur_ms - total_removed_ms) / 1000.0), 2),
        "clause_count": len(clauses_data.get("clauses") or []),
        "gap_count": len(clauses_data.get("gaps") or []),
    }


def propose_scene_cuts(
    project: dict[str, Any],
    scene_index: int,
    *,
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> dict[str, Any]:
    """Run the configured LLM editor on an aligned chapter and return validated cut proposals."""
    scene = resolve_scene_index(project, scene_index)
    full_prompt, clauses_data = build_refine_prompt(project, scene_index)
    est_tokens = planner.estimate_prompt_tokens(full_prompt)
    raw_reply, status = planner._request_plan(
        full_prompt,
        target=f"Podcast AI Auto-Cut ({scene['scene_id']})",
        system_prompt=REFINE_SYSTEM_PROMPT,
        temperature=0.2,
        writer_backend=writer_backend,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
    )
    parsed = parse_refine_reply(raw_reply, scene, clauses_data)
    parsed["estimated_tokens"] = est_tokens
    parsed["llm_status"] = status
    return parsed


# ---------------------------------------------------------------------------
# Sample-locked dual-stem audio splicing & metadata synchronization
# ---------------------------------------------------------------------------


def _snap_to_quietest_sample(
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    target_sample: int,
    *,
    lo_sample: int,
    hi_sample: int,
    win_ms: float = 10.0,
) -> int:
    """Find the lowest-energy valley sample within `[lo_sample, hi_sample]` around `target_sample`."""
    n = min(len(stem_a), len(stem_b))
    lo = max(0, min(n, int(lo_sample)))
    hi = max(lo, min(n, int(hi_sample)))
    tgt = max(lo, min(hi, int(target_sample)))
    if hi - lo < 48:
        return tgt
    win = max(16, int(round(win_ms * SAMPLE_RATE_NATIVE / 1000.0)))
    step = max(16, win // 2)
    best_pos = tgt
    best_score = float("inf")
    # Small bias toward staying near target_sample when energy is flat silence.
    for pos in range(lo, hi - win + 1, step):
        seg_a = stem_a[pos : pos + win]
        seg_b = stem_b[pos : pos + win]
        energy = float(np.sqrt(np.mean(seg_a * seg_a + seg_b * seg_b)))
        center = pos + win // 2
        dist_bias = abs(center - tgt) / float(max(1, hi - lo)) * 1e-4
        score = energy + dist_bias
        if score < best_score:
            best_score = score
            best_pos = center
    return max(lo, min(hi, best_pos))


def _apply_spot_mute(
    stem: np.ndarray,
    start_sample: int,
    end_sample: int,
    *,
    fade_ms: float = 22.0,
) -> None:
    """In-place smooth cosine mute of `[start_sample, end_sample]` on a single host stem."""
    n = len(stem)
    s0 = max(0, min(n, int(start_sample)))
    s1 = max(s0, min(n, int(end_sample)))
    span = s1 - s0
    if span <= 4:
        return
    fade = min(span // 3, max(4, int(round(fade_ms * SAMPLE_RATE_NATIVE / 1000.0))))
    env = np.zeros(span, dtype=np.float32)
    if fade > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
        env[:fade] = ramp_out
        env[-fade:] = ramp_in
    stem[s0:s1] *= env


def _splice_dual_stems(
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    delete_ranges_samples: Sequence[tuple[int, int]],
    kept_words: Sequence[dict[str, Any]],
    *,
    xfade_ms: float = 28.0,
    min_join_gap_ms: float = 120.0,
    bridge_pad_ms: float = 140.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Splice both stems synchronously across `delete_ranges_samples` with cosine crossfades or breath bridges.

    Returns `(new_a, new_b, segment_map)` where each entry in `segment_map` is
    `(orig_start_sample, orig_end_sample, new_start_sample)` for exact timestamp remapping.
    """
    total = min(len(stem_a), len(stem_b))
    if not delete_ranges_samples:
        return stem_a[:total].copy(), stem_b[:total].copy(), [(0, total, 0)]

    # Build complement kept intervals.
    kept_segs: list[tuple[int, int]] = []
    cursor = 0
    for d0, d1 in delete_ranges_samples:
        d0_c = max(cursor, min(total, int(d0)))
        d1_c = max(d0_c, min(total, int(d1)))
        if d0_c > cursor:
            kept_segs.append((cursor, d0_c))
        cursor = max(cursor, d1_c)
    if cursor < total:
        kept_segs.append((cursor, total))

    if not kept_segs:
        raise H3Error("Selected cuts would remove the entire chapter; uncheck at least one cut.")

    xfade_default = max(16, int(round(xfade_ms * SAMPLE_RATE_NATIVE / 1000.0)))
    min_gap_samples = int(round(min_join_gap_ms * SAMPLE_RATE_NATIVE / 1000.0))
    bridge_samples = int(round(bridge_pad_ms * SAMPLE_RATE_NATIVE / 1000.0))
    edge_fade = max(16, int(round(22.0 * SAMPLE_RATE_NATIVE / 1000.0)))

    # Pre-index kept word sample bounds so we know whether two adjacent kept segments would feel slammed together.
    word_bounds = [
        (
            int(round(int(w.get("start_ms") or 0) * SAMPLE_RATE_NATIVE / 1000.0)),
            int(round(int(w.get("end_ms") or 0) * SAMPLE_RATE_NATIVE / 1000.0)),
        )
        for w in kept_words
    ]

    out_a = stem_a[kept_segs[0][0] : kept_segs[0][1]].copy()
    out_b = stem_b[kept_segs[0][0] : kept_segs[0][1]].copy()
    seg_map: list[tuple[int, int, int]] = [(kept_segs[0][0], kept_segs[0][1], 0)]

    for prev_seg, cur_seg in zip(kept_segs, kept_segs[1:]):
        seg_a = stem_a[cur_seg[0] : cur_seg[1]].copy()
        seg_b = stem_b[cur_seg[0] : cur_seg[1]].copy()
        if len(seg_a) == 0:
            continue

        # Measure existing quiet margin at right edge of prev_seg and left edge of cur_seg.
        prev_last_word_end = max((we for ws, we in word_bounds if ws >= prev_seg[0] and we <= prev_seg[1] + 960), default=prev_seg[0])
        next_first_word_start = min((ws for ws, we in word_bounds if ws >= cur_seg[0] - 960 and ws < cur_seg[1]), default=cur_seg[1])
        tail_margin = max(0, prev_seg[1] - prev_last_word_end)
        head_margin = max(0, next_first_word_start - cur_seg[0])

        if tail_margin + head_margin < min_gap_samples:
            # Too tight: fade out left tail, insert brief natural studio breath pad, fade in right head.
            fout = min(edge_fade, len(out_a) // 4)
            if fout > 1:
                r_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fout, dtype=np.float32)))
                out_a[-fout:] *= r_out
                out_b[-fout:] *= r_out
            fin = min(edge_fade, len(seg_a) // 4)
            if fin > 1:
                r_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fin, dtype=np.float32)))
                seg_a[:fin] *= r_in
                seg_b[:fin] *= r_in
            pad = np.zeros(bridge_samples, dtype=np.float32)
            new_start = len(out_a) + bridge_samples
            out_a = np.concatenate([out_a, pad, seg_a])
            out_b = np.concatenate([out_b, pad, seg_b])
            seg_map.append((cur_seg[0], cur_seg[1], new_start))
        else:
            # Plenty of natural air: overlap with symmetric cosine crossfade.
            xf = min(xfade_default, len(out_a) // 4, len(seg_a) // 4)
            if xf > 1:
                ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf, dtype=np.float32)))
                ramp_out = 1.0 - ramp_in
                out_a[-xf:] = out_a[-xf:] * ramp_out + seg_a[:xf] * ramp_in
                out_b[-xf:] = out_b[-xf:] * ramp_out + seg_b[:xf] * ramp_in
                new_start = len(out_a) - xf
                out_a = np.concatenate([out_a, seg_a[xf:]])
                out_b = np.concatenate([out_b, seg_b[xf:]])
                seg_map.append((cur_seg[0], cur_seg[1], new_start))
            else:
                new_start = len(out_a)
                out_a = np.concatenate([out_a, seg_a])
                out_b = np.concatenate([out_b, seg_b])
                seg_map.append((cur_seg[0], cur_seg[1], new_start))

    return out_a.astype(np.float32), out_b.astype(np.float32), seg_map


def _map_old_sample(old_sample: int, seg_map: Sequence[tuple[int, int, int]]) -> int:
    """Map an original sample index into the spliced timeline using `seg_map`."""
    if not seg_map:
        return max(0, int(old_sample))
    for orig_s, orig_e, new_s in seg_map:
        if old_sample < orig_s:
            return new_s
        if orig_s <= old_sample <= orig_e:
            return new_s + (old_sample - orig_s)
    last_orig_s, last_orig_e, last_new_s = seg_map[-1]
    return last_new_s + (last_orig_e - last_orig_s)


def apply_scene_cuts(
    project: dict[str, Any],
    project_dir: Path,
    scene_index: int,
    cuts: Sequence[dict[str, Any]],
    *,
    summary: str = "",
) -> dict[str, Any]:
    """Non-destructively splice Host A & Host B stems, remap words & SFX anchors, and archive raw backup."""
    scene = resolve_scene_index(project, scene_index)
    sid = scene["scene_id"]
    wav_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
    wav_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
    if not (wav_a.is_file() and wav_b.is_file()):
        raise H3Error(f'Render dual-stem audio for "{sid}" before applying AI Auto-Cut.')

    raw_a = load_mono_24k(wav_a)
    raw_b = load_mono_24k(wav_b)
    total_samples = max(len(raw_a), len(raw_b))
    if total_samples <= 0:
        raise H3Error(f'Chapter "{sid}" audio stems are empty.')
    if len(raw_a) < total_samples:
        raw_a = np.pad(raw_a, (0, total_samples - len(raw_a)))
    if len(raw_b) < total_samples:
        raw_b = np.pad(raw_b, (0, total_samples - len(raw_b)))
    orig_dur_ms = int(round(total_samples * 1000.0 / SAMPLE_RATE_NATIVE))

    # Filter enabled cuts and normalize fields.
    active_cuts: list[dict[str, Any]] = []
    for item in cuts or []:
        if not isinstance(item, dict):
            continue
        if item.get("enabled") is False:
            continue
        action = str(item.get("action") or "delete_both").strip().lower()
        if action == "trim_silence":
            action = "delete_both"
        if action not in {"delete_both", "mute_host"}:
            continue
        s_ms = max(0, int(round(float(item.get("start_ms") or 0))))
        e_ms = min(orig_dur_ms, int(round(float(item.get("end_ms") or 0))))
        if e_ms - s_ms < 80:
            continue
        spk = str(item.get("speaker") or "both").strip().lower()
        if action == "mute_host" and spk not in {"host_a", "host_b"}:
            continue
        active_cuts.append({
            "action": action,
            "speaker": spk if action == "mute_host" else "both",
            "start_ms": s_ms,
            "end_ms": e_ms,
            "category": str(item.get("category") or "repetition").strip().lower(),
            "reason": str(item.get("reason") or "").strip(),
        })

    if not active_cuts:
        raise H3Error("Select at least one cut to apply.")

    mute_cuts = [c for c in active_cuts if c["action"] == "mute_host"]
    raw_deletes = sorted(
        [(c["start_ms"], c["end_ms"]) for c in active_cuts if c["action"] == "delete_both"],
        key=lambda r: (r[0], r[1]),
    )
    # Merge overlapping delete ranges.
    merged_deletes: list[tuple[int, int]] = []
    for s_ms, e_ms in raw_deletes:
        if merged_deletes and s_ms <= merged_deletes[-1][1] + 80:
            merged_deletes[-1] = (merged_deletes[-1][0], max(merged_deletes[-1][1], e_ms))
        else:
            merged_deletes.append((s_ms, e_ms))

    # Enforce hard safety limit on total deletion.
    total_del_ms = sum(e - s for s, e in merged_deletes)
    if orig_dur_ms - total_del_ms < int(MIN_SURVIVING_SECONDS * 1000):
        raise H3Error(
            f"Selected cuts would leave less than {MIN_SURVIVING_SECONDS:.0f}s of audio. Uncheck some cuts and retry."
        )

    old_words = [dict(w) for w in (scene.get("words") or []) if isinstance(w, dict)]
    old_word_mid_ms = {
        str(w.get("id") or ""): (int(w.get("start_ms") or 0) + int(w.get("end_ms") or 0)) // 2
        for w in old_words
        if w.get("id")
    }

    # Determine which words survive mute_host and delete_both.
    surviving_words: list[dict[str, Any]] = []
    for w in old_words:
        w_s = int(w.get("start_ms") or 0)
        w_e = int(w.get("end_ms") or w_s)
        w_mid = (w_s + w_e) // 2
        w_spk = str(w.get("speaker") or "host_a")
        removed = False
        for mc in mute_cuts:
            if mc["speaker"] == w_spk and mc["start_ms"] <= w_mid <= mc["end_ms"]:
                removed = True
                break
        if not removed:
            for d_s, d_e in merged_deletes:
                if d_s <= w_mid <= d_e:
                    removed = True
                    break
        if not removed:
            surviving_words.append(w)

    # Archive the original unedited take BEFORE touching active stems on disk!
    archived = archive_current_scene_take(project_dir, scene, label="Pre-cut raw")
    backup_take_id = archived["take_id"] if archived else ""

    work_a = raw_a.copy()
    work_b = raw_b.copy()

    # Step 1: Apply single-host spot mutes with protection for neighboring kept words of that speaker.
    for mc in mute_cuts:
        spk = mc["speaker"]
        spk_kept = [w for w in surviving_words if w.get("speaker") == spk]
        prev_end = max((int(w["end_ms"]) for w in spk_kept if int(w["end_ms"]) <= mc["start_ms"] + 30), default=0)
        next_start = min((int(w["start_ms"]) for w in spk_kept if int(w["start_ms"]) >= mc["end_ms"] - 30), default=orig_dur_ms)
        safe_s_ms = max(prev_end + 15, mc["start_ms"] - 20) if prev_end > 0 else max(0, mc["start_ms"] - 20)
        safe_e_ms = min(next_start - 15, mc["end_ms"] + 20) if next_start < orig_dur_ms else min(orig_dur_ms, mc["end_ms"] + 20)
        if safe_e_ms <= safe_s_ms + 30:
            safe_s_ms, safe_e_ms = mc["start_ms"], mc["end_ms"]
        s0 = int(round(safe_s_ms * SAMPLE_RATE_NATIVE / 1000.0))
        s1 = int(round(safe_e_ms * SAMPLE_RATE_NATIVE / 1000.0))
        _apply_spot_mute(work_a if spk == "host_a" else work_b, s0, s1)

    # Step 2: Snap delete_both boundaries to quietest valleys while protecting neighboring kept words on BOTH stems.
    delete_samples: list[tuple[int, int]] = []
    for d_s_ms, d_e_ms in merged_deletes:
        prev_end = max((int(w["end_ms"]) for w in surviving_words if int(w["end_ms"]) <= d_s_ms + 40), default=0)
        next_start = min((int(w["start_ms"]) for w in surviving_words if int(w["start_ms"]) >= d_e_ms - 40), default=orig_dur_ms)

        # Keep breath cushion after previous word and before next word when space allows.
        lo_s_ms = (prev_end + 35) if prev_end > 0 else 0
        hi_s_ms = min(d_e_ms - 40, d_s_ms + 55)
        tgt_s_ms = max(lo_s_ms, min(hi_s_ms, d_s_ms - 15)) if lo_s_ms <= hi_s_ms else d_s_ms

        lo_e_ms = max(d_s_ms + 40, d_e_ms - 55)
        hi_e_ms = (next_start - 30) if next_start < orig_dur_ms else orig_dur_ms
        tgt_e_ms = max(lo_e_ms, min(hi_e_ms, d_e_ms + 15)) if lo_e_ms <= hi_e_ms else d_e_ms

        s0 = _snap_to_quietest_sample(
            work_a,
            work_b,
            int(round(tgt_s_ms * SAMPLE_RATE_NATIVE / 1000.0)),
            lo_sample=int(round(min(lo_s_ms, tgt_s_ms) * SAMPLE_RATE_NATIVE / 1000.0)),
            hi_sample=int(round(max(hi_s_ms, tgt_s_ms) * SAMPLE_RATE_NATIVE / 1000.0)),
        )
        s1 = _snap_to_quietest_sample(
            work_a,
            work_b,
            int(round(tgt_e_ms * SAMPLE_RATE_NATIVE / 1000.0)),
            lo_sample=int(round(min(lo_e_ms, tgt_e_ms) * SAMPLE_RATE_NATIVE / 1000.0)),
            hi_sample=int(round(max(hi_e_ms, tgt_e_ms) * SAMPLE_RATE_NATIVE / 1000.0)),
        )
        if s1 - s0 >= int(0.06 * SAMPLE_RATE_NATIVE):
            delete_samples.append((s0, s1))

    new_a, new_b, seg_map = _splice_dual_stems(work_a, work_b, delete_samples, surviving_words)

    # Quantize final length to FRAME_SAMPLES (7.5 Hz boundary) with tiny trailing fade-to-zero.
    raw_len = max(len(new_a), len(new_b))
    frames = max(1, int(math.ceil(raw_len / float(FRAME_SAMPLES))))
    quant_len = frames * FRAME_SAMPLES
    if len(new_a) < quant_len:
        new_a = np.pad(new_a, (0, quant_len - len(new_a)))
    if len(new_b) < quant_len:
        new_b = np.pad(new_b, (0, quant_len - len(new_b)))
    new_a = new_a[:quant_len]
    new_b = new_b[:quant_len]

    # Gentle 15 ms tail fade at the very end of the chapter to guarantee zero DC click.
    tail_f = min(int(round(0.015 * SAMPLE_RATE_NATIVE)), quant_len // 8)
    if tail_f > 1:
        r_end = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, tail_f, dtype=np.float32)))
        new_a[-tail_f:] *= r_end
        new_b[-tail_f:] *= r_end

    # Write refined stems cleanly to disk.
    pcm.write_wav(np.clip(new_a, -0.98, 0.98), SAMPLE_RATE_NATIVE, wav_a)
    pcm.write_wav(np.clip(new_b, -0.98, 0.98), SAMPLE_RATE_NATIVE, wav_b)

    # Remap surviving words cleanly to the new timeline & re-index w_0..w_{K-1}.
    new_dur_ms = int(round(quant_len * 1000.0 / SAMPLE_RATE_NATIVE))
    remapped_entries: list[tuple[str, dict[str, Any]]] = []
    for w in surviving_words:
        old_id = str(w.get("id") or "")
        old_s_samp = int(round(int(w.get("start_ms") or 0) * SAMPLE_RATE_NATIVE / 1000.0))
        old_e_samp = int(round(int(w.get("end_ms") or 0) * SAMPLE_RATE_NATIVE / 1000.0))
        new_s_ms = max(0, min(new_dur_ms, int(round(_map_old_sample(old_s_samp, seg_map) * 1000.0 / SAMPLE_RATE_NATIVE))))
        new_e_ms = max(new_s_ms + 30, min(new_dur_ms, int(round(_map_old_sample(old_e_samp, seg_map) * 1000.0 / SAMPLE_RATE_NATIVE))))
        remapped_entries.append((
            old_id,
            {
                "speaker": w["speaker"],
                "word": w["word"],
                "start_ms": new_s_ms,
                "end_ms": new_e_ms,
            },
        ))
    remapped_entries.sort(key=lambda pair: (pair[1]["start_ms"], 0 if pair[1]["speaker"] == "host_a" else 1))

    old_to_new_id: dict[str, str] = {}
    new_words: list[dict[str, Any]] = []
    for idx, (old_id, entry) in enumerate(remapped_entries):
        new_id = f"w_{idx}"
        if old_id:
            old_to_new_id[old_id] = new_id
        new_words.append({"id": new_id, **entry})

    # Remap existing Track 3 SFX cues to surviving word IDs so nothing detaches!
    if new_words and scene.get("sfx_cues"):
        for cue in scene["sfx_cues"]:
            old_anchor = str(cue.get("anchor_word_id") or "")
            if old_anchor in old_to_new_id:
                cue["anchor_word_id"] = old_to_new_id[old_anchor]
            elif old_anchor in old_word_mid_ms:
                old_samp = int(round(old_word_mid_ms[old_anchor] * SAMPLE_RATE_NATIVE / 1000.0))
                mapped_ms = int(round(_map_old_sample(old_samp, seg_map) * 1000.0 / SAMPLE_RATE_NATIVE))
                nearest = min(new_words, key=lambda nw: abs(int(nw["start_ms"]) - mapped_ms))
                cue["anchor_word_id"] = nearest["id"]
            else:
                cue["anchor_word_id"] = new_words[0]["id"]

    # Update chapter metadata cleanly (including fresh aligned_stems_sig so ASR does not need re-running).
    scene["duration_samples"] = quant_len
    scene["words"] = new_words
    scene["aligned_stems_sig"] = scene_stems_signature(project_dir, scene)
    scene["render_transcript"] = {
        "host_a": _join_words([w for w in new_words if w["speaker"] == "host_a"])[:4000],
        "host_b": _join_words([w for w in new_words if w["speaker"] == "host_b"])[:4000],
    }
    scene.pop("decision", None)
    scene["needs_retake"] = False

    orig_s = round(total_samples / float(SAMPLE_RATE_NATIVE), 2)
    refined_s = round(quant_len / float(SAMPLE_RATE_NATIVE), 2)
    removed_s = round(max(0.0, orig_s - refined_s), 2)
    refine_meta: dict[str, Any] = {
        "applied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backup_take_id": backup_take_id,
        "cuts_applied": len(active_cuts),
        "muted_spans": len(mute_cuts),
        "deleted_spans": len(delete_samples),
        "original_duration_s": orig_s,
        "refined_duration_s": refined_s,
        "removed_s": removed_s,
        "summary": (
            str(summary or "").strip()[:240]
            or f"Applied {len(active_cuts)} AI edit(s): {orig_s:.1f}s → {refined_s:.1f}s (-{removed_s:.1f}s)."
        ),
    }
    scene["last_refine"] = refine_meta

    # Re-composite Track 3 SFX on CPU immediately if any rendered SFX cues exist for this scene.
    if any(resolve_project_file(project_dir, c["file"]).is_file() for c in (scene.get("sfx_cues") or [])):
        post.composite_scene_sfx(project, project_dir, scene_index)

    return refine_meta
