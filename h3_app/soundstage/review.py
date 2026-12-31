"""Shared automated production review, validation, timestamped notes and export preflight.

Used by both the Soundstage web editor (Review mode + Export preflight) and the
Soundstage Workshop CLI (`validate` and `review`), so both surfaces report the
same findings, categories, timestamps and readiness gates.
"""
from __future__ import annotations

import hashlib
import re
import time as _time
from pathlib import Path
from typing import Any

from h3_app.errors import H3Error

MASK_FILENAME_RE = re.compile(r"^[\w-]+\.(?:jpg|jpeg|png)\.[0-9a-f]{32}\.region_\d+\.png$")
REVIEW_CATEGORIES = (
    "script",
    "cast",
    "audio",
    "visuals",
    "video",
    "hyperframes",
    "composition",
    "effects",
    "subtitles",
    "export",
)
APPROVAL_STATUSES = ("pending", "approved", "changes_requested")


def normalize_review_notes(raw: Any) -> list[dict[str, Any]]:
    """Return a clean list of persisted timestamped review notes."""
    if not isinstance(raw, list):
        return []
    notes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()[:500]
        if not text:
            continue
        nid = str(item.get("id") or f"note_{idx + 1}").strip()[:64]
        if not nid or nid in seen:
            nid = f"note_{len(notes) + 1}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:6]}"
        seen.add(nid)
        raw_time = item.get("time")
        try:
            ts = max(0.0, round(float(raw_time), 3)) if raw_time is not None else 0.0
        except (TypeError, ValueError):
            ts = 0.0
        cat = str(item.get("category") or "general").strip().lower()
        if cat not in (*REVIEW_CATEGORIES, "general"):
            cat = "general"
        status = str(item.get("status") or "open").strip().lower()
        if status not in ("open", "resolved"):
            status = "open"
        shot_id = str(item.get("shot_id") or "").strip() or None
        raw_shot = item.get("shot")
        shot = int(raw_shot) if isinstance(raw_shot, int) and raw_shot >= 0 else None
        try:
            created = float(item.get("created") or 0.0)
        except (TypeError, ValueError):
            created = 0.0
        notes.append({
            "id": nid,
            "time": ts,
            "shot": shot,
            "shot_id": shot_id,
            "category": cat,
            "text": text,
            "status": status,
            "created": created,
        })
    notes.sort(key=lambda n: (n["time"], n["created"], n["id"]))
    return notes


def normalize_review_ignored(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    return sorted({str(x).strip()[:120] for x in raw if str(x).strip()})


def normalize_review_approval(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"status": "pending", "note": "", "updated": None}
    status = str(raw.get("status") or "pending").strip().lower()
    if status not in APPROVAL_STATUSES:
        status = "pending"
    note = str(raw.get("note") or "").strip()[:300]
    raw_updated = raw.get("updated")
    try:
        updated = float(raw_updated) if raw_updated is not None else None
    except (TypeError, ValueError):
        updated = None
    return {"status": status, "note": note, "updated": updated}


def mutate_review_note(data: dict[str, Any], body: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply an add / toggle / delete operation to data['review_notes'] in-place."""
    action = str(body.get("action") or "add").strip().lower()
    notes = normalize_review_notes(data.get("review_notes"))
    if action == "add":
        text = str(body.get("text") or "").strip()[:500]
        if not text:
            raise H3Error("Enter a review note before saving.")
        try:
            ts = max(0.0, round(float(body.get("time") or 0.0), 3))
        except (TypeError, ValueError):
            ts = 0.0
        cat = str(body.get("category") or "general").strip().lower()
        if cat not in (*REVIEW_CATEGORIES, "general"):
            cat = "general"
        shot_id = str(body.get("shot_id") or "").strip() or None
        raw_shot = body.get("shot")
        shot = int(raw_shot) if isinstance(raw_shot, int) and raw_shot >= 0 else None
        now = _time.time()
        nid = f"n_{int(now * 1000)}_{hashlib.sha1(f'{ts}:{text}:{len(notes)}'.encode('utf-8')).hexdigest()[:6]}"
        notes.append({
            "id": nid,
            "time": ts,
            "shot": shot,
            "shot_id": shot_id,
            "category": cat,
            "text": text,
            "status": "open",
            "created": now,
        })
    elif action == "toggle":
        nid = str(body.get("id") or "").strip()
        target = next((n for n in notes if n["id"] == nid), None)
        if not target:
            raise H3Error("Review note not found.")
        target["status"] = "resolved" if target["status"] == "open" else "open"
    elif action == "delete":
        nid = str(body.get("id") or "").strip()
        before = len(notes)
        notes = [n for n in notes if n["id"] != nid]
        if len(notes) == before:
            raise H3Error("Review note not found.")
    else:
        raise H3Error("Unsupported review note action.")
    notes = normalize_review_notes(notes)
    data["review_notes"] = notes
    return notes


def mutate_review_ignored(data: dict[str, Any], issue_id: str, ignored: bool) -> list[str]:
    key = str(issue_id or "").strip()[:120]
    if not key:
        raise H3Error("Select a review warning to update.")
    current = set(normalize_review_ignored(data.get("review_ignored")))
    if ignored:
        current.add(key)
    else:
        current.discard(key)
    result = sorted(current)
    data["review_ignored"] = result
    return result


def mutate_review_approval(data: dict[str, Any], status: str, note: str = "") -> dict[str, Any]:
    clean = str(status or "").strip().lower()
    if clean not in APPROVAL_STATUSES:
        raise H3Error("Choose pending, approved, or changes_requested.")
    approval = {
        "status": clean,
        "note": str(note or "").strip()[:300],
        "updated": _time.time(),
    }
    data["review_approval"] = approval
    return approval


def check_staging(script: str, mode: str, errors: list[str], warnings: list[str]) -> None:
    """Find cues with no parallel speech sibling, even inside a scene with a bed."""
    from h3_app.drama3.serving.tree import (
        ParallelNode, SoundNode, has_drama3_sound_features, iter_speech_nodes, parse_drama3_tree,
    )
    from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED

    if re.search(r"</?together\b", script, re.I):
        errors.append("Together is a UI label. Put simultaneous speaker lines inside <parallel>.")
    if not has_drama3_sound_features(script):
        return
    if mode != DRAMA3_SCRIPT_ADVANCED:
        errors.append(f"Staging, pauses, sounds and speaker effects require script_mode={DRAMA3_SCRIPT_ADVANCED!r}.")
    unaccompanied: list[str] = []

    def visit(node: Any, covered: bool = False) -> None:
        if isinstance(node, SoundNode) and not covered:
            unaccompanied.append(node.name or node.description[:40])
        children = getattr(node, "children", ())
        branches = set()
        if isinstance(node, ParallelNode):
            branches = {i for i, child in enumerate(children) if iter_speech_nodes(child)}
        for i, child in enumerate(children):
            visit(child, covered or bool(branches - {i}))

    visit(parse_drama3_tree(script))
    if unaccompanied:
        warnings.append(
            f"{len(unaccompanied)} cue(s) without parallel speech: "
            + ", ".join(dict.fromkeys(unaccompanied))
            + ". Layer under dialogue unless an interlude was requested."
        )


def review_project(store: Any, runtime: Any, project_name: str) -> dict[str, Any]:
    """Run all automated Soundstage production checks and return a structured review report.

    Preserves exact `errors` and `warnings` string lists for CLI `validate` while
    also returning structured `issues`, `masks_effects`, persisted `notes`,
    `ignored`, `approval`, and `export_preflight`.
    """
    from h3_app.soundstage import effect_enhancement, visuals
    from h3_app.soundstage.cast import voices_without_sex
    from h3_app.soundstage.geometry import depth as effect_depth, inventory as effects_pass, normal as effect_normal
    from h3_app.soundstage.hyperframes import read_hyperframe_bundle, validate_hyperframe_html
    from h3_app.soundstage.lint import direction_share, lint_drama3_script, shallow_direction, under_directed
    from h3_app.soundstage.music_state import applied_music, music_mix_id
    from h3_app.soundstage.results import (
        latest_illustrated_video,
        planning_audio,
        result_settings,
        script_fingerprint,
    )
    from h3_app.soundstage.slots import SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE
    from h3_app.soundstage.visual_plan import compile_plan, mentions as plan_mentions, subjects as plan_subjects
    from h3_app.soundstage.visual_production import project_cues
    from h3_app.soundstage.visual_timing import preview_settings
    from h3_app.virtual_hosts import store as vh_store
    from h3_app.workflows.drama3 import names_to_tags, text_speakers, validate_drama3_text

    data, result_path_str = store.soundstage_project(project_name)
    ignored_set = set(normalize_review_ignored(data.get("review_ignored")))
    notes = normalize_review_notes(data.get("review_notes"))
    approval = normalize_review_approval(data.get("review_approval"))

    errors: list[str] = []
    warnings: list[str] = []
    issues: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add_issue(
        *,
        category: str,
        severity: str,
        screen: str,
        label: str,
        detail: str,
        code: str,
        shot: int | None = None,
        shot_id: str | None = None,
        time: float | None = None,
        action: str | None = None,
        record_validate: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> None:
        base_id = f"{category}:{shot_id or 'project'}:{code}"
        issue_id = base_id
        if issue_id in seen_ids:
            suffix = hashlib.sha1(detail.encode("utf-8")).hexdigest()[:6]
            issue_id = f"{base_id}:{suffix}"
        seen_ids.add(issue_id)
        is_ignored = severity == "warning" and issue_id in ignored_set
        item: dict[str, Any] = {
            "id": issue_id,
            "category": category,
            "severity": severity,
            "screen": screen,
            "shot": shot,
            "shot_id": shot_id,
            "time": round(float(time), 3) if time is not None else None,
            "label": label,
            "detail": detail,
            "action": action,
            "ignored": is_ignored,
        }
        if extra:
            item.update(extra)
        issues.append(item)
        if record_validate:
            if severity == "error":
                errors.append(detail)
            else:
                warnings.append(detail)

    masks_effects: dict[str, Any] = {
        "drawn_stills": 0,
        "depth_missing": 0,
        "normal_missing": 0,
        "layers_outdated": 0,
        "layers_missing": 0,
        "segmented": 0,
        "proposals": 0,
        "invalid_masks": 0,
        "invalid_stacks": 0,
        "flagged_shots": [],
    }
    flagged_by_shot: dict[str, dict[str, Any]] = {}

    def flag_effect_shot(shot_idx: int | None, sid: str, ts: float | None, reason: str) -> None:
        entry = flagged_by_shot.get(sid)
        if entry is None:
            entry = {"shot": shot_idx, "shot_id": sid, "time": round(float(ts), 3) if ts is not None else None, "reasons": []}
            flagged_by_shot[sid] = entry
        if reason not in entry["reasons"]:
            entry["reasons"].append(reason)

    script = str(data.get("text") or "").strip()
    if not script:
        add_issue(
            category="script",
            severity="error",
            screen="script",
            label="Script is empty",
            detail="Project script ('text') is empty.",
            code="empty_script",
            action="open_script",
        )
        return _finalize_report(
            project_name=project_name,
            errors=errors,
            warnings=warnings,
            issues=issues,
            masks_effects=masks_effects,
            notes=notes,
            ignored=sorted(ignored_set),
            approval=approval,
            has_speech=False,
            has_visuals=False,
            export_current=False,
        )

    # 1. Cast & voice definitions
    cast_entries: list[dict[str, Any]] = []
    slot_names: dict[int, str] = {}
    for idx in range(SOUNDSTAGE_VOICE_SLOTS):
        name = str(data.get(f"voice_{idx}_save_name") or "").strip()
        if not name:
            continue
        entry = {
            "speaker_id": idx,
            "name": name,
            "preset": str(data.get(f"voice_{idx}_preset") or "").strip(),
            "description": str(data.get(f"voice_{idx}_description") or "").strip(),
            "preview_text": str(data.get(f"voice_{idx}_preview_text") or "").strip(),
            "voice_file": str(data.get(f"voice_{idx}_voice_file") or data.get(f"voice_{idx}_audio") or "").strip(),
            "avatar_id": str(data.get(f"voice_{idx}_avatar_id") or "").strip(),
        }
        cast_entries.append(entry)
        slot_names[idx] = name

    # 2. Drama 3 script grammar, speaker-slot resolution & lint checks
    tagged_script = script
    try:
        tagged_script = names_to_tags(script, slot_names)
    except Exception as exc:
        add_issue(
            category="script",
            severity="error",
            screen="script",
            label="Speaker name mapping error",
            detail=f"Speaker name mapping error (names_to_tags): {exc}",
            code="names_to_tags",
            action="open_script",
        )
    try:
        validate_drama3_text(tagged_script, f"Project '{project_name}' script")
        st_errors: list[str] = []
        st_warnings: list[str] = []
        check_staging(tagged_script, data.get("script_mode") or "Basic", st_errors, st_warnings)
        for msg in st_errors:
            add_issue(category="script", severity="error", screen="script", label="Invalid staging tags", detail=msg, code="staging_mode", action="open_script")
        for msg in st_warnings:
            add_issue(category="script", severity="warning", screen="script", label="Unaccompanied sound cue", detail=msg, code="unaccompanied_sound", action="open_script")
    except Exception as exc:
        add_issue(
            category="script",
            severity="error",
            screen="script",
            label="Drama 3 syntax error",
            detail=f"Drama 3 script syntax error: {exc}",
            code="syntax",
            action="open_script",
        )

    unknown_line_speakers: list[str] = []
    for raw_ln in tagged_script.splitlines():
        s = raw_ln.strip()
        if not s or s.startswith("<") or s.startswith("[S"):
            continue
        m = re.match(r"^([^:<>]{1,40}):\s+\S", s)
        if m:
            sp_name = m.group(1).strip()
            if sp_name not in unknown_line_speakers:
                unknown_line_speakers.append(sp_name)
    if unknown_line_speakers:
        add_issue(
            category="script",
            severity="error",
            screen="cast",
            label="Speakers missing from cast",
            detail=f"Script uses speakers missing from cast slots: {unknown_line_speakers}",
            code="unknown_speakers",
            action="open_cast",
        )

    used_ids = text_speakers(tagged_script)
    missing_ids = sorted(i for i in used_ids if i not in slot_names)
    if missing_ids:
        add_issue(
            category="script",
            severity="error",
            screen="cast",
            label="Speaker IDs missing from cast",
            detail=f"Script uses speaker IDs missing from cast slots: {missing_ids}",
            code="missing_speaker_ids",
            action="open_cast",
        )

    _repaired, lint_notes = lint_drama3_script(script)
    if lint_notes:
        add_issue(
            category="script",
            severity="warning",
            screen="script",
            label=f"Script lint ({len(lint_notes)})",
            detail=f"Script lint suggestions ({len(lint_notes)}): " + "; ".join(lint_notes[:4]),
            code="lint",
            action="open_script",
        )
    directed_cnt, total_lines = direction_share(tagged_script)
    if total_lines == 0:
        add_issue(
            category="script",
            severity="error",
            screen="script",
            label="No spoken dialogue lines",
            detail="Script has 0 spoken speaker lines.",
            code="no_lines",
            action="open_script",
        )
    else:
        if under_directed(tagged_script):
            add_issue(
                category="script",
                severity="warning",
                screen="script",
                label="Script under-directed",
                detail=f"Script is under-directed ({directed_cnt}/{total_lines} lines have reading direction).",
                code="under_directed",
                action="open_script",
            )
        shallow = shallow_direction(tagged_script)
        if shallow:
            add_issue(
                category="script",
                severity="warning",
                screen="script",
                label="Shallow reading direction",
                detail=f"Shallow reading direction: {shallow}",
                code="shallow_direction",
                action="open_script",
            )

    av_store = vh_store.VirtualHostStore.for_runtime(runtime)
    no_sex = [e["name"] for e in cast_entries if e["description"] and e["name"] in voices_without_sex([e])]
    if no_sex:
        add_issue(
            category="cast",
            severity="error",
            screen="cast",
            label="Voice description missing sex",
            detail=f"Cast voice description(s) missing explicit sex (male/female): {no_sex}",
            code="voice_no_sex",
            action="open_cast",
        )
    for e in cast_entries:
        slot = e["speaker_id"]
        if slot >= int(data.get("shown_slots") or 1) and slot in used_ids:
            add_issue(
                category="cast",
                severity="error",
                screen="cast",
                label=f"Cast slot '{e['name']}' is hidden",
                detail=f"Cast slot '{e['name']}' is hidden. Increase shown_slots to include it.",
                code=f"hidden_slot_{slot}",
                action="open_cast",
                extra={"kind": "voice", "slot": slot},
            )
        if e["preset"] and e["preset"] != UPLOAD_VOICE:
            if e["preset"] == "Voice design":
                add_issue(
                    category="cast",
                    severity="warning",
                    screen="cast",
                    label=f"'{e['name']}' selects 'Voice design' key",
                    detail=f"Cast slot '{e['name']}' selects a library key called 'Voice design'. Clear the preset for a new described voice.",
                    code=f"voice_design_preset_{slot}",
                    action="open_cast",
                    extra={"kind": "voice", "slot": slot},
                )
            continue
        if e["avatar_id"] and av_store.get_default_voice(e["avatar_id"]):
            continue
        if not e["voice_file"] and not e["description"]:
            add_issue(
                category="cast",
                severity="warning",
                screen="cast",
                label=f"'{e['name']}' missing voice",
                detail=f"Cast slot '{e['name']}' has neither a voice file nor a voice design description.",
                code=f"missing_voice_{slot}",
                action="open_cast",
                extra={"kind": "voice", "slot": slot},
            )
        if e["description"] and len(e["preview_text"]) < 40:
            add_issue(
                category="cast",
                severity="warning",
                screen="cast",
                label=f"'{e['name']}' short preview text",
                detail=f"Cast slot '{e['name']}' preview_text is short/empty ({len(e['preview_text'])} chars; recommend 2-4 sentences).",
                code=f"short_preview_{slot}",
                action="open_cast",
                extra={"kind": "voice", "slot": slot},
            )

    # 3. Audio / Speech mix status (review-only readiness checks, non-breaking for CLI validate)
    spoken_audio = Path(result_path_str) if result_path_str and Path(result_path_str).is_file() else None
    has_speech = False
    spoken_meta: dict[str, Any] = {}
    if spoken_audio is not None:
        spoken_meta = result_settings(spoken_audio)
        duration = float(spoken_meta.get("duration") or 0.0)
        has_speech = duration > 0.0
        if has_speech:
            saved_fp = spoken_meta.get("script_fingerprint")
            if saved_fp and saved_fp != script_fingerprint(script):
                add_issue(
                    category="audio",
                    severity="warning",
                    screen="mix",
                    label="Script changed since last mix",
                    detail="The script has changed since the current speech mix was generated.",
                    code="script_outdated",
                    action="open_mix",
                    record_validate=False,
                )
            takes = spoken_meta.get("takes") or []
            flagged_takes = [t for t in takes if isinstance(t, dict) and t.get("status") == "flagged"]
            if flagged_takes:
                add_issue(
                    category="audio",
                    severity="warning",
                    screen="mix",
                    label=f"{len(flagged_takes)} flagged speech take(s)",
                    detail=f"{len(flagged_takes)} dialogue take(s) are flagged for review on Speech tracks.",
                    code="flagged_takes",
                    action="open_mix",
                    record_validate=False,
                    extra={"kind": "flagged"},
                )
    else:
        add_issue(
            category="audio",
            severity="warning",
            screen="mix",
            label="Speech mix not generated",
            detail="Generate speech on Speech tracks before rendering a final video.",
            code="missing_speech",
            action="open_mix",
            record_validate=False,
        )

    # 4. Visual plan, @subject mentions, safe-band video rects, and HyperFrame HTML validation
    audio = spoken_audio if spoken_audio is not None else planning_audio(project_name, runtime.output_dir)
    stills_folder = visuals.stills_dir(audio, runtime.output_dir)
    saved = visuals.read_plan(audio)
    if saved is None and isinstance(data.get("visual_plan"), dict):
        saved = data["visual_plan"]

    compiled: list[Any] = []
    has_visuals = False
    export_current = False

    if saved and isinstance(saved.get("plan"), dict):
        plan = saved["plan"]
        rows = plan.get("shots") or []
        if not rows:
            add_issue(
                category="visuals",
                severity="error",
                screen="illustrate",
                label="Visual plan has 0 shots",
                detail="Visual plan has 0 shots.",
                code="empty_plan",
                action="open_shot",
            )
        try:
            known_subjects = set(plan_subjects(plan).keys())
        except Exception as exc:
            add_issue(
                category="visuals",
                severity="error",
                screen="illustrate",
                label="Invalid subject definitions",
                detail=f"Visual plan subject dictionaries invalid: {exc}",
                code="invalid_subjects",
                action="open_shot",
            )
            known_subjects = set()
        used_mentions: set[str] = set()
        try:
            for tup in plan_mentions(plan):
                used_mentions.update(tup)
        except Exception:
            pass
        for row in rows:
            for raw_m in re.findall(r"@([a-zA-Z0-9_]+)", str(row.get("prompt") or "")):
                used_mentions.add(raw_m.lower())
        unknown_mentions = sorted(m for m in used_mentions if m not in known_subjects)
        if unknown_mentions:
            add_issue(
                category="visuals",
                severity="error",
                screen="illustrate",
                label="Undefined @subjects in plan",
                detail=f"Visual plan references undefined @subjects: {unknown_mentions}",
                code="unknown_mentions",
                action="open_shot",
            )

        raw_char_refs = plan.get("character_references")
        if raw_char_refs is not None:
            if not isinstance(raw_char_refs, dict):
                add_issue(
                    category="visuals",
                    severity="error",
                    screen="illustrate",
                    label="Invalid character_references",
                    detail="Visual plan character_references must be a dictionary.",
                    code="invalid_char_refs",
                    action="open_shot",
                )
            else:
                char_keys = set((plan.get("characters") or {}).keys())
                for ckey, cval in raw_char_refs.items():
                    if ckey not in char_keys:
                        add_issue(
                            category="visuals",
                            severity="error",
                            screen="illustrate",
                            label=f"Unknown character_reference '{ckey}'",
                            detail=f"character_references key '{ckey}' is not defined in plan['characters'].",
                            code=f"char_ref_key_{ckey}",
                            action="open_shot",
                        )
                        continue
                    spec = {"avatar_id": cval} if isinstance(cval, str) else (cval if isinstance(cval, dict) else {})
                    aid = str(spec.get("avatar_id") or "").strip()
                    img = str(spec.get("image") or "").strip()
                    if aid and av_store.get_avatar(aid) is None:
                        add_issue(
                            category="cast",
                            severity="warning",
                            screen="cast",
                            label=f"Unknown avatar '{aid}'",
                            detail=f"character_references['{ckey}'] references unknown avatar_id '{aid}'.",
                            code=f"char_ref_avatar_{ckey}",
                            action="open_cast",
                        )
                    if img:
                        img_path = Path(img) if Path(img).is_absolute() else (runtime.output_dir / img)
                        if not img_path.is_file():
                            add_issue(
                                category="visuals",
                                severity="warning",
                                screen="illustrate",
                                label=f"Missing character reference '{ckey}'",
                                detail=f"character_references['{ckey}'] image not found: {img}",
                                code=f"char_ref_img_{ckey}",
                                action="open_shot",
                            )

        if spoken_audio is not None:
            duration = float(spoken_meta.get("duration") or 0.0)
        else:
            prev = preview_settings(script, cues=plan.get("script_cues") or project_cues(data, lambda: runtime))
            duration = float(prev.get("duration") or max(10.0, len(rows) * 6.0))
        try:
            compiled = compile_plan(
                plan,
                duration,
                saved.get("style") or str(data.get("video_style") or ""),
                int(saved.get("limit") or len(rows) or 1),
                orientation=str(data.get("video_orientation") or "landscape"),
            )
        except Exception as exc:
            add_issue(
                category="visuals",
                severity="error",
                screen="illustrate",
                label="Visual plan compile failed",
                detail=f"compile_plan failed: {exc}",
                code="compile_plan",
                action="open_shot",
            )
            compiled = []

        stills_rec = (
            (visuals.read_stills(spoken_audio, runtime.output_dir) or {"shots": []})
            if spoken_audio is not None
            else {"shots": []}
        )
        stills_by_id = {s["shot_id"]: s for s in (stills_rec.get("shots") or []) if s.get("shot_id")}

        shot_times: dict[str, float] = {}
        shot_indices: dict[str, int] = {}
        drawn_count = 0
        for idx, row in enumerate(rows):
            sid = str(row.get("id") or f"shot_{idx + 1}")
            mode = str(row.get("mode") or "image")
            shot_start = round(compiled[idx].first / visuals.FPS, 3) if idx < len(compiled) else None
            shot_dur = (compiled[idx].frames / visuals.FPS) if (spoken_audio is not None and idx < len(compiled)) else None
            if shot_start is not None:
                shot_times[sid] = shot_start
            shot_indices[sid] = idx

            if mode == "motion" or sid in stills_by_id:
                drawn_count += 1
            elif spoken_audio is not None:
                add_issue(
                    category="visuals",
                    severity="warning",
                    screen="illustrate",
                    label=f"Shot {idx + 1} visual not drawn",
                    detail=f"Shot {sid} has no drawn illustration yet.",
                    code="missing_still",
                    shot=idx,
                    shot_id=sid,
                    time=shot_start,
                    action="open_shot",
                    record_validate=False,
                )

            if shot_dur is not None and shot_dur > 30.0:
                add_issue(
                    category="visuals",
                    severity="warning",
                    screen="illustrate",
                    label=f"Shot {idx + 1} is long ({shot_dur:.1f}s)",
                    detail=f"Shot {sid} is very long ({shot_dur:.1f}s); consider splitting for tighter pacing.",
                    code="long_shot",
                    shot=idx,
                    shot_id=sid,
                    time=shot_start,
                    action="open_shot",
                )

            vid = row.get("video")
            if isinstance(vid, dict) and vid.get("enabled"):
                rc = vid.get("rect") or {}
                wn = vid.get("window") or {}
                preset = str(rc.get("preset") or "")
                y0 = float(rc.get("y") or 0.0)
                y1 = y0 + float(rc.get("h") or 0.0)
                is_full = preset == "full" or (float(rc.get("w") or 0.0) >= 90.0 and float(rc.get("h") or 0.0) >= 90.0)
                if not is_full and (y0 < 9.5 or y1 > 65.0):
                    add_issue(
                        category="composition",
                        severity="error",
                        screen="illustrate",
                        label=f"Shot {idx + 1} video outside safe band",
                        detail=(
                            f"Shot {sid} non-full video slot ({preset or 'custom'}) spans y={y0:.1f}..{y1:.1f}%, "
                            f"violating the y=10%..64% Cinematic/RPG Box safe band."
                        ),
                        code="safe_band",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="fit_safe_area",
                    )
                v_start = float(wn.get("start") or 0.0)
                v_end = float(wn["end"]) if wn.get("end") is not None else shot_dur
                if v_end is not None and v_end <= v_start:
                    add_issue(
                        category="video",
                        severity="error",
                        screen="illustrate",
                        label=f"Shot {idx + 1} invalid video window",
                        detail=f"Shot {sid} video window is invalid: start={v_start} >= end={v_end}.",
                        code="invalid_window",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                    )
                if spoken_audio is not None and shot_dur is not None and v_end is not None and v_end > shot_dur + 0.25:
                    add_issue(
                        category="video",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {idx + 1} video exceeds shot duration",
                        detail=f"Shot {sid} video window end ({v_end:.2f}s) exceeds spoken shot duration ({shot_dur:.2f}s).",
                        code="window_exceeds_shot",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                    )
                if not str(vid.get("description") or "").strip():
                    add_issue(
                        category="video",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {idx + 1} video missing prompt",
                        detail=(
                            f"Shot {sid} enabled video slot is missing a bespoke `description` generation prompt "
                            "(required so the slot can always be regenerated with MiniMax H3)."
                        ),
                        code="missing_video_prompt",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                    )
                if str(vid.get("state") or "").strip().lower() == "ready":
                    mf = str(vid.get("media_file") or "").strip()
                    origin = str(vid.get("origin") or "project").strip().lower()
                    if not mf:
                        add_issue(
                            category="video",
                            severity="error",
                            screen="illustrate",
                            label=f"Shot {idx + 1} ready video missing file",
                            detail=f"Shot {sid} video slot is state='ready' but has no media_file.",
                            code="missing_video_media_file",
                            shot=idx,
                            shot_id=sid,
                            time=shot_start,
                            action="open_shot",
                        )
                    else:
                        v_path = (runtime.output_dir / mf) if origin == "media" else (stills_folder / "videos" / Path(mf).name)
                        if not v_path.is_file() or v_path.stat().st_size == 0:
                            add_issue(
                                category="video",
                                severity="error",
                                screen="illustrate",
                                label=f"Shot {idx + 1} video file missing on disk",
                                detail=f"Shot {sid} ready video file is missing or empty on disk: {v_path}",
                                code="missing_video_disk",
                                shot=idx,
                                shot_id=sid,
                                time=shot_start,
                                action="open_shot",
                            )
                else:
                    add_issue(
                        category="video",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {idx + 1} video slot not generated",
                        detail=f"Shot {sid} has an enabled video slot that is still planned.",
                        code="planned_video",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                        record_validate=False,
                    )

            m3d = row.get("model3d")
            if isinstance(m3d, dict) and m3d.get("enabled"):
                rc = m3d.get("rect") or {}
                wn = m3d.get("window") or {}
                preset = str(rc.get("preset") or "")
                y0 = float(rc.get("y") or 0.0)
                y1 = y0 + float(rc.get("h") or 0.0)
                is_full = preset == "full" or (float(rc.get("w") or 0.0) >= 90.0 and float(rc.get("h") or 0.0) >= 90.0)
                if not is_full and (y0 < 9.5 or y1 > 65.0):
                    add_issue(
                        category="composition",
                        severity="error",
                        screen="illustrate",
                        label=f"Shot {idx + 1} 3D object outside safe band",
                        detail=(
                            f"Shot {sid} non-full 3D object slot ({preset or 'custom'}) spans y={y0:.1f}..{y1:.1f}%, "
                            f"violating the y=10%..64% Cinematic/RPG Box safe band."
                        ),
                        code="model3d_safe_band",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="fit_safe_area",
                        extra={"slot_kind": "model3d"},
                    )
                m_start = float(wn.get("start") or 0.0)
                m_end = float(wn["end"]) if wn.get("end") is not None else shot_dur
                if m_end is not None and m_end <= m_start:
                    add_issue(
                        category="video",
                        severity="error",
                        screen="illustrate",
                        label=f"Shot {idx + 1} invalid 3D object window",
                        detail=f"Shot {sid} 3D object window is invalid: start={m_start} >= end={m_end}.",
                        code="model3d_invalid_window",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                    )
                if spoken_audio is not None and shot_dur is not None and m_end is not None and m_end > shot_dur + 0.25:
                    add_issue(
                        category="video",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {idx + 1} 3D object exceeds shot duration",
                        detail=f"Shot {sid} 3D object window end ({m_end:.2f}s) exceeds spoken shot duration ({shot_dur:.2f}s).",
                        code="model3d_window_exceeds_shot",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                    )
                if not str(m3d.get("description") or "").strip():
                    add_issue(
                        category="video",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {idx + 1} 3D object missing prompt",
                        detail=(
                            f"Shot {sid} enabled 3D object slot is missing a `description` prompt "
                            "(used to generate its clean-background reference image before Kandinsky3D)."
                        ),
                        code="missing_model3d_prompt",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                    )
                if str(m3d.get("state") or "").strip().lower() == "ready":
                    mf = str(m3d.get("media_file") or "").strip()
                    origin = str(m3d.get("origin") or "project").strip().lower()
                    if not mf:
                        add_issue(
                            category="video",
                            severity="error",
                            screen="illustrate",
                            label=f"Shot {idx + 1} ready 3D object missing file",
                            detail=f"Shot {sid} 3D object slot is state='ready' but has no media_file.",
                            code="missing_model3d_media_file",
                            shot=idx,
                            shot_id=sid,
                            time=shot_start,
                            action="open_shot",
                        )
                    else:
                        m_path = (runtime.output_dir / mf) if origin == "media" else (stills_folder / "models3d" / Path(mf).name)
                        if not m_path.is_file() or m_path.stat().st_size == 0:
                            add_issue(
                                category="video",
                                severity="error",
                                screen="illustrate",
                                label=f"Shot {idx + 1} 3D GLB file missing on disk",
                                detail=f"Shot {sid} ready 3D GLB file is missing or empty on disk: {m_path}",
                                code="missing_model3d_disk",
                                shot=idx,
                                shot_id=sid,
                                time=shot_start,
                                action="open_shot",
                            )
                        else:
                            try:
                                head = m_path.read_bytes()[:4]
                            except OSError:
                                head = b""
                            if head != b"glTF":
                                add_issue(
                                    category="video",
                                    severity="error",
                                    screen="illustrate",
                                    label=f"Shot {idx + 1} 3D file is not a valid GLB",
                                    detail=f"Shot {sid} ready 3D file does not start with glTF binary header: {m_path}",
                                    code="invalid_model3d_glb",
                                    shot=idx,
                                    shot_id=sid,
                                    time=shot_start,
                                    action="open_shot",
                                )
                else:
                    add_issue(
                        category="video",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {idx + 1} 3D object slot not generated",
                        detail=f"Shot {sid} has an enabled 3D object slot that is still planned.",
                        code="planned_model3d",
                        shot=idx,
                        shot_id=sid,
                        time=shot_start,
                        action="open_shot",
                        record_validate=False,
                    )

            if mode in ("motion", "hybrid"):
                hf = row.get("hyperframe") or {}
                if hf.get("custom") or hf.get("revision"):
                    html_doc, _manifest = read_hyperframe_bundle(stills_folder, sid, revision=hf.get("revision"))
                    if not html_doc:
                        add_issue(
                            category="hyperframes",
                            severity="error",
                            screen="illustrate",
                            label=f"Shot {idx + 1} missing HyperFrame bundle",
                            detail=f"Shot {sid} ({mode}) is missing its saved HyperFrame HTML bundle.",
                            code="missing_hf",
                            shot=idx,
                            shot_id=sid,
                            time=shot_start,
                            action="open_shot",
                        )
                    else:
                        chk = validate_hyperframe_html(html_doc)
                        if not chk.get("ok"):
                            add_issue(
                                category="hyperframes",
                                severity="error",
                                screen="illustrate",
                                label=f"Shot {idx + 1} HyperFrame validation failed",
                                detail=f"Shot {sid} HyperFrame failed validation: {chk.get('errors')}",
                                code="hf_invalid",
                                shot=idx,
                                shot_id=sid,
                                time=shot_start,
                                action="open_shot",
                            )
                        if chk.get("warnings"):
                            add_issue(
                                category="hyperframes",
                                severity="warning",
                                screen="illustrate",
                                label=f"Shot {idx + 1} HyperFrame warning",
                                detail=f"Shot {sid} HyperFrame warnings: {chk.get('warnings')}",
                                code="hf_warn",
                                shot=idx,
                                shot_id=sid,
                                time=shot_start,
                                action="open_shot",
                            )
                        if mode == "hybrid" and 'data-alpha="true"' not in html_doc:
                            add_issue(
                                category="hyperframes",
                                severity="error",
                                screen="illustrate",
                                label=f"Shot {idx + 1} hybrid HyperFrame missing alpha",
                                detail=f"Shot {sid} is mode='hybrid' but its HyperFrame lacks data-alpha=\"true\".",
                                code="hf_alpha",
                                shot=idx,
                                shot_id=sid,
                                time=shot_start,
                                action="open_shot",
                            )
                        for m_bot in re.finditer(
                            r"(\.(?:lower-third|plate|quote-card|tape-note|strip|hero|card)\s*\{[^}]*?\bbottom\s*:\s*([0-9.]+)%)",
                            html_doc,
                        ):
                            if float(m_bot.group(2)) < 26.0:
                                add_issue(
                                    category="composition",
                                    severity="warning",
                                    screen="illustrate",
                                    label=f"Shot {idx + 1} HyperFrame near subtitle band",
                                    detail=(
                                        f"Shot {sid} HyperFrame foreground selector uses bottom:{m_bot.group(2)}% "
                                        "(may overlap RPG Box / Cinematic subtitles & avatars; prefer >= 32%)."
                                    ),
                                    code=f"hf_bottom_{m_bot.group(2)}",
                                    shot=idx,
                                    shot_id=sid,
                                    time=shot_start,
                                    action="open_shot",
                                )

        has_visuals = len(rows) > 0 and drawn_count > 0

        # 5. Canonical segment mask filenames, depth/normal/layer audit & WebGPU effect stacks
        regions_map = data.get("video_effect_regions") or {}
        if isinstance(regions_map, dict) and spoken_audio is not None:
            masks_dir = stills_folder / ".effect-masks"
            for sid, entry in regions_map.items():
                s_idx = shot_indices.get(sid)
                s_time = shot_times.get(sid)
                for rid, rg in (entry.get("regions") or {}).items():
                    mname = str(rg.get("mask") or "")
                    if not MASK_FILENAME_RE.match(mname):
                        masks_effects["invalid_masks"] += 1
                        flag_effect_shot(s_idx, sid, s_time, f"Non-canonical mask '{mname}'")
                        add_issue(
                            category="effects",
                            severity="error",
                            screen="illustrate",
                            label=f"Shot {(s_idx + 1) if s_idx is not None else sid} invalid mask filename",
                            detail=f"Shot {sid} region '{rid}' has non-canonical mask filename '{mname}' (will 404 on /effect-mask).",
                            code=f"mask_name_{rid}",
                            shot=s_idx,
                            shot_id=sid,
                            time=s_time,
                            action="open_effects",
                        )
                    elif not (masks_dir / mname).is_file():
                        masks_effects["invalid_masks"] += 1
                        flag_effect_shot(s_idx, sid, s_time, f"Missing mask file '{rid}'")
                        add_issue(
                            category="effects",
                            severity="error",
                            screen="illustrate",
                            label=f"Shot {(s_idx + 1) if s_idx is not None else sid} mask file missing",
                            detail=f"Shot {sid} region '{rid}' mask file missing on disk: {masks_dir / mname}",
                            code=f"mask_missing_{rid}",
                            shot=s_idx,
                            shot_id=sid,
                            time=s_time,
                            action="open_effects",
                        )

        if spoken_audio is not None and rows:
            subj_list = [
                {"key": k, "kind": kind, "anchor": anchor}
                for k, (kind, anchor) in plan_subjects(plan).items()
            ]
            inv_rows = [
                {
                    **row,
                    "index": i,
                    "shot_id": str(row.get("id") or f"shot_{i + 1}"),
                    "image_file": (stills_by_id.get(str(row.get("id") or f"shot_{i + 1}")) or {}).get("image") or "",
                    "start": round(compiled[i].first / visuals.FPS, 2) if i < len(compiled) else 0.0,
                    "end": round((compiled[i].first + compiled[i].frames) / visuals.FPS, 2) if i < len(compiled) else 0.0,
                }
                for i, row in enumerate(rows)
            ]
            depth_model = effect_depth.normalize_depth_model(data.get("video_depth_model"))
            normal_model = effect_normal.normalize_normal_model(data.get("video_normal_model"))
            inv_items = effects_pass.inventory(
                spoken_audio,
                runtime.output_dir,
                inv_rows,
                subj_list,
                data,
                depth_model=depth_model,
                normal_model=normal_model,
            )
            inv_by_id = {it["shot_id"]: it for it in inv_items}
            proposal_shots = (data.get("video_effect_proposal") or {}).get("shots") or {}

            for it in inv_items:
                sid = it["shot_id"]
                s_idx = shot_indices.get(sid)
                s_time = shot_times.get(sid)
                if it.get("mode") == "motion" or not it.get("image_file"):
                    continue
                masks_effects["drawn_stills"] += 1
                if it.get("segmented"):
                    masks_effects["segmented"] += 1
                if sid in proposal_shots:
                    masks_effects["proposals"] += 1
                    flag_effect_shot(s_idx, sid, s_time, "Pending AI effect proposal")
                    add_issue(
                        category="effects",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {(s_idx + 1) if s_idx is not None else sid} has pending effect proposal",
                        detail=f"Shot {sid} has an unreviewed AI effect enhancement proposal.",
                        code="pending_proposal",
                        shot=s_idx,
                        shot_id=sid,
                        time=s_time,
                        action="open_effects",
                        record_validate=False,
                    )
                if not it.get("depth_file"):
                    masks_effects["depth_missing"] += 1
                    flag_effect_shot(s_idx, sid, s_time, "Missing depth map")
                if normal_model != "off" and not it.get("normal_file"):
                    masks_effects["normal_missing"] += 1
                    flag_effect_shot(s_idx, sid, s_time, "Missing surface normal map")
                layer_status = it.get("depth_layers_status")
                if layer_status == "outdated":
                    masks_effects["layers_outdated"] += 1
                    flag_effect_shot(s_idx, sid, s_time, "Outdated 2.5D depth layers")
                    add_issue(
                        category="effects",
                        severity="warning",
                        screen="illustrate",
                        label=f"Shot {(s_idx + 1) if s_idx is not None else sid} depth layers outdated",
                        detail=f"Shot {sid} has outdated 2.5D depth layers ({it.get('depth_layers_outdated_reason') or 'inputs changed'}).",
                        code="layers_outdated",
                        shot=s_idx,
                        shot_id=sid,
                        time=s_time,
                        action="open_effects",
                        record_validate=False,
                    )
                elif layer_status == "missing" and it.get("depth_file"):
                    masks_effects["layers_missing"] += 1

            stacks_map = data.get("video_effect_stacks") or {}
            if isinstance(stacks_map, dict) and stacks_map:
                for sid, entry in stacks_map.items():
                    raw_fx = entry.get("effects") if isinstance(entry, dict) else None
                    if not isinstance(raw_fx, list):
                        continue
                    rids = {r["id"] for r in ((inv_by_id.get(sid) or {}).get("regions") or [])}
                    s_idx = shot_indices.get(sid)
                    s_time = shot_times.get(sid)
                    try:
                        effect_enhancement.check_stack(raw_fx, rids)
                    except Exception as exc:
                        masks_effects["invalid_stacks"] += 1
                        flag_effect_shot(s_idx, sid, s_time, f"Invalid WebGPU stack: {exc}")
                        add_issue(
                            category="effects",
                            severity="error",
                            screen="illustrate",
                            label=f"Shot {(s_idx + 1) if s_idx is not None else sid} invalid WebGPU stack",
                            detail=f"Shot {sid} WebGPU effect stack invalid: {exc}",
                            code="invalid_stack",
                            shot=s_idx,
                            shot_id=sid,
                            time=s_time,
                            action="open_effects",
                        )

        # Latest rendered video status
        if spoken_audio is not None:
            mix_id = music_mix_id(applied_music(data))
            made: dict[str, Any] = {}

            def _matches_export(path: Path) -> bool:
                nonlocal made
                made = result_settings(path)
                return music_mix_id(made) == mix_id

            latest_video = latest_illustrated_video(spoken_audio, matches=_matches_export)
            if latest_video is not None:
                stills_rev = stills_rec.get("revision")
                export_current = bool(stills_rev) and made.get("stills") == stills_rev
                if not export_current:
                    add_issue(
                        category="export",
                        severity="warning",
                        screen="timeline",
                        label="Media render is outdated",
                        detail="The latest saved Media video is outdated relative to current edits.",
                        code="export_outdated",
                        action="open_timeline",
                        record_validate=False,
                    )

    # 6. Subtitle translation & bilingual refinement checks
    if spoken_audio is not None:
        from h3_app.storyboard.subtitles import source_digest
        from h3_ui.soundstage.page_common import timeline_payload

        base_lines = (timeline_payload(spoken_meta) or {}).get("lines") or []
        base_digest = source_digest([{"text": str(ln.get("text") or "")} for ln in base_lines]) if base_lines else ""
        active_lang = str(data.get("video_subtitle_translation_language") or "").strip()
        trans_cache = data.get("subtitle_translations") if isinstance(data.get("subtitle_translations"), dict) else {}
        if active_lang and active_lang in trans_cache:
            trec = trans_cache[active_lang]
            if isinstance(trec, dict):
                if trec.get("source") and base_digest and trec["source"] != base_digest:
                    add_issue(
                        category="subtitles",
                        severity="warning",
                        screen="timeline",
                        label=f"Stale {active_lang} translation",
                        detail=f"Subtitle translation for '{active_lang}' has a stale source digest (audio mix changed).",
                        code=f"stale_trans_{active_lang}",
                        action="open_timeline",
                    )
                ttexts = trec.get("texts") or []
                if base_lines and len(ttexts) != len(base_lines):
                    add_issue(
                        category="subtitles",
                        severity="error",
                        screen="timeline",
                        label=f"{active_lang} translation count mismatch",
                        detail=f"Subtitle translation for '{active_lang}' has {len(ttexts)} entries, expected {len(base_lines)}.",
                        code=f"count_trans_{active_lang}",
                        action="open_timeline",
                    )
                empty_tr = sum(1 for t in ttexts if not str(t or "").strip())
                if empty_tr:
                    add_issue(
                        category="subtitles",
                        severity="warning",
                        screen="timeline",
                        label=f"{empty_tr} blank translated line(s)",
                        detail=f"Subtitle translation for '{active_lang}' has {empty_tr} blank line(s).",
                        code=f"blank_trans_{active_lang}",
                        action="open_timeline",
                    )
        refined_rec = data.get("subtitle_refined_lines") if isinstance(data.get("subtitle_refined_lines"), dict) else None
        if refined_rec and isinstance(refined_rec.get("lines"), list) and refined_rec["lines"]:
            if refined_rec.get("source") and base_digest and refined_rec["source"] != base_digest:
                add_issue(
                    category="subtitles",
                    severity="warning",
                    screen="timeline",
                    label="Stale refined subtitles",
                    detail="subtitle_refined_lines has a stale source digest (will be ignored at playback).",
                    code="stale_refined",
                    action="open_timeline",
                )
            rlines = refined_rec["lines"]
            stray_punct = sum(1 for ln in rlines if re.search(r"\s+[,.;:!?](?:\s|$)", str(ln.get("text") or "")))
            if stray_punct:
                add_issue(
                    category="subtitles",
                    severity="warning",
                    screen="timeline",
                    label=f"{stray_punct} subtitle punctuation spacing issue(s)",
                    detail=f"subtitle_refined_lines has {stray_punct} line(s) with stray spaces before punctuation.",
                    code="stray_punct",
                    action="open_timeline",
                )
            long_lines = sum(1 for ln in rlines if (float(ln.get("end") or 0) - float(ln.get("start") or 0)) > 14.0)
            if long_lines:
                add_issue(
                    category="subtitles",
                    severity="warning",
                    screen="timeline",
                    label=f"{long_lines} long unsplit subtitle line(s)",
                    detail=f"subtitle_refined_lines has {long_lines} unsplit line(s) longer than 14s.",
                    code="long_subtitles",
                    action="open_timeline",
                )
            if active_lang and refined_rec.get("language") == active_lang:
                empty_ref_tr = sum(1 for ln in rlines if not str(ln.get("translation") or "").strip())
                if empty_ref_tr:
                    add_issue(
                        category="subtitles",
                        severity="warning",
                        screen="timeline",
                        label=f"{empty_ref_tr} missing refined translation(s)",
                        detail=f"subtitle_refined_lines ({active_lang}) has {empty_ref_tr} line(s) missing translation.",
                        code="empty_refined_tr",
                        action="open_timeline",
                    )
                misaligned = 0
                for ln in rlines:
                    en_len = len(str(ln.get("text") or "").strip())
                    tr_len = len(str(ln.get("translation") or "").strip())
                    if en_len >= 85 and 0 < tr_len <= 10:
                        misaligned += 1
                    elif tr_len >= 42 and 0 < en_len <= 22:
                        misaligned += 1
                if misaligned:
                    add_issue(
                        category="subtitles",
                        severity="warning",
                        screen="timeline",
                        label=f"{misaligned} misaligned bilingual split(s)",
                        detail=f"subtitle_refined_lines ({active_lang}) has {misaligned} likely misaligned EN<->translation split(s).",
                        code="misaligned_bilingual",
                        action="open_timeline",
                    )

    masks_effects["flagged_shots"] = sorted(
        flagged_by_shot.values(),
        key=lambda item: (item["shot"] if item["shot"] is not None else 10**9, item["shot_id"]),
    )

    return _finalize_report(
        project_name=project_name,
        errors=errors,
        warnings=warnings,
        issues=issues,
        masks_effects=masks_effects,
        notes=notes,
        ignored=sorted(ignored_set),
        approval=approval,
        has_speech=has_speech,
        has_visuals=has_visuals,
        export_current=export_current,
    )


def _finalize_report(
    *,
    project_name: str,
    errors: list[str],
    warnings: list[str],
    issues: list[dict[str, Any]],
    masks_effects: dict[str, Any],
    notes: list[dict[str, Any]],
    ignored: list[str],
    approval: dict[str, Any],
    has_speech: bool,
    has_visuals: bool,
    export_current: bool,
) -> dict[str, Any]:
    categories: dict[str, dict[str, int]] = {}
    error_issues = [i for i in issues if i["severity"] == "error"]
    warning_issues = [i for i in issues if i["severity"] == "warning"]
    active_warnings = [i for i in warning_issues if not i["ignored"]]
    ignored_warnings = [i for i in warning_issues if i["ignored"]]
    open_notes = [n for n in notes if n["status"] == "open"]
    resolved_notes = [n for n in notes if n["status"] == "resolved"]

    for item in issues:
        cat = categories.setdefault(item["category"], {"errors": 0, "warnings": 0})
        if item["severity"] == "error":
            cat["errors"] += 1
        elif not item["ignored"]:
            cat["warnings"] += 1

    blockers = list(error_issues)
    if not has_speech:
        blockers.append({
            "id": "export:project:no_speech",
            "category": "export",
            "severity": "error",
            "screen": "mix",
            "shot": None,
            "shot_id": None,
            "time": None,
            "label": "Generate speech before exporting",
            "detail": "Export requires a generated speech mix.",
            "action": "open_mix",
            "ignored": False,
        })
    if not has_visuals:
        blockers.append({
            "id": "export:project:no_visuals",
            "category": "export",
            "severity": "error",
            "screen": "illustrate",
            "shot": None,
            "shot_id": None,
            "time": None,
            "label": "Draw visuals before exporting",
            "detail": "Export requires at least one drawn illustration or HyperFrame shot.",
            "action": "open_shot",
            "ignored": False,
        })

    return {
        "project": project_name,
        "errors": errors,
        "warnings": warnings,
        "issues": issues,
        "masks_effects": masks_effects,
        "notes": notes,
        "ignored": ignored,
        "approval": approval,
        "summary": {
            "errors": len(error_issues),
            "warnings": len(warning_issues),
            "active_warnings": len(active_warnings),
            "ignored_warnings": len(ignored_warnings),
            "open_notes": len(open_notes),
            "resolved_notes": len(resolved_notes),
            "categories": categories,
        },
        "export_preflight": {
            "can_export": len(blockers) == 0,
            "has_speech": has_speech,
            "has_visuals": has_visuals,
            "export_current": export_current,
            "blockers": blockers,
            "warnings": active_warnings,
            "open_notes": open_notes,
        },
    }
