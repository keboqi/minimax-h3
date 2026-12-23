"""Reusable CLI for Prism Soundstage ↔ Persistent Workshop sync, inspection, and local review.

Subcommands:
  list      List projects and custom virtual hosts on a remote Workshop/Studio.
  validate  Run Soundstage's real script/cast/plan/HyperFrame/mask/VFX validators.
  pull      Pull a project (and optionally its bound custom avatars) into a local workspace.
  push      Validate and push a local project (and optionally its bound custom avatars) to a remote Workshop.
  inspect   Summarize a local Soundstage project and optionally render SAM/depth contact sheets.
  serve     Start a local CPU Workshop directly over a local workspace (auto-loading .env).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

# Ensure repo root is importable even when invoked directly by path.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _is_shared_local_workspace(workspace: Path | str | None) -> bool:
    if workspace is None:
        return True
    raw = str(workspace).strip()
    if not raw or raw.lower() in {"local", "studio", "workshop", "shared", "default"}:
        return True
    resolved = Path(raw).expanduser().resolve()
    repo_root = _REPO_ROOT.resolve()
    return resolved == repo_root or resolved == (repo_root / "h3").resolve()


def _workspace_label(workspace: Path | str | None, runtime: Any) -> str:
    if _is_shared_local_workspace(workspace):
        return f"shared local storage ({runtime.outputs_dir})"
    return str(Path(workspace).expanduser().resolve())


def _make_workspace_dirs(workspace: Path) -> tuple[Path, Path, Path, Path]:
    root = workspace.resolve()
    outputs_dir = root / "outputs"
    output_dir = outputs_dir / "h3"
    state_dir = root / "state"
    input_dir = root / "input"
    for folder in (outputs_dir, output_dir, state_dir, input_dir):
        folder.mkdir(parents=True, exist_ok=True)
    return root, outputs_dir, output_dir, state_dir


def _make_runtime(workspace: Path | str | None = None) -> tuple[Any, Any]:
    from h3_app.config import RuntimeConfig
    from h3_app.workspace_store import WorkspaceStore, default_store

    if _is_shared_local_workspace(workspace):
        if not os.getenv("MODAL_ENVIRONMENT"):
            from h3_runtime import apply_standalone_dotenv

            apply_standalone_dotenv(_REPO_ROOT)
        runtime = RuntimeConfig.from_environment(_REPO_ROOT)
        for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        store = default_store(runtime.outputs_dir)
        return store, runtime

    root, outputs_dir, output_dir, state_dir = _make_workspace_dirs(Path(workspace))
    store = WorkspaceStore(state_dir)
    runtime = replace(
        RuntimeConfig.from_environment(_REPO_ROOT),
        input_root=root / "input",
        output_root=output_dir,
        outputs_dir=outputs_dir,
        thumbnail_root=outputs_dir / ".thumbnails",
    )
    return store, runtime


def _auth_headers(api_key: str) -> dict[str, str]:
    cleaned = str(api_key or "").strip()
    if not cleaned:
        return {}
    return {"Authorization": f"Bearer {cleaned}", "X-H3-API-Key": cleaned}


def _bound_avatar_ids(project_data: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    for key, val in sorted(project_data.items()):
        if key.startswith("voice_") and key.endswith("_avatar_id"):
            aid = str(val or "").strip()
            if aid and aid.startswith("custom-") and aid not in seen:
                seen.append(aid)
    return seen


def cmd_characters(args: argparse.Namespace) -> int:
    """List reusable existing characters (Virtual Hosts with default voices + saved Voice Library)."""
    from h3_app.audio import library as voice_library
    from h3_app.virtual_hosts import store as vh_store

    _store, runtime = _make_runtime(args.workspace)
    av_store = vh_store.VirtualHostStore.for_runtime(runtime)
    hosts = av_store.list_presets()
    voices = [voice_library.serialize_voice(v) for v in voice_library.list_voices(runtime)]
    if args.json:
        print(json.dumps({"virtual_hosts": hosts, "voices": voices}, indent=2, ensure_ascii=False))
        return 0
    custom = [h for h in hosts if h.get("source") == "custom"]
    builtin = [h for h in hosts if h.get("source") != "custom"]
    print(f"Reusable Virtual Hosts ({len(custom)} custom, {len(builtin)} builtin):")
    for h in (*custom, *builtin):
        tag = "custom" if h.get("source") == "custom" else h.get("style", "preset")
        dv = h.get("default_voice_key") or "none"
        src = (" +base.png" if h.get("has_sources") else "") + (" +ref" if h.get("has_source_ref") else "")
        desc = h.get("source_prompt") or h.get("look", "")
        print(f"  [{tag:8s}] {h['id']} · {h['name']} (default_voice={dv}{src}) — {desc}")
    print(f"\nSaved Voice Library ({len(voices)} voices):")
    for v in voices:
        desc = (v.get("description") or "").strip()
        short = (desc[:72] + "…") if len(desc) > 72 else desc
        print(f"  [{v['group']:14s}] {v['key']} — {short}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    url = str(getattr(args, "url", "") or "").strip()
    use_local = bool(getattr(args, "local", False)) or (not url)
    if use_local:
        from h3_app.project_transfer.catalog import list_local_projects

        store, runtime = _make_runtime(getattr(args, "workspace", ""))
        projects = list_local_projects(store, runtime)
        print(f"Local Workshop: {_workspace_label(getattr(args, 'workspace', ''), runtime)} ({len(projects)} items)")
        for item in projects:
            kind = item.get("kind") or "?"
            pid = item.get("id") or ""
            name = item.get("name") or pid
            summary = item.get("summary") or ""
            extra = f", {summary}" if summary else ""
            print(f"  [{kind:12s}] {name} (id={pid}{extra})")
        return 0

    from h3_app.project_transfer.remote import fetch_remote_projects

    data = fetch_remote_projects(url, headers=_auth_headers(args.api_key))
    projects = data.get("projects") or []
    print(f"Remote Workshop: {url} ({len(projects)} items)")
    for item in projects:
        kind = item.get("kind") or "?"
        pid = item.get("id") or ""
        name = item.get("name") or pid
        size_bytes = int(item.get("size_bytes") or 0)
        extra = f", ~{size_bytes / (1024 * 1024):.1f} MB" if size_bytes > 0 else ""
        print(f"  [{kind:12s}] {name} (id={pid}{extra})")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    from h3_app.project_transfer.remote import fetch_remote_projects, import_remote_projects

    store, runtime = _make_runtime(args.workspace)
    headers = _auth_headers(args.api_key)
    selections: list[tuple[str, str, str | None]] = [(args.kind, args.project, args.project)]

    if args.with_avatars and args.kind == "soundstage":
        # Pull project first so we can discover any custom avatars referenced by its voice slots,
        # or match them against the remote virtual_host catalog.
        remote_items = fetch_remote_projects(args.url, headers=headers).get("projects") or []
        remote_hosts = {
            str(it.get("id") or ""): str(it.get("name") or it.get("id") or "")
            for it in remote_items
            if it.get("kind") == "virtual_host"
        }
    else:
        remote_hosts = {}

    print(f"Pulling {args.kind} '{args.project}' from {args.url} -> {_workspace_label(args.workspace, runtime)} ...")
    results = import_remote_projects(
        args.url,
        selections,
        store=store,
        runtime=runtime,
        conflict=args.conflict,
        headers=headers,
        storyboard_takes="all",
        progress=lambda frac, msg: print(f"  [pull {int(round(frac * 100)):3d}%] {msg}", flush=True),
    )
    print("Pull result:", json.dumps(results, indent=2, ensure_ascii=False))

    if args.with_avatars and args.kind == "soundstage" and remote_hosts:
        data, _ = store.soundstage_project(args.project)
        avatar_sels = [
            ("virtual_host", aid, remote_hosts[aid])
            for aid in _bound_avatar_ids(data)
            if aid in remote_hosts
        ]
        if avatar_sels:
            print(f"Pulling {len(avatar_sels)} bound custom virtual host avatar(s)...")
            av_res = import_remote_projects(
                args.url,
                avatar_sels,
                store=store,
                runtime=runtime,
                conflict=args.conflict,
                headers=headers,
                storyboard_takes="all",
                progress=lambda frac, msg: print(f"  [avatar {int(round(frac * 100)):3d}%] {msg}", flush=True),
            )
            print("Avatar pull results:", json.dumps(av_res, indent=2, ensure_ascii=False))
    return 0


_CANONICAL_MASK_RE = None


def _check_staging(script: str, mode: str, errors: list[str], warnings: list[str]) -> None:
    """Find cues with no parallel speech sibling, even inside a scene with a bed."""
    import re
    from h3_app.drama3.serving.tree import (
        ParallelNode, SoundNode, has_drama3_sound_features, iter_speech_nodes, parse_drama3_tree,
    )

    if re.search(r"</?together\b", script, re.I):
        errors.append("Together is a UI label. Put simultaneous speaker lines inside <parallel>.")
    if not has_drama3_sound_features(script):
        return
    from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED
    if mode != DRAMA3_SCRIPT_ADVANCED:
        errors.append(f"Staging, pauses, sounds and speaker effects require script_mode={DRAMA3_SCRIPT_ADVANCED!r}.")
    unaccompanied = []

    def visit(node, covered=False):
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
        warnings.append(f"{len(unaccompanied)} cue(s) without parallel speech: "
                        + ", ".join(dict.fromkeys(unaccompanied))
                        + ". Layer under dialogue unless an interlude was requested.")


def _validate_soundstage_project(workspace: Path, project_name: str) -> tuple[list[str], list[str]]:
    """Run Soundstage's real script, cast, visual plan, HyperFrame, mask, and WebGPU stack validators."""
    import re
    from h3_app.soundstage import effect_enhancement, visuals
    from h3_app.soundstage.cast import voices_without_sex
    from h3_app.soundstage.hyperframes import read_hyperframe_bundle, validate_hyperframe_html
    from h3_app.soundstage.lint import direction_share, lint_drama3_script, shallow_direction, under_directed
    from h3_app.soundstage.results import planning_audio, result_settings
    from h3_app.soundstage.visual_plan import compile_plan, mentions as plan_mentions, subjects as plan_subjects
    from h3_app.soundstage.visual_timing import preview_settings
    from h3_app.workflows.drama3 import names_to_tags, text_speakers, validate_drama3_text
    from h3_app.soundstage.geometry import depth as effect_depth, inventory as effects_pass, normal as effect_normal
    from h3_app.soundstage.visual_production import project_cues

    mask_re = re.compile(r"^[\w-]+\.(?:jpg|jpeg|png)\.[0-9a-f]{32}\.region_\d+\.png$")
    errors: list[str] = []
    warnings: list[str] = []

    store, runtime = _make_runtime(workspace)
    data, result_path_str = store.soundstage_project(project_name)
    script = str(data.get("text") or "").strip()
    if not script:
        errors.append("Project script ('text') is empty.")
        return errors, warnings

    # 1. Cast & voice definitions (collect first so names_to_tags can check every speaker line!)
    from h3_app.soundstage.slots import SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE

    cast_entries: list[dict[str, Any]] = []
    slot_names: dict[int, str] = {}
    for idx in range(SOUNDSTAGE_VOICE_SLOTS):
        name = str(data.get(f"voice_{idx}_save_name") or "").strip()
        if not name:
            continue
        preset = str(data.get(f"voice_{idx}_preset") or "").strip()
        desc = str(data.get(f"voice_{idx}_description") or "").strip()
        preview = str(data.get(f"voice_{idx}_preview_text") or "").strip()
        voice_file = str(data.get(f"voice_{idx}_voice_file") or data.get(f"voice_{idx}_audio") or "").strip()
        avatar_id = str(data.get(f"voice_{idx}_avatar_id") or "").strip()
        entry = {
            "speaker_id": idx,
            "name": name,
            "preset": preset,
            "description": desc,
            "preview_text": preview,
            "voice_file": voice_file,
            "avatar_id": avatar_id,
        }
        cast_entries.append(entry)
        slot_names[idx] = name

    # 2. Drama 3 script grammar, speaker-slot resolution & lint checks
    tagged_script = script
    try:
        tagged_script = names_to_tags(script, slot_names)
    except Exception as exc:
        errors.append(f"Speaker name mapping error (names_to_tags): {exc}")
    try:
        validate_drama3_text(tagged_script, f"Project '{project_name}' script")
        _check_staging(tagged_script, data.get("script_mode") or "Basic", errors, warnings)
    except Exception as exc:
        errors.append(f"Drama 3 script syntax error: {exc}")

    # Check any non-tag line starting with "Name:" that didn't resolve to a cast slot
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
        errors.append(f"Script uses speakers missing from cast slots: {unknown_line_speakers}")

    used_ids = text_speakers(tagged_script)
    missing_ids = sorted(i for i in used_ids if i not in slot_names)
    if missing_ids:
        errors.append(f"Script uses speaker IDs missing from cast slots: {missing_ids}")

    _repaired, lint_notes = lint_drama3_script(script)
    if lint_notes:
        warnings.append(f"Script lint suggestions ({len(lint_notes)}): " + "; ".join(lint_notes[:4]))
    directed_cnt, total_lines = direction_share(tagged_script)
    if total_lines == 0:
        errors.append("Script has 0 spoken speaker lines.")
    else:
        if under_directed(tagged_script):
            warnings.append(f"Script is under-directed ({directed_cnt}/{total_lines} lines have reading direction).")
        shallow = shallow_direction(tagged_script)
        if shallow:
            warnings.append(f"Shallow reading direction: {shallow}")

    from h3_app.virtual_hosts import store as vh_store

    av_store = vh_store.VirtualHostStore.for_runtime(runtime)
    no_sex = [e["name"] for e in cast_entries if e["description"] and e["name"] in voices_without_sex([e])]
    if no_sex:
        errors.append(f"Cast voice description(s) missing explicit sex (male/female): {no_sex}")
    for e in cast_entries:
        if e["speaker_id"] >= int(data.get("shown_slots") or 1) and e["speaker_id"] in used_ids:
            errors.append(f"Cast slot '{e['name']}' is hidden. Increase shown_slots to include it.")
        if e["preset"] and e["preset"] != UPLOAD_VOICE:
            if e["preset"] == "Voice design":
                warnings.append(f"Cast slot '{e['name']}' selects a library key called 'Voice design'. "
                                "Clear the preset for a new described voice.")
            continue
        if e["avatar_id"] and av_store.get_default_voice(e["avatar_id"]):
            continue
        if not e["voice_file"] and not e["description"]:
            warnings.append(f"Cast slot '{e['name']}' has neither a voice file nor a voice design description.")
        if e["description"] and len(e["preview_text"]) < 40:
            warnings.append(f"Cast slot '{e['name']}' preview_text is short/empty ({len(e['preview_text'])} chars; recommend 2-4 sentences).")

    # 3. Visual plan, @subject mentions, safe-band video rects, and HyperFrame HTML validation
    spoken_audio = Path(result_path_str) if result_path_str else None
    audio = spoken_audio if spoken_audio is not None else planning_audio(project_name, runtime.output_dir)
    stills_folder = visuals.stills_dir(audio, runtime.output_dir)
    saved = visuals.read_plan(audio)
    if saved is None and isinstance(data.get("visual_plan"), dict):
        saved = data["visual_plan"]
    if saved and isinstance(saved.get("plan"), dict):
        plan = saved["plan"]
        rows = plan.get("shots") or []
        if not rows:
            errors.append("Visual plan has 0 shots.")
        try:
            known_subjects = set(plan_subjects(plan).keys())
        except Exception as exc:
            errors.append(f"Visual plan subject dictionaries invalid: {exc}")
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
            errors.append(f"Visual plan references undefined @subjects: {unknown_mentions}")

        raw_char_refs = plan.get("character_references")
        if raw_char_refs is not None:
            if not isinstance(raw_char_refs, dict):
                errors.append("Visual plan character_references must be a dictionary.")
            else:
                char_keys = set((plan.get("characters") or {}).keys())
                for ckey, cval in raw_char_refs.items():
                    if ckey not in char_keys:
                        errors.append(f"character_references key '{ckey}' is not defined in plan['characters'].")
                        continue
                    spec = {"avatar_id": cval} if isinstance(cval, str) else (cval if isinstance(cval, dict) else {})
                    aid = str(spec.get("avatar_id") or "").strip()
                    img = str(spec.get("image") or "").strip()
                    if aid and av_store.get_avatar(aid) is None:
                        warnings.append(f"character_references['{ckey}'] references unknown avatar_id '{aid}'.")
                    if img:
                        img_path = Path(img) if Path(img).is_absolute() else (runtime.output_dir / img)
                        if not img_path.is_file():
                            warnings.append(f"character_references['{ckey}'] image not found: {img}")

        if spoken_audio is not None:
            duration = float(result_settings(spoken_audio).get("duration") or 0.0)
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
            errors.append(f"compile_plan failed: {exc}")
            compiled = []

        for idx, row in enumerate(rows):
            sid = str(row.get("id") or f"shot_{idx + 1}")
            mode = str(row.get("mode") or "image")
            shot_dur = (compiled[idx].frames / visuals.FPS) if (spoken_audio is not None and idx < len(compiled)) else None
            if shot_dur is not None and shot_dur > 30.0:
                warnings.append(f"Shot {sid} is very long ({shot_dur:.1f}s); consider splitting for tighter pacing.")
            vid = row.get("video")
            if isinstance(vid, dict) and vid.get("enabled"):
                rc = vid.get("rect") or {}
                wn = vid.get("window") or {}
                preset = str(rc.get("preset") or "")
                y0 = float(rc.get("y") or 0.0)
                y1 = y0 + float(rc.get("h") or 0.0)
                is_full = preset == "full" or (float(rc.get("w") or 0.0) >= 90.0 and float(rc.get("h") or 0.0) >= 90.0)
                if not is_full and (y0 < 9.5 or y1 > 65.0):
                    errors.append(
                        f"Shot {sid} non-full video slot ({preset or 'custom'}) spans y={y0:.1f}..{y1:.1f}%, "
                        f"violating the y=10%..64% Cinematic/RPG Box safe band."
                    )
                v_start = float(wn.get("start") or 0.0)
                v_end = float(wn["end"]) if wn.get("end") is not None else shot_dur
                if v_end is not None and v_end <= v_start:
                    errors.append(f"Shot {sid} video window is invalid: start={v_start} >= end={v_end}.")
                if spoken_audio is not None and shot_dur is not None and v_end is not None and v_end > shot_dur + 0.25:
                    warnings.append(f"Shot {sid} video window end ({v_end:.2f}s) exceeds spoken shot duration ({shot_dur:.2f}s).")
                if not str(vid.get("description") or "").strip():
                    warnings.append(
                        f"Shot {sid} enabled video slot is missing a bespoke `description` generation prompt "
                        "(required so the slot can always be regenerated with MiniMax H3)."
                    )
                if str(vid.get("state") or "").strip().lower() == "ready":
                    mf = str(vid.get("media_file") or "").strip()
                    origin = str(vid.get("origin") or "project").strip().lower()
                    if not mf:
                        errors.append(f"Shot {sid} video slot is state='ready' but has no media_file.")
                    else:
                        v_path = (runtime.output_dir / mf) if origin == "media" else (stills_folder / "videos" / Path(mf).name)
                        if not v_path.is_file() or v_path.stat().st_size == 0:
                            errors.append(f"Shot {sid} ready video file is missing or empty on disk: {v_path}")
            if mode in ("motion", "hybrid"):
                hf = row.get("hyperframe") or {}
                if hf.get("custom") or hf.get("revision"):
                    html_doc, _manifest = read_hyperframe_bundle(stills_folder, sid, revision=hf.get("revision"))
                    if not html_doc:
                        errors.append(f"Shot {sid} ({mode}) is missing its saved HyperFrame HTML bundle.")
                    else:
                        chk = validate_hyperframe_html(html_doc)
                        if not chk.get("ok"):
                            errors.append(f"Shot {sid} HyperFrame failed validation: {chk.get('errors')}")
                        if chk.get("warnings"):
                            warnings.append(f"Shot {sid} HyperFrame warnings: {chk.get('warnings')}")
                        if mode == "hybrid" and 'data-alpha="true"' not in html_doc:
                            errors.append(f"Shot {sid} is mode='hybrid' but its HyperFrame lacks data-alpha=\"true\".")
                        # Flag foreground CSS cards/lower-thirds placed inside the bottom 25% subtitle zone
                        for m_bot in re.finditer(r"(\.(?:lower-third|plate|quote-card|tape-note|strip|hero|card)\s*\{[^}]*?\bbottom\s*:\s*([0-9.]+)%)", html_doc):
                            if float(m_bot.group(2)) < 26.0:
                                warnings.append(f"Shot {sid} HyperFrame foreground selector uses bottom:{m_bot.group(2)}% (may overlap RPG Box / Cinematic subtitles & avatars; prefer >= 32%).")

    # 4. Canonical segment mask filenames & WebGPU effect stacks
    regions_map = data.get("video_effect_regions") or {}
    if isinstance(regions_map, dict) and spoken_audio is not None:
        masks_dir = stills_folder / ".effect-masks"
        for sid, entry in regions_map.items():
            for rid, rg in (entry.get("regions") or {}).items():
                mname = str(rg.get("mask") or "")
                if not mask_re.match(mname):
                    errors.append(f"Shot {sid} region '{rid}' has non-canonical mask filename '{mname}' (will 404 on /effect-mask).")
                elif not (masks_dir / mname).is_file():
                    errors.append(f"Shot {sid} region '{rid}' mask file missing on disk: {masks_dir / mname}")

    stacks_map = data.get("video_effect_stacks") or {}
    if isinstance(stacks_map, dict) and stacks_map and spoken_audio is not None and saved and isinstance(saved.get("plan"), dict):
        stills_rec = visuals.read_stills(spoken_audio, runtime.output_dir)
        stills_by_id = {s["shot_id"]: s for s in (stills_rec.get("shots") or []) if s.get("shot_id")}
        rows = saved["plan"].get("shots") or []
        subj_list = [{"key": k, "kind": kind, "anchor": anchor} for k, (kind, anchor) in plan_subjects(saved["plan"]).items()]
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
        inv_items = effects_pass.inventory(
            spoken_audio,
            runtime.output_dir,
            inv_rows,
            subj_list,
            data,
            depth_model=effect_depth.normalize_depth_model(data.get("video_depth_model")),
            normal_model=effect_normal.normalize_normal_model(data.get("video_normal_model")),
        )
        inv_by_id = {it["shot_id"]: it for it in inv_items}
        for sid, entry in stacks_map.items():
            raw_fx = entry.get("effects") if isinstance(entry, dict) else None
            if not isinstance(raw_fx, list):
                continue
            rids = {r["id"] for r in ((inv_by_id.get(sid) or {}).get("regions") or [])}
            try:
                effect_enhancement.check_stack(raw_fx, rids)
            except Exception as exc:
                errors.append(f"Shot {sid} WebGPU effect stack invalid: {exc}")

    # 5. Subtitle translation & bilingual refinement checks (when spoken audio exists)
    if spoken_audio is not None:
        from h3_app.storyboard.subtitles import source_digest
        from h3_ui.soundstage.page_common import timeline_payload

        base_lines = (timeline_payload(result_settings(spoken_audio)) or {}).get("lines") or []
        base_digest = source_digest([{"text": str(ln.get("text") or "")} for ln in base_lines]) if base_lines else ""
        active_lang = str(data.get("video_subtitle_translation_language") or "").strip()
        trans_cache = data.get("subtitle_translations") if isinstance(data.get("subtitle_translations"), dict) else {}
        if active_lang and active_lang in trans_cache:
            trec = trans_cache[active_lang]
            if isinstance(trec, dict):
                if trec.get("source") and base_digest and trec["source"] != base_digest:
                    warnings.append(f"Subtitle translation for '{active_lang}' has a stale source digest (audio mix changed).")
                ttexts = trec.get("texts") or []
                if base_lines and len(ttexts) != len(base_lines):
                    errors.append(f"Subtitle translation for '{active_lang}' has {len(ttexts)} entries, expected {len(base_lines)}.")
                empty_tr = sum(1 for t in ttexts if not str(t or "").strip())
                if empty_tr:
                    warnings.append(f"Subtitle translation for '{active_lang}' has {empty_tr} blank line(s).")
        refined_rec = data.get("subtitle_refined_lines") if isinstance(data.get("subtitle_refined_lines"), dict) else None
        if refined_rec and isinstance(refined_rec.get("lines"), list) and refined_rec["lines"]:
            if refined_rec.get("source") and base_digest and refined_rec["source"] != base_digest:
                warnings.append("subtitle_refined_lines has a stale source digest (will be ignored at playback).")
            rlines = refined_rec["lines"]
            stray_punct = sum(1 for ln in rlines if re.search(r"\s+[,.;:!?](?:\s|$)", str(ln.get("text") or "")))
            if stray_punct:
                warnings.append(f"subtitle_refined_lines has {stray_punct} line(s) with stray spaces before punctuation.")
            long_lines = sum(1 for ln in rlines if (float(ln.get("end") or 0) - float(ln.get("start") or 0)) > 14.0)
            if long_lines:
                warnings.append(f"subtitle_refined_lines has {long_lines} unsplit line(s) longer than 14s.")
            if active_lang and refined_rec.get("language") == active_lang:
                empty_ref_tr = sum(1 for ln in rlines if not str(ln.get("translation") or "").strip())
                if empty_ref_tr:
                    warnings.append(f"subtitle_refined_lines ({active_lang}) has {empty_ref_tr} line(s) missing translation.")
                misaligned = 0
                for ln in rlines:
                    en_len = len(str(ln.get("text") or "").strip())
                    tr_len = len(str(ln.get("translation") or "").strip())
                    if en_len >= 85 and tr_len > 0 and tr_len <= 10:
                        misaligned += 1
                    elif tr_len >= 42 and en_len > 0 and en_len <= 22:
                        misaligned += 1
                if misaligned:
                    warnings.append(f"subtitle_refined_lines ({active_lang}) has {misaligned} likely misaligned EN<->translation split(s).")

    return errors, warnings


def cmd_validate(args: argparse.Namespace) -> int:
    errors, warnings = _validate_soundstage_project(args.workspace, args.project)
    print(f"Validation for Soundstage project '{args.project}': {len(errors)} error(s), {len(warnings)} warning(s)")
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    if errors:
        raise SystemExit(1)
    if args.strict and warnings:
        raise SystemExit(1)
    print("VALIDATION PASSED!")
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    import httpx
    from h3_app.project_transfer.remote import push_remote_projects
    from h3_app.virtual_hosts import store as vh_store

    if args.kind == "soundstage" and not args.skip_validate:
        errors, warnings = _validate_soundstage_project(args.workspace, args.project)
        for w in warnings:
            print(f"  [WARN]  {w}")
        if errors:
            for e in errors:
                print(f"  [ERROR] {e}")
            raise SystemExit(f"Refusing to push invalid Soundstage project '{args.project}' ({len(errors)} errors). Fix errors or pass --skip-validate.")

    store, runtime = _make_runtime(args.workspace)
    headers = _auth_headers(args.api_key)
    selections: list[tuple[str, str, str | None]] = [(args.kind, args.project, args.project)]

    if args.with_avatars and args.kind == "soundstage":
        data, _ = store.soundstage_project(args.project)
        av_store = vh_store.VirtualHostStore.for_runtime(runtime)
        for aid in _bound_avatar_ids(data):
            entry = av_store.get_custom_avatar(aid)
            if entry is not None:
                selections.append(("virtual_host", aid, str(entry.get("name") or aid)))

    print(f"Pushing {len(selections)} item(s) to {args.url} (conflict={args.conflict})...")
    results = push_remote_projects(
        args.url,
        selections,
        store=store,
        runtime=runtime,
        conflict=args.conflict,
        headers=headers,
        storyboard_takes="all",
        progress=lambda msg: print(f"  [push] {msg}", flush=True),
    )
    print("Push results:", json.dumps(results, indent=2, ensure_ascii=False))
    bad = [r for r in results if r.get("status") not in ("imported", "overwritten", "up_to_date")]
    if bad:
        raise SystemExit(f"Push failed for: {bad}")

    if args.verify and args.kind == "soundstage":
        base = args.url.rstrip("/")
        print("\nVerifying Soundstage project live on Workshop...")
        with httpx.Client(timeout=45.0, headers=headers) as client:
            r = client.get(f"{base}/soundstage/api/project", params={"name": args.project})
            r.raise_for_status()
            proj = r.json()
            video = proj.get("video") or {}
            rows = (video.get("plan") or {}).get("rows") or []
            counts = (video.get("plan") or {}).get("counts") or {}
            enh_shots = (video.get("effect_enhancement") or {}).get("shots") or []
            applied = [s for s in enh_shots if s.get("effects")]
            hf_ok = 0
            vid_ok = 0
            for row in rows:
                if row.get("hyperframe_url"):
                    rh = client.get(f"{base}{row['hyperframe_url']}")
                    if rh.status_code != 200:
                        raise SystemExit(f"HyperFrame HTTP {rh.status_code}: {row['hyperframe_url']}")
                    hf_ok += 1
                if isinstance(row.get("video"), dict) and row["video"].get("enabled") and row["video"].get("state") == "ready":
                    rv = client.get(f"{base}{row['video_url']}", headers={"Range": "bytes=0-31"})
                    if rv.status_code not in (200, 206):
                        raise SystemExit(f"Video HTTP {rv.status_code}: {row['video_url']}")
                    vid_ok += 1
            mask_urls = [rg["url"] for s in applied for rg in (s.get("regions") or []) if rg.get("url")]
            sample_masks = mask_urls[: min(len(mask_urls), 12)]
            for m_url in sample_masks:
                rm = client.get(f"{base}{m_url}")
                if rm.status_code != 200 or rm.content[:8] != b"\x89PNG\r\n\x1a\n":
                    raise SystemExit(f"Mask invalid ({rm.status_code}): {m_url}")
            av_checked = 0
            if args.with_avatars:
                av_ids = _bound_avatar_ids(store.soundstage_project(args.project)[0])
                if av_ids:
                    ra = client.get(f"{base}/soundstage/api/avatars")
                    ra.raise_for_status()
                    remote_av = {a.get("id") for a in (ra.json().get("avatars") or [])}
                    missing_av = [aid for aid in av_ids if aid not in remote_av]
                    if missing_av:
                        raise SystemExit(f"Bound custom avatar(s) missing on remote Workshop: {missing_av}")
                    av_checked = len(av_ids)
            print(
                f"VERIFIED LIVE: {len(rows)} shots | drawn={counts.get('drawn', 0)} | "
                f"WebGPU stacks={len(applied)}/{len(enh_shots)} | "
                f"HyperFrames={hf_ok} | ready videos={vid_ok} | "
                f"masks={len(mask_urls)} (sampled {len(sample_masks)} HTTP 200)"
                + (f" | avatars={av_checked} verified" if av_checked else "")
            )
    return 0


def _load_project_inventory(workspace: Path, project: str, *, require_spoken_for_items: bool = False) -> dict[str, Any]:
    from h3_app.soundstage import visuals
    from h3_app.soundstage.geometry import depth as effect_depth, inventory as effects_pass, normal as effect_normal
    from h3_app.soundstage.results import planning_audio, result_settings
    from h3_app.soundstage.visual_plan import compile_plan, subjects as plan_subjects
    from h3_app.soundstage.visual_production import project_cues
    from h3_app.soundstage.visual_timing import preview_settings

    store, runtime = _make_runtime(workspace)
    data, result_path_str = store.soundstage_project(project)
    spoken_audio = Path(result_path_str) if result_path_str else None
    audio = spoken_audio if spoken_audio is not None else planning_audio(project, runtime.output_dir)
    stills_folder = visuals.stills_dir(audio, runtime.output_dir)
    saved = visuals.read_plan(audio) or (data.get("visual_plan") if isinstance(data.get("visual_plan"), dict) else None)
    if not saved or not isinstance(saved.get("plan"), dict):
        return {
            "store": store,
            "runtime": runtime,
            "data": data,
            "spoken_audio": spoken_audio,
            "stills_folder": stills_folder,
            "saved": saved,
            "plan": None,
            "rows": [],
            "duration": 0.0,
            "compiled": [],
            "items": [],
        }
    plan = saved["plan"]
    rows = plan.get("shots") or []
    if spoken_audio is not None:
        duration = float(result_settings(spoken_audio).get("duration") or 0.0)
    else:
        prev = preview_settings(
            str(data.get("text") or ""),
            cues=plan.get("script_cues") or project_cues(data, lambda: runtime),
        )
        duration = float(prev.get("duration") or max(10.0, len(rows) * 6.0))
    stills_rec = visuals.read_stills(audio, runtime.output_dir) or {}
    compiled = compile_plan(
        plan, duration, saved["style"], saved["limit"], orientation=data.get("video_orientation") or "landscape"
    )
    stills_by_id = {s["shot_id"]: s for s in (stills_rec.get("shots") or []) if s.get("shot_id")}
    subj_list = [{"key": k, "kind": kind, "anchor": anchor} for k, (kind, anchor) in plan_subjects(plan).items()]
    inv_rows = [
        {
            **row,
            "index": i,
            "shot_id": row.get("id") or f"shot_{i + 1}",
            "image_file": (stills_by_id.get(row.get("id") or f"shot_{i + 1}") or {}).get("image") or "",
            "start": round(compiled[i].first / visuals.FPS, 2),
            "end": round((compiled[i].first + compiled[i].frames) / visuals.FPS, 2),
        }
        for i, row in enumerate(rows)
    ]
    items = (
        effects_pass.inventory(
            audio,
            runtime.output_dir,
            inv_rows,
            subj_list,
            data,
            depth_model=effect_depth.normalize_depth_model(data.get("video_depth_model")),
            normal_model=effect_normal.normalize_normal_model(data.get("video_normal_model")),
        )
        if (spoken_audio is not None or not require_spoken_for_items)
        else []
    )
    return {
        "store": store,
        "runtime": runtime,
        "data": data,
        "spoken_audio": spoken_audio,
        "stills_folder": stills_folder,
        "saved": saved,
        "plan": plan,
        "rows": rows,
        "duration": duration,
        "compiled": compiled,
        "items": items,
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    from PIL import Image, ImageDraw
    from h3_app.soundstage import visuals

    ctx = _load_project_inventory(args.workspace, args.project, require_spoken_for_items=True)
    data = ctx["data"]
    spoken_audio = ctx["spoken_audio"]
    stills_folder = ctx["stills_folder"]
    if ctx["plan"] is None:
        print(f"Project '{args.project}' has no visual plan yet (spoken={bool(spoken_audio)}).")
        return 0
    rows = ctx["rows"]
    duration = ctx["duration"]
    compiled = ctx["compiled"]
    items = ctx["items"]
    inv_by_id = {it["shot_id"]: it for it in items}

    modes = {"image": 0, "motion": 0, "hybrid": 0}
    for r in rows:
        m = str(r.get("mode") or "image")
        modes[m] = modes.get(m, 0) + 1
    print(f"Project: {args.project}")
    audio_label = f"{duration:.2f}s" if spoken_audio is not None else "unspoken (preview clock)"
    print(f"  Audio: {audio_label} | Shots: {len(rows)} ({modes})")
    print(
        f"  Subtitle: style={data.get('video_subtitle_style') or 'cinema'} "
        f"avatar_size={50 if data.get('video_avatar_size') is None else data.get('video_avatar_size')} "
        f"box_opacity={30 if data.get('video_dialogue_opacity') is None else data.get('video_dialogue_opacity')}"
    )
    sub_lang = str(data.get("video_subtitle_translation_language") or "").strip()
    sub_disp = str(data.get("video_subtitle_translation_display") or "original").strip()
    ref_rec = data.get("subtitle_refined_lines") if isinstance(data.get("subtitle_refined_lines"), dict) else None
    if sub_lang or ref_rec:
        ref_cnt = len(ref_rec.get("lines") or []) if ref_rec else 0
        print(f"  Translation: lang={sub_lang or 'none'} display={sub_disp} refined_lines={ref_cnt}")
    print(f"  Bound custom avatars: {_bound_avatar_ids(data)}")
    print(f"  Inventory: {len(items)} drawn stills | {sum(1 for it in items if it.get('applied'))} with WebGPU stacks")
    print("\nShots:")
    for i, row in enumerate(rows):
        sid = row.get("id") or f"shot_{i + 1}"
        dur_str = f"{compiled[i].frames / visuals.FPS:5.2f}s" if spoken_audio is not None else f"cue={row.get('cue', '?'):<2}"
        mode = row.get("mode") or "image"
        it = inv_by_id.get(sid)
        reg_str = f"regs={len(it.get('regions') or [])} fx={len(it.get('applied') or [])}" if it else "no-still"
        vid = row.get("video") if isinstance(row.get("video"), dict) and row["video"].get("enabled") else None
        vid_str = ""
        if vid:
            rc = vid.get("rect") or {}
            wn = vid.get("window") or {}
            y0 = float(rc.get("y") or 0)
            y1 = y0 + float(rc.get("h") or 0)
            warn = " [BELOW-SAFE-ZONE!]" if (rc.get("preset") != "full" and (y0 < 9.5 or y1 > 65.0)) else ""
            mf = str(vid.get("media_file") or "").strip()
            mf_str = f" file={mf}" if mf else ""
            pr_str = "" if str(vid.get("description") or "").strip() else " [NO-PROMPT]"
            vid_str = f" | video={vid.get('state')} {rc.get('preset')} y={y0:.0f}..{y1:.0f}% win={wn.get('start')}..{wn.get('end')}s{mf_str}{pr_str}{warn}"
        hf = row.get("hyperframe") if mode in ("motion", "hybrid") else None
        hf_str = f" | hf=rev{hf.get('revision') or 0}" if isinstance(hf, dict) else ""
        print(f"  #{i + 1:02d} {sid:8s} {mode:6s} {dur_str}  {reg_str:16s}{hf_str}{vid_str}")

    if args.sheets:
        out_dir = Path(args.sheets)
        out_dir.mkdir(parents=True, exist_ok=True)
        colors = [(56, 189, 248), (245, 158, 11), (52, 211, 153), (244, 114, 182), (167, 139, 250), (248, 113, 113)]
        per_sheet = 9
        for page_idx in range(0, len(items), per_sheet):
            chunk = items[page_idx : page_idx + per_sheet]
            cols = 3
            tw, th, pad, lh = 560, 315, 14, 30
            nrows = (len(chunk) + cols - 1) // cols
            canvas = Image.new("RGB", (cols * (tw + pad) + pad, nrows * (th + lh + pad) + pad), (14, 18, 26))
            cdraw = ImageDraw.Draw(canvas)
            for idx, it in enumerate(chunk):
                with Image.open(stills_folder / it["image"]) as im:
                    im = im.convert("RGB")
                    W, H = im.size
                    draw = ImageDraw.Draw(im)
                    for ri, rg in enumerate(it.get("regions") or []):
                        box = rg.get("box") or []
                        if len(box) == 4:
                            x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
                            col = colors[ri % len(colors)]
                            draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
                            z = rg.get("depth_m")
                            tag = f"{rg['id']}:{rg['label']} ({z:.1f}m)" if isinstance(z, (int, float)) else f"{rg['id']}:{rg['label']}"
                            draw.rectangle([x0, max(0, y0 - 24), min(W, x0 + len(tag) * 8 + 10), y0], fill=(10, 14, 22))
                            draw.text((x0 + 4, max(0, y0 - 20)), tag, fill=col)
                    im.thumbnail((tw, th))
                r_i, c_i = divmod(idx, cols)
                x = pad + c_i * (tw + pad)
                y = pad + r_i * (th + lh + pad)
                canvas.paste(im, (x, y))
                cdraw.rectangle([x, y + th, x + tw, y + th + lh], fill=(22, 29, 42))
                cdraw.text((x + 8, y + th + 7), f"{it['shot_id']} · {len(it.get('regions') or [])} reg · {len(it.get('applied') or [])} fx", fill=(241, 245, 249))
            sheet_path = out_dir / f"sheet_{(page_idx // per_sheet) + 1}.jpg"
            canvas.save(sheet_path, "JPEG", quality=88)
            print(f"Saved contact sheet: {sheet_path}")
    return 0


def cmd_audit_segments(args: argparse.Namespace) -> int:
    from h3_app.gpt_image import read_dotenv
    from h3_app.soundstage.effect_regions import MASK_FOLDER
    from h3_app.soundstage.geometry import segment_audit

    if args.decision:
        for k, v in read_dotenv().items():
            if v and k not in os.environ:
                os.environ[k] = v

    ctx = _load_project_inventory(args.workspace, args.project)
    stills_folder = ctx["stills_folder"]
    if ctx["plan"] is None:
        print(f"Project '{args.project}' has no visual plan yet.")
        return 0
    items = ctx["items"]
    only_shots = {s.strip() for s in str(args.shots or "").split(",") if s.strip()}
    role_filter = {r.strip().lower() for r in str(args.roles or "").split(",") if r.strip()}

    flagged_rows: list[dict[str, Any]] = []
    all_reports: list[dict[str, Any]] = []
    total_regs = 0
    decision_shots = 0
    for it in items:
        if only_shots and it["shot_id"] not in only_shots:
            continue
        regs = it.get("regions") or []
        if role_filter:
            regs = [r for r in regs if str(r.get("role") or "").lower() in role_filter]
        if not regs:
            continue
        _, rep = segment_audit.audit_shot_regions(
            stills_folder,
            it["image"],
            regs,
            depth_file=it.get("depth_file"),
            use_decision=bool(args.decision),
            write_sidecar=True,
        )
        all_reports.append({"shot_id": it["shot_id"], **rep})
        total_regs += int(rep.get("total_regions") or 0)
        if rep.get("decision_used"):
            decision_shots += 1
        for rr in rep.get("regions") or []:
            if rr.get("flagged"):
                flagged_rows.append({
                    "shot_id": it["shot_id"],
                    "image": it["image"],
                    "depth_file": it.get("depth_file") or "",
                    "still_path": str(stills_folder / it["image"]),
                    "mask_path": str(stills_folder / MASK_FOLDER / str(rr.get("mask") or "")),
                    **rr,
                })

    sev_rank = {"high": 0, "medium": 1, "ok": 2}
    flagged_rows.sort(key=lambda r: (sev_rank.get(r.get("severity", "ok"), 2), int(r.get("score", 100))))

    print(
        f"Segment audit for '{args.project}': {len(all_reports)} shot(s), {total_regs} region(s), "
        f"{len(flagged_rows)} flagged (decision={decision_shots}/{len(all_reports)} shots)"
    )
    if flagged_rows:
        print("\nPrioritized flagged segments (NEVER deleted — score & flag only):")
        for row in flagged_rows:
            dstr = ",".join(row.get("defects") or ()) or "-"
            print(
                f"  [{row['severity'].upper():6s}] {row['shot_id']:8s} {row['id']:9s} "
                f"({row['role']:9s}) score={row['score']:3d}  defects={dstr:30s}  "
                f"action={row['recommended_action']}  label={row['label']}"
            )
    else:
        print("  No segments flagged.")

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "project": args.project,
            "total_shots": len(all_reports),
            "total_regions": total_regs,
            "flagged_count": len(flagged_rows),
            "decision_shots": decision_shots,
            "flagged": flagged_rows,
            "shots": all_reports,
        }
        json_path = out_dir / "flagged_segments.json"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved audit JSON: {json_path}")
        per_sheet = 6
        for idx in range(0, len(flagged_rows), per_sheet):
            chunk = flagged_rows[idx : idx + per_sheet]
            sheet_path = out_dir / f"flagged_sheet_{(idx // per_sheet) + 1}.jpg"
            saved_sheet = segment_audit.render_flagged_contact_sheet(chunk, sheet_path, cols=1)
            if saved_sheet is not None:
                print(f"Saved flagged contact sheet: {saved_sheet}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex((args.host, args.port)) == 0:
            raise SystemExit(f"Port {args.host}:{args.port} is already in use. Stop the existing server or pass --port <other>.")

    os.environ["H3_CPU_ONLY"] = "1"
    os.environ.setdefault("H3_LOCAL_GPU", "auto")
    os.environ["ENABLE_CLOUDFLARE_TUNNEL"] = "false"
    os.environ["GRADIO_SHARE"] = "false"

    from h3_gpu import local_gpu_summary

    gpu_info = local_gpu_summary()
    if gpu_info["workshop_assist"]:
        label = f"{gpu_info['gpu_name']} ({gpu_info['vram_mib']} MiB)" if gpu_info["gpu_name"] else "forced"
        print(
            f"[local-workshop] Local GPU assist enabled: {label} — "
            "VoiceDesign, Stable Audio, Dub/ASR tools, Kandinsky ImageSR Flash",
            flush=True,
        )

    from h3_app.gpt_image import read_dotenv

    for k, v in read_dotenv().items():
        if v and k not in os.environ:
            os.environ[k] = v

    import h3_workshop

    store, runtime = _make_runtime(args.workspace)
    ui = h3_workshop.build_ui(None, (runtime, store))
    h3_workshop._start_private_project_transfer(runtime, store)
    server = h3_workshop._server(ui, runtime, host=args.host, port=args.port)
    print(
        f"[local-workshop] Storage: {_workspace_label(args.workspace, runtime)}",
        flush=True,
    )
    print(
        f"[local-workshop] Ready at http://{args.host}:{args.port}/soundstage/ "
        f"(full UI at http://{args.host}:{args.port})",
        flush=True,
    )
    server.run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prism Soundstage ↔ Persistent Workshop sync & local review CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ws_help = "Local workspace directory (default: shared local Studio/Workshop storage under h3/)."

    p_list = sub.add_parser("list", help="List projects & virtual hosts locally or on a remote Workshop.")
    p_list.add_argument("--url", default=os.getenv("H3_WORKSHOP_URL", ""), help="Remote Workshop/Studio URL (omit for local storage).")
    p_list.add_argument("--workspace", default="", help=ws_help)
    p_list.add_argument("--local", action="store_true", help="List local storage even if H3_WORKSHOP_URL is set.")
    p_list.add_argument("--api-key", default=os.getenv("H3_WORKSHOP_API_KEY", ""))
    p_list.set_defaults(func=cmd_list)

    p_chars = sub.add_parser("characters", help="List reusable existing Virtual Hosts (with default voices) and saved voices in a local workspace.")
    p_chars.add_argument("--workspace", default="", help=ws_help)
    p_chars.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_chars.set_defaults(func=cmd_characters)

    p_pull = sub.add_parser("pull", help="Pull a project from a remote Workshop into a local workspace.")
    p_pull.add_argument("--url", default=os.getenv("H3_WORKSHOP_URL", ""), required=not os.getenv("H3_WORKSHOP_URL"))
    p_pull.add_argument("--project", required=True, help="Project name or ID.")
    p_pull.add_argument("--kind", default="soundstage", help="Project kind (default: soundstage).")
    p_pull.add_argument("--workspace", default="", help=ws_help)
    p_pull.add_argument("--conflict", default="overwrite", choices=("overwrite", "rename", "skip"))
    p_pull.add_argument("--with-avatars", action="store_true", help="Also pull bound custom virtual_host avatars.")
    p_pull.add_argument("--api-key", default=os.getenv("H3_WORKSHOP_API_KEY", ""))
    p_pull.set_defaults(func=cmd_pull)

    p_val = sub.add_parser("validate", help="Validate a local Soundstage project against repo script/cast/plan/HyperFrame/VFX rules.")
    p_val.add_argument("--workspace", default="", help=ws_help)
    p_val.add_argument("--project", required=True, help="Soundstage project name.")
    p_val.add_argument("--strict", action="store_true", help="Treat warnings as errors.")
    p_val.set_defaults(func=cmd_validate)

    p_push = sub.add_parser("push", help="Push a local project back to a remote Workshop.")
    p_push.add_argument("--url", default=os.getenv("H3_WORKSHOP_URL", ""), required=not os.getenv("H3_WORKSHOP_URL"))
    p_push.add_argument("--project", required=True, help="Project name or ID.")
    p_push.add_argument("--kind", default="soundstage", help="Project kind (default: soundstage).")
    p_push.add_argument("--workspace", default="", help=ws_help)
    p_push.add_argument("--conflict", default="overwrite", choices=("overwrite", "rename", "skip"))
    p_push.add_argument("--with-avatars", action="store_true", help="Also push bound custom virtual_host avatars.")
    p_push.add_argument("--verify", action="store_true", help="Run live HTTP verification after pushing.")
    p_push.add_argument("--skip-validate", action="store_true", help="Bypass pre-push Soundstage validation.")
    p_push.add_argument("--api-key", default=os.getenv("H3_WORKSHOP_API_KEY", ""))
    p_push.set_defaults(func=cmd_push)

    p_ins = sub.add_parser("inspect", help="Inspect a local Soundstage project and optionally render contact sheets.")
    p_ins.add_argument("--workspace", default="", help=ws_help)
    p_ins.add_argument("--project", required=True, help="Soundstage project name.")
    p_ins.add_argument("--sheets", default="", help="Optional output folder for SAM/depth contact sheets.")
    p_ins.set_defaults(func=cmd_inspect)

    p_aud = sub.add_parser("audit-segments", help="Score and flag SAM 3.1 segments using depth geometry + optional gemini-decision-2.")
    p_aud.add_argument("--workspace", default="", help=ws_help)
    p_aud.add_argument("--project", required=True, help="Soundstage project name.")
    p_aud.add_argument("--decision", action="store_true", help="Enable multi-aspect gemini-decision-2 scoring on zoomed 2-panel crops.")
    p_aud.add_argument("--roles", default="", help="Optional comma-separated role filter (e.g. character,object).")
    p_aud.add_argument("--shots", default="", help="Optional comma-separated shot_id filter (e.g. lot-45,lot-02).")
    p_aud.add_argument("--out", default="", help="Optional output folder for flagged_segments.json and zoomed contact sheets.")
    p_aud.set_defaults(func=cmd_audit_segments)

    p_srv = sub.add_parser("serve", help="Run a local CPU Workshop over local Studio/Workshop storage (or an explicit --workspace).")
    p_srv.add_argument("--workspace", default="", help=ws_help)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7861)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
