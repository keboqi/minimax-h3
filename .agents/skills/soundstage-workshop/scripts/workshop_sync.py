"""Reusable CLI for Prism Soundstage ↔ Persistent Workshop sync, inspection, and local review.

Subcommands:
  list      List projects and custom virtual hosts on a remote Workshop/Studio.
  checkpoint  List, create or restore local project archives as separate copies.
  impact    Preview selective redraw, video and 3D object regeneration targets.
  preflight  Report saved production readiness with the editor rules (requires Node.js).
  review    Produce a shared timestamped review, mask/effect audit, notes & export preflight report.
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


def _validate_soundstage_project(workspace: Path, project_name: str) -> tuple[list[str], list[str]]:
    """Run Soundstage's shared production validator (same checks as the editor Review mode)."""
    from h3_app.soundstage.review import review_project

    store, runtime = _make_runtime(workspace)
    report = review_project(store, runtime, project_name)
    return report["errors"], report["warnings"]


def cmd_checkpoint(args: argparse.Namespace) -> int:
    from h3_app.soundstage.checkpoints import list_checkpoints, restore_checkpoint, save_checkpoint

    store, runtime = _make_runtime(args.workspace)
    if args.label is not None:
        result = {"id": save_checkpoint(store, runtime, args.project, args.label)}
    elif args.restore is not None:
        result = {"name": restore_checkpoint(store, runtime, args.project, args.restore)}
    else:
        result = {"items": list_checkpoints(store, args.project)}
    print(json.dumps(result, indent=2))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    """Use the same saved project payload and summary as the CPU editor."""
    import subprocess
    import shutil
    from h3_app.soundstage.results import clips_dir
    from h3_ui.soundstage.page import project_payload
    from h3_ui.soundstage.page_video import video_payload
    from h3_ui.soundstage.project_visuals import planning_export

    node = shutil.which("node")
    if not node:
        raise SystemExit("Preflight requires Node.js 22.12+ on PATH for the editor readiness rules.")
    store, runtime = _make_runtime(args.workspace)
    data, path = store.soundstage_project(args.project)
    result = path if path and Path(path).is_file() else None
    project = project_payload(args.project, data, result, clips_dir(runtime.output_dir), lambda: runtime)
    project["video"] = video_payload(args.project, data, result, planning_export(runtime),
                                     store=store, timeline=project["result"])
    program = """
        import {readFileSync} from "node:fs";
        import {computeGenerationOverview} from "./h3_ui/soundstage/page/generation_center.js";
        const project = JSON.parse(readFileSync(0, "utf8"));
        const {issues, pendingCount, stagesDone, stagesTotal, canRender, exportInfo} =
            computeGenerationOverview(project, {video: {}});
        console.log(JSON.stringify({project:project.name, issues, pendingCount, stagesDone,
            stagesTotal, canRender, exportInfo}));
    """
    if args.cmd == "impact":
        rows = project["video"]["plan"]["rows"]
        selection = args.shots or list(range(1, len(rows) + 1))
        if any(i < 1 or i > len(rows) for i in selection):
            raise SystemExit("Select one-based shot numbers from the current plan.")
        project["selection"] = [rows[i - 1]["shot_id"] for i in selection]
        project["onlyChanges"] = not args.all
        program = """
            import {readFileSync} from "node:fs";
            import {impact} from "./h3_ui/soundstage/page/production.js";
            const p = JSON.parse(readFileSync(0, "utf8"));
            const {locked,images,videos,models3d,dependents} = impact(p,new Set(p.selection),p.onlyChanges);
            const ids = rows => rows.map(row=>row.shot_id);
            console.log(JSON.stringify({project:p.name,selection:p.selection,locked,
                draw:ids(images),generateVideo:ids(videos),generateModel3d:ids(models3d || []),reviewMasksAndDepth:ids(dependents)}));
        """
    process = subprocess.run([node, "--input-type=module", "-e", program], cwd=_REPO_ROOT,
                             input=json.dumps(project), encoding="utf-8", stdout=subprocess.PIPE, check=True)
    report = json.loads(process.stdout)
    if args.cmd == "impact":
        print(json.dumps(report, indent=2))
        return 0
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{args.project} · {report['stagesDone']}/{report['stagesTotal']} stages ready"
              f" · {report['pendingCount']} pending")
        for issue in report["issues"]:
            print(f"  [{issue['severity']}] {issue['screen']} · {issue['label']}")
    incomplete = bool(report["issues"]) or report["stagesDone"] < report["stagesTotal"]
    return int(args.strict and incomplete)


def cmd_review(args: argparse.Namespace) -> int:
    from h3_app.soundstage.review import review_project

    store, runtime = _make_runtime(args.workspace)
    report = review_project(store, runtime, args.project)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        s = report["summary"]
        ap = report["approval"]
        pf = report["export_preflight"]
        print(
            f"Review for '{args.project}' · approval={ap['status']} · "
            f"{s['errors']} blocker(s), {s['active_warnings']} warning(s), {s['open_notes']} open note(s) · "
            f"export={'ready' if pf['can_export'] else 'blocked'}"
        )
        for item in report["issues"]:
            if item["ignored"]:
                continue
            ts = f" @ {int(item['time'] // 60):02d}:{int(item['time'] % 60):02d}" if item.get("time") is not None else ""
            shot_str = f" Shot {item['shot'] + 1}" if item.get("shot") is not None else ""
            print(f"  [{item['severity'].upper():7s}] [{item['category']}]{shot_str}{ts} · {item['detail']}")
        fx = report["masks_effects"]
        if fx.get("flagged_shots"):
            print(f"  Masks & Effects flagged shots ({len(fx['flagged_shots'])}):")
            for row in fx["flagged_shots"]:
                label = f"Shot {row['shot'] + 1}" if row.get("shot") is not None else row["shot_id"]
                print(f"    - {label}: {', '.join(row['reasons'])}")
        if report["notes"]:
            print(f"  Timestamped notes ({len(report['notes'])}):")
            for n in report["notes"]:
                t = n["time"]
                print(f"    - [{n['status']}] {int(t // 60):02d}:{int(t % 60):02d} ({n['category']}): {n['text']}")
    if args.strict and (report["summary"]["errors"] > 0 or report["summary"]["active_warnings"] > 0 or report["summary"]["open_notes"] > 0):
        return 1
    return 0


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
            m3d_ok = 0
            concept_ok = 0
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
                if isinstance(row.get("model3d"), dict) and row["model3d"].get("enabled") and row["model3d"].get("state") == "ready":
                    m3d_url = row.get("model3d_url") or ""
                    if not m3d_url:
                        raise SystemExit(f"Ready 3D object slot on {row.get('shot_id')} is missing model3d_url")
                    rm3 = client.get(f"{base}{m3d_url}", headers={"Range": "bytes=0-15"})
                    if rm3.status_code not in (200, 206) or not rm3.content.startswith(b"glTF"):
                        raise SystemExit(f"3D GLB invalid ({rm3.status_code}): {m3d_url}")
                    m3d_ok += 1
                if row.get("model3d_concept_url"):
                    rc = client.get(f"{base}{row['model3d_concept_url']}")
                    if rc.status_code != 200:
                        raise SystemExit(f"3D concept image HTTP {rc.status_code}: {row['model3d_concept_url']}")
                    concept_ok += 1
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
                f"HyperFrames={hf_ok} | ready videos={vid_ok} | ready 3D={m3d_ok}"
                + (f" (concepts={concept_ok})" if concept_ok else "")
                + f" | masks={len(mask_urls)} (sampled {len(sample_masks)} HTTP 200)"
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
    draw_eng = str(data.get("video_engine") or "default").strip()
    m3d_eng = str(data.get("video_model3d_engine") or "").strip()
    m3d_eng_label = m3d_eng if m3d_eng else f"same as draw shots ({draw_eng})"
    print(f"  Image model: {draw_eng} | 3D object image model: {m3d_eng_label}")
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
        m3d = row.get("model3d") if isinstance(row.get("model3d"), dict) and row["model3d"].get("enabled") else None
        m3d_str = ""
        if m3d:
            rc = m3d.get("rect") or {}
            wn = m3d.get("window") or {}
            mot = m3d.get("motion") or {}
            y0 = float(rc.get("y") or 0)
            y1 = y0 + float(rc.get("h") or 0)
            warn = " [BELOW-SAFE-ZONE!]" if (rc.get("preset") != "full" and (y0 < 9.5 or y1 > 65.0)) else ""
            mf = str(m3d.get("media_file") or "").strip()
            mf_str = f" file={mf}" if mf else ""
            eng_str = f" img={m3d.get('image_engine')}" if str(m3d.get("image_engine") or "").strip() else ""
            con_str = " +concept" if str(m3d.get("concept_image") or "").strip() else ""
            pr_str = "" if str(m3d.get("description") or "").strip() else " [NO-PROMPT]"
            m3d_str = (
                f" | 3d={m3d.get('state')} {rc.get('preset')} y={y0:.0f}..{y1:.0f}% "
                f"win={wn.get('start')}..{wn.get('end')}s motion={mot.get('preset') or 'turntable'}"
                f"{eng_str}{mf_str}{con_str}{pr_str}{warn}"
            )
        hf = row.get("hyperframe") if mode in ("motion", "hybrid") else None
        hf_str = f" | hf=rev{hf.get('revision') or 0}" if isinstance(hf, dict) else ""
        print(f"  #{i + 1:02d} {sid:8s} {mode:6s} {dur_str}  {reg_str:16s}{hf_str}{vid_str}{m3d_str}")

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

    checkpoints = sub.add_parser("checkpoint", help="List saved checkpoints, create one, or restore a copy.")
    checkpoints.add_argument("--project", required=True)
    checkpoints.add_argument("--workspace", default="", help=ws_help)
    mode = checkpoints.add_mutually_exclusive_group()
    mode.add_argument("--label", help="Create a full local archive under this label.")
    mode.add_argument("--restore", help="Restore a checkpoint ID as a separate project.")
    checkpoints.set_defaults(func=cmd_checkpoint)

    impact = sub.add_parser("impact", help="Preview selected regeneration targets, without running generation.")
    impact.add_argument("--project", required=True)
    impact.add_argument("--workspace", default="", help=ws_help)
    impact.add_argument("--shots", type=int, nargs="+", help="One-based shot numbers (default entire plan).")
    impact.add_argument("--all", action="store_true", help="Include unchanged, unlocked assets.")
    impact.set_defaults(func=cmd_preflight)

    preflight = sub.add_parser("preflight", help="Read saved CPU editor readiness and issues locally.")
    preflight.add_argument("--workspace", default="", help=ws_help)
    preflight.add_argument("--project", required=True)
    preflight.add_argument("--json", action="store_true")
    preflight.add_argument("--strict", action="store_true", help="Exit 1 for issues or incomplete stages.")
    preflight.set_defaults(func=cmd_preflight)

    p_rev = sub.add_parser("review", help="Produce a shared timestamped review, mask/effect audit, notes & export preflight report.")
    p_rev.add_argument("--workspace", default="", help=ws_help)
    p_rev.add_argument("--project", required=True, help="Soundstage project name.")
    p_rev.add_argument("--json", action="store_true", help="Print structured JSON report.")
    p_rev.add_argument("--strict", action="store_true", help="Exit 1 if any blockers, active warnings, or open notes remain.")
    p_rev.set_defaults(func=cmd_review)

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
