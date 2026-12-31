---
name: soundstage-workshop
description: >-
  Create, critique, revise, sync or troubleshoot Prism Soundstage projects.
  Use for Advanced Drama 3 ensemble scripts, layered sounds, shot planning,
  HyperFrames, video slots (including the 250-clip stock video library), 3D
  object slots (.glb / Kandinsky3D), masks, VFX, virtual-host subtitles, CPU
  Workshop review and saved-take remix issues. For standalone storyboards use
  storyboard-workshop.
---

# Soundstage Workshop Production Workflow

## 1. Scope & Reference Routing

- **Respect scope strictly**: Reuse the user's endpoint, workspace, and project. A local draft or refinement ends with a verified local save; skip remote pull/push unless requested. **Project only** means authoring editable scripts, direction, shot plans, and offline bundles — leave generation, downloads, paid calls, remix, rendering, export, and transfer to authorized steps.
- **Report truth, not assumptions**: Distinguish draft vs. generated vs. verified, estimated vs. measured duration, and planned vs. ready assets. An enabled button, valid bundle, or HTTP 200 alone never proves playback or job success.
- **Actively monitor long-running commands (never blindly wait)**: For any long-running sync, transfer, generation, export, or remote GPU step, do NOT rely on long timeouts or sit silently waiting. Always set a short `NotificationTimeoutSeconds` (`30–60` s) heartbeat, inspect live task logs / Studio job status / progress on every check-in to confirm real forward progress, and immediately diagnose/intervene if output stalls (without blindly resubmitting an in-flight remote job).
- **Load only the reference you need**:

| Task | Read first |
| --- | --- |
| New work or creative scene direction | [scene-direction.md](./references/scene-direction.md) |
| Editing existing projects, CPU review, or remix recovery | [review-and-remix.md](./references/review-and-remix.md) |
| Exact schemas, `y=10%..64%` safe band, HyperFrames, 3D objects, masks, WebGPU, subtitles | [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md) |
| Reusing the 250-clip stock video library (Reuse Gate & attachment) | [stock-video-library.md](./references/stock-video-library.md) |

---

## 2. Skill CLI Tooling

Run from repository root with `PYTHONPATH=.` (in Windows PowerShell 5.1, separate commands with `;`, not `&&`).

### Project sync, inspection & validation — [workshop_sync.py](./scripts/workshop_sync.py)

> **Unified local storage (default):** Omit `--workspace` (or pass `--workspace local`) to operate directly on the shared local Prism Studio / CPU Workshop storage (`h3/gradio_outputs`, `h3/ComfyUI/output`, `h3/gradio_outputs/.h3-workspace/` — projects, media, outputs, and Virtual Hosts) with **no extra sync**. Pass an explicit `--workspace <TEMP_DIR>` only when you want an isolated scratch copy.

| Command | Purpose |
| --- | --- |
| `list [--local \| --url <URL>]` | List projects and custom virtual hosts in shared local storage (default when `--url` is omitted) or on a remote Workshop/Studio. |
| `characters [--workspace <DIR>] [--json]` | List reusable Virtual Hosts (`default_voice_key`, style, look, `base.png`) and Voice Library entries. |
| `pull --url <URL> --project "<NAME>" [--workspace <DIR>] [--with-avatars]` | Incrementally pull a project (and bound `.bcpuppet` avatars) from a remote Workshop into local storage. |
| `inspect [--workspace <DIR>] --project "<NAME>" [--sheets <OUT>]` | Print spoken duration, draw/3D image models, shot modes, video & 3D object slots, HyperFrame revisions, SAM3 regions, depth/normals, WebGPU stacks, and avatars; optionally render contact sheets. |
| `impact --project "<NAME>" [--shots 1 3 7] [--all] [--workspace <DIR>]` | Read-only JSON selection preview (`draw`, `generateVideo`, `generateModel3d`, `reviewMasksAndDepth`) using the editor rules. Shot numbers start at 1. Default is missing or changed. Even with `--all`, protected shots are excluded. Requires Node.js. |
| `checkpoint --project "<NAME>" [--label "<LABEL>" \| --restore "<ID>"] [--workspace <DIR>]` | List local snapshots by original project name. A label creates an archive including project media. Restore imports a separate copy. Use an idle workspace for writes. |
| `preflight --project "<NAME>" [--workspace <DIR>] [--json] [--strict]` | Read saved CPU editor readiness and issue targets using the same Generation Center code (Node.js 22.12+). Strict exits 1 for any issue or incomplete stage, including a missing current Media render. |
| `review --project "<NAME>" [--workspace <DIR>] [--json] [--strict]` | Produce a shared timestamped production review report (automated checks, mask/effect audit, saved review notes, approval status, and export preflight) using the exact same engine as the editor's Review mode. |
| `validate [--workspace <DIR>] --project "<NAME>" [--strict]` | **Mandatory pre-push gate**: validates Drama 3 syntax/lint, voice sex & previews, `@subject` & `compile_plan`, `y=10%..64%` safe band, ready video & 3D `.glb` files & prompts, HyperFrame HTML, canonical mask regex, WebGPU stacks, and subtitles. |
| `audit-segments [--workspace <DIR>] --project "<NAME>" [--decision] [--out <DIR>]` | Score and **flag** (never delete) SAM 3.1 masks via Depth Pro 2 geometry checks + optional `gemini-decision-2` scoring. |
| `serve [--workspace <DIR>] [--port 7861]` | Start local CPU Workshop (`H3_CPU_ONLY=1`) over shared local storage (or `<DIR>`), auto-loading `.env` keys. |
| `push --url <URL> --project "<NAME>" [--workspace <DIR>] [--with-avatars] [--verify]` | Runs `validate` first, uploads project + bound avatars (and bundles any Media-referenced video/3D `.glb` assets) (`conflict=overwrite`), and optionally verifies live HTTP responses including HyperFrames, videos, 3D GLBs, and concept images. |

### Stock video library (250 clips · 2109s) — [stock_videos.py](./scripts/stock_videos.py)

| Command | Purpose |
| --- | --- |
| `status [--json]` | Show ready vs. total stock clips and duration per pack. |
| `search --style "<STYLE>" --slot <SLOT> [--brightness <B>] [--topic <T>] [--ready-only] [--json]` | Rank matching stock clips without loading all 250 entries into context. |
| `verify` | Validate `catalog.json` against Soundstage presets, layouts, templates, and on-disk `.mp4` files. |
| `export-batch [--pack <ID>] [--missing-only] --out <FILE.jsonl>` | Export MiniMax H3 `T2VA` batch JSONL for any missing clips. |

```powershell
$env:PYTHONPATH='.'
python .agents/skills/soundstage-workshop/scripts/stock_videos.py status
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py list --local
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py characters
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py validate --project "My Project" --strict
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py serve --port 7861
```

---

### Production readiness and continuous editing

- Use `preflight --project "<NAME>" --json` for saved project state. It excludes live jobs and browser drafts. Shot and line indices are zero-based in data and one-based in the UI. Use the existing strict validator for authoring and before pushing. A draft can pass validation while still needing production. Never generate or render just to clear preflight.
- Open Generation Center and follow a pending item to the editor. Check stale script or music against the last mix, missing video or 3D object slots, and outdated layers separately. “Ready to render” describes inputs. Verify playback and the current output separately. A disconnected poll does not authorize resubmission.
- In the editor use Find (Ctrl/Cmd+K) with `shot 12`, `line 20`, `script 8`, speaker names or sound names. Preserve playback position when switching screens. In Split layout drag the inspector divider, use arrow keys on it, or double-click to reset. Use Ctrl/Cmd+S to flush saves.
- If a queued edit fails, retain the tab and retry save. After reload in the same tab, review Recover edits against the current project before applying. Browser backups are best effort and do not cover generated assets or replace project backups.

### Precision editing and production assets

- Use Production → Range on a measured mix. I and O mark a region. Preview once or loop, use Shift + arrows for 24 fps steps, Ctrl/Cmd + wheel for pointer zoom and middle-drag for panning. Hold Alt to bypass snapping. Check the in/out times and adjacent cues.
- Audition A/B from Compare takes when alternatives exist. In Motion Studio → Source, compare saved HyperFrame revisions at the same time before activating any revision. Comparing does not select a new take or restore a revision.
- Before regeneration, inspect Production → Assets or run `impact`. Protect still/video/3D generation by shot ID and select only intended shots. Protection does not prevent manual replacements, plan changes or speech edits. Recheck locks after a replan. Review masks, depth, layers and camera effects after redraws. Generated clip prompt changes keep the old clip playable and flag it for review.
- Use Continuity to compare linked character appearances and review lighting changes. Use Stock for ready-only search and preview following the [reuse gate](./references/stock-video-library.md). Preserve the bespoke prompt. In Position, drag or resize, fit the 10–64% band and explicitly apply. Verify the saved composite in Stage.
- For an authorized local checkpoint, allow enough space for a full project archive. Confirm its ID in the list. Restore only on request, reopen the returned project name, and verify the mix, sidecars, character references and shot timing. Referenced external services and the global host library still depend on the workspace.

### Review and delivery

- Open **Review** in the top bar (or press `M` during playback to drop a timestamped note) to inspect automated production checks, step through issues with Previous/Next (with optional auto-play on step), apply quick fixes such as **Fit to safe area**, ignore/restore warnings, audit flagged masks/depth/effects, and set the project approval status (`pending`, `approved`, `changes_requested`).
- Exporting to Media runs **Export preflight** using the shared `h3_app/soundstage/review.py` checks plus live readiness, surfacing blockers, warnings, and open review notes before rendering.
- Run `workshop_sync.py review --project "<NAME>" --json` (or `--strict`) to get the exact same automated findings, mask/effect audit, persisted timestamped notes, approval status, and export preflight from the CLI.

## 3. Workflow A: Author a Project

> **Never invent ad-hoc script, cast, sound, or shot-plan schemas.** Follow the repo's real guides and validate with the repo's real parsers before saving or pushing.

1. **Read the authoritative repo guides**
   - Drama 3 grammar, `<parallel>`, `<sound>`, `<#0.6#>` pauses, reading cues, voice design: `prompts/prompt_soundstage.txt` (and `prompts/prompt_soundstage_guided_*.txt`).
   - Shot plan schema, `@key` anchors, framing, art styles: `prompts/prompt_soundstage_visuals.txt` and `h3_app/soundstage/visual_styles.py`.
   - End-to-end Python reference: `h3_app/soundstage/example_story_showcase.py`.
2. **Author script, cast & sounds to spec**
   - Use `script_mode = DRAMA3_SCRIPT_ADVANCED` (`h3_app.prompt_writers.soundstage`). Simultaneous lines go directly inside `<parallel>` (never write `<together>`). Keep sounds under speech by default.
   - Sync sound slots with `h3_app.soundstage.slots.sync_script_sounds(data)` and check voice capacity via `SOUNDSTAGE_VOICE_SLOTS`.
   - Define every speaker in `voice_0..voice_N` (`shown_slots` = highest index + 1). New voices require explicit sex (`male`/`female`), age, timbre, cadence, `"Clean dry studio speech, no music or noise."`, and a 2–4 sentence `preview_text`.
   - **Reuse existing characters**: Check `workshop_sync.py characters --workspace <DIR>` first. Bind `voice_<i>_avatar_id`, `voice_<i>_avatar_enabled = True`, and `voice_<i>_preset` (defaulting to `default_voice_key`). Link the portrait in `plan["character_references"][key]` (`adapt_style=False` same-style, `True` cross-style/new wardrobe).
   - Validate scripts with `validate_drama3_text` and `lint_drama3_script`, and pick a deliberate `video_style` from `visual_styles.py` (with subtitle defaults: **RPG Box** or **Cinematic**, avatar `50%`, box opacity `30%`).
3. **Design the shot plan, video slots & 3D object slots**
   - Define `characters`, `locations`, `props` as dicts (`key -> visual description`) and reference them via `@key` in shot prompts. Mix `image`, `motion`, and `hybrid` (`alpha: true`) shots with tight pacing (avoid 30s+ static shots).
   - **Video slots + Stock Video Reuse**: Always author a bespoke `video["description"]` prompt and `match_style=True` on every enabled video slot. Before leaving generic atmospheric, explainer, or genre-matched B-roll slots `state="planned"`, query `stock_videos.py search --ready-only` against the Reuse Gate in [stock-video-library.md](./references/stock-video-library.md). Attach qualifying clips via `attach_stock_video(..., description=...)` as `state="ready"` (`origin="project"`, `muted=True`) so they play immediately on CPU Workshop while remaining one-click regeneratable with MiniMax H3.
   - **3D object slots (`shot.model3d`, acts like an embedded video slot)**: For hero props, artifacts, instruments, or product reveals, enable `shot["model3d"]` (optionally paired with the `3d_artifact_showcase` HyperFrame template). Author a single-object visual prompt in `model3d["description"]` (text-to-3D generates a clean solid-background reference image first, then converts it to a textured `.glb` via Kandinsky3D), choose deterministic `motion` (`turntable`, `hero_arc`, `float_inspect`, `reveal_zoom`, `static`), or attach an existing `.glb` from Media (`origin="media"`) / upload (`origin="project"`). Leave `video_model3d_engine=""` (and omit `model3d["image_engine"]`) to default automatically to the project's draw-shots `video_engine`, or set a separate 3D image model at the project or shot level. Empty `planned` 3D slots hide cleanly at runtime and export.
   - Keep all non-full video slots, non-full 3D object slots (`split`, `pip`, `inset`), and HyperFrame foreground graphics inside the **`y = 10%..64%`** safe band.
4. **Author & validate HyperFrame bundles**
   - Offline, deterministic HTML/CSS/SVG + `window.__timelines[id]` (`color-scheme: light` for alpha, `% duration` loop wrapping for `<video class="hf-video">`, offline `/page-common/glb_viewer.js` WebGL2 PBR viewer for `<canvas class="hf-model3d-canvas">`).
   - Require `validate_hyperframe_html(html)` to pass with 0 errors and 0 warnings; save via `save_hyperframe_bundle(visuals.stills_dir(audio, runtime.output_dir), shot_id, html_doc)`. For unspoken projects, obtain `audio = planning_audio(project_name, runtime.output_dir)`.
5. **Save, validate & optionally push**
   - Persist project via `WorkspaceStore.save_soundstage_project(name, data)` and plan via `h3_ui.soundstage.project_visuals.save_project_plan(...)`.
   - Run `workshop_sync.py validate --workspace <DIR> --project "<NAME>" --strict` and resolve all errors/warnings.
   - Push only if requested: `workshop_sync.py push --url <URL> --project "<NAME>" --workspace <DIR> --with-avatars --verify`.
6. **Handoff**
   - For film adaptation follow the [Storyboard promotion steps](../storyboard-workshop/SKILL.md) in the same workspace. For a multi-stage production use [prism-production](../prism-production/SKILL.md).
   - For authorized GPU runs, prefer [modal-studio](../modal-studio/SKILL.md) when `MODAL_PROFILE` is configured in `.env` (already deployed with models downloaded — wake, push to `https://<MODAL_PROFILE>--h3.modal.run`, generate, pull, then terminate the container). Otherwise delegate temporary VM selection, profile checks, execution and teardown to `nebius-vm`. Preserve the approved script and only run requested stages.
   - **CPU Workshop**: Draw stills (GPT Image / Nano Banana / MAI-Image), attach/upload `.glb` 3D objects from Media, preview interactive/time-synced 3D in Stage & Motion Studio, and build `.bcpuppet` avatars (partmap always Nano Banana 3).
   - **GPU Studio**: Pull from Workshop (or push directly to Modal Studio) → **Speak** (Drama 3) → **SAM3 segments + MoGe-3 depth/normals** → **Generate videos** (MiniMax H3 for `planned` slots or any stock slot you want replaced) → **Generate 3D objects** (Stage 1 clean concept image with selected 3D/draw-shots model → Stage 2 Kandinsky3D `.glb`, also published to Media Library) → push/pull back.

---

## 4. Workflow B: Refine Generated Work

Apply only requested edits. Preserve generated shots/sidecars on script-only changes, and preserve user-edited avatar & subtitle settings when saving back to `WorkspaceStore`.

1. **Pull (remote only) & inspect baseline**: `workshop_sync.py pull --with-avatars` → `workshop_sync.py inspect --sheets <DIR>/inspect`. Verify `timing_pending == False` and review contact sheets before modifying anything.
2. **Audit & refine SAM 3.1 masks**: Run `workshop_sync.py audit-segments --decision --out <DIR>/audit`. Inspect only `flagged_sheet_*.jpg`, refine genuinely defective foreground masks, save under `<stills_dir>/.effect-masks/` using canonical `<image>.<32hex>.region_<N>.png`, re-audit to confirm improvement, **then** refresh 2.5D WebP depth layers (`POST /soundstage/api/project/video/effects/layers`, `mode="missing_and_outdated"`).
3. **Tailor & validate WebGPU stacks**: Reload `effects_pass.inventory(...)` after mask fixes so `depth_m` updates, validate every stack with `effect_enhancement.check_stack(stack, region_ids)`, and mark hand-tuned stacks `"manual": True`.
4. **Sync HyperFrames, video & 3D windows, and subtitles**:
   - Align Hybrid callouts to real drawn still coordinates, sync `data-duration`, `video.window`, and `model3d.window` to measured shot durations, check `model3d.motion` & generated concept thumbnails, and put speech-synced keyframes directly inside `window.__hfRenderFrame(t, dur, api)` (never monkey-patch `tl.seek`).
   - Activate custom HyperFrame revisions via `POST /soundstage/api/project/video/hyperframe/save` (or set `custom=True`, `revision`, `content_hash`) and verify live `hyperframe_url`.
   - For subtitles/translations, preserve `_base_digest(base_lines)` and `previous_lines`/`previous_texts` revert backups, keep 1:1 clause alignment on splits, and clean stray Drama 3 tag punctuation spaces (see Section 6 of [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md)).
5. **Review locally & push only if authorized**: Reuse any running local Workshop or start `workshop_sync.py serve --port 7861` if free; verify playback, avatars, WebGPU, and (only if requested) MP4 export. Finish authorized remote updates with `workshop_sync.py push --with-avatars --verify`.
