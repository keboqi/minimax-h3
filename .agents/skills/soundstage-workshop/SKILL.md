---
name: soundstage-workshop
description: >-
  Create, critique, revise, sync or troubleshoot Prism Soundstage projects.
  Use for Advanced Drama 3 ensemble scripts, layered sounds, shot planning,
  HyperFrames, video slots, masks, VFX, virtual-host subtitles, CPU Workshop
  review and saved-take remix issues. For standalone storyboards use storyboard-workshop.
---

# Soundstage Workshop Production Workflow

## Choose the requested scope first

- Use the user's endpoint and project. For a local URL, identify the running instance and its workspace first. Reuse it. A local draft or refinement ends with a verified local save. Skip remote pull/push unless requested.
- **Project only** means author editable script, direction, asset briefs, shot plan and offline bundles as needed. Leave generation, downloads, paid calls, remix, rendering, export and transfer to separately authorized steps. A question about how to render calls for an explanation. Keep manual steps with the user. Ask before expanding scope.
- Distinguish draft, generated and verified. Report estimated vs measured duration, planned vs ready assets and checks actually run. An enabled button, valid bundle or HTTP 200 alone cannot prove that a job or playback succeeded.
- For new work or creative revision read [scene direction and examples](./references/scene-direction.md). For existing work read [safe edits and CPU review](./references/review-and-remix.md) before writing. Follow explicit user preferences over defaults.

> Detailed layout rules, HyperFrame runtime contracts, canonical SAM mask naming, WebGPU effect stack validation, and export checks live in [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md). Read it before authoring HyperFrames, editing segment masks, or building WebGPU stacks.

---

## Tooling: `workshop_sync.py`

All transfer, inspection, and local-review operations are handled by [workshop_sync.py](./scripts/workshop_sync.py). Always run it from the repository root with `PYTHONPATH=.` (in Windows PowerShell 5.1, separate commands with `;`, not `&&`).

| Command | Purpose |
| --- | --- |
| `list --url <WORKSHOP_URL>` | List all projects and custom virtual hosts on a persistent Workshop/Studio. |
| `characters --workspace <DIR> [--json]` | List reusable existing Virtual Hosts (with `default_voice_key`, style, look, and `base.png` portrait status) and saved Voice Library entries in a local workspace. |
| `validate --workspace <DIR> --project "<NAME>"` | **Mandatory pre-push gate**: runs Soundstage's real Drama 3 script parser/linter, voice-sex & preview-text checks, `@subject` & `compile_plan` checks, `y=10%..64%` safe-band checks, `validate_hyperframe_html`, canonical mask filename regex checks, `effect_enhancement.check_stack`, and subtitle translation/refinement digest & punctuation checks. |
| `pull --url <WORKSHOP_URL> --project "<NAME>" --workspace <DIR>` | Pull a project (plus any bound custom `virtual_host` `.bcpuppet` avatars with `--with-avatars`) into a local workspace directory via incremental transfer. |
| `inspect --workspace <DIR> --project "<NAME>" [--sheets <OUT_DIR>]` | Print spoken duration, shot modes, video slot rects/windows, HyperFrame revisions, SAM3 regions, MoGe-3 depth/normals, WebGPU stacks, and bound avatars; optionally render contact sheets with SAM boxes & depth labels. |
| `audit-segments --workspace <DIR> --project "<NAME>" [--decision] [--roles character,object] [--out <DIR>]` | Score and **flag** (never delete!) SAM 3.1 segments using CPU Depth Pro 2 geometry cross-checks plus optional batched `gemini-decision-2` multi-aspect scoring on zoomed 2-panel crops; outputs prioritized `flagged_segments.json` + contact sheets only for flagged regions. |
| `serve --workspace <DIR> [--port 7861]` | Start a local CPU Workshop (`H3_CPU_ONLY=1`) directly over `<DIR>`, auto-loading `.env` keys (GPT Image, Nano Banana 3, MAI-Image, Gemini) for fast local review, avatar creation, and browser MP4 export. |
| `push --url <WORKSHOP_URL> --project "<NAME>" --workspace <DIR>` | Runs `validate` first (fail-fast on bad projects), pushes the project (plus bound custom avatars when `--with-avatars` is set) to the persistent Workshop (`conflict=overwrite`), and optionally verifies live HTTP responses (`--verify`). |

Independent examples, run only requested operations (PowerShell — keep `--workspace` outside git tracking, e.g. in a scratch or temp folder):

```powershell
$env:PYTHONPATH='.'
$url = "https://<your-workshop>.modal.run"   # pass your Workshop/Studio URL (never commit live URLs to git)
$ws = "$env:TEMP\soundstage_ws"
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py list --url $url
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py pull --url $url --project "My Project" --workspace $ws --with-avatars
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py inspect --workspace $ws --project "My Project" --sheets "$ws\inspect"
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py validate --workspace $ws --project "My Project"
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py serve --workspace $ws --port 7861
python .agents/skills/soundstage-workshop/scripts/workshop_sync.py push --url $url --project "My Project" --workspace $ws --with-avatars --verify
```

---

## Workflow A: Author a project

> **NEVER invent ad-hoc script, cast, sound, or shot-plan formats.** Always follow Soundstage's actual built-in guides and validate with the repo's real parsers before saving or pushing.

0. **Read the authoritative repo guides FIRST**
   - Script, `<parallel room="..." stage="..." lead_in="..." tail="...">`, `<sound loop="true" ...>...</sound>`, `<#0.6#>` pauses, simultaneous lines in `<parallel>`, Drama 3 reading-note cues, and voice-design rules: `prompts/prompt_soundstage.txt` (plus `prompts/prompt_soundstage_guided_voices.txt`, `prompts/prompt_soundstage_guided_sound.txt`, `prompts/prompt_soundstage_guided_direction.txt`).
   - Shot plan schema, `characters`/`locations`/`props` visual anchors, `@key` mentions, framing, and art-style rules: `prompts/prompt_soundstage_visuals.txt` and `h3_app/soundstage/visual_styles.py`.
   - Canonical end-to-end Python structure reference: `h3_app/soundstage/example_story_showcase.py`.
1. **Author the script, cast & sounds strictly to spec**
   - Import `DRAMA3_SCRIPT_ADVANCED` from `h3_app.prompt_writers.soundstage` (currently `"Advanced (sound enhanced)"`). Use `script_mode=DRAMA3_SCRIPT_ADVANCED` for containers, sounds, pauses and speaker effects. **Together** in the UI means speaker lines directly inside `<parallel>`. Never write a `<together>` tag.
   - For dialogue projects keep every sound under speech by default. Nest simultaneous layers and ordered cue sequences alongside a speaking branch. Use exact spoken anchors and short interruptions. Review timing as well as syntax.
   - The legacy Gradio sound input width is 16. Page projects expand dynamically. Use `h3_app.soundstage.slots.sync_script_sounds(data)` on the merged Advanced draft and verify distinct names, repeat counts and saved clip bindings. Check voice capacity separately via `SOUNDSTAGE_VOICE_SLOTS`.
   - Run `validate --strict` with the usual workspace and project arguments for a warning-free draft. Structural warnings identify cues without a parallel speech branch. Check actual timing separately.
   - Define every speaker used in the script in `voice_0`..`voice_N` (`shown_slots`, `voice_<i>_preset`, `voice_<i>_save_name`, `voice_<i>_description`, `voice_<i>_preview_text`). Set `shown_slots` to include the highest used index plus one. For a new described voice leave preset empty or use `UPLOAD_VOICE` from `h3_app.soundstage.slots`, with no clip. Other preset strings select saved library keys. Preserve existing bindings. Each new voice description **must** explicitly state sex (`male`/`female`), age, timbre, cadence, and `"Clean dry studio speech, no music or noise."`, plus a natural 2–4 sentence `preview_text`.
   - **Reusing existing characters (Cast + Visual Stage)**:
     - Run `workshop_sync.py characters --workspace <DIR>` first to inspect available Virtual Hosts (their `id`, `style`, `look`, `default_voice_key`) and saved Voice Library keys.
     - **Audio stage**: Bind `voice_<i>_avatar_id = "<avatar_id>"`, `voice_<i>_avatar_enabled = True`, and set `voice_<i>_preset` to the host's `default_voice_key` (or override with any other saved voice key). When a Virtual Host has a `default_voice_key`, Soundstage also auto-binds it whenever an unvoiced slot selects that host. No new `voice_<i>_description` or `preview_text` is needed.
     - **Visual stage**: Reference the existing character in `plan["characters"][key]` (keeping core identity — face, hair, eyes, age, gender — while optionally specifying story-specific wardrobe) and link their canonical visual portrait via either matching `voice_<i>_avatar_id` (same `save_name` as `key`) or explicit `plan["character_references"][key] = {"avatar_id": "<avatar_id>", "adapt_style": true|false}` (or `"image": "<portrait_path>"`). When drawing stills:
       - **Same-style** (`adapt_style=False`, automatic when host style matches `video_style`): reuses the character's canonical portrait (`base.png` / thumbnail) directly as the reference portrait for `match_characters()`.
       - **Cross-style / new wardrobe** (`adapt_style=True`, automatic when `video_style` differs from the host's native style): runs an identity-preserving `Edit` pass from the canonical portrait into the target `video_style` + wardrobe anchor, then locks every shot mentioning `@key` to that adapted portrait.
   - For writer JSON use `h3_app.soundstage.cast.parse_script_cast_and_sounds()`. For stored scripts resolve names via `names_to_tags`, then check `validate_drama3_text` and `h3_app.soundstage.lint.lint_drama3_script()` before writing to `WorkspaceStore`.
   - Choose a deliberate `video_style` that actually fits the story (check `h3_app/soundstage/visual_styles.py` — do not blindly leave `Realistic photo` if the story calls for cinematic illustration, anime, or painterly film), respect available engines and user settings, and consider subtitle defaults (**RPG Box** or **Cinematic**, avatar `50%`, box opacity `30%`).
2. **Design the shot plan for the brief**
   - Define `characters`, `locations`, and `props` anchors first and reference them with `@key` mentions inside shot prompts (matching `prompts/prompt_soundstage_visuals.txt`).
   - For a feature showcase demonstrate `mode="image"` (illustrated stills + WebGPU VFX), `mode="motion"` (full-frame deterministic HyperFrames for intros, telemetry/charts, route maps, timelines, credits), and `mode="hybrid"` (illustrated stills + WebGPU VFX + transparent `alpha: true` HyperFrame overlays). Keep shot pacing tight (avoid 40–75s static shots).
   - Attach optional `video` slots (`enabled=True`, `state="planned"`, `match_style=True`) where B-roll enriches narration. Keep all non-full video slots (`split`, `pip`, `inset`) and all HyperFrame foreground graphics inside the **`y = 10%..64%`** safe band (see [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md)).
3. **Author & validate HyperFrame bundles**
   - Author offline HTML/CSS/SVG + deterministic `window.__timelines[id]` scripts (zero external URLs, `color-scheme: light` for alpha transparency, loop-wrapping for `<video class="hf-video">`).
   - Validate every HTML bundle with `h3_app.soundstage.hyperframes.validate_hyperframe_html()` (must pass with 0 errors and 0 warnings) and save via `save_hyperframe_bundle(visuals.stills_dir(audio, runtime.output_dir), shot_id, html_doc)`. For a new **unspoken** project, obtain `audio = planning_audio(project_name, runtime.output_dir)` from `h3_app.soundstage.results`.
4. **Validate locally, then push only if requested**
   - Save project state with `WorkspaceStore.save_soundstage_project(name, data)` and publish the visual plan with `h3_ui.soundstage.project_visuals.save_project_plan(store, name, audio, style, limit, plan, runtime=lambda: runtime)` (writes both sidecar and `data["visual_plan"]`). See exact schema keys in [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md).
   - Run `workshop_sync.py validate --workspace <DIR> --project "<NAME>"` and fix every reported error/warning.
   - For an authorized overwrite, push to the persistent CPU Workshop via `workshop_sync.py push --verify` (which automatically re-runs `validate` before uploading).
5. **Generation options when requested**
   - **On CPU Workshop**: Draw stills (GPT Image / Nano Banana / MAI-Image) and optionally create custom `.bcpuppet` character avatars (partmap always uses Nano Banana 3).
   - **On GPU Studio**: Pull project from persistent Workshop → run **Speak** (Drama 3 audio) → run **SAM3 segments + MoGe-3 depth/normals** → **Generate videos** (MiniMax H3 using live H3 settings + target slot resolution + prompt enhance + `match_style`) → push back to persistent Workshop.

---

## Workflow B: Refine generated work

Apply only the requested edits. For script-only changes preserve generated shots and sidecars. For code-only fixes leave project data untouched.

1. **For remote work only, pull into a local workspace**
   - Run `workshop_sync.py pull --url <URL> --project "<NAME>" --workspace <DIR> --with-avatars`.
2. **Inspect real generated assets before changing anything**
   - Run `workshop_sync.py inspect --workspace <DIR> --project "<NAME>" --sheets <DIR>/inspect`.
   - Visually review the contact sheets (drawn stills, SAM3 region boxes, depth meters) and check real spoken shot durations (`timing_pending` must be `False`).
3. **Audit, flag, and refine precision segment masks (`video_effect_regions`)**
   - Run `workshop_sync.py audit-segments --workspace <DIR> --project "<NAME>" --decision --out <DIR>/audit` first. This **scores and flags** (never deletes!) defective masks using Depth Pro 2 geometric cross-checks (`depth_truncation`, `depth_spill`, `tiny_fragment`) plus batched `gemini-decision-2` multi-aspect scoring (`overall_quality`, `missing_parts`, `bg_spillover`, `wrong_target`, `edge_roughness`) on zoomed 2-panel crops.
   - Visually inspect ONLY the generated `flagged_sheet_*.jpg` contact sheets, then refine each genuinely defective flagged foreground character/object segment (`refine_region_mask_from_depth` for truncation/spill, relabel swapped SAM3 masks, or add missing key regions guided by depth + image luminance).
   - Re-run `audit-segments --decision --shots <REFINED_SHOT_IDS>` to verify monotonic score improvement and cleared flags.
   - **Mandatory filename rule**: Save custom RGBA mask PNGs under `<stills_dir>/.effect-masks/` using the canonical pattern `<image_filename>.<32hex>.region_<N>.png` (enforced by `/soundstage/api/video/effect-mask`).
   - **2.5D depth layers order**: Complete SAM 3.1 segment refinement *before* refreshing 2.5D WebP depth layers (`POST /soundstage/api/project/video/effects/layers` with `{"mode": "missing_and_outdated"}`), because depth layers depend on finalized masks and auto-flag `outdated` whenever masks change.
4. **Tailor & strictly validate WebGPU effect stacks (`video_effect_stacks`)**
   - Reload `effects_pass.inventory(...)` *with* the fixed regions so depth metadata (`depth_m`) updates on every new region.
   - Build per-shot WebGPU stacks (camera kinematics, depth-of-field `rack_focus`/`dolly_focus`, `behind`/`inside` rain/fog/fireflies/water_reflection, `emit` 3D lights on lamps/screens/beacons/moons) and validate every stack with `effect_enhancement.check_stack(stack, region_ids)`.
5. **Pixel-refine HyperFrames, sync video windows & refine subtitles/translations**
   - Align Hybrid callout reticles to exact pixel coordinates on the actual drawn stills (keeping labels off faces, moons, and lamps).
   - Sync every HyperFrame `data-duration` and every `video.window` (`start`/`end`) to the real spoken shot durations, and enforce the **`y = 10%..64%`** safe band on all HyperFrame graphics and non-full video slots.
   - **Speech-sync HyperFrame animations & activate custom revisions**: for timelines, milestone strips, step reveals, or charts tied to spoken years/items, extract real word timestamps (`local_t = word_start - shot.start`) and put piecewise keyframes directly inside `window.__hfRenderFrame(t, dur, api)` (never wrap `tl.seek` in a second `<script>`, which `hf:seek` bypasses). Save via `POST /soundstage/api/project/video/hyperframe/save` (or set `custom=True`, `revision`, and `content_hash` on `shot["hyperframe"]` + `save_project_plan`) and verify the live `hyperframe_url` serves the custom HTML (see Section 2 of [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md)).
   - **Subtitles & translations (when spoken audio exists)**: inspect `subtitle_translations` and `subtitle_refined_lines` via `workshop_sync.py inspect` / `validate`. Translate via `POST /soundstage/api/project/subtitles/translate` (or edit `subtitle_translations` / `subtitle_refined_lines` directly while preserving `_base_digest(base_lines)` and `previous_lines`/`previous_texts` revert backups). Fix misaligned bilingual splits (1:1 EN↔target clause parity), stray punctuation spaces from Drama 3 tags (` ,` / ` .` / ` :`), terminology/name accuracy, and overly long unsplit lines (> 12s) using word-aligned splitting (see Section 6 of [authoring-and-vfx-rules.md](./references/authoring-and-vfx-rules.md)).
   - Preserve user-edited settings (`voice_*_avatar_id`, `voice_*_avatar_enabled`, `video_subtitle_style`, `video_subtitle_translation_language`, `video_subtitle_translation_display`, `video_subtitle_bilingual_order`, `video_subtitle_auto_split`, `video_avatar_size`, `video_dialogue_opacity`) when saving back to `WorkspaceStore`.
6. **Review locally within scope**
   - Reuse the specified server. Launch `workshop_sync.py serve --workspace <DIR> --port 7861` only when needed and the port is free. Review playback, stable avatar positions, name placement and WebGPU startup. Test export only if authorized.
7. **Only for an authorized push to persistent Workshop**
   - Run `workshop_sync.py push --url <URL> --project "<NAME>" --workspace <DIR> --with-avatars --verify`.
   - Confirm verification reports all shots, drawn stills, validated WebGPU stacks, canonical mask PNGs (HTTP 200), HyperFrames (HTTP 200), ready video clips (HTTP 206), and bound custom avatars live on Workshop.
