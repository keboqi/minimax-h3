# Soundstage Authoring, VFX, HyperFrame & Export Rules

Exact invariants learned from full production runs on Prism Soundstage.

---

## 0. Mandatory Script, Cast & Shot-Plan Format (Read Before Authoring)

Never invent custom syntax or ad-hoc schemas when creating a Soundstage project. Always follow the repo's built-in prompt guides and validate with the real Python parsers:

- **Authoritative guides**:
  - `prompts/prompt_soundstage.txt` — exact Drama 3 script grammar, `<parallel room="..." stage="..." lead_in="..." tail="...">`, `<sound name="..." loop="true" volume="..." duration="..." role="..." perspective="...">...</sound>`, `<#0.6#>` pauses, overlapping speaker lines inside `<parallel>`, inline reading cues, and cast rules.
  - `prompts/prompt_soundstage_visuals.txt` — shot plan JSON schema (`characters`, `locations`, `props` anchors, `@key` mentions, shot beats, transitions, framing, camera/composition prompts).
  - `h3_app/soundstage/example_story_showcase.py` — canonical reference implementation of a full multi-speaker project.
- **Hard script & cast requirements**:
  1. Every spoken line starts with an exact speaker name defined in `voice_0..voice_N` (`Speaker: ...`); zero unknown speakers (`h3_app.workflows.drama3.text_speakers`).
  2. Script passes `validate_drama3_text(script)` and `lint_drama3_script(script)` cleanly, and is sufficiently directed (`not under_directed(script)` and `not shallow_direction(script)`).
  3. Every cast entry has an explicit sex in its voice description (`voices_without_sex(cast) == []`), describes age/timbre/pacing, ends with `"Clean dry studio speech, no music or noise."`, and includes a 2–4 sentence `preview_text`.
- **Hard shot-plan requirements**:
  1. Every `@mention` in shot prompts matches a defined key in `characters`, `locations`, or `props`.
  2. `compile_plan(...)` succeeds cleanly, every shot has reasonable pacing (no 40–75s static filler shots), and `video_style` intentionally matches the story's tone (check `h3_app/soundstage/visual_styles.py`).
  3. Run `workshop_sync.py validate` and resolve all errors before pushing to Workshop.
- **Exact persistence API & unspoken plan schema**:
  - Workspace directory layout expected by `workshop_sync.py` and Soundstage runtime: `outputs/h3/`, `state/`, `input/` (all created via `mkdir(parents=True, exist_ok=True)`).
  - `h3_app.workspace_store.WorkspaceStore(state_dir).save_soundstage_project(project_name, data)` stores project fields (`title`, `text`, `script_mode=DRAMA3_SCRIPT_ADVANCED`, `shown_slots`, `voice_<i>_preset`, `voice_<i>_save_name`, `voice_<i>_description`, `voice_<i>_preview_text`, `video_style`, `video_orientation`, `video_engine="gpt_image"`, `video_model3d_engine=""` *(empty inherits `video_engine`)*, `video_limit`, `video_story_profile`, `video_planned_video_policy`, `video_enhance_prompt=True`, `video_subtitle_style="rpg"` or `"cinema"`, `video_avatar_size=50`, `video_dialogue_opacity=30`).
  - Obtain `audio = Path(result_path) if result_path else planning_audio(project_name, runtime.output_dir)` (from `h3_app.soundstage.results`) and **always call `audio.parent.mkdir(parents=True, exist_ok=True)`** before saving an unspoken plan.
  - Visual plan schema (`plan` dict):
    - `characters`, `locations`, `props`: **dicts** mapping lowercase key → visual description string (e.g. `{"elena": "Woman in 30s..."}`), NOT lists.
    - `shots`: list of dicts, each with `id`, `mode` (`"image"` | `"motion"` | `"hybrid"`), `cue` (0-based spoken cue index; shot 0 must have `cue=0, offset=0.0`), `offset` (`0.0 <= offset < 1.0`), `beat` (concise beat title — required on every shot, including `motion`), `prompt` (image prompt using `@key` references; required on `image`/`hybrid` shots), `transition`, optional `hyperframe`, optional `video` (`{"enabled": True, "state": "planned"|"ready", "description": "<bespoke H3 video prompt>", "match_style": True, "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54, "radius": 14}, "window": {"start": 0.5, "end": 5.5, "muted": True}}`; note Soundstage reads `video["description"]`, NOT `video["prompt"]`), and optional `model3d` (`{"enabled": True, "state": "planned"|"ready", "description": "<isolated 3D object visual prompt>", "match_style": True, "image_engine": "", "with_texture": True, "media_file": "", "origin": "project"|"media", "concept_image": "", "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54, "radius": 14}, "window": {"start": 0.0, "end": 5.5}, "motion": {"preset": "turntable"|"hero_arc"|"float_inspect"|"reveal_zoom"|"static", "speed": 1.0, "azimuth": 25, "elevation": 16, "zoom": 1.0, "lighting": "studio"|"warm"|"dramatic"|"cool", "wireframe": False, "transparent_bg": True}}`). **Unspoken plans must use `cue` + `offset` anchors** (never `start` timestamps).
  - Render/save HyperFrames into `visuals.stills_dir(audio, runtime.output_dir)` via `hyperframes.render_hyperframe_template(template_id, comp_id=..., duration=..., params=..., video=..., model3d=..., model3d_url=..., has_model3d=...)` (use `"3d_artifact_showcase"` for dedicated 3D showcases) and `hyperframes.save_hyperframe_bundle(stills_dir, shot_id, html_source, meta=...)`.
  - Publish the shot plan via `h3_ui.soundstage.project_visuals.save_project_plan(store, project_name, audio, style, limit, plan, runtime=lambda: runtime)` — this atomically writes both the sidecar plan file and `data["visual_plan"]` (`{"style": ..., "limit": ..., "plan": ...}`).
  - When updating an existing project, **read `data, result_path = store.soundstage_project(name)` first** and merge updates so user-configured avatar bindings (`voice_<i>_avatar_id`, `voice_<i>_avatar_enabled`) and subtitle preferences are preserved.

---

## 1. Universal Subtitle & Avatar Safe Band (`y = 10%..64%`)

Soundstage projects are commonly played and exported with **Cinematic** or **RPG Box** subtitles, smallest avatar (`50%`, `--gd-avatar-scale: 0.5`), and `30%` box opacity (`--gd-box-alpha: 0.30`):

- **Top exclusion zone (`y = 0%..9%`)**: Cinematic top letterbox bar covers `0%..8.25%`. Keep top HUDs, alert pills, quote bars, split panels, and inset videos at **`top >= 10%`**.
- **Bottom exclusion zone (`y = 68%..100%`)**: RPG Box avatar heads reach `y = 68%` (`bottom: 5%` + `27%` height); Cinematic avatar heads reach `y = 74%`; Classic 2-line captions occupy `y = 78%..95%`.
- **Safe foreground band**: Keep all HyperFrame titles, callout cards, lower-thirds, timelines, route waypoints, diagrams, non-full video slots, and non-full 3D object slots (`model3d.rect`) inside **`y = 10%..64%`** (`top >= 10%`, `bottom >= 36%`).
- **Standard video & 3D layout presets**:
  - `full`: `x=0, y=0, w=100, h=100, radius=0` (background video behind a scrim)
  - `split`: `x=50, y=10, w=46, h=54, radius=14` (pair left panel at `top: 10%; bottom: 36%`)
  - `pip`: `x=66, y=32, w=30, h=32, radius=14` (leaves `4%` clearance above RPG Box avatar heads)
  - `inset`: `x=54, y=10, w=40, h=34, radius=14`

---

## 2. HyperFrame Authoring Contract

1. **Offline & deterministic**: Zero external network URLs, CDNs, remote fonts, `fetch()`, `XMLHttpRequest`, `Math.random()`, `Date.now()`, or `setInterval`.
2. **Timeline hook**: Root element `<div id="stage" data-composition-id="..." data-duration="..." data-alpha="true|false" data-has-video="false" data-authoring="false">`, registering `window.__timelines[id] = { seek(t, opts), pause(), duration() }` and `window.renderHyperframe = (t, opts) => ...`.
3. **Alpha transparency in dark mode**: Hybrid overlays (`data-alpha="true"`) must set `background: transparent` and `<meta name="color-scheme" content="light">` (`color-scheme: light` matches the host `<iframe>` so Chromium preserves alpha).
4. **Native video slot rules**:
   - Place `<div class="hf-video-wrap" data-optional="true" data-full="true|false" data-start="..." data-duration="..." data-trim="...">` with `<video class="hf-video" muted loop playsinline preload="auto">`.
   - Never overlap foreground text/charts with `.hf-video-wrap` when `data-has-video="true"` or `data-authoring="true"` (unless `data-full="true"` behind a scrim). Only expand panels into the video region under `#stage[data-has-video="false"][data-authoring="false"]`.
   - Wrap seek timestamps with `% duration` when `video.loop` is true so shots longer than a generated MiniMax H3 clip keep playing smoothly.
   - For `exact: true` export seeking, always await `video.readyState >= 2` (`loadeddata`/`canplay`) before setting `video.currentTime`.
5. **Native 3D object slot rules (`.glb` / WebGL2 PBR)**:
   - Built-in templates (including `"3d_artifact_showcase"`) and `inject_runtime_video_state()` inject `<div class="hf-model3d-wrap" data-optional="true" data-transparent="true|false" data-start="..." data-end="..." data-src="..." data-motion='...'>` with `<canvas class="hf-model3d-canvas">` and the offline viewer script `<script src="/page-common/glb_viewer.js"></script>` (zero external CDNs).
   - Emit `data-has-model3d="true"` on `#stage` **only** when a ready `.glb` is attached; keep `#stage` attributes untouched when no 3D model is ready so `#stage[data-has-video="false"][data-authoring="false"] .panel` expansion and offline CSS contracts stay intact.
   - Unfilled `planned` 3D slots hide cleanly in runtime and export (`#stage:not([data-has-model3d="true"])`) and render a dashed cyan placement guide only in `data-authoring="true"` mode.
   - Camera animation must be 100% deterministic from `(localTime, shotDuration, motion)` via `window.H3GlbViewer.computeMotionPose(...)` so live Stage, Motion Studio scrubbing, WebCodecs MP4 export, Playwright export, and static-site ZIP export produce frame-exact poses.
   - For `image`-mode shots with an enabled ready `model3d`, Soundstage mounts `.still-model3d-wrap` directly on the Stage at `z-index: 5` (above HyperFrames `3` and PiP videos `4`, below subtitles/avatars `6`).
6. **Validation**: Always run `h3_app.soundstage.hyperframes.validate_hyperframe_html(html)` — require `ok == True` and `warnings == []`.
7. **Speech-synced keyframes (timelines, milestones, steps, charts, callouts)**:
   - Never leave a stock `easeOutCubic(t / (dur * 0.78))` curve on a shot where the narrator names specific years, eras, milestones, or bullet points at known spoken timestamps — it will fire 5–10s ahead of speech during intro clauses.
   - Read exact word-level timestamps from the live project (`GET /soundstage/api/project?name=...` → `result.lines[].words.items`) or audio sidecar, convert to shot-local time (`local_t = word_start - shot.start`), and author **piecewise keyframed segments directly inside `window.__hfRenderFrame(t, dur, api)`** (keeping upcoming nodes dimmed during intro lines and sweeping rails/highlights across the exact spoken phrases).
   - **Never** append a second `<script>` that monkey-patches `tl.seek` or `window.renderHyperframe` to remap time: live preview uses `postMessage({ type: "hf:seek", time })`, which calls `applyTime()` directly and **bypasses `tl.seek`**, causing live playback and offline export to diverge. Keeping keyframes inside `window.__hfRenderFrame` ensures identical timing in live preview, scrubbing, and export, and keeps optional `<video class="hf-video">` sync on real `localTime`.
8. **Saving & activating custom revisions (critical)**:
   - `resolve_hyperframe_html()` ignores saved revisions on disk and renders the stock template whenever `shot["hyperframe"]["custom"]` is `False` (writing `bundle_rev` alone does NOT activate a custom HTML bundle!).
   - When a local Workshop is running, prefer `POST /soundstage/api/project/video/hyperframe/save?name=<PROJECT>` with `{"shot_id": ..., "html": ...}` — it saves the immutable revision bundle, sets `custom: True`, `revision`, and `content_hash`, and persists the plan atomically to the exact workspace the server is serving.
   - If editing offline via Python, call `save_hyperframe_bundle(...)`, set `shot["hyperframe"].update({"custom": True, "revision": bundle["revision"], "content_hash": bundle["content_hash"]})`, and publish via `save_project_plan(...)`.
   - Always verify by fetching the shot's live `hyperframe_url` (`GET /soundstage/api/video/hyperframe?...`) and confirming `custom: True`, the bumped `v=<rev>-<hash>` query param, and the expected custom script marker in the served HTML.

---

## 3. Canonical Segment Mask Naming & WebGPU Effect Stacks

- **Canonical mask filename regex**: `/soundstage/api/video/effect-mask` strictly validates mask filenames against:
  ```text
  ([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{32}\.region_\d+\.png
  ```
  Always name added or replaced RGBA mask PNGs as `<image_filename>.<32hex_digest>.region_<index>.png` inside `<stills_dir>/.effect-masks/`. Non-canonical names (e.g. `.refined.png`) will 404 at runtime!
- **Inventory reload order**:
  1. Write refined RGBA masks to `<stills_dir>/.effect-masks/` and assign `data["video_effect_regions"]`.
  2. Re-run `effects_pass.inventory(...)` with the updated `data` so every new/fixed region gets enriched with MoGe-3 `depth_m`.
  3. Build `video_effect_stacks` and validate every shot through `effect_enhancement.check_stack(stack, region_ids)`.
  4. Mark manually refined stacks with `"manual": True` so automatic passes do not overwrite them.

---

## 4. Video Generation, 3D Object Generation & Custom Character Avatars (when requested)

- **Shot videos**: Use MiniMax H3 (`h3_generation.generate(..., run_context={})`) with live H3 tab settings, slot target resolution (`video_size_for`), `enhance_prompt=True`, and per-video `match_style=True` so B-roll matches drawn stills.
- **Shot 3D objects (`.glb` via Kandinsky3D)**:
  - **Guided 2-step or 1-click flow**:
    - **Step 1 (confirmable concept image)**: `POST /soundstage/api/project/video/slot-model3d/concept?name=<PROJECT>` generates only the clean solid-background or transparent RGBA reference image (`compose_model3d_concept_prompt(...)` explicitly forbids painted checkerboards/grids), saves `<stills_dir>/models3d/<safe_id>-<token>-concept.<ext>` (served on `GET /soundstage/api/video/model3d-concept`), and reports source readiness (`alpha`, `checkerboard`, `solid`, or `scene`).
    - **Cutout confirmation / Clean RGBA conversion**: `POST /soundstage/api/project/video/slot-model3d/prepare?name=<PROJECT>` previews or saves (`apply_to_concept=True`) the exact transparent RGBA cutout using `background_mode` (`"auto"` = RGBA alpha → zero-GPU solid/checkerboard BG removal → multi-category SAM 3.1; `"clean_bg"` = instant CPU solid/checkerboard → RGBA; `"alpha"` = direct RGBA; `"sam31"` = guided SAM 3.1 with editable `sam31_prompt`; `"rmbg"` = BRIA RMBG-2.0).
    - **Step 2 (or 1-click)**: `POST /soundstage/api/project/video/slot-model3d/generate?name=<PROJECT>` accepts `source_kind="concept"` (builds `.glb` directly from the confirmed concept image) or `source_kind="text"` (runs Stage 1 + Stage 2 together, single shot or batch `which="missing"|"all"`). Local image models auto-offload before Stage 2 runs `kandinsky3d.image_to_3d(...)`, attaches `<stills_dir>/models3d/<safe_id>-<token>.glb` (served on `GET /soundstage/api/video/model3d`), and publishes a reusable `.glb` + `.preview` copy into Media Library (`h3/kandinsky3d/`).
  - **Image model fallback order**: explicit `image_engine` in request → per-shot `shot.model3d.image_engine` → project `video_model3d_engine` (*How it's drawn → 3D object image model*) → project `video_engine` (*Image model* used for drawing shots). Leaving `video_model3d_engine` empty always inherits the draw-shots model; choosing Nano Banana 3 sets native `"transparent"` background.
  - **Reuse alternatives**: Pick an existing `.glb` from Media (`GET /soundstage/api/video/media-models3d`, attached with `origin="media"`), upload a local `.glb` (`POST /soundstage/api/project/video/slot-model3d/upload`), or convert an existing image (`source_kind="shot_still"` with optional SAM 3.1 `region_id`, or `source_kind="media_image"` from `GET /soundstage/api/video/media-images`).
  - **Project transfer**: `h3_app/project_transfer/soundstage.py` transfers project-owned `models3d/*` (`.glb` + concept images) inside `stills/` and automatically bundles/promotes any `origin="media"` `.glb` slots into project-owned `stills/models3d/` so pushed/pulled projects stay self-contained.
- **Custom virtual-host avatars (`.bcpuppet`)**:
  - `partmap` generation is unconditionally routed to **Nano Banana 3** (`DEFAULT_PARTMAP_MODEL = "nano_banana"`).
  - Local CPU Workshop auto-loads `.env` keys (including lowercase `gemini_api_key` via case-insensitive fallback in `gpt_image_env`).
  - When syncing a project with custom avatars, transfer both `("soundstage", name, name)` and every bound `("virtual_host", avatar_id, avatar_name)` package so the receiving Workshop has all `.bcpuppet` rigs.

---

## 5. Playback & Browser MP4 Export Checklist

When verifying locally on `http://127.0.0.1:<port>/soundstage/`:
1. **Layer stacking**: `.stills` is isolated (`z-index: 1; isolation: isolate`); both Classic `.video-caption` and `.gd-overlay` sit at `z-index: 6` above HyperFrames (`3`), PiP videos (`4`), and image-shot 3D object slots (`.still-model3d-wrap`, `z-index: 5`).
2. **WebGPU eager warm-up**: `renderVideo()` triggers `prepareStageEffects()` on project open so WebGPU compiles in the background before Play is pressed.
3. **Browser MP4 export when requested**:
   - All async HyperFrame/video/3D GLB readiness (`syncStageHyperframe(..., {exact: true})`, WebGL2 `.glb` deterministic render) and `<svg><foreignObject>` rasterization (`vw`/`vh` → `px`) complete **before** `paintStage()` so the WebGPU swap-chain texture never expires before `VideoFrame` capture.
   - Still-to-still dissolves are skipped across `motion` shots, and shots with a ready `model3d` slot are never collapsed as static frames in `effects_export.py`.
   - RPG Box / Visual Novel / Cinematic exports include word-boundary wrapping and live-matching per-word karaoke highlighting (`#8ee6cf` spoken + `rgba(142, 230, 207, 0.26)` active-word pill).

---

## 6. Subtitle Translation & Bilingual Refinement

Soundstage supports unified subtitle translation, display modes, word-aligned splitting, and LLM or manual refinement without regenerating speech audio (`h3_ui/soundstage/page_subtitles.py`, `h3_app/subtitle_refiner.py`):

- **Project data keys**:
  - Display settings: `video_subtitle_translation_language` (e.g. `"Chinese"`), `video_subtitle_translation_display` (`"original"` | `"translated"` | `"bilingual"`), `video_subtitle_bilingual_order` (`"original_first"` | `"translation_first"`), `video_subtitle_auto_split` (`bool`).
  - Cached translations: `data["subtitle_translations"][language] = {"source": digest, "translator": ..., "model": ..., "texts": [...], "refined": True|False, "previous_texts": [...]}` where `len(texts) == len(base_lines)` and `digest = source_digest([{"text": str(ln.get("text") or "")} for ln in base_lines])`.
  - Refined/split lines (takes precedence when `source == digest` and `language` matches): `data["subtitle_refined_lines"] = {"source": digest, "language": language, "lines": [...], "previous_lines": [...]}`. Each line preserves `speaker`, `take`, `start`, `end`, `text`, `translation`, and projected `words` timings (split via `_slice_words_for_pages` / `h3_app.subtitle_refiner`).
  - Original-only edits (unsplit): `data["subtitle_overrides"] = {"source": digest, "texts": [...], "previous_texts": [...]}`.
- **API routes**:
  - `POST /soundstage/api/project/subtitles/translate`: translates `timeline_payload(result_settings(audio))["lines"]` and optionally runs one-go bilingual refinement (`refine=True`, `preset`, `allow_split=True`).
  - `PUT /soundstage/api/project/subtitles/translations`: saves manual per-line translations (`texts` matching `len(base_lines)`) or deletes a cached language (`delete=True`).
  - `POST /soundstage/api/project/subtitles/refine`: runs `refine_subtitles` (`target="bilingual"|"translation"|"original"`, `preset="natural"|"concise"|"punctuation"|"split_long"`, `allow_split=True|False`) or reverts (`revert=True`) using `previous_lines` / `previous_texts`.
- **Quality invariants**:
  1. Always compute `digest` from `timeline_payload(result_settings(audio))["lines"]`; stale digests are silently ignored at playback.
  2. When splitting long lines (~> 10–12s or > 90 Latin / 36 CJK chars), split at natural sentence or clause boundaries and guarantee **exact 1:1 clause alignment** between `text` and `translation` on every split segment.
  3. Keep original spoken words in `text` verbatim (only fix stray spaces before punctuation like `word ,` / `word .` / `word :` left by Drama 3 tags) so word-level karaoke timings stay locked to speech.
  4. Preserve `previous_lines` / `previous_texts` when updating so the UI Revert button works cleanly.
  5. **Multi-style dual-subtitle QA**: Verify dual playback across `cinema`, `rpg`, `lower_third`, `classic`, `vn`, `caption`, and `kinetic` at `Box 30%` — confirm balanced 2-row wrapping without 1-word/2-CJK orphans, clean speaker eyebrow headers on simultaneous lines (no inline badge/text collision), readable outlined secondary text over bright backgrounds, and upward-opening Translate/Refine popover clear of bottom toolbar controls.
