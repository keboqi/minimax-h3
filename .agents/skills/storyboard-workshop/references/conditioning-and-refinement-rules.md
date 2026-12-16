# Conditioning Media Preparation & Post-Generation Local Refinement Rules

Exact procedures for preparing Storyboard conditioning assets locally (parallel GPT Image 2.5 + Nano Banana 3 + remote/local GPU Qwen3-TTS VoiceDesign) and refining rendered Storyboards pulled from a persistent CPU Workshop.

---

## 1. Conditioning Image Craft & Dependency Staging

Create the minimum clean visual assets driven by the scene plan, and **visually inspect each parent stage before generating dependent images**:

1. **Stage 0 — Style Anchor (`style_anchor`)**:
   - Generate one neutral style frame first (landscape, still life, or empty set matching the story's medium, palette, lighting, and brushwork, with no main characters or text).
   - Condition every text-first character/scene/prop card on the style anchor as `"Image 1 supplies only the rendering style, palette, and brushwork, not its content or composition."`
   - The style anchor conditions **images only** — never attach it as a Storyboard video input.
2. **Stage 1 — Clean Base Reference Cards (`reference_assets`)**:
   - **Character cards (`ref_char_*`)**: Clean **single-figure** portraits on a neutral studio background (no split-screens, no multi-view turnaround sheets, no text labels). Multi-view sheets are review-only (`"conditioning_allowed": false`) and are rejected as conditioning inputs by `gen-images`.
   - **Scene cards (`ref_scene_*`)**: **Empty, unoccupied architectural templates** (`"empty scene, no people, unoccupied"`) with 3–5 concrete physical landmarks (windows, doors, light direction, furniture orientation). Restore story occupancy and anonymous extras later in keyframes.
   - **Hero prop cards (`ref_prop_*`)**: Isolated object on pure white background with an explicit **scale anchor** (`handheld scale`, `tabletop scale`, `furniture scale`) and explicit hand exclusion (`no hands, no fingers, no human presence`).
3. **Stage 2 — Derived Angle & State Variants (`derived_assets`)**:
   - Derive separate single-figure angle cards (profile/back) or persistent state variants (damaged outfit, night/rain environment) from the inspected base card via `base_asset`.
   - **Parent-child exclusivity**: Never bind both a base card and its derived variant for the same subject in the same `Ref2VA` scene or keyframe.
4. **Stage 3 — Functional Keyframes (`clip_keyframes`) for `I2VA` / `FL2VA` / `L2VA`**:
   - Design the action interval first: **Entry state `S0` → Causal Bridge → Exit state `ST`**.
   - Every keyframe is **one visible instant** (not an action summary): `S0` must leave the first assigned action still available to happen; `ST` must show the planned cut state without prematurely consuming the next scene's deferred event.
   - In every image-edit prompt, explicitly map **every** file in `input_images` by 1-based `Image N` index and transfer role (remember `Image N` restarts per image-edit request and is separate from H3 video `<Picture N>`).

---

## 2. Local Parallel Image Generation (`storyboard_sync.py gen-images`)

All credentials load automatically from the repository-root `.env` (`GPT_IMAGE_API_URL`, `GPT_IMAGE_API_KEY`, `GPT_IMAGE_API_FAILBACK_URL`, `GPT_IMAGE_API_FAILBACK_KEY`, `gemini_api_key` / `GEMINI_API_KEY`).

- **Default engine (`--engine gpt_image`)**:
  - Uses **BOTH GPT Image 2.5 models (`gpt-image-2.5-flare` and `gpt-image-2.5-sunburst`)** across **BOTH `primary` and `failback` endpoints** simultaneously (4 model×endpoint quota buckets × 2 reqs/min = **up to 8 parallel generations** with automatic cross-endpoint failover and shared rate-limit tracking via `h3_app.generation.gpt_image`).
  - Supported sizes: `1920x1088` (landscape, default) or `1088x1920` (portrait); quality: `low` (default) or `medium`.
- **Nano Banana 3 (`--engine nano_banana`, or `--fallback-engine nano_banana`)**:
  - Uses `gemini-nano-banana-3` via `GEMINI_API_KEY` (`--resolution 1K|2K|4K`, `--aspect-ratio 16:9|9:16|1:1|...`, `--thinking minimal|medium|high`), supporting up to 14 reference images per edit.
  - Useful when you need non-16:9 aspect ratios, higher native resolution (`2K`/`4K`), up to 14 refs, or a fallback if GPT Image refuses a prompt (`--fallback-engine nano_banana`).
- **`ref_assets_spec.json` wave execution**:
  ```powershell
  $env:PYTHONPATH='.'
  python .agents/skills/storyboard-workshop/scripts/storyboard_sync.py gen-images --spec "$proj\ref_assets_spec.json" --stage anchor
  # Visually inspect anchor image, then run base refs in parallel across flare+sunburst & primary+failback:
  python .agents/skills/storyboard-workshop/scripts/storyboard_sync.py gen-images --spec "$proj\ref_assets_spec.json" --stage refs --workers 8
  # Visually inspect base refs, then derived variants & keyframes:
  python .agents/skills/storyboard-workshop/scripts/storyboard_sync.py gen-images --spec "$proj\ref_assets_spec.json" --stage derived --workers 8
  python .agents/skills/storyboard-workshop/scripts/storyboard_sync.py gen-images --spec "$proj\ref_assets_spec.json" --stage keyframes --workers 8
  ```

---

## 3. Local Master Voice Design (`storyboard_sync.py gen-voices`)

Master voice cards condition speaker timbre (`<Audio 1>`–`<Audio 3>`) in `Reference media` and `First / last frame` scenes.

- **Two-tier automatic fallback (`--backend auto`, default)**:
  1. **Remote Voice Design endpoint (`MODAL_TTS_URL`)**: Reads `MODAL_TTS_URL` (and `MODAL_TTS_TIMEOUT`) from `.env` and posts to `{MODAL_TTS_URL}/api/design-voice`.
  2. **Automatic Local CUDA GPU Fallback (RTX 3080 Ti)**: If `MODAL_TTS_URL` is missing/blank OR any remote request fails (unreachable, timeout, HTTP error, empty audio), `gen-voices` automatically switches to local inference with **`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`** via `h3_app.voice_design.generate_references` (`h3/audio-tools-venv` on CUDA), synthesizes all remaining voices in one resident GPU batch, and immediately stops the worker to release all VRAM.
  - Pass `--backend local` to run directly on the local RTX 3080 Ti GPU without attempting the remote endpoint, or `--backend remote` to disable local fallback.
- **Voice brief requirements** (enforced by `h3_app.voice_design.validate_inputs`):
  - Description (1–2000 chars): **explicitly state sex (`male`/`female`), age, timbre, cadence/energy, and `"Clean dry studio speech, no music or noise."`**
  - Preview text (1–1000 chars): 2–4 natural spoken sentences in the target language with **no `< > [ ]` control tags**.
- **`voice_profiles.json` schema**:
  ```json
  {
    "speakers": {
      "S1": {
        "character_name": "Mara",
        "filename": "voice_mara.wav",
        "language": "English",
        "voice_description": "32-year-old female, warm steady mezzo-soprano, calm measured cadence, slight coastal rasp. Clean dry studio speech, no music or noise.",
        "sample_text": "The fog rolled in past the breakwater before sunrise. Hold the lantern steady and watch the tide line."
      }
    }
  }
  ```

---

## 4. Two-Way Sync & Partial-Take Safety (`pull` / `push`)

Prism Storyboard uses `h3_app.project_transfer.remote` with delta negotiation, parallel byte-range transfer, and **partial-overwrite take merging** (`_merge_partial_storyboard_overwrite`):

| `--takes` mode | What transfers | Best used for |
| --- | --- | --- |
| `all` (default) | Board JSON, cast, scene media, **every** take video/latent/tail/review sidecar, and all saved versions. | Full backup, multi-take auditioning/ranking locally, complete archive sync. |
| `in_use` | Board JSON, cast, scene media, and only each scene's **active `in_use`** take (plus review sidecars & posters). | Fast local visual review, continuity audit, subtitle editing, and FFmpeg join/export on heavy multi-take boards. |
| `none` | Board JSON, cast, scene media, and only continuation latents/tails needed by pending `flow` scenes. | Ultra-fast prompt/media/cast editing on a large already-rendered storyboard without downloading gigabytes of MP4s. |

- When you pull with `--takes in_use` or `--takes none` and later `push --conflict overwrite`, the remote Workshop **automatically preserves every omitted remote take and saved version** while applying your prompt, cast, scene, subtitle, and active-take edits!
- Always remind the user to leave the GPU Studio Storyboard editor idle while pushing an overwrite so two servers never race on the same storyboard.

---

## 5. Post-Generation Local Refinement Checklist

After pulling a rendered storyboard from persistent Workshop into `<workspace>`:

1. **Visual & structural audit (`inspect --sheets`)**:
   - Inspect `conditioning_sheet_*.jpg` (verify `<Picture N>` slots and aspect ratios) and `takes_sheet_*.jpg` (Start / Mid / End triptych per scene).
   - Compare **Scene `N` END** directly against **Scene `N+1` START** to catch identity drift, lighting shifts, wardrobe changes, and broken `flow` handoffs.
2. **Multimodal Gemini QA (`review`, CPU-only via `.env` `GEMINI_API_KEY`)**:
   - `--action score`: Gemini Decision multi-aspect rubric scores (`visuals`, `style`, `camera`, `action`, `continuity`, `audio`, `speech`, `overall`), persisted to `<video>.review.json`.
   - `--action rank [--apply]`: Compares 2–4 candidate takes of a scene in one Decision call and optionally switches `in_use` to the winner.
   - `--action continuity`: Audits consecutive active takes across identity, lighting, wardrobe, and transition smoothness (automatically slides overlapping windows for >6-scene boards).
   - `--action review [--scene N] [--advice "..."] [--apply]`: Uploads the generated take video+audio + active references to Gemini for concrete timestamped issues + a production-ready `finetuned_prompt`. With `--apply`, writes `finetuned_prompt` straight to the scene (marking only that scene + downstream `flow` scenes `outdated` for selective GPU re-render).
3. **Surgical prompt & conditioning edits (`export-spec` → edit → `import-spec`)**:
   - Export editable `spec.json` + `prompts/*.txt` + `cast/` + `media/` with `export-spec`.
   - Edit only the failing scene prompt(s) or regenerate broken conditioning keyframes with `gen-images`.
   - Apply back with `import-spec --project <ID>`: unchanged scenes keep their exact `id`, `takes`, `in_use`, and `done` state (media is deduplicated by SHA-256 content hash, and UI-created boards without `key` are automatically matched by `scene["id"]`).
4. **Interactive local CPU Workshop review (`serve` → `http://127.0.0.1:7862/storyboard/`)**:
   - Switch active takes (`Use this take`), mark acceptable takes current (`Mark up to date`), upload manual/edited takes, conform `Video from Media` scenes on CPU, edit & translate subtitles (Gemini / Global LLM), save/branch/restore versions, and test **Play full video** / **Export to Media**.
5. **Local FFmpeg join & subtitle export check (`render`)**:
   - Run `render --prepare-media` (and optionally `--burn-subtitles --translation "..." --translate`) to verify clean overlap trimming, audio crossfades, and subtitle alignment before pushing.
6. **Pre-push gate & live verification (`validate` → `push --verify`)**:
   - Run `validate` and resolve all errors.
   - Push with `push --verify` to confirm live HTTP 200/206 on `/storyboard/api/boards/<id>`, cast portraits, conditioning media, active take videos, and WebVTT tracks on the persistent Workshop.

---

## 6. Deployment & GPU Boundaries (Strict)

- **Never** deploy, redeploy, stop, or modify remote cloud/Modal containers from this skill.
- **Never** invoke remote GPU video rendering from local CLI scripts. Local tooling handles planning, parallel hosted image generation, remote/local-3080-Ti voice design, Gemini take QA, subtitle editing/translation, `Video from Media` conform, FFmpeg join/export, and bidirectional Workshop sync.
- GPU H3 scene rendering and GPU ASR audio-subtitle alignment happen on **Prism Studio → Storyboard (`/storyboard/`)** after pushing to the shared persistent Workshop.
