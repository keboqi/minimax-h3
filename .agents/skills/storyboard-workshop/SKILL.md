---
name: storyboard-workshop
description: >-
  End-to-end runbook and CLI tooling for creating Prism Storyboard projects,
  generating local conditioning images (parallel GPT Image 2.5 flare+sunburst
  across primary+failback endpoints, or Nano Banana 3) and master voice cards
  (MODAL_TTS_URL with automatic local CUDA GPU Qwen3-TTS VoiceDesign fallback),
  performing two-way pull/push sync with a persistent CPU Workshop (or GPU
  Studio), launching a fast local CPU Workshop for review, and running
  post-generation take QA, continuity audit, prompt/media/subtitle refinement,
  and local FFmpeg export verification. Use when creating a new Storyboard
  project, promoting a Soundstage project to Storyboard, pulling an existing
  Storyboard from a persistent Workshop for local refinement, running a local
  review instance, or pushing a refined Storyboard back to Workshop.
---

# Storyboard Workshop Production Workflow

Use this skill to take a Prism Storyboard multi-scene H3 film through the full **Plan & Prepare Media → Validate & Push to Workshop → GPU Studio Render → Local Pull & Refine → Verify → Push Back** loop using the repo's built-in delta project transfer API, local conditioning generators, Gemini multimodal QA, and local CPU Workshop.

> Detailed mode selection, `flow` vs `cut` continuation semantics, `<Picture N>` cast/media indexing, and exact MiniMax H3 prompt contracts live in [authoring-and-prompt-rules.md](./references/authoring-and-prompt-rules.md). Conditioning asset craft, parallel GPT Image 2.5 / Nano Banana 3 generation, remote/local GPU voice design, partial-take sync, and post-generation QA rules live in [conditioning-and-refinement-rules.md](./references/conditioning-and-refinement-rules.md). Read both before authoring scenes or revising a pulled storyboard.
>
> **Active monitoring (never blindly wait):** For any long-running media generation (`gen-images`, `gen-voices`), remote `pull`/`push`, GPU render, Gemini `review`, or FFmpeg `render`, do NOT sit blindly behind long timeouts. Set a short `NotificationTimeoutSeconds` (`30–60` s) heartbeat, inspect live task output / job status / disk progress on every check-in to verify real forward motion, and intervene immediately if a command stalls (without blindly resubmitting an in-flight remote job).

---

## Tooling: `storyboard_sync.py`

All transfer, media generation, validation, inspection, QA, rendering, and local-review operations are handled by [storyboard_sync.py](./scripts/storyboard_sync.py) (with local image/voice backends in [conditioning_media.py](./scripts/conditioning_media.py)). Always run from the repository root with `PYTHONPATH=.` (in Windows PowerShell 5.1, separate commands with `;`, not `&&`).

> **Unified local storage (default):** Omit `--workspace` (or pass `--workspace local`) to operate directly on the shared local Prism Studio / CPU Workshop storage (`h3/gradio_outputs`, `h3/ComfyUI/output`, `h3/gradio_outputs/.h3-workspace/` — storyboards, soundstage projects, media, outputs, and Virtual Hosts) with **no extra sync**. Pass an explicit `--workspace <TEMP_DIR>` only when you want an isolated scratch copy.

| Command | Purpose |
| --- | --- |
| `list [--local \| --url <WORKSHOP_URL> \| --workspace <DIR>]` | List storyboards in shared local Studio/Workshop storage (default when `--url` is omitted) or on a remote Workshop/Studio. |
| `gen-images --spec <REF_SPEC> \| --prompt ... --out ...` | Generate/edit conditioning images in parallel — defaults to **GPT Image 2.5 (`gpt-image-2.5-flare` + `gpt-image-2.5-sunburst`) across BOTH `primary` and `failback` endpoints** (up to 8 parallel slots), with optional `--engine nano_banana` (`gemini-nano-banana-3`) or `--fallback-engine nano_banana`. |
| `gen-voices --spec <VOICE_SPEC> \| --description ... --text ... --out ...` | Generate master speaker voice cards — tries remote `MODAL_TTS_URL` (`/api/design-voice`) first, and if unset or failing, **automatically falls back to local CUDA GPU `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`** (`h3/audio-tools-venv`) and releases VRAM immediately after completion. |
| `import-spec [--workspace <DIR>] --spec <SPEC> [--project <ID>]` | Create a new local storyboard or update an existing one in place via `StoryboardService.sync` (matching scenes by `key` or UI `id` so unchanged scenes keep their takes and `done` state!). Automatically turns on scene-level `silent_acting` (SOLRICKS Silent Acting LoRA, strength `0.5`) for scenes whose spoken `<d>` lines are exclusively off-screen voiceover while characters are on stage (unless explicitly overridden via `"silent_acting"`). Also supports `--from-soundstage "<NAME>"`. |
| `export-spec [--workspace <DIR>] --project <ID_OR_NAME> --out <DIR>` | Export a local storyboard into an editable `spec.json` + per-scene `prompts/*.txt` + `cast/` + `media/` folder for clean surgical edits. |
| `validate [--workspace <DIR>] --project <ID_OR_NAME>` | **Mandatory pre-push gate**: checks `model.validate_scene`, `own_issues`, cast/media file existence, `<Picture N>`/`<Video N>`/`<Audio N>` slot bounds (including `cast + ref_images` and `flow` L2VA shifts), exact `prompts/prompt.txt` headers & 3/6-field schema, `[Shot N] At MM:SS.mmm,` bounds, `<Audio N>` dual binding, speaker noun phrases, speech timing budget, voiceover closed-lips rules & `silent_acting` toggle, and continuity/flow advisories. |
| `pull --url <WORKSHOP_URL> --project <ID_OR_NAME> [--workspace <DIR>]` | Pull a storyboard (resolved by ID or exact name) from persistent Workshop via incremental range transfer. Supports `--takes all\|in_use\|none` (use `in_use` or `none` for fast pulls on heavy rendered boards). |
| `inspect [--workspace <DIR>] --project <ID_OR_NAME> [--sheets <DIR>]` | Print profile, canvas, total duration, storage usage, cast, scene modes/states/takes/scores/subtitles/issues; with `--sheets`, render **conditioning contact sheets** (`<Picture N>` labels) and **Start/Mid/End take triptychs** to inspect visual quality and cross-scene boundary continuity. |
| `review [--workspace <DIR>] --project <ID_OR_NAME> --action score\|review\|rank\|continuity` | Run CPU-side Gemini QA via `.env` `GEMINI_API_KEY`: Decision rubric scoring (`score`), multimodal video+audio critique & `finetuned_prompt` (`review`, `--apply` saves prompt), multi-take comparative ranking (`rank`, `--apply` switches `in_use`), or sliding-window cross-shot continuity audit (`continuity`). |
| `render [--workspace <DIR>] --project <ID_OR_NAME> [--prepare-media]` | Conform pending `Video from Media` scenes and join active takes into a local MP4 (+ soft SRT / WebVTT or `--burn-subtitles` ASS + optional `--translation`) on CPU via FFmpeg. |
| `serve [--workspace <DIR>] [--port 7862]` | Start a local CPU Prism Workshop (`H3_CPU_ONLY=1`) directly over shared local storage (or `<DIR>`), auto-loading `.env` keys, serving `/storyboard/` for interactive take auditioning, subtitle editing, version branching, and preview playback. |
| `push --url <WORKSHOP_URL> --project <ID_OR_NAME> [--workspace <DIR>]` | Runs `validate` first (fail-fast), pushes to persistent Workshop (`conflict=overwrite`, preserving omitted remote takes/versions automatically when partial), and optionally verifies live HTTP 200/206 on board JSON, cast, scene media, takes, and WebVTT (`--verify`). |

Examples (PowerShell — omit `--workspace` to operate directly on local Studio/Workshop storage, or pass `--workspace "$env:TEMP\storyboard_ws"` for an isolated scratch copy):

```powershell
$env:PYTHONPATH='.'
$cli = ".agents/skills/storyboard-workshop/scripts/storyboard_sync.py"

# Direct local Studio/Workshop operations (no sync needed):
python $cli list --local
python $cli inspect --project "My Film" --sheets "$env:TEMP\sb_inspect"
python $cli validate --project "My Film"
python $cli serve --port 7862

# Optional remote Persistent Workshop sync:
$url = "https://<your-workshop>.modal.run"   # or set H3_WORKSHOP_URL in .env
python $cli pull --url $url --project "My Film" --takes in_use
python $cli push --url $url --project "My Film" --takes in_use --verify
```

---

## Workflow A: Create a New Storyboard Project & Push to Persistent Workshop

> **NEVER invent ad-hoc Storyboard schemas or non-official H3 prompt syntax, and NEVER downgrade multi-scene recurring-character stories to all-T2VA.** Follow `prompts/prompt.txt` and both references, and pass `validate` before pushing.

1. **Plan scenes, modes, and `flow` vs `cut` joins**
   - Break the story into ordered **5–15s whole-second scenes** (single H3 window; up to 60s uses sequential windows). For each scene, define entry state `S0`, causal action, exit state `ST`, spoken dialogue, and audio ambience.
   - Choose the conditioning mode for the hardest uncertainty ([authoring-and-prompt-rules.md](./references/authoring-and-prompt-rules.md)): `Reference media` (Ref2VA) for recurring characters/props/sets with camera freedom, `First / last frame` (I2VA/FL2VA/L2VA) for locked opening/arrival compositions or kinetic/threshold bridges, `Text to video` (T2VA) only for non-recurring B-roll/atmosphere, or `kind: "media"` for real video inserts.
   - Decide `link: "flow"` vs `"cut"` at every boundary: Scene 1 is always `cut`; use `flow` only for continuous action in the same space/time (prefer Ref2VA on `flow` character scenes; a `flow` Frames scene drops `first_image` and runs as **L2VA / Last frame**). Never chain a wide shot from a tight close-up ending.
2. **Prepare & visually inspect conditioning images and master voices locally**
   - Author `ref_assets_spec.json` (`style_anchor` → clean single-figure character cards, empty unoccupied architectural scene cards, pure-white scale-anchored prop cards → derived angle/state variants → `I2VA`/`FL2VA`/`L2VA` keyframes).
   - Generate in staged waves via `storyboard_sync.py gen-images` (defaults to parallel **GPT Image 2.5 `flare` + `sunburst`** across **both `primary` and `failback` endpoints**; use `--engine nano_banana` or `--fallback-engine nano_banana` for Nano Banana 3): inspect the style anchor first, then base cards, then derived cards/keyframes.
   - Author `voice_profiles.json` (explicit sex, age, timbre, cadence, `"Clean dry studio speech, no music or noise."`, plus 2–4 sentence preview text) and run `storyboard_sync.py gen-voices` (uses `MODAL_TTS_URL` from `.env`, automatically falling back to local RTX GPU `Qwen3-TTS-12Hz-1.7B-VoiceDesign` if remote is unset or fails). Listen to each voice card before binding.
3. **Author MiniMax H3 prompts & assemble `spec.json`**
   - Write each scene's prompt strictly to `prompts/prompt.txt`: exact alignment header (`I2VA` / `FL2VA` / `L2VA`), exact 3 fields (base modes) or 6 fields (`Ref2VA`), sequential `[Shot 1]`, `[Shot 2] At MM:SS.mmm,` markers, 1-based `(S1)` speaker noun phrases with `<Audio N>` dual binding, post-`</d>` physical mouth closure, official post-`</d>` closed-lips clause for off-screen voiceover (with non-conversational staging for multi-character VO; `import-spec` also auto-enables scene-level `silent_acting: true` on off-screen-only VO scenes with on-stage characters across T2VA/I2VA/Ref2VA to prevent visual lip sync), tight speech timing budget, and zero meta-speech phrases or editorial titles in `summary:`.
   - Remember `<Picture N>` ordering in `Reference media`: board `cast` slots come **first** (`<Picture 1..k>`), followed by `scene["ref_images"]` (`<Picture k+1..k+m>`).
   - Import into a local workspace via `storyboard_sync.py import-spec --workspace <DIR> --spec <SPEC_JSON>` (or promote an existing Soundstage project with `--from-soundstage "<NAME>"`).
   - For promotion use `import-spec --from-soundstage "<NAME>"` in the same workspace. This produces a draft. Check shot lengths against the mix, cast portraits and continuity at each dissolve. Review the full script for missing beats, especially for script-only sources. Use `export-spec`, adapt the prompts to the selected H3 modes, bind dialogue and conditioning, then reimport with `--project <BOARD_ID>`. Keep the original Soundstage project.
4. **Validate, locally inspect & push to persistent Workshop**
   - Run `storyboard_sync.py inspect --workspace <DIR> --project "<NAME>" --sheets <DIR>/inspect` to double-check all conditioning images and slot counts.
   - Run `storyboard_sync.py validate --workspace <DIR> --project "<NAME>"` and fix every reported error (and review all warnings).
   - Optional: launch `storyboard_sync.py serve --workspace <DIR> --port 7862` to inspect the storyboard layout in `/storyboard/`.
   - Push to persistent CPU Workshop via `storyboard_sync.py push --url <URL> --project "<NAME>" --workspace <DIR> --verify`.
5. **GPU Studio rendering handoff**
   - Direct the user to **Prism Studio → Storyboard (`/storyboard/`)** on the GPU endpoint (which shares the workspace with persistent Workshop, or pulls from it) to run **Generate all remaining scenes** or **Auto render** (with optional multi-take Decision scoring), align GPU ASR subtitles if needed, and push rendered takes back to persistent Workshop.
   - For explicitly authorized GPU runs, prefer [modal-studio](../modal-studio/SKILL.md) when `MODAL_PROFILE` is configured in `.env` (already deployed with models downloaded — wake, push to `https://<MODAL_PROFILE>--h3.modal.run`, generate, pull, then terminate the container). Otherwise delegate temporary VM selection, profile checks, execution and teardown to `nebius-vm`. If generation is not authorized, leave it to the user in Studio.

---

## Workflow B: Pull Generated Storyboard, Refine Locally & Push Production Final

1. **Pull from persistent Workshop into a local workspace**
   - Run `storyboard_sync.py pull --url <URL> --project "<ID_OR_NAME>" --workspace <DIR> --takes all` (or `--takes in_use` for fast review of active takes, or `--takes none` for prompt/media-only edits on very large boards).
2. **Inspect real generated takes & continuity before editing**
   - Run `storyboard_sync.py inspect --workspace <DIR> --project "<NAME>" --sheets <DIR>/inspect`.
   - Visually review `conditioning_sheet_*.jpg` and `takes_sheet_*.jpg` (Start / Mid / End frame triptych per scene), checking boundary continuity between Scene `N` END and Scene `N+1` START, identity consistency, framing, and `outdated` / `draft` status.
3. **Run CPU-side Gemini QA & comparative ranking (optional, uses `.env` `GEMINI_API_KEY`)**
   - Score active takes: `storyboard_sync.py review --workspace <DIR> --project "<NAME>" --action score`.
   - Rank multi-take scenes and auto-select winners: `storyboard_sync.py review --workspace <DIR> --project "<NAME>" --action rank --apply`.
   - Audit adjacent transitions across the whole film: `storyboard_sync.py review --workspace <DIR> --project "<NAME>" --action continuity`.
   - Deep-review weak takes (video + audio + active references) for timestamped defects and a production-ready `finetuned_prompt`: `storyboard_sync.py review --workspace <DIR> --project "<NAME>" --action review --scene <N> --advice "<note>" [--apply]`.
4. **Apply surgical local refinements without losing good takes**
   - Run `storyboard_sync.py export-spec --workspace <DIR> --project "<NAME>" --out <DIR>/edit`.
   - Edit only the failing scene prompt(s) in `prompts/*.txt` or regenerate flawed conditioning images/voices locally with `gen-images` / `gen-voices`.
   - Re-import in place via `storyboard_sync.py import-spec --workspace <DIR> --spec <DIR>/edit/spec.json --project "<NAME>"` — unchanged scenes keep their exact takes and `done` state (content-hash deduplicated; only modified scenes and downstream `flow` chains become `outdated`).
5. **Review locally in CPU Workshop & verify FFmpeg join / subtitles**
   - Run `storyboard_sync.py serve --workspace <DIR> --port 7862` and review at `http://127.0.0.1:7862/storyboard/`: audition/switch takes, mark acceptable takes current, prepare `Video from Media` scenes on CPU, edit/translate bilingual subtitles, save a version checkpoint, and test **Play full video** / **Export to Media**.
   - Or verify headlessly with `storyboard_sync.py render --workspace <DIR> --project "<NAME>" --prepare-media [--burn-subtitles --translation "Chinese (Simplified)" --translate]`.
6. **Validate & push final storyboard back to persistent Workshop**
   - Remind the user to leave the GPU Studio Storyboard editor idle while pushing.
   - Run `storyboard_sync.py validate --workspace <DIR> --project "<NAME>"` and fix any errors.
   - Run `storyboard_sync.py push --url <URL> --project "<NAME>" --workspace <DIR> [--takes all|in_use|none] --verify`.
   - Confirm live verification reports all scenes, cast portraits (HTTP 200), conditioning media (HTTP 200), ready active takes (HTTP 206), and WebVTT subtitle tracks (HTTP 200) live on Workshop, and report any `outdated` scenes ready for selective re-render on GPU Studio.
