# Storyboard Authoring, Mode Selection & MiniMax H3 Prompt Rules

Exact invariants synthesized from Prism Storyboard's codebase (`h3_app/storyboard/`, `prompts/prompt.txt`) and battle-tested MiniMax H3 multi-clip film production runs.

---

## 0. Authoritative Repo Code & Persistence Contract

Never invent ad-hoc Storyboard JSON layouts or prompt formats. Always follow the repo's real schema and validate through `storyboard_sync.py validate` before pushing:

- **Authoritative files**:
  - `prompts/prompt.txt` — canonical MiniMax H3 prompt specification (exact field names, alignment headers, `<d>` speech grammar, Ref2VA 6-section template, three-layer audio separation).
  - `h3_app/storyboard/model.py` — Storyboard document schema, `SCENE_SECONDS` (`5..60` whole seconds; `5..15s` single H3 window, `16..60s` sequential windows), `OVERLAP_FRAMES` (`22`, `39`, `56`; default `39` ≈ `1.625s` at 24 fps), `MAX_CAST = 9`, `MAX_REFERENCE_IMAGES = 9`, `MAX_REFERENCE_VIDEOS = 3`, `MAX_REFERENCE_AUDIOS = 3`, `TAIL_FRAMES = 73` (`>= 3.04s` for continued `Video from Media` scenes).
  - `h3_app/storyboard/service.py` — `StoryboardService` (`create`, `sync`, `update_scene`, `use_take`, `mark_take_current`, `prepare_media_scene`, `edit_take_subtitles`, `render`).
  - `h3_app/storyboard/bridge.py` — `soundstage_plan` / `storyboard_spec_from_soundstage` (promoting a Soundstage project into a Storyboard).
- **Workspace directory layout** (expected by `storyboard_sync.py` and local CPU Workshop):
  - `<workspace>/outputs/h3/`, `<workspace>/state/` (`WorkspaceStore` SQLite DB), `<workspace>/input/`.
  - Storyboard takes & scene media live under `<workspace>/outputs/h3/h3/.storyboard/<board_id>/`; cast portraits live under `<workspace>/state/storyboards/<board_id>/cast/`.
- **Declarative `spec.json` schema** (consumed by `storyboard_sync.py import-spec` and emitted by `export-spec`):
  ```json
  {
    "name": "Keeper's Letter",
    "settings": {
      "width": 1920,
      "height": 1088
    },
    "cast": [
      {"name": "Mara", "image": "cast/mara.png"}
    ],
    "scenes": [
      {
        "key": "scene_01",
        "title": "Harbor arrival",
        "prompt_file": "prompts/01_scene_01.txt",
        "seconds": 8,
        "link": "cut",
        "mode": "Reference media",
        "cast": ["Mara"],
        "ref_images": ["media/ref_scene_harbor.png"],
        "ref_audios": ["media/voice_mara.wav"],
        "takes_per_run": 1
      },
      {
        "key": "scene_02",
        "title": "Opening the latch",
        "prompt_file": "prompts/02_scene_02.txt",
        "seconds": 6,
        "link": "flow",
        "overlap": 39,
        "mode": "First / last frame",
        "last_image": "media/scene_02_last.png",
        "ref_audios": ["media/voice_mara.wav"]
      },
      {
        "key": "scene_03",
        "kind": "media",
        "title": "Archival storm insert",
        "video": "media/storm.mp4",
        "video_in": 0.0,
        "video_out": 5.0,
        "fit": "crop"
      }
    ]
  }
  ```
  - Every scene should carry a stable `key` (`scene_01`, `clip_01`, or existing `scene["id"]`) so `import-spec --project <ID>` matches scenes in place via `StoryboardService.sync`, preserving takes and `done` state on unchanged scenes!
  - Omit `"settings"` or `"cast"` on partial spec updates when you want to keep the storyboard's existing H3 settings or cast portraits untouched.

---

## 1. Mode Selection Matrix & Continuity Rules

Modes are **conditioning strategies chosen for the hardest uncertainty**, never quality tiers:

| Storyboard `mode` | Effective H3 Mode | Choose when | Avoid / switch when |
| --- | --- | --- | --- |
| `Text to video` | **T2VA** | Generic B-roll, weather, landscapes, abstract transitions, or exploratory pilots with no recurring identity, hero prop, or voice lock. | Any recurring named character, speaker, hero prop, or exact set must match another scene. |
| `First / last frame` (`first_image` only, `cut`) | **I2VA** | Exact opening composition & identity matter while the ending stays organic (micro-performance, reaction, subtle camera move). | Distant arrival, threshold crossing, transformation, or depth traversal needs a locked end state; or subject enters after frame 1. |
| `First / last frame` (`first_image` + `last_image`, `cut`) | **FL2VA** | Both endpoints are meaningful and physically reachable: threshold crossings, pickups/handovers, contact/impact, approach traversal, match cuts, or end-card formation. | Pair implies impossible motion/geometry or a decorative last frame adds rigidity without control. |
| `First / last frame` (`last_image` only, or `link: "flow"`) | **L2VA** (*Last frame*) | Continuing from the previous scene's active take (`flow`) while steering toward a target ending frame, or fresh shot converging onto an exact ending frame. | Missing `last_image` on a `flow` Frames scene (Storyboard refuses to run it!). |
| `Reference media` | **Ref2VA** | Recurring character/prop cards + scene anchor across multiple shots, subjects entering mid-shot, multi-character dialogue, or camera/blocking freedom without frozen first/last frames. Also supports `ref_videos` (`<Video 1..3>`) motion guides! | An exact opening or arrival pixel layout is mandatory. Never rely on 3+ isolated character cards with zero scene anchor in narrative environments. |
| `kind: "media"` | **Video from Media** | Inserting an existing real video clip (`resize` or `crop`), prepared on CPU via FFmpeg. A following `flow` scene can continue directly from its last 73 frames (`>= 3.04s`). | Source clip trimmed under 3.04s when followed by a `flow` scene. |

> [!IMPORTANT]
> **Narrative Character Continuity Rule (Strict):** Any multi-scene film (`>= 2` scenes) featuring recurring named characters, dialogue speakers, or hero props MUST NOT use an all-T2VA plan. Create character/scene/prop reference cards and use `Reference media` (Ref2VA) or `First / last frame` (I2VA/FL2VA) wherever recurring subjects appear.

---

## 2. `flow` vs `cut` Joins & `<Picture N>` Indexing

### Scene links (`link: "flow"` vs `link: "cut"`)
- **`cut` (Start fresh)**: Required for Scene 1 (`index == 0`), any new location or time jump, reverse/new angles showing subjects absent from the previous ending, or montage cuts.
- **`flow` (Continues previous scene)**: Latent continuation carrying motion, camera, and audio across ~1.6 s (`overlap = 39` frames, or `22`/`56`) that Storyboard trims automatically when joining:
  - **Ref2VA + `flow`**: Keeps all cast/reference pictures, reference videos, and voices. **Preferred** for continuing character scenes.
  - **FL2VA + `flow`**: Storyboard **ignores `first_image`** and runs as **`Last frame` (L2VA)** using only `last_image` as `<Picture 1>` (plus `ref_audios` as `fl2va_audio_1..3`). Your prompt MUST use the **L2VA alignment header** (or pass `"auto_adapt_continuing": true` in `spec.json`).
  - **I2VA + `flow`**: Because `first_image` is dropped and there is no `last_image`, a continuing I2VA scene must switch to `mode: "Text to video"` (no frame or voice refs) or add a `last_image` (L2VA) or use `Reference media`.
  - **Do not chain long `flow` runs (>= 4 consecutive scenes)** unless strictly needed: visual drift compounds and editing or switching any earlier take marks every downstream `flow` scene `outdated` up to the next `cut`.
  - **Never chain a wide view from a tight close-up ending**: a close-up hides other actors and room layout, causing H3 to invent strangers/wrong sets. Use a `cut` with an inspected wide keyframe or `Reference media` instead.

### Exact `<Picture N>` / `<Video N>` / `<Audio N>` slot mapping in Storyboard
1. **In `Reference media` (`Ref2VA`)**:
   - Storyboard packs `selected_cast(board, scene)` FIRST, then `scene["ref_images"]`, up to 9 total pictures:
     - `cast[0..k-1]` → `<Picture 1> .. <Picture k>`
     - `ref_images[0..m-1]` → `<Picture k+1> .. <Picture k+m>`
   - `ref_videos[0..v-1]` → `<Video 1> .. <Video v>` (max 3)
   - `ref_audios[0..a-1]` → `<Audio 1> .. <Audio a>` (max 3)
   - When your prompt starts with `subject_definitions:`, Storyboard does **not** prepend auto `"Name is <Picture N>."` text — your `subject_definitions:` owns the exact `<Picture 1..k+m>` mapping cleanly.
   - Tip: If you want `ref_images` alone to start at `<Picture 1>` without cast offset, leave `scene["cast"] = []` (or keep cast portraits in `board["cast"]` and account for `cast` occupying `<Picture 1..k>`).
2. **In `First / last frame` (`I2VA` / `FL2VA` / `L2VA`)**:
   - Fresh `cut` with both frames (`FL2VA`): `<Picture 1>` = `first_image`, `<Picture 2>` = `last_image`.
   - Fresh `cut` with `first_image` only (`I2VA`): `<Picture 1>` = `first_image`.
   - Continuing `flow` or `last_image` only (`L2VA`): `<Picture 1>` = `last_image`.
   - `ref_audios[0..a-1]` → `fl2va_audio_1..3` → `<Audio 1> .. <Audio a>` (max 3). Keep the I2VA/FL2VA/L2VA format — **never** convert a frame-anchored scene to Ref2VA just because voices are attached.

---

## 3. Authoritative MiniMax H3 Prompt Format (`prompts/prompt.txt`)

Raw prompt text only — no Markdown code fences, scene title headings, or commentary. Write structural/action prose in **English**; preserve exact original language, script, spelling, and punctuation inside `<d>[Language] ...</d>` and `"..."` visible text.

### A. Base Modes (`T2VA`, `I2VA`, `FL2VA`, `L2VA`) — Exact 3 Fields
Fields in exact order:
```text
integrated_multimodal_description: ...

overall_soundscape: ...

non_diegetic_music: ...
```
Alignment header on line 1 (followed by **one blank line** before `integrated_multimodal_description:`), where `N` = final `[Shot N]` number and `S.SS` = scene duration to 2 decimals (e.g. `05.00`, `10.00`):
- **T2VA**: No alignment header; start directly with `integrated_multimodal_description:`.
- **I2VA**:
  `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
- **FL2VA**:
  `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.`
- **L2VA** (including continuing `flow` Frames scenes):
  `How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.`

### B. Full-Reference Mode (`Ref2VA`) — Exact 6 Fields
Fields in exact order:
1. `subject_definitions:` — Concise static definition of every `<Subject N>`, `<Picture N>`, `<Video N>`, and `<Audio N>`. Bind every attached `<Audio N>` here too (e.g. `<Audio 1> is the voice-timbre reference for <Subject 1> (S1), containing a spoken English vocal layer.`).
2. `summary:` — Start with `[reference generation + audio reference]` (or `[reference generation]` if silent) followed by 1–3 technical sentences summarizing subjects, progression, and `<Audio N>` role. **Never copy editorial scene titles or duplicate spoken dialogue here.**
3. `retention_analysis:` — Appearance shots and canonical retention term per reference (`fully_preserved`, `partially_preserved`, `attribute_transfer`, `weak_reference`, `newly_generated` for visuals; `fully_copy`, `partially_copy`, `reference`, `weak_reference` for audio). **Never put `(S#)` speaker IDs here.**
4. `detailed_description:` — 1–2 sentences of global visual style/lighting, followed on the next line by `[Shot 1]`, `[Shot 2] At MM:SS.mmm, ...` referencing `<Subject N>` / `<Video N>` / `<Audio N>` without repeating static definitions.
5. `overall_soundscape:` — Strictly **1 continuous English paragraph (1–4 sentences)** of ambient room tone, synchronized Foley, and non-verbal sounds (or `N/A` for complete silence). **Never repeat dialogue or place lip-closure instructions here.**
6. `non_diegetic_music:` — Strictly **1–3 English sentences** of audience-only score (instrumentation, tempo/BPM, dynamics) subordinate to speech, or `N/A`.

### C. Multi-Shot Syntax, Speech & Anti-Blooper Rules
1. **Sequential `[Shot N]` & timestamps**: `[Shot 1]` starts at `0.00s` (NO `At ...` timestamp). Every subsequent cut MUST start with `[Shot N] At MM:SS.mmm,` with strictly increasing timestamps `< scene["seconds"]`. Include a continuity clause in later shots showing returning characters (`"Identity, faces, hairstyles, and uniforms/costumes remain fully consistent with [Shot 1]."`).
2. **1-based speakers & rich noun phrases**: Use `(S1)`, `(S2)`, `(S3)` in order of first vocalization (avoid `(S0)`). Never write bare `speaker (S1)` or `the off-screen voice (S1)`; always describe identity/role + vocal timbre and cite `<Audio N>` right before `<d>`:
   `Using the voice timbre referenced from <Audio 1>, <Subject 1> (S1), a weathered harbor keeper with a gravelly baritone, says, <d>[English] Measure twice, cut once.</d>`
3. **Closed-lips rule for voiceover & post-dialogue mouth closure (empirically verified)**:
   - **Off-screen voiceover**: Use `says in an off-screen voiceover` and **immediately after `</d>`** state that visible character(s)' lips remain completely closed (`... <d>[English] I still remember that road.</d> while <Subject 1>'s lips remain completely closed.`). When 2+ characters are visible during narration, **avoid conversational staging** (facing each other, leaning in, nodding/smiling) — stage them walking side by side or looking ahead in 3/4 view so H3's talking-head prior does not trigger lip movement.
   - **Scene-level Silent Acting LoRA (`silent_acting`)**: For any scene where **all** spoken `<d>` lines are off-screen voiceover / narration / inner monologue while character(s) are visible on stage, `storyboard_sync.py import-spec` **automatically enables** `"silent_acting": true` (`"silent_acting_strength": 1.4`) across T2VA, I2VA/FL2VA, and Ref2VA to suppress unintended visual lip sync (and `validate` warns if it is turned off). Keep it `false` on scenes with on-screen dialogue (or mixed on-screen + off-screen lines); you can always override explicitly per scene in `spec.json` with `"silent_acting": true|false` and `"silent_acting_strength": 1.4`.
   - **On-screen dialogue**: Immediately after `</d>`, describe the speaker closing their lips/mouth into a concrete silent physical action (`She closes her lips and sets the brass key onto the desk.`) so H3 cleanly terminates speech instead of repeating lines or hallucinating trailing syllables.
   - **Never write meta-speech prose** (`"not sample playback"`, `"delivered once"`, `"no further speech"`, `"after the last syllable"`) — H3 can speak those words aloud!
4. **Speech timing budget & dead-air control**:
   - Estimate speech at `~5.0 CJK chars/s` or `~2.8 English words/s` + `0.1s` per punctuation cluster + `0.25s` per speaker change + `0.7s` head/tail buffer. Keep `scene["seconds"]` tight to speech + ~1–1.5s natural action buffer (minimum `5s`, sweet spot `5–15s`); leaving >2.2s of empty dead air after a short line risks repeated dialogue or gibberish.
   - Keep complete sentences intact inside each clip (no mid-sentence cuts across separately generated clips).
   - **Decouple heavy kinetic action from speech**: deliver spoken lines during modest head/torso motion, then trigger fast strikes, hand seals, or acrobatic moves after `</d>`.
5. **Continuity & materiality**:
   - **Explicit state overrides**: Whenever a scene removes/changes an accessory present on a reference card (hat, hood, glasses, lit lantern), explicitly state the new physical state (`"hood lowered onto shoulders, bare head"`).
   - **Positive materiality over negation**: Write `"calm closed-mouth expression"` / `"matte dark brass"` instead of `"no smile"` / `"not glowing"`.
   - **Release before handoff**: Explicitly settle Character A's posture/prop grip before cutting or panning to Character B.
   - **Screen-space over compass-space**: Use screen-left/screen-right and concrete step counts instead of `"east wall"`.
