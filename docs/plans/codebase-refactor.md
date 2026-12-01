# Codebase refactor plan

Start with Audio Studio and Media. In the 40 commits ending at `575f645`, the Media browser entry point changed 11 times, the Audio page backend 10, the Audio browser entry point 9, and the Media page backend 8. Recent fixes touched job leasing, polling, take handoffs and file access. Use those behaviors to set the order of work.

## 1. Extract alignment formatting as the first PR

`format_adjusted_alignment` in `h3_ui/audio/page.py` repeats word filtering and timestamp normalization for two accepted request shapes. Move the transformation next to the existing formatters in `h3_app/audio/align.py`. Keep the route responsible for HTTP and preserve line precedence, empty-input handling, rounding, speaker fields and the VTT, SRT and JSON response. Exercise both shapes through the route in `tests/test_unified_audio.py`. This change can ship independently of the page split.

## 2. Split the Audio backend by operation

First move voice and sound library endpoints into an Audio-local route installer. Keep `install_audio_page` as the public entry point and pass its existing page state to the installer. Preserve the distinct access rules for library previews, uploads and owner-scoped takes. Verify listing, streaming and denied access through FastAPI.

Then isolate generation handlers from boot, draft and library handling. Trace TTS and one other operation through admission, GPU lease, completion, polling and stop. Reuse the existing page-run and jobs primitives for steps with identical semantics. Keep engine-specific request preparation and result recording with each handler. Verify busy, failed, stopped and successful runs, including whether another owner can read the result. Use the unified-audio and job-admission suites.

## 3. Extract Audio Studio take review and handoffs

`h3_ui/audio/page/app.js` combines seven modes, calls both Audio and Song APIs, and updates take selection from several result handlers. Extract take selection and result-to-stage mapping first. Keep the page as the owner of the current selection and pass the relevant state and callbacks to the extracted code. Follow with the actions that send a selected take to transcription or alignment. Reuse the existing audio kit for playback.

Check a completed speech take, a Song take and a restored session through selection, playback and handoff. Confirm that each handoff uses the selected file and draft. Run the take-review tests and exercise the browser flow where it covers interactions beyond those tests.

## 4. Split Media along existing interaction boundaries

Begin with A/B comparison in `h3_ui/media/page/app.js`, which already has a dedicated section and browser test. Keep selection, mode and polling in the entry point. Pass the selected pair into the comparison view. Verify switching selections and returning to browse with the existing Media compare browser scenario.

Move the layer editor in a follow-up. Check that finishing work continues polling after leaving the editor and that its result opens against the right asset. On the Python side, extract structured metadata presentation from `h3_ui/media/page.py` independently. Keep file resolution, deletion checks and job submission with their existing owners. Run the Media page tests for the backend change and the affected browser scenario for each UI move.

## 5. Reassess shared infrastructure after the feature splits

Use the ownership map in `docs/architecture.md` to review remaining duplication. Two candidates are Breeze request preparation across Audio Studio and Soundstage, and model declarations across inventory and catalog. For each, trace one real change end to end and identify which fields or rules must agree across callers. Extract only those rules. Keep model provisioning usable by both local and Modal startup and preserve the manifest schema and locking. Schedule this work only if the review identifies a concrete duplicated rule.

## Merge and verification

Land one independently reversible extraction per PR. Keep public routes, positional generation APIs, persisted drafts and take records compatible throughout. Update source-layout assertions alongside moves while retaining behavioral checks at the public entry point. Run the affected feature tests for each PR, plus `tests/test_import_boundaries.py` when moving Python code across modules. Reserve a broader integration run for changes that cross page, worker or deployment boundaries. Update the architecture ownership table as each change lands.
