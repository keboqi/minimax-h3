# Architecture

See the [system refactor plan](plans/system-refactor.md) for the migration sequence and verification criteria.

The UI describes the **next run**. Each completed output has an independent **settings used** record.

## User behavior

- Generation presets apply sampling, encoder, offload, attention, start-frame cap and refinement defaults. Singularity also selects its base model; the other presets preserve the selected model. All preserve prompt, media, output format, dimensions, duration and seed.
- Editing an active preset field shows **Modified**. The details list actual differences, and **Restore preset settings** reapplies only the preset-owned fields.
- Normal and Turbo maintain separate session preferences. The first visit to a mode starts from the selected preset.
- Required adjustments are separate from manual differences. Native refinement forces acceleration Off; BF16 requires stage offload; the 500K decoder produces one frame.
- Inactive preferences remain stored when switching output formats or attention implementations. They do not affect execution or the active modification count.
- Readiness and execution details use the shared resolved settings. Prompt and conditioning requirements are checked separately.
- Browser preferences use schema version 12 inside the original v3 BrowserState transport key and secret, allowing existing encrypted preferences to migrate in place. Each field is validated; presets are not reapplied during restoration. The common Image composer owns image intent and non-secret writer choices; hidden legacy Qwen mode preferences migrate to it. Qwen technical settings, independent finishing models and workspace task/engine selection are included.
- Prompts, uploaded paths, credentials, outputs and transient confirmations are excluded from browser preferences.
- Page load restores preferences, resolves settings and restores navigation in one response. Values equal to their defaults are not rewritten, so their change listeners stay idle.
- Each settings edit returns its presentation and its preference save in the same direct (unqueued) response. The session's preference snapshot sends a save only when the allowlisted values changed. Controls outside H3 settings and navigation save through one direct request.
- Existing public generation API names and positional contracts remain available. H3 UI preset context is carried through a separate internal adapter.

## Boundaries

| Module | Owns |
|---|---|
| setup_h3.py, run_h3.sh, modal_h3.py, modal_workshop.py, Colab notebook | Environment provisioning and deployment lifecycle (including CPU-only Workshop deployments and `H3_CPU_ONLY` preview) |
| h3_requirements.py | Dependency compatibility policy shared by setup and Modal |
| h3_node_patches.py, h3_attention.py, custom_nodes/H3Acceleration/ | Pinned upstream compatibility patches and GPU runtime optimizations |
| h3_app/config.py | Immutable startup paths, backend mode and transport limits |
| h3_sources.py | Repository, revision and wheel pins shared by local and Modal setup |
| h3_app/settings.py, resources.py | Requested/effective settings, presets and output-specific decoder dependencies |
| h3_app/contracts.py | Stable positional API ordering |
| h3_app/model_types.py, model_service.py | Model selection, lazy provisioning through `ensure_models`, and TensorRT engine lifecycle |
| h3_model_catalog.py, h3_models.py | Declarative model inventory, profile/config schema, and manifest transactions locked across threads and processes |
| h3_app/jobs.py, gpu_runtime.py | Bounded admission, immutable requests, input leases, durable technical ledgers, exact retries, browser ownership, cancellation, the application GPU lease, and registered VRAM server release |
| h3_app/workspace_store.py, workspace_admin.py, project_transfer/ | SQLite ownership, technical history, asset annotations, backup/restore, and Soundstage/Storyboard/Dubbing/Remake project archive and peer transfer |
| h3_ui/prompt_controller.py, model_controller.py, media_controller.py, media/finishing.py | The H3 prompt writer, model downloads, and the Media library with its finishing jobs and H3 input-image tools. Their service records hold only the runtime and late-bound ComfyUI, graph and file effects; `application.py` builds one of each (`PROMPTS`, `MODELS`, `MEDIA`) |
| h3_app/comfy.py, execution.py | HTTP transport and one submission lifecycle, deadline and websocket owner |
| h3_app/capabilities.py | Create tasks, engines and their navigation labels |
| h3_app/workflows/ | Pure H3, LTX, Qwen, Music, YuE2, FLUX 3, MOSS-Image, Fibo 2.0, Drama 3 and finishing graph builders with staged input identities |
| h3_app/generation/ | Named requests and typed services; preparation, graph construction, execution and finishing. One module per engine; image_jobs.py is the shared ComfyUI job for FLUX 3, MOSS-Image and Fibo 2.0 |
| h3_app/staging.py, media_tools.py | Input staging, media inspection, controlled subprocesses and post-processing |
| h3_app/media.py, outputs.py, gallery_store.py | Contained discovery, explicit output context and complete managed gallery inventory |
| h3_app/provenance.py | Atomic sidecars, copied-media provenance and escaped metadata rendering. Listeners in `SNAPSHOT_LISTENERS` hear of each new sidecar; the media catalog registers there, so provenance imports neither the catalog nor the gallery |
| h3_app/prompt_writers/ | One prompt writer module per engine (h3, ltx, qwen, flux3, moss_image, song, drama3) over `common.py`'s uploaded-media handling and Gemini/OpenAI-compatible request |
| h3_app/llm/runtime.py | Late-bound runtime and GPU release callbacks provided by Studio. Headless use defaults to environment configuration. Explicit caller arguments take precedence. |
| h3_app/llm/ | Gemini, Gemini Decision (`decisions.py`), Gemma (`gemma.py`), Basalt local, and OpenAI-compatible clients: session/env key resolution, sliding RPM/TPM rate budgets, short-TTL Files API URI caching, and structured generation |
| h3_app/media_review.py, take_review.py, audio/decision_qc.py | Shared Gemini Decision quality-control layer: context-safe bounded background review pool, `.review.json` sidecar scores/tags, two-stage semantic library reranking, comparative take ranking, continuity audits, and multi-take Voice Design/SFX/TTS/BGM auditioning |
| h3_app/workers/ | Isolated uv environments (`env.py`), setup steps with cancellation (`setup.py`), and resident JSON-line worker processes (`resident.py`) |
| prompts/ | Writer system prompts for each engine, read through h3_app/config.py |
| h3_app/song_brief.py, h3_ui/song_controls.py, song_takes.py | Song planning and checks, Song-specific controls and the session take history for Music 3 and YuE2 |
| h3_ui/step_cards.py | The guided step strip H3 uses, and the intro and card headings Song uses too |
| h3_app/serve/ | Unified single-process multi-model PyTorch + Triton serving engine (`h3-serve`, port `8090`): declarative 26-kind registry (`registry.py`), modular FastAPI HTTP/WebSocket gateway (`app.py`, `http_utils.py`, `routes/`), zero-dependency WAV/mel DSP (`audio_io.py`), cgroup-aware host RAM probe (`host_ram.py`), `PinnedBulkLoader` DMA + `mincore` cold-disk prefetcher (`io.py`), CoW `PagedKVPool` + `HybridRecurrentPool` + `<0.5s` pinned-RAM `/sleep` & `/wake_up` (`memory.py`), `TokenGraphs` + `WorkspaceGraphs` CUDA graph capture (`cuda_graphs.py`), `ContinuousBatchScheduler` + `DiffusionCohortScheduler` + `DuplexFrameScheduler` (`sched/`), and all 26 audio/speech/vision/3D-mesh-PBR/translation/duplex model runners (`models/`) |
| h3_app/audio/ | Shared PCM/loudness DSP (`pcm.py`), phonemes, speaker and sound libraries (`speakers.py`, `sounds.py`), and Audio Studio clients (`s2pro.py`, `zonos3_client.py`, TTS, Voice Design, Music, SFX, Transcribe, Align) |
| h3_app/drama3/ | Soundstage cast, script lint, visual styles/slots/effect regions, stills persistence (`visuals.py`), and Drama 3 client/planner/takes/mixing in `serving/` (`native_server.py` -> `h3-serve`). `serving/speech.py` is the line-speaking interface other features use |
| h3_app/remake/ | Viggle Remake's run rules in model.py, source trimming, cut detection and joining in media.py, frame alignment in align.py, window planning in windows.py, saved windows in project.py and the window-by-window run in runner.py; `build_remake_graph` lives with the other H3 graphs |
| h3_app/vidu_s3/ | Single-GPU Vidu S3 integration: GPU/variant policy & layout (`policy.py`), isolated Python 3.14 staged worker (`worker.py`), resident worker client (`client.py`), persistent Avatar projects & handoff inbox (`projects.py`), and Director Recap visual continuity tracker (`recap.py`) |
| h3_app/virtual_hosts/ | Library paths and legacy migration, shared store, style prompts, provider requests, pixel slicing and package publication. The original Podcast modules forward public imports. |
| h3_ui/virtual_hosts/ | Common host routes, renderer and generation dependencies for Podcast and Avatar. The two pages retain their existing asset URLs and separate run registries. |
| h3_ui/podcast/avatar_routes.py | Podcast speaker assignment and episode lip-sync tracks around the shared host routes. |
| h3_ui/page_progress.py | Podcast and Virtual Host progress and results live on the page run. Submitted work uses the existing job admission path. Compact texture preparation stays local. |
| h3_ui/avatar/ | Standalone Avatar Studio page at `/avatar/` (`page.py`, `tab.py`, `page/`), available in both GPU Studio and CPU Workshop |
| h3_app/storyboard/ | Storyboard documents and outdated rules in model.py; shared storage, takes, versions and ffmpeg joining in service.py; hosted story expansion in writer.py and explicit scene separators in text.py |
| h3_app/audio_tools.py, voice_design.py, stable_audio.py, unlimited_svg.py, kandinsky3d.py, imaging/kandinsky_imagesr.py | Clients and weight-layout helpers routing Qwen3-TTS VoiceDesign, Stable Audio 3 Medium, Baidu Unlimited-SVG, Kandinsky3D (Image-to-3D Geometry + PBR Texture), and Kandinsky ImageSR 2.0 Flash to unified `h3-serve`, plus Lip-Sync venv provisioning (`audio-tools-venv`) |
| h3_app/server.py | Configured FastAPI routes and HTTP/WebSocket proxy |
| h3_ui/application.py | Startup and runtime configuration, the ComfyUI and file effects controllers and engines receive, the full H3 `generate`, and the controller and handler singletons. Controllers never import it; tests patch its effects and find a name's owner with `tests/app_targets.py` |
| h3_ui/snapshot_preload.py | Optional snapshot preload hook (`H3_SNAPSHOT_PRELOAD`): loads default H3 Video or Soundstage models before the workspace opens, then waits for restore to start the UI |
| h3_ui/bootstrap.py, contracts.py | UI composition; contracts.py holds the catalog and service records passed to event registration |
| h3_ui/page_fields.py, page_runs.py, page_queue.py, page_state.py, page_routes.py, page_static/common.js | Shared standalone page infrastructure: option schemas, process-local runs and batch queues, per-owner JSON draft/upload state outside served output roots, static route mounting, and browser DOM/transport/control primitives |
| h3_ui/h3/page.py, h3_ui/h3/page/ | The MiniMax H3 standalone page at `/h3/` and its JSON API; Remake, Storyboard, Image and Media follow its saved settings |
| h3_ui/ltx/page.py, h3_ui/ltx/page/ | The LTX 2.5 standalone page at `/ltx/` and its JSON API |
| h3_ui/image/page.py, h3_ui/image/page/ | The Image standalone page at `/image/` and its JSON API across MiniMax H3, Qwen Image 2.1, FLUX 3, MOSS-Image, Fibo 2.0 and GPT Image |
| h3_ui/song/page.py, h3_ui/song/page/ | The Song standalone page at `/song/` and its JSON API for Music 3 and YuE2 |
| h3_ui/audio/, h3_ui/system/ | The standalone Audio Studio at `/audio/` (boot, drafts, uploads, library/run routes, and `page/*.js` modules) and the System & Project Transfer page at `/system/` |
| h3_ui/media/ | The Media library at `/media/`: route mounting in `page.py`, asset/project state in `state.py`, enhancement/finishing routes in `enhance_routes.py`, inspector fields in `metadata.py`, A/B comparison in `page/compare.js`, and layer editing in `page/layers.js` |
| h3_ui/image_workspace.py | Common Image view, model option placement and explicit preference components |
| h3_ui/image_bindings.py | Common Image mode, reference actions, readiness, queue bindings and prompt review |
| h3_ui/image_controller.py | Image draft validation and named option adapters to existing model handlers; H3 requests reuse current settings without capturing Video media |
| h3_ui/soundstage/ | Soundstage's handlers and API. handlers.py builds `SoundstageHandlers` from explicit `SoundstageServices`; its generation, writer, voices and sounds methods live in one module each. tab.py frames the page and bindings.py keeps the API-only endpoints on hidden components; controls.py holds the slot contracts |
| h3_ui/engines/remake.py | The Remake task: what its page calls, and the hidden Gradio bridge for the API, the MiniMax H3 settings it follows, and Media and Image hand-offs |
| h3_ui/remake_page.py, h3_ui/remake_static/ | The Remake page in its frame and its JSON API, outside Gradio like Storyboard's |
| h3_ui/soundstage/page.py, page_*.py, page/ | The Soundstage page at `/soundstage/` and its JSON API: Script (page_script), Cast & sounds (page_cast), the voice library (page_library), the illustrated video (page_video), and the mix, takes, Auto and speech runs (page.py) |
| h3_ui/storyboard/ | The Storyboard page (`page/`, plain HTML, CSS and JS) and its JSON API (`page.py`, `payload.py`), outside Gradio; the tab that frames it, the scripted API and the H3 settings capture (`tab.py`); actions in `handlers.py`, whose take runner calls H3 generation with a `StoryboardGraph` that adds the continuation and latent-saving nodes |
| h3_app/dubbing/ | Dubbing sessions, line helpers, Gemini transcription, unified `h3-serve` clients (Qwen3-ASR, Qwen3-ForcedAligner, Cohere Transcribe 2.0, Nemotron 3 Diarization, WeSpeaker, Hy-MT2, Inworld Voice Isolator v1.5, SR-CorrNet, MOSS-Transcribe-Diarize, Nemotron 3.5 Transcribe 30B-A4B NVFP4), the lightweight DSP tools worker (`audio-separator`, `OmniVAD`), the Drama 3 dub/mix pipeline, and modular lip-sync planning, takes, splicing and rendering (`lip_sync_plan.py`, `lip_sync_takes.py`, `lip_sync_splice.py`, `lip_sync.py`) |
| h3_app/video_download.py | yt-dlp downloads into Media and the private per-site cookie store |
| h3_ui/dubbing/ | The Dubbing page (`page.py`, `page_payloads.py`, `page_lipsync.py`, `page_runs.py` and ES modules in `page/`, served at `/dubbing/` and shown in the tab by `tab.py`, which also keeps the `dub_analyze_source` and `dub_generate` API endpoints) and Media's Download from a URL panel; handlers.py builds `DubbingHandlers` from explicit `DubbingServices` |
| h3_ui/engines/ | Create engines that own their view, bindings and handlers (FLUX 3, MOSS-Image, Fibo 2.0). Each registers an `EngineFeature` in `FEATURES` and receives `EngineDeps` explicitly; controls.py holds the shared Generate/Interrupt/progress, prompt-writer, resolution-preset and saved-settings helpers |
| h3_ui/h3/ | The H3 composer: view.py, services.py and sections/ (one dataclass per visible section); layout.py computes resolution, result-format and frame control updates; handlers.py holds `H3Handlers` (batched generation, the default-settings API, settings summaries and result lookup) |
| h3_ui/events/ | H3 and workspace-wide event registration (generation, prompt, resolution, input upscale, gallery, system, layout) |
| h3_ui/job_bindings.py, job_admission.py, jobs_view.py | Gradio request injection, acceptance before queueing, shared GPU binding, and owner-scoped job presentation |
| h3_app/reference_bindings.py, h3_ui/prompt_preview.py, prompt_review.py | Stable reference translation and guarded accept/keep/undo prompt previews |
| h3_ui/media_actions.py | Selection- and file-specific deletion confirmation |
| h3_ui/settings_controller.py, settings_presentation.py | Serialized settings actions and resolved-plan rendering |
| h3_ui/persistence.py | Explicit browser preference allowlist, migration and single-response restoration |
| gradio_app.py | Workspace launcher |
| tests/__main__.py, test_service_contracts.py | Consolidated validation and standalone provisioning checks |
| tests/test_application_adapters.py, test_workflow_contracts.py, test_server_proxy.py | Focused application, workflow and proxy behavior |
| tests/workflow_cases.py, test_workflow_fixtures.py | Shared fixed inputs and 15 unchanged baseline graph fixtures, independent of Gradio |

The large H3 workflow and acceleration modules encode runtime-sensitive ComfyUI node ordering and optimization behavior. Change their numerical paths only with GPU evidence; the graph fixtures are the CPU regression boundary.

## Ownership and cancellation

Application GPU actions register through bind_gpu_action, including manual TensorRT compilation. Standalone compilation, local prompt enhancement and unloading acquire the same application lease; maintenance inside a generation reuses its existing ownership. Managed generation also acquires a process-local lease and records its browser session, tab family and Comfy prompt ID. Settings updates use their own short queue.

Stop first requests cancellation for the current session and tab, then cancels its Gradio events. Pending Comfy prompts are deleted by ID. A backend-wide interrupt is issued only after checking that the running prompt belongs to that session/tab. Submission and cancellation share a registry lock.

ComfyUI's interrupt endpoint remains global. External clients using ComfyUI directly are outside the application scheduler; the running-ID check narrows that boundary but cannot make a remote global endpoint atomic with externally submitted jobs. Multiple application processes also require a shared coordinator before they can share one GPU lease.

ExecutionRunner owns submission identity, save-prefix scope, websocket cleanup, progress fallback and final history. Its HTTP calls and websocket receives use the same monotonic deadline; a disconnected socket does not restart the time budget. H3, LTX, Music and gallery jobs all use this lifecycle. The string-compatible prompt handle retains the submission for legacy callers.

FFmpeg subprocesses check cancellation and a deadline, drain bounded diagnostics, terminate and reap on interruption, and remove partial output. Interpolation and concatenation publish their final media name only after success. Cancellation during optional finishing leaves the completed source available.

Every submission receives a unique save prefix. Fallback output discovery requires that submission token and a contained path; an unowned timestamp-only scan returns no output.

## Result provenance

H3, LTX and Music write versioned JSON sidecars next to generated media. Records contain effective execution facts and actual seeds; H3 also records preset differences and automatic adjustments. They omit prompts, media inputs and credentials. Selected image-frame copies, gallery imports, interpolation and concatenation retain their records, and gallery deletion removes the corresponding sidecar. Gallery inventory remains complete for deletion and lookup even when the display limit shows only recent results.

H3 metadata is attached before Gradio copies media into its cache. Gallery metadata uses the managed source path. Cached LTX/Music output metadata is recovered only from a unique exact managed basename containing the submission UUID. Older or ambiguous outputs report settings unavailable.

## Compatibility and deployment

gradio_app is a launcher only. Prompt, model and media controllers receive explicit service records; the workspace is the only UI. Application exports are runtime wiring and public API adapters. Tests import pure policies, catalogs and workflow helpers from their owning modules, and `tests/test_import_boundaries.py` enforces that `h3_app` never imports `h3_ui` and features never import private (`_`-prefixed) helpers across package boundaries. New domain code imports h3_app modules and receives runtime configuration and named services explicitly. H3Request groups conditioning, sampling, output and finishing inputs. Resolved settings remain the policy authority; capability and model checks take place during preparation.

Graph builders accept staged paths and explicit output naming tokens. Importing them or generation, media and model services does not construct Gradio components, contact a backend or download models. Graph fixture normalization changes only volatile save-prefix timestamp/UUID suffixes.

Local and Modal setup consume h3_sources.py. Modal copies that small build dependency into its image and mounts h3_app and h3_ui at runtime, so ordinary application changes do not invalidate expensive image builds.

### Isolated worker environments

Workers, Drama 3 and Nemotron use `ensure_venv` in `h3_app/workers/env.py`. A matching fingerprint and an interpreter file allow immediate reuse, including on read-only images. Setup takes a per-environment file lock on Linux and Windows and checks again after waiting. The lock file can stay on disk after setup. Closing the handle releases the lock.

If setup fails, check the step and log path in the progress output, then retry. A missing or corrupt marker triggers setup again. Ordinary updates keep the interpreter and reinstall the pinned packages. Nemotron requests a clean rebuild. The marker is published atomically after all steps succeed. To rerun setup after manually changing packages, remove the worker's ready marker while the worker is stopped.

## Validation

Pure policy and ownership tests require only Python:

```bash
python -m unittest tests.test_settings
```

UI and integration tests use the lightweight test dependencies:

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-test.txt
.venv/Scripts/python.exe -m tests
.venv/Scripts/python.exe -m tests --browser
```

The consolidated command runs discovery, standalone provisioning checks and baseline workflow contracts, with offline Hugging Face mode. The gradio_app.py --selftest entry point delegates to that same CPU suite. CPU PyTorch numerical tests run only when PyTorch is installed; pinned upstream contract tests run only when their .cache/upstream-upgrade sources exist. Neither gate fetches dependencies. Cached upstream files must match the current pins in h3_requirements.py and h3_sources.py; refresh them after upgrades or select a matching directory with H3_UPSTREAM_SOURCE_DIR. The --browser option adds queue transport, settings, voice-reference, first-frame resolution, image-library, workspace, media-performance, media-deletion and UI request-budget acceptance. `python -m tests.browser_ui_requests --report` prints the round trips each common action costs.

On Linux use .venv/bin/python. Browser checks use installed Chrome on Windows, or Playwright Chromium elsewhere; H3_BROWSER_EXECUTABLE can select a Chromium executable. Fixtures mock backend health and never load models. Workspace job checks use a synthetic generation callback and test-only queue controls; they do not measure inference.

Browser checks cover preset application, overrides/reset, mode memory, reload, session isolation, conditional controls and horizontal overflow at a narrow viewport. Screenshots are written to .cache/ui-review.

A real supported GPU and provisioned ComfyUI installation are still needed for inference smoke tests and performance/quality comparisons.

## Keeping the structure small

An H3 setting that reaches the graph is one `H3GraphOptions` field in
`h3_app/workflows/h3.py` and one line in `construct_graph.graph_options`; both
builders accept it by name and `tests/test_h3_graph_options.py` checks the
wiring. Its control is one field in its `h3_ui/h3/sections/` dataclass; `H3View`
collects section fields by name.

A new Create engine is one module in `h3_ui/engines/` plus its entry in
`FEATURES`, its `h3_app/capabilities.py` navigation entry, its layout tab and
its saved-settings allowlist; `tests/test_engine_features.py` checks they agree.
Its handlers take `EngineDeps` rather than module-level state. Features import
each other's public names only; `tests/test_import_boundaries.py` rejects a
private name taken from another feature.

Keep one response per user action. A settings edit that changes dimensions
or another policy input uses `SettingsController.bind_refresh` instead of a
`.then(refresh)` chain, and presentation the settings transition already owns
gets no second listener. Labelling that needs only static catalogs runs as a
browser-side `js` callback.

Add behavior checks beside the owning feature, not to a launcher self-test, and
do not export a domain helper through `application.py` only to reach it from
tests. Event registration imports feature binding functions directly; pass only
runtime callbacks through `BootstrapServices`. Preserve behavioral regressions
even when their names mention an older feature: preference migrations, retired
model selections, legacy media and positional API calls still have consumers.
Git history holds earlier audits and plans; keep `docs/` describing the current
repository.
