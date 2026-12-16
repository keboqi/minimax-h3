# Soundstage workshop refactor and optimization plan

## Decision

Keep one editor and one production engine. Separate **what the author intends**, **which performance is playing**, and **what a renderer can reproduce**. Start by making project reads predictable. In parallel, give long exports a disk-backed destination. Keep the existing project format, audio engine, job system, and renderers during migration.

The most useful acceptance test is a producer correcting one sentence after illustration. The old cut should still play. The editor should identify which takes, timings, shots, and overlays need attention. After regeneration, the producer should be able to verify the new cut without paying to redraw unaffected art.

## What the code does today

Paths below are relative to the repository root. The references identify entry points at review time.

| Area | Existing behavior worth keeping | Pressure point |
|---|---|---|
| Script and cast | `h3_ui/soundstage/page.py:1158` reuses prepared or compatible scripts, matches voices, prepares missing cast and sounds, speaks, then optionally illustrates. | The nested Auto function owns policy, orchestration, cancellation and user messages. A wording change and a structural edit need different recovery paths. |
| Speech, SFX and music | `h3_app/drama3/serving/takes.py:36` and `incremental.py:21` support take reuse. `h3_app/soundstage/music_state.py` separates desired and applied music. `page_music.py:73–117` prefers a lossless speech master and replaces a temporary mix before publishing. | Music work runs under a project lock in `publish_mix`. Speech is published before script drift is checked and illustrations are carried over (`page.py:1101–1112`). A valid performance can coexist with newer text or visuals needing review. Preserve that distinction explicitly. |
| Timing and art | `h3_app/soundstage/visual_timing.py:110–278` anchors, adapts and binds shots, including after-speech gaps and split utterances. `visuals.py` uses 24 fps. | Cue index and offset work for wording corrections. Insertions or speaker changes can require review. Blindly moving all anchors by line number would corrupt edits. |
| Project loading | `page.py:362–372` shares a mix snapshot and timeline with `page_video.py:600–703`. Lightweight video patches already exist at line 706. | `project_visuals.py:36–101` can reread the project, write a bound plan, rebind stills, and update canonical JSON during payload assembly. Data from different reads can meet in one response. A cache here could accidentally suppress repair. |
| Effects and motion | `effects_pass.py:63–148` batches depth enrichment, uses directory snapshots and merges manual masks. `page_video.py:329–458` supports motion without stills. | Full payloads build region, depth, normal, stack, shot and export state together. Mixed plans without a stills record project only motion rows. Missing imagery needs an explicit editorial status even when playback continues. |
| Preview and delivery | `page/mix.js:363–405` flushes edits and clones inputs. `page/browser_export.js:685–801` advances audio and video together and limits encoder queues. `effects_export.py:158–339` uses bounded server capture with static holds and video ranges. | Browser output retains decoded audio and an in-memory MP4. Puppet and track load errors can be swallowed. Server capture and browser export have different clocks and capabilities. A successful file alone does not establish parity. |
| Persistence and handoff | `workspace_store.py:358` has short transactional edits. `page/saves.js` serializes a client's changes. `h3_ui/page_queue.py:127,266` implements recovery and explicit resume. `h3_app/project_transfer/soundstage.py:104,346` handles planned and spoken projects. | A client save counter cannot identify a competing writer. Files and SQLite have separate publication boundaries. Queue recovery needs to know which completed outputs remain reusable. |

## Evidence and priorities

**Measured locally.** Called the real `effects_pass.inventory` in an empty temporary output directory with synthetic drawn rows, unique image names, empty stacks and no artifact files. Each shot lasts ten seconds. Each cue lasts two seconds, with one speaker saying “Hello”. Median of five calls after one warm-up per case, measured with `perf_counter`.

| Shots | No speech | Five cues per shot | Difference |
|---:|---:|---:|---:|
| 40 | 7.40 ms | 7.41 ms | 0.01 ms |
| 200 | 20.17 ms | 28.81 ms | 8.64 ms |
| 600 | 52.31 ms | 129.87 ms | 77.56 ms |

The planner cap is 200 (`visual_plan.py:377`). The 600-shot case is a stress probe only. The difference includes matching, text processing and creation of output objects. It excludes actual mask/depth reads, remote filesystem latency, HTTP and browser work. Optimize repeated requests first. There is no evidence here to justify increasing thread counts or replacing the planner.

**Calculated exposure.** At 48 kHz, two float32 channels require 384,000 bytes per second. Thirty minutes occupy about 691 MB. At a chosen 20 Mb/s video target, another 4.5 GB of encoded video is possible before AAC, muxing, browser and GPU overhead. Actual bitrate varies. These are sizing estimates, not measured peak memory. The existing size warning in `page/export_settings.js:93` and bounded frame queues do not bound output storage.

**Unmeasured.** Real Workshop volume latency, GPU occupancy, generation cost, browser peak memory, preview frame drops and parity across delivery paths need representative projects. Treat the targets below as proposed release gates.

## Implementation sequence

### 1. Establish a baseline and isolate reads

1. Add timing spans and counters around project fetch, result metadata, cue binding, plan compilation, inventory, enrichment, serialization and client first playable frame. Record counts, bytes, cache outcomes and elapsed time without script text, prompts, audio or credentials. Distinguish cold and warm opens, local and mounted storage.
2. Extract a pure binding function from `_planning_mix`. Pass a single project snapshot, selected result metadata, saved plan and parsed cues. Return the anchored plan, bound plan, timing status and proposed repairs. Keep existing Basic/Advanced parsing, old-mix dialogue selection, and strict/non-strict error behavior.
3. Move file writes to explicit plan save, import, Speak/Remix completion and repair commands. Build an in-memory projection for legacy projects missing sidecars. Offer repair on an explicit edit or recovery operation. Make render jobs resolve the same projection before reading files. Audit effect and HyperFrame route callers before removing implicit repair.
4. Compare old and new outputs on temporary copies. Test repeated opens with filesystem writes and database updates instrumented. Inject a project edit between the previous two reads. Check that a response always describes one coherent cut.

**Gate** — Zero plan, stills or project mutations on repeated project reads. Identical cue boundaries, shot IDs, manual choices and playable assets on fixtures. A blank script with an older mix remains editable. Keep the old reader behind a switch through parity testing.

### 2. Make publication safe across edits and machines

Add three small, typed views in `h3_app/soundstage` over the existing payload. Preserve unknown fields and legacy slot names on write.

| View | Contents | Authority |
|---|---|---|
| Project draft | Script and cue identities, cast references, desired sound and music settings, shot anchors, subject definitions, manual overrides | Saved project |
| Performance | Source revision, take references, timed words and SFX, applied music, master and mix identity, duration | Published result and its metadata |
| Render specification | Performance ID, bound shots, actual asset revisions, overlay windows, subtitle and avatar settings, effects, orientation, renderer version and chosen output settings | Rebuildable projection, frozen for each export |

Add a monotonic server revision for optimistic editing and separate dependency fingerprints for expensive jobs. Avoid invalidating a voice generation because someone changed caption opacity. Inventory all writers including bulk import, rename, script routes and the Workshop CLI. Keep `BEGIN IMMEDIATE` edits short. For stale client patches, merge disjoint fields only when their base values are known. Return a conflict with changed fields otherwise. Preserve pending edits in `saves.js`.

Stage new output under immutable names, validate it, then compare relevant inputs and publish a pointer in a short transaction. Never overwrite the previous good file before commit. If inputs changed, retain the output as an explicitly older candidate. On cancellation or crash, reclaim unreferenced staging files after a grace period. Use the existing project lock for local coordination. Test two processes against the same workspace.

**Gate** — Race a script correction with Speak, a volume edit with Remix, a manual mask fix with analysis, and a project rename with a pending save. No stale completion silently replaces newer intent. Killing publication before or after commit leaves a readable cut.

### 3. Recompute only what changed

Use one dependency table for Auto, manual actions, batch resume and the editor's “what will change” summary. Start with a pure function returning required work and reasons. Reuse existing take keys, effect manifests, scene revisions and job admission. Do not introduce another scheduler.

| Edit | Recompute or verify | Preserve |
|---|---|---|
| Music level or ducking | Soundtrack, mix identity and deliveries using it | Speech, SFX sources, shot timing and artwork |
| SFX gain or placement | Mix, sound-reactive layers and any changed duration or gaps | Unchanged voice takes and source images |
| One corrected line | Affected take or chunk, alignment, mix, downstream timing, captions, lip sync, affected clip windows and motion | Other eligible takes, anchors and drawings |
| Insert or reorder narration | Match stable cue IDs, surface ambiguous or deleted anchors for review | Unambiguous shots, manual art and prior playable cut |
| Replace one still | That image's masks, depth, normals, grounding, focal targets and dependent transitions | Audio, unrelated shots and original manual edits for review |
| Attach B-roll or edit a HyperFrame | Slot bounds, bundle revision, composition and export | Unrelated analysis and audio |
| Subtitle style, avatar or delivery resolution | Layout, relevant puppet tracks and render identity | Source performances and art |

Introduce stable cue IDs additively for editor operations that know the edit. For pasted scripts, use ordered speaker/text matches with unique surrounding context. Keep the current alignment logic for wording corrections. Require review for ambiguous repeated dialogue. Keep fractional anchors and the existing 24 fps binding grid initially. Sample that same cut at the requested output rate.

Persist completed stage fingerprints and artifact references alongside existing recovery data. On resume, verify files and reconcile outstanding provider job IDs before retrying paid generation. Resume explicitly. Keep manual overrides pinned and show which are incompatible with new inputs.

**Gate** — A music-only change invokes no speech or image providers. A one-shot replacement analyzes only its dependencies. Interrupted batches reuse verified outputs, with no automatic duplicate submission for an unknown provider outcome.

### 4. Reduce editor work on the critical path

* Split the full response into a small project and playback summary, a bound timeline, and optional per-shot inspector details. Keep an adapter for current clients. Playback still needs active effects and media references. Defer grounding reports, authoring proposals and other inspector-only data.
* Share one directory snapshot per request across inventory, missing counts and stills. Cache immutable analysis by image content, model and analysis version, labels and manual mask revision. Keep timing, SFX and shot-specific overrides outside that cache. Invalidate on import and same-name replacement. Avoid hashing every file during open.
* Extend the existing patch path. Poll job status independently and refresh only changed sections on completion. Coalesce identical in-flight reads. Bound shared I/O concurrency after measuring concurrent opens on mounted storage.
* If cue matching remains significant, replace the per-row speech scan with a sorted interval sweep. Preserve overlapping speakers, half-open boundaries and original ordering. Compare against the current implementation with randomized overlaps.

**Gate** — On a populated 200-shot fixture, aim for a 30% reduction in warm p95 time to first playable frame with no regression above 5% on small projects. Subtitle-only saves perform zero inventory rebuilds. Record cold results separately. Use at least 30 runs per configuration and report variance.

### 5. Bound export memory and verify delivery

This work can start after baseline capture, independently of the project migration.

1. Add preflight to both Download and Save to Media. Resolve enabled effects, ready clips, missing required assets, optional placeholders, fonts, avatar rigs, tracks, subtitle layout, output codec and estimated memory. Surface silent avatar fallbacks. Keep optional empty slots hidden. Make reduced-motion and interactive camera choices explicit in the frozen export settings.
2. Extract the destination from `renderMP4`. Keep Blob downloads for small outputs. For supported browsers, acquire a writable file during the user's click before asynchronous preparation. The bundled `mp4-muxer.js` exposes file and stream targets. Use a seekable, non-in-memory mux mode and verify player compatibility, write backpressure, finalization, cancellation and partial-file cleanup. Offer Save to Media when supported features match.
3. Measure remaining decoded PCM cost. For long jobs, prototype windowed decode from a seekable source with continuous sample timestamps, or use server rendering. Preserve audio-driven frame timestamps, encoder queue limits, static holds and cleanup. Test AAC priming, final partial packets and clip boundaries.
4. Compare preview, browser export and server output at the same timestamps. Share active-shot selection, timeline semantics and layout inputs where practical. Keep platform-specific rendering adapters. Check captions, avatar mouth poses, transparency, B-roll crop and loop, depth transitions and SFX hits. Verify output freshness changes when referenced bytes change under the same filename.

**Gate** — Complete a 30-minute 1080p export on a named reference machine. Demonstrate that buffered encoded output stays bounded as duration increases. Record PCM separately. Verify decoded sync within one output frame after accounting for encoder delay, including the final minute. At 24/30/60 fps, compare against the same bound cut. A missing required asset must be reported before a production delivery.

## Workflow design

Extend the existing story, doc, explainer and podcast profiles in `h3_app/soundstage/hyperframes.py:35–77`. Keep profile defaults editable. Production checks apply across profiles.

| Workflow | First-class editor task | Representative acceptance fixture |
|---|---|---|
| Storytelling | Audition takes and preserve performance, room, character continuity and sound cues | Two speakers overlap under a looping bed. Regenerate one line while keeping the other performance and manual camera move. |
| Documentary | Track source, timecode, attribution and whether footage is illustrative. Mark required inserts separately from optional placeholders. | Replace a temporary clip with archive footage and preserve its narration window, crop and lower third through transfer. |
| Education | Bind a chart step or annotation to a phrase and preview readability with captions | Correct one term in a motion-only lesson. Rebind the reveal, keep the chart data and check landscape and portrait safe areas. |
| Production | Freeze a cut, review missing or stale assets, approve delivery settings and resume batches | Transfer CPU → GPU → CPU, including avatars, takes, music, masks, normals, depth, clips and HyperFrames. Interrupt and resume, then compare the delivered cut. |

Expose these tasks through the existing editor. A persistent status should distinguish draft changes, playing performance, assets needing review and export readiness. Let users inspect the affected shots before regeneration. Keep audio-only projects usable without visual setup.

## Rollout and verification

| Change set | Scope | Existing tests to extend |
|---|---|---|
| A | Fixtures, counters and read-only binding comparison | `test_soundstage_visual_timing.py`, `test_soundstage_page_video.py` |
| B | Explicit repair, revision checks and staged publish | `test_soundstage_refactor.py`, `test_soundstage_page.py`, `soundstage_saves.test.mjs` |
| C | Dependency decisions, cue review and recovery | `test_soundstage_batch_api.py`, `test_soundstage_sound_design.py`, `test_project_transfer.py` |
| D | Progressive payloads and bounded inventory | `test_soundstage_effect_depth.py`, `test_soundstage_effect_normal.py`, `soundstage_video.test.mjs` |
| E | Export preflight, file target and parity, beginning after A | `soundstage_export.test.mjs`, `browser_soundstage_export.py`, `browser_soundstage_effects.py` |

Roll out behind independent read, publication and export switches. Read old projects without destructive conversion. Verify round trips with both planned and spoken projects and a missing optional asset. Keep legacy-readable fields until every supported Workshop, Studio and transfer client can read the new metadata. Update `docs/features/soundstage.md`, queue recovery comments and Workshop validation together.

**First merge** — Add a planned project, a spoken project with a newer draft, and a motion-only fixture. Extract pure timing resolution and compare it to the existing path without changing production behavior. Capture the first mounted-volume baseline. This makes the next change reviewable and gives the export work reproducible inputs.
