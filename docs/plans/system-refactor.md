# Prism Studio system refactor

Start by restoring the existing import rules. Then use Virtual Hosts to separate shared application behavior from page wiring. Keep the current single-process Studio, CPU Workshop, Modal entry points and public APIs working at every merge.

## Implementation status

The LLM callbacks, public feature operations, shared page progress, Virtual Hosts package and shared host service factory are in place. The factory serves Podcast and Avatar. Image already uses engine handlers and has different draft and prompt dependencies, so it retains its existing wiring. The plan below records the original sequencing and acceptance criteria. Real GPU and deployed Modal checks remain separate from local tests.

## Evidence and scope

Review baseline at `d0c12934`. The [architecture map](../architecture.md) describes the existing modules. The findings below describe the pre-refactor checkout. The [earlier Audio and Media plan](codebase-refactor.md) remains useful for local cleanup, but several of its extractions already exist, including Audio run routes and Media comparison, layers and metadata.

- `python -m unittest tests.test_import_boundaries` ran three checks. Shared page infrastructure passed. Both dependency checks failed. Four distinct dependencies account for the failures, with the LLM runtime lookup flagged by both checks.
- In the last 60 commits, counting file appearances in `git log -60 --format= --name-only`, `h3_app/podcast/avatar_creator.py` appeared 25 times, `h3_ui/podcast/page/app.js` 18 times, and both `h3_ui/podcast/avatar_routes.py` and `h3_ui/avatar/page/virtual_hosts.js` 11 times. This identifies a frequent change path. It does not measure defect rates.
- Avatar mounts Podcast's route installer and serves its renderer. Both pages maintain progress maps, prune them, attach results and wrap job execution. Project transfer separately reconstructs the host library paths. A host change can therefore touch two pages, generation, storage and transfer.

## Target ownership

| Decision | Owner | Boundary to preserve |
|---|---|---|
| Which services are available | Launchers supply configuration. `h3_ui/application.py` assembles services and `bootstrap.py` mounts pages | Application code can run without importing the UI. CPU startup stays free of GPU initialization. |
| What the user requested | Gradio and FastAPI adapters translate external fields into named application requests | Keep positional ordering in `h3_app/contracts.py`, route URLs, response keys and saved preferences. |
| How a feature runs | Feature services in `h3_app` orchestrate generation, workers and storage through explicit dependencies | Reuse existing engine request types, graph builders and worker managers. Keep browser presentation in `h3_ui`. |
| Who may run, stop or retry work | `JobCoordinator` owns job admission and cancellation. GPU runtime manages resource release. Page runs expose temporary progress. Batch queues reconcile checkpoints against job history. | Keep owner, family, page run ID, job ID and Comfy prompt ID distinct. Never replay an uncertain submission automatically. |
| Which data survives restart | Workspace store owns technical history. Feature stores own project files. Transfer reads and writes through feature APIs. | Keep existing SQLite, file and archive formats, legacy reads and workspace overrides. |

## Delivery order

### 1. Restore dependency checks

**PR 1 — LLM runtime and GPU release.** In `h3_app/llm/client.py`, remove the fallback import of `h3_ui.application._runtime_config`. Trace callers that omit runtime first. Pass the active runtime through service construction, including overrides used by Workshop and tests. Preserve explicit runtime precedence and the environment fallback for standalone callers. Resolve at use time where the override can change after startup.

In `h3_app/llm/basalt.py`, wire the existing `free_gpu` callback from the composition layer for local runs. Keep the remote early return and existing `make_vram_room` eviction behavior. Test explicit, overridden and headless settings, local release, remote bypass and the case with no Comfy service. A missing callback in a configured local Studio must not silently disable release.

**PR 2 — Public feature operations.** Expose translation input normalization from `h3_app/audio/translate.py` for `h3_ui/audio/run_routes.py`. Give the host service a public draft preview resolver that validates the ID and selects the preview or base file. Keep HTTP handling in `h3_ui/podcast/avatar_routes.py`. Cover line versus text precedence, invalid IDs, missing files and fallback images.

Run `test_llm_basalt.py` and `test_application_adapters.py` for PR 1, then relevant cases in `test_unified_audio.py` and `test_podcast_avatars.py` for PR 2. Run the import checks after each. PR 1 should leave only the two route violations. All three checks must pass after PR 2 without exclusions.

### 2. Consolidate page progress without changing scheduling

First capture the existing Podcast and Avatar polling responses with deterministic fake work. Include a second owner, simultaneous requests for the same kind and project, admission failure, cancellation, completion and expiration. Record whether absent fields are omitted or null.

Extract the repeated progress and result handling from `h3_ui/podcast/page.py` and `h3_ui/avatar/page.py` alongside `page_runs.py`. Attach optional typed state to the run so it expires with the run. Preserve Podcast's active scene details and Avatar's compact-library operation, which starts directly through `Runs.start`. Keep each page's registry, busy rules and serialization adapter separate.

Migrate one page per PR. Keep the submitted path through `page_routes.run_job → JOBS.accept → execute_accepted`. Verify one admission per submitted job, zero for compact preparation, no cross-owner polling and unchanged stop behavior. Keep `Runs.start` responsible for thread context and completion. Remove duplicate owner context wrappers only after checking owner propagation inside the worker.

Run focused Podcast and Avatar cases plus `test_job_admission.py`. If queue integration changes, run `test_page_queue_recovery.py` and verify confirmed outputs recover, ambiguous submissions stay blocked and stopped queues stay stopped. Leave durable queue logic untouched for a progress-only change.

### 3. Give Virtual Hosts one application owner

1. **Storage and transfer.** Introduce a public `h3_app/virtual_hosts` interface backed initially by the current store. Share a side-effect-free path resolver between the store and `project_transfer/catalog.py`. Keep discovery separate from `for_runtime`, which can copy legacy data. Test `H3_WORKSPACE_DIR`, default output paths, legacy `podcast_projects/_avatars`, repeated migration and Workshop export/import of editable sources.
2. **Creation pipeline.** Separate style and prompt resolution, provider requests, pixel processing and package publication from `podcast/avatar_creator.py` in individual moves. Start with pure prompt functions. Keep the existing slicer algorithm intact and compare decoded layers, dimensions and package metadata on fixed inputs. Verify failed quality checks retain the previous usable bundle. Keep hosted image generation available on CPU.
3. **Web integration.** Move the shared route installer and renderer into `h3_ui/virtual_hosts`. Mount both existing prefixes and serve the same asset URLs. Leave speaker assignment in Podcast and Vidu project logic in Avatar. Verify create on one page, preview and regenerate on the other, then transfer and reopen the host.

Keep old Python imports as forwarding modules during migration. Remove internal forwarding only after checking tests, launchers, worker packaging and consumers. Run `test_podcast_avatars.py`, `test_project_transfer.py`, `test_project_transfer_hardening.py` and the renderer test as relevant. Exit when both pages and transfer use the shared host API with no dependency on Podcast page internals.

### 4. Narrow startup wiring where reuse is proven

Trace one image operation from `application._generation_services` through page services to the engine. Compare the dependencies used by Image and Virtual Hosts. Extract a typed factory for the shared subset only. Keep late-bound effects that tests replace through `tests/app_targets.py`. Confirm runtime overrides reach both consumers in the same process.

Use the same approach for another engine only if it removes duplicated wiring. Keep provisioning pins, model manifest locking, GPU lease scope, worker protocols and numerical graph paths unchanged. Verify `test_application_adapters.py`, `test_workflow_fixtures.py`, `test_workshop.py` and `test_modal_lifecycle.py` when those paths change. Smoke-test local Studio and CPU Workshop before switching startup defaults. Require a real GPU smoke run for changes to VRAM release ordering.

## Merge and rollback

Land one reversible behavior-preserving change at a time. Add characterization tests before moving code. Update the architecture map with each ownership change. Roll back by reverting the affected adapter or factory while the original entry points remain available. Never run old and new generation paths in parallel to compare results.

After phase 3, repeat the change-history review before expanding phase 4. Stop if the remaining work only relocates code. A distributed scheduler, storage migration, frontend rewrite or GPU algorithm change needs a separate proposal with its own workload evidence and recovery plan.
