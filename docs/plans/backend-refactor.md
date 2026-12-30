# Backend review and refactor plan

## Implementation status

All four phases are implemented. The existing job coordinator owns the GPU lease. Targeted maintenance uses a nonblocking acquisition and skips job-family eviction hooks.

| Phase | Implementation |
| --- | --- |
| 1. Manual actions | [Action service](../../h3_app/backend_actions.py) returns busy, partial and ownership results. [h3-serve](../../h3_app/serve/routes/lifecycle.py) accepts an authenticated drain request only from its launching manager. The [supervisor](../../h3_app/serve/memory.py) rejects new leases during shutdown and automatically reopens admission after 30 seconds if the process survives. Tela Free never escalates to Stop. |
| 2. ComfyUI | [Verified release](../../h3_app/comfy.py) shares cancellation, deadlines and allocator validation between Studio and standalone Tela. An enabled but unreachable ComfyUI blocks exclusive handoff. |
| 3. Reclaim | [GPU runtime](../../h3_app/gpu_runtime.py) measures capacity between stages. Basalt, Vidu, h3-serve, dubbing and lip sync enforce the result. Worker slots expose nonblocking state. Model-specific h3-serve clients retain their family hooks and no longer register as separate workers. |
| 4. Status and routing | [System](../../h3_ui/system/page.py) consumes structured snapshots with a legacy text fallback. [Tela installation](../../h3_app/tela_install.py) and [routing rules](../../h3_app/tela_routing.py) are separate modules. Existing imports continue through [tela_sidecar](../../h3_app/tela_sidecar.py). |

Deploy the h3-serve client and daemon together. A daemon without the new drain endpoint cannot acknowledge a safe manual Stop. Remote and externally managed endpoints remain outside local process control. The standalone Tela binary still controls its own admission. Studio serializes its own actions and checks the sidecar's reported job count before release or stop.

## Original findings before implementation

| Priority | Evidence | Consequence |
| --- | --- | --- |
| High | [System actions](../../h3_ui/system/page.py) call Tela directly. [ManagedTelaServer.free_vram](../../h3_app/tela_sidecar.py) falls through to stop on an unsuccessful POST or request error, even when health reports jobs in progress. [h3-serve Stop](../../h3_ui/system/page.py) also calls the manager directly. | A maintenance click can terminate active work. A timeout alone cannot establish that a process is idle. |
| High | [Tela's handoff](../../h3_app/tela_sidecar.py) returns on a non-OK probe or request exception and defaults a missing allocation to zero. Its standalone poll and the [UI poll](../../h3_ui/application.py) both accept an empty GPU list via `all([])`. | Tela can start loading weights without evidence that ComfyUI released the GPU. A disabled service, a failed probe and a cleared allocator need distinct outcomes. |
| High | [make_vram_room](../../h3_app/gpu_runtime.py) returns true after releasing servers without a final measurement. Worker stop exceptions disappear. [Basalt](../../h3_app/llm/basalt.py) and [Vidu](../../h3_app/vidu_s3/client.py) ignore the return value. The [probe](../../h3_app/gpu_runtime.py) always samples GPU 0. | A successful callback can leave too little memory for the next model. Changing the helper alone will leave callers proceeding as before. |
| Medium | [h3-serve /release](../../h3_app/serve/routes/lifecycle.py) returns unloaded and busy IDs. The [client](../../h3_app/serve/client.py) retains only HTTP success. [Startup](../../h3_app/serve/client.py) can reuse an existing daemon while `running()` only checks a child process. | The UI cannot explain partial results. A reachable daemon may be outside Studio's process ownership. |
| Medium | [System](../../h3_ui/system/page.py) parses display text for ComfyUI and reaches into private Tela globals. [Local Workers & LLM](../../h3_ui/system/page/app.js) derives its pill from Basalt and prints static Vidu and Lip-Sync labels. | Users cannot tell which workers are resident or whether selecting a cloud provider left a local process running. |

## Ownership after refactoring

Keep [JobCoordinator](../../h3_app/jobs.py) as the single application GPU lease owner. Its maintenance path already reuses an owned lease and can promote a CPU step. Keep the daemon responsible for runner scheduling and busy checks. A Studio lease cannot protect requests made by other daemon clients.

| Backend | Keep within the backend | Change at the application boundary |
| --- | --- | --- |
| h3-serve | Runner registry, model signatures, prefetch, active streams, pinned RAM and eviction | Expose reachability and ownership separately. Preserve per-model results and exclusions. Allow process stop only for a Studio-owned child. |
| Tela | Native installation, server key, render plan, HTTP and CLI execution | Add a read-only active-server accessor. Separate idle release from explicit stop. Extract routing, installation and process code incrementally behind current imports. |
| ComfyUI | [ComfyClient](../../h3_app/comfy.py), [Submission and ExecutionRunner](../../h3_app/execution.py), prompt ownership, progress and output resolution | Put allocator probing and verified release in the application layer. Reuse it from UI and standalone callers. Preserve cancellation by prompt ID. |
| Local Workers & LLM | [WorkerSlot](../../h3_app/workers/resident.py), worker-specific environments, Basalt sleep/wake, [provider resolution](../../h3_app/llm/client.py) | Track each process independently. Show provider selection separately. Exclude remote endpoints from local cleanup. Preserve explicit URL and API key rules. |

## Implementation criteria

### 1. Guard manual actions

Add focused failing tests first. Route System mutations through an application service using the existing maintenance lease. Use a dedicated maintenance family that existing claim hooks explicitly ignore, or add a maintenance option to skip unrelated eviction hooks. Reusing the global `unload` family for a targeted action would stop other backends. Return busy promptly for conflicting interactive requests. Recheck ownership and activity under the backend lock immediately before mutation.

* Make Tela Free return busy or unavailable on conflict, timeout or failed health. Never escalate Free to Stop. Keep explicit shutdown and crash recovery separate.
* Preserve the h3-serve release response in a detailed method. Keep a boolean wrapper for existing callers. Report skipped model IDs. Require idle state for manual stop and reject unowned targets. Preserve automatic idle-only sleep during active streams.
* Retain current JSON keys and add an outcome, affected IDs, busy IDs and reason. Refresh status after the operation. Keep status reads free of process startup and model loading.

**Gate** — Simulate generation racing Free and Stop, a lost response, a busy external client, partial unload and repeated release. No active process is killed, unrelated hooks stay silent and each action runs at most once.

### 2. Verify ComfyUI handoff

Move the shared protocol into `h3_app/comfy.py` or a sibling module with injected client, clock and cancellation check. Keep the existing UI function as a wrapper. Distinguish explicitly disabled or confirmed absent from unreachable. For exclusive handoff, block on unknown allocation with a retryable explanation. Avoid starting ComfyUI just to free it.

Skip the ComfyUI release request only for a valid nonempty GPU sample reporting zero reserved bytes on every device. On the live RTX PRO 6000, a 32 MiB allocator reading hid 192 MiB of releasable device memory. Otherwise check the POST result and require two consecutive valid samples at or below 256 MiB per device. Reset the count on missing, malformed, negative or CPU-only statistics. Bound all requests by one deadline. Use the same verified path before claiming that global unload completed.

**Gate** — Exercise disabled mode, HTTP errors, missing devices, delayed clearance, cancellation and timeout through both callers. Assert that Tela never starts on an unverified exclusive handoff.

### 3. Consolidate GPU reclaim policy

Extend `gpu_runtime.py` with named registrations and a result containing device, requested MiB, measured free MiB, actions and errors. Distinguish sufficient, insufficient and unknown. Keep the registry lock only while copying registrations. Invoke callbacks outside it. Never evict the requester or recursively invoke the same release callback.

* Preserve worker-first ordering for local jobs. For [h3-serve loads](../../h3_app/serve/client.py), first request idle peer sleep excluding the target. Recheck after each stage and after the last release. Keep exclusive Tela handoff distinct from capacity-based reclaim.
* Pass the actual device identity to the probe. Report unknown if the mapping cannot be established. Block a known shortfall before loading. Keep best-effort behavior for estimates with unavailable telemetry and surface a warning.
* Migrate Basalt and Vidu first, then h3-serve and worker-specific callers. Replace duplicate hook registrations one owner at a time. Retain normal job-family exemptions and nested maintenance behavior.

**Gate** — Test already sufficient, failed stopper, insufficient after final reclaim, missing telemetry, device selection, self-exclusion and nested jobs. Assert no new model load after a measured shortfall.

### 4. Make System status reflect live state

Expose small read-only snapshots with availability, ownership, activity, supported actions and last error. Keep backend-specific fields such as runner states and Tela mode. Generate summaries from the snapshots. Migrate the existing text parser last. List local workers individually, distinguishing unobserved from stopped. Do not expose credentials or raw process arguments.

The [System catalog](../../h3_ui/system/page.py) and [runner registry](../../h3_app/serve/registry.py) currently agree on all 23 kind IDs. Add a parity test and derive the displayed count from data. Keep labels in the UI and avoid importing GPU dependencies to render System. Model compatibility is only a hint. Use the same request-level routing decision for preview and [generation](../../h3_app/generation/h3.py), preserving blocked forced-Tela requests, Auto fallback and effective execution metadata.

**Gate** — Snapshot Studio, Local Studio, CPU Workshop, remote, unreachable and mixed-worker states. Assert polling starts no processes. Verify routing across unsupported settings, continuation, image and upscale paths before splitting Tela modules.

## Verification and rollout

| Change | Focused existing test files under `tests/` to extend |
| --- | --- |
| Manual actions | `test_system_page.py`, `test_tela_sidecar.py`, `test_h3_serve_review_fixes.py` |
| ComfyUI release | `test_soundstage.py`, `test_tela_sidecar.py`, `test_cpu_studio.py` |
| GPU policy | `test_local_workshop_gpu.py`, `test_runtime_services.py`, `test_llm_basalt.py`, `test_audio_tools_worker.py` |
| Status and routing | `test_system_page.py`, `test_tela_sidecar.py`, `test_ui_contract.py` |

Land each stage independently. Keep existing entry points until the last caller migrates. Roll back a migration by switching that caller back to its wrapper, retaining the busy guards. Before rollout on supported hardware, run ComfyUI → Tela → h3-serve → local Basalt → ComfyUI, then repeat with cancellation during handoff. Record device, allocation samples, elapsed time, surviving processes and final job state. Compare cold and warm starts with the same workload before and after. The [focused regression tests](../../tests/test_backend_refactor.py) cover control and handoff behavior with simulated processes and telemetry. See the [live GPU handoff report](../backend-gpu-benchmark.md) for timings and memory measurements.
