---
name: prism-production
description: Coordinate multi-stage Prism productions spanning Soundstage, Storyboard and Modal Studio (or temporary Nebius GPUs). Use for end-to-end production, Soundstage-to-film adaptation, selective regeneration or workflow simulation.
---

# Prism production

Use the existing project as the record of progress. Keep the same workspace,
project identity and requested endpoint across steps. Default to shared local
storage. Pass an explicit scratch workspace consistently when isolating work.

## Choose the shortest route

| Goal | Route |
| --- | --- |
| Illustrated drama, virtual host or motion graphics | [Soundstage](../soundstage-workshop/SKILL.md) |
| Cinematic film | [Storyboard](../storyboard-workshop/SKILL.md) |
| Develop a script before filming | Soundstage draft → Storyboard promotion → Storyboard |
| Refine existing work | Inspect in the owning workshop → edit → validate → regenerate only affected work if authorized |

Read the relevant skill at each handoff. Keep its schemas, validation rules,
commands and QA procedures there. Skip Soundstage generation for a film unless
the production will use its outputs.

## Prepare locally

1. Establish the deliverable and scope. Project-only requests end with a
   verified local save. Keep paid calls, transfers, generation and exports
   within the user's authorization.
2. Inspect existing assets and takes. Reuse compatible media. Preserve the
   source when promoting, and use the returned board ID for subsequent edits.
3. Run the destination workshop's validator. Fix errors and review warnings.
   Check required reference files and the actual pending scenes or stages.
   If nothing requires a GPU, go directly to review.

## Execute and review

For authorized GPU work:
- **Modal Studio (preferred when `MODAL_PROFILE` is set in `.env`):** Follow the
  [Modal Studio runbook](../modal-studio/SKILL.md) to resolve the fixed-format
  Studio URL (`https://<MODAL_PROFILE>--h3.modal.run`), wake the already-deployed
  container (models pre-downloaded), push, generate, pull and verify, then
  terminate the running container immediately (`modal_studio.py stop`). Keep the
  container ID and run ID visible until termination is confirmed.
- **Temporary Nebius VM (fallback or when requested):** Follow the
  [Nebius runbook](../nebius-vm/SKILL.md) for selection, execution, retrieval
  and teardown. Keep the VM ID and run ID visible until cleanup is confirmed.
- **Existing user-managed Studio:** Use the requested endpoint without taking
  ownership of its lifecycle.

Review retrieved assets in the appropriate CPU Workshop. Inspect actual takes,
timing and continuity before editing. Return to preparation only for remaining
defects. Verify playback or export when requested. Report what was saved,
generated and checked, plus any incomplete work or unresolved VM charges.

For simulations use a disposable workspace and mocked infrastructure and
generation. Distinguish synthetic outputs from verified production media.
