---
name: modal-studio
description: >-
  Run authorized Prism Storyboard or Soundstage GPU generation directly on an
  already-deployed Modal Studio app (models pre-downloaded on the persistent
  volume, GPU snapshot enabled) using MODAL_PROFILE from .env, and terminate
  the running Modal container immediately after pulling and verifying results.
  Use instead of nebius-vm when Modal is configured and you want fast startup
  without provisioning a VM or re-downloading models.
---

# Modal Studio GPU Manager

Use [modal_studio.py](./scripts/modal_studio.py) to resolve the fixed-format
Modal Studio / Workshop URLs from `MODAL_PROFILE` in `.env`, wake the deployed
`minimax-h3` GPU container, run authorized Storyboard or Soundstage generation,
and terminate the GPU container as soon as results are pulled and verified.

## Required `.env` Settings

```env
MODAL_PROFILE=<your-modal-profile>
```

Optional overrides (defaults match `modal_h3.py` and `modal_workshop.py`):

```env
H3_MODAL_APP_NAME=minimax-h3
H3_MODAL_STUDIO_LABEL=h3
H3_MODAL_WORKSHOP_APP_NAME=minimax-h3-workshop
H3_MODAL_WORKSHOP_LABEL=workshop-cpu
# Only if proxy auth or API key protection is enabled:
H3_WORKSHOP_API_KEY=...
MODAL_KEY=...
MODAL_SECRET=...
```

- **Fixed URL format:**
  - Studio (GPU): `https://<MODAL_PROFILE>--<H3_MODAL_STUDIO_LABEL>.modal.run` (default `https://<MODAL_PROFILE>--h3.modal.run`)
  - Workshop (CPU): `https://<MODAL_PROFILE>--<H3_MODAL_WORKSHOP_LABEL>.modal.run` (default `https://<MODAL_PROFILE>--workshop-cpu.modal.run`)
- **No deploy or model download needed:** `minimax-h3` is already deployed with
  models cached on the `minimax-h3-data` volume and GPU snapshots enabled.
- **Never run `modal app stop`:** That undeploys the app. Always terminate only
  the running container (`modal_studio.py stop`), which sends SIGINT so
  `@modal.exit()` commits the volume and stops GPU billing immediately.

## Common Commands

Run from the workspace root:

1. **Print Modal Studio & Workshop URLs** (no network call, does not wake containers):
   ```powershell
   python .agents/skills/modal-studio/scripts/modal_studio.py urls
   ```
   Pass `--resolve` to verify live URLs via the Modal SDK (still does not wake containers).
2. **Check deployed apps and running containers** (read-only):
   ```powershell
   python .agents/skills/modal-studio/scripts/modal_studio.py status
   ```
3. **Wake Modal Studio** (restores GPU snapshot if scaled to 0 and records container ID):
   ```powershell
   python .agents/skills/modal-studio/scripts/modal_studio.py wake
   ```
4. **Generate only authorized work** (defaults to `MODAL_PROFILE` Studio URL and waits through cold start):
   ```powershell
   $ms = ".agents/skills/modal-studio/scripts/modal_studio.py"
   python $ms generate --kind storyboard --project $board
   python $ms generate --kind storyboard --project $board --scene-id $scene --subtitles
   python $ms generate --kind soundstage --project $name --soundstage-action speak
   python $ms generate --kind soundstage --project $name --stages cast_and_audio speech
   ```
   Choose one command. Omit `--subtitles` unless requested. Soundstage Auto
   without stage selection can rewrite scripts or invoke providers. Select
   `prepare`, `cast_and_audio`, `speech`, `illustrate` and `vfx_layers` explicitly
   when limiting scope. Only include `prepare` when rewriting is authorized.
5. **Terminate the running Studio container** and confirm it stopped:
   ```powershell
   python .agents/skills/modal-studio/scripts/modal_studio.py stop
   ```

## Modal GPU Handoff

1. Validate in the source workspace with the owning workshop skill (`soundstage-workshop`
   or `storyboard-workshop`). Default to shared local storage and keep any explicit
   workspace consistent throughout.
2. Check `modal_studio.py urls` (and `status` if needed) to confirm `minimax-h3`
   is deployed under `MODAL_PROFILE`.
3. Wake the Studio container with `modal_studio.py wake` so subsequent HTTP
   transfers do not hit short client timeouts during snapshot restore. Record
   the returned `containerIds`.
4. Push the validated project directly to the Studio URL using the owning
   workshop's existing `push --url <studioUrl> ... --verify`.
5. Run `modal_studio.py generate ...` and track the returned run ID. For long
   runs retrieve completed work at stable checkpoints. On interruption, timeout,
   or an unexpected ID, inspect Studio and recover available results before
   retrying pending work.
6. Pull results back locally with `--takes all` for Storyboard or
   `--with-avatars` for Soundstage. Verify expected new take IDs, files,
   durations, and requested subtitles, or the updated mix and requested assets.
   Run completion alone cannot prove delivery.
7. Run `modal_studio.py stop` to terminate the `minimax-h3` GPU container
   immediately after verification (or after failure before work started) instead
   of waiting for `SCALEDOWN_WINDOW`. Confirm `remaining: []`. Never stop
   `minimax-h3-workshop` unless explicitly asked. Do creative QA locally after
   the GPU container is stopped.

## Active Monitoring (Never Blindly Wait)

- Paid Modal GPU containers bill continuously while alive. Never launch an
  unmonitored command or rely on a long timeout to catch a hang.
- Set a short `NotificationTimeoutSeconds` (`30–60` s) heartbeat on every
  `wake`, `push`, `generate`, and `pull` command. On each check-in, inspect
  live task logs, `modal_studio.py status`, and remote Studio run progress to
  verify real forward motion, and intervene immediately if a command stalls
  (recovering any completed remote work before retrying, never blindly
  resubmitting an active run).
