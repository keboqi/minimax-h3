---
name: nebius-vm
description: >-
  Check live Nebius AI Cloud GPU spot prices, list VMs across all regions, and
  create or delete preemptible/on-demand Nebius GPU VMs directly via the Nebius
  REST API using Service Account credentials in .env. Use when the user asks to
  check Nebius spot prices, launch or tear down a Nebius GPU VM, or run remote
  setup commands on a Nebius VM.
---

# Nebius VM Manager

Manage Nebius AI Cloud VMs natively (including on Windows without WSL2 or the
Nebius CLI) using the helper script [nebius_vm.py](./scripts/nebius_vm.py) and
Service Account credentials stored in the workspace `.env`.

## Required `.env` Settings

```env
NEBIUS_SA_ID=serviceaccount-...
NEBIUS_PUBLIC_KEY_ID=publickey-...
NEBIUS_PRIVATE_KEY_FILE=C:\Users\<user>\.nebius\authkey\private.pem
NEBIUS_SSH_PUBLIC_KEY_FILE=C:\Users\<user>\.ssh\id_ed25519_antigravity_access.pub
NEBIUS_SSH_USER=ubuntu
```

- **Authorized keys vs. Access keys:** Compute/IAM APIs require an **Authorized
  key** (RSA-4096 PEM uploaded under **Service accounts → Authorized keys**),
  not S3 Access keys (`NAK...`).
- **Multi-region access:** Add the service account to the tenant-level
  **`editors`** group so one credential set can create/delete VMs in all
  regions.
- **Switching accounts:** Reuse the same `public.pem`/`private.pem` by
  uploading `public.pem` to the new service account and updating only
  `NEBIUS_SA_ID` and `NEBIUS_PUBLIC_KEY_ID` in `.env`.

## Single-GPU spot selection

For an authorized temporary VM, run `spot-prices --choices` first (add the requested
`--region` if pinned). Prices are USD per GPU-hour. Use the cheapest available
RTX PRO 6000 by default. If any H100/H200 is **≤ $1.00** or B200/B300 is
**≤ $1.50**, ask once before creating anything. Show the cheapest region and
price per qualifying family alongside RTX PRO 6000 as the default. Wait for
the choice. Never silently switch families, even when an alternative is cheaper.
Honor an explicit user choice without asking again. If no RTX is available,
report that and ask before substituting. A price check alone never authorizes creation.

Use `--gpu` only for the selected family. For an accepted alternative, pass
`--max-spot-price` with its accepted quote. Recheck if unavailable. The ceiling
applies at creation only, since spot prices can change during a run.

| CLI family | Expected Studio profile | Runtime notes |
| --- | --- | --- |
| rtx6000 | default | RTX attention stack, NVFP4 supported |
| h100 | h100 | INT8 instead of NVFP4, enable stage offload |
| h200 | h200 | INT8 instead of NVFP4, larger VRAM |
| b200 | b200 | NVFP4 supported, datacenter attention |
| b300 | b300 | Datacenter attention, higher-quality defaults for new work |

Pass the same family to `bootstrap --expect-gpu`. Let `h3_gpu.py` and
`run_h3.sh` select models from the actual device. Check the startup profile
before pushing. Preserve compatible saved settings and creative choices.

## Common Commands

Run from the workspace root:

1. **Check live spot prices** (public endpoint, no auth required):
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py spot-prices --choices
   ```
2. **List VMs across all regions:**
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py list
   ```
3. **Create a lowest-price spot GPU VM** (defaults: 1× `rtx6000`, `1023 GiB`
   `NETWORK_SSD_NON_REPLICATED` managed boot disk, `ubuntu24.04-cuda13.0`,
   user from `NEBIUS_SSH_USER` or `ubuntu`):
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py create
   ```
4. **Bootstrap** with the chosen GPU. Studio uses VM-local settings only.
   The workstation `.env` never leaves the workstation. Confirm any required
   gated models or provider access are available on the VM before starting.
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py bootstrap <INSTANCE_ID> --expect-gpu <GPU>
   ```
5. **Generate only authorized work** using the Studio URL and the remote board ID or Soundstage name.
   ```powershell
   $vm = ".agents/skills/nebius-vm/scripts/nebius_vm.py"
   python $vm generate --url $url --kind storyboard --project $board
   python $vm generate --url $url --kind storyboard --project $board --scene-id $scene --subtitles
   python $vm generate --url $url --kind soundstage --project $name --soundstage-action speak
   python $vm generate --url $url --kind soundstage --project $name --stages cast_and_audio speech
   ```
   Choose one command. Omit `--subtitles` unless requested. Soundstage Auto
   without stage selection can rewrite scripts or invoke providers. Select
   `prepare`, `cast_and_audio`, `speech`, `illustrate` and `vfx_layers` explicitly
   when limiting scope. Only include `prepare` when rewriting is authorized.
6. **Delete** the temporary VM and confirm removal.
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py delete <INSTANCE_ID>
   ```

## Temporary GPU handoff

1. Validate in the source workspace with the owning workshop skill. Default
   to shared local storage. Keep any explicit workspace throughout.
2. Follow selection and bootstrap above. Record the instance ID immediately.
3. Use the workshop's existing push with `--verify` against the temporary
   endpoint. On temporary tunnel list/push/pull commands clear inherited
   credentials with `--api-key=` and, for Storyboard, `--modal-key= --modal-secret=`.
4. Generate and track the returned run ID. For long runs retrieve completed
   work at stable checkpoints. On interruption, timeout or an unexpected ID,
   inspect Studio and recover available results before retrying pending work.
5. Pull with `--takes all` for Storyboard or `--with-avatars` for Soundstage.
   Verify expected new take IDs, files, durations and requested subtitles, or
   the updated mix and requested assets. Run completion alone cannot prove delivery.
6. Release only the job's temporary VM after verification, or after failure
   before work started. Report unresolved cleanup or unrecovered work with
   the instance ID. Do creative QA after release.

## Operational Notes & Gotchas

- **SSD NRD size granularity:** `NETWORK_SSD_NON_REPLICATED` requires multiples
  of **93 GiB** (`11 × 93 = 1023 GiB` for ~1 TB). `nebius_vm.py` rounds up
  automatically.
- **Managed boot disks:** Boot disks are created as `managedDisk` so deleting
  the VM also deletes the disk without leaving orphaned storage charges.
- **Initial VM state:** Newly created VMs briefly report `STOPPED` before
  transitioning to `STARTING` → `RUNNING`. `nebius_vm.py` waits through this
  transition before treating a VM as failed.
- **Verification after `create`:** Confirm SSH + GPU + disk with:
  ```powershell
  ssh -n -i "<private_ssh_key>" -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 <user>@<public_ip> "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && df -h /"
  ```
- **Hard anti-hang & active monitoring SSH rules (NEVER leave a paid GPU VM blindly waiting):**
  1. **Always bound SSH connections:** Pass `-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3` on every `ssh`/`scp` call, and add `-n` whenever not piping stdin.
  2. **Actively monitor long commands (short check-in heartbeats, never blind waits):** Do NOT wait blindly on huge timeouts — set a short `NotificationTimeoutSeconds` (`30–60` s) on every command talking to a live Nebius VM. When notified that a long job (bootstrap, model download, GPU render) is still running, immediately inspect its live log / `nvidia-smi` / network/disk progress (e.g. `manage_task` `status` or remote log tail) to confirm real forward progress, and kill/fix immediately if output has stalled.
  3. **Never pass nested quotes through PowerShell to `ssh` and always strip `\r` remotely:** Windows PowerShell strips inner double quotes in remote `ssh` strings and appends CRLF when piping to native commands. Always pipe multi-command or quoted remote scripts via stdin and strip `\r` on the remote end (`@' ... '@ | ssh ... "tr -d '\r' | bash -s"` or `"tr -d '\r' | /home/ubuntu/minimax-h3/h3/.venv/bin/python3 -u -"`).
- **Running long-lived remote jobs (e.g. `run_h3.sh`):** Launch inside a
  detached `tmux` session (`tmux new-session -d -s h3 '... 2>&1 | tee run_h3.log'`)
  and pipe multi-line watcher scripts via a PowerShell here-string with `\r`
  stripped (`@' ... '@ -replace "`r","" | ssh ... "python3 -u -"`) and an explicit
  wall-clock deadline inside the watcher script.
