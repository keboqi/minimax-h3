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

## Common Commands

Run from the workspace root:

1. **Check live spot prices** (public endpoint, no auth required):
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py spot-prices --gpu rtx6000
   ```
2. **List VMs across all regions:**
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py list
   ```
3. **Create a lowest-price spot GPU VM** (defaults: 1× `rtx6000`, `1023 GiB`
   `NETWORK_SSD_NON_REPLICATED` managed boot disk, `ubuntu24.04-cuda13.0`,
   user from `NEBIUS_SSH_USER` or `ubuntu`):
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py create --gpu rtx6000 --gpus 1 --disk-type nrd --disk-gb 1023
   ```
4. **Bootstrap `minimax-h3` on the VM** (clones repo, uploads `.env`, starts `GRADIO_SHARE=false bash run_h3.sh` in `tmux`, waits for Cloudflare tunnel URL + ComfyUI readiness):
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py bootstrap <computeinstance-...>
   ```
5. **Trigger remote GPU generation & poll until done** (only when explicitly authorized by the user):
   ```powershell
   # Storyboard (all remaining scenes + optional GPU subtitles)
   python .agents/skills/nebius-vm/scripts/nebius_vm.py generate --url <TUNNEL_URL> --kind storyboard --project "<NAME>" --subtitles

   # Soundstage (auto pipeline or speak-only)
   python .agents/skills/nebius-vm/scripts/nebius_vm.py generate --url <TUNNEL_URL> --kind soundstage --project "<NAME>"
   ```
6. **Delete a VM** (managed boot disk auto-deletes with the VM):
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py delete <computeinstance-...>
   ```

## End-to-End Temp GPU Workflow with Soundstage / Storyboard

Combine `soundstage-workshop` or `storyboard-workshop` with `nebius-vm` to keep GPU cost near zero:

1. **Author & validate locally** in a workspace outside Git (`$ws = "$env:TEMP\h3_ws"`) using `soundstage-workshop` or `storyboard-workshop` until `validate` passes.
2. **Start & bootstrap a temp spot VM:**
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py create --gpu rtx6000 --gpus 1 --disk-type nrd --disk-gb 1023
   python .agents/skills/nebius-vm/scripts/nebius_vm.py bootstrap <computeinstance-...>
   ```
3. **Push local project to the temp VM's `<TUNNEL_URL>`:**
   - Storyboard: `python .agents/skills/storyboard-workshop/scripts/storyboard_sync.py push --url <TUNNEL_URL> --project "<NAME>" --workspace $ws --verify`
   - Soundstage: `python .agents/skills/soundstage-workshop/scripts/workshop_sync.py push --url <TUNNEL_URL> --project "<NAME>" --workspace $ws --with-avatars --verify`
4. **Generate on the temp GPU VM** (via `nebius_vm.py generate ...` when authorized, or interactively in `<TUNNEL_URL>`).
5. **Pull generated takes/media back to `$ws`** (and optionally push to your persistent CPU Workshop):
   - Storyboard: `python .agents/skills/storyboard-workshop/scripts/storyboard_sync.py pull --url <TUNNEL_URL> --project "<NAME>" --workspace $ws --takes all`
   - Soundstage: `python .agents/skills/soundstage-workshop/scripts/workshop_sync.py pull --url <TUNNEL_URL> --project "<NAME>" --workspace $ws --with-avatars`
6. **Delete the temp VM immediately:**
   ```powershell
   python .agents/skills/nebius-vm/scripts/nebius_vm.py delete <computeinstance-...>
   ```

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
  ssh -i "<private_ssh_key>" -o StrictHostKeyChecking=accept-new -o BatchMode=yes <user>@<public_ip> "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && df -h /"
  ```
- **Running long-lived remote jobs (e.g. `run_h3.sh`):** Launch inside a
  detached `tmux` session (`tmux new-session -d -s h3 '... 2>&1 | tee run_h3.log'`)
  and pipe multi-line watcher scripts via a PowerShell here-string
  (`@' ... '@ | ssh ... "python3 -u -"`) to avoid Windows/OpenSSH quote-escaping
  issues.
