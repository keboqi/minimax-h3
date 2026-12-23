#!/usr/bin/env python3
"""Manage Nebius AI Cloud VMs via REST API using .env credentials.

Required .env keys (for authenticated commands):
  NEBIUS_SA_ID               serviceaccount-...
  NEBIUS_PUBLIC_KEY_ID       publickey-...
  NEBIUS_PRIVATE_KEY_FILE    path to RSA-4096 private.pem
  NEBIUS_SSH_PUBLIC_KEY_FILE path to SSH .pub key (for `create`)

Optional .env keys:
  NEBIUS_SSH_USER            VM SSH username (default: ubuntu)
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import jwt
import requests

API_BASE = "https://api.nebius.cloud"
TOKEN_EXCHANGE_URL = "https://auth.eu.nebius.com:443/oauth2/token/exchange"
SPOT_PRICE_URL = f"{API_BASE}/billing/v1alpha1/spot-price"

DISK_TYPE_MAP = {
    "nrd": "NETWORK_SSD_NON_REPLICATED",
    "ssd": "NETWORK_SSD",
    "hdd": "NETWORK_HDD",
    "m3": "NETWORK_SSD_IO_M3",
}


def find_dotenv(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / ".env"
        if candidate.is_file():
            return candidate
    return Path.cwd() / ".env"


def load_env(dotenv_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if dotenv_path.is_file():
        for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def get_auth_headers(env: dict[str, str]) -> dict[str, str]:
    missing = [k for k in ("NEBIUS_SA_ID", "NEBIUS_PUBLIC_KEY_ID", "NEBIUS_PRIVATE_KEY_FILE") if not env.get(k)]
    if missing:
        raise SystemExit(f"Missing required .env keys: {', '.join(missing)}")

    sa_id = env["NEBIUS_SA_ID"]
    pub_key_id = env["NEBIUS_PUBLIC_KEY_ID"]
    priv_key_path = Path(os.path.expandvars(env["NEBIUS_PRIVATE_KEY_FILE"])).expanduser()
    if not priv_key_path.is_file():
        raise SystemExit(f"Private key file not found: {priv_key_path}")

    now = int(time.time())
    signed_jwt = jwt.encode(
        {"iss": sa_id, "sub": sa_id, "iat": now, "exp": now + 300},
        priv_key_path.read_text(encoding="utf-8"),
        algorithm="RS256",
        headers={"kid": pub_key_id},
    )
    resp = requests.post(
        TOKEN_EXCHANGE_URL,
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "subject_token": signed_jwt,
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise SystemExit(f"Nebius token exchange failed ({resp.status_code}): {resp.text}")
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def fetch_spot_prices(gpu_filter: str | None = None) -> list[dict]:
    resp = requests.get(SPOT_PRICE_URL, timeout=30)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    if gpu_filter:
        q = gpu_filter.lower()
        items = [
            it for it in items
            if q in it.get("computeInstance", {}).get("platform", "").lower()
            or q in it.get("productTitle", "").lower()
        ]
    items.sort(key=lambda x: float(x["price"]["value"]))
    return items


def list_region_projects(headers: dict[str, str]) -> dict[str, str]:
    tenants = requests.get(f"{API_BASE}/iam/v1/tenants", headers=headers, timeout=30)
    tenants.raise_for_status()
    region_to_project: dict[str, str] = {}
    for t in tenants.json().get("items", []):
        projs = requests.get(
            f"{API_BASE}/iam/v1/projects",
            params={"parentId": t["metadata"]["id"]},
            headers=headers,
            timeout=30,
        )
        projs.raise_for_status()
        for p in projs.json().get("items", []):
            reg = p.get("status", {}).get("region")
            if reg:
                region_to_project[reg] = p["metadata"]["id"]
    return region_to_project


def ssh_private_key_hint(pub_key_path: str) -> str:
    return pub_key_path[:-4] if pub_key_path.endswith(".pub") else pub_key_path


def resolve_instance_ip(target: str, env: dict[str, str]) -> tuple[str | None, str]:
    """Return (instance_id_or_None, public_ip) from either an IP or computeinstance-... ID."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", target):
        return None, target
    headers = get_auth_headers(env)
    resp = requests.get(f"{API_BASE}/compute/v1/instances/{target}", headers=headers, timeout=30)
    resp.raise_for_status()
    inst = resp.json()
    nis = inst.get("status", {}).get("networkInterfaces", [])
    pub_ip = nis[0].get("publicIpAddress", {}).get("address", "").split("/")[0] if nis else ""
    if not pub_ip:
        raise SystemExit(f"Instance {target} has no public IP yet (state={inst.get('status', {}).get('state')}).")
    return target, pub_ip


def cmd_bootstrap(args: argparse.Namespace) -> None:
    dotenv_path = find_dotenv(args.env_file)
    env = load_env(dotenv_path)
    ssh_pub_env = env.get("NEBIUS_SSH_PUBLIC_KEY_FILE")
    if not ssh_pub_env:
        raise SystemExit("Missing NEBIUS_SSH_PUBLIC_KEY_FILE in .env")
    priv_key = ssh_private_key_hint(str(Path(os.path.expandvars(ssh_pub_env)).expanduser()))
    ssh_user = args.ssh_user or env.get("NEBIUS_SSH_USER") or "ubuntu"
    inst_id, pub_ip = resolve_instance_ip(args.target, env)

    ssh_base = [
        "ssh", "-i", priv_key,
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        f"{ssh_user}@{pub_ip}",
    ]
    scp_base = [
        "scp", "-i", priv_key,
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "BatchMode=yes",
    ]

    print(f"Waiting for SSH on {ssh_user}@{pub_ip}...", flush=True)
    for _ in range(30):
        r = subprocess.run([*ssh_base, "echo ready"], capture_output=True, text=True)
        if r.returncode == 0:
            break
        time.sleep(3)
    else:
        raise SystemExit(f"SSH timed out for {ssh_user}@{pub_ip}: {r.stderr}")

    repo_dir = args.dir
    print(f"Cloning {args.repo} into ~/{repo_dir}...", flush=True)
    clone_cmd = (
        f"if [ -d ~/{repo_dir}/.git ]; then cd ~/{repo_dir} && git pull --ff-only; "
        f"else git clone {args.repo} ~/{repo_dir}; fi"
    )
    subprocess.run([*ssh_base, clone_cmd], check=True)

    print(f"Uploading {dotenv_path} -> ~/{repo_dir}/.env...", flush=True)
    subprocess.run([*scp_base, str(dotenv_path), f"{ssh_user}@{pub_ip}:~/{repo_dir}/.env"], check=True)

    print(f"Launching {args.launch_cmd} in tmux session '{args.tmux_session}'...", flush=True)
    launch_script = (
        f"cd ~/{repo_dir} && "
        f"if command -v tmux >/dev/null 2>&1; then "
        f"tmux kill-session -t {args.tmux_session} 2>/dev/null || true; "
        f"tmux new-session -d -s {args.tmux_session} '{args.launch_cmd} 2>&1 | tee ~/{repo_dir}/run_h3.log'; "
        f"else nohup bash -lc '{args.launch_cmd}' > ~/{repo_dir}/run_h3.log 2>&1 < /dev/null & fi"
    )
    subprocess.run([*ssh_base, launch_script], check=True)

    if not args.wait:
        print(json.dumps({"instanceId": inst_id, "publicIp": pub_ip, "sshUser": ssh_user, "tmuxSession": args.tmux_session}, indent=2))
        return

    print("Waiting for Cloudflare tunnel URL and ComfyUI readiness...", flush=True)
    watcher = f"""
import re, time, subprocess, pathlib
log = pathlib.Path.home() / "{repo_dir}/run_h3.log"
pat = re.compile(r"https://[a-zA-Z0-9.-]+\\.trycloudflare\\.com")
deadline = time.time() + {int(args.timeout)}
url = None
while time.time() < deadline:
    txt = log.read_text(errors="ignore") if log.exists() else ""
    m = pat.search(txt)
    if m:
        url = m.group(0)
    ready = ("ComfyUI API is ready" in txt) or ("/comfyui proxy served" in txt)
    if url and (ready or {str(bool(args.no_wait_comfy))}):
        print("TUNNEL_URL=" + url, flush=True)
        raise SystemExit(0)
    if subprocess.run(["tmux", "has-session", "-t", "{args.tmux_session}"], stderr=subprocess.DEVNULL).returncode != 0:
        print("TMUX_EXITED", flush=True)
        print("\\n".join(txt.splitlines()[-30:]), flush=True)
        raise SystemExit(1)
    time.sleep(5)
print("TIMEOUT", flush=True)
raise SystemExit(2)
"""
    res = subprocess.run([*ssh_base, "python3 -u -"], input=watcher, text=True, capture_output=True)
    if res.returncode != 0:
        raise SystemExit(f"Bootstrap failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    tunnel_url = ""
    for line in res.stdout.splitlines():
        if line.startswith("TUNNEL_URL="):
            tunnel_url = line.split("=", 1)[1].strip()
    print(json.dumps({
        "instanceId": inst_id,
        "publicIp": pub_ip,
        "sshUser": ssh_user,
        "tmuxSession": args.tmux_session,
        "tunnelUrl": tunnel_url,
    }, indent=2), flush=True)


def _poll_run(url: str, *, poll_interval: float, timeout: float) -> dict:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        run = r.json().get("run")
        if not run:
            return {"active": False, "status": "Idle"}
        status_line = f"active={run.get('active')} scene={run.get('scene_id')} status={run.get('status')}"
        if status_line != last_status:
            print(f"  {status_line}", flush=True)
            last_status = status_line
        if not run.get("active"):
            if run.get("error"):
                raise SystemExit(f"Remote generation error: {run.get('error')}")
            return run
        time.sleep(poll_interval)
    raise SystemExit(f"Timed out after {timeout}s polling {url}")


def cmd_generate(args: argparse.Namespace) -> None:
    base = args.url.rstrip("/")
    if args.kind == "storyboard":
        boot = requests.get(f"{base}/storyboard/api/boot", timeout=30)
        boot.raise_for_status()
        boards = boot.json().get("boards", [])
        board_id = None
        for b in boards:
            if b.get("id") == args.project or b.get("name") == args.project:
                board_id = b["id"]
                break
        if not board_id:
            raise SystemExit(f"Storyboard '{args.project}' not found on {base}. Available: {[b.get('name') for b in boards]}")

        action = "scene" if args.scene_id else "remaining"
        body: dict = {"action": action}
        if args.scene_id:
            body["scene_id"] = args.scene_id
        print(f"Starting Storyboard generation ({action}) for '{args.project}' ({board_id}) on {base}...", flush=True)
        resp = requests.post(f"{base}/storyboard/api/boards/{board_id}/generate", json=body, timeout=30)
        if resp.status_code != 200:
            raise SystemExit(f"Generate failed ({resp.status_code}): {resp.text}")
        final_run = _poll_run(f"{base}/storyboard/api/boards/{board_id}/run", poll_interval=args.poll_interval, timeout=args.timeout)

        if args.subtitles:
            print(f"Starting Storyboard GPU subtitles for '{args.project}' ({board_id})...", flush=True)
            sresp = requests.post(f"{base}/storyboard/api/boards/{board_id}/subtitles", json={"force": False}, timeout=30)
            if sresp.status_code != 200:
                raise SystemExit(f"Subtitles failed ({sresp.status_code}): {sresp.text}")
            final_run = _poll_run(f"{base}/storyboard/api/boards/{board_id}/run", poll_interval=args.poll_interval, timeout=args.timeout)

        print(json.dumps({"kind": "storyboard", "project": args.project, "boardId": board_id, "run": final_run}, indent=2), flush=True)
    else:
        qname = quote(args.project, safe="")
        if args.soundstage_action == "speak":
            print(f"Starting Soundstage speak for '{args.project}' on {base}...", flush=True)
            resp = requests.post(f"{base}/soundstage/api/speak?name={qname}", json={"action": "speak"}, timeout=30)
        else:
            print(f"Starting Soundstage auto for '{args.project}' on {base}...", flush=True)
            resp = requests.post(f"{base}/soundstage/api/auto?name={qname}", json={}, timeout=30)
        if resp.status_code != 200:
            raise SystemExit(f"Soundstage generation failed ({resp.status_code}): {resp.text}")
        final_run = _poll_run(f"{base}/soundstage/api/run?name={qname}", poll_interval=args.poll_interval, timeout=args.timeout)
        print(json.dumps({"kind": "soundstage", "project": args.project, "run": final_run}, indent=2), flush=True)


def cmd_spot_prices(args: argparse.Namespace) -> None:
    items = fetch_spot_prices(args.gpu)
    if args.json:
        print(json.dumps(items, indent=2))
        return
    if not items:
        print("No matching spot prices found.")
        return
    print(f"{'REGION':<13} {'PLATFORM':<18} {'USD/GPU-HR':>10}  PRODUCT")
    for it in items:
        reg = it["region"]
        plat = it.get("computeInstance", {}).get("platform", "")
        val = float(it["price"]["value"])
        title = it.get("productTitle", "")
        print(f"{reg:<13} {plat:<18} ${val:>9.3f}  {title}")


def cmd_list(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    headers = get_auth_headers(env)
    region_to_project = list_region_projects(headers)
    rows = []
    for reg, pid in sorted(region_to_project.items()):
        if args.region and reg != args.region:
            continue
        resp = requests.get(f"{API_BASE}/compute/v1/instances", params={"parentId": pid}, headers=headers, timeout=30)
        resp.raise_for_status()
        for it in resp.json().get("items", []):
            nis = it.get("status", {}).get("networkInterfaces", [])
            pub_ip = nis[0].get("publicIpAddress", {}).get("address", "").split("/")[0] if nis else ""
            res = it.get("spec", {}).get("resources", {})
            rows.append({
                "region": reg,
                "id": it["metadata"]["id"],
                "name": it["metadata"]["name"],
                "state": it.get("status", {}).get("state", ""),
                "platform": res.get("platform", ""),
                "preset": res.get("preset", ""),
                "publicIp": pub_ip,
            })
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    if not rows:
        print("No VMs found.")
        return
    print(f"{'REGION':<12} {'STATE':<10} {'PUBLIC IP':<16} {'PLATFORM':<16} {'NAME':<26} ID")
    for r in rows:
        print(f"{r['region']:<12} {r['state']:<10} {r['publicIp']:<16} {r['platform']:<16} {r['name']:<26} {r['id']}")


def cmd_create(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    headers = get_auth_headers(env)

    ssh_pub_env = env.get("NEBIUS_SSH_PUBLIC_KEY_FILE")
    if not ssh_pub_env:
        raise SystemExit("Missing NEBIUS_SSH_PUBLIC_KEY_FILE in .env")
    ssh_pub_path = Path(os.path.expandvars(ssh_pub_env)).expanduser()
    if not ssh_pub_path.is_file():
        raise SystemExit(f"SSH public key file not found: {ssh_pub_path}")
    ssh_pub = ssh_pub_path.read_text(encoding="utf-8").strip()
    ssh_user = args.ssh_user or env.get("NEBIUS_SSH_USER") or "ubuntu"

    disk_type = DISK_TYPE_MAP.get(args.disk_type.lower(), args.disk_type.upper())
    disk_gb = args.disk_gb
    if disk_type == "NETWORK_SSD_NON_REPLICATED" and disk_gb % 93 != 0:
        rounded = math.ceil(disk_gb / 93) * 93
        print(f"Note: NETWORK_SSD_NON_REPLICATED requires multiples of 93 GiB; adjusting {disk_gb} -> {rounded} GiB.", flush=True)
        disk_gb = rounded

    region_to_project = list_region_projects(headers)
    candidates = fetch_spot_prices(args.gpu)
    if args.region:
        candidates = [c for c in candidates if c["region"] == args.region]
    if not candidates:
        raise SystemExit(f"No matching GPU/region candidates found (gpu={args.gpu}, region={args.region}).")

    user_data = (
        "#cloud-config\n"
        "users:\n"
        f"  - name: {ssh_user}\n"
        "    sudo: ALL=(ALL) NOPASSWD:ALL\n"
        "    shell: /bin/bash\n"
        "    ssh_authorized_keys:\n"
        f"      - {ssh_pub}\n"
    )

    ts = datetime.now(timezone.utc).strftime("%m%d-%H%M")
    for cand in candidates:
        region = cand["region"]
        platform = cand["computeInstance"]["platform"]
        price = cand["price"]["value"]
        pid = region_to_project.get(region)
        if not pid:
            continue

        subnets = requests.get(f"{API_BASE}/vpc/v1/subnets", params={"parentId": pid}, headers=headers, timeout=30).json().get("items", [])
        if not subnets:
            continue
        subnet_id = subnets[0]["metadata"]["id"]

        platforms = requests.get(f"{API_BASE}/compute/v1/platforms", params={"parentId": pid}, headers=headers, timeout=30).json().get("items", [])
        preset_name = None
        for pl in platforms:
            if pl["metadata"]["name"] == platform:
                for pr in pl.get("spec", {}).get("presets", []):
                    if pr.get("resources", {}).get("gpuCount") == args.gpus:
                        preset_name = pr["name"]
                        break
        if not preset_name:
            continue

        vm_name = args.name or f"spot-{args.gpu}-{ts}"
        spec: dict = {
            "resources": {"platform": platform, "preset": preset_name},
            "bootDisk": {
                "attachMode": "READ_WRITE",
                "managedDisk": {
                    "name": f"{vm_name}-boot",
                    "spec": {
                        "type": disk_type,
                        "sizeGibibytes": str(disk_gb),
                        "blockSizeBytes": "4096",
                        "sourceImageFamily": {"imageFamily": args.image},
                    },
                },
            },
            "networkInterfaces": [
                {
                    "name": "eth0",
                    "subnetId": subnet_id,
                    "ipAddress": {},
                    "publicIpAddress": {},
                }
            ],
            "cloudInitUserData": user_data,
        }
        if not args.on_demand:
            spec["preemptible"] = {"onPreemption": "STOP"}
            spec["recoveryPolicy"] = "FAIL"
            spec["followsSpotPrice"] = {}

        payload = {"metadata": {"parentId": pid, "name": vm_name}, "spec": spec}
        print(f"Creating {vm_name} in {region} ({platform}/{preset_name}, ${price}/GPU-hr, {disk_gb} GiB {disk_type})...", flush=True)
        resp = requests.post(f"{API_BASE}/compute/v1/instances", headers=headers, json=payload, timeout=30)
        if resp.status_code != 200:
            print(f"  Skipped {region} ({resp.status_code}): {resp.text}", flush=True)
            continue

        inst_id = resp.json().get("resourceId")
        print(f"  Instance ID: {inst_id}", flush=True)
        if not args.wait:
            return

        # Poll until RUNNING; initial state right after POST is STOPPED -> STARTING -> RUNNING.
        seen_starting = False
        for _ in range(90):
            ir = requests.get(f"{API_BASE}/compute/v1/instances/{inst_id}", headers=headers, timeout=30)
            if ir.status_code == 200:
                inst = ir.json()
                st = inst.get("status", {}).get("state", "")
                nis = inst.get("status", {}).get("networkInterfaces", [])
                pub_ip = nis[0].get("publicIpAddress", {}).get("address", "").split("/")[0] if nis else ""
                if st == "STARTING":
                    seen_starting = True
                if st == "RUNNING" and pub_ip:
                    priv_hint = ssh_private_key_hint(str(ssh_pub_path))
                    result = {
                        "instanceId": inst_id,
                        "name": vm_name,
                        "region": region,
                        "projectId": pid,
                        "platform": platform,
                        "preset": preset_name,
                        "spotPriceUsdPerHr": price,
                        "diskType": disk_type,
                        "diskSizeGib": disk_gb,
                        "state": st,
                        "publicIp": pub_ip,
                        "sshUser": ssh_user,
                        "sshCommand": f'ssh -i "{priv_hint}" {ssh_user}@{pub_ip}',
                    }
                    print(json.dumps(result, indent=2), flush=True)
                    return
                if st in ("ERROR", "DELETING") or (seen_starting and st == "STOPPED"):
                    print(f"  Instance failed (state={st}); cleaning up...", flush=True)
                    requests.delete(f"{API_BASE}/compute/v1/instances/{inst_id}", headers=headers, timeout=30)
                    break
            elif ir.status_code == 404:
                print("  Instance disappeared during creation.", flush=True)
                break
            time.sleep(3)
        else:
            raise SystemExit(f"Timed out waiting for {inst_id} to reach RUNNING.")

    raise SystemExit("Failed to create VM in all candidate regions.")


def cmd_delete(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    headers = get_auth_headers(env)
    inst_id = args.instance_id
    resp = requests.delete(f"{API_BASE}/compute/v1/instances/{inst_id}", headers=headers, timeout=30)
    if resp.status_code == 404:
        print(f"Instance {inst_id} already deleted (404).")
        return
    if resp.status_code != 200:
        raise SystemExit(f"DELETE failed ({resp.status_code}): {resp.text}")
    print(f"Delete requested for {inst_id}.", flush=True)
    if not args.wait:
        return
    for _ in range(60):
        chk = requests.get(f"{API_BASE}/compute/v1/instances/{inst_id}", headers=headers, timeout=30)
        if chk.status_code == 404:
            print(f"Confirmed {inst_id} deleted (404).", flush=True)
            return
        st = chk.json().get("status", {}).get("state", "")
        if st != "DELETING":
            # If it was still STARTING when first DELETE arrived, re-issue DELETE
            requests.delete(f"{API_BASE}/compute/v1/instances/{inst_id}", headers=headers, timeout=30)
        time.sleep(2)
    raise SystemExit(f"Timed out waiting for {inst_id} deletion.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nebius VM manager using .env credentials")
    parser.add_argument("--env-file", default=None, help="Path to .env (default: auto-discover)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sp = sub.add_parser("spot-prices", help="List live public spot prices (sorted cheapest first)")
    p_sp.add_argument("--gpu", default=None, help="Filter by GPU/platform substring (e.g. rtx6000, h100, h200, b200)")
    p_sp.add_argument("--json", action="store_true")
    p_sp.set_defaults(func=cmd_spot_prices)

    p_ls = sub.add_parser("list", help="List VMs across all regional projects")
    p_ls.add_argument("--region", default=None)
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=cmd_list)

    p_cr = sub.add_parser("create", help="Create a lowest-price spot (or on-demand) GPU VM")
    p_cr.add_argument("--gpu", default="rtx6000", help="GPU substring filter (default: rtx6000)")
    p_cr.add_argument("--gpus", type=int, default=1, help="GPU count (default: 1)")
    p_cr.add_argument("--region", default=None, help="Pin to a specific region (default: cheapest spot)")
    p_cr.add_argument("--disk-type", default="nrd", help="nrd (NETWORK_SSD_NON_REPLICATED), ssd, m3, hdd (default: nrd)")
    p_cr.add_argument("--disk-gb", type=int, default=1023, help="Boot disk size in GiB (default: 1023; NRD rounds up to 93 GiB multiple)")
    p_cr.add_argument("--image", default="ubuntu24.04-cuda13.0", help="Boot image family (default: ubuntu24.04-cuda13.0)")
    p_cr.add_argument("--name", default=None, help="Instance name (default: spot-<gpu>-<MMDD-HHMM>)")
    p_cr.add_argument("--ssh-user", default=None, help="SSH username (default: NEBIUS_SSH_USER or ubuntu)")
    p_cr.add_argument("--on-demand", action="store_true", help="Create regular on-demand VM instead of preemptible spot")
    p_cr.add_argument("--no-wait", dest="wait", action="store_false", default=True)
    p_cr.set_defaults(func=cmd_create)

    p_rm = sub.add_parser("delete", help="Delete a VM (and its managed boot disk)")
    p_rm.add_argument("instance_id", help="computeinstance-... ID")
    p_rm.add_argument("--no-wait", dest="wait", action="store_false", default=True)
    p_rm.set_defaults(func=cmd_delete)

    p_bs = sub.add_parser("bootstrap", help="Clone repo, upload .env, launch run_h3.sh in tmux, and wait for tunnel URL")
    p_bs.add_argument("target", help="computeinstance-... ID or public IP address")
    p_bs.add_argument("--repo", default="https://github.com/keboqi/minimax-h3", help="Git repo URL to clone")
    p_bs.add_argument("--dir", default="minimax-h3", help="Remote directory name under $HOME (default: minimax-h3)")
    p_bs.add_argument("--launch-cmd", default="GRADIO_SHARE=false bash run_h3.sh", help="Command to run in tmux")
    p_bs.add_argument("--tmux-session", default="h3", help="tmux session name (default: h3)")
    p_bs.add_argument("--ssh-user", default=None, help="SSH username (default: NEBIUS_SSH_USER or ubuntu)")
    p_bs.add_argument("--timeout", type=int, default=900, help="Seconds to wait for tunnel URL + ComfyUI (default: 900)")
    p_bs.add_argument("--no-wait-comfy", action="store_true", help="Return as soon as Cloudflare tunnel URL appears")
    p_bs.add_argument("--no-wait", dest="wait", action="store_false", default=True)
    p_bs.set_defaults(func=cmd_bootstrap)

    p_gen = sub.add_parser("generate", help="Trigger remote GPU generation on a Studio URL and poll until done")
    p_gen.add_argument("--url", required=True, help="Running Studio URL (e.g. Cloudflare tunnel URL)")
    p_gen.add_argument("--kind", choices=["storyboard", "soundstage"], required=True)
    p_gen.add_argument("--project", required=True, help="Project name (or storyboard ID)")
    p_gen.add_argument("--scene-id", default=None, help="Storyboard: generate only this scene ID (default: remaining)")
    p_gen.add_argument("--subtitles", action="store_true", help="Storyboard: also run GPU ASR subtitles after generating")
    p_gen.add_argument("--soundstage-action", choices=["auto", "speak"], default="auto", help="Soundstage endpoint (default: auto)")
    p_gen.add_argument("--poll-interval", type=float, default=5.0, help="Polling interval in seconds (default: 5)")
    p_gen.add_argument("--timeout", type=float, default=3600.0, help="Max wait in seconds (default: 3600)")
    p_gen.set_defaults(func=cmd_generate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
