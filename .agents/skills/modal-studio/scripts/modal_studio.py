#!/usr/bin/env python3
"""Manage already-deployed Prism Modal Studio GPU runs using .env MODAL_PROFILE.

Required .env keys:
  MODAL_PROFILE               Modal profile/workspace name (fixed URL prefix)

Optional .env keys:
  H3_MODAL_APP_NAME           Studio Modal app name (default: minimax-h3)
  H3_MODAL_STUDIO_LABEL       Studio web_server label (default: h3)
  H3_MODAL_WORKSHOP_APP_NAME  Workshop Modal app name (default: minimax-h3-workshop)
  H3_MODAL_WORKSHOP_LABEL     Workshop web_server label (default: workshop-cpu)
  H3_WORKSHOP_API_KEY         Optional X-API-Key header
  MODAL_KEY / MODAL_SECRET    Optional Modal Proxy-Auth headers
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests


DEFAULT_STUDIO_APP = "minimax-h3"
DEFAULT_STUDIO_LABEL = "h3"
DEFAULT_WORKSHOP_APP = "minimax-h3-workshop"
DEFAULT_WORKSHOP_LABEL = "workshop-cpu"

_TRANSIENT_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504}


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


def resolve_profile(env: dict[str, str], explicit: str | None = None) -> str:
    profile = str(explicit or env.get("MODAL_PROFILE") or "").strip()
    if not profile:
        raise SystemExit("Missing MODAL_PROFILE in .env (or pass --profile).")
    return profile


def format_modal_urls(env: dict[str, str], profile: str | None = None) -> dict[str, str]:
    prof = resolve_profile(env, profile)
    host_prefix = prof.lower()
    studio_app = str(env.get("H3_MODAL_APP_NAME") or DEFAULT_STUDIO_APP).strip()
    studio_label = str(env.get("H3_MODAL_STUDIO_LABEL") or DEFAULT_STUDIO_LABEL).strip()
    workshop_app = str(env.get("H3_MODAL_WORKSHOP_APP_NAME") or DEFAULT_WORKSHOP_APP).strip()
    workshop_label = str(env.get("H3_MODAL_WORKSHOP_LABEL") or DEFAULT_WORKSHOP_LABEL).strip()
    return {
        "profile": prof,
        "studioApp": studio_app,
        "studioUrl": f"https://{host_prefix}--{studio_label}.modal.run",
        "workshopApp": workshop_app,
        "workshopUrl": f"https://{host_prefix}--{workshop_label}.modal.run",
    }


def _auth_headers(
    env: dict[str, str],
    api_key: str | None = None,
    modal_key: str | None = None,
    modal_secret: str | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    key = str(env.get("H3_WORKSHOP_API_KEY", "") if api_key is None else api_key).strip()
    if key:
        headers["X-API-Key"] = key
    mk = str(env.get("MODAL_KEY", "") if modal_key is None else modal_key).strip()
    ms = str(env.get("MODAL_SECRET", "") if modal_secret is None else modal_secret).strip()
    if mk and ms:
        headers["Modal-Key"] = mk
        headers["Modal-Secret"] = ms
    return headers


def _modal_cli_env(env: dict[str, str], profile: str) -> dict[str, str]:
    cli_env = dict(env)
    cli_env["MODAL_PROFILE"] = profile
    return cli_env


def _run_modal_cli(args: list[str], env: dict[str, str], profile: str) -> str:
    cmd = ["modal", *args]
    res = subprocess.run(cmd, env=_modal_cli_env(env, profile), capture_output=True, text=True)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise SystemExit(f"Modal CLI failed (`{' '.join(cmd)}`, rc={res.returncode}): {detail}")
    return res.stdout


def list_apps(env: dict[str, str], profile: str) -> list[dict]:
    out = _run_modal_cli(["app", "list", "--json"], env, profile)
    data = json.loads(out or "[]")
    return data if isinstance(data, list) else []


def list_containers(env: dict[str, str], profile: str, app_name: str | None = None) -> list[dict]:
    out = _run_modal_cli(["container", "list", "--json"], env, profile)
    data = json.loads(out or "[]")
    rows = data if isinstance(data, list) else []
    if app_name:
        target = app_name.strip().lower()
        rows = [
            r for r in rows
            if str(r.get("app_name") or r.get("description") or "").strip().lower() == target
        ]
    return rows


def resolve_live_urls(env: dict[str, str], profile: str) -> dict[str, str | None]:
    """Query deployed Modal web URLs via the Modal SDK without waking containers."""
    info = format_modal_urls(env, profile)
    code = (
        "import json, modal\n"
        "out = {}\n"
        f"try:\n    out['studioUrl'] = modal.Cls.from_name({info['studioApp']!r}, 'H3Service')().serve.get_web_url()\n"
        "except Exception:\n    out['studioUrl'] = None\n"
        f"try:\n    out['workshopUrl'] = modal.Function.from_name({info['workshopApp']!r}, 'workshop').get_web_url()\n"
        "except Exception:\n    out['workshopUrl'] = None\n"
        "print(json.dumps(out))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=_modal_cli_env(env, profile),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise SystemExit(f"Failed to resolve Modal web URLs: {detail}")
    return json.loads(res.stdout.strip() or "{}")


def wait_for_studio_ready(
    session: requests.Session,
    base_url: str,
    headers: dict[str, str],
    timeout: float = 600.0,
    poll_interval: float = 5.0,
) -> dict:
    """Poll /storyboard/api/boot until Modal Studio wakes from cold start / GPU snapshot."""
    base = base_url.rstrip("/")
    started = time.monotonic()
    deadline = started + max(1.0, float(timeout))
    last_err = ""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SystemExit(
                f"Timed out waiting for Modal Studio at {base} after {int(timeout)}s"
                + (f" (last error: {last_err})" if last_err else "")
            )
        req_timeout = min(120.0, max(5.0, remaining))
        try:
            resp = session.get(f"{base}/storyboard/api/boot", headers=headers, timeout=req_timeout)
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and "boards" in payload:
                    return {
                        "boot": payload,
                        "elapsedSeconds": round(time.monotonic() - started, 2),
                    }
                last_err = "unexpected boot payload"
            elif resp.status_code in _TRANSIENT_HTTP_STATUSES:
                last_err = f"HTTP {resp.status_code}"
            else:
                resp.raise_for_status()
        except requests.RequestException as exc:
            last_err = str(exc)
        if time.monotonic() >= deadline:
            continue
        time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))


def _run_job(
    session: requests.Session,
    args: argparse.Namespace,
    headers: dict[str, str],
    path: str,
    action: str,
    body: dict,
    query: str = "",
) -> dict:
    """Submit once. Only a matching Studio run with a completed status may advance."""
    response = session.post(f"{path}/{action}{query}", json=body, headers=headers, timeout=60)
    response.raise_for_status()
    run_id = (response.json().get("run") or {}).get("id")
    if not run_id:
        raise SystemExit("Studio did not acknowledge a run ID. Inspect Studio before retrying.")
    print(f"Started {action} run {run_id}", flush=True)
    deadline = time.monotonic() + args.timeout
    last_status = None
    while time.monotonic() < deadline:
        response = session.get(f"{path}/run{query}", headers=headers, timeout=30)
        response.raise_for_status()
        run = response.json().get("run") or {}
        if run.get("id") != run_id:
            raise SystemExit(f"Lost run {run_id} (received {run.get('id')}). Check Studio before retrying.")
        status = str(run.get("status") or "").strip()
        if status != last_status:
            print(f"  {status}", flush=True)
            last_status = status
        if run.get("error"):
            raise SystemExit(f"Remote generation error: {run['error']}")
        if run.get("stop_requested"):
            raise SystemExit(f"Stop requested for {run_id}. Inspect Studio before retrying.")
        if run.get("active") is False:
            if action == "subtitles":
                complete = status in {
                    "Subtitle analysis finished for the storyboard.",
                    "The takes in use have already been analyzed.",
                }
            elif action == "generate":
                complete = (
                    bool(re.fullmatch(r"Scene \d+ (generated|prepared)\.", status))
                    or status == "Nothing to generate. All selected scenes are done."
                    or (
                        status.startswith("Generated the remaining scenes.")
                        and "need input" not in status
                        and "needs input" not in status
                    )
                )
            else:
                complete = status == "Done."
            if not complete:
                raise SystemExit(f"Run {run_id} incomplete: {status}")
            return run
        time.sleep(args.poll_interval)
    raise SystemExit(f"Timed out waiting for {run_id}. Check Studio before retrying.")


def cmd_urls(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    info = format_modal_urls(env, args.profile)
    if args.resolve:
        live = resolve_live_urls(env, info["profile"])
        info["resolved"] = live
        if live.get("studioUrl"):
            info["studioUrl"] = live["studioUrl"]
        if live.get("workshopUrl"):
            info["workshopUrl"] = live["workshopUrl"]
    if args.json:
        print(json.dumps(info, indent=2))
        return
    print(f"Profile:  {info['profile']}")
    print(f"Studio:   {info['studioUrl']}  (app: {info['studioApp']})")
    print(f"Workshop: {info['workshopUrl']}  (app: {info['workshopApp']})")


def cmd_status(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    info = format_modal_urls(env, args.profile)
    profile = info["profile"]
    apps = list_apps(env, profile)
    containers = list_containers(env, profile)
    if not args.all:
        known = {info["studioApp"].lower(), info["workshopApp"].lower()}
        apps = [a for a in apps if str(a.get("description") or "").strip().lower() in known]
        containers = [c for c in containers if str(c.get("app_name") or "").strip().lower() in known]
    payload = {
        **info,
        "apps": apps,
        "containers": containers,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print(f"Profile:  {info['profile']}")
    print(f"Studio:   {info['studioUrl']}  (app: {info['studioApp']})")
    print(f"Workshop: {info['workshopUrl']}  (app: {info['workshopApp']})")
    print("\nDeployed apps:")
    if not apps:
        print("  (none)")
    for a in apps:
        print(f"  {a.get('description', '')}  id={a.get('app_id', '')}  state={a.get('state', '')}  tasks={a.get('tasks', '')}")
    print("\nRunning containers:")
    if not containers:
        print("  (none)")
    for c in containers:
        print(f"  {c.get('container_id', '')}  app={c.get('app_name', '')}  started={c.get('start_time', '')}")


def cmd_wake(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    info = format_modal_urls(env, args.profile)
    url = (args.url or info["studioUrl"]).rstrip("/")
    headers = _auth_headers(env, args.api_key, args.modal_key, args.modal_secret)
    print(f"Waiting for Modal Studio at {url}...", flush=True)
    with requests.Session() as session:
        ready = wait_for_studio_ready(
            session,
            url,
            headers=headers,
            timeout=args.timeout,
            poll_interval=args.poll_interval,
        )
    containers = list_containers(env, info["profile"], app_name=info["studioApp"])
    result = {
        "profile": info["profile"],
        "studioApp": info["studioApp"],
        "studioUrl": url,
        "ready": True,
        "elapsedSeconds": ready["elapsedSeconds"],
        "containerIds": [c.get("container_id") for c in containers if c.get("container_id")],
    }
    print(json.dumps(result, indent=2), flush=True)


def cmd_generate(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    info = format_modal_urls(env, args.profile)
    base = (args.url or info["studioUrl"]).rstrip("/")
    headers = _auth_headers(env, args.api_key, args.modal_key, args.modal_secret)
    result: dict = {
        "kind": args.kind,
        "project": args.project,
        "studioUrl": base,
    }
    with requests.Session() as session:
        if args.kind == "storyboard":
            if args.stages or args.soundstage_action:
                raise SystemExit("Soundstage options require --kind soundstage.")
            ready = wait_for_studio_ready(
                session,
                base,
                headers=headers,
                timeout=args.wake_timeout,
                poll_interval=args.poll_interval,
            )
            boards = ready["boot"].get("boards", [])
            matches = [b for b in boards if b.get("id") == args.project] or [
                b for b in boards if b.get("name") == args.project
            ]
            if len(matches) != 1:
                raise SystemExit(
                    f"Expected one matching storyboard, found {len(matches)}. Check the board ID."
                )
            result["boardId"] = matches[0]["id"]
            path = f"{base}/storyboard/api/boards/{result['boardId']}"
            scope = {"scene_id": args.scene_id} if args.scene_id else {}
            result["run"] = _run_job(
                session,
                args,
                headers,
                path,
                "generate",
                {"action": "scene" if scope else "remaining", **scope},
            )
            if args.subtitles:
                result["subtitles"] = _run_job(
                    session,
                    args,
                    headers,
                    path,
                    "subtitles",
                    {"force": False, **scope},
                )
        else:
            if args.scene_id or args.subtitles:
                raise SystemExit("Scene and subtitle options require --kind storyboard.")
            action = args.soundstage_action or "auto"
            if args.stages and action != "auto":
                raise SystemExit("--stages applies to Soundstage Auto only.")
            wait_for_studio_ready(
                session,
                base,
                headers=headers,
                timeout=args.wake_timeout,
                poll_interval=args.poll_interval,
            )
            body = {"action": "generate"} if action == "speak" else {}
            if args.stages:
                body = {
                    "stages": args.stages,
                    "illustrate": "illustrate" in args.stages,
                    "vfx_layers": "vfx_layers" in args.stages,
                }
            result["run"] = _run_job(
                session,
                args,
                headers,
                f"{base}/soundstage/api",
                action,
                body,
                "?name=" + quote(args.project, safe=""),
            )
    print(json.dumps(result, indent=2), flush=True)


def cmd_stop(args: argparse.Namespace) -> None:
    env = load_env(find_dotenv(args.env_file))
    info = format_modal_urls(env, args.profile)
    profile = info["profile"]
    target_app = args.app or info["studioApp"]

    if args.container_id:
        targets = list(args.container_id)
    else:
        running = list_containers(env, profile, app_name=target_app)
        targets = [c["container_id"] for c in running if c.get("container_id")]

    if not targets:
        print(json.dumps({
            "profile": profile,
            "app": target_app,
            "stopped": [],
            "remaining": [],
            "message": f"No running containers for {target_app}.",
        }, indent=2))
        return

    stopped = []
    for cid in targets:
        stop_args = ["container", "stop", cid, "--yes"]
        if args.graceful:
            stop_args.append("--graceful")
        _run_modal_cli(stop_args, env, profile)
        stopped.append(cid)

    remaining: list[str] = []
    if args.wait:
        deadline = time.monotonic() + float(args.timeout)
        while time.monotonic() < deadline:
            cur = list_containers(env, profile, app_name=None if args.container_id else target_app)
            cur_ids = {c.get("container_id") for c in cur if c.get("container_id")}
            remaining = [cid for cid in stopped if cid in cur_ids]
            if not remaining:
                break
            time.sleep(2)
        if remaining:
            raise SystemExit(
                f"Timed out waiting for Modal container(s) to terminate: {', '.join(remaining)}"
            )

    print(json.dumps({
        "profile": profile,
        "app": target_app,
        "stopped": stopped,
        "remaining": remaining,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage already-deployed Prism Modal Studio runs")
    parser.add_argument("--env-file", default=None, help="Path to .env (default: auto-discover)")
    parser.add_argument("--profile", default=None, help="Override MODAL_PROFILE from .env")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_urls = sub.add_parser("urls", help="Print fixed-format Modal Studio and Workshop URLs from MODAL_PROFILE")
    p_urls.add_argument("--resolve", action="store_true", help="Also query Modal SDK for deployed web URLs")
    p_urls.add_argument("--json", action="store_true")
    p_urls.set_defaults(func=cmd_urls)

    p_st = sub.add_parser("status", help="Show deployed Modal apps and running containers without waking")
    p_st.add_argument("--all", action="store_true", help="Show all apps/containers in profile, not just Studio/Workshop")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    p_wk = sub.add_parser("wake", help="Wake Modal Studio from cold start / GPU snapshot and wait until ready")
    p_wk.add_argument("--url", default=None, help="Override Studio URL")
    p_wk.add_argument("--api-key", default=None, help="Optional X-API-Key header")
    p_wk.add_argument("--modal-key", default=None, help="Optional Modal-Key proxy auth header")
    p_wk.add_argument("--modal-secret", default=None, help="Optional Modal-Secret proxy auth header")
    p_wk.add_argument("--timeout", type=float, default=600.0, help="Cold-start wait timeout in seconds (default: 600)")
    p_wk.add_argument("--poll-interval", type=float, default=5.0, help="Polling interval in seconds (default: 5)")
    p_wk.set_defaults(func=cmd_wake)

    p_gen = sub.add_parser("generate", help="Trigger GPU generation on Modal Studio and poll until done")
    p_gen.add_argument("--url", default=None, help="Override Studio URL (default: from MODAL_PROFILE)")
    p_gen.add_argument("--kind", choices=["storyboard", "soundstage"], required=True)
    p_gen.add_argument("--project", required=True, help="Project name (or storyboard ID)")
    p_gen.add_argument("--scene-id", default=None, help="Storyboard: generate only this scene ID (default: remaining)")
    p_gen.add_argument("--subtitles", action="store_true", help="Storyboard: also run GPU ASR subtitles after generating")
    p_gen.add_argument("--soundstage-action", choices=["auto", "speak"], help="Soundstage endpoint (default: auto)")
    p_gen.add_argument(
        "--stages",
        nargs="+",
        choices=["prepare", "cast_and_audio", "speech", "illustrate", "vfx_layers"],
        help="Run only these Soundstage Auto stages. Omit prepare to keep the script.",
    )
    p_gen.add_argument("--api-key", default=None, help="Optional X-API-Key header")
    p_gen.add_argument("--modal-key", default=None, help="Optional Modal-Key proxy auth header")
    p_gen.add_argument("--modal-secret", default=None, help="Optional Modal-Secret proxy auth header")
    p_gen.add_argument("--wake-timeout", type=float, default=600.0, help="Cold-start wait timeout in seconds (default: 600)")
    p_gen.add_argument("--poll-interval", type=float, default=5.0, help="Polling interval in seconds (default: 5)")
    p_gen.add_argument("--timeout", type=float, default=3600.0, help="Max generation wait in seconds (default: 3600)")
    p_gen.set_defaults(func=cmd_generate)

    p_stop = sub.add_parser("stop", help="Terminate running Modal Studio container(s) without undeploying the app")
    p_stop.add_argument("--app", default=None, help="Target Modal app name (default: H3_MODAL_APP_NAME / minimax-h3)")
    p_stop.add_argument("--container-id", action="append", default=None, help="Specific container ID(s) to stop")
    p_stop.add_argument("--graceful", action="store_true", help="Pass --graceful to modal container stop")
    p_stop.add_argument("--no-wait", dest="wait", action="store_false", default=True)
    p_stop.add_argument("--timeout", type=float, default=60.0, help="Seconds to wait for container termination (default: 60)")
    p_stop.set_defaults(func=cmd_stop)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
