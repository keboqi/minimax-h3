"""Cloudflare public URLs and bounded tunnel process cleanup."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import urlopen

_share_attempt_lock = threading.Lock()
_share_attempt_seq = 0


class _ShareCancelled(Exception):
    """Internal signal that shutdown was requested during a share attempt."""


def _stop_is_set(stop) -> bool:
    is_set = getattr(stop, "is_set", None)
    return callable(is_set) and is_set() is True


def public_url_settings() -> tuple[bool, bool]:
    """Use Cloudflare by default; an explicit Gradio Share opt-in replaces it."""
    truthy = {"1", "true", "yes", "on"}
    share = os.getenv("GRADIO_SHARE", "false").strip().lower() in truthy
    cloudflare = os.getenv(
        "ENABLE_CLOUDFLARE_TUNNEL", "false" if share else "true"
    ).strip().lower() in truthy
    return cloudflare, share


def _run_share_attempt(setup, timeout: float | None, *, stop=None):
    """Run one Gradio Share tunnel setup with a hard timeout against a stalled frpc read."""
    global _share_attempt_seq
    if _stop_is_set(stop):
        raise _ShareCancelled()
    if timeout is None or timeout <= 0:
        return setup()
    current_tunnels = None
    seen_ids: set[int] = set()
    try:
        from gradio import tunneling as gradio_tunneling

        tunnels = getattr(gradio_tunneling, "CURRENT_TUNNELS", None)
        if isinstance(tunnels, list):
            current_tunnels = tunnels
            seen_ids = {id(tunnel) for tunnel in list(tunnels)}
    except Exception:
        current_tunnels = None

    with _share_attempt_lock:
        _share_attempt_seq += 1
        my_seq = _share_attempt_seq

    done = threading.Event()
    state_lock = threading.Lock()
    aborted = False
    result: list[object] = []
    error: list[BaseException] = []

    def kill_new_tunnels(url: object = None, *, any_new: bool = False) -> None:
        if current_tunnels is None:
            return
        to_kill = []
        with state_lock:
            for tunnel in list(current_tunnels):
                tid = id(tunnel)
                if tid in seen_ids:
                    continue
                if any_new or (isinstance(url, str) and getattr(tunnel, "url", None) == url):
                    seen_ids.add(tid)
                    to_kill.append(tunnel)
        for tunnel in to_kill:
            try:
                tunnel.kill()
            except Exception:
                pass

    def runner() -> None:
        outcome = None
        try:
            outcome = setup()
            with state_lock:
                if not aborted:
                    result.append(outcome)
                    return
        except BaseException as exc:
            with state_lock:
                if not aborted:
                    error.append(exc)
                    return
        finally:
            done.set()
        with _share_attempt_lock:
            is_latest = _share_attempt_seq == my_seq
        kill_new_tunnels(outcome, any_new=is_latest)

    threading.Thread(target=runner, name="gradio-share-setup", daemon=True).start()
    deadline = time.monotonic() + timeout
    while not done.is_set():
        if _stop_is_set(stop):
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        done.wait(min(0.05, remaining))

    cancelled = False
    timed_out = False
    with state_lock:
        if not done.is_set():
            aborted = True
            cancelled = _stop_is_set(stop)
            timed_out = not cancelled
    if cancelled or timed_out:
        kill_new_tunnels(any_new=True)
        if cancelled:
            raise _ShareCancelled()
        raise TimeoutError(f"Gradio share tunnel timed out after {timeout:g}s")
    if error:
        raise error[0]
    return result[0]


def start_gradio_share(
    setup,
    *,
    stop,
    attempts: int = 3,
    delays=(5, 15),
    attempt_timeout: float | None = 45.0,
) -> str | None:
    """Open a Gradio Share link, retrying while its relay refuses connections.

    The share relay is sometimes briefly unreachable, from Colab especially.
    Returns None once every attempt fails, or as soon as ``stop`` is set while
    waiting or attempting to connect, so the caller can fall back or shut down.
    """
    for attempt in range(1, attempts + 1):
        if _stop_is_set(stop):
            return None
        print(f"[h3-ui] Creating Gradio share link (attempt {attempt} of {attempts})...", flush=True)
        try:
            url = _run_share_attempt(setup, attempt_timeout, stop=stop)
        except _ShareCancelled:
            return None
        except Exception as exc:
            reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            print(f"[h3-ui] Gradio share link attempt {attempt} of {attempts} failed: {reason}", flush=True)
        else:
            print(f"[h3-ui] Public Gradio URL: {url}", flush=True)
            return url
        if attempt < attempts and stop.wait(delays[min(attempt, len(delays)) - 1]):
            return None
    return None


def cloudflared_binary(cache_dir: Path) -> str:
    installed = shutil.which("cloudflared")
    if installed:
        return installed
    system = platform.system().lower()
    machine = platform.machine().lower()
    architecture = {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine)
    if (
        system not in {"linux", "windows"}
        or architecture is None
        or (system == "windows" and architecture != "amd64")
    ):
        raise RuntimeError("Install cloudflared on PATH for this platform")
    suffix = ".exe" if system == "windows" else ""
    binary = cache_dir / f"cloudflared-{system}-{architecture}{suffix}"
    if not binary.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = binary.with_suffix(".partial")
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/{binary.name}"
        print("[h3-ui] Downloading cloudflared...", flush=True)
        try:
            with urlopen(url, timeout=120) as response, temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
            temporary.chmod(0o755)
            os.replace(temporary, binary)
        finally:
            temporary.unlink(missing_ok=True)
    return str(binary)


def stop_cloudflare(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
    else:
        proc.wait()


def drain_cloudflare_logs(proc: subprocess.Popen) -> None:
    """Keep draining both streams after announcing the public URL once."""
    announced = False
    last_line = "No startup output received"
    with proc.stdout:
        for line in proc.stdout:
            last_line = line.strip() or last_line
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if match and not announced:
                announced = True
                url = match.group(0)
                print(f"[h3-ui] Public Cloudflare URL: {url}", flush=True)
                print(f"[h3-ui] ComfyUI Editor Proxy: {url}/comfyui/", flush=True)
    if not announced:
        print(f"[h3-ui] Cloudflare exited without a public URL: {last_line}", flush=True)


def launch_cloudflare(port: int, *, cache_dir: Path) -> subprocess.Popen | None:
    proc = None
    try:
        binary = cloudflared_binary(cache_dir)
        proc = subprocess.Popen(
            [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
        )
        threading.Thread(target=drain_cloudflare_logs, args=(proc,), daemon=True).start()
        return proc
    except (KeyboardInterrupt, SystemExit):
        stop_cloudflare(proc)
        raise
    except Exception as exc:
        stop_cloudflare(proc)
        print(f"[h3-ui] Could not create Cloudflare URL: {exc}", flush=True)
        return None
