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
_CLOUDFLARE_URL_RE = re.compile(r"https://([a-zA-Z0-9-]+)\.trycloudflare\.com")
_CLOUDFLARE_RESERVED_SUBDOMAINS = frozenset({"api", "login", "www"})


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


def _extract_cloudflare_url(line: str) -> str | None:
    for match in _CLOUDFLARE_URL_RE.finditer(line):
        if match.group(1).lower() not in _CLOUDFLARE_RESERVED_SUBDOMAINS:
            return match.group(0)
    return None


def _announce_cloudflare_url(url: str) -> None:
    print(f"[h3-ui] Public Cloudflare URL: {url}", flush=True)
    print(f"[h3-ui] ComfyUI Editor Proxy: {url}/comfyui/", flush=True)


def _stop_process(proc: subprocess.Popen | None) -> None:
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


def stop_cloudflare(proc: CloudflareTunnel | subprocess.Popen | None) -> None:
    if proc is None:
        return
    if isinstance(proc, CloudflareTunnel):
        proc.stop()
        return
    _stop_process(proc)


def drain_cloudflare_logs(
    proc: subprocess.Popen,
    *,
    on_url=None,
    on_line=None,
    report_missing: bool = True,
) -> str | None:
    """Keep draining both streams after announcing the public URL once."""
    announced = False
    found_url = None
    last_line = "No startup output received"
    stdout = getattr(proc, "stdout", None)
    if stdout is not None:
        with stdout:
            for line in stdout:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
                if on_line is not None:
                    on_line(line)
                if not announced:
                    url = _extract_cloudflare_url(line)
                    if url is not None:
                        if on_url is None:
                            announced = True
                            found_url = url
                            _announce_cloudflare_url(url)
                        elif on_url(url):
                            announced = True
                            found_url = url
    if not announced and report_missing:
        print(f"[h3-ui] Cloudflare exited without a public URL: {last_line}", flush=True)
    return found_url


class CloudflareTunnel:
    """Managed Cloudflare Quick Tunnel that retries until a public URL appears."""

    def __init__(
        self,
        binary: str,
        port: int,
        *,
        stop=None,
        attempts: int = 5,
        delays=(5, 10, 15, 30),
        attempt_timeout: float | None = 30.0,
    ) -> None:
        self._binary = binary
        self._port = port
        self._external_stop = stop
        self._stop = threading.Event()
        self._attempts = max(1, int(attempts))
        self._delays = tuple(delays)
        self._attempt_timeout = attempt_timeout
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._url: str | None = None
        self._stopped = False
        self._finished = False
        self._last_returncode: int | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._supervise, name="cloudflare-tunnel", daemon=True
        )

    def start(self) -> None:
        try:
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    @property
    def url(self) -> str | None:
        with self._lock:
            return self._url

    def wait_for_url(self, timeout: float | None = None) -> str | None:
        self._ready.wait(timeout=timeout)
        return self.url

    def poll(self) -> int | None:
        with self._lock:
            proc = self._proc
            finished = self._finished
            last_returncode = self._last_returncode
        if proc is not None:
            return proc.poll()
        if finished:
            return last_returncode if last_returncode is not None else 1
        return None

    def _is_stopped(self) -> bool:
        return self._stop.is_set() or _stop_is_set(self._external_stop)

    def _wait_backoff(self, delay: float) -> bool:
        if delay <= 0:
            return self._is_stopped()
        deadline = time.monotonic() + delay
        while True:
            if self._is_stopped():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._is_stopped()
            if self._stop.wait(min(0.05, remaining)):
                return True

    def _run_attempt(self) -> tuple[str, str]:
        if self._is_stopped():
            return "stopped", ""
        try:
            proc = subprocess.Popen(
                [
                    self._binary,
                    "tunnel",
                    "--no-autoupdate",
                    "--url",
                    f"http://127.0.0.1:{self._port}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            return "error", reason

        with self._lock:
            if self._stopped or self._is_stopped():
                should_abort = True
            else:
                self._proc = proc
                should_abort = False
        if should_abort:
            _stop_process(proc)
            return "stopped", ""

        attempt_lock = threading.Lock()
        attempt_event = threading.Event()
        reader_done = threading.Event()
        state: dict[str, object] = {
            "claiming": False,
            "announced": False,
            "aborted": False,
            "url": None,
            "last_line": "No startup output received",
        }

        def on_url(url: str) -> bool:
            with attempt_lock:
                if (
                    state["aborted"]
                    or state["claiming"]
                    or state["announced"]
                    or self._is_stopped()
                ):
                    return False
                state["claiming"] = True
            try:
                _announce_cloudflare_url(url)
                with self._lock:
                    self._url = url
                with attempt_lock:
                    state["url"] = url
                    state["announced"] = True
            finally:
                with attempt_lock:
                    state["claiming"] = False
                self._ready.set()
                attempt_event.set()
            return True

        def on_line(line: str) -> None:
            stripped = line.strip()
            if stripped:
                with attempt_lock:
                    state["last_line"] = stripped

        def reader() -> None:
            try:
                drain_cloudflare_logs(
                    proc,
                    on_url=on_url,
                    on_line=on_line,
                    report_missing=False,
                )
            finally:
                reader_done.set()
                attempt_event.set()

        reader_thread = threading.Thread(
            target=reader, name="cloudflare-log-drain", daemon=True
        )
        try:
            reader_thread.start()
        except BaseException:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            _stop_process(proc)
            raise

        deadline = (
            time.monotonic() + self._attempt_timeout
            if self._attempt_timeout is not None and self._attempt_timeout > 0
            else None
        )
        timed_out = False
        while True:
            with attempt_lock:
                if state["announced"]:
                    return "announced", str(state["url"])
                claiming = bool(state["claiming"])
            if not claiming:
                if self._is_stopped() or reader_done.is_set():
                    break
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    wait_slice = min(0.05, remaining)
                else:
                    wait_slice = 0.05
            else:
                wait_slice = 0.05
            attempt_event.wait(wait_slice)

        with attempt_lock:
            if state["announced"]:
                return "announced", str(state["url"])
            state["aborted"] = True
            last_line = str(state["last_line"])

        with self._lock:
            if self._proc is proc:
                self._proc = None
        _stop_process(proc)
        if isinstance(proc.returncode, int):
            with self._lock:
                self._last_returncode = proc.returncode
        reader_thread.join(timeout=2)

        if self._is_stopped():
            return "stopped", ""
        if timed_out:
            if last_line != "No startup output received":
                return "timeout", f"timed out after {self._attempt_timeout:g}s ({last_line})"
            return "timeout", f"timed out after {self._attempt_timeout:g}s"
        return "exited", last_line

    def _supervise(self) -> None:
        try:
            for attempt in range(1, self._attempts + 1):
                if self._is_stopped():
                    return
                outcome, detail = self._run_attempt()
                if outcome in {"announced", "stopped"}:
                    return
                if attempt < self._attempts:
                    delay = (
                        self._delays[min(attempt, len(self._delays)) - 1]
                        if self._delays
                        else 0
                    )
                    print(
                        f"[h3-ui] Cloudflare attempt {attempt} of {self._attempts} "
                        f"did not return a public URL ({detail}); retrying in {delay:g}s...",
                        flush=True,
                    )
                    if self._wait_backoff(delay):
                        return
                elif self._attempts == 1:
                    print(
                        f"[h3-ui] Cloudflare exited without a public URL: {detail}",
                        flush=True,
                    )
                else:
                    print(
                        f"[h3-ui] Cloudflare exited without a public URL after "
                        f"{self._attempts} attempts: {detail}",
                        flush=True,
                    )
        finally:
            with self._lock:
                self._finished = True
            self._ready.set()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._stopped = True
            proc = self._proc
            self._proc = None
        _stop_process(proc)
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=6)
        with self._lock:
            proc = self._proc
            self._proc = None
        _stop_process(proc)


def launch_cloudflare(
    port: int,
    *,
    cache_dir: Path,
    stop=None,
    attempts: int = 5,
    delays=(5, 10, 15, 30),
    attempt_timeout: float | None = 30.0,
) -> CloudflareTunnel | None:
    tunnel = None
    try:
        if _stop_is_set(stop):
            return None
        binary = cloudflared_binary(cache_dir)
        tunnel = CloudflareTunnel(
            binary,
            port,
            stop=stop,
            attempts=attempts,
            delays=delays,
            attempt_timeout=attempt_timeout,
        )
        tunnel.start()
        return tunnel
    except (KeyboardInterrupt, SystemExit):
        stop_cloudflare(tunnel)
        raise
    except Exception as exc:
        stop_cloudflare(tunnel)
        print(f"[h3-ui] Could not create Cloudflare URL: {exc}", flush=True)
        return None
