"""Private Workshop discovery and userspace Tailscale enrollment."""

import atexit
from dataclasses import dataclass
import importlib.util
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import time

import httpx

from h3_app.errors import H3Error


PORT = 17680
DEFAULT_TAG = "tag:persistent"
_PEERS_CACHE_TTL = 5.0
_EXTRA_BIN_DIRS = ("/usr/local/sbin", "/usr/sbin", "/sbin", "/usr/local/bin", "/usr/bin")
TAILNET_NETWORKS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
MAGIC_DNS_NAME = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net", re.ASCII)
_lock = Lock()
_client = None
_retry_at = 0.0
_logger = logging.getLogger(__name__)


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    extra = os.pathsep.join(_EXTRA_BIN_DIRS)
    return shutil.which(name, path=extra)


def _has_state_file(state: Path | None) -> bool:
    if not isinstance(state, Path):
        return False
    try:
        return state.is_file() and state.stat().st_size > 0
    except OSError:
        return False


def _redact(text: str, secret: str) -> str:
    cleaned = text.strip()
    if secret:
        cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned[:400]


@dataclass(frozen=True)
class Peer:
    id: str
    name: str
    url: str
    direct: bool = False
    relay: str = ""


def _socks5_available() -> bool:
    return importlib.util.find_spec("socksio") is not None


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class Tailscale:
    def __init__(
        self,
        key: str = "",
        *,
        state: Path | None = None,
        hostname: str = "",
        advertise_exit_node: bool = False,
    ):
        key = (key or "").strip()
        hostname = (hostname or "").strip()
        advertise_exit_node = bool(advertise_exit_node)
        extra_flags: list[str] = []
        if hostname:
            extra_flags.append(f"--hostname={hostname}")
        if advertise_exit_node:
            extra_flags.append("--advertise-exit-node")
        self.directory = TemporaryDirectory(prefix="prism-tailscale-")
        root = Path(self.directory.name)
        self.socket = root / "control.sock"
        daemon_log = root / "tailscaled.log"
        self.process = None
        self._peers_lock = Lock()
        self._peers_cache: tuple[float, list[Peer]] | None = None
        self._tailscale_bin = _find_binary("tailscale") or "tailscale"
        tailscaled_bin = _find_binary("tailscaled")
        has_state = _has_state_file(state)
        use_socks5 = _socks5_available()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self.proxy = f"socks5://127.0.0.1:{port}" if use_socks5 else f"http://127.0.0.1:{port}"
        proxy_flag = (
            f"--socks5-server=127.0.0.1:{port}"
            if use_socks5
            else f"--outbound-http-proxy-listen=127.0.0.1:{port}"
        )
        try:
            if not tailscaled_bin or not _find_binary("tailscale"):
                missing = [
                    name for name, path in (("tailscale", _find_binary("tailscale")), ("tailscaled", tailscaled_bin))
                    if not path
                ]
                raise H3Error(f"Tailscale binaries not found: {', '.join(missing)}.")
            if state is not None:
                state.parent.mkdir(parents=True, exist_ok=True)
            with open(daemon_log, "wb") as stderr_handle:
                self.process = subprocess.Popen(
                    [tailscaled_bin, "--tun=userspace-networking", f"--socket={self.socket}",
                     f"--state={state or 'mem:'}", proxy_flag],
                    stdout=subprocess.DEVNULL, stderr=stderr_handle,
                )
            socket_deadline = time.monotonic() + 10
            while not self.socket.exists():
                if self.process.poll() is not None or time.monotonic() >= socket_deadline:
                    raise H3Error(self._daemon_error("Tailscale daemon failed to start.", daemon_log))
                time.sleep(0.01)
            status = self._wait_for_settled_status(
                socket_deadline=socket_deadline,
                settle_timeout=15.0 if has_state else 5.0,
                daemon_log=daemon_log,
            )
            backend_state = status.get("BackendState")
            applied_flags = False
            if backend_state != "Running" and has_state and backend_state != "NeedsLogin":
                # Persisted node state already exists; resume without re-sending a possibly single-use auth key.
                try:
                    self.run("up", "--accept-dns=false", *extra_flags, "--timeout=12s", timeout=15)
                    applied_flags = True
                    backend_state = self.status().get("BackendState")
                except (OSError, ValueError, subprocess.SubprocessError, H3Error) as resume_exc:
                    _logger.warning("Tailscale resume from saved state failed: %s", _redact(str(resume_exc), key))
                    try:
                        backend_state = self.status().get("BackendState")
                    except (OSError, ValueError, subprocess.SubprocessError):
                        backend_state = None
            if backend_state != "Running":
                if not key:
                    raise H3Error(
                        f"Tailscale backend state is {backend_state or 'unknown'} and no enrollment key is configured."
                    )
                key_path = root / "auth"
                fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(fd, "w") as handle:
                        handle.write(key)
                    self.run(
                        "up", f"--auth-key=file:{key_path}", "--accept-dns=false", *extra_flags, "--timeout=12s",
                        timeout=15,
                    )
                    applied_flags = True
                finally:
                    key_path.unlink(missing_ok=True)
            elif extra_flags and not applied_flags:
                self.run("set", *extra_flags, timeout=15)
        except (OSError, ValueError, subprocess.SubprocessError, H3Error) as exc:
            _logger.warning("Tailscale connection failed: %s", _redact(str(exc), key))
            self.close()
            raise H3Error("Could not connect to Tailscale. Check the installation and enrollment key.") from exc

    @staticmethod
    def _daemon_error(prefix: str, daemon_log: Path) -> str:
        try:
            detail = daemon_log.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            detail = ""
        if detail:
            tail = " | ".join(line.strip() for line in detail.splitlines()[-4:] if line.strip())
            if tail:
                return f"{prefix} {tail}"
        return prefix

    def _wait_for_settled_status(
        self,
        *,
        socket_deadline: float,
        settle_timeout: float,
        daemon_log: Path,
    ) -> dict:
        status = None
        while True:
            if self.process.poll() is not None:
                raise H3Error(self._daemon_error("Tailscale daemon exited during startup.", daemon_log))
            try:
                status = self.status()
                break
            except (OSError, ValueError, subprocess.SubprocessError):
                if self.process.poll() is not None or time.monotonic() >= socket_deadline:
                    raise
                time.sleep(0.05)

        settle_deadline = time.monotonic() + settle_timeout
        while status.get("BackendState") in (None, "", "NoState", "Starting"):
            if self.process.poll() is not None:
                raise H3Error(self._daemon_error("Tailscale daemon exited while starting.", daemon_log))
            if time.monotonic() >= settle_deadline:
                break
            time.sleep(0.1)
            try:
                status = self.status()
            except (OSError, ValueError, subprocess.SubprocessError):
                if self.process.poll() is not None:
                    raise H3Error(self._daemon_error("Tailscale daemon exited while starting.", daemon_log))
        return status

    def run(self, *args: str, timeout: float = 5) -> str:
        tailscale_bin = getattr(self, "_tailscale_bin", None) or _find_binary("tailscale") or "tailscale"
        result = subprocess.run(
            [tailscale_bin, f"--socket={self.socket}", *args], timeout=timeout,
            check=False, capture_output=True, text=True,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout or "").strip()
            if detail:
                raise H3Error(f"Tailscale command failed: {detail}")
            raise H3Error("Tailscale command failed.")
        return result.stdout

    def status(self) -> dict:
        tailscale_bin = getattr(self, "_tailscale_bin", None) or _find_binary("tailscale") or "tailscale"
        # status can exit nonzero before enrollment, while still returning valid JSON.
        result = subprocess.run(
            [tailscale_bin, f"--socket={self.socket}", "status", "--json"],
            timeout=5, capture_output=True, text=True,
        )
        return json.loads(result.stdout)

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.directory.cleanup()

    def serve(self, port: int) -> None:
        # Clear any legacy --http=PORT serve config persisted in state before switching to raw TCP forwarding.
        try:
            self.run("serve", "reset", timeout=10)
        except (OSError, subprocess.SubprocessError, H3Error):
            pass
        self.run("serve", "--bg", f"--tcp={PORT}", f"tcp://127.0.0.1:{port}", timeout=15)

    def peers(self, *, refresh: bool = False) -> list[Peer]:
        peers_lock = getattr(self, "_peers_lock", None)
        if not refresh and peers_lock is not None:
            with peers_lock:
                cached = getattr(self, "_peers_cache", None)
                if cached is not None and time.monotonic() - cached[0] < _PEERS_CACHE_TTL:
                    return list(cached[1])
        tag = os.getenv("H3_TAILSCALE_WORKSHOP_TAG", DEFAULT_TAG)
        try:
            status = self.status()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise H3Error("Could not read Tailscale peers.") from exc
        peers = []
        for peer in (status.get("Peer") or {}).values():
            if not peer.get("Online") or tag not in (peer.get("Tags") or []) or not peer.get("ID"):
                continue
            for address in peer.get("TailscaleIPs") or ():
                try:
                    ip = ipaddress.ip_address(address)
                except ValueError:
                    continue
                if any(ip in network for network in TAILNET_NETWORKS):
                    dns_name = (peer.get("DNSName") or "").rstrip(".").lower()
                    # Serve's HTTP proxy routes by the request hostname.
                    host = f"[{ip}]" if ip.version == 6 else str(ip)
                    if MAGIC_DNS_NAME.fullmatch(dns_name):
                        host = dns_name
                    peers.append(Peer(
                        peer["ID"],
                        peer.get("HostName") or str(ip),
                        f"http://{host}:{PORT}",
                        direct=bool(peer.get("CurAddr")),
                        relay=str(peer.get("Relay") or ""),
                    ))
                    break
        ordered = sorted(peers, key=lambda peer: (peer.name, peer.id))
        if peers_lock is not None:
            with peers_lock:
                self._peers_cache = (time.monotonic(), ordered)
        return list(ordered)


def client_enabled() -> bool:
    return bool(os.getenv("tailscale_client") or os.getenv("TAILSCALE_CLIENT"))


def client() -> Tailscale:
    global _client, _retry_at
    with _lock:
        if _client is not None and _client.process.poll() is None:
            return _client
        if _client is not None:
            _client.close()
            _client = None
        key = os.getenv("tailscale_client") or os.getenv("TAILSCALE_CLIENT")
        if not key:
            raise H3Error("This instance has no Tailscale client key.")
        if time.monotonic() < _retry_at:
            raise H3Error("Tailscale startup failed. Try again in a moment.")
        try:
            _client = Tailscale(key)
        except H3Error:
            _retry_at = time.monotonic() + 15
            raise
        atexit.register(_client.close)
        return _client


def peer_target(peer_id: str) -> tuple[Peer, str]:
    connection = client()
    for refresh in (False, True):
        for peer in connection.peers(refresh=refresh):
            if peer.id == peer_id:
                return peer, connection.proxy
    raise H3Error("The selected Workshop is no longer reachable on Tailscale.")


def start_workshop(
    app,
    state: Path,
    *,
    on_ready=None,
    hostname: str | None = None,
    advertise_exit_node: bool | None = None,
):
    """Serve only transfer routes on a loopback listener exposed to the tailnet."""
    from threading import Thread

    import uvicorn

    key = (os.getenv("tailscale_persistent") or os.getenv("TAILSCALE_PERSISTENT") or "").strip()
    if not key and not _has_state_file(state):
        return
    resolved_hostname = (
        os.getenv("H3_TAILSCALE_WORKSHOP_HOSTNAME", "") if hostname is None else hostname
    ).strip()
    resolved_exit_node = (
        _env_truthy("H3_TAILSCALE_WORKSHOP_EXIT_NODE", default=False)
        if advertise_exit_node is None
        else bool(advertise_exit_node)
    )

    def commit_ready() -> None:
        if on_ready is None:
            return
        try:
            on_ready()
        except Exception as exc:
            _logger.warning("Could not commit Tailscale Workshop state: %s", _redact(str(exc), key))

    def publish():
        connection = None
        had_state = _has_state_file(state)
        try:
            # Bind before handing the socket to Uvicorn so Serve always targets this listener.
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                ts_kwargs: dict[str, object] = {"state": state}
                if resolved_hostname:
                    ts_kwargs["hostname"] = resolved_hostname
                if resolved_exit_node:
                    ts_kwargs["advertise_exit_node"] = True
                connection = Tailscale(key, **ts_kwargs)
                if not had_state and _has_state_file(state):
                    # Persist the freshly enrolled node key immediately so a single-use key is never lost.
                    commit_ready()
                connection.serve(listener.getsockname()[1])
                commit_ready()
                server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_keep_alive=60))
                server.run(sockets=[listener])
        except (OSError, subprocess.SubprocessError, H3Error) as exc:
            _logger.warning("Private Workshop project transfer could not start: %s", _redact(str(exc), key))
        finally:
            if connection is not None:
                connection.close()

    Thread(target=publish, name="workshop-tailnet", daemon=True).start()


def http_client_options(proxy: str | None) -> dict:
    if proxy is None:
        return {"follow_redirects": True}
    return {"proxy": proxy, "follow_redirects": False, "trust_env": False}
