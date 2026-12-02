"""Private Workshop discovery and userspace Tailscale enrollment."""

import atexit
from dataclasses import dataclass
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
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
TAILNET_NETWORKS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
MAGIC_DNS_NAME = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net", re.ASCII)
_lock = Lock()
_client = None
_retry_at = 0.0


@dataclass(frozen=True)
class Peer:
    id: str
    name: str
    url: str


class Tailscale:
    def __init__(self, key: str, *, state: Path | None = None):
        self.directory = TemporaryDirectory(prefix="prism-tailscale-")
        root = Path(self.directory.name)
        self.socket = root / "control.sock"
        self.process = None
        self._peers_lock = Lock()
        self._peers_cache: tuple[float, list[Peer]] | None = None
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self.proxy = f"http://127.0.0.1:{port}"
        try:
            self.process = subprocess.Popen(
                ["tailscaled", "--tun=userspace-networking", f"--socket={self.socket}",
                 f"--state={state or 'mem:'}", f"--outbound-http-proxy-listen=127.0.0.1:{port}"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 5
            while not self.socket.exists():
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    raise H3Error("Tailscale daemon failed to start.")
                time.sleep(0.01)
            if self.status().get("BackendState") != "Running":
                key_path = root / "auth"
                fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(fd, "w") as handle:
                        handle.write(key)
                    self.run("up", f"--auth-key=file:{key_path}", "--accept-dns=false", "--timeout=12s", timeout=15)
                finally:
                    key_path.unlink(missing_ok=True)
        except (OSError, ValueError, subprocess.SubprocessError, H3Error) as exc:
            self.close()
            raise H3Error("Could not connect to Tailscale. Check the installation and enrollment key.") from exc

    def run(self, *args: str, timeout: float = 5) -> str:
        result = subprocess.run(
            ["tailscale", f"--socket={self.socket}", *args], timeout=timeout,
            check=False, capture_output=True, text=True,
        )
        if result.returncode:
            raise H3Error("Tailscale command failed.")
        return result.stdout

    def status(self) -> dict:
        # status can exit nonzero before enrollment, while still returning valid JSON.
        result = subprocess.run(
            ["tailscale", f"--socket={self.socket}", "status", "--json"],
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
        self.run("serve", "--bg", f"--http={PORT}", f"http://127.0.0.1:{port}")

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
                    peers.append(Peer(peer["ID"], peer.get("HostName") or str(ip), f"http://{host}:{PORT}"))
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


def start_workshop(app, state: Path, *, on_ready=None):
    """Serve only transfer routes on a loopback listener exposed to the tailnet."""
    from threading import Thread

    import uvicorn

    key = os.getenv("tailscale_persistent") or os.getenv("TAILSCALE_PERSISTENT")
    if not key:
        return

    def publish():
        connection = None
        try:
            # Bind before handing the socket to Uvicorn so Serve always targets this listener.
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                connection = Tailscale(key, state=state)
                connection.serve(listener.getsockname()[1])
                if on_ready is not None:
                    on_ready()
                server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_keep_alive=60))
                server.run(sockets=[listener])
        except (OSError, subprocess.SubprocessError, H3Error):
            logging.getLogger(__name__).warning("Private Workshop project transfer could not start.")
        finally:
            if connection is not None:
                connection.close()

    Thread(target=publish, name="workshop-tailnet", daemon=True).start()


def http_client_options(proxy: str | None) -> dict:
    if proxy is None:
        return {"follow_redirects": True}
    return {"proxy": proxy, "follow_redirects": False, "trust_env": False}
