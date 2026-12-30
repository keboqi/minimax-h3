"""Small transport boundary; callers own policy and presentation."""

from dataclasses import dataclass
from typing import Any

import time
import requests

from .errors import H3Error


@dataclass(frozen=True)
class ComfyClient:
    url: str
    timeout: float = 60
    session: Any = requests

    def get(self, path: str, **kwargs: Any) -> requests.Response:
        response = self.session.get(self.url + path, timeout=kwargs.pop("timeout", self.timeout), **kwargs)
        response.raise_for_status()
        return response

    def post(self, path: str, **kwargs: Any) -> requests.Response:
        response = self.session.post(self.url + path, timeout=kwargs.pop("timeout", self.timeout), **kwargs)
        response.raise_for_status()
        return response

    def websocket_url(self, client_id: str) -> str:
        from urllib.parse import quote, urlsplit, urlunsplit

        parsed = urlsplit(self.url)
        return urlunsplit(
            (
                "wss" if parsed.scheme == "https" else "ws",
                parsed.netloc,
                f"{parsed.path.rstrip('/')}/ws",
                f"clientId={quote(client_id)}",
                "",
            )
        )

    def object_info(self) -> dict:
        return self.get("/object_info").json()

    def unload(self) -> None:
        self.post("/api/free", json={"unload_models": True, "free_memory": True})


def allocator_sample(response) -> list[int]:
    response.raise_for_status()
    devices = response.json()["devices"]
    if not isinstance(devices, list):
        raise ValueError("invalid device list")
    allocations = []
    for device in devices:
        kind = device["type"]
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("invalid device type")
        if kind.strip().lower() == "cpu":
            continue
        value = device["torch_vram_total"]
        if type(value) is not int or value < 0:
            raise ValueError("invalid GPU allocation")
        allocations.append(value)
    if not allocations:
        raise ValueError("no GPU allocation reported")
    return allocations


def verified_release(get, unload, check, *, timeout=60.0, fast_path=False):
    """Acknowledge /free only after two consecutive cleared allocator samples."""
    deadline = time.monotonic() + timeout

    def remaining():
        check()
        left = deadline - time.monotonic()
        if left <= 0:
            raise H3Error(f"ComfyUI VRAM release did not complete within {timeout:g}s: {detail}.")
        return left

    def sample():
        return allocator_sample(get("/system_stats", timeout=min(5.0, remaining())))

    detail = "GPU allocation statistics unavailable"
    errors = (requests.RequestException, ValueError, TypeError, KeyError, AttributeError)
    if fast_path:
        try:
            # Dynamic VRAM can keep weights outside Torch's allocator. A live
            # SDXL VAE reported just 32 MiB while /free reclaimed 192 MiB.
            if max(sample()) == 0:
                remaining()
                return
        except errors as exc:
            raise H3Error(
                "Cannot verify ComfyUI allocation before Tela startup. Retry after checking ComfyUI."
            ) from exc
    try:
        unload(timeout=min(10.0, remaining()))
    except requests.RequestException as exc:
        raise H3Error("ComfyUI rejected or did not acknowledge the release request.") from exc
    cleared = 0
    while True:
        try:
            reserved = sample()
            detail = f"{sum(reserved) / 2**30:.2f} GiB still reserved by ComfyUI"
            cleared = cleared + 1 if max(reserved) <= 256 * 2**20 else 0
        except errors:
            cleared = 0
            detail = "GPU allocation statistics unavailable"
        left = remaining()
        if cleared >= 2:
            return
        time.sleep(min(1.0, left))
