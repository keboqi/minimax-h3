"""Gemini REST client: API keys, temporary file uploads and generateContent."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator

import requests

from h3_app.catalog import GEMINI_API_ROOT
from h3_app.errors import H3Error

from . import media_type

# A retry needs at least this much of the call's time budget left to be worth sending.
MIN_RETRY_SECONDS = 10.0

_session_lock = threading.Lock()
_session_keys: dict[str, str] = {}
_current_owner: ContextVar[str | None] = ContextVar("h3_gemini_owner", default=None)


@contextmanager
def owner_context(owner: str | None) -> Iterator[None]:
    """Bind the active browser/job owner so session-scoped Gemini keys resolve downstream."""
    normalized = str(owner or "").strip() or None
    previous = _current_owner.get()
    token = _current_owner.set(normalized)
    try:
        yield
    finally:
        try:
            _current_owner.reset(token)
        except ValueError:
            # Streaming generators may close in another worker thread's Context.
            _current_owner.set(previous)


def current_owner() -> str | None:
    """Return the active owner bound in this thread/request context, if any."""
    owner = _current_owner.get()
    if owner:
        return owner
    from h3_app.jobs import CURRENT_JOB

    job = CURRENT_JOB.get()
    return (str(job.owner).strip() or None) if job and job.owner else None


def mask_key(key: str) -> str:
    """Return a non-recoverable masked representation for status UI."""
    cleaned = str(key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) >= 10:
        return f"{cleaned[:4]}…{cleaned[-4:]}"
    return "••••"


def set_session_key(owner: str, key: str | None) -> None:
    """Store an in-memory temporary Gemini key for ``owner`` (never written to disk)."""
    normalized_owner = str(owner or "").strip()
    if not normalized_owner:
        raise H3Error("A valid browser session is required to store a session Gemini key.")
    cleaned = str(key or "").strip()
    with _session_lock:
        if cleaned:
            _session_keys[normalized_owner] = cleaned
        else:
            _session_keys.pop(normalized_owner, None)


def clear_session_key(owner: str) -> None:
    """Remove any in-memory session Gemini key for ``owner``."""
    normalized_owner = str(owner or "").strip()
    if not normalized_owner:
        return
    with _session_lock:
        _session_keys.pop(normalized_owner, None)


def session_key(owner: str | None = None) -> str:
    """Return the in-memory session Gemini key for ``owner`` or the current context."""
    target = str(owner).strip() if owner is not None else (current_owner() or "")
    if not target:
        return ""
    with _session_lock:
        return _session_keys.get(target, "")


FREE_KEY_ENV = "GEMINI_FREE_API_KEY"
LIGHT_MODELS = frozenset({
    "gemini-3.5-flash-lite",
    "gemini-decision-2",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-live-1",
    "gemini-live-duplex-1",
})


def is_light_model(model: str | None) -> bool:
    """True when ``model`` is one of the light Gemini/Gemma/Decision models eligible for GEMINI_FREE_API_KEY."""
    normalized = str(model or "").strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    return normalized in LIGHT_MODELS


def free_env_key() -> str:
    """Return the server's GEMINI_FREE_API_KEY (or lowercase gemini_free_api_key), stripped."""
    return (os.getenv(FREE_KEY_ENV) or os.getenv(FREE_KEY_ENV.lower()) or "").strip()


def env_key(model: str | None = None) -> str:
    """Server env key for ``model``: GEMINI_FREE_API_KEY before GEMINI_API_KEY for light models, else GEMINI_API_KEY."""
    paid = os.getenv("GEMINI_API_KEY", "").strip()
    if is_light_model(model):
        return free_env_key() or paid
    return paid


def resolve_key(temporary_key: str | None = None, model: str | None = None) -> str:
    """Explicit key, else System session key, else env key for ``model`` (free key prioritized for light models)."""
    return str(temporary_key or "").strip() or session_key() or env_key(model)


def session_key_status(owner: str | None = None) -> dict[str, Any]:
    """Non-secret summary of the active Gemini key source for ``owner``."""
    saved = session_key(owner)
    env_set = bool(os.getenv("GEMINI_API_KEY", "").strip())
    free_set = bool(free_env_key())
    if saved:
        active_source = "session"
    elif env_set:
        active_source = "env"
    elif free_set:
        active_source = "free_env"
    else:
        active_source = "none"
    return {
        "session_set": bool(saved),
        "env_set": env_set,
        "free_env_set": free_set,
        "active_source": active_source,
        "masked": mask_key(saved) if saved else "",
    }


def api_key(temporary_key: str | None = None, model: str | None = None) -> str:
    """An explicit key, else this session's System key, else GEMINI_FREE_API_KEY (for light models) / GEMINI_API_KEY."""
    key = resolve_key(temporary_key, model)
    if not key:
        if is_light_model(model):
            raise H3Error(
                "Set GEMINI_FREE_API_KEY or GEMINI_API_KEY in the server environment "
                "or enter a temporary Gemini API key in System."
            )
        raise H3Error(
            "Set GEMINI_API_KEY in the server environment or enter a temporary "
            "Gemini API key in System."
        )
    return key


def error(response: requests.Response, action: str) -> H3Error:
    try:
        payload = response.json()
        detail = payload.get("error", {}).get("message") or response.text
    except (ValueError, AttributeError):
        detail = response.text
    detail = re.sub(r"\s+", " ", str(detail)).strip()[:800]
    return H3Error(f"Gemini {action} failed (HTTP {response.status_code}): {detail}")


def reply_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    return "".join(str(part.get("text", "")) for part in parts).strip()


def empty_reply_reason(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if candidates:
        return candidates[0].get("finishReason")
    return payload.get("promptFeedback", {}).get("blockReason", "no candidate")


def delete_uploaded_file(key: str, name: str, *, timeout: float = 15.0) -> None:
    """Best-effort delete of a remote Gemini Files API resource by name."""
    cleaned_key = str(key or "").strip()
    cleaned_name = str(name or "").strip()
    if not cleaned_key or not cleaned_name:
        return
    try:
        requests.delete(
            f"{GEMINI_API_ROOT}/v1beta/{cleaned_name}",
            headers={"x-goog-api-key": cleaned_key},
            timeout=timeout,
        )
    except requests.RequestException:
        pass


class Session:
    """One HTTP session. Files uploaded through it are deleted when it closes unless retained."""

    def __init__(self, key: str):
        self.key = key
        self.http = requests.Session()
        self._uploaded: list[str] = []

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc_info) -> None:
        try:
            for name in self._uploaded:
                try:
                    self.http.delete(f"{GEMINI_API_ROOT}/v1beta/{name}",
                                     headers={"x-goog-api-key": self.key}, timeout=30)
                except requests.RequestException:
                    pass
        finally:
            self.http.close()

    def retain(self, name: str) -> None:
        """Transfer deletion ownership of ``name`` out of this Session (e.g. to a TTL cache)."""
        target = str(name or "").strip()
        if target:
            self._uploaded = [item for item in self._uploaded if item != target]

    def upload(self, path: Path) -> dict[str, Any]:
        """Upload ``path`` with the resumable protocol; deleted when the session closes unless retained."""
        mime_type = media_type(path)
        size = path.stat().st_size
        started = self.http.post(
            f"{GEMINI_API_ROOT}/upload/v1beta/files",
            headers={
                "x-goog-api-key": self.key,
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(size),
                "X-Goog-Upload-Header-Content-Type": mime_type,
                "Content-Type": "application/json",
            },
            json={"file": {"displayName": path.name[:512]}},
            timeout=60,
        )
        if not started.ok:
            raise error(started, f"upload initialization for {path.name}")
        upload_url = started.headers.get("x-goog-upload-url")
        if not upload_url:
            raise H3Error(f"Gemini did not return an upload URL for {path.name}.")
        with path.open("rb") as source:
            uploaded = self.http.post(
                upload_url,
                headers={
                    "Content-Length": str(size),
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                    "Content-Type": mime_type,
                },
                data=source,
                timeout=600,
            )
        if not uploaded.ok:
            raise error(uploaded, f"upload for {path.name}")
        file_info = uploaded.json().get("file", {})
        if not file_info.get("name") or not file_info.get("uri"):
            raise H3Error(f"Gemini returned incomplete file metadata for {path.name}.")
        self._uploaded.append(str(file_info["name"]))
        return file_info

    def wait_until_active(self, file_info: dict[str, Any]) -> dict[str, Any]:
        name = str(file_info["name"])
        deadline = time.monotonic() + 600
        while str(file_info.get("state", "ACTIVE")).upper() == "PROCESSING":
            if time.monotonic() >= deadline:
                raise H3Error(f"Gemini timed out while processing {name}.")
            time.sleep(2)
            response = self.http.get(f"{GEMINI_API_ROOT}/v1beta/{name}",
                                     headers={"x-goog-api-key": self.key}, timeout=60)
            if not response.ok:
                raise error(response, f"file status check for {name}")
            file_info = response.json()
        if str(file_info.get("state", "ACTIVE")).upper() == "FAILED":
            detail = file_info.get("error", {}).get("message", "unknown processing error")
            raise H3Error(f"Gemini could not process {name}: {detail}")
        return file_info

    def file_part(self, path: Path) -> dict[str, Any]:
        """Upload ``path``, wait until Gemini can read it and return its ``fileData`` part."""
        file_info = self.wait_until_active(self.upload(path))
        return {"fileData": {"mimeType": file_info.get("mimeType") or media_type(path),
                             "fileUri": file_info["uri"]}}

    def generate(self, model: str, parts: list[dict[str, Any]], *, generation_config: dict[str, Any],
                 system_prompt: str | None = None, timeout: float = 600,
                 action: str = "prompt generation") -> dict[str, Any]:
        """The raw generateContent reply for one user turn, retrying transient 429/5xx spikes.

        ``timeout`` bounds the whole call, retries included, not each attempt.
        """
        body: dict[str, Any] = {"contents": [{"role": "user", "parts": parts}],
                                "generationConfig": generation_config}
        if system_prompt is not None:
            body = {"systemInstruction": {"parts": [{"text": system_prompt}]}, **body}
        deadline = time.monotonic() + timeout
        for attempt in range(3):
            response = self.http.post(
                f"{GEMINI_API_ROOT}/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
                json=body,
                timeout=max(1.0, deadline - time.monotonic()),
            )
            backoff = 1.5 * (attempt + 1)
            if response.ok or response.status_code not in (429, 502, 503, 504) or attempt == 2 \
                    or deadline - time.monotonic() < backoff + MIN_RETRY_SECONDS:
                break
            time.sleep(backoff)
        if not response.ok:
            raise error(response, action)
        return response.json()
