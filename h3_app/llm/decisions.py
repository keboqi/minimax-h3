"""Gemini Decision: typed yes/no, choice and score questions answered with probabilities.

The Decisions API answers up to 1,000 independent questions about one shared input in a
single request and returns calibrated probabilities instead of text. Every question sees
the whole input but none sees the others, so a batch names in each question which part of
the input it is about.

``decide`` splits a large question set into requests that stay inside the limits, and
retries a failed chunk in halves so one blocked item does not lose the whole batch.
"""

from __future__ import annotations

import atexit
import base64
from collections import OrderedDict, deque
from contextlib import ExitStack
from dataclasses import dataclass
import datetime
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Iterable, Mapping
import wave

import requests
from requests.adapters import HTTPAdapter

from h3_app.catalog import GEMINI_API_ROOT
from h3_app.errors import H3Error

from . import media_type
from .gemini import Session as _GeminiSession, delete_uploaded_file, error, resolve_key, session_key_status

MODEL = "gemini-decision-1"
ENDPOINT = f"{GEMINI_API_ROOT}/v1beta/decisions"
MAX_QUESTIONS = 1000
# Requests are kept well under the 1,000-question ceiling: a smaller batch loses less to one
# failure, and questions about many items in one input are answered more reliably.
DEFAULT_CHUNK = 200
# Inline media is limited to 100 MB per request; base64 grows it by a third.
MAX_INLINE_BYTES = 60 * 1024 * 1024
FILES_API_THRESHOLD_BYTES = 15 * 1024 * 1024
# Multi-chunk batches upgrade earlier so large base64 payloads are not re-sent per chunk.
MULTI_CHUNK_FILES_THRESHOLD_BYTES = 4 * 1024 * 1024
FILE_CACHE_TTL_SECONDS = 25 * 60.0
FILE_CACHE_MAX_ENTRIES = 128
SETTINGS_CACHE_TTL_SECONDS = 5.0
RETRY_STATUS = (429, 500, 502, 503, 504)
# Refused (HTTP 400) requests one ``decide`` call may retry in halves before it gives up.
MAX_REFUSED = 12
MAX_RETRY_AFTER_SECONDS = 60.0

SETTINGS_KEY = "llm.decision"
TIER_FREE = "free"
TIER_PAID = "paid"
TIERS = (TIER_FREE, TIER_PAID)
TIER_LIMITS: dict[str, tuple[int, int]] = {
    TIER_FREE: (200, 50_000),
    TIER_PAID: (1_500, 1_000_000),
}
_VALID_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_http_thread_local = threading.local()


def _get_http_session() -> requests.Session:
    session = getattr(_http_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _http_thread_local.session = session
    return session


def _redact_secret(message: Any, key: str = "") -> str:
    text = str(message or "")
    cleaned_key = str(key or "").strip()
    if cleaned_key:
        text = text.replace(cleaned_key, "[redacted]")
    return re.sub(r"AIza[A-Za-z0-9_-]{8,}", "[redacted]", text)


@dataclass(frozen=True)
class DecisionSettings:
    """Persisted Gemini Decision toggle and API rate-limit tier."""

    enabled: bool = True
    tier: str = TIER_FREE


def _normalize_tier(raw: Any, default: str = TIER_FREE) -> str:
    value = str(raw or "").strip().lower()
    return value if value in TIERS else default


_settings_lock = threading.Lock()
_settings_cache: tuple[int, float, DecisionSettings] | None = None


def _invalidate_settings_cache() -> None:
    global _settings_cache
    with _settings_lock:
        _settings_cache = None


def _resolve_store(store=None):
    if store is not None:
        return store
    try:
        from h3_app.jobs import JOBS

        return JOBS.store
    except Exception:
        return None


def load_decision_settings(store=None) -> DecisionSettings:
    """Load persisted Decision settings from WorkspaceStore (defaulting to enabled + free tier)."""
    global _settings_cache
    target = _resolve_store(store)
    if target is None or not hasattr(target, "get_setting"):
        return DecisionSettings()
    store_id = id(target)
    now = time.monotonic()
    with _settings_lock:
        cached = _settings_cache
        if cached is not None and cached[0] == store_id and (now - cached[1]) < SETTINGS_CACHE_TTL_SECONDS:
            return cached[2]
    try:
        raw = target.get_setting(SETTINGS_KEY)
        if not raw:
            resolved = DecisionSettings()
        else:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                resolved = DecisionSettings()
            else:
                resolved = DecisionSettings(
                    enabled=bool(parsed.get("enabled", True)),
                    tier=_normalize_tier(parsed.get("tier"), default=TIER_FREE),
                )
    except Exception:
        resolved = DecisionSettings()
    with _settings_lock:
        _settings_cache = (store_id, now, resolved)
    return resolved


def save_decision_settings(settings: DecisionSettings, store=None) -> DecisionSettings:
    """Validate and persist Decision settings into WorkspaceStore."""
    global _settings_cache
    validated = DecisionSettings(
        enabled=bool(settings.enabled),
        tier=_normalize_tier(settings.tier, default=TIER_FREE),
    )
    target = _resolve_store(store)
    if target is not None and hasattr(target, "set_setting"):
        target.set_setting(
            SETTINGS_KEY,
            json.dumps({"enabled": validated.enabled, "tier": validated.tier}, sort_keys=True),
        )
        with _settings_lock:
            _settings_cache = (id(target), time.monotonic(), validated)
    else:
        _invalidate_settings_cache()
    return validated


class _DecisionBudget:
    """Sliding 60s RPM/TPM window and cumulative session telemetry for Gemini Decision."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._window: deque[list[Any]] = deque()  # [monotonic_ts, tokens]
        self._requests = 0
        self._input_tokens = 0
        self._errors = 0
        self._last_error = ""

    def _prune_locked(self, now: float) -> None:
        while self._window and now - self._window[0][0] >= 60.0:
            self._window.popleft()

    def reserve(self, est_tokens: int, *, tier: str = TIER_FREE, deadline: float | None = None,
                pace: bool = True) -> list[Any]:
        rpm_limit, tpm_limit = TIER_LIMITS.get(tier, TIER_LIMITS[TIER_FREE])
        tokens = max(1, int(est_tokens))
        while True:
            wait_for = 0.0
            with self._lock:
                now = time.monotonic()
                self._prune_locked(now)
                rpm_used = len(self._window)
                tpm_used = sum(entry[1] for entry in self._window)
                over_rpm = rpm_used >= rpm_limit
                over_tpm = tpm_used > 0 and (tpm_used + tokens) > tpm_limit
                if not pace or (not over_rpm and not over_tpm):
                    entry = [now, tokens]
                    self._window.append(entry)
                    self._requests += 1
                    self._input_tokens += tokens
                    return entry
                oldest = self._window[0][0]
                wait_for = max(0.05, 60.05 - (now - oldest))
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 2.0:
                    # Not enough deadline left to pace; fire without further sleep.
                    with self._lock:
                        now2 = time.monotonic()
                        self._prune_locked(now2)
                        entry = [now2, tokens]
                        self._window.append(entry)
                        self._requests += 1
                        self._input_tokens += tokens
                        return entry
                wait_for = min(wait_for, remaining - 2.0)
            time.sleep(min(wait_for, 5.0))

    def rollback(self, entry: list[Any] | None) -> None:
        """Release a reservation that aborted before any HTTP request was dispatched."""
        if entry is None:
            return
        with self._lock:
            try:
                self._window.remove(entry)
            except ValueError:
                pass
            self._requests = max(0, self._requests - 1)
            self._input_tokens = max(0, self._input_tokens - int(entry[1]))

    def settle(self, entry: list[Any], actual_tokens: int) -> None:
        if actual_tokens <= 0:
            return
        with self._lock:
            delta = int(actual_tokens) - int(entry[1])
            entry[1] = int(actual_tokens)
            self._input_tokens = max(0, self._input_tokens + delta)

    def record_error(self, message: str) -> None:
        with self._lock:
            self._errors += 1
            self._last_error = str(message or "")[:240]

    def stats(self, *, tier: str = TIER_FREE) -> dict[str, Any]:
        rpm_limit, tpm_limit = TIER_LIMITS.get(tier, TIER_LIMITS[TIER_FREE])
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            return {
                "requests": self._requests,
                "input_tokens": self._input_tokens,
                "errors": self._errors,
                "last_error": self._last_error,
                "rpm_used": len(self._window),
                "tpm_used": sum(entry[1] for entry in self._window),
                "rpm_limit": rpm_limit,
                "tpm_limit": tpm_limit,
            }

    def reset(self) -> None:
        with self._lock:
            self._window.clear()
            self._requests = 0
            self._input_tokens = 0
            self._errors = 0
            self._last_error = ""


class _UploadedMediaCache:
    """Thread-safe short-TTL cache of active Gemini Files API uploads keyed by file identity & API key."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str, int, int], tuple[float, str, dict[str, Any]]] = OrderedDict()

    @staticmethod
    def _key_digest(key: str) -> str:
        return hashlib.sha256(str(key or "").encode("utf-8")).hexdigest()[:16]

    def get(self, key: str, resolved_path: Path, mtime_ns: int, size: int) -> dict[str, Any] | None:
        if FILE_CACHE_TTL_SECONDS <= 0:
            return None
        cache_key = (self._key_digest(key), str(resolved_path), int(mtime_ns), int(size))
        expired_to_delete: tuple[str, str] | None = None
        now = time.monotonic()
        with self._lock:
            found = self._entries.get(cache_key)
            if found is None:
                return None
            expires_at, api_key, info = found
            if now >= expires_at:
                self._entries.pop(cache_key, None)
                name = str(info.get("name") or "").strip()
                if name:
                    expired_to_delete = (api_key, name)
                found = None
            else:
                self._entries.move_to_end(cache_key)
                result = dict(info)
        if expired_to_delete is not None:
            delete_uploaded_file(*expired_to_delete)
            return None
        return result

    def put(self, key: str, resolved_path: Path, mtime_ns: int, size: int, info: Mapping[str, Any]) -> None:
        if FILE_CACHE_TTL_SECONDS <= 0:
            return
        cache_key = (self._key_digest(key), str(resolved_path), int(mtime_ns), int(size))
        now = time.monotonic()
        expires_at = now + float(FILE_CACHE_TTL_SECONDS)
        evicted: list[tuple[str, str]] = []
        with self._lock:
            stale_keys = [k for k, (exp, _ak, _inf) in self._entries.items() if now >= exp and k != cache_key]
            for sk in stale_keys:
                _exp, ak, inf = self._entries.pop(sk)
                if inf.get("name"):
                    evicted.append((ak, str(inf["name"])))
            prev = self._entries.pop(cache_key, None)
            if prev is not None and prev[2].get("name") and prev[2].get("name") != info.get("name"):
                evicted.append((prev[1], str(prev[2]["name"])))
            while len(self._entries) >= max(1, int(FILE_CACHE_MAX_ENTRIES)):
                _old_k, (_exp, ak, inf) = self._entries.popitem(last=False)
                if inf.get("name"):
                    evicted.append((ak, str(inf["name"])))
            self._entries[cache_key] = (expires_at, key, dict(info))
        for ak, name in evicted:
            delete_uploaded_file(ak, name)

    def clear(self, *, delete_remote: bool = False) -> None:
        to_delete: list[tuple[str, str]] = []
        with self._lock:
            if delete_remote:
                for _exp, ak, inf in self._entries.values():
                    if inf.get("name"):
                        to_delete.append((ak, str(inf["name"])))
            self._entries.clear()
        for ak, name in to_delete:
            delete_uploaded_file(ak, name)

    def size(self) -> int:
        now = time.monotonic()
        with self._lock:
            return sum(1 for exp, _ak, _inf in self._entries.values() if exp > now)


_BUDGET = _DecisionBudget()
_FILE_CACHE = _UploadedMediaCache()
atexit.register(_FILE_CACHE.clear, delete_remote=True)

_token_hint_lock = threading.Lock()
_uri_token_hints: OrderedDict[tuple[str, str], int] = OrderedDict()
_inline_token_hints: OrderedDict[tuple[str, int, str, str], int] = OrderedDict()
_MAX_TOKEN_HINTS = 512


def _record_uri_token_hint(uri: str, resolution: str, tokens: int) -> None:
    key = (str(uri), str(resolution or "low"))
    with _token_hint_lock:
        _uri_token_hints.pop(key, None)
        while len(_uri_token_hints) >= _MAX_TOKEN_HINTS:
            _uri_token_hints.popitem(last=False)
        _uri_token_hints[key] = max(32, int(tokens))


def _record_inline_token_hint(kind: str, b64_data: str, resolution: str, tokens: int) -> None:
    key = (str(kind), len(b64_data), b64_data[:24], str(resolution or "low"))
    with _token_hint_lock:
        _inline_token_hints.pop(key, None)
        while len(_inline_token_hints) >= _MAX_TOKEN_HINTS:
            _inline_token_hints.popitem(last=False)
        _inline_token_hints[key] = max(32, int(tokens))


def _probe_wav_duration(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0 and frames >= 0:
                return float(frames) / float(rate)
    except Exception:
        return None
    return None


def _estimate_media_tokens_from_stats(
    kind: str,
    *,
    byte_size: int,
    resolution: str = "low",
    duration_s: float | None = None,
) -> int:
    res = str(resolution or "low").lower()
    if kind == "image":
        return 1120 if res in ("high", "ultra_high") else (560 if res == "medium" else 280)
    if kind == "audio":
        dur = duration_s if (duration_s is not None and duration_s > 0) else max(1.0, float(byte_size) / 8_000.0)
        return max(128, min(24_000, int(math.ceil(dur * 40.0))))
    # Video token rates scale sharply with resolution and duration.
    rate = 360.0 if res in ("high", "ultra_high") else (220.0 if res == "medium" else 90.0)
    if duration_s is not None and duration_s > 0:
        dur = float(duration_s)
    else:
        bytes_per_sec = 240_000.0 if res in ("high", "ultra_high") else (150_000.0 if res == "medium" else 75_000.0)
        dur = max(1.5, min(180.0, float(byte_size) / bytes_per_sec))
    return max(256, min(48_000, int(math.ceil(dur * rate))))


def _estimate_local_file_tokens(path: Path, kind: str, *, resolution: str = "low", duration_s: float | None = None) -> int:
    size = path.stat().st_size if path.is_file() else 0
    resolved_dur = duration_s if (duration_s is not None and duration_s > 0) else (
        _probe_wav_duration(path) if kind == "audio" else None
    )
    return _estimate_media_tokens_from_stats(kind, byte_size=size, resolution=resolution, duration_s=resolved_dur)


def clear_file_cache(*, delete_remote: bool = False) -> None:
    """Clear cached Gemini Files API URIs (optionally deleting remote files immediately)."""
    _FILE_CACHE.clear(delete_remote=delete_remote)


def usage_stats(*, tier: str | None = None) -> dict[str, Any]:
    """Return sliding-window RPM/TPM and cumulative request/token telemetry."""
    resolved_tier = _normalize_tier(tier) if tier is not None else load_decision_settings().tier
    stats = _BUDGET.stats(tier=resolved_tier)
    stats["cached_files"] = _FILE_CACHE.size()
    return stats


def reset_budget() -> None:
    """Reset the in-process Decision budget, settings cache, and in-memory file URI cache."""
    _BUDGET.reset()
    _invalidate_settings_cache()
    _FILE_CACHE.clear(delete_remote=False)
    with _token_hint_lock:
        _uri_token_hints.clear()
        _inline_token_hints.clear()


def decision_status(owner: str | None = None, store=None) -> dict[str, Any]:
    """Summary of Gemini Decision availability, tier, key readiness, and usage telemetry."""
    env_raw = os.getenv("H3_DECISION", "").strip().lower()
    env_disabled = env_raw in ("0", "off", "false", "no")
    cfg = load_decision_settings(store=store)
    key_info = session_key_status(owner)
    usage = _BUDGET.stats(tier=cfg.tier)
    usage["cached_files"] = _FILE_CACHE.size()
    return {
        "enabled": (not env_disabled) and cfg.enabled,
        "setting_enabled": cfg.enabled,
        "env_disabled": env_disabled,
        "tier": cfg.tier,
        "model": MODEL,
        "key_ready": key_info["active_source"] != "none",
        "usage": usage,
    }


class DecisionError(H3Error):
    """A failed Decision request; ``status`` is the HTTP status, 0 when none was received."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def enabled() -> bool:
    """Set H3_DECISION=0 (or toggle off in System) to disable Decision checks."""
    raw = os.getenv("H3_DECISION", "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    return load_decision_settings().enabled


def key_or_none(temporary_key: str | None = None) -> str | None:
    """An explicit key, else System session key, else GEMINI_FREE_API_KEY, else GEMINI_API_KEY; None when unset or off.

    Decision checks are always optional: without a key the caller keeps its other rules.
    """
    if not enabled():
        return None
    key = resolve_key(temporary_key, MODEL)
    return key or None


def resolve_decision_key(
    temporary_key: str | None = None,
    *,
    required: bool = False,
    action: str = "Gemini Decision check",
) -> str | None:
    """Resolve the active Gemini Decision API key, raising a uniform ``H3Error`` when ``required=True``."""
    if not enabled():
        if required:
            raise H3Error(f"{action} is turned off (H3_DECISION=0).")
        return None
    key = key_or_none(temporary_key)
    if key is None and required:
        raise H3Error(
            f"{action} uses Gemini Decision ({MODEL}): set GEMINI_API_KEY or GEMINI_FREE_API_KEY, "
            "or enter a Gemini API key in System."
        )
    return key


# Questions ---------------------------------------------------------------------
def yes_no(instructions: str, *, yes: str = "", no: str = "") -> dict[str, Any]:
    question: dict[str, Any] = {"type": "noul", "instructions": instructions}
    criteria: dict[str, str] = {}
    if str(yes or "").strip():
        criteria["true_description"] = str(yes).strip()
    if str(no or "").strip():
        criteria["false_description"] = str(no).strip()
    if criteria:
        question["criteria"] = criteria
    return question


def choice(instructions: str, options: Mapping[str, str]) -> dict[str, Any]:
    return {"type": "choice", "instructions": instructions, "criteria": dict(options)}


def score(instructions: str, levels: Iterable[str]) -> dict[str, Any]:
    """An ordered rubric, lowest level first."""
    return {"type": "score", "instructions": instructions, "criteria": list(levels)}


# Input blocks ------------------------------------------------------------------
def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": str(value)}


def media_spec(path: str | Path, *, resolution: str = "low", duration_s: float | None = None) -> dict[str, Any]:
    """Deferred local media item resolved to inline bytes or a Files API URI by ``prepare_input_blocks``."""
    spec: dict[str, Any] = {"_h3_media_path": Path(path), "resolution": resolution}
    if duration_s is not None and duration_s > 0:
        spec["duration_s"] = float(duration_s)
    return spec


def media(path: str | Path, *, resolution: str = "low", duration_s: float | None = None) -> dict[str, Any]:
    """An image, video or audio file sent inline."""
    path = Path(path)
    mime = media_type(path)
    kind = mime.split("/", 1)[0]
    if kind not in ("image", "video", "audio"):
        raise H3Error(f"{path.name} is not an image, video or audio file.")
    size = path.stat().st_size
    if size > MAX_INLINE_BYTES:
        raise H3Error(f"{path.name} is too large to check ({size // 2**20} MB).")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    block: dict[str, Any] = {"type": kind, "data": encoded, "mime_type": mime}
    if kind != "audio":
        block["resolution"] = resolution
    est = _estimate_local_file_tokens(path, kind, resolution=resolution, duration_s=duration_s)
    _record_inline_token_hint(kind, encoded, resolution, est)
    return block


def media_uri(
    file_info: Mapping[str, Any],
    path: str | Path,
    *,
    resolution: str = "low",
    duration_s: float | None = None,
) -> dict[str, Any]:
    """An image, video or audio file already uploaded to the Gemini Files API."""
    path = Path(path)
    mime = str(file_info.get("mimeType") or media_type(path))
    kind = mime.split("/", 1)[0]
    if kind not in ("image", "video", "audio"):
        raise H3Error(f"{path.name} is not an image, video or audio file.")
    uri = str(file_info.get("uri") or "").strip()
    if not uri:
        raise H3Error(f"Gemini did not return a file URI for {path.name}.")
    block: dict[str, Any] = {"type": kind, "uri": uri, "mime_type": mime}
    if kind != "audio":
        block["resolution"] = resolution
    est = _estimate_local_file_tokens(path, kind, resolution=resolution, duration_s=duration_s)
    _record_uri_token_hint(uri, resolution, est)
    return block


def prepare_input_blocks(
    items: Iterable[Any],
    *,
    key: str,
    stack: ExitStack,
    default_resolution: str = "low",
    question_count: int = 0,
    chunk: int = DEFAULT_CHUNK,
) -> list[dict[str, Any]]:
    """Build Decision input blocks, auto-upgrading to the Files API when inline limits are exceeded.

    Each entry in ``items`` may be a prebuilt block (``text(...)``, ``media(...)``, ``media_uri(...)``),
    a ``media_spec(path, resolution=..., duration_s=...)``, a ``Path``, or a ``(path, resolution)`` tuple.
    Reuses short-TTL active Files API URIs across repeated checks on identical unchanged files.
    """
    from . import gemini

    entries = list(items)
    local_specs: list[tuple[int, Path, str, float | None]] = []
    for idx, item in enumerate(entries):
        if isinstance(item, Mapping) and "_h3_media_path" in item:
            dur = item.get("duration_s")
            dur_val = float(dur) if isinstance(dur, (int, float)) and dur > 0 else None
            local_specs.append((
                idx,
                Path(item["_h3_media_path"]),
                str(item.get("resolution") or default_resolution),
                dur_val,
            ))
        elif isinstance(item, Path):
            local_specs.append((idx, item, default_resolution, None))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], (str, Path)):
            local_specs.append((idx, Path(item[0]), str(item[1] or default_resolution), None))

    single_limit = min(MAX_INLINE_BYTES, FILES_API_THRESHOLD_BYTES)
    total_bytes = 0
    any_single_over = False
    stats_by_index: dict[int, tuple[Path, int, int]] = {}
    for idx, path, _res, _dur in local_specs:
        mime = media_type(path)
        kind = mime.split("/", 1)[0]
        if kind not in ("image", "video", "audio"):
            raise H3Error(f"{path.name} is not an image, video or audio file.")
        st = path.stat()
        total_bytes += st.st_size
        if st.st_size > single_limit:
            any_single_over = True
        stats_by_index[idx] = (path.resolve(), st.st_mtime_ns, st.st_size)

    multi_chunk = int(question_count) > max(1, int(chunk))
    use_files_api = bool(local_specs) and (
        total_bytes > MAX_INLINE_BYTES
        or any_single_over
        or (multi_chunk and total_bytes > MULTI_CHUNK_FILES_THRESHOLD_BYTES)
    )
    session = None
    uploaded: dict[Path, dict[str, Any]] = {}

    resolved_by_index: dict[int, dict[str, Any]] = {}
    for idx, path, resolution, duration_s in local_specs:
        if not use_files_api:
            resolved_by_index[idx] = media(path, resolution=resolution, duration_s=duration_s)
            continue
        resolved_path, mtime_ns, size = stats_by_index[idx]
        info = uploaded.get(resolved_path)
        if info is None:
            info = _FILE_CACHE.get(key, resolved_path, mtime_ns, size)
        if info is None:
            if session is None:
                session = stack.enter_context(gemini.Session(key))
            info = session.wait_until_active(session.upload(path))
            if isinstance(session, _GeminiSession) and FILE_CACHE_TTL_SECONDS > 0 and info.get("name"):
                session.retain(str(info["name"]))
                _FILE_CACHE.put(key, resolved_path, mtime_ns, size, info)
        uploaded[resolved_path] = info
        resolved_by_index[idx] = media_uri(info, path, resolution=resolution, duration_s=duration_s)

    blocks: list[dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if idx in resolved_by_index:
            blocks.append(resolved_by_index[idx])
        elif isinstance(item, Mapping):
            blocks.append(dict(item))
        elif isinstance(item, str):
            blocks.append(text(item))
    return blocks


def _normalize_input(input_value: Any) -> Any:
    """Merge consecutive text blocks with a newline separator so the API never runs words together."""
    if not isinstance(input_value, list):
        return input_value
    merged: list[dict[str, Any]] = []
    for block in input_value:
        if (
            isinstance(block, Mapping)
            and block.get("type") == "text"
            and merged
            and isinstance(merged[-1], Mapping)
            and merged[-1].get("type") == "text"
        ):
            prev = str(merged[-1].get("text") or "")
            curr = str(block.get("text") or "")
            if prev and curr:
                merged[-1] = text(f"{prev.rstrip()}\n\n{curr.lstrip()}")
            else:
                merged[-1] = text(prev or curr)
        else:
            merged.append(dict(block) if isinstance(block, Mapping) else block)
    return merged


# Answers -----------------------------------------------------------------------
def yes_probability(answer: Mapping[str, Any] | None) -> float | None:
    """The probability a yes/no answer is yes, or None when there is no such answer."""
    if not isinstance(answer, Mapping) or answer.get("type") != "noul":
        return None
    try:
        val = float(answer["noul"])
    except (KeyError, TypeError, ValueError):
        return None
    return max(0.0, min(1.0, val)) if math.isfinite(val) else None


def score_fraction(answer: Mapping[str, Any] | None) -> float | None:
    """A score answer on a 0–1 scale (its expected level over the top level), or None."""
    if not isinstance(answer, Mapping) or answer.get("type") != "score":
        return None
    try:
        levels = len(answer.get("legend") or answer.get("probabilities") or {})
        value = float(answer["score"])
    except (KeyError, TypeError, ValueError):
        return None
    if levels <= 1 or not math.isfinite(value):
        return None
    return max(0.0, min(1.0, value / (levels - 1)))


def score_pct(answer: Mapping[str, Any] | None) -> int | None:
    """A score answer rounded to an integer 0–100 percentage, or None."""
    frac = score_fraction(answer)
    return int(round(frac * 100)) if frac is not None else None


def choice_result(answer: Mapping[str, Any] | None) -> tuple[str | None, float, float, float]:
    """Return ``(picked, top_prob, margin, confidence)`` for a ``choice`` answer."""
    if not isinstance(answer, Mapping) or answer.get("type") != "choice":
        return None, 0.0, 0.0, 0.0
    probs_raw = answer.get("probabilities")
    if isinstance(probs_raw, Mapping) and probs_raw:
        ranked: list[tuple[str, float]] = []
        for k, v in probs_raw.items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                ranked.append((str(k), max(0.0, val)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        if ranked:
            best_opt, best_p = ranked[0]
            second_p = ranked[1][1] if len(ranked) > 1 else 0.0
            picked = str(answer.get("choice") or best_opt)
            picked_p = dict(ranked).get(picked, best_p)
            try:
                conf = float(answer.get("confidence", picked_p))
            except (TypeError, ValueError):
                conf = picked_p
            if not math.isfinite(conf):
                conf = picked_p
            conf = max(0.0, min(1.0, conf))
            return picked, picked_p, max(0.0, best_p - second_p), conf
    picked_raw = answer.get("choice")
    if not picked_raw:
        return None, 0.0, 0.0, 0.0
    try:
        raw_conf = float(answer.get("confidence", 0.0))
        conf = max(0.0, min(1.0, raw_conf)) if math.isfinite(raw_conf) else 0.0
    except (TypeError, ValueError):
        conf = 0.0
    return str(picked_raw), conf, conf, conf


def score_distribution(answer: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return normalized distribution metrics for a ``score`` answer, or None if invalid."""
    if not isinstance(answer, Mapping) or answer.get("type") != "score":
        return None
    legend = answer.get("legend") if isinstance(answer.get("legend"), Mapping) else {}
    probs_raw = answer.get("probabilities") if isinstance(answer.get("probabilities"), Mapping) else {}
    levels = len(legend) or len(probs_raw)
    if levels <= 1:
        return None
    try:
        value = float(answer["score"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    fraction = max(0.0, min(1.0, value / (levels - 1)))

    ordered_probs: list[float] = []
    if probs_raw:
        for i in range(levels):
            label = legend.get(str(i)) if legend else None
            raw_p = (
                probs_raw.get(str(i))
                if str(i) in probs_raw
                else (probs_raw.get(i) if i in probs_raw else probs_raw.get(label))
            )
            if raw_p is None:
                ordered_probs = []
                break
            try:
                p_val = float(raw_p)
            except (TypeError, ValueError):
                ordered_probs = []
                break
            if not math.isfinite(p_val) or p_val < 0:
                ordered_probs = []
                break
            ordered_probs.append(p_val)

    std: float | None = None
    adjacent_mass: float | None = None
    conf: float | None = None
    if "confidence" in answer:
        try:
            c = float(answer["confidence"])
            if math.isfinite(c):
                conf = max(0.0, min(1.0, c))
        except (TypeError, ValueError):
            conf = None

    if ordered_probs and sum(ordered_probs) > 0:
        total = sum(ordered_probs)
        norm = [p / total for p in ordered_probs]
        mean = sum(i * p for i, p in enumerate(norm))
        var = sum(((i - mean) ** 2) * p for i, p in enumerate(norm))
        std = math.sqrt(max(0.0, var))
        adjacent_mass = max((norm[i] + norm[i + 1] for i in range(len(norm) - 1)), default=norm[0])
        if conf is None:
            conf = max(norm)
        ordered_probs = norm

    return {
        "fraction": fraction,
        "expected": value,
        "levels": levels,
        "probabilities": ordered_probs,
        "confidence": conf,
        "std": std,
        "adjacent_mass": adjacent_mass,
    }


def score_tail_probability(answer: Mapping[str, Any] | None, min_level: int) -> float | None:
    """Sum of probability mass at or above rubric index ``min_level``, or None without probabilities."""
    dist = score_distribution(answer)
    if dist is None or not dist["probabilities"]:
        return None
    probs = dist["probabilities"]
    if min_level <= 0:
        return 1.0
    if min_level >= len(probs):
        return 0.0
    return float(sum(probs[min_level:]))


# Requests ----------------------------------------------------------------------
def _check_not_cancelled() -> None:
    try:
        from h3_app.jobs import check_cancelled

        check_cancelled()
    except ImportError:
        pass


def _retry_after_seconds(response: Any) -> float | None:
    headers = getattr(response, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        raw = headers.get("retry-after")
    if raw is None or not isinstance(raw, (str, int, float)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
        return min(MAX_RETRY_AFTER_SECONDS, max(0.0, val)) if math.isfinite(val) else None
    except (TypeError, ValueError):
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    delta = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    return min(MAX_RETRY_AFTER_SECONDS, max(0.0, delta)) if math.isfinite(delta) else None


def _estimate_block_media_tokens(blk: Mapping[str, Any]) -> int:
    btype = str(blk.get("type") or "")
    res = str(blk.get("resolution") or "low")
    if btype == "image":
        return 1120 if res in ("high", "ultra_high") else (560 if res == "medium" else 280)
    if btype in ("video", "audio"):
        uri = blk.get("uri")
        if isinstance(uri, str) and uri:
            with _token_hint_lock:
                hinted = _uri_token_hints.get((uri, res))
            if hinted is not None:
                return hinted
            return 1500
        b64 = blk.get("data")
        if isinstance(b64, str) and b64:
            with _token_hint_lock:
                hinted_inline = _inline_token_hints.get((btype, len(b64), b64[:24], res))
            if hinted_inline is not None:
                return hinted_inline
            raw_bytes = (len(b64) * 3) // 4
            return _estimate_media_tokens_from_stats(btype, byte_size=raw_bytes, resolution=res)
        return 1500
    return 0


def _estimate_request_tokens(body: Mapping[str, Any]) -> int:
    total_chars = 0
    media_tokens = 0
    inp = body.get("input")
    if isinstance(inp, str):
        total_chars += len(inp)
    elif isinstance(inp, list):
        for blk in inp:
            if not isinstance(blk, Mapping):
                continue
            btype = blk.get("type")
            if btype == "text":
                total_chars += len(str(blk.get("text") or ""))
            elif btype in ("image", "video", "audio"):
                media_tokens += _estimate_block_media_tokens(blk)
    questions = body.get("questions") or {}
    if isinstance(questions, Mapping):
        for q in questions.values():
            if isinstance(q, Mapping):
                total_chars += len(str(q.get("instructions") or "")) + len(str(q.get("criteria") or ""))
    return max(16, total_chars // 4 + media_tokens)


def _sanitize_question_keys(items: list[tuple[str, dict[str, Any]]]) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, str]]:
    """Ensure every outgoing question key satisfies ``[A-Za-z0-9_-]{1,64}`` while keeping valid keys unchanged."""
    sanitized: list[tuple[str, dict[str, Any]]] = []
    reverse_map: dict[str, str] = {}
    used: set[str] = set()
    for idx, (orig_key, q) in enumerate(items):
        key_str = str(orig_key)
        if _VALID_KEY_RE.fullmatch(key_str) and key_str not in used:
            safe = key_str
        else:
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", key_str).strip("_")[:48]
            base = f"q{idx}_{slug}" if slug else f"q{idx}"
            safe = base[:64]
            counter = 1
            while safe in used:
                suffix = f"_{counter}"
                safe = f"{base[:64 - len(suffix)]}{suffix}"
                counter += 1
        used.add(safe)
        reverse_map[safe] = key_str
        sanitized.append((safe, q))
    return sanitized, reverse_map


def _post(
    http: requests.Session,
    key: str,
    body: dict[str, Any],
    timeout: float,
    *,
    deadline: float | None = None,
    pace: bool = True,
) -> dict[str, Any]:
    call_deadline = deadline if deadline is not None else (time.monotonic() + timeout)
    tier = load_decision_settings().tier
    est_tokens = _estimate_request_tokens(body)
    _check_not_cancelled()
    entry = _BUDGET.reserve(est_tokens, tier=tier, deadline=call_deadline, pace=pace)
    dispatched = False
    response = None
    try:
        for attempt in range(3):
            _check_not_cancelled()
            remaining = call_deadline - time.monotonic()
            if remaining <= 0.5:
                if not dispatched:
                    _BUDGET.rollback(entry)
                    entry = None
                _BUDGET.record_error("Decision request timed out.")
                raise DecisionError("Gemini Decision timed out.")
            backoff = 2.0 * (attempt + 1) + random.uniform(0.0, 0.35)
            dispatched = True
            try:
                response = http.post(
                    ENDPOINT,
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json=body,
                    timeout=max(1.0, remaining),
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                _BUDGET.record_error(_redact_secret(exc, key))
                last = attempt == 2 or (call_deadline - time.monotonic()) < backoff + 5
                if last:
                    raise
                time.sleep(min(backoff, max(0.0, call_deadline - time.monotonic() - 1.0)))
                continue
            if response.ok:
                break
            retry_after = _retry_after_seconds(response) if response.status_code == 429 else None
            delay = max(backoff, retry_after) if retry_after is not None else backoff
            last = attempt == 2 or (call_deadline - time.monotonic()) < delay + 3.0
            if response.status_code not in RETRY_STATUS or last:
                break
            time.sleep(min(delay, max(0.0, call_deadline - time.monotonic() - 1.0)))
    except BaseException:
        if not dispatched and entry is not None:
            _BUDGET.rollback(entry)
        raise
    assert response is not None
    if not response.ok:
        err_msg = _redact_secret(error(response, "Decision check"), key)
        _BUDGET.record_error(err_msg)
        raise DecisionError(err_msg, response.status_code)
    try:
        payload = response.json()
    except (ValueError, AttributeError):
        payload = None
    if isinstance(payload, Mapping) and entry is not None:
        used_tokens = (payload.get("usage") or {}).get("total_input_tokens")
        if isinstance(used_tokens, int) and used_tokens > 0:
            _BUDGET.settle(entry, used_tokens)
    answers = payload.get("answers") if isinstance(payload, Mapping) else None
    if not isinstance(answers, dict):
        _BUDGET.record_error("Gemini Decision returned no answers.")
        raise DecisionError("Gemini Decision returned no answers.")
    return answers


def decide(questions: Mapping[str, dict[str, Any]], input: Any, *, key: str,
           chunk: int = DEFAULT_CHUNK, timeout: float = 120,
           http: requests.Session | None = None) -> dict[str, dict[str, Any]]:
    """Every question's answer, keyed like ``questions``; questions it could not answer are left out.

    ``input`` is shared by every request: a string, one block or a list of blocks. Questions
    go out ``chunk`` at a time. A chunk the API refuses as a bad request (a blocked item or a
    limit) is retried in halves until single questions fail, which are then skipped, up to
    ``MAX_REFUSED`` refusals; two lone questions refused before any answer mean the input itself
    is blocked, and stop it. Any other failure (a bad key, rate limits, no connection) stops
    at once. If nothing at all could be answered, the first error is raised.
    """
    raw_items = list(questions.items())
    if not raw_items:
        return {}
    items, reverse_keys = _sanitize_question_keys(raw_items)
    normalized_input = _normalize_input(input)
    chunk = max(1, min(int(chunk), MAX_QUESTIONS))
    use_pool = http is None
    session = _get_http_session() if use_pool else http
    assert session is not None
    found: dict[str, dict[str, Any]] = {}
    first_error: DecisionError | None = None
    refused = 0
    lone_refusals = 0
    deadline = time.monotonic() + max(1.0, float(timeout))

    def ask(part: list[tuple[str, dict[str, Any]]]) -> None:
        nonlocal first_error, refused, lone_refusals
        _check_not_cancelled()
        try:
            ans = _post(
                session,
                key,
                {"model": MODEL, "input": normalized_input, "questions": dict(part)},
                timeout,
                deadline=deadline,
                pace=use_pool,
            )
            for sk, val in ans.items():
                found[reverse_keys.get(sk, sk)] = val
        except requests.RequestException as exc:
            redacted = _redact_secret(exc, key)
            _BUDGET.record_error(redacted)
            raise DecisionError(f"Gemini Decision could not be reached: {redacted}") from exc
        except DecisionError as exc:
            if exc.status in (401, 403):
                raise
            first_error = first_error or exc
            refused += 1
            if len(part) == 1 and not found:
                lone_refusals += 1
            # Two single questions refused before anything was answered means the shared input itself
            # is blocked (one alone may just be a bad first question); splitting further would only
            # repeat the refusal for every question.
            if exc.status != 400 or refused > MAX_REFUSED or lone_refusals >= 2:
                raise
            if len(part) > 1:
                middle = len(part) // 2
                ask(part[:middle])
                ask(part[middle:])

    try:
        for start in range(0, len(items), chunk):
            ask(items[start:start + chunk])
    except DecisionError as exc:
        if exc.status in (401, 403) or not found:
            raise
    if not found and first_error is not None:
        raise first_error
    return found
