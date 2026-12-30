"""Constants, tuning parameters, validation, and error translation for remote media transfer."""

from __future__ import annotations

from pathlib import Path
import re
import uuid

import httpx

from h3_app.catalog import AUDIO_EXTENSIONS, MEDIA_IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from h3_app.errors import H3Error

MEDIA_TRANSFER_PREFIX = "/api/media/transfer"
MEDIA_TRANSFER_SCHEMA_VERSION = 2

ALL_KIND = "All"
KINDS = ("Video", "Image", "Audio")
VIEW_KINDS = (ALL_KIND, *KINDS)
EXTENSIONS = {
    "Video": VIDEO_EXTENSIONS,
    "Image": MEDIA_IMAGE_EXTENSIONS,
    "Audio": AUDIO_EXTENSIONS,
}

CONFLICT_MODES = ("skip", "rename", "overwrite")
DEFAULT_CONFLICT_MODE = "skip"

STREAM_CHUNK_BYTES = 256 << 10       # 256 KiB streaming chunk
IO_CHUNK_BYTES = 4 << 20             # 4 MiB buffered file I/O & upload write buffer
PARALLEL_RANGE_MIN_BYTES = 4 << 20   # 4 MiB threshold for parallel HTTP Range / multipart upload
RANGE_FIRST_BYTES = 2 << 20          # 2 MiB initial probe range
UPLOAD_PART_BYTES = 4 << 20          # 4 MiB upload part slice

MAX_PARALLEL_ITEMS = 4               # Concurrent small/medium items in a batch
MAX_RANGE_WORKERS = 6                # Concurrent byte ranges for one large download
MAX_UPLOAD_PART_WORKERS = 6          # Concurrent byte ranges for one large upload
MAX_ACTIVE_UPLOAD_SESSIONS = 16      # Server-side concurrent chunked upload sessions
UPLOAD_SESSION_TTL_SECONDS = 600.0
MAX_MEDIA_UPLOAD_BYTES = 20 << 30    # 20 GiB single file cap
MAX_ORA_SIDECAR_BYTES = 2 << 30      # 2 GiB layered project sidecar cap

HTTP_MAX_ATTEMPTS = 4
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 502, 503, 504})

THUMB_CACHE_MAX_BYTES = 32 << 20     # 32 MiB bounded LRU proxy thumbnail cache
THUMB_CACHE_MAX_ITEM_BYTES = 2 << 20 # Skip caching individual thumbs > 2 MiB
DIGEST_CACHE_MAX_ENTRIES = 16384
MAX_CHECK_ITEMS = 200
MAX_BATCH_ITEMS = 100

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
STRIPPED_SNAPSHOT_KEYS = frozenset({"asset_id", "output", "source_asset_ids"})


def infer_media_kind(path: str | Path) -> str | None:
    suffix = Path(str(path or "")).suffix.lower()
    return next((kind for kind, exts in EXTENSIONS.items() if suffix in exts), None)


def normalize_conflict_mode(value: str | None, *, default: str = DEFAULT_CONFLICT_MODE) -> str:
    cleaned = str(value or default).strip().lower()
    if cleaned not in CONFLICT_MODES:
        raise H3Error(f"Unsupported conflict mode: {value!r}. Choose skip, rename, or overwrite.")
    return cleaned


def normalize_sha256(value: str | None) -> str:
    cleaned = str(value or "").strip().lower()
    return cleaned if SHA256_RE.fullmatch(cleaned) else ""


def safe_import_name(original_name: str, suffix: str) -> str:
    stem = Path(original_name or "media").stem
    cleaned = _SAFE_STEM_RE.sub("_", stem).strip("._-")[:64] or "media"
    return f"{cleaned}_{uuid.uuid4().hex[:8]}{suffix}"


def retry_sleep_seconds(attempt: int, response: httpx.Response | None = None) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                parsed = float(retry_after)
                if 0 < parsed <= 10.0:
                    return parsed
            except ValueError:
                pass
    return min(4.0, 0.25 * (2 ** attempt))


def translate_remote_error(response: httpx.Response, base_url: str) -> H3Error:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            detail = str(payload["detail"])
        elif isinstance(payload, dict) and payload.get("error"):
            detail = str(payload["error"])
    except (ValueError, TypeError):
        pass
    if response.status_code in (401, 403):
        return H3Error("Authentication failed on the remote server. Check Modal-Key and Modal-Secret.")
    if response.status_code == 404:
        return H3Error(
            detail or f"{base_url} does not support this remote media action yet. Update and redeploy it first."
        )
    if detail:
        return H3Error(detail)
    return H3Error(f"Remote server returned HTTP {response.status_code}.")
