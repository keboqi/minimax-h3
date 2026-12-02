"""Project transfer schema constants, modes, URL/auth helpers, and serialization lock."""

from __future__ import annotations

from functools import wraps
import re
from urllib.parse import urlsplit, urlunsplit

from h3_app.errors import H3Error
from h3_app.take_cleanup import (
    KIND_LABELS,
    PROJECT_KINDS,
    PROJECT_TRANSFER_LOCK,
    build_clear_takes_outcome,
    clear_local_project_history_takes,
    clear_local_projects_history_takes,
    format_clear_takes_message,
    parse_clear_takes_request,
)

TRANSFER_SCHEMA_VERSION = 1
CONFLICT_MODES = ("rename", "skip", "overwrite")
STORYBOARD_TAKES_MODES = ("all", "in_use", "none")


def normalize_storyboard_takes(value: str | None) -> str:
    """Validate and normalize the storyboard take-transfer policy."""
    mode = str(value or "all").strip().lower()
    if mode not in STORYBOARD_TAKES_MODES:
        raise H3Error(f"Unsupported storyboard takes mode: {value!r}")
    return mode

_APP_PAGE_SUFFIXES = (
    "/soundstage",
    "/dubbing",
    "/storyboard",
    "/remake",
    "/media",
    "/h3",
    "/image",
    "/ltx",
    "/song",
    "/audio",
    "/system",
    "/comfyui",
)
_STORYBOARD_TAKE_PATH_KEYS = ("video", "latent", "stage_latent", "tail")
_STORYBOARD_SINGLE_MEDIA_KEYS = ("first_image", "last_image", "video")
_STORYBOARD_LIST_MEDIA_KEYS = ("ref_images", "ref_videos", "ref_audios")
_SYMLINK_MODE = 0o120000
_FILE_TYPE_MASK = 0o170000
_IO_CHUNK_BYTES = 4 << 20
_STREAM_CHUNK_BYTES = 256 << 10
_ARCHIVE_FIRST_RANGE_BYTES = 2 << 20
_HTTP_MAX_ATTEMPTS = 4
_MAX_PARALLEL_DOWNLOADS = 3
_MAX_ARCHIVE_RANGE_WORKERS = 8
_PARALLEL_UPLOAD_MIN_BYTES = 8 << 20
_MAX_PARALLEL_UPLOADS = 6
_EXTRACT_WORKERS = 4
_MEDIA_PREPARE_WORKERS = 4
_TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 502, 503, 504})
_PROJECT_TRANSFER_LOCK = PROJECT_TRANSFER_LOCK
_PRECOMPRESSED_SUFFIXES = frozenset(
    {
        ".mp4",
        ".m4v",
        ".mov",
        ".mkv",
        ".avi",
        ".ts",
        ".m2ts",
        ".ogv",
        ".3gp",
        ".flv",
        ".wmv",
        ".mp2",
        ".mp3",
        ".m4a",
        ".aac",
        ".ogg",
        ".opus",
        ".webm",
        ".flac",
        ".aiff",
        ".aif",
        ".pcm",
        # Uncompressed PCM WAVs are high-entropy; storing avoids heavy zlib CPU burn on low-CPU hosts.
        ".wav",
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".gif",
        ".avif",
        ".heic",
        ".heif",
        ".safetensors",
        ".npz",
        ".npy",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".gguf",
        ".bin",
        ".zip",
        ".tar",
        ".gz",
        ".zst",
        ".lz4",
        ".br",
        ".bz2",
        ".xz",
    }
)
_DUBBING_SESSION_SKIP_FILES = frozenset({"speech.wav", "mix.wav", "speech-16k.wav", "speech.mp3"})
_DUBBING_SESSION_SKIP_DIRS = frozenset({"timed", "stems", "player_cache"})
_DUBBING_PLAYER_SKIP_DIRS = frozenset({"lip_sync_cache"})
_TRANSIENT_FS_PREFIXES = (".saving-", ".replacing-", ".importing-")
_TRANSIENT_FS_SUFFIXES = (".tmp", ".partial", ".importing", ".replacing")
_DIGEST_CACHE_MAX_ENTRIES = 16384
_DIGEST_WORKERS = 8
_INLINE_JSON_MAX_BYTES = 4 << 20
_MAX_METADATA_BYTES = 64 << 20
MAX_KNOWN_DIGESTS = 50000
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TRANSFER_HEADER = "X-Prism-Transfer"


def normalize_server_url(url: str) -> str:
    """Normalize a Studio or Workshop URL down to its base app origin/path."""
    raw = str(url or "").strip()
    if not raw:
        raise H3Error("Enter a Prism Studio or Workshop URL.")
    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise H3Error("Enter a valid http:// or https:// server URL.")
    path = parsed.path.rstrip("/")
    for suffix in _APP_PAGE_SUFFIXES:
        if path == suffix or path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((scheme, parsed.netloc, path.rstrip("/"), "", ""))


def build_auth_headers(modal_key: str = "", modal_secret: str = "") -> dict[str, str]:
    """Build optional Modal proxy auth headers from user inputs."""
    key = str(modal_key or "").strip()
    secret = str(modal_secret or "").strip()
    if bool(key) != bool(secret):
        raise H3Error("Provide both Modal-Key and Modal-Secret, or leave both blank.")
    return {"Modal-Key": key, "Modal-Secret": secret} if key else {}


def serialize_project_transfer(func):
    @wraps(func)
    def locked(*args, **kwargs):
        with _PROJECT_TRANSFER_LOCK:
            return func(*args, **kwargs)
    return locked
