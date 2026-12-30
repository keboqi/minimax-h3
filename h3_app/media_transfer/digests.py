"""Cached streaming SHA-256 digests and fast local catalog deduplication."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from .constants import DIGEST_CACHE_MAX_ENTRIES, normalize_sha256

_HASH_CHUNK_BYTES = 1 << 20  # 1 MiB streaming read
_CACHE_LOCK = threading.Lock()
_DIGEST_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()


def file_sha256(path: str | Path) -> str:
    """Compute (or return cached) SHA-256 hex digest keyed by (resolved_path, mtime_ns, size)."""
    resolved = Path(path).resolve()
    st = resolved.stat()
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        cached = _DIGEST_CACHE.get(key)
        if cached is not None:
            _DIGEST_CACHE.move_to_end(key)
            return cached
    hasher = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    with _CACHE_LOCK:
        _DIGEST_CACHE[key] = digest
        _DIGEST_CACHE.move_to_end(key)
        while len(_DIGEST_CACHE) > DIGEST_CACHE_MAX_ENTRIES:
            _DIGEST_CACHE.popitem(last=False)
    return digest


def cached_file_sha256(path: str | Path) -> str | None:
    """Return cached SHA-256 without reading disk if already known for current stat."""
    try:
        resolved = Path(path).resolve()
        st = resolved.stat()
    except OSError:
        return None
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        cached = _DIGEST_CACHE.get(key)
        if cached is not None:
            _DIGEST_CACHE.move_to_end(key)
        return cached


def remember_file_sha256(path: str | Path, digest: str) -> None:
    """Seed the in-memory digest cache for a freshly written or verified file."""
    cleaned = normalize_sha256(digest)
    if not cleaned:
        return
    try:
        resolved = Path(path).resolve()
        st = resolved.stat()
    except OSError:
        return
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        _DIGEST_CACHE[key] = cleaned
        _DIGEST_CACHE.move_to_end(key)
        while len(_DIGEST_CACHE) > DIGEST_CACHE_MAX_ENTRIES:
            _DIGEST_CACHE.popitem(last=False)


def record_asset_sha256(store, path: str | Path, digest: str) -> None:
    """Persist ``_media.sha256`` into an indexed asset row so future dedup lookups avoid disk I/O."""
    cleaned = normalize_sha256(digest)
    if not cleaned or store is None:
        return
    resolved = str(Path(path).resolve())
    remember_file_sha256(resolved, cleaned)
    try:
        with store.connect() as db:
            row = db.execute("SELECT id, metadata FROM assets WHERE path=?", (resolved,)).fetchone()
            if row is None:
                return
            meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else {}
            if not isinstance(meta, dict):
                return
            media_meta = meta.get("_media")
            if not isinstance(media_meta, dict):
                media_meta = {}
                meta["_media"] = media_meta
            if media_meta.get("sha256") == cleaned:
                return
            media_meta["sha256"] = cleaned
            db.execute("UPDATE assets SET metadata=? WHERE id=?", (json.dumps(meta), row["id"]))
    except Exception:
        pass


def asset_sha256(store, path: str | Path, metadata: Mapping[str, Any] | None = None) -> str:
    """Resolve an asset's SHA-256 using catalog metadata -> LRU cache -> streaming read + backfill."""
    resolved = Path(path).resolve()
    try:
        st = resolved.stat()
    except OSError:
        return ""
    if isinstance(metadata, Mapping):
        media_meta = metadata.get("_media")
        if isinstance(media_meta, Mapping):
            recorded = normalize_sha256(media_meta.get("sha256"))
            rec_size = media_meta.get("size")
            rec_mtime = media_meta.get("mtime_ns")
            if recorded and rec_size == st.st_size and rec_mtime == st.st_mtime_ns:
                remember_file_sha256(resolved, recorded)
                return recorded
    digest = file_sha256(resolved)
    if store is not None and digest:
        record_asset_sha256(store, resolved, digest)
    return digest


def _roots_where(roots: Sequence[Path] | None) -> tuple[str, tuple[Any, ...]]:
    if not roots:
        return "", ()
    prefixes = tuple(str(Path(root).resolve()) + os.sep for root in roots)
    clause = "AND (" + " OR ".join("substr(a.path,1,?)=?" for _ in prefixes) + ") "
    params = tuple(val for prefix in prefixes for val in (len(prefix), prefix))
    return clause, params


def find_matching_assets(
    store,
    roots: Sequence[Path] | None,
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Find existing local catalog assets matching any requested SHA-256 digest.

    1. Instant check against persisted ``_media.sha256`` in SQLite.
    2. For remaining requested digests with a known ``size > 0``, lazily hashes only
       local catalog assets with the exact same byte size (and backfills ``_media.sha256``).
    Returns ``{sha256: {"path", "mode", "name", "asset_id", "tags", "favorite"}}``.
    """
    if store is None or not candidates:
        return {}
    wanted_by_digest: dict[str, int] = {}
    for entry in candidates:
        digest = normalize_sha256(entry.get("sha256"))
        if not digest:
            continue
        raw_size = entry.get("size")
        try:
            size = int(raw_size) if raw_size is not None else -1
        except (TypeError, ValueError):
            size = -1
        wanted_by_digest[digest] = max(wanted_by_digest.get(digest, -1), size)
    if not wanted_by_digest:
        return {}

    root_clause, root_params = _roots_where(roots)
    found: dict[str, dict[str, Any]] = {}

    def _row_entry(row) -> dict[str, Any]:
        raw_tags = row["tags"]
        try:
            parsed_tags = json.loads(raw_tags) if isinstance(raw_tags, str) else list(raw_tags or ())
        except ValueError:
            parsed_tags = []
        p = Path(row["path"])
        return {
            "path": str(p),
            "mode": str(row["kind"]),
            "name": p.name,
            "asset_id": str(row["id"]),
            "tags": [str(t).strip() for t in parsed_tags if str(t).strip()],
            "favorite": bool(row["favorite"]),
        }

    # Pass 1: exact SQLite lookup on persisted _media.sha256
    digest_list = list(wanted_by_digest.keys())
    with store.connect() as db:
        placeholders = ",".join("?" for _ in digest_list)
        rows = db.execute(
            "SELECT a.id, a.path, a.kind, a.metadata, COALESCE(n.tags,'[]') AS tags, "
            "COALESCE(n.favorite,0) AS favorite "
            "FROM assets a JOIN media_catalog c ON c.asset_id=a.id "
            "LEFT JOIN annotations n ON n.asset_id=a.id "
            f"WHERE a.available=1 {root_clause}"
            f"AND json_extract(a.metadata, '$._media.sha256') IN ({placeholders})",
            (*root_params, *digest_list),
        ).fetchall()
    for row in rows:
        p = Path(row["path"])
        if not p.is_file():
            continue
        try:
            meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else {}
            media_meta = meta.get("_media") if isinstance(meta, dict) else {}
            rec_sha = normalize_sha256((media_meta or {}).get("sha256"))
            st = p.stat()
            if rec_sha and rec_sha in wanted_by_digest:
                # Verify file wasn't modified externally since digest was recorded.
                if media_meta.get("size") == st.st_size and media_meta.get("mtime_ns") == st.st_mtime_ns:
                    found.setdefault(rec_sha, _row_entry(row))
        except OSError:
            continue

    # Pass 2: lazy size-filtered hashing for pre-existing assets without _media.sha256 yet
    remaining_sizes = {
        size for digest, size in wanted_by_digest.items()
        if digest not in found and size > 0
    }
    if not remaining_sizes:
        return found

    size_list = sorted(remaining_sizes)
    with store.connect() as db:
        size_placeholders = ",".join("?" for _ in size_list)
        size_rows = db.execute(
            "SELECT a.id, a.path, a.kind, a.metadata, COALESCE(n.tags,'[]') AS tags, "
            "COALESCE(n.favorite,0) AS favorite "
            "FROM assets a JOIN media_catalog c ON c.asset_id=a.id "
            "LEFT JOIN annotations n ON n.asset_id=a.id "
            f"WHERE a.available=1 {root_clause}"
            "AND json_extract(a.metadata, '$._media.sha256') IS NULL "
            f"AND CAST(json_extract(a.metadata, '$._media.size') AS INTEGER) IN ({size_placeholders})",
            (*root_params, *size_list),
        ).fetchall()

    backfill: list[tuple[str, str]] = []
    for row in size_rows:
        if len(found) == len(wanted_by_digest):
            break
        p = Path(row["path"])
        if not p.is_file():
            continue
        try:
            digest = file_sha256(p)
        except OSError:
            continue
        backfill.append((str(p), digest))
        if digest in wanted_by_digest and digest not in found:
            found[digest] = _row_entry(row)

    for p_str, digest in backfill:
        record_asset_sha256(store, p_str, digest)

    return found
