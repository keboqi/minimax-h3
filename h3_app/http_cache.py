"""Shared HTTP media caching, stable file version tokens, and RFC 7232 conditional 304 responses."""

from __future__ import annotations

from datetime import timezone
from email.utils import formatdate, parsedate_to_datetime
import hashlib
import os
from pathlib import Path
import stat
from typing import Iterable, Mapping

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response

IMMUTABLE_MEDIA_CACHE = "private, max-age=31536000, immutable"
REVALIDATE_MEDIA_CACHE = "private, no-cache"


def file_version(path: str | os.PathLike[str] | None) -> str:
    """Stable URL-safe version token derived from a file's mtime_ns and byte size."""
    if not path:
        return ""
    try:
        st = Path(path).stat()
    except OSError:
        return ""
    return f"{st.st_mtime_ns}-{st.st_size}"


def etag_for_stat(st: os.stat_result) -> str:
    """Strong ETag matching Starlette's FileResponse calculation."""
    etag_base = f"{st.st_mtime}-{st.st_size}"
    return f'"{hashlib.md5(etag_base.encode(), usedforsecurity=False).hexdigest()}"'


def _strip_weak_etag(tag: str) -> str:
    cleaned = tag.strip()
    if cleaned.startswith(("W/", "w/")):
        return cleaned[2:].strip()
    return cleaned


def _etag_matches(header_value: str, etag: str) -> bool:
    if not header_value or not etag:
        return False
    target = _strip_weak_etag(etag)
    for part in header_value.split(","):
        token = part.strip()
        if token == "*" or _strip_weak_etag(token) == target:
            return True
    return False


def is_not_modified(request: Request | None, etag: str, *, mtime: float | None = None) -> bool:
    """Return True when conditional GET/HEAD headers match the current resource."""
    if request is None or request.method.upper() not in ("GET", "HEAD"):
        return False
    if "range" in request.headers:
        return False
    if_none_match = request.headers.get("if-none-match")
    if if_none_match:
        return _etag_matches(if_none_match, etag)
    if_modified_since = request.headers.get("if-modified-since")
    if if_modified_since and mtime is not None:
        try:
            since = parsedate_to_datetime(if_modified_since)
        except (TypeError, ValueError):
            return False
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        return int(mtime) <= int(since.timestamp())
    return False


def cache_control_for(
    request: Request | None,
    version: str | None = None,
    *,
    accepted_versions: Iterable[str] = (),
    immutable: bool = False,
    download: bool = False,
    default: str = "private, max-age=3600",
    unversioned: str | None = None,
) -> str:
    """Resolve Cache-Control: immutable when content-addressed or ?v= matches, else revalidate/default."""
    if download:
        return default
    if immutable:
        return IMMUTABLE_MEDIA_CACHE
    valid = {str(v) for v in (version, *accepted_versions) if v}
    if valid and request is not None:
        provided = (request.query_params.get("v") or "").strip()
        if provided:
            return IMMUTABLE_MEDIA_CACHE if provided in valid else REVALIDATE_MEDIA_CACHE
        return unversioned if unversioned is not None else REVALIDATE_MEDIA_CACHE
    return default


def conditional_response(
    request: Request | None,
    content: bytes | str,
    *,
    media_type: str,
    etag: str | None = None,
    cache: str | None = None,
    cache_control: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """Return 304 Not Modified when conditional headers match, otherwise return the payload with ETag."""
    resolved_cache = (
        cache_control if cache_control is not None
        else cache if cache is not None
        else REVALIDATE_MEDIA_CACHE
    )
    if not etag:
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        etag = f'"{hashlib.sha256(raw).hexdigest()[:24]}"'
    resp_headers = {"Cache-Control": resolved_cache, "ETag": etag, **(dict(headers) if headers else {})}
    if request is not None and "no-store" not in resolved_cache.lower() and is_not_modified(request, etag):
        return Response(status_code=304, headers=resp_headers)
    return Response(content=content, media_type=media_type, headers=resp_headers)


def cached_file_response(
    path: str | os.PathLike[str] | None,
    *,
    request: Request | None = None,
    cache: str = "private, max-age=3600",
    media_type: str | None = None,
    filename: str | None = None,
    version: str | None = None,
    accepted_versions: Iterable[str] = (),
    immutable: bool = False,
    unversioned_cache: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """Serve ``path`` with ETag/Last-Modified 304 support and version-aware caching, or 404 when missing."""
    if not path:
        raise HTTPException(status_code=404, detail="File not found")
    file = Path(path)
    try:
        st = file.stat()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc
    if not stat.S_ISREG(st.st_mode):
        raise HTTPException(status_code=404, detail="File not found")
    resolved_cache = cache_control_for(
        request,
        version=version,
        accepted_versions=accepted_versions,
        immutable=immutable,
        download=filename is not None,
        default=cache,
        unversioned=unversioned_cache,
    )
    etag = etag_for_stat(st)
    last_modified = formatdate(st.st_mtime, usegmt=True)
    resp_headers = {
        "Cache-Control": resolved_cache,
        "ETag": etag,
        "Last-Modified": last_modified,
        **(dict(headers) if headers else {}),
    }
    if file.suffix.lower() == ".svg" and filename is None:
        resp_headers["Content-Security-Policy"] = "sandbox"
    if (
        request is not None
        and "no-store" not in resolved_cache.lower()
        and is_not_modified(request, etag, mtime=st.st_mtime)
    ):
        return Response(status_code=304, headers=resp_headers)
    return FileResponse(file, media_type=media_type, filename=filename, stat_result=st, headers=resp_headers)
