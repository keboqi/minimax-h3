#!/usr/bin/env python3
"""Shared MiniMax H3 model inventory and Hugging Face provisioning.

This module is intentionally independent of Gradio, ComfyUI, and Modal so the
local and Modal deployment paths use exactly the same model sources, manifest
rules, parallel download behavior, and generated h3_models.json schema.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import errno
import uuid
import hashlib
from contextlib import contextmanager
from threading import RLock
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen

from h3_model_catalog import *  # noqa: F401,F403
from h3_model_catalog import _build_config, _profile_config  # noqa: F401


_HF_SESSION_LOCK = RLock()
_HF_SESSION_TOKENS: dict[str, str] = {}


def _current_session_owner() -> str | None:
    try:
        from h3_app.llm.gemini import current_owner
    except ImportError:
        return None
    return current_owner()


def mask_hf_token(token: str) -> str:
    """Return a non-recoverable masked representation for status UI."""
    cleaned = str(token or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) >= 10:
        return f"{cleaned[:4]}…{cleaned[-4:]}"
    return "••••"


def set_session_hf_token(owner: str, token: str | None) -> None:
    """Store an in-memory temporary Hugging Face token for ``owner`` (never written to disk)."""
    normalized_owner = str(owner or "").strip()
    if not normalized_owner:
        raise ValueError("A valid browser session is required to store a session Hugging Face token.")
    cleaned = str(token or "").strip()
    with _HF_SESSION_LOCK:
        if cleaned:
            _HF_SESSION_TOKENS[normalized_owner] = cleaned
        else:
            _HF_SESSION_TOKENS.pop(normalized_owner, None)


def clear_session_hf_token(owner: str) -> None:
    """Remove any in-memory session Hugging Face token for ``owner``."""
    normalized_owner = str(owner or "").strip()
    if not normalized_owner:
        return
    with _HF_SESSION_LOCK:
        _HF_SESSION_TOKENS.pop(normalized_owner, None)


def session_hf_token(owner: str | None = None) -> str:
    """Return the in-memory session Hugging Face token for ``owner`` or the current context."""
    target = str(owner).strip() if owner is not None else (_current_session_owner() or "")
    if not target:
        return ""
    with _HF_SESSION_LOCK:
        return _HF_SESSION_TOKENS.get(target, "")


def _env_hf_token() -> str:
    return str(os.getenv("HF_TOKEN") or os.getenv("hf_token") or "").strip()


def _cli_hf_token() -> str | None:
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    tok = get_token()
    return str(tok).strip() or None if tok else None


def session_hf_token_status(owner: str | None = None) -> dict[str, Any]:
    """Non-secret summary of the active Hugging Face token source for ``owner``."""
    saved = session_hf_token(owner)
    env_set = bool(_env_hf_token())
    cli_set = bool(_cli_hf_token()) if not env_set else False
    if saved:
        active_source = "session"
    elif env_set:
        active_source = "env"
    elif cli_set:
        active_source = "cli"
    else:
        active_source = "none"
    return {
        "session_set": bool(saved),
        "env_set": env_set,
        "cli_set": cli_set,
        "active_source": active_source,
        "masked": mask_hf_token(saved) if saved else "",
    }


def resolve_hf_token(token: str | None = None) -> str | None:
    """Resolve an explicit token, then the active session token, then HF_TOKEN, then HF CLI login."""
    explicit = str(token or "").strip()
    if explicit:
        return explicit
    sess = session_hf_token()
    if sess:
        return sess
    configured = _env_hf_token()
    if configured:
        return configured

    # ``hf auth login`` persists the active token under HF_HOME. Using the Hub
    # helper keeps standalone launches aligned with the CLI's path overrides
    # and multi-token selection instead of assuming ~/.cache/huggingface/token.
    from huggingface_hub import get_token

    return get_token()



_MANIFEST_THREAD_LOCK = RLock()
_PATH_THREAD_LOCKS: dict[str, RLock] = {}


@contextmanager
def model_manifest_lock(path: Path):
    """Coordinate installers and UI preparation across threads and processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    # A global thread lock would serialize unrelated model transfers too.
    with _MANIFEST_THREAD_LOCK:
        thread_lock = _PATH_THREAD_LOCKS.setdefault(os.path.normcase(str(lock_path.absolute())), RLock())
    with thread_lock, lock_path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_json(path: Path, default: Any):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.partial")
    try:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def model_manifest_key(spec: ModelSpec) -> str:
    return f"{spec.folder}/{spec.local_name}"


def model_file_matches_manifest(
    root: Path,
    manifest: dict[str, Any],
    spec: ModelSpec,
) -> bool:
    """Return whether a local model matches its recorded source and size."""
    path = Path(root) / spec.folder / spec.local_name
    try:
        size = model_file_size(path)
    except OSError:
        return False
    return size is not None and model_size_matches_manifest(manifest, spec, size)


def model_file_size(path: Path) -> int | None:
    """Read presence and size from a single filesystem observation."""
    import stat

    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def model_size_matches_manifest(manifest: dict[str, Any], spec: ModelSpec, size: int) -> bool:
    """Check an already inspected regular file against its recorded source and size."""
    if size < spec.minimum_size:
        return False

    files = manifest.get("files", {})
    if not isinstance(files, dict):
        return False
    entry = files.get(model_manifest_key(spec), {})
    if not isinstance(entry, dict):
        return False
    recorded_size = entry.get("size")
    return (
        entry.get("repo_id") == spec.repo_id
        and (spec.revision is None or entry.get("repo_revision") == spec.revision)
        # A renamed remote file with the same pinned content can keep its local
        # name and manifest. Unpinned models still require an exact source path.
        and (entry.get("filename") == spec.filename or (
            spec.expected_sha256 is not None
            and entry.get("sha256") == spec.expected_sha256
        ))
        and isinstance(recorded_size, int)
        and recorded_size == size
        and (
            spec.expected_sha256 is None or entry.get("sha256") == spec.expected_sha256
        )
    )


def stale_model_keys(
    *,
    root: Path,
    manifest_path: Path,
    model_keys: Iterable[str],
) -> list[str]:
    """Return selected model keys missing or stale against the local manifest."""
    selected = tuple(model_keys)
    unknown = sorted(set(selected) - set(MODEL_SPECS))
    if unknown:
        raise KeyError("Unknown model keys: " + ", ".join(unknown))
    manifest = read_json(manifest_path, {"files": {}})
    if not isinstance(manifest, dict):
        manifest = {"files": {}}
    return [
        key
        for key in selected
        if not model_file_matches_manifest(root, manifest, MODEL_SPECS[key])
    ]


def metadata_value(value: Any, name: str):
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


_HF_RATE_LIMIT_RETRIES = 4
_HF_HTTP_DOWNLOAD_RETRIES = 8
_HF_PROGRESS_INTERVAL_S = 5.0
_HF_HTTP_CHUNK_BYTES = 4 * 1024 * 1024
_RATELIMIT_WAIT_RE = re.compile(r"\bt=(\d+)", re.IGNORECASE)


def _format_bytes(num_bytes: float) -> str:
    value = max(0.0, float(num_bytes))
    for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if value >= scale:
            return f"{value / scale:.2f} {unit}" if unit == "GiB" else f"{value / scale:.1f} {unit}"
    return f"{int(value)} B"


def _format_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    minutes, sec = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def _iter_exception_chain(exc: BaseException):
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        yield curr
        curr = curr.__cause__ or curr.__context__


def _is_rate_limit_error(exc: BaseException) -> bool:
    for err in _iter_exception_chain(exc):
        resp = getattr(err, "response", None)
        if getattr(resp, "status_code", None) == 429 or getattr(err, "code", None) == 429:
            return True
        text = str(err).lower()
        if "429" in text or "too many requests" in text or "rate limit" in text or "ratelimit" in text:
            return True
    return False


def _retry_after_seconds(exc: BaseException, attempt: int) -> float:
    scale = float(os.getenv("H3_HF_RETRY_SLEEP_SCALE", "1.0") or "1.0")
    for err in _iter_exception_chain(exc):
        headers = getattr(getattr(err, "response", None), "headers", None) or getattr(err, "headers", None)
        if headers:
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
            if retry_after:
                try:
                    return max(0.0, min(60.0, float(retry_after)) * scale)
                except ValueError:
                    pass
            ratelimit = headers.get("RateLimit") or headers.get("ratelimit")
            if ratelimit:
                match = _RATELIMIT_WAIT_RE.search(str(ratelimit))
                if match:
                    return max(0.0, min(60.0, float(match.group(1))) * scale)
    return max(0.0, min(30.0, 4.0 * (2 ** max(0, attempt))) * scale)


def _configure_xet_env() -> None:
    """Keep Xet fast while capping range-GET concurrency so giant files avoid 429 storms."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "8")
    os.environ.setdefault("HF_XET_CLIENT_AC_INITIAL_DOWNLOAD_CONCURRENCY", "8")
    os.environ.setdefault("HF_XET_CLIENT_AC_MAX_DOWNLOAD_CONCURRENCY", "12")


def _log_download_progress(
    log_prefix: str,
    label: str,
    done: int,
    total: int | None,
    elapsed_s: float,
    *,
    phase: str = "",
) -> None:
    speed = done / elapsed_s if elapsed_s > 0.05 else 0.0
    phase_tag = f" ({phase})" if phase else ""
    if total and total > 0:
        pct = min(100.0, (done / total) * 100.0)
        eta = f" · ETA {_format_eta((total - done) / speed)}" if speed > 1024 and done < total else ""
        speed_part = f" · {_format_bytes(speed)}/s" if speed > 0 else ""
        print(
            f"{log_prefix} {label}{phase_tag}: {_format_bytes(done)} / {_format_bytes(total)} "
            f"({pct:.1f}%{speed_part}{eta})",
            flush=True,
        )
    else:
        speed_part = f" ({_format_bytes(speed)}/s)" if speed > 0 else ""
        print(f"{log_prefix} {label}{phase_tag}: {_format_bytes(done)}{speed_part}", flush=True)


def _make_console_tqdm_class(
    log_prefix: str,
    label: str,
    expected_size: int | None = None,
    *,
    interval_s: float = _HF_PROGRESS_INTERVAL_S,
):
    """Return a tqdm subclass that emits line-buffered progress updates to backend console logs."""
    try:
        from huggingface_hub.utils.tqdm import tqdm as _BaseTqdm
    except Exception:
        return None

    class _ConsoleProgressTqdm(_BaseTqdm):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("disable", True)
            super().__init__(*args, **kwargs)
            self._h3_started = time.monotonic()
            self._h3_last_log = 0.0
            self._h3_last_logged_n = -1
            self._h3_byte_unit = kwargs.get("unit") == "B"
            desc = str(kwargs.get("desc") or getattr(self, "desc", "") or "").lower()
            if "reconstruct" in desc:
                self._h3_phase = "writing"
            elif "download" in desc:
                self._h3_phase = "transfer"
            else:
                self._h3_phase = ""

        def _h3_should_track(self) -> bool:
            unit = str(getattr(self, "unit", "") or "")
            total = getattr(self, "total", None) or expected_size or 0
            return self._h3_byte_unit or unit == "B" or total >= MIN_VALID_MODEL_BYTES

        def _h3_emit(self, *, force: bool = False) -> None:
            if not self._h3_should_track():
                return
            n = int(getattr(self, "n", 0) or 0)
            if n <= 0 or (not force and n == self._h3_last_logged_n):
                return
            now = time.monotonic()
            total = int(getattr(self, "total", 0) or 0) or (int(expected_size) if expected_size else None)
            if not force and self._h3_last_log > 0 and (now - self._h3_last_log) < interval_s:
                return
            if force and n == self._h3_last_logged_n:
                return
            self._h3_last_log = now
            self._h3_last_logged_n = n
            _log_download_progress(
                log_prefix,
                label,
                n,
                total,
                max(0.001, now - self._h3_started),
                phase=self._h3_phase,
            )

        def update(self, n=1):
            # Disabled tqdm bars skip their counter update in redirected consoles.
            if self.disable:
                self.n += n
            res = super().update(n)
            self._h3_emit(force=False)
            return res

        def close(self):
            try:
                self._h3_emit(force=True)
            finally:
                super().close()

    return _ConsoleProgressTqdm


def _fetch_repo(repo_id: str, token: str | None, revision: str = "main"):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    for attempt in range(_HF_RATE_LIMIT_RETRIES + 1):
        try:
            info = api.model_info(
                repo_id,
                revision=revision,
                files_metadata=True,
            )
            return info.sha, {item.rfilename: item for item in info.siblings}
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= _HF_RATE_LIMIT_RETRIES:
                raise
            wait = _retry_after_seconds(exc, attempt)
            print(
                f"[h3-models] metadata rate-limited (429) for {repo_id}; retrying in {wait:.0f}s…",
                flush=True,
            )
            if wait > 0:
                time.sleep(wait)


def _fetch_repositories(
    repo_ids: list[str | tuple[str, str]],
    token: str | None,
    metadata_workers: int,
) -> dict[str | tuple[str, str], tuple[str, dict[str, Any]] | Exception]:
    results: dict[str | tuple[str, str], tuple[str, dict[str, Any]] | Exception] = {}
    workers = max(1, min(metadata_workers, len(repo_ids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for source in repo_ids:
            if isinstance(source, str):
                future = pool.submit(_fetch_repo, source, token)
            else:
                future = pool.submit(_fetch_repo, source[0], token, source[1])
            futures[future] = source
        for future in as_completed(futures):
            repo_id = futures[future]
            try:
                results[repo_id] = future.result()
            except Exception as exc:
                results[repo_id] = exc
    return results


def _plan_model(
    *,
    root: Path,
    manifest: dict[str, Any],
    repo_results: dict[str | tuple[str, str], tuple[str, dict[str, Any]] | Exception],
    key: str,
    spec: ModelSpec,
    log_prefix: str,
) -> dict[str, Any]:
    dest = root / spec.folder / spec.local_name
    manifest_key = model_manifest_key(spec)
    old = manifest.setdefault("files", {}).get(manifest_key, {})

    repo_result = repo_results[(spec.repo_id, spec.revision) if spec.revision else spec.repo_id]
    if isinstance(repo_result, Exception):
        if spec.revision and not model_file_matches_manifest(root, manifest, spec):
            raise RuntimeError(f"Cannot verify pinned model {key}: {repo_result}") from repo_result
        if spec.revision and spec.expected_sha256:
            _verify_pinned_model(dest, spec)
        if dest.is_file() and dest.stat().st_size >= spec.minimum_size:
            print(
                f"{log_prefix} WARNING remote check failed for {key}; "
                f"reusing {dest}: {repo_result}",
                flush=True,
            )
            return {
                "key": key,
                "spec": spec,
                "dest": dest,
                "manifest_key": manifest_key,
                "remote_ok": False,
                "needs_download": False,
            }
        raise RuntimeError(
            f"Cannot check or download {key}: {repo_result}"
        ) from repo_result

    revision, files = repo_result
    if spec.revision and revision != spec.revision:
        raise RuntimeError(f"Unexpected revision for {key}: {revision} != {spec.revision}")
    sibling = files.get(spec.filename)
    if sibling is None:
        raise FileNotFoundError(f"{spec.repo_id}/{spec.filename} is not present")

    lfs = getattr(sibling, "lfs", None)
    sha256 = metadata_value(lfs, "sha256")
    size = getattr(sibling, "size", None) or metadata_value(lfs, "size")
    blob_id = getattr(sibling, "blob_id", None)
    identity = sha256 or blob_id or f"{revision}:{spec.filename}:{size}"
    if spec.expected_sha256 and sha256 != spec.expected_sha256:
        raise RuntimeError(
            f"Unexpected SHA-256 for {spec.repo_id}/{spec.filename}: "
            f"{sha256 or 'missing'} != {spec.expected_sha256}"
        )

    valid = dest.is_file() and dest.stat().st_size >= spec.minimum_size
    size_ok = size is None or (valid and dest.stat().st_size == int(size))
    identity_ok = old.get("remote_identity") == identity and (
        spec.revision is None or model_file_matches_manifest(root, manifest, spec)
    )
    needs_download = not (valid and size_ok and identity_ok)

    if needs_download:
        if not valid:
            reason = "missing"
        elif not old:
            reason = "untracked local file; refreshing once"
        elif not identity_ok:
            reason = "remote file changed"
        else:
            reason = "local size mismatch"
        print(f"{log_prefix} queued {dest.name} ({reason})", flush=True)
    else:
        print(
            f"{log_prefix} up to date {dest.name} ({str(identity)[:16]})",
            flush=True,
        )

    return {
        "key": key,
        "spec": spec,
        "dest": dest,
        "manifest_key": manifest_key,
        "remote_ok": True,
        "revision": revision,
        "sha256": sha256,
        "size": int(size) if size is not None else None,
        "blob_id": blob_id,
        "identity": identity,
        "needs_download": needs_download,
    }


def _remove_hf_cache(
    cached: Path,
    plan: dict[str, Any] | None = None,
    log_prefix: str = "[h3-cache]",
) -> None:
    """Remove redundant Hugging Face cache files and blobs after copying to dest.

    On Linux (e.g. AWS EC2 g4 instance), hf_hub_download creates a symlink in
    snapshots/ pointing to blobs/. On Windows, it creates a copy or hardlink.
    This helper unlinks the snapshot reference and removes its blob only when no
    other snapshot still references it.
    """
    try:
        dest = plan.get("dest") if plan else None
        if not cached.exists() and not cached.is_symlink():
            return
        # Safety guard: never delete the final destination model file
        if dest and (cached.resolve() == dest.resolve() or cached == dest):
            return

        # Only remove a Hub snapshot file. An unexpected download path must not
        # cause us to delete a model supplied directly from another directory.
        snapshot_root = next(
            (parent for parent in cached.parents if parent.name == "snapshots"),
            None,
        )
        if snapshot_root is None or not snapshot_root.parent.name.startswith("models--"):
            return
        repo_dir = snapshot_root.parent

        resolved = None
        try:
            resolved = cached.resolve()
        except OSError:
            pass

        cached_ino = None
        try:
            cached_ino = cached.stat().st_ino
        except OSError:
            pass

        # 1. Unlink the snapshot reference
        try:
            cached.unlink(missing_ok=True)
        except OSError:
            pass

        if repo_dir.is_dir():
            blobs_dir = repo_dir / "blobs"
            if blobs_dir.is_dir():
                blob_candidates = set()
                if resolved is not None and resolved.parent == blobs_dir:
                    blob_candidates.add(resolved)
                if plan:
                    for id_key in ("sha256", "blob_id"):
                        blob_val = plan.get(id_key)
                        if blob_val and isinstance(blob_val, str):
                            blob_file = blobs_dir / blob_val
                            if blob_file.is_file() and cached_ino is not None:
                                try:
                                    if blob_file.stat().st_ino == cached_ino:
                                        blob_candidates.add(blob_file)
                                except OSError:
                                    pass
                if cached_ino is not None:
                    try:
                        for entry in blobs_dir.iterdir():
                            if entry.is_file():
                                try:
                                    if entry.stat().st_ino == cached_ino:
                                        blob_candidates.add(entry)
                                except OSError:
                                    pass
                    except OSError:
                        pass

                snapshots_dir = repo_dir / "snapshots"
                for blob_file in blob_candidates:
                    try:
                        # Hard links still in use have more than one directory entry;
                        # the destination may be one of them (_download_model links it).
                        blob_stat = blob_file.stat()
                        own_links = 1
                        try:
                            dest_stat = dest.stat() if dest else None
                        except OSError:
                            dest_stat = None
                        if dest_stat and (dest_stat.st_dev, dest_stat.st_ino) == (blob_stat.st_dev, blob_stat.st_ino):
                            own_links = 2
                        if blob_stat.st_nlink > own_links:
                            continue
                        # Symlinks do not increase st_nlink; check every snapshot.
                        if snapshots_dir.is_dir() and any(
                            snapshot.is_symlink() and snapshot.resolve() == blob_file
                            for snapshot in snapshots_dir.rglob("*")
                        ):
                            continue
                        blob_file.unlink(missing_ok=True)
                    except OSError:
                        pass

            # 4. Clean up empty parent directories up to repo_dir
            curr = cached.parent
            while curr != repo_dir and curr != curr.parent:
                try:
                    if curr.is_dir() and not any(curr.iterdir()):
                        curr.rmdir()
                    else:
                        break
                except OSError:
                    break
                curr = curr.parent

            # Clean up empty cache directories. Refs and negative lookup entries
            # are useful only while a snapshot or blob remains in this repository.
            for sub_name in ("snapshots", "blobs", "refs"):
                sub_path = repo_dir / sub_name
                try:
                    if sub_name == "refs" and not any(
                        (repo_dir / name).exists() for name in ("snapshots", "blobs")
                    ):
                        shutil.rmtree(sub_path)
                    if sub_path.is_dir() and not any(sub_path.iterdir()):
                        sub_path.rmdir()
                except OSError:
                    pass

            if not any((repo_dir / name).exists() for name in ("snapshots", "blobs")):
                shutil.rmtree(repo_dir / ".no_exist", ignore_errors=True)

            locks_path = repo_dir / ".locks"
            try:
                if locks_path.is_dir():
                    for lock_file in locks_path.iterdir():
                        if lock_file.is_file() and lock_file.stat().st_size == 0:
                            try:
                                lock_file.unlink(missing_ok=True)
                            except OSError:
                                pass
                    if not any(locks_path.iterdir()):
                        locks_path.rmdir()
            except OSError:
                pass

            try:
                if repo_dir.is_dir() and not any(repo_dir.iterdir()):
                    repo_dir.rmdir()
            except OSError:
                pass
    except Exception as exc:
        print(
            f"{log_prefix} note: cache cleanup skipped for {cached.name}: {exc}",
            flush=True,
        )


def prune_hf_cache(
    repo_ids: Iterable[str] | None = None,
    log_prefix: str = "[h3-cache]",
) -> int:
    """Free disk space by deleting cached Hugging Face revisions and duplicate blobs.

    Scans Hugging Face hub cache for repositories managed by MiniMax H3.
    Since models are copied to ComfyUI/models/<folder>/, hub cache entries
    are duplicates that consume disk space (crucial for 237GB g4 instances).
    """
    total_freed = 0
    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return 0

    cache_dir = Path(HF_HUB_CACHE).expanduser().resolve()
    if not cache_dir.exists() or not cache_dir.is_dir():
        return 0

    if repo_ids is None:
        target_repos = {spec.repo_id for spec in MODEL_SPECS.values()}
    else:
        target_repos = set(repo_ids)

    # 1. First attempt programmatic revision deletion via scan_cache_dir
    try:
        cache_info = scan_cache_dir(cache_dir=cache_dir)
        revisions_to_delete = []
        for repo in cache_info.repos:
            if repo.repo_id in target_repos:
                for rev in repo.revisions:
                    revisions_to_delete.append(rev.commit_hash)
        if revisions_to_delete:
            strategy = cache_info.delete_revisions(*revisions_to_delete)
            freed = strategy.expected_freed_size
            strategy.execute()
            total_freed += freed
            print(
                f"{log_prefix} pruned {len(revisions_to_delete)} cached HF revision(s), "
                f"freed {strategy.expected_freed_size_str}",
                flush=True,
            )
    except Exception:
        # scan_cache_dir can raise if cache contains corrupted files; continue with direct cleanup
        pass

    # 2. Direct cleanup of any remaining repo cache directories for target repos
    for repo_id in target_repos:
        folder_name = f"models--{repo_id.replace('/', '--')}"
        repo_path = cache_dir / folder_name
        if repo_path.is_dir():
            try:
                for root_dir, _, files in os.walk(repo_path):
                    for f in files:
                        try:
                            fp = Path(root_dir) / f
                            if fp.is_file() and not fp.is_symlink():
                                total_freed += fp.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(repo_path, ignore_errors=True)
            except OSError:
                pass

    return total_freed


def cleanup_local_dir_hf_cache(
    local_dir: Path | str,
    *,
    prune_sibling_prefix: str = "",
) -> None:
    """Remove temporary `.hf_cache`, `.cache`, and HF Xet caches after a `local_dir` download,
    and optionally prune older revision directories matching `prune_sibling_prefix`."""
    target = Path(local_dir)
    for sub in (".hf_cache", ".cache"):
        shutil.rmtree(target / sub, ignore_errors=True)
    for env_key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            shutil.rmtree(Path(raw).expanduser() / "xet", ignore_errors=True)
    shutil.rmtree(Path.home() / ".cache" / "huggingface" / "xet", ignore_errors=True)
    if prune_sibling_prefix and target.parent.is_dir():
        prefix_low = prune_sibling_prefix.lower()
        for sibling in target.parent.iterdir():
            if sibling.name == target.name or sibling.name.startswith("."):
                continue
            if not sibling.name.lower().startswith(prefix_low):
                continue
            if sibling.is_dir() or sibling.is_symlink():
                try:
                    if sibling.is_symlink():
                        resolved = sibling.resolve()
                        sibling.unlink(missing_ok=True)
                        if resolved.is_dir() and "/dev/shm/" in resolved.as_posix():
                            shutil.rmtree(resolved, ignore_errors=True)
                    else:
                        shutil.rmtree(sibling, ignore_errors=True)
                except OSError:
                    pass


def _verify_pinned_model(path: Path, spec: ModelSpec) -> None:
    if spec.revision and spec.expected_sha256:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != spec.expected_sha256:
            raise RuntimeError(f"Downloaded SHA-256 mismatch for {spec.filename}: {actual} != {spec.expected_sha256}")


# Keeping checkpoints in RAM (Colab's notebook sets H3_RAM_MODELS_DIR to a tmpfs folder):
# a file downloads there and its ComfyUI path becomes a symlink to it, so the bytes never
# touch the disk. Colab's disk writes about 340 MB/s and lets only ~2% of RAM wait to be
# written, so tens of gigabytes on disk stall every other writer, setup included. Files go
# to RAM only while this much system RAM and tmpfs space would stay free; otherwise to disk.
RAM_MODELS_ENV = "H3_RAM_MODELS_DIR"
RAM_HEADROOM_BYTES = 32 * 1024**3
RAM_DIR_HEADROOM_BYTES = 8 * 1024**3
# Qwen Image 2.1 checkpoints always use RAM when it is enabled; route_to_ram adds others
# (h3_prepare: the defaults it preloads).
_RAM_KEY_PREFIXES = ("qwen_image21_",)
_ram_keys: set[str] = set()
_ram_lock = RLock()
_ram_reserved = 0


def route_to_ram(keys: Iterable[str]) -> None:
    """Download these model keys into RAM too, when H3_RAM_MODELS_DIR is set and has room."""
    _ram_keys.update(keys)


def ram_models_dir() -> Path | None:
    configured = os.environ.get(RAM_MODELS_ENV, "").strip()
    return Path(configured) if configured else None


def _available_memory() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _reserve_ram(plan: dict[str, Any]) -> Path | None:
    """The RAM folder for this download with its size reserved, or None to use the disk.

    Reservations count downloads still in flight, so parallel workers cannot all claim
    the same free space; release with _release_ram once the file is complete.
    """
    key = plan["key"]
    if not (key in _ram_keys or key.startswith(_RAM_KEY_PREFIXES)):
        return None
    size = plan.get("size")
    root = ram_models_dir()
    if root is not None and isinstance(size, int) and size > 0 and "spec" in plan:
        # Partial cache bytes already occupy RAM; reserve only what is left.
        cache = _model_download_cache(root, plan)
        try:
            remaining = max(1, size - _directory_bytes(cache))
        except OSError:
            return None
        plan["ram_reserved_bytes"] = remaining
        return reserve_ram_bytes(remaining)
    return reserve_ram_bytes(size)


def reserve_ram_bytes(size: int | None) -> Path | None:
    """H3_RAM_MODELS_DIR with ``size`` bytes reserved there, or None when RAM is off or short.

    The headroom counts reservations still downloading (across processes on Linux), so parallel
    downloads cannot all claim the same free space; release with _release_ram.
    """
    global _ram_reserved
    root = ram_models_dir()
    if root is None or not isinstance(size, int) or size <= 0:
        return None
    with _ram_lock:
        previous = _ram_reserved
        try:
            root.mkdir(parents=True, exist_ok=True)
            with _shared_ram_reservations(root) as reservations:
                free = shutil.disk_usage(root).free
                reserved = _ram_reserved + sum(
                    value for pid, value in reservations.items() if pid != str(os.getpid()))
                if (free - reserved < size + RAM_DIR_HEADROOM_BYTES
                        or _available_memory() - reserved < size + RAM_HEADROOM_BYTES):
                    return None
                _ram_reserved += size
                reservations[str(os.getpid())] = _ram_reserved
        except OSError:
            _ram_reserved = previous
            return None
        return root


@contextmanager
def _shared_ram_reservations(root: Path | None):
    """Linux tmpfs users in separate processes share the same headroom budget."""
    if root is None or os.name == "nt":
        yield {}
        return
    path = root / ".h3-ram-reservations.json"
    with model_manifest_lock(path):
        saved = read_json(path, {})
        live = {pid: size for pid, size in saved.items()
                if pid.isdecimal() and isinstance(size, int) and size >= 0
                and Path(f"/proc/{pid}").exists()} if isinstance(saved, dict) else {}
        try:
            yield live
        finally:
            write_json_atomic(path, live)


def _release_ram(size: int) -> None:
    global _ram_reserved
    with _ram_lock:
        _ram_reserved = max(0, _ram_reserved - size)
        try:
            with _shared_ram_reservations(ram_models_dir()) as reservations:
                reservations[str(os.getpid())] = _ram_reserved
        except OSError:
            # A missing/full tmpfs must not mask the original transfer failure.
            pass


def hub_snapshot_bytes(repo_id: str, revision: str | None = None, token: str | None = None) -> int | None:
    """A whole repository snapshot's size from the Hub, or None when it cannot be read."""
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=resolve_hf_token(token)).model_info(repo_id, revision=revision, files_metadata=True)
        return sum(int(sibling.size or 0) for sibling in info.siblings) or None
    except Exception:
        return None


@contextmanager
def ram_directory(target: Path, size: int | None, *, log=print, new: bool = True):
    """Let a whole-folder download (snapshot_download into ``target``) land in RAM.

    With room for ``size`` bytes (and ``new``), ``target`` becomes a symlink to a folder
    under H3_RAM_MODELS_DIR for the download inside the block; otherwise it stays (or is
    left to become) a normal folder on disk. A RAM download from earlier in this runtime
    resumes there while RAM still has room for the rest, else its partial files are
    dropped and it starts again on disk. A link left dangling by an ended runtime is
    removed either way, so the download starts clean. Yields whether RAM is used.
    """
    target = Path(target)
    if target.is_symlink() and not target.exists():
        target.unlink()
    if target.is_symlink():  # already in RAM from earlier in this runtime
        folder = target.resolve()
        have = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
        remaining = max(0, size - have) if isinstance(size, int) else 0
        if not remaining:  # complete, or the size is unknown
            yield True
            return
        if reserve_ram_bytes(remaining) is not None:
            try:
                yield True
            finally:
                _release_ram(remaining)
            return
        log(f"[colab-ram] {target.name}: not enough free RAM to finish; downloading to disk")
        target.unlink()
        shutil.rmtree(folder, ignore_errors=True)
    if not new or target.exists() or ram_models_dir() is None:  # a disk copy, perhaps partial, keeps resuming there
        yield False
        return
    root = reserve_ram_bytes(size)
    if root is None:
        log(f"[colab-ram] {target.name}: not enough free RAM; downloading to disk")
        yield False
        return
    try:
        ram_folder = root / target.parent.name / target.name
        ram_folder.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(ram_folder, target_is_directory=True)
        log(f"[colab-ram] {target.name} downloads into RAM: {ram_folder}")
        yield True
    finally:
        _release_ram(size)


def _model_download_cache(root: Path, plan: dict[str, Any]) -> Path:
    """Private, resumable cache shared only by requests for this exact source.

    Grouped by destination, so a transfer can find ones its source has superseded.
    """
    spec = plan["spec"]
    dest = str(plan["dest"].absolute())
    source = json.dumps([spec.repo_id, spec.filename, plan["revision"], plan.get("identity")],
                        separators=(",", ":"))
    return (root / ".hf-download-cache" / hashlib.sha256(dest.encode()).hexdigest()
            / hashlib.sha256(source.encode()).hexdigest())


def _clear_download_caches(cache: Path) -> None:
    """Drop every transfer for ``cache``'s destination; callers hold its lock."""
    shutil.rmtree(cache.parent, ignore_errors=True)


def _drop_superseded_caches(cache: Path) -> None:
    """A changed source can never resume these bytes; only this cache remains useful."""
    if cache.parent.is_dir():
        for sibling in cache.parent.iterdir():
            if sibling != cache:
                shutil.rmtree(sibling, ignore_errors=True)


def _directory_bytes(path: Path) -> int:
    """Count allocated bytes once (Hub snapshots may link to their blobs)."""
    total = 0
    seen = set()
    for item in path.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        stat = item.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in seen:
            seen.add(identity)
            total += getattr(stat, "st_blocks", (stat.st_size + 511) // 512) * 512
    return total


def _resolve_direct_download_url(
    spec: ModelSpec,
    revision: str,
    token: str | None,
    log_prefix: str,
) -> tuple[str, int | None]:
    """Resolve the direct CDN URL for a Hub file with 429 backoff."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(repo_id=spec.repo_id, filename=spec.filename, revision=revision)
    for attempt in range(_HF_RATE_LIMIT_RETRIES + 1):
        try:
            meta = get_hf_file_metadata(url, token=token)
            return str(meta.location or url), (int(meta.size) if meta.size is not None else None)
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= _HF_RATE_LIMIT_RETRIES:
                raise
            wait = _retry_after_seconds(exc, attempt)
            print(
                f"{log_prefix} {spec.local_name}: metadata 429 while resolving CDN URL; retrying in {wait:.0f}s…",
                flush=True,
            )
            if wait > 0:
                time.sleep(wait)
    return url, None


def _http_cache_paths(plan: dict[str, Any], cache_dir: Path) -> tuple[Path, Path]:
    spec = plan["spec"]
    stem = hashlib.sha256(f"{spec.repo_id}:{plan['revision']}:{spec.filename}".encode()).hexdigest()[:24]
    return cache_dir / f"{stem}.http.partial", cache_dir / f"{stem}.http.complete"


def _download_via_resumable_http(
    plan: dict[str, Any],
    token: str | None,
    log_prefix: str,
    cache_dir: Path,
) -> Path:
    """Stream directly from Hugging Face's CDN with HTTP Range resume and console progress logs."""
    spec: ModelSpec = plan["spec"]
    label = plan["dest"].name
    expected = plan.get("size")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial, complete = _http_cache_paths(plan, cache_dir)

    if complete.is_file() and (expected is None or complete.stat().st_size == expected):
        return complete

    location: str | None = None
    started = time.monotonic()
    last_log = 0.0
    last_err: Exception | None = None

    for attempt in range(_HF_HTTP_DOWNLOAD_RETRIES):
        offset = partial.stat().st_size if partial.is_file() else 0
        if expected is not None and offset == expected:
            os.replace(partial, complete)
            return complete
        if expected is not None and offset > expected:
            partial.unlink(missing_ok=True)
            offset = 0

        if not location:
            location, remote_size = _resolve_direct_download_url(spec, plan["revision"], token, log_prefix)
            if expected is None and remote_size is not None:
                expected = remote_size

        headers = {"User-Agent": "minimax-h3/1.0"}
        if token and location.startswith("https://huggingface.co/"):
            headers["Authorization"] = f"Bearer {token}"
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        try:
            req = UrlRequest(location, headers=headers)
            with urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if offset > 0 and status == 200:
                    # Server ignored Range; restart cleanly from 0.
                    offset = 0
                    mode = "wb"
                else:
                    mode = "ab" if offset > 0 else "wb"
                if expected is None:
                    cl = resp.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        expected = offset + int(cl)
                with partial.open(mode) as handle:
                    while True:
                        chunk = resp.read(_HF_HTTP_CHUNK_BYTES)
                        if not chunk:
                            break
                        handle.write(chunk)
                        offset += len(chunk)
                        now = time.monotonic()
                        if (now - last_log) >= _HF_PROGRESS_INTERVAL_S:
                            last_log = now
                            _log_download_progress(
                                log_prefix, label, offset, expected, max(0.001, now - started), phase="direct HTTP",
                            )
            if expected is not None and offset < expected:
                raise RuntimeError(f"Incomplete direct HTTP stream ({offset} / {expected} bytes)")
            _log_download_progress(
                log_prefix, label, offset, expected, max(0.001, time.monotonic() - started), phase="direct HTTP",
            )
            os.replace(partial, complete)
            return complete
        except HTTPError as exc:
            last_err = exc
            code = getattr(exc, "code", None)
            if code in (401, 403, 404, 429):
                location = None  # Refresh signed CDN URL before resuming.
            if code not in (401, 403, 408, 429, 500, 502, 503, 504) or attempt + 1 >= _HF_HTTP_DOWNLOAD_RETRIES:
                raise
            wait = _retry_after_seconds(exc, attempt)
            print(
                f"{log_prefix} {label}: direct HTTP {code} at {_format_bytes(offset)}; resuming in {wait:.0f}s…",
                flush=True,
            )
            if wait > 0:
                time.sleep(wait)
        except (URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_err = exc
            if attempt + 1 >= _HF_HTTP_DOWNLOAD_RETRIES:
                raise
            location = None
            wait = _retry_after_seconds(exc, attempt)
            print(
                f"{log_prefix} {label}: direct HTTP interrupted at {_format_bytes(offset)} ({exc}); resuming in {wait:.0f}s…",
                flush=True,
            )
            if wait > 0:
                time.sleep(wait)
    raise RuntimeError(f"Direct HTTP download failed for {label}: {last_err}") from last_err


def _hub_download_accepts_tqdm(func) -> bool:
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return "tqdm_class" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class _RetryRamReservation(Exception):
    """The abandoned Hub partial no longer counts toward this RAM transfer."""


def _hub_download_file(
    plan: dict[str, Any],
    token: str | None,
    log_prefix: str,
    *,
    cache_dir: Path | None = None,
    ram_transfer: bool = False,
) -> Path:
    """Download a single model file with console progress logging and 429 resilient HTTP fallback."""
    from huggingface_hub import hf_hub_download

    _configure_xet_env()
    spec: ModelSpec = plan["spec"]
    label = plan["dest"].name
    expected = plan.get("size")
    fallback_cache = cache_dir or plan.get("cache_dir") or (plan["dest"].parent / ".hf-http-fallback")

    partial, complete = _http_cache_paths(plan, fallback_cache)

    def direct_http():
        # Only this destination's private cache is locked and safe to prune.
        if cache_dir is not None:
            abandoned = list(cache_dir.rglob("*.incomplete"))
            for path in abandoned:
                path.unlink()
            if abandoned and ram_transfer:
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.touch(exist_ok=True)
                raise _RetryRamReservation
        return _download_via_resumable_http(plan, token, log_prefix, fallback_cache)

    if (partial.exists() or complete.exists()
            or os.getenv("H3_HF_DIRECT_HTTP", "").strip().lower() in {"1", "true", "yes", "on"}):
        print(f"{log_prefix} {label}: using resumable direct HTTP download", flush=True)
        return direct_http()

    kwargs: dict[str, Any] = {
        "repo_id": spec.repo_id,
        "filename": spec.filename,
        "revision": plan["revision"],
        "token": token,
    }
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if _hub_download_accepts_tqdm(hf_hub_download):
        tqdm_cls = _make_console_tqdm_class(log_prefix, label, expected)
        if tqdm_cls is not None:
            kwargs["tqdm_class"] = tqdm_cls

    try:
        return Path(hf_hub_download(**kwargs))
    except Exception as exc:
        if not _is_rate_limit_error(exc):
            raise
        wait = _retry_after_seconds(exc, 0)
        print(
            f"{log_prefix} {label}: hit Hugging Face 429 rate limit ({exc}); "
            f"backing off {wait:.0f}s and switching to resumable direct HTTP…",
            flush=True,
        )
        if wait > 0:
            time.sleep(wait)
        return direct_http()


def _download_to_ram(plan: dict[str, Any], token: str | None, log_prefix: str, root: Path) -> str:
    """Download into RAM and point the ComfyUI path at it; the bytes never reach the disk."""
    spec: ModelSpec = plan["spec"]
    logical_dest: Path = plan["dest"]
    ram_dest = root / spec.folder / spec.local_name
    # A private Hub cache per download, also in RAM: parallel workers never share
    # (or remove) each other's snapshot folders.
    cache_dir = _model_download_cache(root, plan)
    temporary_model = ram_dest.with_name(ram_dest.name + ".partial")
    temporary_link = logical_dest.with_name(logical_dest.name + ".ram-link-partial")
    size_tag = f" ({_format_bytes(plan['size'])})" if plan.get("size") else ""
    print(f"{log_prefix} downloading {logical_dest.name}{size_tag} into RAM", flush=True)
    try:
        cached = _hub_download_file(plan, token, log_prefix, cache_dir=cache_dir, ram_transfer=True)
        try:
            if cached.stat().st_size != plan["size"]:
                raise RuntimeError(f"Downloaded size mismatch for {spec.filename}: "
                                   f"{cached.stat().st_size} != {plan['size']}")
            _verify_pinned_model(cached, spec)
        except Exception:
            # A completed but invalid blob cannot be resumed; let the retry
            # fetch it again rather than repeatedly returning the bad cache hit.
            _clear_download_caches(cache_dir)
            raise
        ram_dest.parent.mkdir(parents=True, exist_ok=True)
        logical_dest.parent.mkdir(parents=True, exist_ok=True)
        temporary_model.unlink(missing_ok=True)
        os.link(cached.resolve(), temporary_model)
        os.replace(temporary_model, ram_dest)
        temporary_link.unlink(missing_ok=True)
        temporary_link.symlink_to(ram_dest)
        os.replace(temporary_link, logical_dest)
        plan["cached_path"] = cached  # The caller's later cache cleanup becomes a no-op.
        # Preserve incomplete Hub transfers on failure, including interruption.
        _clear_download_caches(cache_dir)
        print(f"{log_prefix} ready {logical_dest.name} (in RAM: {ram_dest})", flush=True)
        return plan["key"]
    finally:
        temporary_model.unlink(missing_ok=True)
        temporary_link.unlink(missing_ok=True)


def _shared_hub_file(plan: dict[str, Any], token: str | None) -> Path | None:
    """A complete, valid copy already in the shared Hub cache; never touches the network."""
    from huggingface_hub import hf_hub_download

    spec: ModelSpec = plan["spec"]
    try:
        cached = Path(hf_hub_download(repo_id=spec.repo_id, filename=spec.filename, revision=plan["revision"],
                                      token=token, local_files_only=True))
        if plan["size"] is not None and cached.stat().st_size != plan["size"]:
            return None
        _verify_pinned_model(cached, spec)
    except Exception:
        # A miss, a pruned entry or a bad copy all just mean downloading it.
        return None
    return cached


def _download_model(
    plan: dict[str, Any],
    token: str | None,
    log_prefix: str,
    cleanup_cache: bool = True,
) -> str:
    from huggingface_hub import hf_hub_download

    spec: ModelSpec = plan["spec"]
    dest: Path = plan["dest"]
    root = ram_models_dir()
    ram_cache = _model_download_cache(root, plan) if root is not None else None
    # Before reserving, so superseded partial bytes do not count against headroom.
    for cache in (ram_cache, plan.get("cache_dir")):
        if cache is not None:
            _drop_superseded_caches(cache)
    while (ram_root := _reserve_ram(plan)) is not None:
        try:
            return _download_to_ram(plan, token, log_prefix, ram_root)
        except _RetryRamReservation:
            # Recheck the full HTTP space requirement after releasing the old reservation.
            continue
        finally:
            _release_ram(plan.get("ram_reserved_bytes", plan["size"]))
    if root is not None and (plan["key"] in _ram_keys or plan["key"].startswith(_RAM_KEY_PREFIXES)):
        print(f"{log_prefix} {dest.name}: not enough free RAM; downloading to disk", flush=True)
    # A RAM copy an earlier download left behind; the disk file replaces its link below.
    stale_ram = dest.resolve() if dest.is_symlink() else None
    size_tag = f" ({_format_bytes(plan['size'])})" if plan.get("size") else ""
    print(f"{log_prefix} downloading {dest.name}{size_tag}", flush=True)

    cached = _shared_hub_file(plan, token) if "cache_dir" in plan else None
    if cached is None:
        cached = _hub_download_file(
            plan,
            token,
            log_prefix,
            cache_dir=Path(plan["cache_dir"]) if "cache_dir" in plan else None,
        )
        expected = plan["size"]
        try:
            if expected is not None and cached.stat().st_size != expected:
                raise RuntimeError(
                    f"Downloaded size mismatch for {spec.filename}: "
                    f"{cached.stat().st_size} != {expected}"
                )
            _verify_pinned_model(cached, spec)
        except Exception:
            # A private cache would return this bad blob to every retry, and
            # prune_hf_cache cannot reach it. Never touch the shared Hub cache here.
            if "cache_dir" in plan:
                _clear_download_caches(plan["cache_dir"])
            raise

    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.unlink(missing_ok=True)
        try:
            # Share the cached blob's bytes; removing the cache entry then frees
            # nothing but the link, so a multi-gigabyte file is written only once.
            os.link(cached.resolve(), tmp)
        except OSError:
            shutil.copy2(cached, tmp)  # another filesystem, or no hard links
        if tmp.stat().st_size != cached.stat().st_size:
            raise RuntimeError(f"Copied size mismatch for {spec.filename}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    if stale_ram is not None and root is not None and stale_ram.is_relative_to(root.resolve()):
        stale_ram.unlink(missing_ok=True)
    if ram_cache is not None:
        # A partial RAM transfer that this disk copy replaced would never resume.
        _clear_download_caches(ram_cache)
    # Concurrent downloads from this repository may still be creating snapshot
    # links. The batch caller defers cleanup until every worker has finished.
    plan["cached_path"] = cached
    if cleanup_cache:
        _remove_hf_cache(cached, plan=plan, log_prefix=log_prefix)
    print(f"{log_prefix} ready {dest.name}", flush=True)
    return plan["key"]



def sync_models(
    *,
    root: Path,
    manifest_path: Path,
    token: str | None = None,
    log_prefix: str = "[h3-models]",
    metadata_workers: int = HF_METADATA_WORKERS,
    download_workers: int = HF_DOWNLOAD_WORKERS,
    model_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Refresh selected model files and return the complete model catalog."""
    model_keys = None if model_keys is None else tuple(model_keys)
    if model_keys == ():
        # Only the catalog: no manifest change, so no waiting on a background download's lock.
        return build_model_config(Path(manifest_path).name)
    root = Path(root).resolve()
    manifest_path = Path(manifest_path)
    selected_keys = tuple(dict.fromkeys(MODEL_SPECS if model_keys is None else model_keys))
    unknown = sorted(set(selected_keys) - set(MODEL_SPECS))
    if unknown:
        raise KeyError("Unknown model keys: " + ", ".join(unknown))
    token = resolve_hf_token(token)
    if not token:
        print(
            f"{log_prefix} WARNING: HF_TOKEN is not set; anonymous Hugging Face downloads face stricter 429 rate limits.",
            flush=True,
        )
    repo_ids = sorted({
        (MODEL_SPECS[key].repo_id, MODEL_SPECS[key].revision)
        if MODEL_SPECS[key].revision else MODEL_SPECS[key].repo_id
        for key in selected_keys
    }, key=str)
    # Network metadata and transfers never hold the manifest lock.
    _configure_xet_env()
    repo_results = _fetch_repositories(repo_ids, token, metadata_workers)

    def load_manifest():
        manifest = read_json(manifest_path, {"schema_version": 1, "files": {}})
        if not isinstance(manifest, dict):
            manifest = {"schema_version": 1, "files": {}}
        if not isinstance(manifest.get("files"), dict):
            manifest["files"] = {}
        return manifest

    def sync_one(key):
        spec = MODEL_SPECS[key]
        # Lock the destination, not the catalog key: aliases share one transfer.
        dest = root / spec.folder / spec.local_name
        lock_id = hashlib.sha256(os.path.normcase(str(dest.absolute())).encode()).hexdigest()
        with model_manifest_lock(root / ".model-locks" / lock_id):
            with model_manifest_lock(manifest_path):
                manifest = load_manifest()
            plan = _plan_model(root=root, manifest=manifest, repo_results=repo_results,
                               key=key, spec=spec, log_prefix=log_prefix)
            if not plan["remote_ok"]:
                return
            if plan["needs_download"]:
                # A private cache prevents another batch pruning a shared Hub
                # snapshot while this transfer is still using it.
                plan["cache_dir"] = _model_download_cache(root, plan)
                _download_model(plan, token, log_prefix, False)
            entry = {
                "repo_id": spec.repo_id,
                "filename": spec.filename,
                "local_path": plan["manifest_key"],
                "source": spec.source,
                "repo_revision": plan["revision"],
                "blob_id": plan["blob_id"],
                "sha256": plan["sha256"],
                "size": plan["size"] if plan["size"] is not None else dest.stat().st_size,
                "remote_identity": plan["identity"],
            }
            # An up-to-date file needs no lock or write; this destination's lock
            # keeps its entry from changing since it was planned.
            if plan["needs_download"] or manifest["files"].get(plan["manifest_key"]) != entry:
                with model_manifest_lock(manifest_path):
                    # Merge with the latest entries, including unrelated transfers
                    # that completed since planning started.
                    manifest = load_manifest()
                    manifest["files"][plan["manifest_key"]] = entry
                    manifest.update(schema_version=1, repo_id=MODEL_REPO,
                                    checked_at_unix=int(time.time()))
                    write_json_atomic(manifest_path, manifest)
            if plan["needs_download"]:
                _remove_hf_cache(plan["cached_path"], plan=plan, log_prefix=log_prefix)
                _clear_download_caches(plan["cache_dir"])

    workers = max(1, min(download_workers, len(selected_keys)))
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(sync_one, key): key for key in selected_keys}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append((futures[future], exc))
    if failures:
        details = "; ".join(f"{key} ({MODEL_SPECS[key].repo_id}): {exc}" for key, exc in failures)
        raise RuntimeError(f"{len(failures)} model download(s) failed: {details}") from failures[0][1]
    return build_model_config(manifest_path.name)


def remove_models(
    *,
    root: Path,
    manifest_path: Path | None = None,
    model_keys: Iterable[str] | None = None,
    clear_all: bool = False,
    clear_download_caches: bool = False,
    model_specs: Any = None,
) -> dict[str, Any]:
    """Remove downloaded model files, their RAM targets, caches, and manifest entries.

    Multiple catalog keys that map to the same physical file are deduplicated and
    handled under the same per-destination lock used by ``sync_models()``.
    """
    specs = dict(MODEL_SPECS if model_specs is None else model_specs)
    if clear_all and model_keys is None:
        selected_keys = tuple(specs.keys())
    else:
        selected_keys = tuple(dict.fromkeys(model_keys or ()))
        unknown = sorted(set(selected_keys) - set(specs))
        if unknown:
            raise KeyError("Unknown model keys: " + ", ".join(unknown))

    root = Path(root).resolve()
    root_abs = Path(os.path.abspath(root))
    ram_root = ram_models_dir()
    ram_root_abs = Path(os.path.abspath(ram_root)) if ram_root is not None else None

    # Deduplicate aliases that point to the same physical file.
    groups: dict[str, tuple[ModelSpec, list[str]]] = {}
    for key in selected_keys:
        spec = specs[key]
        mkey = model_manifest_key(spec)
        if mkey not in groups:
            groups[mkey] = (spec, [key])
        else:
            groups[mkey][1].append(key)

    # Validate every destination path before mutating disk state.
    validated: list[tuple[str, ModelSpec, list[str], Path]] = []
    for mkey, (spec, keys_in_group) in groups.items():
        dest = root / spec.folder / spec.local_name
        dest_abs = Path(os.path.abspath(dest))
        if dest_abs == root_abs or not dest_abs.is_relative_to(root_abs):
            raise ValueError(f"Model path escapes the models directory: {mkey}")
        validated.append((mkey, spec, keys_in_group, dest))

    removed_keys: list[str] = []
    absent_keys: list[str] = []
    failed: list[dict[str, str]] = []
    manifest_keys_to_drop: list[str] = []
    bytes_freed = 0

    for mkey, _spec, keys_in_group, dest in validated:
        lock_id = hashlib.sha256(os.path.normcase(str(dest.absolute())).encode()).hexdigest()
        with model_manifest_lock(root / ".model-locks" / lock_id):
            dest_exists = dest.is_symlink() or dest.exists()
            file_removed = False
            group_failed = False

            if dest_exists:
                ram_target: Path | None = None
                size = 0
                try:
                    if dest.is_symlink():
                        try:
                            resolved = dest.resolve()
                            if (
                                ram_root_abs is not None
                                and resolved.is_relative_to(ram_root_abs)
                                and resolved.is_file()
                            ):
                                ram_target = resolved
                                size = resolved.stat().st_size
                        except OSError:
                            ram_target = None
                        dest.unlink()
                        if ram_target is not None:
                            ram_target.unlink(missing_ok=True)
                    elif dest.is_dir():
                        size = _directory_bytes(dest)
                        shutil.rmtree(dest)
                    else:
                        size = dest.stat().st_size
                        dest.unlink()
                    bytes_freed += max(0, int(size))
                    file_removed = True
                except FileNotFoundError:
                    dest_exists = False
                except OSError as exc:
                    group_failed = True
                    for key in keys_in_group:
                        failed.append({"key": key, "error": str(exc)})

            # Clean up per-destination partial download caches & temporary files.
            if not group_failed:
                cache_hash = hashlib.sha256(str(dest.absolute()).encode()).hexdigest()
                for base in (root, ram_root):
                    if base is None:
                        continue
                    cache_parent = base / ".hf-download-cache" / cache_hash
                    if cache_parent.is_dir():
                        try:
                            bytes_freed += _directory_bytes(cache_parent)
                        except OSError:
                            pass
                        shutil.rmtree(cache_parent, ignore_errors=True)
                for suffix in (".partial", ".ram-link-partial"):
                    sibling = dest.with_name(dest.name + suffix)
                    try:
                        if sibling.is_file() or sibling.is_symlink():
                            bytes_freed += sibling.stat().st_size if sibling.is_file() else 0
                            sibling.unlink(missing_ok=True)
                    except OSError:
                        pass

                manifest_keys_to_drop.append(mkey)
                if file_removed:
                    removed_keys.extend(keys_in_group)
                else:
                    absent_keys.extend(keys_in_group)

    if clear_download_caches:
        for base in (root, ram_root):
            if base is None:
                continue
            dl_cache = base / ".hf-download-cache"
            if dl_cache.is_dir():
                try:
                    bytes_freed += _directory_bytes(dl_cache)
                except OSError:
                    pass
                shutil.rmtree(dl_cache, ignore_errors=True)

    if manifest_path is not None and manifest_keys_to_drop:
        manifest_path = Path(manifest_path)
        if manifest_path.is_file():
            with model_manifest_lock(manifest_path):
                manifest = read_json(manifest_path, None)
                if isinstance(manifest, dict) and isinstance(manifest.get("files"), dict):
                    changed = False
                    for mkey in manifest_keys_to_drop:
                        if mkey in manifest["files"]:
                            manifest["files"].pop(mkey, None)
                            changed = True
                    if changed:
                        write_json_atomic(manifest_path, manifest)

    removed_count = len(removed_keys)
    absent_count = len(absent_keys)
    failed_count = len(failed)
    freed_display = _format_bytes(bytes_freed)
    if removed_count and failed_count:
        message = (
            f"Removed {removed_count} model{'s' if removed_count != 1 else ''} "
            f"({freed_display} freed); {failed_count} failed."
        )
    elif removed_count:
        message = (
            f"Removed {removed_count} model{'s' if removed_count != 1 else ''} "
            f"({freed_display} freed)."
        )
    elif failed_count:
        message = f"Could not remove {failed_count} model{'s' if failed_count != 1 else ''}."
    elif bytes_freed > 0:
        message = f"Cleared model download cache ({freed_display} freed)."
    else:
        message = "No downloaded models to remove."

    return {
        "removed": removed_keys,
        "absent": absent_keys,
        "failed": failed,
        "removed_count": removed_count,
        "absent_count": absent_count,
        "failed_count": failed_count,
        "bytes_freed": bytes_freed,
        "freed_display": freed_display,
        "message": message,
    }


def validate_config_files(
    root: Path,
    config: dict[str, Any],
    profiles: Iterable[str] = PRELOAD_PROFILES,
) -> list[str]:
    """Return missing/invalid files from the startup preload inventory.

    The default Balanced UI preset preloads the Quality FL2VA checkpoint and
    the default H3 text encoder (NVFP4 / AWQ on Blackwell GPUs, INT8 ConvRot
    elsewhere, or BF16 on B300). Do not validate every file named in
    the complete catalog here, or Modal will fail startup before the on-demand
    downloader can run.
    """
    root = Path(root)
    # ``config`` and ``profiles`` remain accepted for API compatibility with
    # callers from older releases. The source of truth for startup is the same
    # inventory passed to ``sync_models``.
    del config, profiles
    required = [
        (MODEL_SPECS[key].folder, MODEL_SPECS[key].local_name)
        for key in PRELOAD_MODEL_KEYS
    ]

    return [
        f"{folder}/{name}"
        for folder, name in required
        if folder and name
        if (
            not name
            or not (root / folder / name).is_file()
            or (root / folder / name).stat().st_size <= MIN_VALID_MODEL_BYTES
        )
    ]


def selftest() -> None:
    import tempfile
    from unittest.mock import patch

    assert resolve_hf_token("explicit-token") == "explicit-token"
    with patch.dict(os.environ, {"HF_TOKEN": "environment-token"}):
        assert resolve_hf_token() == "environment-token"
    with (
        patch.dict(os.environ, {"HF_TOKEN": ""}),
        patch("huggingface_hub.get_token", return_value="cli-token"),
    ):
        assert resolve_hf_token() == "cli-token"

    assert MODEL_SPECS["text_encoder"].repo_id == TEXT_ENCODER_REPO
    assert MODEL_SPECS["text_encoder"].local_name == (
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    )
    assert set(MODEL_SPECS) == {
        "h3_image_dit", "h3_image_vae", "h3_image_upsampler",
        *RELAYVSR_MODEL_KEYS,
        *RECAVSR_MODEL_KEYS,
        *RECAVSR_BF16_MODEL_KEYS,
        *KANDINSKY_VSR_MODEL_KEYS,
        *KANDINSKY_IMAGESR_ALL_MODEL_KEYS,
        *IDEOGRAM46_MODEL_KEYS,
        *BASALT_LLM_MODEL_KEYS,
        "ltx25_cq_video_enhancer_rank128",
        "ph3_image_lora", "ph3_image_text_encoder", "ph3_image_vae", "ph3_image_upsampler",
        "pika_flex_fl2va_lora", "pika_flex_ref2va_lora",
        *FLUX3_MODEL_KEYS, *MOSS_IMAGE_MODEL_KEYS, *FIBO2_MODEL_KEYS, *MING_IMAGE_MODEL_KEYS, *MING_IMAGE_LAYER_MODEL_KEYS, *NEMOTRON_IMAGE_MODEL_KEYS, *DRAMA3_ASR_MODEL_KEYS, *DRAMA3_COMFY_MODEL_KEYS,
        *(key for pair in QWEN_IMAGE21_PROMPT_ENHANCERS.values() for key in pair),
        "lightvae_encoder", "lightvae_decoder", "lightvae_decoder_int8",
        "veda_t2va",
        "veda_r2va",
        "semantic_bridge_v1",
        "codecopsd_ref2va_lora",
        "silent_acting_lora",
        "sensenova_realita_int8",
        "speed_fl2va",
        "speed_ref2va",
        "quality_fl2va",
        "quality_ref2va",
        "original_fl2va",
        "original_ref2va",
        "singularity_fl2va",
        "singularity_ref2va",
        "singularity_v2_fl2va",
        "singularity_v2_ref2va",
        "singularity_v3_fl2va",
        "singularity_v3_ref2va",
        "singularity_r32_base",
        "singularity_v3_r32_lora",
        "h3_temporal_upscaler_4x_v3",
        "eros_max_v1_fl2va",
        "eros_max_v1_ref2va",
        "text_encoder",
        "text_encoder_int8",
        "text_encoder_bf16",
        *QWEN35_H3_ADAPTER_KEYS,
        "video_vae",
        "video_vae_int8",
        "video_vae_lynnreal_int8",
        "video_vae_sol_int8",
        "video_vae_crisp_int8",
        "h3_regenerate_refiner_16",
        "h3_regenerate_refiner_384",
        "face_yolov8m",
        "soundstage_sam31",
        *SOUNDSTAGE_DEPTH_MODEL_KEYS.values(),
        SOUNDSTAGE_DEPTH_FOCAL_KEY,
        *(k for k in SOUNDSTAGE_NORMAL_MODEL_KEYS.values() if k not in SOUNDSTAGE_DEPTH_MODEL_KEYS.values()),
        "remake_swap_lora",
        "remake_edit_lora",
        "video_vae_trt_encoder",
        "video_vae_trt_decoder",
        "video_vae_trt_decoder_data",
        "image_vae_500k",
        "audio_vae",
        "turbo_lora",
        "turbo_ref_lora",
        "turbo_8step_lora",
        "turbo_8step_ref_lora",
        *TURBO_FUSION_MODEL_KEYS,
        "pdmd_4step_lora",
        "dmad_4step_lora",
        "dmad_8step_lora",
        "larry_turbo_lora",
        "seedvr2_3b_fp16",
        "seedvr2_3b_nvfp4",
        "seedvr2_3b_int8",
        "seedvr2_7b_fp16",
        "seedvr2_7b_int8",
        "seedvr2_7b_mxfp8",
        "seedvr2_7b_nvfp4",
        "seedvr2_7b_sharp_fp16",
        "seedvr2_7b_sharp_nvfp4",
        "seedvr2_vae",
        "h3_latent_upscaler_3d_bf16",
        "h3_latent_upscaler_3d_fp16",
        "h3_latent_upscaler_3d_fp32",
        "h3_temporal_upscaler_4x_v2",
        "ltx25_distilled",
        "ltx25_distilled_int8",
        "ltx25_text_encoder",
        "ltx25_video_vae",
        "ltx25_audio_vae",
        "ltx25_video_vae_full",
        "ltx25_duration_head",
        "ltx25_text_enhancer",
        "ltx25_spatial_upscaler",
        "ltx25_temporal_upscaler",
        "ltx25_pixel_upscaler_x2",
        "ltx25_decompression",
        "ltx25_deblur",
        "ltx25_cq_video_enhancer_v2",
        "ltx25_cq_image_enhancer",
        "ltx25_dev_int8",
        "ltx25_distillation_lora",
        "ltx25_refine_details",
        "ltx25_restore",
        "ltx25_sdr_to_hdr",
        "ltx25_sdr_to_hdr_conditioning",
        "ltx25_iclora_ingredients",
        "ltx25_iclora_in_outpaint",
        "ltx25_iclora_motion_track",
        "ltx25_iclora_union_control",
        "ltx25_iclora_instant_shave",
        "music3_dit_int8",
        "music3_dit_fp16",
        "music3_text_encoder",
        "music3_vae",
        "yue2_int8",
        "yue2_bf16",
        "ace_music_flash_int8",
        "qwen_image21_dit_int8",
        "qwen_image21_dit_bf16",
        "qwen_image21_text_int8",
        "qwen_image21_text_w4a8",
        "qwen_image21_text_bf16",
        "qwen_image21_vae",
        "qwen_image21_official_turbo_lora",
        "qwen_image21_lightning_lora",
        "qwen_image21_pruna_v02_lora",
        "qwen_image21_pruna_v02_upsampled_lora",
        "qwen_image21_pruna_v01_5_lora",
        "qwen_image21_pruna_v01_8_lora",
        "qwen_image21_viggle_v02_lora",
        "qwen_image21_viggle_v03_lora",
    }

    cfg = _build_config("manifest.json")
    missing = validate_config_files(Path(tempfile.mkdtemp()), cfg)
    assert "diffusion_models/" + cfg["profiles"]["quality"]["fl2va"] in missing
    assert "speed_fl2va" not in PRELOAD_MODEL_KEYS
    preload_encoder = DEFAULT_H3_TEXT_ENCODER_KEY
    assert "text_encoders/" + MODEL_SPECS[preload_encoder].local_name in missing
    assert "text_encoders/" + MODEL_SPECS["text_encoder_bf16"].local_name not in missing
    assert "diffusion_models/" + cfg["profiles"]["speed"]["ref2va"] not in missing
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["original"])
    assert "quality_fl2va" in PRELOAD_MODEL_KEYS
    assert PRELOAD_PROFILE_MODEL_KEYS == ("quality_fl2va",)
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["singularity"])
    assert (
        MODEL_SPECS["singularity_fl2va"].local_name
        == MODEL_SPECS["singularity_ref2va"].local_name
    )
    assert "speed_ref2va" not in PRELOAD_MODEL_KEYS
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["singularity_v2"])
    assert (
        MODEL_SPECS["singularity_v2_fl2va"].local_name
        == MODEL_SPECS["singularity_v2_ref2va"].local_name
    )
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["singularity_v3"])
    assert (
        MODEL_SPECS["singularity_v3_fl2va"].local_name
        == MODEL_SPECS["singularity_v3_ref2va"].local_name
    )
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["10eros"])
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(MING_IMAGE_LAYER_MODEL_KEYS)
    assert (
        MODEL_SPECS["eros_max_v1_fl2va"].local_name
        != MODEL_SPECS["eros_max_v1_ref2va"].local_name
    )
    assert MODEL_SPECS["eros_max_v1_fl2va"].repo_id == EROS_MAX_REPO
    assert MODEL_SPECS["eros_max_v1_fl2va"].revision == EROS_MAX_V1_REVISION
    assert is_baked_turbo_profile("10eros") and is_baked_turbo_profile("10Eros v1.0")
    assert not is_baked_turbo_profile("Quality")
    assert set(SEEDVR2_UPSCALE_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert "h3_latent_upscaler_3d_fp32" in PRELOAD_MODEL_KEYS
    assert "h3_latent_upscaler_3d_bf16" not in PRELOAD_MODEL_KEYS
    assert "h3_temporal_upscaler_4x_v2" not in PRELOAD_MODEL_KEYS
    assert tuple(cfg["profiles"]) == tuple(PROFILE_MODEL_KEYS)
    assert cfg["schema_version"] == 21
    assert cfg["default_profile"] == "speed"
    assert cfg["profiles"]["quality"]["fl2va"] == (
        "minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors"
    )
    assert cfg["profiles"]["original"]["fl2va"] == (
        "minimax_h3_fl2va_pruned_bf16.safetensors"
    )
    assert cfg["text_encoder"] == MODEL_SPECS[preload_encoder].local_name
    assert cfg["text_encoders"] == {
        "NVFP4 / AWQ": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "INT8 ConvRot": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "BF16": "qwen3vl_32b_minimax_h3_bf16.safetensors",
        "Qwen3.5 9B BF16": "qwen3.5_9b_bf16.safetensors",
        "Qwen3.5 9B INT8 ConvRot": "qwen3.5_9b_int8_convrot.safetensors",
    }
    assert (set(H3_OPTIONAL_TEXT_ENCODER_KEYS) - {preload_encoder}).isdisjoint(
        PRELOAD_MODEL_KEYS
    )
    assert preload_encoder in PRELOAD_MODEL_KEYS
    assert cfg["video_vae_int8"] == ("minimax_h3_video_vae_int8_convrot.safetensors")
    assert MODEL_SPECS["video_vae_int8"].repo_id == ORIGINAL_MODEL_REPO
    assert MODEL_SPECS["video_vae_int8"].filename == (
        "vae/minimax_h3_video_vae_int8_convrot.safetensors"
    )
    assert MODEL_SPECS["video_vae_int8"].expected_sha256 == (
        "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e"
    )
    assert "video_vae_int8" not in PRELOAD_MODEL_KEYS
    assert cfg["image_vae_500k"] == ("minimax_h3_single_frame_decoder_500k.safetensors")
    assert "image_vae_500k" not in PRELOAD_MODEL_KEYS
    assert (
        cfg["turbo_lora"]
        == "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    )
    assert cfg["turbo_ref_lora"] == (
        "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    )
    assert (
        cfg["turbo_8step_lora"]
        == "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
    )
    assert cfg["turbo_8step_ref_lora"] == (
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
    )
    assert {"turbo_lora", "turbo_ref_lora"}.issubset(PRELOAD_MODEL_KEYS)
    assert "turbo_8step_lora" not in PRELOAD_MODEL_KEYS
    assert "turbo_8step_ref_lora" not in PRELOAD_MODEL_KEYS
    assert set(TURBO_FUSION_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    for key in TURBO_FUSION_MODEL_KEYS:
        assert cfg[key] == MODEL_SPECS[key].local_name
        assert MODEL_SPECS[key].repo_id == TURBO_FUSION_REPO
        assert MODEL_SPECS[key].revision == TURBO_FUSION_REVISION
    assert cfg["larry_turbo_lora"] == "minimax_h3_turbo_v4_step600_ema.safetensors"
    assert cfg["larry_turbo_ref_lora"] == cfg["larry_turbo_lora"]
    assert "larry_turbo_lora" in PRELOAD_MODEL_KEYS
    h3_upscaler = MODEL_SPECS["h3_latent_upscaler_3d_bf16"]
    assert h3_upscaler.repo_id == H3_LATENT_UPSCALER_REPO
    assert h3_upscaler.folder == "latent_upscale_models"
    assert h3_upscaler.local_name == (
        "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    )
    assert DEFAULT_H3_LATENT_UPSCALER_MODEL == "Quality (FP32)"
    assert {
        label: MODEL_SPECS[key].local_name
        for label, key in H3_LATENT_UPSCALER_MODEL_CHOICES.items()
    } == {
        "Balanced (BF16)": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        "Fast (FP16)": "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
        "Quality (FP32)": "minimax_h3_latent_upscaler_3d_conv_v1_fp32.pth",
    }
    assert cfg["seedvr2_dit"] == "seedvr2_7b_int8_convrot.safetensors"
    assert cfg["seedvr2_models"] == {
        "7B FP16": "seedvr2_7b_fp16.safetensors",
        "7B INT8": "seedvr2_7b_int8_convrot.safetensors",
        "3B FP16": "seedvr2_3b_fp16.safetensors",
        "3B INT8": "seedvr2_3b_int8_convrot.safetensors",
        "7B Sharp FP16": "seedvr2_7b_sharp_fp16.safetensors",
        "7B MXFP8": "seedvr2_7b_mxfp8.safetensors",
        "3B NVFP4": "seedvr2_3b_nvfp4.safetensors",
        "7B NVFP4": "seedvr2_7b_nvfp4.safetensors",
        "7B Sharp NVFP4": "seedvr2_7b_sharp_nvfp4.safetensors",
    }
    assert cfg["seedvr2_vae"] == "seedvr2_ema_vae_fp16.safetensors"
    assert cfg["ltx25_models"] == {
        "transformers": {
            "INT8 ConvRot": (
                "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
            ),
            "BF16": "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        },
        "text_encoder": "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "video_vae": "ltx-2.5-video-vae-conv-bf16.safetensors",
        "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
    }
    assert DEFAULT_LTX25_MODEL == "INT8 ConvRot"
    assert MODEL_SPECS["ltx25_pixel_upscaler_x2"].repo_id == (LTX25_PIXEL_UPSCALER_REPO)
    with tempfile.TemporaryDirectory() as model_temp:
        root = Path(model_temp)
        int8 = MODEL_SPECS["ltx25_distilled_int8"]
        path = root / int8.folder / int8.local_name
        path.parent.mkdir(parents=True)
        with path.open("wb") as handle:
            handle.seek(MIN_VALID_MODEL_BYTES)
            handle.write(b"x")
        manifest = {
            "files": {
                model_manifest_key(int8): {
                    "repo_id": int8.repo_id,
                    "filename": int8.filename,
                    "sha256": int8.expected_sha256,
                    "size": path.stat().st_size,
                }
            }
        }
        assert model_file_matches_manifest(root, manifest, int8)
        manifest["files"][model_manifest_key(int8)]["size"] += 1
        assert not model_file_matches_manifest(root, manifest, int8)
    assert set(LTX25_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert set(MUSIC3_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert set(YUE2_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert set(ACE_MUSIC_FLASH_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert DEFAULT_ACE_MUSIC_FLASH_MODEL == "INT8 ConvRot"
    assert DEFAULT_YUE2_MODEL == "INT8 ConvRot (lower VRAM)"
    assert DEFAULT_MUSIC3_MODEL == "INT8 ConvRot (lower VRAM)"
    assert len(LTX25_ICLORA_MODEL_KEYS) == 5
    assert all(MODEL_SPECS[key].folder == "loras" for key in LTX25_ICLORA_MODEL_KEYS)
    assert set(LTX25_OFFICIAL_WORKFLOW_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert cfg["turbo_supported_profiles"] == [
        "speed",
        "quality",
        "original",
        "singularity",
        "singularity_v2",
        "singularity_v3",
        "singularity_r32",
        "10eros",
    ]
    assert cfg["turbo_supported_modes"] == ["fl2va", "ref2va"]
    assert DRAMA3_COMFY_CODEC_KEY == "drama3_comfy_codec"
    assert DEFAULT_DRAMA3_COMFY_MODEL == "drama3_comfy_fp8"
    assert MODEL_SPECS["drama3_comfy_codec"].repo_id == DRAMA3_COMFY_REPO
    assert MODEL_SPECS["drama3_comfy_codec"].revision == DRAMA3_COMFY_REVISION
    assert MODEL_SPECS["drama3_comfy_codec"].folder == "vae"
    for key in DRAMA3_COMFY_MODELS:
        assert MODEL_SPECS[key].repo_id == DRAMA3_COMFY_REPO
        assert MODEL_SPECS[key].revision == DRAMA3_COMFY_REVISION
        assert MODEL_SPECS[key].folder == "diffusion_models"
        assert key in LAZY_OPTIONAL_MODEL_KEYS
    assert DEFAULT_SOUNDSTAGE_DEPTH_MODEL == "depthpro2-l"
    assert SOUNDSTAGE_DEPTH_FOCAL_KEY in LAZY_OPTIONAL_MODEL_KEYS
    for preset, key in SOUNDSTAGE_DEPTH_MODEL_KEYS.items():
        expected_folder = "moge_3" if preset == SOUNDSTAGE_MOGE3_MODEL else "depth_pro_2"
        assert MODEL_SPECS[key].folder == expected_folder
        assert key in LAZY_OPTIONAL_MODEL_KEYS
    assert DEFAULT_SOUNDSTAGE_NORMAL_MODEL == SOUNDSTAGE_MOGE3_MODEL
    assert SOUNDSTAGE_MOGE3_MODEL in SOUNDSTAGE_DEPTH_MODEL_KEYS
    assert SOUNDSTAGE_MOGE3_MODEL in SOUNDSTAGE_NORMAL_MODEL_KEYS
    assert SOUNDSTAGE_NORMAL_MODEL_OFF in SOUNDSTAGE_NORMAL_MODEL_LABELS
    for key in SOUNDSTAGE_NORMAL_MODEL_KEYS.values():
        assert MODEL_SPECS[key].folder == "moge_3"
        assert key in LAZY_OPTIONAL_MODEL_KEYS
    print("h3_models selftest OK")


if __name__ == "__main__":
    import argparse
    import sys

    if len(sys.argv) == 1:
        selftest()
    else:
        parser = argparse.ArgumentParser(description="MiniMax H3 model inventory utilities")
        parser.add_argument("--prune-cache", action="store_true", help="Prune stale Hugging Face cache entries")
        parser.add_argument("--remove", nargs="+", metavar="KEY", help="Remove one or more downloaded model keys")
        parser.add_argument("--clear-all", action="store_true", help="Remove all downloaded models and download caches")
        parser.add_argument("--root", type=Path, default=Path("h3/ComfyUI/models"), help="Models root directory")
        parser.add_argument("--manifest", type=Path, default=None, help="Path to h3_model_manifest.json")
        args = parser.parse_args()
        if args.prune_cache:
            freed = prune_hf_cache()
            print(f"Hugging Face cache pruned ({_format_bytes(freed)} freed)")
        elif args.clear_all or args.remove:
            manifest = args.manifest
            if manifest is None:
                candidate = args.root.resolve().parent.parent / "h3_model_manifest.json"
                if candidate.is_file():
                    manifest = candidate
            result = remove_models(
                root=args.root,
                manifest_path=manifest,
                model_keys=args.remove,
                clear_all=bool(args.clear_all),
                clear_download_caches=bool(args.clear_all),
            )
            print(result["message"])
            if result["failed_count"]:
                for entry in result["failed"]:
                    print(f"  failed: {entry['key']}: {entry['error']}", file=sys.stderr)
                raise SystemExit(1)
        else:
            selftest()
