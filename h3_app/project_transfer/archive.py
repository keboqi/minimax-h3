"""Content-addressed digest cache, zip archive planning, atomic staging transactions, and media registration."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
from functools import cached_property
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat as stat_mod
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid
import zipfile

from h3_app.errors import H3Error
from h3_app.formatting import format_bytes, plural
from h3_app.provenance import snapshot_path
from h3_models import write_json_atomic

from .constants import (
    KIND_LABELS,
    TRANSFER_SCHEMA_VERSION,
    _DIGEST_CACHE_MAX_ENTRIES,
    _DIGEST_WORKERS,
    _EXTRACT_WORKERS,
    _FILE_TYPE_MASK,
    _INLINE_JSON_MAX_BYTES,
    IO_CHUNK_BYTES,
    _MAX_METADATA_BYTES,
    _MEDIA_PREPARE_WORKERS,
    _PRECOMPRESSED_SUFFIXES,
    _SHA256_RE,
    _SYMLINK_MODE,
    _TRANSIENT_FS_PREFIXES,
    _TRANSIENT_FS_SUFFIXES,
)

_LOG = logging.getLogger(__name__)


# Raw transfers are negotiated between peers. Standalone ZIPs are always complete.
_DIRECT_MIN_BYTES = 8 << 20


class _MissingReusedFileError(H3Error):
    """Raised when a delta archive references a local file that vanished or mutated mid-transfer."""


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and bool(_SHA256_RE.fullmatch(value))


class _FileDigestCache:
    """Bounded thread-safe SHA-256 cache keyed by ``(resolved_path, mtime_ns, size)``."""

    def __init__(self, max_entries: int = _DIGEST_CACHE_MAX_ENTRIES) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._entries: OrderedDict[tuple[str, int, int], str] = OrderedDict()

    def get_sha256(
        self,
        path: Path,
        *,
        mtime_ns: int | None = None,
        size: int | None = None,
    ) -> str | None:
        try:
            if path.is_symlink():
                return None
            resolved = path.resolve()
            if mtime_ns is None or size is None:
                st = os.lstat(resolved)
                if not stat_mod.S_ISREG(st.st_mode):
                    return None
                mtime_ns = st.st_mtime_ns
                size = st.st_size
        except OSError:
            return None

        key = (str(resolved), mtime_ns, size)
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
                return hit

        for _attempt in range(2):
            try:
                before = os.lstat(resolved)
                if not stat_mod.S_ISREG(before.st_mode):
                    return None
                with resolved.open("rb", buffering=0) as reader:
                    digest = hashlib.file_digest(reader, "sha256").hexdigest()
                    read_total = reader.tell()
                after = os.lstat(resolved)
            except OSError:
                return None
            if (
                before.st_mtime_ns == after.st_mtime_ns
                and before.st_size == after.st_size == read_total
            ):
                stable_key = (str(resolved), after.st_mtime_ns, after.st_size)
                with self._lock:
                    self._entries[stable_key] = digest
                    self._entries.move_to_end(stable_key)
                    while len(self._entries) > self._max_entries:
                        self._entries.popitem(last=False)
                return digest
        return None

    def get_many(self, items: Sequence[tuple[Path, int | None, int | None]]) -> dict[Path, str]:
        if not items:
            return {}
        if len(items) == 1:
            p, mt, sz = items[0]
            digest = self.get_sha256(p, mtime_ns=mt, size=sz)
            return {p: digest} if digest is not None else {}
        results: dict[Path, str] = {}
        pending: list[tuple[Path, int | None, int | None]] = []
        for p, mt, sz in items:
            try:
                if p.is_symlink():
                    continue
                resolved = p.resolve()
                if mt is None or sz is None:
                    st = os.lstat(resolved)
                    if not stat_mod.S_ISREG(st.st_mode):
                        continue
                    mt, sz = st.st_mtime_ns, st.st_size
            except OSError:
                continue
            key = (str(resolved), mt, sz)
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None:
                    self._entries.move_to_end(key)
                    results[p] = hit
                    continue
            pending.append((p, mt, sz))
        if not pending:
            return results
        if len(pending) == 1:
            p, mt, sz = pending[0]
            digest = self.get_sha256(p, mtime_ns=mt, size=sz)
            if digest is not None:
                results[p] = digest
            return results
        workers = min(_DIGEST_WORKERS, len(pending))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-transfer-hash") as pool:
            digests = list(pool.map(lambda item: self.get_sha256(item[0], mtime_ns=item[1], size=item[2]), pending))
        for (p, _mt, _sz), digest in zip(pending, digests):
            if digest is not None:
                results[p] = digest
        return results


_DIGEST_CACHE = _FileDigestCache()


def _unique_name(base: str, existing: set[str], *, style: str = "paren") -> str:
    if base not in existing:
        return base
    if style == "stem":
        candidate = f"{base}_imported"
        index = 2
        while candidate in existing:
            candidate = f"{base}_imported_{index}"
            index += 1
        return candidate
    candidate = f"{base} (imported)"
    index = 2
    while candidate in existing:
        candidate = f"{base} (imported {index})"
        index += 1
    return candidate


def _is_transient_fs_name(name: str) -> bool:
    return name.startswith(_TRANSIENT_FS_PREFIXES) or name.endswith(_TRANSIENT_FS_SUFFIXES)


def _extract_member_direct(archive: zipfile.ZipFile, member: str | zipfile.ZipInfo, destination: Path) -> None:
    with archive.open(member, "r") as reader, destination.open("wb") as writer:
        shutil.copyfileobj(reader, writer, length=IO_CHUNK_BYTES)


def _link_or_copy_verified(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> None:
    """Materialize ``source`` at ``destination`` via hardlink when possible, else verified copy."""
    destination.unlink(missing_ok=True)
    try:
        if source.is_symlink():
            raise _MissingReusedFileError(str(source))
        resolved = source.resolve()
        st = os.lstat(resolved)
        if not stat_mod.S_ISREG(st.st_mode):
            raise _MissingReusedFileError(str(source))
        if expected_size is not None and st.st_size != expected_size:
            raise _MissingReusedFileError(str(source))
        if expected_sha256 is not None:
            actual = _DIGEST_CACHE.get_sha256(resolved, mtime_ns=st.st_mtime_ns, size=st.st_size)
            if actual != expected_sha256:
                raise _MissingReusedFileError(str(source))
    except OSError as exc:
        raise _MissingReusedFileError(str(source)) from exc

    try:
        os.link(resolved, destination)
        return
    except OSError:
        pass

    try:
        if expected_sha256 is None:
            # Cross-volume raw media can use the OS fast-copy path.
            shutil.copyfile(resolved, destination)
            if expected_size is not None and destination.stat().st_size != expected_size:
                destination.unlink(missing_ok=True)
                raise _MissingReusedFileError(str(source))
            return
        hasher = hashlib.sha256()
        written = 0
        with resolved.open("rb") as reader, destination.open("wb") as writer:
            while chunk := reader.read(IO_CHUNK_BYTES):
                hasher.update(chunk)
                writer.write(chunk)
                written += len(chunk)
        if expected_size is not None and written != expected_size:
            destination.unlink(missing_ok=True)
            raise _MissingReusedFileError(str(source))
        if hasher.hexdigest() != expected_sha256:
            destination.unlink(missing_ok=True)
            raise _MissingReusedFileError(str(source))
    except OSError as exc:
        destination.unlink(missing_ok=True)
        raise _MissingReusedFileError(str(source)) from exc


def _same_file_as_zip_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, existing: Path) -> bool:
    """Check whether ``existing`` already matches ``info`` byte-for-byte in a single streaming pass."""
    try:
        if existing.is_symlink():
            return False
        stat = existing.stat()
    except OSError:
        return False
    if stat.st_size != info.file_size:
        return False
    try:
        with existing.open("rb") as local_handle, archive.open(info, "r") as zip_handle:
            step = 64 << 10
            while True:
                left = local_handle.read(step)
                if not left:
                    return zip_handle.read(1) == b""
                right = zip_handle.read(len(left))
                if left != right:
                    return False
                step = IO_CHUNK_BYTES
    except OSError:
        return False


def _pack_file(
    archive: zipfile.ZipFile,
    entry: _PlannedFile,
    buffer: memoryview,
    on_bytes: Callable[[int], None] | None,
) -> None:
    # One non-following stat supplies both the safety check and ZIP metadata.
    st = entry.source.lstat()
    if not stat_mod.S_ISREG(st.st_mode) or (st.st_size, st.st_mtime_ns) != (entry.size, entry.mtime_ns):
        raise H3Error(f"Project file changed during export: {entry.source.name}")
    timestamp = time.localtime(st.st_mtime)[:6]
    if timestamp[0] < 1980:
        timestamp = (1980, 1, 1, 0, 0, 0)
    elif timestamp[0] > 2107:
        timestamp = (2107, 12, 31, 23, 59, 59)
    info = zipfile.ZipInfo(entry.arc_name.replace(os.sep, "/"), timestamp)
    info.external_attr = (st.st_mode & 0xffff) << 16
    info.file_size = entry.size
    if entry.source.suffix.lower() not in _PRECOMPRESSED_SUFFIXES:
        info.compress_type = zipfile.ZIP_DEFLATED
        info._compresslevel = 1
    with entry.source.open("rb", buffering=0) as reader, archive.open(info, "w") as writer:
        while n := reader.readinto(buffer):
            writer.write(buffer[:n])
            if on_bytes is not None:
                on_bytes(n)
    if info.file_size != entry.size:
        raise H3Error(f"Project file changed during export: {entry.source.name}")


def _iter_scandir_files(
    root_dir: Path,
    rel_prefix: str = "",
    *,
    skip_rel: Callable[[PurePosixPath], bool] | None = None,
) -> Iterable[tuple[Path, str]]:
    for entry, rel in _iter_scandir_entries(root_dir, rel_prefix, skip_rel=skip_rel):
        yield Path(entry.path), rel


def _iter_scandir_entries(
    root_dir: Path,
    rel_prefix: str = "",
    *,
    skip_rel: Callable[[PurePosixPath], bool] | None = None,
) -> Iterable[tuple[os.DirEntry[str], str]]:
    """Walk ``root_dir`` deterministically while pruning skipped directories before statting children."""
    try:
        with os.scandir(root_dir) as raw_entries:
            entries = sorted(raw_entries, key=lambda entry: entry.name)
    except OSError:
        return
    for entry in entries:
        name = entry.name
        if _is_transient_fs_name(name):
            continue
        try:
            if entry.is_symlink():
                continue
            if os.name == "nt" and entry.stat(follow_symlinks=False).st_file_attributes & stat_mod.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            if skip_rel is not None and skip_rel(PurePosixPath(rel)):
                continue
            if entry.is_dir(follow_symlinks=False):
                yield from _iter_scandir_entries(Path(entry.path), rel, skip_rel=skip_rel)
            elif entry.is_file(follow_symlinks=False):
                yield entry, rel
        except OSError:
            continue


def _archive_filename(value: str) -> str:
    if not isinstance(value, str) or "/" in value:
        raise H3Error(f"Unsafe archive filename: {value!r}")
    _validate_arc_entry_name(value)
    return value


def _contained_path(root: Path, path: Path, *, root_is_resolved: bool = False) -> Path:
    resolved = path.resolve()
    abs_root = root if root_is_resolved else root.absolute()
    resolved_root = root if root_is_resolved else root.resolve()
    relative = path.absolute().relative_to(abs_root)
    if not relative.parts or ".." in relative.parts or resolved != resolved_root / relative:
        raise H3Error(f"Unsafe import destination: {path.name!r}")
    return resolved


def _validate_arc_entry_name(name: str) -> PurePosixPath:
    if any(ord(c) < 32 or c in '\\:' for c in name):
        raise H3Error(f"Unsafe archive entry: {name!r}")
    for part in name.split("/"):
        if part in {"", ".", ".."} or (os.name == "nt" and (
            part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved() or any(c in '<>"|?*' for c in part)
        )):
            raise H3Error(f"Unsafe archive entry: {name!r}")
    return PurePosixPath(name)


def _validate_archive(archive: zipfile.ZipFile) -> None:
    for info in archive.infolist():
        if ((info.external_attr >> 16) & _FILE_TYPE_MASK) == _SYMLINK_MODE:
            raise H3Error(f"Unsafe archive entry: {info.filename!r}")
        _validate_arc_entry_name(info.filename.removesuffix("/") if info.is_dir() else info.filename)


def _restore_backup(backup: Path, target: Path, *, replace_target: bool = False) -> bool:
    """Move a rollback backup back over its target, keeping the backup visible if that fails.

    The backup is the user's only copy of the original, so it is never deleted here. When the
    restore cannot run (for example a Windows sharing violation), it is renamed to a visible
    ``<name>.recovered-<id><suffix>`` file next to the target instead of a hidden transient one.
    """
    if not backup.exists() and not backup.is_symlink():
        return True
    try:
        if replace_target or not (target.exists() or target.is_symlink()):
            os.replace(backup, target)
            return True
    except OSError:
        pass
    recovered = target.with_name(f"{target.stem}.recovered-{uuid.uuid4().hex[:8]}{target.suffix}")
    try:
        os.replace(backup, recovered)
    except OSError:
        recovered = backup
    _LOG.warning("Could not restore %s during import rollback; original kept at %s", target, recovered)
    return False


class _StagingTransaction:
    """Stage extracted files, obsolete deletions, and newly created directories with atomic rollback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._file_swaps: list[tuple[Path, Path]] = []
        self._file_deletes: list[Path] = []
        self._tracked_dirs: list[Path] = []
        self._created_parents: list[Path] = []
        self._created_parent_set: set[Path] = set()
        self._prune_roots: list[tuple[Path, bool]] = []
        self._committed = False
        self.deleted_paths: list[Path] = []

    @property
    def deleted_count(self) -> int:
        return len(self.deleted_paths)

    def __enter__(self) -> _StagingTransaction:
        return self

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if self._committed:
            return
        for staging, _target in self._file_swaps:
            staging.unlink(missing_ok=True)
        for folder in self._tracked_dirs:
            shutil.rmtree(folder, ignore_errors=True)
        for parent in reversed(self._created_parents):
            try:
                parent.rmdir()
            except OSError:
                pass

    def _ensure_parent_dir(self, directory: Path) -> None:
        resolved = directory.resolve()
        if resolved in self._created_parent_set:
            return
        missing: list[Path] = []
        cur = resolved
        while not cur.exists():
            missing.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
        for folder in reversed(missing):
            folder.mkdir(parents=True, exist_ok=True)
            if folder not in self._created_parent_set:
                self._created_parent_set.add(folder)
                self._created_parents.append(folder)

    def stage_file(self, target_file: Path, *, target_is_resolved: bool = False) -> Path:
        target = target_file if target_is_resolved else target_file.resolve()
        staging = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.importing"
        with self._lock:
            self._ensure_parent_dir(target.parent)
            self._file_swaps.append((staging, target))
        return staging

    def stage_delete_file(self, target_file: Path) -> None:
        self._file_deletes.append(_contained_path(target_file.parent, target_file))

    def prune_empty_dirs_under(self, root_dir: Path, *, remove_root: bool = False) -> None:
        self._prune_roots.append((root_dir.resolve(), remove_root))

    def track_created_dir(self, folder: Path) -> Path:
        resolved = folder.resolve()
        self._tracked_dirs.append(resolved)
        return resolved

    def commit(self, finalize: Callable[[], None] | None = None) -> None:
        file_backups: list[tuple[Path | None, Path, bool]] = []
        delete_backups: list[tuple[Path, Path]] = []
        swapped_targets = {target for _staging, target in self._file_swaps}
        seen_deletes: set[Path] = set()
        effective_deletes: list[Path] = []
        for candidate in self._file_deletes:
            if candidate in swapped_targets or candidate in seen_deletes:
                continue
            seen_deletes.add(candidate)
            effective_deletes.append(candidate)

        try:
            for staging, target in self._file_swaps:
                if not staging.is_file():
                    continue
                had_target = target.is_file()
                backup: Path | None = None
                if had_target:
                    backup = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.replacing"
                    os.replace(target, backup)
                # Record the swap before placing the new file so a failure here still restores the backup.
                file_backups.append((backup, target, had_target))
                os.replace(staging, target)

            for target in effective_deletes:
                if not target.is_file() and not target.is_symlink():
                    continue
                backup = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.replacing"
                os.replace(target, backup)
                delete_backups.append((backup, target))

            if finalize is not None:
                finalize()
        except BaseException:
            for backup, target in reversed(delete_backups):
                _restore_backup(backup, target)
            for backup, target, had_target in reversed(file_backups):
                if had_target and backup is not None:
                    _restore_backup(backup, target, replace_target=True)
                else:
                    try:
                        target.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise

        self.deleted_paths = [target for _backup, target in delete_backups]
        for backup, _target in delete_backups:
            backup.unlink(missing_ok=True)
        for backup, _target, _had_target in file_backups:
            if backup is not None:
                backup.unlink(missing_ok=True)
        for prune_root, remove_root in self._prune_roots:
            if not prune_root.is_dir():
                continue
            for dirpath, _dirnames, _filenames in os.walk(prune_root, topdown=False):
                current_dir = Path(dirpath)
                if current_dir.resolve() != current_dir or (current_dir == prune_root and not remove_root):
                    continue
                try:
                    current_dir.rmdir()
                except OSError:
                    pass
        self._committed = True


class _ArchiveSource:
    """Unified reader across full and delta project archives, reusing verified local files."""

    def __init__(
        self,
        archive: zipfile.ZipFile,
        manifest: dict[str, Any],
        local_files: dict[str, list[Path]] | None = None,
        *,
        archive_path: Path | None = None,
        direct_paths: Sequence[Path] = (),
    ) -> None:
        self.archive = archive
        self.archive_path = archive_path
        self.is_delta = bool(manifest.get("delta"))
        self.local_files = local_files or {}
        self._stats_lock = threading.Lock()
        self._zip_infos: dict[str, zipfile.ZipInfo] = {
            info.filename: info for info in archive.infolist() if not info.is_dir()
        }
        self.reused_specs: dict[str, tuple[str, int]] = {}
        raw_reused = manifest.get("reused_files")
        if raw_reused is not None:
            if not isinstance(raw_reused, dict):
                raise H3Error("Invalid project archive delta manifest.")
            for raw_arc, spec in raw_reused.items():
                arc_name = str(raw_arc)
                _validate_arc_entry_name(arc_name)
                if not isinstance(spec, dict):
                    raise H3Error(f"Invalid delta entry specification for {arc_name!r}.")
                sha = str(spec.get("sha256") or "").lower()
                try:
                    size = int(spec.get("size", -1))
                except (TypeError, ValueError) as exc:
                    raise H3Error(f"Invalid delta entry size for {arc_name!r}.") from exc
                if not _is_sha256_hex(sha) or size < 0:
                    raise H3Error(f"Invalid delta entry digest for {arc_name!r}.")
                if arc_name not in self._zip_infos:
                    self.reused_specs[arc_name] = (sha, size)

        # Only the transport supplies paths, never a peer-controlled filename.
        self.direct: dict[str, tuple[Path, int]] = {}
        specs = manifest.get("direct_files", [])
        if not isinstance(specs, list) or len(specs) != len(direct_paths):
            raise H3Error("Missing or unexpected direct media files.")
        for spec, path in zip(specs, direct_paths):
            if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
                raise H3Error("Invalid direct media entry.")
            name, size = spec["name"], spec.get("size")
            _validate_arc_entry_name(name)
            if (self.has_entry(name) or type(size) is not int or size <= 0
                    or Path(name).suffix.lower() not in _PRECOMPRESSED_SUFFIXES
                    or path.is_symlink() or not path.is_file() or path.stat().st_size != size):
                raise H3Error(f"Invalid direct media entry: {name!r}")
            self.direct[name] = (path, size)

        self.reused_count = 0
        self.reused_bytes = 0
        self.transferred_content_count = 0
        self.transferred_bytes = 0

    @staticmethod
    def _is_content_asset(arc_name: str, size: int) -> bool:
        return not (arc_name.lower().endswith(".json") and size <= _INLINE_JSON_MAX_BYTES)

    def _entry_size(self, arc_name: str) -> int:
        if arc_name in self._zip_infos:
            return self._zip_infos[arc_name].file_size
        if arc_name in self.direct:
            return self.direct[arc_name][1]
        return self.reused_specs[arc_name][1]

    def _record_reuse(self, arc_name: str, size: int) -> None:
        if self._is_content_asset(arc_name, size):
            with self._stats_lock:
                self.reused_count += 1
                self.reused_bytes += size

    def _record_transfer(self, arc_name: str, size: int) -> None:
        is_content = self._is_content_asset(arc_name, size)
        with self._stats_lock:
            self.transferred_bytes += size
            if is_content:
                self.transferred_content_count += 1

    @cached_property
    def _sorted_entries(self) -> list[str]:
        # ZIP members, local donors, and direct files have disjoint names.
        return sorted((*self._zip_infos, *self.reused_specs, *self.direct))

    def all_entries(self) -> set[str]:
        return set(self._sorted_entries)

    def has_entry(self, arc_name: str) -> bool:
        return arc_name in self._zip_infos or arc_name in self.reused_specs or arc_name in self.direct

    def prefix_entries(self, prefix: str) -> list[str]:
        root = prefix.rstrip("/")
        names = self._sorted_entries
        # '0' immediately follows '/' in Unicode, so this covers all descendants.
        return names[bisect_left(names, root + "/"):bisect_left(names, root + "0")]

    def read_bytes(self, arc_name: str) -> bytes:
        if self._entry_size(arc_name) > _MAX_METADATA_BYTES:
            raise H3Error(f"Archive metadata is too large: {arc_name!r}")
        if arc_name in self._zip_infos:
            return self.archive.read(arc_name)
        if arc_name in self.direct:
            return self.direct[arc_name][0].read_bytes()
        if arc_name in self.reused_specs:
            sha, size = self.reused_specs[arc_name]
            donor = self._find_donor(sha, size)
            with donor.open("rb") as stream:
                data = stream.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
                raise _MissingReusedFileError(arc_name)
            return data
        raise KeyError(arc_name)

    def _find_donor(self, expected_sha: str, expected_size: int, preferred: Path | None = None) -> Path:
        candidates: list[Path] = []
        if preferred is not None:
            candidates.append(preferred)
        candidates.extend(self.local_files.get(expected_sha, ()))
        seen: set[Path] = set()
        for candidate in candidates:
            try:
                if candidate.is_symlink():
                    continue
                resolved = candidate.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                st = os.lstat(resolved)
                if not stat_mod.S_ISREG(st.st_mode) or st.st_size != expected_size:
                    continue
                if _DIGEST_CACHE.get_sha256(resolved, mtime_ns=st.st_mtime_ns, size=st.st_size) == expected_sha:
                    return resolved
            except OSError:
                continue
        raise _MissingReusedFileError(expected_sha)

    def _matches_existing_with(
        self, archive: zipfile.ZipFile, arc_name: str, target: Path
    ) -> tuple[bool, int]:
        if not target.is_file() or target.is_symlink():
            return False, 0
        if arc_name in self.direct:
            path, size = self.direct[arc_name]
            if target.stat().st_size != size:
                return False, size
            with path.open("rb") as source, target.open("rb") as existing:
                while chunk := source.read(IO_CHUNK_BYTES):
                    if chunk != existing.read(len(chunk)):
                        return False, size
                return not existing.read(1), size
        if arc_name in self.reused_specs:
            sha, size = self.reused_specs[arc_name]
            try:
                st = os.lstat(target)
                if (
                    stat_mod.S_ISREG(st.st_mode)
                    and st.st_size == size
                    and _DIGEST_CACHE.get_sha256(target, mtime_ns=st.st_mtime_ns, size=st.st_size) == sha
                ):
                    return True, size
            except OSError:
                pass
            return False, size
        info = self._zip_infos[arc_name]
        return _same_file_as_zip_member(archive, info, target), info.file_size

    def matches_existing(self, arc_name: str, target: Path) -> tuple[bool, int]:
        """Check whether ``target`` on disk already matches ``arc_name`` byte-for-byte."""
        return self._matches_existing_with(self.archive, arc_name, target)

    def _materialize_direct_with(
        self, archive: zipfile.ZipFile, arc_name: str, destination: Path
    ) -> bool:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if arc_name in self.reused_specs:
            sha, size = self.reused_specs[arc_name]
            donor = self._find_donor(sha, size)
            _link_or_copy_verified(donor, destination, expected_sha256=sha, expected_size=size)
            self._record_reuse(arc_name, size)
            return True
        if arc_name in self.direct:
            path, size = self.direct[arc_name]
            try:
                _link_or_copy_verified(path, destination, expected_size=size)
            except _MissingReusedFileError as exc:
                raise H3Error(f"Could not stage transferred media: {arc_name}") from exc
        else:
            _extract_member_direct(archive, self._zip_infos[arc_name], destination)
        self._record_transfer(arc_name, self._entry_size(arc_name))
        return False

    def materialize_direct(self, arc_name: str, destination: Path) -> bool:
        """Write ``arc_name`` directly to ``destination`` (inside a newly created/temp folder)."""
        return self._materialize_direct_with(self.archive, arc_name, destination)

    def _stage_resolved_target(
        self,
        archive: zipfile.ZipFile,
        tx: _StagingTransaction,
        arc_name: str,
        target: Path,
        *,
        allow_in_place: bool | None = None,
    ) -> tuple[Path, bool]:
        if allow_in_place is None:
            allow_in_place = target.suffix.lower() != ".json"

        if allow_in_place:
            same, size = self._matches_existing_with(archive, arc_name, target)
            if same:
                self._record_reuse(arc_name, size)
                return target, True

        staged = tx.stage_file(target, target_is_resolved=True)
        if arc_name in self.reused_specs:
            sha, size = self.reused_specs[arc_name]
            donor = self._find_donor(sha, size, preferred=target if target.exists() else None)
            _link_or_copy_verified(donor, staged, expected_sha256=sha, expected_size=size)
            self._record_reuse(arc_name, size)
            return staged, True

        self._materialize_direct_with(archive, arc_name, staged)
        return staged, False

    def stage_entry(
        self,
        tx: _StagingTransaction,
        arc_name: str,
        destination: Path,
        *,
        allow_in_place: bool | None = None,
    ) -> tuple[Path, bool]:
        """Stage ``arc_name`` for ``destination``; returns ``(work_path, reused_unchanged)``."""
        target = _contained_path(destination.parent, destination)
        return self._stage_resolved_target(
            self.archive, tx, arc_name, target, allow_in_place=allow_in_place
        )

    def _should_parallelize(self, arc_names: Sequence[str]) -> bool:
        if self.archive_path is None or len(arc_names) < 4:
            return False
        if len(arc_names) >= 8:
            return True
        return sum(self._entry_size(name) for name in arc_names) >= (256 << 10)

    def stage_prefix(
        self,
        tx: _StagingTransaction,
        prefix: str,
        dest_dir: Path,
        *,
        overwrite: bool = True,
        direct_into_new_dir: bool = False,
    ) -> tuple[dict[str, Path], dict[str, Path]]:
        """Stage all entries under ``prefix/`` into ``dest_dir``.

        Returns ``(work_paths_by_arc, final_paths_by_arc)``.
        """
        dest_root = dest_dir.resolve()
        if direct_into_new_dir:
            dest_root.mkdir(parents=True, exist_ok=True)
        head = prefix.rstrip("/") + "/"
        work_paths: dict[str, Path] = {}
        final_paths: dict[str, Path] = {}
        pending: list[tuple[str, Path]] = []
        for arc_name in self.prefix_entries(prefix):
            rel = arc_name[len(head) :]
            posix_rel = _validate_arc_entry_name(rel)
            target = _contained_path(
                dest_root, dest_root.joinpath(*posix_rel.parts), root_is_resolved=True
            )
            final_paths[arc_name] = target
            if not overwrite and target.exists():
                self._record_reuse(arc_name, self._entry_size(arc_name))
                work_paths[arc_name] = target
                continue
            pending.append((arc_name, target))

        if not pending:
            return work_paths, final_paths

        if not self._should_parallelize([arc for arc, _ in pending]):
            for arc_name, target in pending:
                if direct_into_new_dir:
                    self._materialize_direct_with(self.archive, arc_name, target)
                    work_paths[arc_name] = target
                else:
                    staged, _reused = self._stage_resolved_target(self.archive, tx, arc_name, target)
                    work_paths[arc_name] = staged
            return work_paths, final_paths

        assert self.archive_path is not None
        archive_path = self.archive_path
        workers = min(_EXTRACT_WORKERS, len(pending))
        shards = [pending[idx::workers] for idx in range(workers)]

        def run_shard(items: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
            out: list[tuple[str, Path]] = []
            with zipfile.ZipFile(archive_path, "r") as local_zf:
                for arc_name, target in items:
                    if direct_into_new_dir:
                        self._materialize_direct_with(local_zf, arc_name, target)
                        out.append((arc_name, target))
                    else:
                        staged, _reused = self._stage_resolved_target(local_zf, tx, arc_name, target)
                        out.append((arc_name, staged))
            return out

        shard_outputs: dict[str, Path] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-transfer-extract") as pool:
            for pairs in pool.map(run_shard, shards):
                for arc_name, work_path in pairs:
                    shard_outputs[arc_name] = work_path
        for arc_name, _target in pending:
            work_paths[arc_name] = shard_outputs[arc_name]
        return work_paths, final_paths

    def extract_prefix_shared(self, prefix: str, dest_dir: Path, *, overwrite: bool = False) -> dict[str, Path]:
        """Extract entries under ``prefix/`` into a shared folder atomically without removing sibling files."""
        dest_root = dest_dir.resolve()
        dest_root.mkdir(parents=True, exist_ok=True)
        head = prefix.rstrip("/") + "/"
        extracted: dict[str, Path] = {}
        pending: list[tuple[str, Path]] = []
        for arc_name in self.prefix_entries(prefix):
            rel = arc_name[len(head) :]
            posix_rel = _validate_arc_entry_name(rel)
            target = _contained_path(
                dest_root, dest_root.joinpath(*posix_rel.parts), root_is_resolved=True
            )
            extracted[arc_name] = target
            if not overwrite and target.exists():
                self._record_reuse(arc_name, self._entry_size(arc_name))
                continue
            pending.append((arc_name, target))

        if not pending:
            return extracted

        def extract_one(archive: zipfile.ZipFile, arc_name: str, target: Path) -> None:
            same, size = self._matches_existing_with(archive, arc_name, target)
            if same:
                self._record_reuse(arc_name, size)
                return
            temp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
            try:
                self._materialize_direct_with(archive, arc_name, temp)
                os.replace(temp, target)
            except BaseException:
                temp.unlink(missing_ok=True)
                raise

        if not self._should_parallelize([arc for arc, _ in pending]):
            for arc_name, target in pending:
                extract_one(self.archive, arc_name, target)
            return extracted

        assert self.archive_path is not None
        archive_path = self.archive_path
        workers = min(_EXTRACT_WORKERS, len(pending))
        shards = [pending[idx::workers] for idx in range(workers)]

        def run_shard(items: list[tuple[str, Path]]) -> None:
            with zipfile.ZipFile(archive_path, "r") as local_zf:
                for arc_name, target in items:
                    extract_one(local_zf, arc_name, target)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-transfer-shared") as pool:
            for _ in pool.map(run_shard, shards):
                pass
        return extracted


def _schedule_obsolete_deletes(
    tx: _StagingTransaction,
    root_dir: Path,
    keep_files: set[Path],
    *,
    skip_rel: Callable[[PurePosixPath], bool] | None = None,
    remove_root_if_empty: bool = False,
) -> None:
    resolved_root = root_dir.resolve()
    if not resolved_root.is_dir():
        return
    resolved_keep = {path.resolve() for path in keep_files}
    for existing_path, _rel in _iter_scandir_files(resolved_root, skip_rel=skip_rel):
        resolved_existing = existing_path.resolve()
        if resolved_existing not in resolved_keep:
            tx.stage_delete_file(resolved_existing)
    tx.prune_empty_dirs_under(resolved_root, remove_root=remove_root_if_empty)


def _is_media_already_cataloged(media_path: Path, store) -> bool:
    if store is None or not media_path.is_file():
        return False
    try:
        resolved = media_path.resolve()
        asset_id = uuid.uuid5(uuid.NAMESPACE_URL, resolved.as_uri()).hex
        with store.connect() as db:
            row = db.execute(
                "SELECT 1 FROM assets a JOIN media_catalog c ON c.asset_id=a.id WHERE a.id=? AND a.available=1",
                (asset_id,),
            ).fetchone()
        return row is not None
    except OSError:
        return False


def _update_snapshot_file(
    path: Path,
    *,
    output_name: str,
    target_media: Path | None = None,
    session_id: str | None = None,
    source_name: str | None = None,
) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data["output"] = output_name
    resolved_media = (target_media if target_media is not None else path.with_name(output_name)).resolve()
    data["asset_id"] = uuid.uuid5(uuid.NAMESPACE_URL, resolved_media.as_uri()).hex
    if isinstance(data.get("settings"), dict):
        if session_id is not None:
            data["settings"]["session"] = session_id
        if source_name is not None and "source" in data["settings"]:
            data["settings"]["source"] = source_name
    write_json_atomic(path, data)
    return data


def _register_imported_media_batch(
    entries: Iterable[tuple[Path, dict[str, Any] | None]], *, store, runtime
) -> None:
    """Index imported output files into the Media library catalog in one batch."""
    if store is None:
        return
    valid = [(media_path, metadata or {}) for media_path, metadata in entries if media_path.is_file()]
    if not valid:
        return
    from h3_app.media_catalog import MediaCatalog

    catalog = MediaCatalog(store, lambda: runtime)
    if len(valid) == 1:
        single = catalog.prepare(valid[0][0], valid[0][1])
        records = [single] if single is not None else []
    else:
        workers = min(_MEDIA_PREPARE_WORKERS, len(valid))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            prepared = list(pool.map(lambda item: catalog.prepare(item[0], item[1]), valid))
        records = [record for record in prepared if record is not None]
    if records:
        store.index_assets(records)


def _collect_referenced_speakers(keys: Iterable[str], runtime) -> tuple[list[dict[str, Any]], list[tuple[Path, str]]]:
    from h3_app.audio import speakers as soundstage_speakers

    metadata: list[dict[str, Any]] = []
    files: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for index, raw_key in enumerate(keys):
        key = str(raw_key or "").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        try:
            preset = soundstage_speakers.load_speaker(key, runtime)
        except H3Error:
            continue
        if not preset.audio.is_file():
            continue
        arc_name = f"speakers/{index}{preset.audio.suffix.lower()}"
        metadata.append(
            {
                "key": preset.key,
                "name": preset.name,
                "group": preset.group,
                "transcript": preset.transcript,
                "description": preset.description,
                "audio_file": arc_name,
            }
        )
        files.append((preset.audio, arc_name))
    return metadata, files


def _transfer_result(
    kind: str,
    source_id: str,
    source_name: str,
    target_id: str,
    target_name: str,
    status: str,
    message: str | None = None,
    *,
    src: _ArchiveSource | None = None,
    tx: _StagingTransaction | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    label = KIND_LABELS.get(kind, kind)
    reused_count = src.reused_count if src is not None else 0
    reused_bytes = src.reused_bytes if src is not None else 0
    transferred_count = src.transferred_content_count if src is not None else 0
    transferred_bytes = src.transferred_bytes if src is not None else 0
    removed_count = tx.deleted_count if tx is not None else 0

    if message is None:
        if status == "skipped":
            message = f'Skipped {label} "{source_name}" (already exists).'
        elif status == "up_to_date":
            message = f'{label} "{target_name}" is already up to date.'
        elif status == "overwritten" and (reused_count > 0 or (src is not None and src.is_delta and removed_count > 0)):
            if transferred_count > 0:
                detail = f"synced {plural(transferred_count, 'changed file')}"
                if reused_count > 0:
                    detail += f", reused {plural(reused_count, 'unchanged file')}"
            elif reused_count > 0:
                detail = f"metadata updated, reused {plural(reused_count, 'unchanged file')}"
            else:
                detail = "metadata updated"
            if removed_count > 0:
                detail += f", removed {removed_count}"
            if reused_bytes >= (64 << 10):
                detail += f" · saved {format_bytes(reused_bytes)}"
            message = f'Overwritten {label} "{target_name}" ({detail}).'
        else:
            message = f'{status.capitalize()} {label} "{target_name}".'

    payload: dict[str, Any] = {
        "kind": kind,
        "source_id": source_id,
        "source_name": source_name,
        "target_id": target_id,
        "target_name": target_name,
        "status": status,
        "message": message,
    }
    if status == "overwritten" and src is not None:
        payload.update(
            {
                "incremental": bool(src.is_delta or reused_count > 0),
                "transferred_files": transferred_count,
                "reused_files": reused_count,
                "removed_files": removed_count,
                "transferred_bytes": transferred_bytes,
                "reused_bytes": reused_bytes,
            }
        )
    if extra:
        payload.update(extra)
    return payload


def format_import_summary_headline(results: Sequence[Mapping[str, Any]]) -> str:
    """Format a concise status-count headline for a batch of project transfer results."""
    if not results:
        return "No projects were imported."
    counts: dict[str, int] = {}
    for item in results:
        status = str(item.get("status") or "imported")
        counts[status] = counts.get(status, 0) + 1
    parts = [f"{count} {status.replace('_', ' ')}" for status, count in counts.items() if count]
    return f"Import finished ({', '.join(parts)})"


def _resolve_named_conflict(
    kind: str, source_id: str, orig_name: str, existing: set[str], conflict: str
) -> tuple[str, str, dict[str, Any] | None]:
    if orig_name not in existing:
        return orig_name, "imported", None
    if conflict == "skip":
        return orig_name, "skipped", _transfer_result(kind, source_id, orig_name, orig_name, orig_name, "skipped")
    if conflict == "overwrite":
        return orig_name, "overwritten", None
    return _unique_name(orig_name, existing), "renamed", None


def _restore_referenced_speakers(entries: list[dict[str, Any]], src: _ArchiveSource, runtime) -> None:
    if not entries:
        return
    from h3_app.audio import speakers as soundstage_speakers

    pending: list[dict[str, Any]] = []
    for entry in entries:
        key = str(entry.get("key") or "")
        audio_file = str(entry.get("audio_file") or "")
        if not key or not src.has_entry(audio_file):
            continue
        try:
            soundstage_speakers.load_speaker(key, runtime)
            continue
        except H3Error:
            pending.append(entry)
    if not pending:
        return
    with TemporaryDirectory(prefix="h3-import-speakers-") as tmp:
        tmp_root = Path(tmp)
        for index, entry in enumerate(pending):
            audio_file = str(entry.get("audio_file") or "")
            suffix = Path(audio_file).suffix.lower() or ".wav"
            clip = tmp_root / f"voice_{index}{suffix}"
            try:
                src.materialize_direct(audio_file, clip)
                soundstage_speakers.save_speaker(
                    str(entry.get("name") or ""),
                    clip,
                    str(entry.get("transcript") or ""),
                    runtime,
                    str(entry.get("description") or ""),
                    str(entry.get("group") or "Global"),
                )
            except (H3Error, KeyError, OSError):
                continue
            finally:
                clip.unlink(missing_ok=True)


@dataclass
class _PlannedFile:
    arc_name: str
    source: Path
    size: int
    mtime_ns: int
    sha256: str = ""

    def checked_stat(self) -> os.stat_result:
        st = self.source.lstat()
        if (not stat_mod.S_ISREG(st.st_mode) or (st.st_size, st.st_mtime_ns) != (self.size, self.mtime_ns)
                or self.source.resolve() != self.source):
            raise H3Error(f"Project file changed during transfer: {self.source.name}")
        return st


@dataclass
class _DirectMedia:
    """Collect large assets in manifest order only when the peer supports raw streams."""

    supported: Callable[[], bool]
    files: list[_PlannedFile] = field(default_factory=list)

    @cached_property
    def enabled(self) -> bool:
        return self.supported()

    @staticmethod
    def eligible(entry: _PlannedFile) -> bool:
        return entry.size >= _DIRECT_MIN_BYTES and Path(entry.arc_name).suffix.lower() in _PRECOMPRESSED_SUFFIXES

    def take(self, entry: _PlannedFile) -> bool:
        if not self.eligible(entry) or not self.enabled:
            return False
        self.files.append(entry)
        return True


@dataclass
class _PlannedBytes:
    arc_name: str
    data: bytes
    sha256: str


class _ExportPlan:
    """Deterministic virtual archive layout shared by full export, delta export, and local diffing."""

    def __init__(self, kind: str, project_id: str) -> None:
        self.kind = kind
        self.project_id = project_id
        self.display_name = project_id
        self.storyboard_takes: str = "all"
        self.added: set[str] = set()
        self.files: list[_PlannedFile] = []
        self.inline: list[_PlannedBytes] = []
        self.portable_digest: str = ""

    def add_file(self, source: Path, arc_name: str) -> bool:
        if arc_name in self.added:
            return False
        try:
            st = source.lstat()
            if not stat_mod.S_ISREG(st.st_mode):
                return False
            return self._record_file(source.resolve(), arc_name, st)
        except OSError:
            return False

    def _record_file(self, resolved: Path, arc_name: str, st: os.stat_result) -> bool:
        if arc_name in self.added or not stat_mod.S_ISREG(st.st_mode):
            return False
        self.added.add(arc_name)
        self.files.append(
            _PlannedFile(
                arc_name=arc_name,
                source=resolved,
                size=st.st_size,
                mtime_ns=st.st_mtime_ns,
            )
        )
        return True

    def add_dir(
        self,
        root_dir: Path,
        prefix: str,
        *,
        skip_rel: Callable[[PurePosixPath], bool] | None = None,
    ) -> None:
        if not root_dir.is_dir():
            return
        # The walk excludes symlinks and junctions. Resolve the root once and
        # reuse scandir metadata instead of resolving every ancestor per file.
        for entry, rel in _iter_scandir_entries(root_dir.resolve(), skip_rel=skip_rel):
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            self._record_file(Path(entry.path), f"{prefix}/{rel}", st)

    def writestr(self, arc_name: str, content: str | bytes) -> None:
        if arc_name in self.added:
            return
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        self.added.add(arc_name)
        self.inline.append(
            _PlannedBytes(
                arc_name=arc_name,
                data=raw,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )

    @property
    def content_file_count(self) -> int:
        return sum(1 for entry in self.files if _ArchiveSource._is_content_asset(entry.arc_name, entry.size))

    @property
    def content_bytes(self) -> int:
        return sum(entry.size for entry in self.files if _ArchiveSource._is_content_asset(entry.arc_name, entry.size))

    @property
    def reusable_digests(self) -> set[str]:
        return {
            entry.sha256
            for entry in self.files
            if entry.sha256 and _ArchiveSource._is_content_asset(entry.arc_name, entry.size)
        }

    def populate_digests(self, precomputed: dict[Path, str] | None = None) -> None:
        digest_map = dict(precomputed or {})
        missing = [
            (entry.source, entry.mtime_ns, entry.size)
            for entry in self.files
            if entry.source not in digest_map
        ]
        if missing:
            digest_map.update(_DIGEST_CACHE.get_many(missing))
        pairs: list[tuple[str, str]] = []
        for entry in self.files:
            sha = digest_map.get(entry.source) or _DIGEST_CACHE.get_sha256(
                entry.source, mtime_ns=entry.mtime_ns, size=entry.size
            )
            if sha is None:
                raise H3Error(f"Project file disappeared during export: {entry.source.name}")
            entry.sha256 = sha
            if entry.arc_name.lower().endswith(".json") and entry.size <= _INLINE_JSON_MAX_BYTES:
                try:
                    raw = entry.source.read_bytes()
                except OSError as exc:
                    raise H3Error(f"Could not read {entry.source.name}: {exc}") from exc
                p_sha = _portable_json_digest(self.kind, entry.arc_name, raw, sha)
            else:
                p_sha = sha
            pairs.append((entry.arc_name, p_sha))
        for inline_entry in self.inline:
            if inline_entry.arc_name.lower().endswith(".json"):
                p_sha = _portable_json_digest(
                    self.kind, inline_entry.arc_name, inline_entry.data, inline_entry.sha256
                )
            else:
                p_sha = inline_entry.sha256
            pairs.append((inline_entry.arc_name, p_sha))
        pairs.sort(key=lambda item: item[0])
        joined = f"kind={self.kind}\n" + "\n".join(f"{arc}\t{digest}" for arc, digest in pairs)
        self.portable_digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _portable_json_digest(kind: str, arc_name: str, raw: bytes, fallback_sha256: str) -> str:
    """Normalize machine-local paths/IDs in small JSON metadata so identical projects compare equal."""
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return fallback_sha256
    if not isinstance(parsed, dict):
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    normalized = copy.deepcopy(parsed)
    lower_arc = arc_name.lower()
    if lower_arc.endswith(".settings.json"):
        normalized.pop("asset_id", None)
        if kind == "dubbing" and isinstance(normalized.get("settings"), dict):
            normalized["settings"].pop("session", None)
    elif kind == "storyboard" and arc_name == "board.json":
        normalized["id"] = ""
    elif kind == "remake" and arc_name == "project.json":
        normalized["owner"] = ""
    elif kind == "dubbing":
        if arc_name == "project.json":
            normalized["session_id"] = ""
        elif arc_name == "session/session.json":
            normalized["id"] = ""
            normalized["updated"] = 0
            last_out = normalized.get("last_output")
            if isinstance(last_out, str) and last_out:
                normalized["last_output"] = PurePosixPath(last_out.replace("\\", "/")).name
        elif arc_name in {"result_player/player.json", "result_player/alignment.json"}:
            container = (
                normalized.get("player")
                if arc_name.endswith("alignment.json") and isinstance(normalized.get("player"), dict)
                else normalized
            )
            if isinstance(container, dict):
                for field_name in ("video", "dub"):
                    val = container.get(field_name)
                    if isinstance(val, str) and val:
                        container[field_name] = PurePosixPath(val.replace("\\", "/")).name
        elif arc_name == "result_player/lip_sync_plan.json":
            normalized["video_mtime_ns"] = 0
    elif kind == "soundstage" and lower_arc.endswith("/.stills.json"):
        pass

    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class _LocalOverwriteState:
    local_id: str
    local_name: str
    portable_digest: str
    files_by_sha256: dict[str, list[Path]] = field(default_factory=dict)
    content_file_count: int = 0
    content_bytes: int = 0

    @property
    def known_digests(self) -> set[str]:
        return set(self.files_by_sha256)


def _write_planned_archive(
    plan: _ExportPlan,
    destination: Path,
    *,
    delta: bool = False,
    known_digests: set[str] | None = None,
    direct: _DirectMedia | None = None,
    on_progress: Callable[[str, int, int, int, int], None] | None = None,
) -> Path:
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.partial")
    reused_files: dict[str, dict[str, Any]] = {}
    manifest: dict[str, Any] = {
        "schema_version": TRANSFER_SCHEMA_VERSION,
        "kind": plan.kind,
        "id": plan.project_id,
        "name": plan.display_name,
        "exported_at": time.time(),
    }
    if plan.kind == "storyboard" and plan.storyboard_takes != "all":
        manifest["storyboard_takes"] = plan.storyboard_takes
    try:
        packed_entries = []
        for entry in plan.files:
            if (
                delta and known_digests and entry.sha256 in known_digests
                and _ArchiveSource._is_content_asset(entry.arc_name, entry.size)
            ):
                reused_files[entry.arc_name] = {"sha256": entry.sha256, "size": entry.size}
            elif direct is None or not direct.take(entry):
                packed_entries.append(entry)
        if direct and direct.files:
            manifest["direct_files"] = [{"name": f.arc_name, "size": f.size} for f in direct.files]
        total_files = len(packed_entries)
        total_bytes = sum(entry.size for entry in packed_entries)
        done_files = 0
        done_bytes = 0
        last_report = 0.0
        if on_progress is not None:
            on_progress("packaging", 0, total_bytes, 0, total_files)
            last_report = time.monotonic()

        def on_chunk_bytes(n_bytes: int) -> None:
            nonlocal done_bytes, last_report
            done_bytes += n_bytes
            if on_progress is not None:
                now = time.monotonic()
                if now - last_report >= 0.2:
                    last_report = now
                    on_progress("packaging", min(done_bytes, total_bytes), total_bytes, done_files, total_files)

        largest = max((entry.size for entry in packed_entries), default=0)
        copy_buffer = memoryview(bytearray(min(IO_CHUNK_BYTES, max(1, largest))))
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
        ) as archive:
            for entry in packed_entries:
                _pack_file(archive, entry, copy_buffer, on_chunk_bytes if on_progress is not None else None)
                done_files += 1
                if on_progress is not None:
                    on_chunk_bytes(0)
            for inline_entry in plan.inline:
                archive.writestr(inline_entry.arc_name, inline_entry.data)
            if delta:
                manifest["delta"] = True
                manifest["tree_digest"] = plan.portable_digest
                manifest["reused_files"] = reused_files
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        temporary.replace(destination)
        if on_progress is not None:
            on_progress("packaging", total_bytes, total_bytes, total_files, total_files)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination
