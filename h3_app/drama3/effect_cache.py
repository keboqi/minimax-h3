"""Lookup of revision-keyed manifests and sidecar directories for Soundstage still effects."""

from __future__ import annotations

from collections.abc import Collection
import os
from pathlib import Path

SIDECAR_FOLDERS = (".effect-masks", ".effect-depth", ".effect-normals")

_HEX_DIGITS = frozenset("0123456789abcdef")
_KEY_LEN = 16


def dir_file_names(directory: Path) -> frozenset[str]:
    """Return the set of regular filenames in ``directory`` via a single scandir."""
    names: list[str] = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    if entry.is_file():
                        names.append(entry.name)
                except OSError:
                    continue
    except OSError:
        return frozenset()
    return frozenset(names)


def manifest_candidates(
    directory: Path,
    image: str,
    preferred: Path,
    suffix: str,
    *,
    exact: bool = False,
    dir_names: Collection[str] | None = None,
):
    """Yield the preferred path first, then older revisions ordered by modification time."""
    if dir_names is None:
        yield preferred
    elif preferred.name in dir_names:
        yield preferred
    if exact:
        return

    prefix = f"{image}."
    prefix_len = len(prefix)
    expected_len = prefix_len + _KEY_LEN + len(suffix)
    preferred_name = preferred.name

    def is_revision(name: str) -> bool:
        return (
            name != preferred_name
            and len(name) == expected_len
            and name.startswith(prefix)
            and name.endswith(suffix)
            and all(ch in _HEX_DIGITS for ch in name[prefix_len:prefix_len + _KEY_LEN])
        )

    candidates: list[tuple[int, str, Path]] = []
    if dir_names is not None:
        for name in dir_names:
            if not is_revision(name):
                continue
            path = directory / name
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                continue
            candidates.append((mtime_ns, name, path))
    else:
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    name = entry.name
                    if not is_revision(name):
                        continue
                    try:
                        if not entry.is_file():
                            continue
                        mtime_ns = entry.stat().st_mtime_ns
                    except OSError:
                        continue
                    candidates.append((mtime_ns, name, Path(entry.path)))
        except OSError:
            return
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, _, path in candidates:
        yield path
