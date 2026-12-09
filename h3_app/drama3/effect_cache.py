"""Lookup of revision-keyed manifests for Soundstage still effects."""

import os
from pathlib import Path

_HEX_DIGITS = frozenset("0123456789abcdef")
_KEY_LEN = 16


def manifest_candidates(directory: Path, image: str, preferred: Path, suffix: str, *, exact: bool = False):
    """Yield the preferred path first, then older revisions ordered by modification time."""
    yield preferred
    if exact:
        return

    prefix = f"{image}."
    prefix_len = len(prefix)
    expected_len = prefix_len + _KEY_LEN + len(suffix)
    preferred_name = preferred.name
    candidates: list[tuple[int, str, Path]] = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if (
                    name == preferred_name
                    or len(name) != expected_len
                    or not name.startswith(prefix)
                    or not name.endswith(suffix)
                    or not all(ch in _HEX_DIGITS for ch in name[prefix_len:prefix_len + _KEY_LEN])
                ):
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
