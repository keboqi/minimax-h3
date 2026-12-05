"""Lookup of revision-keyed manifests for Soundstage still effects."""

from pathlib import Path
import re


def _manifest_sort_key(path: Path) -> tuple[int, str]:
    try:
        return (path.stat().st_mtime_ns, path.name)
    except OSError:
        return (-1, path.name)


def manifest_candidates(directory: Path, image: str, preferred: Path, suffix: str, *, exact: bool = False):
    """Yield the preferred path first, then older revisions ordered by modification time."""
    yield preferred
    if exact:
        return

    pattern = re.compile(rf"{re.escape(str(image))}\.[0-9a-f]{{16}}{re.escape(suffix)}")
    try:
        candidates = [
            entry for entry in directory.iterdir()
            if entry != preferred and pattern.fullmatch(entry.name) and entry.is_file()
        ]
    except OSError:
        return
    yield from sorted(candidates, key=_manifest_sort_key, reverse=True)
