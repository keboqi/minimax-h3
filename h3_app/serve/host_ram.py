"""Pure-stdlib Linux host & cgroup v1/v2 available RAM probing (`h3_app.serve.host_ram`)."""

from __future__ import annotations

from pathlib import Path


def cgroup_reclaimable_bytes(stat_path: Path, *, v2: bool) -> int:
    """Return reclaimable clean file page-cache + slab bytes from a cgroup `memory.stat` file."""
    stats: dict[str, int] = {}
    try:
        for line in stat_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                try:
                    stats[parts[0]] = int(parts[1])
                except ValueError:
                    continue
    except OSError:
        return 0
    if not stats:
        return 0
    if v2:
        file_lru = stats.get("inactive_file", 0) + stats.get("active_file", 0)
        reclaimable = max(0, file_lru - stats.get("file_dirty", 0) - stats.get("file_writeback", 0))
        if "file" in stats:
            reclaimable = min(reclaimable, max(0, stats["file"] - stats.get("shmem", 0)))
        return reclaimable + stats.get("slab_reclaimable", 0)
    file_lru = (
        stats.get("total_inactive_file", stats.get("inactive_file", 0))
        + stats.get("total_active_file", stats.get("active_file", 0))
    )
    if "total_cache" in stats:
        file_lru = min(file_lru, max(0, stats["total_cache"] - stats.get("total_shmem", 0)))
    elif "cache" in stats:
        file_lru = min(file_lru, max(0, stats["cache"] - stats.get("shmem", 0)))
    return max(0, file_lru)


def available_host_ram_bytes(
    *,
    proc: Path = Path("/proc"),
    cgroup: Path = Path("/sys/fs/cgroup"),
    strict_cgroup: bool = False,
) -> int | None:
    """Return available host/container RAM in bytes on Linux, bounded by visible cgroup limits."""
    available: int | None = None
    try:
        for line in (proc / "meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    available = int(parts[1]) * 1024
                break
    except (OSError, ValueError):
        if strict_cgroup:
            raise
        return None
    if available is None:
        if strict_cgroup:
            raise KeyError("MemAvailable")
        return None

    try:
        cg_lines = (proc / "self" / "cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        if strict_cgroup:
            raise
        cg_lines = []

    # Root limits can remain visible even when process membership is hidden.
    memberships: dict[bool, str] = {} if strict_cgroup else {True: "/", False: "/"}
    for line in cg_lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, relative = parts
        if controllers == "":
            memberships[True] = relative
        elif "memory" in controllers.split(","):
            memberships[False] = relative

    for is_v2, relative in memberships.items():
        if is_v2:
            root, limit_file, used_file = cgroup, "memory.max", "memory.current"
        else:
            root, limit_file, used_file = cgroup / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"

        paths = [root]
        rel_clean = relative.lstrip("/")
        if rel_clean and ".." not in Path(rel_clean).parts:
            nested = root / rel_clean
            while nested != root:
                paths.append(nested)
                nested = nested.parent

        limits_seen = False
        for path in paths:
            lim_path = path / limit_file
            if not lim_path.is_file():
                continue
            limits_seen = True
            try:
                limit = lim_path.read_text(encoding="utf-8").strip()
                if not limit or limit == "max":
                    continue
                limit_bytes = int(limit)
                if not is_v2 and limit_bytes >= (1 << 62):
                    continue
                used = int((path / used_file).read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                if strict_cgroup:
                    raise
                continue
            reclaimable = cgroup_reclaimable_bytes(path / "memory.stat", v2=is_v2)
            effective_used = max(0, used - reclaimable)
            available = min(available, max(0, limit_bytes - effective_used))

        if strict_cgroup and not limits_seen:
            raise RuntimeError("Cannot determine container RAM headroom for sleep")

    return available


__all__ = ["available_host_ram_bytes", "cgroup_reclaimable_bytes"]
