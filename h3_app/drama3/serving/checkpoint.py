"""Linux process-group inspection and cgroup-aware host RAM headroom helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Process:
    pid: int
    group: int
    session: int
    started: int


def process_info(pid: int, proc: Path = Path("/proc")) -> Process:
    # comm may contain spaces and parentheses. Field 3 follows the last ')'.
    fields = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        raise ProcessLookupError(f"Process {pid} is a zombie")
    return Process(pid, int(fields[2]), int(fields[3]), int(fields[19]))


def group_processes(group: int, proc: Path = Path("/proc")) -> dict[int, Process]:
    found = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            info = process_info(int(entry.name), proc)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if info.group == group and info.session == group:
            found[info.pid] = info
    return found


def _cgroup_reclaimable_bytes(stat_path: Path, *, v2: bool) -> int:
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


def available_ram(proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> int:
    """Host headroom bounded by visible cgroup limits (excluding reclaimable file page cache)."""
    info = dict(line.split(":", 1) for line in (proc / "meminfo").read_text().splitlines())
    available = int(info["MemAvailable"].split()[0]) * 1024
    for line in (proc / "self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if controllers == "":
            root, limit_file, used_file, is_v2 = cgroup, "memory.max", "memory.current", True
        elif "memory" in controllers.split(","):
            root, limit_file, used_file, is_v2 = cgroup / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", False
        else:
            continue
        paths = [root]
        if ".." not in Path(relative).parts:
            nested = root / relative.lstrip("/")
            while nested != root:
                paths.append(nested)
                nested = nested.parent
        limits_seen = False
        for path in paths:
            if not (path / limit_file).is_file():
                continue
            limits_seen = True
            limit = (path / limit_file).read_text().strip()
            if limit != "max":
                limit_bytes = int(limit)
                if not is_v2 and limit_bytes >= (1 << 62):
                    continue
                used = int((path / used_file).read_text())
                reclaimable = _cgroup_reclaimable_bytes(path / "memory.stat", v2=is_v2)
                effective_used = max(0, used - reclaimable)
                available = min(available, max(0, limit_bytes - effective_used))
        if not limits_seen:
            raise RuntimeError("Cannot determine container RAM headroom for sleep")
    return available
