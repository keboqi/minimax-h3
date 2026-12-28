"""Linux process-group inspection and cgroup-aware host RAM headroom helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from h3_app.serve.host_ram import available_host_ram_bytes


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


def available_ram(proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> int:
    """Host headroom bounded by visible cgroup limits (excluding reclaimable file page cache)."""
    avail = available_host_ram_bytes(proc=proc, cgroup=cgroup, strict_cgroup=True)
    assert avail is not None
    return avail
