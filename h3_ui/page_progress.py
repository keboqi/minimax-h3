"""Optional progress and result snapshots for standalone generator jobs."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Iterator

from .page_routes import PageRun, run_job
from .page_runs import Runs


@dataclass
class ProgressRun(PageRun):
    progress: dict[str, Any] = field(default_factory=dict)
    result: Any = None


class ProgressRuns(Runs):
    def __init__(self, busy: str, *, scenes: bool = False, shared: bool = False):
        super().__init__(busy=busy, shared=shared)
        self.scenes = scenes

    def update(self, run_id: str, *, stage: str | None = None, current: int | None = None,
               total: int | None = None, percent: int | None = None,
               active_scenes: list[str] | None = None) -> None:
        with self.lock:
            run = self.items.get(run_id)
            if not isinstance(run, ProgressRun):
                return
            if stage is not None:
                run.progress["stage"] = stage
            if percent is not None:
                run.progress["percent"] = max(0, min(100, int(percent)))
            if self.scenes:
                if current is not None:
                    run.progress["current"] = int(current)
                if total is not None:
                    run.progress["total"] = int(total)
                if active_scenes is not None:
                    run.progress["active_scenes"] = list(active_scenes)

    def public_run(self, run: PageRun, project_id: str) -> dict[str, Any]:
        with self.lock:
            data = run.public(project_id)
            if isinstance(run, ProgressRun) and run.progress:
                data["progress"] = dict(run.progress)
            if getattr(run, "result", None) is not None:
                data["result"] = run.result
            return data

    def launch_job(self, *, owner: str, session: Any, project_id: str, kind: str,
                   family: str, values: list[Any], status: str,
                   work_gen: Callable[[ProgressRun], Iterator[str]],
                   conflict_key: str | None = None) -> ProgressRun:
        run = ProgressRun(owner=owner, storyboard_id=project_id, kind=kind, status=status, conflict_key=conflict_key)
        run.progress = {"started_at": time.time(), "stage": kind, "percent": None}
        if self.scenes:
            run.progress["active_scenes"] = []

        def work(active: ProgressRun) -> None:
            for message in run_job(active, owner, session, family, values, lambda *_: work_gen(active)):
                active.status = str(message)

        self.start(run, work)
        return run
