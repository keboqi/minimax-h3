from threading import Event

import pytest

from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from h3_app.llm.gemini import current_owner
from h3_ui import page_progress
from h3_ui.page_routes import PageRun


def launch(runs, work, owner="alice"):
    return runs.launch_job(owner=owner, session=None, project_id="project", kind="build",
                           family="image", values=[], status="queued", work_gen=work)


@pytest.mark.parametrize("scenes", [True, False])
def test_progress_lifetime_and_owner(monkeypatch, scenes):
    runs = page_progress.ProgressRuns("busy", scenes=scenes)
    release = Event()
    started = Event()
    calls = []

    def admitted(run, owner, session, family, values, callback):
        calls.append((current_owner(), family))
        yield from callback()

    def work(run):
        started.set()
        assert release.wait(5)
        runs.update(run.id, stage="done", percent=110, current=1, total=1, active_scenes=["a"])
        run.result = {"id": "host"}
        yield "ready"

    monkeypatch.setattr(page_progress, "run_job", admitted)
    first = launch(runs, work)
    try:
        assert started.wait(5)
        snapshot = runs.public_run(first, "project")
        assert snapshot["active"] and "result" not in snapshot
        assert snapshot["progress"]["percent"] is None
        assert ("active_scenes" in snapshot["progress"]) == scenes
        assert runs.latest("bob", "project") is None
        with pytest.raises(H3Error, match="busy"):
            launch(runs, work)
        second = launch(runs, work, owner="bob")
    finally:
        release.set()
    assert first.done.wait(5) and second.done.wait(5)
    assert sorted(calls) == [("alice", "image"), ("bob", "image")]
    final = runs.public_run(first, "project")
    assert final["result"] == {"id": "host"} and final["status"] == "ready"
    assert final["progress"]["percent"] == 100
    assert final["progress"].get("active_scenes") == (["a"] if scenes else None)
    assert snapshot["progress"]["percent"] is None
    first.finished_at = 0
    compact = PageRun(owner="alice", storyboard_id="compact", kind="compact")
    runs.start(compact, lambda run: setattr(run, "result", {}))
    assert compact.done.wait(5)
    assert first.id not in runs.items and len(calls) == 2
    data = runs.public_run(compact, "compact")
    assert "progress" not in data and data["result"] == {}


@pytest.mark.parametrize("error,status", [(JobCancelled(), "Interrupted."), (H3Error("busy"), "Stopped.")])
def test_admission_failure(monkeypatch, error, status):
    def reject(*args):
        raise error

    monkeypatch.setattr(page_progress, "run_job", reject)
    runs = page_progress.ProgressRuns("busy")
    run = launch(runs, lambda _: iter(()))
    assert run.done.wait(5)
    result = runs.public_run(run, "project")
    assert not result["active"] and result["status"] == status
    assert "result" not in result and run.job_id is None
