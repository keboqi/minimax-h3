"""Batch produce: run Auto-produce on every selected Soundstage project.

Supports two scheduling strategies:
- ``project_sequential``: finish each project end-to-end before starting the next.
- ``stage_grouped``: keep each GPU engine family resident across projects by running
  prepare (LLM) -> cast_and_audio (VoiceDesign/SFX) -> speech (Drama 3/S2-Pro) ->
  illustrate (ComfyUI) in contiguous windows.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from h3_app.errors import H3Error
from h3_app.llm.gemini import owner_context
from h3_app.soundstage.producer import (
    STAGE_CAST_AND_AUDIO,
    STAGE_ILLUSTRATE,
    STAGE_ORDER,
    STAGE_PREPARE,
    STAGE_SPEECH,
    STRATEGY_PROJECT_SEQUENTIAL,
    STRATEGY_STAGE_GROUPED,
    normalize_batch_strategy,
    plan_stage_grouped_batches,
)

from ..page_queue import BLOCKED, FAILED, STOPPED, WAITING, QueueItem, QueueMessages, RunQueue, RunQueues
from ..page_runs import Run

PRODUCING, DONE = "producing", "done"
INTERRUPTED = ("Auto interrupted.", "Interrupted.")

MESSAGES = QueueMessages(
    busy="A batch is already running. Stop it before starting another.",
    idle="No batch is running.",
    interrupting="Stopping the current project; the rest won't start.",
    pending="Stopping once the current step answers; the rest won't start.",
    after_step="Stopping once the current step answers; the rest won't start.",
    not_started="Not started: the batch was stopped.",
)


class Batches(RunQueues):
    """One batch per owner. ``start_auto(owner, name, session, body)`` starts a project's Auto run
    (or refuses it), with ``writer`` the writer service unprepared scripts are rewritten with."""

    working = (PRODUCING,)
    thread_name = "soundstage-batch"

    def __init__(self, start_auto: Callable[[str, str, Any, dict], Run],
                 interrupt: Callable[[Any, Run], str] | None, *, store=None, job_lookup=None):
        super().__init__(MESSAGES, interrupt, store=store, kind="soundstage_batch", job_lookup=job_lookup)
        self.start_auto = start_auto

    def start(
        self,
        owner,
        names: list[str],
        session,
        writer: dict | None = None,
        *,
        illustrate=None,
        strategy: str | None = None,
    ) -> RunQueue:
        names = list(dict.fromkeys(str(value) for value in names or [] if value))
        if not names:
            raise H3Error("Select at least one project to produce.")
        resolved_strategy = (
            normalize_batch_strategy(strategy, project_count=len(names))
            if strategy is not None
            else STRATEGY_PROJECT_SEQUENTIAL
        )
        planned = plan_stage_grouped_batches(
            names,
            illustrate=bool(illustrate) if illustrate is not None else True,
            strategy=resolved_strategy,
        )
        body = {"writer": dict(writer or {}), "illustrate": illustrate}
        return super().start(
            owner,
            [QueueItem(name, name) for name in names],
            session,
            body=body,
            strategy=resolved_strategy,
            stage_plan=[{"stage": step.stage, "project": step.project_name} for step in planned],
        )

    def payload(self, owner) -> dict[str, Any] | None:
        out = super().payload(owner)
        if out is None:
            return None
        queue = self.queues.get(owner)
        if queue is not None:
            out["strategy"] = queue.options.get("strategy") or STRATEGY_PROJECT_SEQUENTIAL
            if queue.options.get("stage_plan"):
                out["stage_plan"] = queue.options["stage_plan"]
        return out

    def stopping(self, run: Run) -> None:
        # Auto checks this between its steps, so a stop during the rewrite ends it before the GPU.
        if hasattr(run, "request_stop"):
            run.request_stop()
        else:
            run.stop_requested = True

    def _execute(self, queue: RunQueue):
        if queue.options.get("strategy") != STRATEGY_STAGE_GROUPED:
            super()._execute(queue)
            return
        body = dict(queue.options.get("body") or {})
        illustrate = body.get("illustrate")
        stages = STAGE_ORDER if illustrate is not False else (STAGE_PREPARE, STAGE_CAST_AND_AUDIO, STAGE_SPEECH)
        messages: dict[str, list[str]] = {item.key: [] for item in queue.items}
        try:
            for stage in stages:
                for item in queue.items:
                    if item.state in (FAILED, STOPPED, DONE, BLOCKED):
                        continue
                    if queue.stopping:
                        item.state, item.detail = STOPPED, self.messages.not_started
                        self._checkpoint(queue)
                        continue
                    queue.current = item
                    if item.started_at is None:
                        item.started_at = time.time()
                    item.state = PRODUCING
                    item.detail = f"Stage: {stage}"
                    self._checkpoint(queue)
                    stage_body = {**body, "stages": [stage]}
                    with owner_context(queue.owner):
                        try:
                            run = self.wait(queue, self.start_auto(queue.owner, item.key, queue.session, stage_body))
                        except (H3Error, ValueError, KeyError) as exc:
                            item.state, item.detail = FAILED, str(exc) or "This project can't be produced."
                            item.finished_at = time.time()
                            self._checkpoint(queue)
                            continue
                    if run.error is None and run.status not in INTERRUPTED:
                        if run.message:
                            messages[item.key].append(run.message)
                    elif queue.stopping or run.status in INTERRUPTED:
                        queue.stopping = True
                        item.state, item.detail = STOPPED, run.error or "Interrupted; what was made so far is kept."
                        item.finished_at = time.time()
                        self._checkpoint(queue)
                    else:
                        item.state, item.detail = FAILED, run.error
                        item.finished_at = time.time()
                        self._checkpoint(queue)
            for item in queue.items:
                if item.state == PRODUCING:
                    item.state = DONE
                    item.detail = " ".join(filter(None, ["Spoken.", *messages.get(item.key, ())]))
                    item.finished_at = time.time()
                    self._checkpoint(queue)
        except Exception as exc:
            queue.error = str(exc)
        finally:
            for item in queue.items:
                if item.state in (WAITING, *self.working):
                    item.state, item.detail = STOPPED, item.detail or "Not finished."
                    if item.finished_at is None:
                        item.finished_at = time.time()
            queue.run = None
            queue.finished_at = time.time()
            self._checkpoint(queue)

    def process(self, queue: RunQueue, item: QueueItem):
        item.state = PRODUCING
        try:
            run = self.wait(queue, self.start_auto(queue.owner, item.key, queue.session, queue.options["body"]))
        except (H3Error, ValueError, KeyError) as exc:
            item.state, item.detail = FAILED, str(exc) or "This project can't be produced."
            return
        if run.error is None and run.status not in INTERRUPTED:
            item.state, item.detail = DONE, " ".join(filter(None, ["Spoken.", run.message]))
        elif queue.stopping or run.status in INTERRUPTED:
            # Interrupting the project from its own page stops the batch too, as auto render does.
            queue.stopping = True
            item.state, item.detail = STOPPED, run.error or "Interrupted; what was made so far is kept."
        else:
            item.state, item.detail = FAILED, run.error
