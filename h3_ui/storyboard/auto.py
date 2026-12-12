"""Auto render: generate every selected storyboard's remaining scenes, export each to Media, in turn.

Each storyboard runs as the same generate and export runs the page starts by hand, so a
storyboard opened during the queue shows its progress as usual. The queue lives in this
process only: a restart ends it, and the storyboards keep what was made.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from h3_app import media_review, storyboard as sb
from h3_app.errors import H3Error
from h3_app.llm import decisions

from ..page_queue import FAILED, STOPPED, WAITING, QueueItem, QueueMessages, RunQueue, RunQueues
from ..page_runs import Run

RENDERING, EXPORTING = "rendering", "exporting"
EXPORTED, INCOMPLETE = "exported", "incomplete"
__all__ = ["AutoRenders", "WAITING", "RENDERING", "EXPORTING", "EXPORTED", "INCOMPLETE", "FAILED", "STOPPED"]

MESSAGES = QueueMessages(
    busy="Auto render is already running. Stop it before starting another.",
    idle="Auto render isn't running.",
    interrupting="Stopping the current storyboard; the rest won't start.",
    pending="Stopping once the current storyboard's run starts.",
    after_step="Stopping after the current step; the rest won't start.",
    not_started="Not started: auto render was stopped.",
)


class AutoRenders(RunQueues):
    """One auto-render queue per owner: each storyboard generates its remaining scenes, then exports."""

    working = (RENDERING, EXPORTING)
    thread_name = "storyboard-auto-render"

    def __init__(self, service: Callable[[], sb.StoryboardService], *,
                 start_generation: Callable[[str, str, Any], Run], start_export: Callable[[str, str], Run],
                 interrupt: Callable[[Any, Run], str] | None, store=None, job_lookup=None,
                 retry_scene: Callable[[str, str, str, str, Any], Run] | None = None):
        super().__init__(MESSAGES, interrupt, store=store, kind="storyboard_auto", job_lookup=job_lookup)
        self.service = service
        self.start_generation = start_generation
        self.start_export = start_export
        self.retry_scene = retry_scene

    def start(self, owner, storyboard_ids: list[str], session, *, burn_subtitles: bool = False,
              export_translation: bool = False, translation_model: str = "", qc_retry: bool = False) -> RunQueue:
        ids = list(dict.fromkeys(str(value) for value in storyboard_ids or [] if value))
        if not ids:
            raise H3Error("Select at least one storyboard to render.")
        items = [QueueItem(storyboard_id, self.service().load(owner, storyboard_id)["name"]) for storyboard_id in ids]
        return super().start(
            owner, items, session,
            burn_subtitles=bool(burn_subtitles),
            export_translation=bool(export_translation),
            translation_model=str(translation_model or ""),
            qc_retry=bool(qc_retry),
        )

    def interruptible(self, run: Run) -> bool:
        return run.kind == "generate"  # An export finishes; it's quick and leaves nothing half made.

    def process(self, queue: RunQueue, item: QueueItem):
        try:
            self._render_board(queue, item)
        except (H3Error, ValueError, KeyError, OSError) as exc:
            item.state, item.detail = FAILED, str(exc) or "This storyboard is gone."

    @staticmethod
    def _stopped(queue, item):
        if not queue.stopping:
            return False
        item.state, item.detail = STOPPED, "Interrupted. The scenes made so far are kept."
        return True

    def _generate(self, queue, item, scene=None):
        args = queue.owner, item.key
        if scene is None:
            run = self.start_generation(*args, queue.session)
        else:
            run = self.retry_scene(*args, scene["id"], scene["in_use"], queue.session)
        self.wait(queue, run)
        if run.status == "Interrupted.":
            queue.stopping = True
        if self._stopped(queue, item):
            return False
        if run.error:
            item.state, item.detail = FAILED, f"{item.detail} {run.error}".strip()
            return False
        return True

    def _complete_board(self, queue, item, board):
        readiness = sb.model.scene_readiness(board)
        if sb.model.READY in readiness:
            item.state, item.detail = RENDERING, ""
            if not self._generate(queue, item):
                return None
            board = self.service().load(queue.owner, item.key)
            readiness = sb.model.scene_readiness(board)
        left = [str(i) for i, status in enumerate(readiness, 1) if status != sb.DONE]
        if left:
            item.state = INCOMPLETE
            item.detail = f"Not exported. Check scene {', '.join(left)} for missing input or unfinished work."
            return None
        return board

    def _render_board(self, queue, item):
        board = self.service().load(queue.owner, item.key)
        item.name = board["name"]
        if self._stopped(queue, item):
            return
        board = self._complete_board(queue, item, board)
        if board is None:
            return
        warning = ""
        if queue.options.get("qc_retry") and self.retry_scene is not None:
            key = decisions.key_or_none("")
            if key is None:
                warning = " Quality review skipped. Gemini Decision is unavailable."
            else:
                warning = self._review_scenes(queue, item, board, key)
                if warning is None:
                    return
        if self._stopped(queue, item):
            return
        item.state, item.detail = EXPORTING, ""
        options = {name: True for name in ("burn_subtitles", "export_translation") if queue.options.get(name)}
        if options.get("export_translation") and queue.options.get("translation_model"):
            options["translation_model"] = queue.options["translation_model"]
        run = self.wait(queue, self.start_export(queue.owner, item.key, **options))
        if run.error:
            item.state, item.detail = FAILED, run.error
        else:
            item.state, item.detail = EXPORTED, (run.message or "Exported to Media.") + warning

    def _review_scenes(self, queue, item, board, key):
        """Return an optional export warning, or None if generation stopped or failed."""
        warning = ""
        skipped = []
        affected = set()
        retried = False
        for index, scene in enumerate(board["scenes"]):
            if self._stopped(queue, item):
                return None
            if index in affected or sb.is_media(scene):
                continue
            take = sb.active_take(board, scene)
            if sb.is_imported_take(take):
                continue
            video = take.get("video")
            if not video or not Path(video).is_file():
                continue
            item.state, item.detail = RENDERING, f"Reviewing scene {index + 1} of {len(board['scenes'])}."
            try:
                rev = media_review.public(video)
                if not rev or rev.get("status") != media_review.DONE:
                    rev = media_review.review(video, scene.get("prompt") or "", key=key, detailed=True)
                    media_review.save_decision(video, rev)
                score = rev.get("score") if rev.get("score") is not None else rev.get("fit")
            except Exception:
                # Reviews are optional. Generation failures must still stop this board.
                skipped.append(str(index + 1))
                continue
            if not isinstance(score, (int, float)) or score >= 55:
                continue
            if self._stopped(queue, item):
                return None
            item.detail = f"Retrying scene {index + 1} (score {score}/100)."
            if not self._generate(queue, item, scene):
                return None
            retried = True
            # Don't score obsolete continuations. Refresh them together after all retries.
            affected.update(sb.affected_by(board, index))
        if skipped:
            warning = f" Review unavailable for scene {', '.join(skipped)}."
        if retried:
            if self._stopped(queue, item):
                return None
            board = self.service().load(queue.owner, item.key)
            if self._complete_board(queue, item, board) is None:
                return None
        return warning
