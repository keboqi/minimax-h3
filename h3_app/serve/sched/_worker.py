"""Thread lifecycle shared by model-owned schedulers."""

from abc import ABC, abstractmethod
import threading


class SchedulerWorker(ABC):
    """Serialize admission and shutdown on the same condition as the queue."""

    def __init__(self, name: str, *, prefix: str = "") -> None:
        self.name = name
        self._thread_name = prefix + name
        self._condition = threading.Condition()
        self._worker: threading.Thread | None = None
        self._stopped = False

    def start(self) -> None:
        with self._condition:
            if self._stopped:
                raise RuntimeError(f"{self.name} scheduler stopped")
            if self._worker is None:
                worker = threading.Thread(target=self._loop, name=self._thread_name, daemon=True)
                worker.start()
                self._worker = worker

    def stop(self) -> None:
        with self._condition:
            self._stopped = True
            self._cancel_pending()
            self._condition.notify_all()
            worker = self._worker
        # Runners can destroy their weights and KV pools as soon as stop returns.
        if worker is not None and worker is not threading.current_thread():
            worker.join()

    @abstractmethod
    def _cancel_pending(self) -> None:
        """Fail queued work while holding the condition. The worker owns in-flight work."""

    @abstractmethod
    def _loop(self) -> None:
        """Run until stopped, completing all in-flight work before returning."""
