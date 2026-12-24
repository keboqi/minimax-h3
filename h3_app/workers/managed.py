"""Declarative single-bundle isolated resident GPU worker manager."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Callable

from h3_app import gpu_runtime
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_app.workers.resident import RequestFailed, ResidentWorker as BaseResidentWorker, WorkerSlot
from h3_gpu import (
    CPU_ONLY_MESSAGE,
    has_full_studio,
    supports_local_gpu,
    unavailable_backend_message,
)


@dataclass(frozen=True)
class SingleBundleWorkerSpec:
    family: str
    name: str
    label: str
    worker_script: Path
    venv_env_var: str
    default_venv_dirname: str
    log_env_var: str
    default_log_dirname: str
    load_headroom_mib: float
    ready_marker: str
    fingerprint: Callable[[], str]
    install_commands: Callable
    weights_ready: Callable[[Path], bool]
    setup_timeout: int = 1800
    local_gpu_capability: str | None = None
    fallback_venv_env_var: str = ""


class SingleBundleWorker:
    """Lifecycle manager for an isolated-venv offline GPU worker with one weight bundle."""

    def __init__(self, spec: SingleBundleWorkerSpec, *, worker_cls: type[BaseResidentWorker] | None = None):
        self.spec = spec
        self.slot = WorkerSlot()
        if worker_cls is None:
            label = spec.label
            script = spec.worker_script

            class _BoundWorker(BaseResidentWorker):
                def __init__(self, python: Path, models: Path, log: Path):
                    super().__init__(
                        python,
                        script,
                        models,
                        log,
                        label=label,
                        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                    )

            self.worker_cls = _BoundWorker
        else:
            self.worker_cls = worker_cls

    def log_dir(self, runtime) -> Path:
        path = Path(os.getenv(self.spec.log_env_var) or runtime.output_dir / self.spec.default_log_dirname)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def models_dir(runtime) -> Path:
        return (runtime.comfy_dir / "models").resolve()

    def prepare(self, runtime, log: Path, *, report: Callable[[str], None] | None = None) -> Path:
        venv = Path(
            os.getenv(self.spec.venv_env_var)
            or (os.getenv(self.spec.fallback_venv_env_var) if self.spec.fallback_venv_env_var else "")
            or runtime.script_dir / "h3" / self.spec.default_venv_dirname
        )
        return worker_env.prepare_venv(
            venv,
            log,
            name=self.spec.name,
            label=self.spec.label,
            fingerprint=self.spec.fingerprint(),
            ready_marker=self.spec.ready_marker,
            install_commands=self.spec.install_commands,
            timeout=self.spec.setup_timeout,
            report=report,
        )

    def ensure_weights(
        self,
        runtime,
        python: Path,
        log: Path,
        *,
        hf_token: str | None = None,
        report: Callable[[str], None] | None = None,
    ) -> bool:
        """Download once, online; the resident worker itself never touches the Hub."""
        models = self.models_dir(runtime)
        if self.spec.weights_ready(models):
            return False
        env = {"HF_XET_HIGH_PERFORMANCE": "1", **({"HF_TOKEN": hf_token} if hf_token else {})}
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            env[key] = "0"
        worker_env.run_process(
            [str(python), str(self.spec.worker_script), "download", str(models)],
            log,
            timeout=runtime.generation_timeout,
            env=env,
            label=f"{self.spec.label} download",
            report=report,
        )
        gpu_runtime.persist_caches()
        return True

    def stop(self) -> bool:
        return self.slot.stop()

    def loaded_models(self) -> set[str]:
        with self.slot.lock:
            worker = self.slot.running()
            return set(worker.loaded) if worker is not None else set()

    def make_room(self, free_gpu) -> None:
        gpu_runtime.make_vram_room(self.spec.load_headroom_mib, free_gpu, keep_worker=self.spec.family)

    def run_request(
        self,
        payload: dict,
        *,
        runtime,
        free_gpu,
        release_hook: Callable[[str], None],
        force_offload: bool = False,
        hf_token: str | None = None,
        report: Callable[[str], None] | None = None,
    ) -> dict:
        if not has_full_studio() and not (
            self.spec.local_gpu_capability and supports_local_gpu(self.spec.local_gpu_capability)
        ):
            raise H3Error(unavailable_backend_message())
        gpu_runtime.register_local_gpu_worker(self.spec.family, self.stop)
        from h3_app.jobs import JOBS

        def emit_console(message: str) -> None:
            if not message:
                return
            try:
                print(f"[{self.spec.label}] {message}", flush=True)
            except UnicodeEncodeError:
                encoding = sys.stdout.encoding or "ascii"
                safe = message.encode(encoding, errors="replace").decode(encoding)
                print(f"[{self.spec.label}] {safe}", flush=True)

        def worker_progress(message: str) -> None:
            emit_console(message)
            if report is not None:
                report(message)

        JOBS.add_gpu_claim_hook(release_hook)
        with self.slot.lock:
            logs = self.log_dir(runtime)
            worker = self.slot.running()
            if worker is None:
                setup_log = logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log"
                python = self.prepare(runtime, setup_log, report=report)
                self.ensure_weights(runtime, python, setup_log, hf_token=hf_token, report=report)
                self.slot.stop()
                if force_offload:
                    free_gpu()
                self.make_room(free_gpu)
                worker_progress(f"Starting {self.spec.label} worker…")
                self.slot.worker = self.worker_cls(
                    python,
                    self.models_dir(runtime),
                    logs / f"worker_{time.strftime('%Y%m%d-%H%M%S')}.log",
                )
                worker = self.slot.worker
            elif force_offload:
                free_gpu()
            reply = self.slot.request(worker, payload, runtime.generation_timeout, report=worker_progress)
        gpu_runtime.persist_caches()
        return reply


__all__ = ["RequestFailed", "SingleBundleWorker", "SingleBundleWorkerSpec"]
