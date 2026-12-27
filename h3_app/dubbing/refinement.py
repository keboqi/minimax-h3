"""Optional Desert Ant Align refinement; retain acoustic inputs for real-case comparisons."""

from __future__ import annotations

import atexit
import json
import math
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time

from h3_app.errors import H3Error
from h3_app.processes import run_media_process

from .tools_worker import aligned_line_bounds

SDK_VERSION = "4.2.1"
REVISION = f"desert-ant-align-{SDK_VERSION}-v1"
LANGUAGES = {"english": "en", "chinese": "zh", "japanese": "ja", "korean": "ko", "french": "fr",
             "german": "de", "spanish": "es", "portuguese": "pt", "italian": "it"}
RATE = 16000
MAX_SHIFT = 1.2


def language_code(language: str) -> str:
    value = str(language or "").strip().lower()
    code = LANGUAGES.get(value, value.split("-")[0])
    return code if code in LANGUAGES.values() else ""


def check_runtime() -> tuple[str, str]:
    """The published Node native SDK has Linux and Apple-silicon builds, but no Windows build."""
    machine = platform.machine().lower()
    if not ((platform.system() == "Linux" and machine in {"x86_64", "aarch64", "arm64"})
            or (platform.system() == "Darwin" and machine == "arm64")):
        raise H3Error("Align's Node runtime requires Linux x64/arm64 or Apple silicon; use Linux/WSL here.")
    node, npm = shutil.which("node"), shutil.which("npm")
    if not node or not npm:
        raise H3Error("Install Node.js 22 or newer with npm to enable Align timestamp refinement.")
    return node, npm


def _run(command, *, timeout):
    try:
        result = run_media_process(command, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise H3Error(f"Align could not run: {exc}") from exc
    if result.returncode:
        raise H3Error(f"Align failed: {result.stderr[-1500:].strip()}")
    return result


_WORKER_LOCK = threading.Lock()
_RESIDENT_WORKER: "_ResidentAlignWorker | None" = None


class _ResidentAlignWorker:
    """Keeps `node refine_timestamps.mjs --serve` warm so `Align.load()` runs once per session."""

    def __init__(self, node: str, module_path: Path, cache_dir: Path) -> None:
        self.key = (node, str(module_path.resolve()), str(cache_dir.resolve()))
        self.proc = subprocess.Popen(
            [node, str(Path(__file__).with_name("refine_timestamps.mjs")), "--serve", str(module_path), str(cache_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: list[str] = []
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_tail.append(line.rstrip())
            if len(self._stderr_tail) > 40:
                del self._stderr_tail[:-40]

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _read_json(self, timeout: float) -> dict:
        deadline = time.monotonic() + max(5.0, float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise H3Error("Align timed out while refining timestamps.")
            try:
                line = self._lines.get(timeout=min(0.5, remaining))
            except queue.Empty:
                continue
            if line is None:
                detail = "\n".join(self._stderr_tail[-12:]).strip()
                raise H3Error(f"Align worker exited unexpectedly: {detail or 'no output'}")
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    return data
            except ValueError as exc:
                raise H3Error(f"Align returned an unreadable result: {exc}") from exc

    def wait_ready(self, timeout: float = 120.0) -> None:
        msg = self._read_json(timeout)
        if not msg.get("ready"):
            raise H3Error(f"Align worker failed to initialize: {msg}")

    def request(self, payload: dict, timeout: float) -> list[dict]:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise H3Error(f"Align worker write failed: {exc}") from exc
        reply = self._read_json(timeout)
        if not reply.get("ok"):
            raise H3Error(f"Align failed: {reply.get('error') or 'unknown error'}")
        results = reply.get("results")
        if not isinstance(results, list):
            raise H3Error("Align returned an unreadable result.")
        return results

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
                except Exception:
                    pass


def stop() -> None:
    """Stop the resident Desert Ant Align Node worker if running."""
    global _RESIDENT_WORKER
    with _WORKER_LOCK:
        worker = _RESIDENT_WORKER
        _RESIDENT_WORKER = None
    if worker is not None:
        worker.close()


atexit.register(stop)


def refine(audio: Path, groups: list[dict], root: Path, *, timeout: float, report=lambda _message: None) -> list[dict]:
    """Use a resident Node worker (`Align.load()` once) processing independent groups in parallel."""
    global _RESIDENT_WORKER
    node, npm = check_runtime()
    version = _run([node, "--version"], timeout=15).stdout.strip().lstrip("v")
    if int(version.split(".")[0]) < 22:
        raise H3Error("Align requires Node.js 22 or newer.")
    runtime = root / "align-runtime"
    package = runtime / "node_modules" / "@desert-ant-labs" / "align" / "package.json"
    ready = False
    try:
        ready = json.loads(package.read_text(encoding="utf-8"))["version"] == SDK_VERSION
    except (OSError, ValueError, KeyError):
        pass
    if not ready:
        from h3_app.workers.env import setup_lock

        with setup_lock(runtime.parent / f".{runtime.name}.lock"):
            try:
                ready = json.loads(package.read_text(encoding="utf-8"))["version"] == SDK_VERSION
            except (OSError, ValueError, KeyError):
                ready = False
            if not ready:
                report("Installing the optional Align runtime (first use only)")
                runtime.mkdir(parents=True, exist_ok=True)
                _run([npm, "install", "--prefix", str(runtime), "--no-audit", "--no-fund", "--save-exact",
                      f"@desert-ant-labs/align@{SDK_VERSION}", f"@desert-ant-labs/core@{SDK_VERSION}"], timeout=600)
    report("Refining acoustic word timestamps with Align")
    module_path = package.with_name("node.js")
    cache_dir = root / "align-models"
    with tempfile.TemporaryDirectory(prefix="align-", dir=root) as directory:
        folder = Path(directory)
        pcm = folder / "audio.f32"
        _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(audio),
              "-ar", str(RATE), "-ac", "1", "-f", "f32le", str(pcm)], timeout=timeout)
        key = (node, str(module_path.resolve()), str(cache_dir.resolve()))
        with _WORKER_LOCK:
            if _RESIDENT_WORKER is None or not _RESIDENT_WORKER.alive() or _RESIDENT_WORKER.key != key:
                if _RESIDENT_WORKER is not None:
                    _RESIDENT_WORKER.close()
                worker = _ResidentAlignWorker(node, module_path, cache_dir)
                try:
                    worker.wait_ready(timeout=min(120.0, float(timeout)))
                except BaseException:
                    worker.close()
                    raise
                _RESIDENT_WORKER = worker
            try:
                results = _RESIDENT_WORKER.request({"audio": str(pcm), "groups": groups}, timeout=timeout)
            except BaseException:
                if _RESIDENT_WORKER is not None and not _RESIDENT_WORKER.alive():
                    _RESIDENT_WORKER.close()
                    _RESIDENT_WORKER = None
                raise
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
        return results


def apply_group(group: dict, result: dict, duration: float) -> tuple[list[dict], dict]:
    """Accept only matching, finite acoustic word times and map them back to the unchanged line text."""
    originals = group.get("words") or []
    if not isinstance(result, dict):
        raise ValueError("Align returned an invalid word-timing result")
    words = result.get("words") or []
    if result.get("error"):
        raise ValueError(result["error"])
    if not isinstance(words, list) or not originals or len(words) != len(originals):
        raise ValueError("Align returned a different word count or no acoustic word timing")
    for before, after in zip(originals, words):
        if not isinstance(after, dict):
            raise ValueError("Align returned an invalid word")
        if before["text"] != after.get("text"):
            raise ValueError("Align changed the transcript")
        for field in ("start", "end"):
            value = float(after[field])
            if not math.isfinite(value) or value < 0 or value > duration:
                raise ValueError("Align returned a timestamp outside the recording")
            if abs(value - float(before[field])) > MAX_SHIFT:
                raise ValueError("Align moved a word beyond its search window")
    bounds = aligned_line_bounds([line["text"] for line in group["lines"]], words)
    lines = [{**line, "start": round(start, 3), "end": round(end, 3)}
             for line, (start, end) in zip(group["lines"], bounds)]
    if any(line["end"] <= line["start"] for line in lines):
        raise ValueError("Align collapsed a line's duration")
    changed = any(abs(float(after[field]) - float(before[field])) >= 0.0005
                  for before, after in zip(originals, words) for field in ("start", "end"))
    return lines, {"original_words": originals, "words": words, "status": "refined" if changed else "unchanged"}
