"""Provision isolated uv environments and run setup steps in them.

Tools whose pins conflict with ComfyUI's stack (SGLang-Omni, qwen-tts, the
dubbing tools) each get their own venv. A venv is ready only once its marker
holds the current fingerprint, written after every install step succeeded.
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

# Inherited interpreter settings would leak ComfyUI's packages into the venv.
SCRUBBED_ENV = ("PYTHONPATH", "PYTHONHOME", "PIP_CONSTRAINT", "UV_CONSTRAINT", "VIRTUAL_ENV")


def uv_command() -> list[str] | None:
    """The uv executable, or uv run as a module of this interpreter (Colab, setup_h3.py)."""
    found = shutil.which("uv")
    if found:
        return [found]
    return [sys.executable, "-m", "uv"] if importlib.util.find_spec("uv") else None


def compiler_env(env=None) -> dict[str, str]:
    """``CC``/``CXX`` for uv installs that compile C extensions (cdifflib, diffq).

    Standalone Python builds name clang as their C compiler; fall back to gcc when
    clang is absent and no compiler was chosen.
    """
    env = os.environ if env is None else env
    if "CC" not in env and not shutil.which("clang") and shutil.which("gcc"):
        return {"CC": "gcc", "CXX": "g++"}
    return {}


def _path_in_venv(candidate: Path, venv: Path | None) -> bool:
    if venv is None:
        return False
    roots = {venv}
    try:
        roots.add(venv.resolve())
    except OSError:
        pass
    probes = {candidate}
    try:
        probes.add(candidate.resolve())
    except OSError:
        pass
    for probe in probes:
        for root in roots:
            if probe == root or root in probe.parents:
                return True
    return False


def _has_cuda_headers(root: Path) -> bool:
    if (root / "include" / "cuda_runtime.h").is_file():
        return True
    targets = root / "targets"
    if targets.is_dir():
        try:
            return any((target / "include" / "cuda_runtime.h").is_file()
                       for target in targets.iterdir() if target.is_dir())
        except OSError:
            return False
    return False


def _is_complete_cuda_toolkit(root: Path) -> bool:
    nvcc = root / "bin" / "nvcc"
    return nvcc.is_file() and os.access(nvcc, os.X_OK) and _has_cuda_headers(root)


def _cuda_version_key(path: Path) -> tuple[int, ...]:
    suffix = path.name[len("cuda-"):] if path.name.startswith("cuda-") else ""
    parts: list[int] = []
    for token in suffix.split("."):
        if token.isdigit():
            parts.append(int(token))
        else:
            break
    return tuple(parts)


def _default_posix_cuda_roots() -> tuple[Path, ...]:
    roots: list[Path] = [Path("/usr/local/cuda")]
    usr_local = Path("/usr/local")
    try:
        if usr_local.is_dir():
            versioned = [p for p in usr_local.glob("cuda-*") if p.is_dir()]
            versioned.sort(key=_cuda_version_key, reverse=True)
            roots.extend(versioned)
    except OSError:
        pass
    roots.extend((Path("/opt/cuda"), Path("/usr/lib/cuda"), Path("/usr")))
    return tuple(roots)


def _discover_cuda_toolkit(
    env: dict[str, str],
    *,
    venv: Path | None = None,
    search_roots: tuple[Path, ...] | None = None,
) -> Path | None:
    """Find a complete host CUDA toolkit (``bin/nvcc`` + ``cuda_runtime.h``), adapting to the server's native env."""
    # 1. Respect an already-configured CUDA_HOME / CUDA_PATH when it is complete and not a headerless venv.
    for key in ("CUDA_HOME", "CUDA_PATH"):
        raw = str(env.get(key) or "").strip()
        if raw:
            cand = Path(raw)
            if not _path_in_venv(cand, venv) and _is_complete_cuda_toolkit(cand):
                return cand

    # 2. Discover from the server's native PATH (skipping the isolated venv's own bin/nvcc stub).
    for entry in str(env.get("PATH") or "").split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        bin_dir = Path(entry)
        if _path_in_venv(bin_dir, venv):
            continue
        nvcc = bin_dir / "nvcc"
        if not (nvcc.is_file() and os.access(nvcc, os.X_OK)):
            continue
        candidates = [bin_dir.parent]
        try:
            resolved_root = nvcc.resolve().parent.parent
            if resolved_root not in candidates:
                candidates.append(resolved_root)
        except OSError:
            pass
        for cand in candidates:
            if not _path_in_venv(cand, venv) and _is_complete_cuda_toolkit(cand):
                return cand

    # 3. Probe standard system CUDA locations when native PATH omitted CUDA (e.g. systemd / non-login shell).
    roots = _default_posix_cuda_roots() if search_roots is None else search_roots
    seen: set[Path] = set()
    for cand in roots:
        if cand in seen or _path_in_venv(cand, venv):
            continue
        seen.add(cand)
        if _is_complete_cuda_toolkit(cand):
            return cand
    return None


def _venv_cuda_wheel_includes(venv: Path) -> list[str]:
    """Return include dirs containing ``cuda_runtime.h`` from pip NVIDIA wheels inside ``venv``."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in (
        "lib/python*/site-packages/nvidia/*/include/cuda_runtime.h",
        "lib/python*/site-packages/nvidia/*/targets/*/include/cuda_runtime.h",
    ):
        try:
            matches = sorted(venv.glob(pattern))
        except OSError:
            continue
        for header in matches:
            inc = str(header.parent)
            if inc not in seen:
                seen.add(inc)
                found.append(inc)
    return found


def cuda_toolkit_env(
    env: dict[str, str] | None = None,
    *,
    venv: Path | None = None,
    search_roots: tuple[Path, ...] | None = None,
) -> dict[str, str]:
    """Resolve ``CUDA_HOME`` / ``PATH`` so FlashInfer & PyTorch JIT use the server's native CUDA toolkit.

    Isolated venvs often pull in pip's ``nvidia-cuda-nvcc`` binary into ``venv/bin/nvcc`` without
    installing ``cuda_runtime.h`` under ``venv/include``. When ``venv/bin`` is prepended to ``PATH``
    and ``CUDA_HOME`` is unset, FlashInfer resolves ``nvcc`` to ``venv/bin/nvcc`` and fails with
    ``fatal error: cuda_runtime.h: No such file or directory``.

    Adapts to each host's native setup:
    1. Preserves valid ``CUDA_HOME`` / ``CUDA_PATH``.
    2. Otherwise picks the toolkit for the host's native ``PATH`` ``nvcc`` (ignoring ``venv/bin``).
    3. Otherwise probes standard system CUDA installs (``/usr/local/cuda``, newest ``cuda-*``, etc.).
    4. On driver-only hosts with no system toolkit, exposes pip wheel CUDA headers via ``CPATH``.
    """
    if os.name != "posix" and search_roots is None:
        return {}
    base = dict(os.environ if env is None else env)
    venv_path = Path(venv) if venv is not None else None
    toolkit = _discover_cuda_toolkit(base, venv=venv_path, search_roots=search_roots)

    if toolkit is not None:
        updates: dict[str, str] = {}
        toolkit_str = str(toolkit)
        if base.get("CUDA_HOME") != toolkit_str:
            updates["CUDA_HOME"] = toolkit_str
        raw_cuda_path = str(base.get("CUDA_PATH") or "").strip()
        if raw_cuda_path and (
            _path_in_venv(Path(raw_cuda_path), venv_path) or not _is_complete_cuda_toolkit(Path(raw_cuda_path))
        ):
            updates["CUDA_PATH"] = toolkit_str

        toolkit_bin = toolkit / "bin"
        toolkit_bin_str = str(toolkit_bin)
        entries = [p for p in str(base.get("PATH") or "").split(os.pathsep) if p]
        venv_shadows_nvcc = venv_path is not None and (venv_path / "bin" / "nvcc").is_file()
        dedicated_cuda_bin = not any(
            (toolkit_bin / name).exists() for name in ("python", "python3", "pip", "ninja")
        )
        if venv_shadows_nvcc and dedicated_cuda_bin:
            # Keep the real CUDA bin ahead of venv/bin so bare `nvcc` never hits the headerless wheel stub,
            # while never shadowing venv's python/pip/ninja.
            deduped = [toolkit_bin_str] + [p for p in entries if p != toolkit_bin_str]
            new_path = os.pathsep.join(deduped)
            if new_path != base.get("PATH"):
                updates["PATH"] = new_path
        else:
            already_present = toolkit_bin_str in entries
            if not already_present:
                try:
                    resolved_bin = toolkit_bin.resolve()
                    already_present = any(Path(p).resolve() == resolved_bin for p in entries)
                except OSError:
                    already_present = False
            if not already_present:
                updates["PATH"] = os.pathsep.join(entries + [toolkit_bin_str])
        return updates

    # Driver-only server fallback: no system CUDA toolkit found, but venv has pip nvcc + wheel headers.
    if venv_path is not None and (venv_path / "bin" / "nvcc").is_file():
        wheel_includes = _venv_cuda_wheel_includes(venv_path)
        if wheel_includes:
            existing = [p for p in str(base.get("CPATH") or "").split(os.pathsep) if p]
            merged = existing + [inc for inc in wheel_includes if inc not in existing]
            new_cpath = os.pathsep.join(merged)
            if new_cpath != base.get("CPATH"):
                return {"CPATH": new_cpath}
    return {}


def _try_lock(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno != errno.EACCES:
                raise
            return False
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


@contextlib.contextmanager
def setup_lock(path: Path, *, on_wait: Callable[[], None] | None = None):
    """Each caller opens a separate handle. Closing it releases the OS lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)  # Windows locks the byte at the current position, even past EOF.
        while not _try_lock(stream.fileno()):
            check_cancelled()
            if on_wait is not None:
                on_wait()
                on_wait = None
            time.sleep(0.1)
        check_cancelled()
        yield


def python_path(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def worker_env() -> dict[str, str]:
    """This process's environment without the interpreter settings that would leak into a venv."""
    env = {key: value for key, value in os.environ.items() if key not in SCRUBBED_ENV}
    if not str(env.get("HF_TOKEN") or "").strip():
        env.pop("HF_TOKEN", None)
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    return env


def _error_summary(log: Path, offset: int) -> str:
    """Return the last non-empty diagnostic line written to ``log`` after ``offset``."""
    try:
        with log.open("rb") as handle:
            end = handle.seek(0, os.SEEK_END)
            handle.seek(max(offset, end - 65536))
            data = handle.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace").replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    summary = lines[-1]
    return summary[-300:] if len(summary) > 300 else summary


def popen_flags() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def reap(process: subprocess.Popen) -> None:
    if process.poll() is None:
        if os.name == "nt":
            # The venv launcher has a child interpreter which can still hold CUDA and open files.
            try:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], timeout=10,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **popen_flags())
            except (OSError, subprocess.TimeoutExpired):
                pass
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_process(command: list[str], log: Path, *, timeout: float, env: dict[str, str] | None = None,
                label: str, report: Callable[[str], None] | None = None) -> None:
    """Drain output to disk; cancellation/timeout always reaps the process.

    ``env`` adds variables (such as a Hugging Face token) on top of :func:`worker_env`;
    ``label`` names the step in failure messages.
    """
    check_cancelled()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as stream:
        reader = log.open("rb") if report is not None else None
        if reader is not None:
            reader.seek(0, os.SEEK_END)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        last_report = 0.0
        latest, dirty = "", False

        def progress(final=False):
            nonlocal last_report, latest, dirty
            if reader is None:
                return
            while block := reader.read(16384):
                output = decoder.decode(block)
                try:
                    print(output, end="", flush=True)
                except UnicodeEncodeError:
                    # Keep the Unicode progress for the UI even on a legacy Windows console.
                    encoding = sys.stdout.encoding or "ascii"
                    print(output.encode(encoding, errors="replace").decode(encoding), end="", flush=True)
                lines = [line.strip() for line in output.replace("\r", "\n").splitlines() if line.strip()]
                if lines:
                    latest = lines[-1].strip()
                    dirty = bool(latest)
            now = time.monotonic()
            if dirty and (final or now - last_report >= 1):
                report(f"{label}: {latest[-300:]}")
                last_report = now
                dirty = False

        if report is not None:
            print(f"[{label}] Output log: {log}", flush=True)
        stream.flush()
        start_offset = stream.tell()
        process = None
        try:
            process = subprocess.Popen(command, env={**worker_env(), **(env or {})}, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, **popen_flags())
            deadline = time.monotonic() + timeout
            while process.poll() is None:
                check_cancelled()
                progress()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise H3Error(f"{label} timed out. See {log}.")
                try:
                    process.wait(timeout=min(remaining, 0.25))
                except subprocess.TimeoutExpired:
                    pass
            progress(final=True)
            check_cancelled()
            if process.returncode:
                stream.flush()
                detail = _error_summary(log, start_offset).rstrip(".")
                suffix = f": {detail}" if detail else ""
                raise H3Error(f"{label} failed (exit {process.returncode}){suffix}. See {log}.")
        finally:
            if process is not None:
                reap(process)
            if reader is not None:
                reader.close()


def venv_ready(python: Path, marker: Path, fingerprint: str) -> bool:
    """Read the existing plain-text marker, including those baked into images."""
    try:
        return python.is_file() and marker.read_text(encoding="utf-8").strip() == fingerprint
    except (OSError, UnicodeError):
        return False


def _publish_ready(marker: Path, fingerprint: str) -> None:
    stream = tempfile.NamedTemporaryFile(dir=marker.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(fingerprint.encode("utf-8"))
        temp.replace(marker)
    finally:
        temp.unlink(missing_ok=True)


def ensure_venv(venv: Path, *, python: Path, name: str, fingerprint: str, ready_marker: str,
                install_commands: Callable[[Path, list[str]], list[list[str]]],
                run_steps: Callable[[list[list[str]]], None], force: bool = False,
                report: Callable[[str], None] | None = None) -> Path:
    """Share setup across workers and Linux servers, retaining each backend's runner."""
    marker = venv / ready_marker

    def reuse() -> bool:
        if force or not venv_ready(python, marker, fingerprint):
            return False
        if report is not None:
            report(f"Using the prepared {name} environment")
        return True

    check_cancelled()
    if reuse():
        return python

    def waiting():
        if report is not None:
            report(f"Waiting for another process to finish preparing {name} at {venv}")

    with setup_lock(venv.parent / f".{venv.name}.lock", on_wait=waiting):
        if reuse():
            return python
        uv = uv_command()
        if not uv:
            raise H3Error(f"Install uv (`pip install uv`) to prepare the isolated {name} runtime.")
        commands = install_commands(venv, uv)
        # Only skip a normal creation step. Nemotron explicitly requests --clear.
        if (commands and commands[0][:len(uv) + 1] == [*uv, "venv"]
                and "--clear" not in commands[0] and python.is_file()):
            commands = commands[1:]
        if not commands:
            raise H3Error(f"No setup steps configured for {name} at {venv}.")
        if report is not None:
            action = "Updating" if python.is_file() else "Creating"
            report(f"{action} the {name} environment at {venv}")
        marker.unlink(missing_ok=True)
        run_steps(commands)
        check_cancelled()
        if not python.is_file():
            raise H3Error(f"{name} setup finished without creating {python}. Check the environment path.")
        _publish_ready(marker, fingerprint)
    if report is not None:
        report(f"{name} environment ready at {venv}")
    return python


def prepare_venv(venv: Path, log: Path, *, name: str, label: str, fingerprint: str, ready_marker: str,
                 install_commands: Callable[[Path, list[str]], list[list[str]]], timeout: float,
                 env: dict[str, str] | None = None, report: Callable[[str], None] | None = None) -> Path:
    """Prepare a GPU worker with live progress, cancellation and per-step timeouts."""
    if not supports_local_gpu():
        raise H3Error(CPU_ONLY_MESSAGE)

    def run_steps(commands: list[list[str]]) -> None:
        for index, command in enumerate(commands, 1):
            step = ("Installing Python packages" if "install" in command else
                    "Checking installed package imports" if "-c" in command else "Creating Python environment")
            if report is not None:
                message = f"{label}: {step} ({index}/{len(commands)}); log: {log}"
                report(message)
                print(message, flush=True)
            progress_args = {"report": report} if report is not None else {}
            run_process(command, log, timeout=timeout, env=env, label=f"{label} setup", **progress_args)

    return ensure_venv(venv, python=python_path(venv), name=name, fingerprint=fingerprint,
                       ready_marker=ready_marker, install_commands=install_commands,
                       run_steps=run_steps, report=report)
