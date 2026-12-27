"""Shared Linux server virtualenv helpers (used by isolated CUDA server workers such as Nemotron)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from h3_app.workers.env import SCRUBBED_ENV, compiler_env, cuda_toolkit_env, ensure_venv, uv_command

__all__ = ["compiler_env", "executable", "install_env", "prepare_server_venv", "python_path", "uv_command"]


def python_path(venv: Path) -> Path:
    return Path(venv) / "bin" / "python"


def executable(venv: Path, name: str) -> Path:
    return Path(venv) / "bin" / name


def install_env(venv: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in SCRUBBED_ENV}
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        PATH=str(Path(venv) / "bin") + os.pathsep + os.environ.get("PATH", ""),
    )
    env.update(compiler_env(env))
    env.update(cuda_toolkit_env(env, venv=Path(venv)))
    return env


def prepare_server_venv(
    venv: Path,
    *,
    name: str,
    fingerprint: str,
    ready_marker: str,
    commands,
    run,
    log,
    force: bool = False,
) -> Path:
    """Run Linux server installs with the host compiler and CUDA toolkit."""

    def run_steps(steps):
        env = install_env(venv)
        for command in steps:
            if run is None:
                subprocess.run(command, check=True, env=env)
            else:
                run(command, env=env)

    return ensure_venv(
        venv,
        python=python_path(venv),
        name=name,
        fingerprint=fingerprint,
        ready_marker=ready_marker,
        install_commands=commands,
        run_steps=run_steps,
        force=force,
        report=log,
    )
