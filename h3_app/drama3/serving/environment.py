"""Isolated SGLang-Omni environment for Drama 3; ready only after validation.

SGLang-Omni needs Torch 2.14.1, which conflicts with ComfyUI's stack.
Modal bakes its uv environment into the image; Linux installs prepare it on first use.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from h3_requirements import (
    DRAMA3_SGLANG_READY_MARKER as READY_MARKER,
    drama3_sglang_fingerprint,
    drama3_sglang_install_commands,
)

from h3_app.errors import H3Error
from h3_app.workers.env import SCRUBBED_ENV, compiler_env, cuda_toolkit_env, ensure_venv, uv_command, venv_ready
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

__all__ = ["compiler_env", "install_env", "is_ready", "prepare", "uv_command"]


def fingerprint() -> str:
    return drama3_sglang_fingerprint()


def default_venv(script_dir: Path) -> Path:
    configured = (
        os.getenv("H3_SGLANG_OMNI_VENV", "").strip()
        or os.getenv("H3_DRAMA3_SGLANG_VENV", "").strip()
    )
    return Path(configured) if configured else Path(script_dir) / "h3" / "sglang-omni-venv"


def python_path(venv: Path) -> Path:
    return Path(venv) / "bin" / "python"


def executable(venv: Path, name: str) -> Path:
    return Path(venv) / "bin" / name


def is_ready(venv: Path) -> bool:
    return venv_ready(python_path(venv), Path(venv) / READY_MARKER, fingerprint())


def install_commands(venv: Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """The install steps, shared with the Modal image build."""
    return drama3_sglang_install_commands(venv, uv)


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


def prepare_server_venv(venv: Path, *, name: str, fingerprint: str, ready_marker: str,
                        commands, run, log, force: bool = False) -> Path:
    """Run Linux server installs with the host compiler and CUDA toolkit."""
    def run_steps(steps):
        env = install_env(venv)
        for command in steps:
            if run is None:
                subprocess.run(command, check=True, env=env)
            else:
                run(command, env=env)

    return ensure_venv(venv, python=python_path(venv), name=name, fingerprint=fingerprint,
                       ready_marker=ready_marker, install_commands=commands, run_steps=run_steps,
                       force=force, report=log)


def prepare(venv: Path, *, force: bool = False, run=None, log=print) -> Path:
    """Create or reuse an environment; publish readiness only after the smoke test."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    venv = Path(venv)
    label = "SGLang-Omni"
    if os.name != "posix":
        raise H3Error(f"Drama 3 runs on {label}, which requires Linux.")
    return prepare_server_venv(venv, name=label, fingerprint=fingerprint(), ready_marker=READY_MARKER,
                               commands=install_commands, run=run, log=log, force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(prepare(args.venv, force=args.force))


if __name__ == "__main__":
    main()
