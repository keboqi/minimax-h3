"""Select Python 3.12 before installing the standalone GPU runtime."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

UV_INSTALLER_URL = "https://astral.sh/uv/install.sh"
UV_INSTALLER_USER_AGENT = "MiniMax-H3-Setup"
DOTENV_EXCLUDED_KEYS = frozenset({"TAILSCALE_PERSISTENT"})
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _strip_dotenv_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:
            tail = value[end + 1 :].strip()
            if not tail or tail.startswith("#"):
                return value[1:end].strip()
    for sep in (" #", "\t#"):
        if sep in value:
            value = value.split(sep, 1)[0].rstrip()
    return value


def load_standalone_dotenv(
    repo_root: Path,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, str]:
    """Return .env entries to export for standalone launches, excluding Modal-only keys."""
    source = os.environ if env is None else env
    if dotenv_path is not None:
        path = Path(dotenv_path)
    else:
        configured = str(source.get("H3_DOTENV_PATH") or "").strip()
        path = Path(configured).expanduser() if configured else Path(repo_root) / ".env"
    try:
        if not path.is_file():
            return {}
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return {}

    entries: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            continue
        normalized = key.upper()
        if normalized in DOTENV_EXCLUDED_KEYS:
            continue
        if str(source.get(normalized) or source.get(key) or "").strip():
            continue
        cleaned = _strip_dotenv_quotes(value)
        if not cleaned:
            continue
        entries[normalized] = cleaned
    return entries


def apply_standalone_dotenv(
    repo_root: Path,
    *,
    env: dict[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, str]:
    """Load repo .env entries into ``env`` (default ``os.environ``) for standalone launches."""
    target = os.environ if env is None else env
    entries = load_standalone_dotenv(repo_root, env=target, dotenv_path=dotenv_path)
    target.update(entries)
    return entries


def python_version(executable: Path) -> str | None:
    try:
        result = subprocess.run(
            [str(executable), "-I", "-c", "import sys; print('%s.%s' % sys.version_info[:2])"],
            check=True, capture_output=True, text=True, timeout=15,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run(*args: str | Path, env: dict[str, str] | None = None) -> None:
    # stdout contains only the selected interpreter for the Bash launcher.
    subprocess.run([str(arg) for arg in args], check=True, stdout=sys.stderr, env=env)


def externally_managed_python() -> bool:
    return (
        sys.prefix == sys.base_prefix
        and (Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED").is_file()
    )


def ensure_uv(install_dir: Path) -> str:
    uv = shutil.which("uv")
    if uv:
        return uv

    bootstrap = install_dir / ".bootstrap"
    cached_uv = bootstrap / "uv" / ("uv.exe" if os.name == "nt" else "uv")
    if not cached_uv.is_file():
        bootstrap.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            run(sys.executable, "-m", "pip", "install", "--upgrade", "--target", bootstrap, "uv>=0.8")
        else:
            print("[h3-run] Installing uv into the local bootstrap cache", file=sys.stderr)
            with TemporaryDirectory(dir=bootstrap) as directory:
                installer = Path(directory) / "install.sh"
                # releases.astral.sh rejects urllib's default Python-urllib User-Agent with 403.
                request = Request(
                    UV_INSTALLER_URL,
                    headers={"User-Agent": UV_INSTALLER_USER_AGENT},
                )
                with urlopen(request, timeout=60) as response:
                    with installer.open("wb") as output:
                        shutil.copyfileobj(response, output)
                run("sh", installer, env={**os.environ, "UV_UNMANAGED_INSTALL": str(cached_uv.parent)})
    if not cached_uv.is_file():
        raise RuntimeError("uv bootstrap did not produce an executable; install uv and rerun.")
    return str(cached_uv)


def ensure_python312(install_dir: Path) -> Path:
    if sys.version_info[:2] == (3, 12) and not externally_managed_python():
        return Path(sys.executable)

    environment = install_dir / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")
    if environment.exists():
        if python_version(python) != "3.12":
            raise RuntimeError(
                f"Existing environment {environment} is not a working Python 3.12 "
                "environment. Move it aside before rerunning; it has been preserved."
            )
        print(f"[h3-run] Reusing Python 3.12 environment at {environment}", file=sys.stderr)
        return python

    install_dir.mkdir(parents=True, exist_ok=True)
    uv = ensure_uv(install_dir)
    print(
        f"[h3-run] Creating a local Python 3.12 environment at {environment}",
        file=sys.stderr,
    )
    run(uv, "venv", "--python", "3.12", "--seed", environment)
    if python_version(python) != "3.12":
        raise RuntimeError(f"Failed to provision a working Python 3.12 interpreter at {python}.")
    return python


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install-dir")
    mode.add_argument("--print-dotenv-env")
    args = parser.parse_args()
    if args.print_dotenv_env:
        entries = load_standalone_dotenv(Path(args.print_dotenv_env).expanduser().resolve())
        for key, value in entries.items():
            sys.stdout.buffer.write(key.encode("utf-8") + b"\0" + value.encode("utf-8") + b"\0")
        return
    try:
        python = ensure_python312(Path(args.install_dir).expanduser().resolve())
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"[h3-run error] {error}\n")
    print(python)


if __name__ == "__main__":
    main()
