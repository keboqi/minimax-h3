"""Tela installation, artifact verification and platform readiness."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import site
import subprocess
import sys
import tarfile
import tempfile
from typing import Callable
from urllib.request import Request as UrlRequest, urlopen
import zipfile


from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_requirements import (
    TELA_BUNDLED_ARCHIVE_RELPATH,
    TELA_BUNDLED_ARCHIVE_SHA256,
    TELA_READY_MARKER,
    TELA_REF,
    TELA_REPO,
    TELA_VERSION,
    tela_fingerprint,
    tela_platform_key,
    tela_release_url,
)


def default_tela_dir(script_dir: Path | None = None) -> Path:
    configured = os.getenv("H3_TELA_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    root = (script_dir or Path(__file__).resolve().parents[1]).resolve()
    return root / "h3" / "tela"


def tela_binary_path(
    tela_dir: Path | None = None, *, script_dir: Path | None = None, binary_override: str = ""
) -> Path:
    override = str(binary_override or os.getenv("H3_TELA_BIN", "")).strip()
    if override:
        return Path(override).expanduser().resolve()
    base = Path(tela_dir) if tela_dir is not None else default_tela_dir(script_dir)
    name = "tela.exe" if os.name == "nt" else "tela"
    return base / "bin" / name


def tela_binary_exists(runtime: RuntimeConfig, *, binary_override: str = "") -> bool:
    override = str(binary_override or os.getenv("H3_TELA_BIN", "")).strip()
    if override:
        return Path(override).expanduser().is_file()
    configured_dir = os.getenv("H3_TELA_DIR", "").strip()
    script_dir = getattr(runtime, "script_dir", None)
    if not configured_dir and script_dir is None:
        return False
    binary = tela_binary_path(default_tela_dir(script_dir), binary_override=binary_override)
    return binary.is_file()


def bundled_tela_archive_path(script_dir: Path | None = None) -> Path:
    override = os.getenv("H3_TELA_BUNDLED_ARCHIVE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    root = (script_dir or Path(__file__).resolve().parents[1]).resolve()
    return root / TELA_BUNDLED_ARCHIVE_RELPATH


def bundled_tela_archive_is_available(
    runtime: RuntimeConfig,
    *,
    system_name: str | None = None,
    machine: str | None = None,
) -> bool:
    try:
        if tela_platform_key(system_name, machine) != "linux-x86_64":
            return False
    except RuntimeError:
        return False
    override = os.getenv("H3_TELA_BUNDLED_ARCHIVE", "").strip()
    if override:
        return Path(override).expanduser().is_file()
    script_dir = getattr(runtime, "script_dir", None)
    if script_dir is None:
        return False
    return bundled_tela_archive_path(script_dir).is_file()


def _python_nvidia_lib_dirs() -> list[Path]:
    """Locate CUDA 13 shared-library directories inside the active Python environment (`nvidia/cu13/lib`, etc.)."""
    if os.name != "posix":
        return []
    candidates: list[Path] = []
    seen: set[Path] = set()
    roots: list[Path] = []
    for getter in (site.getsitepackages, lambda: [site.getusersitepackages()]):
        try:
            for entry in getter():
                if entry:
                    roots.append(Path(entry) / "nvidia")
        except Exception:
            pass
    roots.append(
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
    )
    for entry in sys.path:
        if entry:
            roots.append(Path(entry) / "nvidia")
    for nv_root in roots:
        if not nv_root.is_dir():
            continue
        for lib_dir in sorted(nv_root.rglob("lib")):
            if not lib_dir.is_dir():
                continue
            resolved = lib_dir.resolve()
            if resolved not in seen and any(lib_dir.glob("lib*.so*")):
                seen.add(resolved)
                candidates.append(resolved)
    for sys_cuda in (Path("/usr/local/cuda-13.0/lib64"), Path("/usr/local/cuda/lib64")):
        if sys_cuda.is_dir() and any(sys_cuda.glob("libcudart.so.13*")):
            resolved = sys_cuda.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(resolved)
    return candidates


def _link_cuda13_runtime_libs(tela_dir: Path) -> None:
    """Symlink `libcudart.so.13` and `libcublasLt.so.13` into `<tela_dir>/lib` for `$ORIGIN/../lib` RPATH lookup."""
    if os.name != "posix":
        return
    lib_dir = Path(tela_dir) / "lib"
    if not lib_dir.is_dir():
        return
    wanted_prefixes = ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13", "libnvJitLink.so.13")
    # Clean up any stale broken symlinks from relocated virtualenvs before re-linking.
    for existing in list(lib_dir.iterdir()):
        if existing.is_symlink() and not existing.exists():
            existing.unlink(missing_ok=True)
    for src_dir in _python_nvidia_lib_dirs():
        for candidate in sorted(src_dir.iterdir()):
            if not candidate.name.startswith(wanted_prefixes):
                continue
            dest = lib_dir / candidate.name
            if dest.exists() or dest.is_symlink():
                continue
            try:
                dest.symlink_to(candidate.resolve())
            except OSError:
                pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tela_install_is_ready(tela_dir: Path, *, binary_override: str = "") -> bool:
    override = str(binary_override or os.getenv("H3_TELA_BIN", "")).strip()
    if override:
        return Path(override).expanduser().is_file()
    binary = tela_binary_path(tela_dir)
    if not binary.is_file():
        return False
    marker = Path(tela_dir) / TELA_READY_MARKER
    if not marker.is_file():
        # Accept an externally built/installed binary under <tela_dir>/bin/tela.
        _link_cuda13_runtime_libs(tela_dir)
        return True
    try:
        recorded = marker.read_text(encoding="utf-8").strip()
        expected_sha = os.getenv("H3_TELA_BUNDLED_SHA256", TELA_BUNDLED_ARCHIVE_SHA256).strip().lower()
        valid = {
            tela_fingerprint("linux-x86_64", mode="bundled", archive_sha256=expected_sha),
            tela_fingerprint(mode="source"),
            tela_fingerprint(mode="prebuilt"),
        }
        if recorded in valid:
            _link_cuda13_runtime_libs(tela_dir)
            return True
        return False
    except (OSError, RuntimeError):
        return binary.is_file()


def apply_tela_serve_ref_grant_patch(source_root: Path) -> bool:
    """Patch legacy `serve/http.cpp` if upstream lacks `DecodedRefs::reserve_and_back` (pre-v0.6.2)."""
    serve_cuda_cpp = Path(source_root) / "native" / "apps" / "tela" / "serve_cuda.cpp"
    if serve_cuda_cpp.is_file() and "reserve_and_back(" in serve_cuda_cpp.read_text(encoding="utf-8"):
        return False
    http_cpp = Path(source_root) / "native" / "apps" / "tela" / "serve" / "http.cpp"
    text = http_cpp.read_text(encoding="utf-8")
    patched_marker = "LoadedRefs loaded = load_render_refs(eager_refs, job.frames, ref_fps);"
    if patched_marker in text:
        return False
    target = (
        "  if (est_ref_bytes > 0) {\n"
        "    try {\n"
        "      ref_grant = cuda::reserve_host_ram(est_ref_bytes);\n"
        "    } catch (const admission::Exhausted& ex) {\n"
        '      throw BadRequest(std::string("host RAM budget exceeded while loading request refs: ") + ex.what(), "refs");\n'
        "    }\n"
        "    ref_grant.back([&] { media = load_render_refs(eager_refs, job.frames, ref_fps); });\n"
        "  }"
    )
    replacement = (
        "  if (est_ref_bytes > 0) {\n"
        "    admission::Ledger::Grant pending;\n"
        "    try {\n"
        "      pending = cuda::reserve_host_ram(est_ref_bytes);\n"
        "    } catch (const admission::Exhausted& ex) {\n"
        '      throw BadRequest(std::string("host RAM budget exceeded while loading request refs: ") + ex.what(), "refs");\n'
        "    }\n"
        "    LoadedRefs loaded = load_render_refs(eager_refs, job.frames, ref_fps);\n"
        "    pending.back([&] { media = std::move(loaded); });\n"
        "    ref_grant = std::move(pending);\n"
        "  }"
    )
    if target not in text:
        raise RuntimeError(f"Expected ref_grant.back block not found in {http_cpp}")
    http_cpp.write_text(text.replace(target, replacement, 1), encoding="utf-8")
    return True


def _cmake_supports_tela() -> tuple[str, str] | None:
    """Return `(cmake_path, nvcc_path)` when local toolchain can build Tela `sm_120` from source."""
    cmake = shutil.which("cmake")
    if not cmake:
        return None
    nvcc = shutil.which("nvcc")
    if not nvcc and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc = "/usr/local/cuda/bin/nvcc"
    if not nvcc:
        return None
    try:
        out = subprocess.check_output([cmake, "--version"], text=True, timeout=10)
        first = out.splitlines()[0]
        match = re.search(r"(\d+)\.(\d+)", first)
        if not match:
            return None
        major, minor = int(match.group(1)), int(match.group(2))
        if (major, minor) < (3, 28):
            return None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return cmake, nvcc


def _extract_release_archive(archive_path: Path, dest_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="h3-tela-extract-") as tmp_str:
        tmp = Path(tmp_str)
        if archive_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(tmp)
        else:
            with tarfile.open(archive_path, "r:*") as tf:
                try:
                    tf.extractall(tmp, filter="data")
                except TypeError:
                    tf.extractall(tmp)
        entries = [entry for entry in tmp.iterdir() if entry.name != "__MACOSX"]
        source_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
        dest_dir.mkdir(parents=True, exist_ok=True)
        for item in source_root.iterdir():
            target = dest_dir / item.name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
            shutil.move(str(item), str(target))


def prepare_tela_runtime(
    runtime: RuntimeConfig,
    *,
    binary_override: str = "",
    log: Callable[[str], None] = lambda msg: print(f"[tela] {msg}", flush=True),
    force: bool = False,
) -> Path:
    """Ensure the Tela binary is installed under `<script_dir>/h3/tela/bin/tela` (or `$H3_TELA_DIR`).

    Priority in default `auto` mode:
      1. Bundled repository `.tar.gz` (`vendor/tela/tela-v0.6.1-patched-sm120-linux-x86_64.tar.gz`)
         verified by SHA-256 — instant (<0.5 s), zero compilation, zero external network download,
         portable across Colab (Ubuntu 22.04), Modal (Ubuntu 24.04), and standalone RTX PRO 6000.
      2. Local C++/CUDA `sm_120` source build from pinned `TELA_REF` with the `http.cpp` RAII fix.
      3. Pinned upstream GitHub release archive fallback.
    """
    override = str(binary_override or os.getenv("H3_TELA_BIN", "")).strip()
    if override:
        candidate = Path(override).expanduser().resolve()
        if not candidate.is_file():
            raise H3Error(f"Configured Tela binary not found: {candidate}")
        return candidate

    tela_dir = default_tela_dir(runtime.script_dir)
    if not force and tela_install_is_ready(tela_dir):
        return tela_binary_path(tela_dir)

    tela_dir.parent.mkdir(parents=True, exist_ok=True)
    with worker_env.setup_lock(tela_dir.parent / f".{tela_dir.name}.lock"):
        if not force and tela_install_is_ready(tela_dir):
            return tela_binary_path(tela_dir)

        install_mode = os.getenv("H3_TELA_INSTALL_MODE", "auto").strip().lower()
        marker = tela_dir / TELA_READY_MARKER
        marker.unlink(missing_ok=True)

        if install_mode in {"auto", "bundled"}:
            if bundled_tela_archive_is_available(runtime):
                archive = bundled_tela_archive_path(getattr(runtime, "script_dir", None))
                expected_sha = os.getenv("H3_TELA_BUNDLED_SHA256", TELA_BUNDLED_ARCHIVE_SHA256).strip().lower()
                actual_sha = _sha256_file(archive)
                if expected_sha and expected_sha != "skip" and actual_sha != expected_sha:
                    raise H3Error(
                        f"Bundled Tela archive SHA-256 mismatch for {archive}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
                log(f"Extracting bundled patched sm_120 Tela runtime from {archive.name}…")
                try:
                    _extract_release_archive(archive, tela_dir)
                except Exception as exc:
                    raise H3Error(f"Failed to extract bundled Tela archive {archive}: {exc}") from exc
                binary = tela_binary_path(tela_dir)
                if not binary.is_file():
                    raise H3Error(f"Bundled Tela archive extracted without expected binary at {binary}.")
                if os.name == "posix":
                    binary.chmod(binary.stat().st_mode | 0o755)
                _link_cuda13_runtime_libs(tela_dir)
                marker.write_text(
                    tela_fingerprint("linux-x86_64", TELA_VERSION, mode="bundled", archive_sha256=actual_sha),
                    encoding="utf-8",
                )
                log(f"Bundled Tela {TELA_VERSION} (sm_120) ready at {binary}.")
                return binary
            if install_mode == "bundled":
                raise H3Error(
                    f"H3_TELA_INSTALL_MODE=bundled requested, but bundled archive is unavailable at "
                    f"{bundled_tela_archive_path(getattr(runtime, 'script_dir', None))}"
                )

        toolchain = None if install_mode == "prebuilt" else _cmake_supports_tela()

        if toolchain is not None:
            cmake_bin, nvcc_bin = toolchain
            try:
                with tempfile.TemporaryDirectory(prefix="h3-tela-src-") as tmp_str:
                    tmp_root = Path(tmp_str)
                    src_dir = tmp_root / "src"
                    build_dir = tmp_root / "build"
                    log(f"Building patched Tela ({TELA_REF[:12]}) for sm_120…")
                    env = dict(os.environ)
                    env["GIT_TERMINAL_PROMPT"] = "0"
                    cuda_bin = str(Path(nvcc_bin).parent)
                    env["PATH"] = f"{cuda_bin}{os.pathsep}{env.get('PATH', '')}"
                    subprocess.run(["git", "init", "-q", str(src_dir)], check=True, env=env, timeout=30)
                    subprocess.run(
                        ["git", "-C", str(src_dir), "remote", "add", "origin", TELA_REPO],
                        check=True,
                        env=env,
                        timeout=30,
                    )
                    subprocess.run(
                        ["git", "-C", str(src_dir), "fetch", "--depth", "1", "origin", TELA_REF],
                        check=True,
                        env=env,
                        timeout=300,
                    )
                    subprocess.run(
                        ["git", "-C", str(src_dir), "checkout", "--detach", "FETCH_HEAD"],
                        check=True,
                        env=env,
                        timeout=60,
                    )
                    apply_tela_serve_ref_grant_patch(src_dir)
                    cg_args: list[str] = []
                    cg_script = src_dir / "scripts" / "build_codec_gazer.sh"
                    if (
                        os.name == "posix"
                        and cg_script.is_file()
                        and shutil.which("patch")
                        and shutil.which("make")
                    ):
                        cg_prefix = tmp_root / "codec_gazer"
                        log("Building patched FFmpeg 5.1 codec_gazer for Tela CodecOPSD…")
                        subprocess.run(
                            ["bash", str(cg_script), str(cg_prefix)],
                            check=True,
                            env=env,
                            timeout=600,
                        )
                        cg_args.append(f"-DTELA_CODEC_GAZER_ROOT={cg_prefix}")
                    cmake_args = [
                        cmake_bin,
                        "-S",
                        str(src_dir / "native"),
                        "-B",
                        str(build_dir),
                        "-DCMAKE_BUILD_TYPE=Release",
                        f"-DCMAKE_CUDA_COMPILER={nvcc_bin}",
                        "-DCMAKE_CUDA_ARCHITECTURES=120",
                        "-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib",
                        "-DTELA_TESTS=OFF",
                        "-DTELA_ROOFLINE_BENCH=OFF",
                        *cg_args,
                    ]
                    if shutil.which("ninja"):
                        cmake_args.extend(["-G", "Ninja"])
                    subprocess.run(cmake_args, check=True, env=env, timeout=300)
                    jobs = str(max(1, os.cpu_count() or 4))
                    subprocess.run(
                        [cmake_bin, "--build", str(build_dir), "--parallel", jobs],
                        check=True,
                        env=env,
                        timeout=1800,
                    )
                    tela_dir.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [cmake_bin, "--install", str(build_dir), "--prefix", str(tela_dir)],
                        check=True,
                        env=env,
                        timeout=120,
                    )
                binary = tela_binary_path(tela_dir)
                if not binary.is_file():
                    raise RuntimeError(f"Tela source build finished without binary at {binary}")
                _link_cuda13_runtime_libs(tela_dir)
                marker.write_text(tela_fingerprint(mode="source"), encoding="utf-8")
                log(f"Patched Tela ready at {binary}.")
                return binary
            except Exception as exc:
                if install_mode == "source":
                    raise H3Error(f"Failed to build Tela from source: {exc}") from exc
                log(f"Tela source build failed ({exc}); falling back to pinned {TELA_VERSION} release archive…")

        platform_key = tela_platform_key()
        url = tela_release_url(platform_key, TELA_VERSION)
        suffix = ".zip" if url.endswith(".zip") else ".tar.gz"
        log(f"Downloading Tela {TELA_VERSION} ({platform_key}) from {url}…")
        with tempfile.NamedTemporaryFile(prefix="h3-tela-", suffix=suffix, delete=False) as tmp_file:
            archive_path = Path(tmp_file.name)
        try:
            req = UrlRequest(url, headers={"User-Agent": "minimax-h3"})
            with urlopen(req, timeout=300) as resp, archive_path.open("wb") as out:
                shutil.copyfileobj(resp, out)
            _extract_release_archive(archive_path, tela_dir)
        except Exception as exc:
            raise H3Error(f"Could not download/extract Tela {TELA_VERSION} ({platform_key}): {exc}") from exc
        finally:
            archive_path.unlink(missing_ok=True)

        binary = tela_binary_path(tela_dir)
        if not binary.is_file():
            # Some release tarballs place `tela` at top-level rather than `bin/tela`.
            top_binary = tela_dir / binary.name
            if top_binary.is_file():
                binary.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(top_binary), str(binary))
        if not binary.is_file():
            raise H3Error(f"Tela archive extracted without expected binary at {binary}.")
        if os.name == "posix":
            binary.chmod(binary.stat().st_mode | 0o755)
        _link_cuda13_runtime_libs(tela_dir)
        marker.write_text(tela_fingerprint(platform_key, TELA_VERSION, mode="prebuilt"), encoding="utf-8")
        log(f"Tela {TELA_VERSION} ready at {binary}.")
        return binary
