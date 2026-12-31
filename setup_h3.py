#!/usr/bin/env python3
"""Install/update local MiniMax H3 dependencies, custom nodes, and models."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
from importlib import metadata
import importlib.util
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from h3_gpu import DATACENTER_PROFILES, gpu_profile, uses_pytorch_attention

from h3_sources import (
    COMFY_REPO,
    CONTROLNET_AUX_REF,
    CONTROLNET_AUX_REPO,
    KJNODES_REF,
    KJNODES_REPO,
    LARRY_TURBO_REF,
    LARRY_TURBO_REPO,
    LTXVIDEO_REF,
    LTXVIDEO_REPO,
    SAGE_WHEEL_NAME,
    SAGE_WHEEL_URL,
    SLA_REF,
    SLA_REPO,
    VEDA_REF,
    VEDA_REPO,
    SOL_REF,
    SOL_REPO,
    CRISPVAE_REF,
    CRISPVAE_REPO,
    FACE_REFINE_REF,
    FACE_REFINE_REPO,
    SPECTRUM_REF,
    SPECTRUM_REPO,
    H3_ACCELERATOR_REF,
    H3_ACCELERATOR_REPO,
    SPECTRUM_QWEN_REF,
    SPECTRUM_QWEN_REPO,
    QWEN35_H3_REF,
    QWEN35_H3_REPO,
    SPECTRUM_MOSS_REF,
    SPECTRUM_MOSS_REPO,
    VIDEO_DEPTH_REF,
    VIDEO_DEPTH_REPO,
    DEPTH_PRO2_REF,
    DEPTH_PRO2_REPO,
    FLEX_GEMM_REF,
    FLEX_GEMM_REPO,
    KANDINSKY3D_REF,
    KANDINSKY3D_REPO,
    MOGE_REF,
    MOGE_REPO,
    UTILS3D_MOGE_REF,
    UTILS3D_MOGE_REPO,
    CODECOPSD_REF,
    CODECOPSD_REPO,
)
from h3_models import prune_hf_cache, read_json, sync_models, write_json_atomic
from h3_node_patches import (
    TRT_VAE_NODE_REF,
    TRT_VAE_NODE_REPO,
    patch_comfy_kandinsky_imagesr_flash,
    patch_comfy_realita_streaming,
    patch_larry_turbo_node,
    patch_qwen_spectrum_node,
    patch_sol_fused_modulation_node,
    patch_trt_vae_node,
)
from h3_requirements import (
    H3_AUDIO_T8_REPO,
    H3_AUDIO_T8_REF,
    DRAMA3_REPO,
    DRAMA3_REF,
    RECAVSR_REPO,
    RECAVSR_REF,
    NEMOTRON_IMAGE_REPO,
    NEMOTRON_IMAGE_REF,
    KANDINSKY_VSR_REPO,
    KANDINSKY_VSR_REF,
    COMFY_FRONTEND_VERSION,
    COMFY_REF,
    GRADIO_VERSION,
    IMAGEIO_FFMPEG_VERSION,
    PEDALBOARD_VERSION,
    PLAYWRIGHT_REQUIREMENT,
    SR_CORRNET_REQUIREMENT,
    TIMM_REQUIREMENT,
    DEPTH_PRO2_EXTRA_REQUIREMENTS,
    KANDINSKY3D_EXTRA_REQUIREMENTS,
    ULTRALYTICS_VERSION,
    VIDEO_DOWNLOAD_REQUIREMENTS,
    HUGGINGFACE_HUB_REQUIREMENT,
    DIFFUSERS_REQUIREMENT,
    INSTALL_CONSTRAINTS,
    KERNELS_VERSION,
    TRANSFORMERS_REQUIREMENT,
    KORNIA_VERSION,
    KORNIA_RS_VERSION,
    LTX_HDR_REQUIREMENTS,
    NUMPY_VERSION,
    SCIPY_VERSION,
    TORCH_INDEX,
    TORCH_VERSION,
    TORCHAUDIO_VERSION,
    TENSORRT_PACKAGE,
    TORCHVISION_VERSION,
    WSPROTO_VERSION,
    comfy_frontend_package_is_ready,
    filter_pinned_requirements,
    sync_ltx25_workflows,
)


SCRIPT_DIR = Path(__file__).resolve().parent
BUNDLED_ACCEL_NODE = SCRIPT_DIR / "custom_nodes" / "H3Acceleration" / "__init__.py"
BUNDLED_NODE_PACKAGES = ("H3LightVAE", "H3Remake", "H3TemporalUpscaler")

_UV_CMD: list[str] | None = None
_SETUP_REPOSITORIES: dict[str, dict] = {}
_SETUP_REPOS_LOCK = threading.Lock()


def _setup_gpu_flavor(profile: str | None = None) -> str:
    """Installation flavor that affects installed packages ('default' vs 'datacenter')."""
    resolved = gpu_profile() if profile is None else str(profile).strip().lower()
    return "datacenter" if resolved in DATACENTER_PROFILES else "default"


def _environment_fingerprint() -> list:
    """Detect package installs/removals without importing Torch or CUDA."""
    return sorted((dist.metadata.get("Name", ""), dist.version,
                   str(dist.locate_file(""))) for dist in metadata.distributions())


def _setup_inputs() -> dict[str, str]:
    paths = (Path(__file__).resolve(), SCRIPT_DIR / "h3_requirements.py",
             SCRIPT_DIR / "h3_sources.py", SCRIPT_DIR / "h3_node_patches.py", SCRIPT_DIR / "h3_gpu.py",
             BUNDLED_ACCEL_NODE)
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    inputs["depth_pro2_ref"] = DEPTH_PRO2_REF
    inputs["flex_gemm_ref"] = FLEX_GEMM_REF
    inputs["kandinsky3d_ref"] = KANDINSKY3D_REF
    inputs["moge_ref"] = MOGE_REF
    inputs["utils3d_moge_ref"] = UTILS3D_MOGE_REF
    inputs["timm_requirement"] = TIMM_REQUIREMENT
    return inputs


def _repository_state(dest: Path, required_paths: tuple[str, ...]) -> dict:
    """Record local source integrity; no fetches or destructive checkout operations."""
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                          text=True, capture_output=True, timeout=30)
    if head.returncode:
        raise OSError(f"Cannot inspect repository {dest}")
    # Include every tracked file so an incomplete checkout cannot pass merely
    # because its entry points survived. Patches are recorded after setup.
    tracked = subprocess.run(["git", "-C", str(dest), "ls-files", "-z"],
                             text=True, capture_output=True, check=True, timeout=30)
    paths = set(tracked.stdout.split("\0")) - {""}
    paths.update(required_paths)
    files = {}
    for relative in sorted(paths):
        path = dest / relative
        try:
            # lstat: a tracked symlink is intact even when its target is absent.
            stat = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            # Upstream or a patch may legitimately lack a tracked path. Required
            # paths were checked by sync_git_repo; a later loss still changes this.
            files[relative] = None
        else:
            files[relative] = [stat.st_size, stat.st_mtime_ns]
    return {"head": head.stdout.strip(), "required_paths": list(required_paths), "files": files}


def _bundled_packages_installed(comfy: Path) -> bool:
    """Whether ComfyUI has every file install_bundled_nodes would copy, unchanged."""
    for name in BUNDLED_NODE_PACKAGES:
        source = SCRIPT_DIR / "custom_nodes" / name
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if not path.is_file() or path.suffix == ".pyc" or "__pycache__" in relative.parts:
                continue
            if path.read_bytes() != (comfy / "custom_nodes" / name / relative).read_bytes():
                return False
    return True


def setup_is_current(install_dir: Path) -> bool:
    """Reuse only a successfully provisioned environment with unchanged inputs."""
    state = read_json(install_dir / ".setup-state.json", {})
    if not isinstance(state, dict):
        return False
    try:
        recorded_flavor = state.get("gpu_flavor") or _setup_gpu_flavor(state.get("gpu_profile", "default"))
        if (state.get("inputs") != _setup_inputs()
                or recorded_flavor != _setup_gpu_flavor()
                or state.get("python") != sys.executable
                or state.get("environment") != [list(item) for item in _environment_fingerprint()]
                or not isinstance(state.get("repositories"), dict)
                or not state["repositories"]):
            return False
        installed_node = install_dir / "ComfyUI" / "custom_nodes" / "H3Acceleration" / "__init__.py"
        if hashlib.sha256(installed_node.read_bytes()).hexdigest() != state["bundled_node"]:
            return False
        if not _bundled_packages_installed(install_dir / "ComfyUI"):
            return False
        if not comfy_frontend_package_is_ready():
            return False
        for name, saved in state["repositories"].items():
            if not isinstance(saved, dict):
                return False
            if _repository_state(Path(name), tuple(saved["required_paths"])) != saved:
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return False


def record_setup_state(install_dir: Path) -> None:
    with _SETUP_REPOS_LOCK:
        repos_snapshot = list(_SETUP_REPOSITORIES.items())
    repositories = {name: _repository_state(Path(name), tuple(repo["required_paths"]))
                    for name, repo in repos_snapshot}
    write_json_atomic(install_dir / ".setup-state.json", {
        "inputs": _setup_inputs(), "python": sys.executable,
        "gpu_profile": gpu_profile(),
        "gpu_flavor": _setup_gpu_flavor(),
        "environment": _environment_fingerprint(), "repositories": repositories,
        "bundled_node": hashlib.sha256((install_dir / "ComfyUI" / "custom_nodes" /
                                       "H3Acceleration" / "__init__.py").read_bytes()).hexdigest(),
    })


def run(
    *args,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> None:
    print("[h3-setup]", *args, flush=True)
    command_env = os.environ.copy()
    if env:
        command_env.update(env)
    if args and str(args[0]) == "git":
        # Setup runs in hosted/network-mounted workspaces where Git prompts
        # and LFS smudge filters can wait forever during checkout.
        command_env.setdefault("GIT_TERMINAL_PROMPT", "0")
        command_env.setdefault("GIT_LFS_SKIP_SMUDGE", "1")
    subprocess.run(
        [str(arg) for arg in args],
        cwd=str(cwd) if cwd else None,
        env=command_env,
        check=True,
        timeout=timeout,
    )


def ensure_uv() -> list[str]:
    """Use system uv when available; bootstrap it once otherwise."""
    global _UV_CMD
    if _UV_CMD is not None:
        return _UV_CMD.copy()

    executable = shutil.which("uv")
    if executable:
        _UV_CMD = [executable]
    else:
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "uv>=0.8",
        )
        executable = shutil.which("uv")
        _UV_CMD = [executable] if executable else [sys.executable, "-m", "uv"]
    return _UV_CMD.copy()


def uv_pip(
    *packages: str,
    index: str | None = None,
    no_deps: bool = False,
) -> None:
    """Install into the current Python/Conda environment without a new venv."""
    command = ensure_uv() + [
        "pip",
        "install",
        "--python",
        sys.executable,
        "--upgrade",
    ]
    if index:
        command += ["--index-url", index]
    if no_deps:
        command += ["--no-deps"]
    command += packages
    run(*command)


def _fresh_git_checkout(url: str, dest: Path, ref: str | None) -> None:
    """Create a complete checkout without reusing destination Git metadata."""
    run("git", "init", dest, timeout=30)
    run("git", "-C", dest, "remote", "add", "origin", url, timeout=30)
    run(
        "git",
        "-C",
        dest,
        "fetch",
        "--depth",
        "1",
        "origin",
        ref or "HEAD",
        timeout=300,
    )
    run(
        "git",
        "-C",
        dest,
        "checkout",
        "--detach",
        "FETCH_HEAD",
        timeout=120,
    )


def _remove_tree(path: Path) -> None:
    """Remove a tree, making copied read-only Git objects writable as needed."""

    def make_writable(function, failed_path, _error) -> None:
        mode = os.stat(failed_path, follow_symlinks=False).st_mode
        os.chmod(failed_path, mode | stat.S_IWUSR)
        function(failed_path)

    shutil.rmtree(path, onexc=make_writable)


def _git_worktree_is_valid(dest: Path) -> bool:
    """Return whether dest owns the worktree, rather than using a parent repo."""
    probe = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "--show-toplevel"],
        text=True,
        capture_output=True,
    )
    return probe.returncode == 0 and Path(probe.stdout.strip()).resolve() == dest.resolve()


def _requires_staged_git_update(dest: Path) -> bool:
    """Teamspace mounts can block indefinitely during in-place Git resets."""
    return dest.as_posix().startswith("/teamspace/")


def _restore_tracked_files(
    url: str,
    dest: Path,
    ref: str | None,
) -> None:
    """Restore a full tracked tree while preserving untracked models/nodes."""
    staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}.restore-", dir=dest.parent))
    try:
        _fresh_git_checkout(url, staging, ref)
        git_metadata = dest / ".git"
        if git_metadata.exists() or git_metadata.is_symlink():
            if git_metadata.is_dir() and not git_metadata.is_symlink():
                _remove_tree(git_metadata)
            else:
                git_metadata.unlink()
        shutil.copytree(
            staging,
            dest,
            dirs_exist_ok=True,
            symlinks=True,
        )
    finally:
        try:
            _remove_tree(staging)
        except FileNotFoundError:
            pass


def _missing_required_files(
    dest: Path,
    required_paths: tuple[str, ...],
) -> list[str]:
    return [path for path in required_paths if not (dest / path).is_file()]


def sync_git_repo(
    url: str,
    dest: Path,
    *,
    ref: str | None = None,
    required_paths: tuple[str, ...] = (),
    clean_untracked: bool = True,
) -> None:
    """Synchronize a repo and repair incomplete mounted worktrees."""
    with _SETUP_REPOS_LOCK:
        _SETUP_REPOSITORIES[str(dest)] = {"required_paths": required_paths}
    dest.parent.mkdir(parents=True, exist_ok=True)

    fetch_ref = ref or "HEAD"
    valid_worktree = _git_worktree_is_valid(dest)
    if valid_worktree and _requires_staged_git_update(dest):
        print(
            f"[h3-setup] Using staged Git update for mounted checkout {dest.name}",
            flush=True,
        )
        _restore_tracked_files(url, dest, ref)
    elif valid_worktree:
        try:
            run(
                "git",
                "-C",
                dest,
                "remote",
                "set-url",
                "origin",
                url,
                timeout=30,
            )
            run(
                "git",
                "-C",
                dest,
                "fetch",
                "--depth",
                "1",
                "origin",
                fetch_ref,
                timeout=300,
            )
            # Mounted worktrees can have stale sparse/index metadata. Bound
            # both operations so network filesystems cannot block setup.
            run(
                "git",
                "-C",
                dest,
                "sparse-checkout",
                "disable",
                timeout=60,
            )
            run(
                "git",
                "-C",
                dest,
                "reset",
                "--hard",
                "FETCH_HEAD",
                timeout=90,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(
                f"[h3-setup] In-place Git update failed for {dest.name} "
                f"({exc}); rebuilding its checkout metadata",
                flush=True,
            )
            _restore_tracked_files(url, dest, ref)
        else:
            if clean_untracked:
                try:
                    run("git", "-C", dest, "clean", "-ffd", timeout=90)
                except (
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    print(
                        f"[h3-setup] WARNING: could not clean untracked "
                        f"files in {dest.name}: {exc}",
                        flush=True,
                    )
    else:
        if dest.exists():
            _restore_tracked_files(url, dest, ref)
        else:
            _fresh_git_checkout(url, dest, ref)

    missing = _missing_required_files(dest, required_paths)
    if missing:
        print(
            f"[h3-setup] Restoring incomplete checkout {dest.name}; "
            f"missing tracked files: {', '.join(missing)}",
            flush=True,
        )
        _restore_tracked_files(url, dest, ref)
        missing = _missing_required_files(dest, required_paths)
    if missing:
        raise RuntimeError(
            f"Repository checkout {dest} is missing required files after a "
            f"fresh clone: {', '.join(missing)}"
        )

    revision_probe = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "--short=12", "HEAD"],
        text=True,
        capture_output=True,
    )
    if revision_probe.returncode == 0:
        revision = revision_probe.stdout.strip()
        print(f"[h3-setup] node revision {dest.name}: {revision}")


def current_torch_version() -> str | None:
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__version__)"],
        text=True,
        capture_output=True,
    )
    return probe.stdout.strip() if probe.returncode == 0 else None


def torch_stack_matches() -> bool:
    version = current_torch_version()
    return bool(version and version.startswith(TORCH_VERSION + "+cu130"))


def install_pinned_torch_stack() -> None:
    uv_pip(
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        f"torchaudio=={TORCHAUDIO_VERSION}",
        index=TORCH_INDEX,
    )


def tensorrt_importable() -> bool:
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import tensorrt as trt; assert hasattr(trt, 'Builder')",
        ],
        text=True,
        capture_output=True,
    )
    return probe.returncode == 0


def ensure_tensorrt() -> None:
    """Install the CUDA 13 TensorRT builder bindings when TRT VAE needs them."""
    if tensorrt_importable():
        return

    print(
        "[h3-setup] Installing TensorRT CUDA 13 Python builder/runtime",
        flush=True,
    )
    uv_pip(TENSORRT_PACKAGE)
    if not tensorrt_importable():
        raise RuntimeError(
            "TensorRT installed but its Python builder bindings still do not import."
        )


def current_numpy_version() -> str | None:
    probe = subprocess.run(
        [sys.executable, "-c", "import numpy; print(numpy.__version__)"],
        text=True,
        capture_output=True,
    )
    return probe.stdout.strip() if probe.returncode == 0 else None


def numpy_stack_matches() -> bool:
    return current_numpy_version() == NUMPY_VERSION


def install_pinned_numpy_stack() -> None:
    uv_pip(
        f"numpy=={NUMPY_VERSION}",
        f"scipy=={SCIPY_VERSION}",
    )


def _onnxruntime_requirement() -> str:
    """Use GPU ONNX Runtime on Linux/Windows x86_64 so controlnet_aux never installs CPU onnxruntime."""
    is_x86_64 = platform.machine().lower() in {"x86_64", "amd64"}
    if (sys.platform.startswith("linux") or sys.platform == "win32") and is_x86_64:
        return "onnxruntime-gpu>=1.20,<2"
    return "onnxruntime>=1.20,<2"


def controlnet_aux_dependencies_importable() -> bool:
    """Check the dependency chains exercised by ControlNet Aux at startup."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import lazy_loader, matplotlib, onnxruntime, pyparsing, skimage",
        ],
        text=True,
        capture_output=True,
    )
    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout).strip()
        print(
            f"[h3-setup] ControlNet Aux fresh-import failed:\n{detail}",
            flush=True,
        )
        return False
    return True


def install_controlnet_aux_requirements(requirements: Path) -> None:
    """Resolve ControlNet Aux dependencies without drifting the CUDA ABI."""
    filtered, skipped = filter_pinned_requirements(
        requirements.read_text(encoding="utf-8").splitlines()
    )
    for package, requirement in skipped:
        print(
            f"[h3-setup] Keeping pinned {package}; "
            f"skipping ControlNet Aux entry: {requirement}",
            flush=True,
        )

    requirement_path: Path | None = None
    constraint_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", delete=False
        ) as handle:
            handle.write("\n".join(filtered) + "\n")
            requirement_path = Path(handle.name)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", delete=False
        ) as handle:
            handle.write("\n".join(INSTALL_CONSTRAINTS) + "\n")
            constraint_path = Path(handle.name)
        uv_pip(
            "-r",
            str(requirement_path),
            _onnxruntime_requirement(),
            "--constraint",
            str(constraint_path),
        )
    finally:
        if requirement_path is not None:
            requirement_path.unlink(missing_ok=True)
        if constraint_path is not None:
            constraint_path.unlink(missing_ok=True)


def ensure_controlnet_aux_runtime_dependencies(requirements: Path) -> None:
    """Repair incomplete prior installs, then verify startup imports."""
    if controlnet_aux_dependencies_importable():
        return

    print(
        "[h3-setup] Repairing ControlNet Aux dependency graph",
        flush=True,
    )
    install_controlnet_aux_requirements(requirements)
    if not controlnet_aux_dependencies_importable():
        raise RuntimeError(
            "ControlNet Aux dependencies installed but matplotlib/scikit-image "
            "still fail to import; inspect the fresh-import traceback above"
        )


def install_comfy_requirements(comfy: Path) -> None:
    """Install ComfyUI deps without allowing Torch/NumPy ABI drift."""
    requirements = comfy / "requirements.txt"
    lines = requirements.read_text(encoding="utf-8").splitlines()
    filtered, skipped = filter_pinned_requirements(lines)
    for package, requirement in skipped:
        print(
            f"[h3-setup] Keeping pinned {package}; "
            f"skipping ComfyUI entry: {requirement}",
            flush=True,
        )

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        suffix=".txt",
        delete=False,
    ) as handle:
        handle.write("\n".join(filtered) + "\n")
        filtered_path = Path(handle.name)

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        suffix=".txt",
        delete=False,
    ) as handle:
        handle.write("\n".join(INSTALL_CONSTRAINTS) + "\n")
        constraint_path = Path(handle.name)

    try:
        uv_pip(
            "-r",
            str(filtered_path),
            "--constraint",
            str(constraint_path),
        )
    finally:
        filtered_path.unlink(missing_ok=True)
        constraint_path.unlink(missing_ok=True)

    if not comfy_frontend_package_is_ready():
        print(
            "[h3-setup] Reinstalling ComfyUI frontend as contained files",
            flush=True,
        )
        uv_pip(
            "--force-reinstall",
            "--no-deps",
            "--link-mode",
            "copy",
            f"comfyui-frontend-package=={COMFY_FRONTEND_VERSION}",
        )
    if not comfy_frontend_package_is_ready():
        raise RuntimeError(
            "ComfyUI frontend package is still incomplete after reinstall"
        )

    if not torch_stack_matches():
        found = current_torch_version()
        print(
            f"[h3-setup] Torch drift detected ({found}); restoring "
            f"{TORCH_VERSION}+cu130",
            flush=True,
        )
        install_pinned_torch_stack()

    if not numpy_stack_matches():
        found = current_numpy_version()
        print(
            f"[h3-setup] NumPy drift detected ({found}); restoring {NUMPY_VERSION}",
            flush=True,
        )
        install_pinned_numpy_stack()


def sageattention_importable() -> bool:
    """Check Sage in a brand-new interpreter."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sageattention; "
                "print(getattr(sageattention, '__version__', 'unknown')); "
                "print(sageattention.__file__)"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if probe.returncode == 0:
        detail = probe.stdout.strip().replace("\\n", " | ")
        print(f"[h3-setup] SageAttention fresh-import OK: {detail}", flush=True)
        return True
    error = (probe.stderr or probe.stdout).strip()
    print(f"[h3-setup] SageAttention fresh-import failed: {error}", flush=True)
    return False


def ensure_sageattention(install_dir: Path) -> bool:
    """Require the prebuilt SageAttention wheel; never compile Sage source."""
    if uses_pytorch_attention():
        print(f"[h3-setup] {gpu_profile().upper()}: using PyTorch dense attention; skipping Blackwell Sage wheel", flush=True)
        return False
    if sageattention_importable():
        print("[h3-setup] Reusing working SageAttention installation", flush=True)
        return True

    print(
        f"[h3-setup] Installing prebuilt SageAttention wheel: {SAGE_WHEEL_NAME}",
        flush=True,
    )
    command = ensure_uv() + [
        "pip",
        "install",
        "--python",
        sys.executable,
        "--upgrade",
        # A stale Sage wheel can have the same 2.2.0 package version while
        # targeting a different Torch C++ ABI. Without a forced reinstall uv
        # reports "Checked 1 package" and leaves that incompatible .so in place.
        "--force-reinstall",
        "--no-deps",
        SAGE_WHEEL_URL,
    ]
    run(*command)

    if not sageattention_importable():
        raise RuntimeError(
            "The prebuilt SageAttention wheel was force-reinstalled but still failed a "
            "fresh-process import check. Source compilation is disabled by "
            "design; inspect the fresh-import error above."
        )

    print("[h3-setup] Prebuilt SageAttention wheel is ready", flush=True)
    return True


def install_environment(comfy: Path) -> None:
    ensure_uv()
    uv_pip("setuptools<82", "wheel")
    if not torch_stack_matches():
        install_pinned_torch_stack()
    if not numpy_stack_matches():
        install_pinned_numpy_stack()

    sync_git_repo(
        COMFY_REPO,
        comfy,
        ref=COMFY_REF,
        required_paths=("main.py", "requirements.txt"),
        clean_untracked=False,
    )
    patch_comfy_realita_streaming(comfy)
    patch_comfy_kandinsky_imagesr_flash(comfy)
    install_comfy_requirements(comfy)
    app_constraint_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", delete=False
        ) as handle:
            handle.write("\n".join(INSTALL_CONSTRAINTS) + "\n")
            app_constraint_path = Path(handle.name)
        uv_pip(
            f"gradio=={GRADIO_VERSION}",
            "blake3>=1,<2",
            HUGGINGFACE_HUB_REQUIREMENT,
            TRANSFORMERS_REQUIREMENT,
            DIFFUSERS_REQUIREMENT,
            f"kernels=={KERNELS_VERSION}",
            "accelerate>=1.12",
            "peft>=0.18",
            "safetensors>=0.7",
            "einops>=0.8.2",
            "onnx>=1.19,<2",  # TensorRT compiler graph-based quantization detection
            _onnxruntime_requirement(),  # Optional Soundstage LaMa + controlnet_aux runtime.
            "decord==0.6.0",
            "imageio>=2.37.2",
            f"imageio-ffmpeg=={IMAGEIO_FFMPEG_VERSION}",
            "requests>=2.32",
            "openai>=3.16.2,<4",
            "json-repair>=0.60",
            "websocket-client>=1.8",
            "aiohttp>=3.11,<4",
            "httpx>=0.27",
            "uvicorn>=0.30",
            f"wsproto=={WSPROTO_VERSION}",
            f"pedalboard=={PEDALBOARD_VERSION}",
            f"ultralytics=={ULTRALYTICS_VERSION}",
            SR_CORRNET_REQUIREMENT,
            "Pillow>=10",
            *DEPTH_PRO2_EXTRA_REQUIREMENTS,
            *KANDINSKY3D_EXTRA_REQUIREMENTS,
            *VIDEO_DOWNLOAD_REQUIREMENTS,
            PLAYWRIGHT_REQUIREMENT,
            "--constraint",
            str(app_constraint_path),
        )
    finally:
        if app_constraint_path is not None:
            app_constraint_path.unlink(missing_ok=True)

    # PEFT depends on Torch. Keep --upgrade from moving the environment to a
    # newer C++ ABI after the earlier ComfyUI pin check, and repair any drift
    # before importing binary extensions such as SageAttention.
    if not torch_stack_matches():
        found = current_torch_version()
        print(
            f"[h3-setup] App dependency Torch drift detected ({found}); "
            f"restoring {TORCH_VERSION}+cu130",
            flush=True,
        )
        install_pinned_torch_stack()
    if not torch_stack_matches():
        raise RuntimeError(
            f"Torch remains {current_torch_version()} after ABI repair; expected "
            f"{TORCH_VERSION}+cu130"
        )
    if not numpy_stack_matches():
        install_pinned_numpy_stack()
    ensure_playwright_chromium()


def install_custom_node_requirements(
    requirements: Path, *extra: str
) -> None:
    """Install custom-node extras without replacing protected runtime packages."""
    filtered, skipped = filter_pinned_requirements(
        requirements.read_text(encoding="utf-8").splitlines()
    )
    for package, requirement in skipped:
        print(
            f"[h3-setup] Keeping pinned {package}; "
            f"skipping {requirements.parent.name} entry: {requirement}",
            flush=True,
        )
    if not filtered and not extra:
        return

    requirement_path: Path | None = None
    constraint_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", dir=requirements.parent, delete=False
        ) as handle:
            handle.write("\n".join(filtered) + "\n")
            requirement_path = Path(handle.name)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", delete=False
        ) as handle:
            handle.write("\n".join(INSTALL_CONSTRAINTS) + "\n")
            constraint_path = Path(handle.name)
        uv_pip(
            "-r", str(requirement_path), *extra,
            "--constraint", str(constraint_path),
            no_deps=True,
        )
    finally:
        if requirement_path is not None:
            requirement_path.unlink(missing_ok=True)
        if constraint_path is not None:
            constraint_path.unlink(missing_ok=True)


def _install_batched_custom_node_requirements(
    requirement_files: list[Path],
    *extra: str,
    extra_constraints: tuple[str, ...] = (),
) -> None:
    """Install all --no-deps custom-node extras in one uv invocation."""
    collected: list[str] = []
    for requirements in requirement_files:
        if not requirements.is_file():
            continue
        filtered, skipped = filter_pinned_requirements(
            requirements.read_text(encoding="utf-8").splitlines()
        )
        for package, requirement in skipped:
            print(
                f"[h3-setup] Keeping pinned {package}; "
                f"skipping {requirements.parent.name} entry: {requirement}",
                flush=True,
            )
        for line in filtered:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                collected.append(stripped)
    if not collected and not extra:
        return

    requirement_path: Path | None = None
    constraint_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", delete=False
        ) as handle:
            handle.write("\n".join(collected) + ("\n" if collected else ""))
            requirement_path = Path(handle.name)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt", delete=False
        ) as handle:
            handle.write("\n".join((*INSTALL_CONSTRAINTS, *extra_constraints)) + "\n")
            constraint_path = Path(handle.name)
        args: list[str] = []
        if collected:
            args += ["-r", str(requirement_path)]
        args += [*extra, "--constraint", str(constraint_path)]
        uv_pip(*args, no_deps=True)
    finally:
        if requirement_path is not None:
            requirement_path.unlink(missing_ok=True)
        if constraint_path is not None:
            constraint_path.unlink(missing_ok=True)


def sync_external_nodes(
    comfy: Path,
    *,
    install_requirements: bool,
) -> None:
    kandinsky_vsr_checkout = comfy.parent / "kandinsky-video-sr-src"
    codecopsd_checkout = comfy.parent / "codecopsd-src"
    sol = comfy / "custom_nodes" / "ComfyUI_sol-attn_Blackwell"
    sla = comfy / "custom_nodes" / "ComfyUI-PlagueKind-Nodes"
    veda = comfy / "custom_nodes" / "Veda-on-ComfyUI"
    spectrum = comfy / "custom_nodes" / "ComfyUI-Spectrum-MiniMax-H3"
    h3_accelerator = comfy / "custom_nodes" / "ComfyUI-MiniMaxH3-Accelerator"
    spectrum_qwen = comfy / "custom_nodes" / "ComfyUI-Spectrum-Qwen-Proper"
    trt_vae = comfy / "custom_nodes" / "ComfyUI-H3VAE_TRT"
    larry_turbo = comfy / "custom_nodes" / "ComfyUI-MiniMax-H3-Turbo"

    official_nodes = (
        (LTXVIDEO_REPO, LTXVIDEO_REF, "ComfyUI-LTXVideo",
         ("__init__.py", "example_workflows/2.5/LTX-2.5_T2A_Single_Stage_Distilled.json")),
        (QWEN35_H3_REPO, QWEN35_H3_REF, "ComfyUI-Qwen3.5-H3", ("__init__.py",)),
        (KJNODES_REPO, KJNODES_REF, "ComfyUI-KJNodes", ("__init__.py",)),
        (CONTROLNET_AUX_REPO, CONTROLNET_AUX_REF, "comfyui_controlnet_aux", ("__init__.py",)),
        (VIDEO_DEPTH_REPO, VIDEO_DEPTH_REF, "ComfyUI-Video-Depth-Anything", ("__init__.py",)),
    )
    installed = {
        directory_name: comfy / "custom_nodes" / directory_name
        for _, _, directory_name, _ in official_nodes
    }

    # Sync all external git repositories in parallel to cut fresh cloud-instance setup time.
    repo_specs: list[tuple[str, Path, str | None, tuple[str, ...]]] = [
        # ComfyUI-Drama3 provides Qwen3-ASR transcription and ComfyUI Drama 3 speech nodes.
        (DRAMA3_REPO, comfy / "custom_nodes" / "ComfyUI-Drama3", DRAMA3_REF, (
            "__init__.py", "nodes.py", "drama3/model.py", "drama3/fish/line_head.safetensors",
        )),
        (H3_AUDIO_T8_REPO, comfy / "custom_nodes" / "minimax-h3-audio-T8", H3_AUDIO_T8_REF, (
            "__init__.py", "h3_t8/nodes.py", "h3_t8/conditioning.py", "h3_t8/core.py",
        )),
        (RECAVSR_REPO, comfy / "custom_nodes" / "ComfyUI-ReCaVSR", RECAVSR_REF, ("__init__.py", "nodes.py")),
        (NEMOTRON_IMAGE_REPO, comfy / "custom_nodes" / "ComfyUI-Nemotron-Image", NEMOTRON_IMAGE_REF,
         ("__init__.py", "nodes.py")),
        (KANDINSKY_VSR_REPO, kandinsky_vsr_checkout, KANDINSKY_VSR_REF,
         ("comfyui/__init__.py", "comfyui/kandinsky6_vsr/nodes.py")),
        (CODECOPSD_REPO, codecopsd_checkout, CODECOPSD_REF,
         ("comfyui/__init__.py", "comfyui/nodes.py", "comfyui/patch.py", "comfyui/requirements.txt")),
        (SOL_REPO, sol, SOL_REF, ("__init__.py",)),
        (SLA_REPO, sla, SLA_REF, ("__init__.py", "ComfyUI-H3-SLA-Attention/sla_node.py")),
        (VEDA_REPO, veda, VEDA_REF, ("__init__.py", "veda_comfy/nodes.py")),
        (CRISPVAE_REPO, comfy / "custom_nodes" / "ComfyUI-H3-CrispVAE", CRISPVAE_REF,
         ("__init__.py", "nodes.py", "crispvae.py")),
        # FaceRefine requirements stay uninstalled on purpose; ultralytics is pinned with app packages.
        (FACE_REFINE_REPO, comfy / "custom_nodes" / "ComfyUI-H3-FaceRefine", FACE_REFINE_REF,
         ("__init__.py", "nodes.py")),
        (SPECTRUM_REPO, spectrum, SPECTRUM_REF, ("__init__.py",)),
        (H3_ACCELERATOR_REPO, h3_accelerator, H3_ACCELERATOR_REF, ("__init__.py", "ref_kv_cache.py")),
        (SPECTRUM_QWEN_REPO, spectrum_qwen, SPECTRUM_QWEN_REF, ("__init__.py", "nodes.py")),
        (SPECTRUM_MOSS_REPO, comfy / "custom_nodes" / "ComfyUI-Spectrum-MOSS", SPECTRUM_MOSS_REF,
         ("__init__.py", "nodes.py")),
        (TRT_VAE_NODE_REPO, trt_vae, TRT_VAE_NODE_REF, ("__init__.py", "minimax_trt_node.py")),
        (LARRY_TURBO_REPO, larry_turbo, LARRY_TURBO_REF, ("__init__.py",)),
        *((repo, installed[name], ref, reqs) for repo, ref, name, reqs in official_nodes),
    ]
    with ThreadPoolExecutor(max_workers=min(8, len(repo_specs))) as pool:
        futures = [
            pool.submit(sync_git_repo, url, dest, ref=ref, required_paths=required_paths)
            for url, dest, ref, required_paths in repo_specs
        ]
        for future in as_completed(futures):
            future.result()

    # Kandinsky 6.0 Video SR standalone ComfyUI pack lives under comfyui/.
    kandinsky_vsr_node = comfy / "custom_nodes" / "kandinsky6-sr"
    if kandinsky_vsr_node.exists():
        shutil.rmtree(kandinsky_vsr_node)
    shutil.copytree(kandinsky_vsr_checkout / "comfyui", kandinsky_vsr_node)

    # CodecOPSD standalone ComfyUI pack lives under comfyui/.
    codecopsd_node = comfy / "custom_nodes" / "ComfyUI-CodecOPSD"
    if codecopsd_node.exists():
        shutil.rmtree(codecopsd_node)
    shutil.copytree(codecopsd_checkout / "comfyui", codecopsd_node)

    patch_qwen_spectrum_node(spectrum_qwen)
    patch_sol_fused_modulation_node(sol)
    patch_trt_vae_node(trt_vae)
    patch_larry_turbo_node(larry_turbo)

    controlnet_reqs = installed["comfyui_controlnet_aux"] / "requirements.txt"
    if install_requirements and controlnet_reqs.is_file():
        install_controlnet_aux_requirements(controlnet_reqs)
    ensure_controlnet_aux_runtime_dependencies(controlnet_reqs)

    batched_requirement_files: list[Path] = []
    if install_requirements:
        batched_requirement_files.extend([
            kandinsky_vsr_node / "requirements.txt",
            codecopsd_node / "requirements.txt",
            sol / "requirements.txt",
            sla / "requirements.txt",
            veda / "requirements.txt",
            spectrum / "requirements.txt",
            spectrum_qwen / "requirements.txt",
            trt_vae / "requirements.txt",
            larry_turbo / "requirements.txt",
        ])
    for directory_name in ("ComfyUI-LTXVideo", "ComfyUI-Qwen3.5-H3", "ComfyUI-KJNodes", "ComfyUI-Video-Depth-Anything"):
        batched_requirement_files.append(installed[directory_name] / "requirements.txt")

    # --no-deps protects the pinned CUDA/Torch stack; batch all node extras and pins in one uv call.
    _install_batched_custom_node_requirements(
        batched_requirement_files,
        *LTX_HDR_REQUIREMENTS,
        TIMM_REQUIREMENT,
        f"git+{DEPTH_PRO2_REPO}@{DEPTH_PRO2_REF}",
        f"git+{UTILS3D_MOGE_REPO}@{UTILS3D_MOGE_REF}",
        f"git+{FLEX_GEMM_REPO}@{FLEX_GEMM_REF}",
        f"git+{KANDINSKY3D_REPO}@{KANDINSKY3D_REF}#subdirectory=kandinsky3d",
        f"git+{MOGE_REPO}@{MOGE_REF}",
        f"kornia=={KORNIA_VERSION}",
        f"kornia-rs=={KORNIA_RS_VERSION}",
        HUGGINGFACE_HUB_REQUIREMENT,
        extra_constraints=(f"kornia=={KORNIA_VERSION}", f"kornia-rs=={KORNIA_RS_VERSION}"),
    )

    workflow_source = installed["ComfyUI-LTXVideo"] / "example_workflows" / "2.5"
    workflow_destination = comfy / "user" / "default" / "workflows" / "LTX 2.5"
    workflows = sync_ltx25_workflows(workflow_source, workflow_destination)
    print(
        f"[h3-setup] synced {len(workflows)} official LTX 2.5 workflows "
        f"to {workflow_destination}",
        flush=True,
    )


def install_bundled_nodes(comfy: Path) -> None:
    destination = comfy / "custom_nodes" / "H3Acceleration" / "__init__.py"
    if not BUNDLED_ACCEL_NODE.is_file():
        # 1. Attempt to restore missing bundled node files from Git
        for git_args in (
            ("checkout", "HEAD", "--", "custom_nodes"),
            ("fetch", "--depth", "1", "origin", "HEAD"),
            ("checkout", "FETCH_HEAD", "--", "custom_nodes"),
            ("fetch", "--depth", "1", "https://github.com/keboqi/minimax-h3.git", "HEAD"),
            ("checkout", "FETCH_HEAD", "--", "custom_nodes"),
        ):
            try:
                run("git", "-C", str(SCRIPT_DIR), *git_args, timeout=30)
            except Exception:
                pass
            if BUNDLED_ACCEL_NODE.is_file():
                print(f"[h3-setup] restored bundled nodes via git: {BUNDLED_ACCEL_NODE}")
                break

    if not BUNDLED_ACCEL_NODE.is_file():
        # 2. Attempt direct HTTPS download from raw GitHub
        try:
            import urllib.request

            url = (
                "https://raw.githubusercontent.com/keboqi/minimax-h3/main/"
                "custom_nodes/H3Acceleration/__init__.py"
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "MiniMax-H3-Setup"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
                if len(data) > 1000:
                    BUNDLED_ACCEL_NODE.parent.mkdir(parents=True, exist_ok=True)
                    BUNDLED_ACCEL_NODE.write_bytes(data)
                    print(
                        f"[h3-setup] downloaded bundled node from GitHub: "
                        f"{BUNDLED_ACCEL_NODE}"
                    )
        except Exception as exc:
            print(
                f"[h3-setup] note: HTTPS download of bundled node failed: {exc}",
                flush=True,
            )

    if (
        not BUNDLED_ACCEL_NODE.is_file()
        and destination.is_file()
        and destination.stat().st_size > 1000
    ):
        print(f"[h3-setup] using existing {destination}")
        return

    if not BUNDLED_ACCEL_NODE.is_file():
        raise RuntimeError(
            f"Missing bundled H3 acceleration node: {BUNDLED_ACCEL_NODE}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BUNDLED_ACCEL_NODE, destination)
    for name in BUNDLED_NODE_PACKAGES:
        shutil.copytree(
            SCRIPT_DIR / "custom_nodes" / name,
            comfy / "custom_nodes" / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    print(f"[h3-setup] synced {destination}")


def sync_model_inventory(install_dir: Path, comfy: Path) -> None:
    manifest_path = install_dir / "h3_model_manifest.json"
    config_path = install_dir / "h3_models.json"

    # All models download on demand on first use; do not preload models at startup.
    config = sync_models(
        root=comfy / "models",
        manifest_path=manifest_path,
        log_prefix="[h3-setup]",
        model_keys=(),
    )
    write_json_atomic(config_path, config)


def ensure_root_entrypoints() -> None:
    required_paths = [
        SCRIPT_DIR / "gradio_app.py",
        SCRIPT_DIR / "h3_sources.py",
        SCRIPT_DIR / "h3_ui" / "__init__.py",
        SCRIPT_DIR / "h3_ui" / "application.py",
        SCRIPT_DIR / "h3_app" / "__init__.py",
        SCRIPT_DIR / "custom_nodes" / "H3Acceleration" / "__init__.py",
    ]
    if all(p.exists() for p in required_paths):
        return

    # Check for nested repository
    nested = SCRIPT_DIR / "minimax-h3"
    if (nested / "h3_ui" / "application.py").is_file():
        print(f"[h3-setup] found nested repository at {nested}; syncing modules", flush=True)
        for item in nested.iterdir():
            target = SCRIPT_DIR / item.name
            if not target.exists():
                try:
                    if item.is_dir():
                        shutil.copytree(item, target)
                    else:
                        shutil.copy2(item, target)
                except Exception:
                    pass

    if all(p.exists() for p in required_paths):
        return

    print("[h3-setup] Restoring missing repository modules...", flush=True)

    def missing_paths() -> list[str]:
        return [str(path.relative_to(SCRIPT_DIR)) for path in required_paths if not path.is_file()]

    try:
        run("git", "-C", str(SCRIPT_DIR), "checkout", "HEAD", "--", *missing_paths(), timeout=60)
    except Exception:
        pass
    if not missing_paths():
        print("[h3-setup] restored repository files via git")
        return

    for remote in ("origin", "https://github.com/keboqi/minimax-h3.git"):
        try:
            run("git", "-C", str(SCRIPT_DIR), "fetch", "--depth", "1", remote, "HEAD", timeout=60)
            run("git", "-C", str(SCRIPT_DIR), "checkout", "FETCH_HEAD", "--", *missing_paths(), timeout=60)
        except Exception:
            pass
        if not missing_paths():
            print("[h3-setup] restored repository files via git")
            return

    entrypoint = SCRIPT_DIR / "gradio_app.py"
    if not entrypoint.is_file():
        content = (
            '#!/usr/bin/env python3\n'
            '"""Launch H3, or expose its temporary compatibility API to existing callers."""\n\n'
            'from __future__ import annotations\n\n'
            'import sys\n'
            'from pathlib import Path\n\n'
            '_ROOT = Path(__file__).resolve().parent\n'
            'if str(_ROOT) not in sys.path:\n'
            '    sys.path.insert(0, str(_ROOT))\n\n'
            '_NESTED = _ROOT / "minimax-h3"\n'
            'if not (_ROOT / "h3_ui").is_dir() and (_NESTED / "h3_ui").is_dir() and str(_NESTED) not in sys.path:\n'
            '    sys.path.insert(0, str(_NESTED))\n\n'
            'try:\n'
            '    from h3_ui import application\n'
            'except ModuleNotFoundError:\n'
            '    if (_ROOT / "h3_ui" / "application.py").is_file():\n'
            '        raise\n'
            '    try:\n'
            '        import subprocess\n'
            '        subprocess.run(["git", "-C", str(_ROOT), "fetch", "--depth", "1", "https://github.com/keboqi/minimax-h3.git", "HEAD"], check=True, timeout=60, capture_output=True)\n'
            '        subprocess.run(["git", "-C", str(_ROOT), "checkout", "FETCH_HEAD", "--", "h3_ui/application.py"], check=True, timeout=60, capture_output=True)\n'
            '    except Exception:\n'
            '        pass\n'
            '    from h3_ui import application\n\n'
            'if __name__ == "__main__":\n'
            '    application.main()\n'
            'else:\n'
            '    sys.modules[__name__] = application\n'
        )
        try:
            entrypoint.write_text(content, encoding="utf-8")
            entrypoint.chmod(0o755)
            print(f"[h3-setup] created gradio_app.py shim: {entrypoint}")
        except Exception as exc:
            print(f"[h3-setup] note: could not write gradio_app.py: {exc}", flush=True)


# Official Google/Adobe Noto Sans CJK SC v2.004 (tag Sans2.004); provides Regular and Bold
# for the "Noto Sans CJK SC" family requested by h3_app/burned_subtitles.py without running
# apt-get update or unpacking the multi-script fonts-noto-cjk package.
CJK_FONT_REF = "523d033d6cb47f4a80c58a35753646f5c3608a78"
CJK_FONT_BASE_URL = (
    f"https://raw.githubusercontent.com/notofonts/noto-cjk/{CJK_FONT_REF}"
    "/Sans/OTF/SimplifiedChinese"
)
CJK_FONT_FILES = (
    ("NotoSansCJKsc-Regular.otf", "2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b"),
    ("NotoSansCJKsc-Bold.otf", "b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a"),
)


def _user_cjk_font_dir() -> Path:
    data_home = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(data_home).expanduser() if data_home else Path.home() / ".local" / "share"
    return base / "fonts" / "noto-cjk"


def _cjk_font_dir() -> Path:
    geteuid = getattr(os, "geteuid", None)
    if geteuid is not None and geteuid() == 0:
        return Path("/usr/local/share/fonts/noto-cjk")
    return _user_cjk_font_dir()


def _has_cjk_font(font_dir: Path) -> bool:
    if all(
        (font_dir / name).is_file() and (font_dir / name).stat().st_size > 0
        for name, _ in CJK_FONT_FILES
    ):
        return True
    if shutil.which("fc-list"):
        found = subprocess.run(
            ["fc-list", ":lang=zh", "family"],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=30,
        )
        if found.returncode == 0 and found.stdout.strip():
            return True
    return False


def _download_cjk_font_file(
    filename: str,
    expected_sha256: str,
    font_dir: Path,
    *,
    timeout: float = 60.0,
) -> Path:
    url = f"{CJK_FONT_BASE_URL}/{filename}"
    request = urllib.request.Request(url, headers={"User-Agent": "MiniMax-H3-Setup"})
    digest = hashlib.sha256()
    temp_path: Path | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=font_dir,
                prefix=f".{filename}.",
                suffix=".part",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                while True:
                    chunk = response.read(256 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    handle.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"Checksum mismatch for {filename}")
        os.chmod(temp_path, 0o644)
        return temp_path
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def ensure_cjk_font(font_dir: Path | None = None) -> None:
    """Install Noto Sans CJK SC on Linux when no Chinese font is present, for burned-in subtitles.

    Downloads only Regular and Bold OTFs directly from pinned Google Noto CJK releases instead
    of running apt-get update, so setup stays fast and never blocks system package installs.
    """
    if not sys.platform.startswith("linux"):
        return
    target_dir = font_dir or _cjk_font_dir()
    try:
        if _has_cjk_font(target_dir):
            return
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            if font_dir is not None:
                raise
            fallback_dir = _user_cjk_font_dir()
            if fallback_dir == target_dir:
                raise
            target_dir = fallback_dir
            if _has_cjk_font(target_dir):
                return
            target_dir.mkdir(parents=True, exist_ok=True)

        missing = [
            (name, digest)
            for name, digest in CJK_FONT_FILES
            if not ((target_dir / name).is_file() and (target_dir / name).stat().st_size > 0)
        ]
        if not missing:
            return

        print("[h3-setup] Installing Noto Sans CJK SC fonts for video subtitles", flush=True)
        started = time.monotonic()
        staged: dict[str, Path] = {}
        futures: dict = {}
        try:
            with ThreadPoolExecutor(max_workers=len(missing)) as pool:
                futures = {
                    pool.submit(_download_cjk_font_file, name, digest, target_dir): name
                    for name, digest in missing
                }
                for future, name in futures.items():
                    staged[name] = future.result()
            for name, temp_path in staged.items():
                temp_path.replace(target_dir / name)
        except Exception:
            for path in staged.values():
                path.unlink(missing_ok=True)
            for future in futures:
                if future.done() and not future.cancelled() and future.exception() is None:
                    future.result().unlink(missing_ok=True)
            raise

        if shutil.which("fc-cache"):
            subprocess.run(
                ["fc-cache", "-f", str(target_dir)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=False,
            )
        print(
            f"[h3-setup] Noto Sans CJK SC fonts ready ({target_dir}, {time.monotonic() - started:.1f}s)",
            flush=True,
        )
    except (OSError, ValueError, http.client.HTTPException, urllib.error.URLError, subprocess.SubprocessError) as exc:
        print(
            f"[h3-setup] Could not install CJK fonts ({exc}); Chinese video subtitles may show boxes",
            flush=True,
        )


_PLAYWRIGHT_HEADLESS_SHELL_GLOBS = (
    "chromium_headless_shell-{rev}/chrome-headless-shell-linux64/chrome-headless-shell",
    "chromium_headless_shell-{rev}/chrome-linux/headless_shell",
    "chromium_headless_shell-{rev}/chrome-headless-shell-mac-*/chrome-headless-shell",
    "chromium_headless_shell-{rev}/chrome-headless-shell-win64/chrome-headless-shell.exe",
)


def _playwright_headless_shell_revision() -> str | None:
    spec = importlib.util.find_spec("playwright")
    if spec is None or not spec.origin:
        return None
    browsers_json = Path(spec.origin).resolve().parent / "driver" / "package" / "browsers.json"
    try:
        data = json.loads(browsers_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for entry in data.get("browsers") or ():
        if isinstance(entry, dict) and entry.get("name") == "chromium-headless-shell" and entry.get("revision"):
            return str(entry["revision"])
    return None


def _has_playwright_chromium(browsers_dir: Path | None = None) -> bool:
    env_exe = os.environ.get("H3_BROWSER_EXECUTABLE", "").strip()
    if env_exe and Path(env_exe).is_file():
        return True
    roots: list[Path] = []
    if browsers_dir is not None:
        roots.append(browsers_dir)
    else:
        env_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
        if env_path and env_path != "0":
            roots.append(Path(env_path))
        if sys.platform.startswith("linux"):
            roots.append(Path("/opt/playwright"))
            if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
                roots.append(Path(xdg) / "ms-playwright")
            roots.append(Path.home() / ".cache" / "ms-playwright")
            roots.append(Path("/root/.cache/ms-playwright"))
        elif sys.platform == "darwin":
            roots.append(Path.home() / "Library" / "Caches" / "ms-playwright")
        elif sys.platform == "win32":
            if local := os.environ.get("LOCALAPPDATA", "").strip():
                roots.append(Path(local) / "ms-playwright")
            roots.append(Path.home() / "AppData" / "Local" / "ms-playwright")

    rev = _playwright_headless_shell_revision() or "*"
    for root in roots:
        try:
            if not root.is_dir():
                continue
        except OSError:
            continue
        for pattern in _PLAYWRIGHT_HEADLESS_SHELL_GLOBS:
            for candidate in root.glob(pattern.format(rev=rev)):
                try:
                    if candidate.is_file():
                        return True
                except OSError:
                    continue
    return False


def ensure_playwright_chromium(browsers_dir: Path | None = None) -> None:
    """Install Playwright's headless Chromium shell when Playwright is installed without a browser."""
    if os.environ.get("H3_INSTALL_PLAYWRIGHT_CHROMIUM", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    if importlib.util.find_spec("playwright") is None:
        return
    if _has_playwright_chromium(browsers_dir):
        return

    is_linux_root = (
        sys.platform.startswith("linux")
        and hasattr(os, "geteuid")
        and os.geteuid() == 0
        and bool(shutil.which("apt-get"))
    )
    if is_linux_root:
        commands = (
            [sys.executable, "-m", "playwright", "install", "--with-deps", "--only-shell", "chromium"],
            [sys.executable, "-m", "playwright", "install", "--only-shell", "chromium"],
        )
    else:
        commands = (
            [sys.executable, "-m", "playwright", "install", "--only-shell", "chromium"],
        )

    env = os.environ.copy()
    if browsers_dir is not None:
        env["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_dir)

    print("[h3-setup] Installing headless Chromium for Soundstage visual effects export", flush=True)
    started = time.monotonic()
    last_error: Exception | None = None
    for cmd in commands:
        try:
            subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                env=env,
                timeout=300,
                check=True,
            )
            print(
                f"[h3-setup] Headless Chromium ready ({time.monotonic() - started:.1f}s)",
                flush=True,
            )
            return
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = exc
    print(
        f"[h3-setup] Could not install Playwright Chromium ({last_error}); "
        "Soundstage Save to Media will retry on demand",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-dir", default="h3")
    parser.add_argument("--skip-env", action="store_true",
                        help="Compatibility flag; skipping setup requires a valid success record")
    parser.add_argument("--refresh", action="store_true",
                        help="Ignore the successful setup record and recheck sources/dependencies")
    parser.add_argument(
        "--prune-cache",
        action="store_true",
        help="Prune cached Hugging Face model downloads to free disk space and exit",
    )
    cjk_group = parser.add_mutually_exclusive_group()
    cjk_group.add_argument(
        "--cjk-font-only",
        action="store_true",
        help="Only install the Noto Sans CJK SC subtitle fonts on Linux and exit",
    )
    cjk_group.add_argument(
        "--skip-cjk-font",
        action="store_true",
        help="Skip CJK subtitle font installation",
    )
    args = parser.parse_args()

    if args.prune_cache:
        freed = prune_hf_cache(log_prefix="[h3-setup]")
        print(f"[h3-setup] Hugging Face cache pruned ({freed} bytes freed)")
        return

    if args.cjk_font_only:
        ensure_cjk_font()
        return

    if sys.version_info[:2] != (3, 12):
        parser.error(
            "H3 setup requires Python 3.12 for its pinned NumPy/SciPy and cp312 GPU wheels. "
            "Run bash run_h3.sh to provision an isolated Python 3.12 environment automatically."
        )

    ensure_root_entrypoints()
    if not args.skip_cjk_font:
        ensure_cjk_font()
    install_dir = Path(args.install_dir).expanduser().resolve()
    comfy = install_dir / "ComfyUI"
    install_dir.mkdir(parents=True, exist_ok=True)

    if not args.refresh and setup_is_current(install_dir):
        print("[h3-setup] Setup inputs, packages and source files are unchanged; reusing installation", flush=True)
        sync_model_inventory(install_dir, comfy)
        return
    # Never leave a previous success record after a failed or interrupted repair.
    (install_dir / ".setup-state.json").unlink(missing_ok=True)
    _SETUP_REPOSITORIES.clear()

    # A stale/missing record needs a full dependency check, even when an older
    # launcher passes --skip-env. Only a validated record can skip installation.
    install_environment(comfy)

    if not numpy_stack_matches():
        found = current_numpy_version()
        print(
            f"[h3-setup] Existing NumPy {found} is incompatible with "
            f"compiled extensions; restoring {NUMPY_VERSION}",
            flush=True,
        )
        install_pinned_numpy_stack()

    ensure_sageattention(install_dir)
    sync_external_nodes(
        comfy,
        install_requirements=True,
    )
    if not torch_stack_matches():
        install_pinned_torch_stack()
    if not numpy_stack_matches():
        install_pinned_numpy_stack()
    if not uses_pytorch_attention() or os.environ.get("H3_INSTALL_TENSORRT") == "1":
        ensure_tensorrt()
    else:
        print(
            f"[h3-setup] {gpu_profile().upper()}: deferring optional TensorRT install until TRT VAE is requested "
            "(set H3_INSTALL_TENSORRT=1 to preinstall)",
            flush=True,
        )
    install_bundled_nodes(comfy)
    sync_model_inventory(install_dir, comfy)
    record_setup_state(install_dir)


if __name__ == "__main__":
    main()
