#!/usr/bin/env python3
"""Build and verify the portable patched `sm_120` Tela `.tar.gz` artifact on Modal CPU.

Compiles `sfumato-ai/tela` at pinned `TELA_REF` with our `http.cpp` RAII `Grant` fix
inside `nvidia/cuda:13.0.2-devel-ubuntu22.04` (`glibc 2.35`, `gcc-13` / `g++-13`) with:
  - `-DCMAKE_CUDA_ARCHITECTURES=120` (`sm_120` RTX PRO 6000 only)
  - `-DCMAKE_CUDA_RUNTIME_LIBRARY=Static`
  - `-static-libstdc++ -static-libgcc`
  - `-DTELA_CODEC_GAZER_ROOT=...` (bundles patched FFmpeg 5.1 `libav{codec,format,util}.so*`)
  - `$ORIGIN/../lib` / `$ORIGIN` RPATHs and `strip --strip-unneeded`

Then verifies the archive inside a clean `ubuntu:22.04` container (Google Colab baseline:
no `/usr/local/cuda`, no `gcc-13`) and writes the deterministic `.tar.gz` to
`vendor/tela/tela-v0.6.1-patched-sm120-linux-x86_64.tar.gz`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if modal.is_local():
    from h3_requirements import TELA_PATCH_ID, TELA_REF, TELA_REPO, TELA_VERSION
else:
    TELA_VERSION = "v0.6.2"
    TELA_REPO = "https://github.com/sfumato-ai/tela.git"
    TELA_REF = "b714e2419016fe2b7475c354fcfda447cc5d67bd"
    TELA_PATCH_ID = "upstream-v0.6.2"

DEFAULT_OUTPUT_RELPATH = f"vendor/tela/tela-{TELA_VERSION}-sm120-linux-x86_64.tar.gz"

app = modal.App("h3-tela-artifact-builder")

builder_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .run_commands(
        "export DEBIAN_FRONTEND=noninteractive && "
        "apt-get update && "
        "apt-get install -y --no-install-recommends "
        "software-properties-common ca-certificates gnupg curl git patch patchelf make binutils pkg-config xz-utils file && "
        "add-apt-repository -y ppa:ubuntu-toolchain-r/test && "
        "apt-get update && "
        "apt-get install -y --no-install-recommends gcc-13 g++-13 && "
        "rm -rf /var/lib/apt/lists/*"
    )
    .uv_pip_install("cmake>=3.28", "ninja")
)

colab_verify_image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("binutils", "ca-certificates", "file")
    # Match Colab's `venv_h3` (Ubuntu 22.04 + Python 3.12 + torch==2.11.0+cu130, zero /usr/local/cuda toolkit).
    .uv_pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
)


def _apply_ref_grant_patch_text(text: str) -> str:
    patched_marker = "LoadedRefs loaded = load_render_refs(eager_refs, job.frames, ref_fps);"
    if patched_marker in text:
        return text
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
        raise RuntimeError("Expected ref_grant.back block not found in native/apps/tela/serve/http.cpp")
    return text.replace(target, replacement, 1)


@app.function(image=builder_image, cpu=16.0, memory=32768, timeout=1800)
def build_tela_tarball(repo_url: str, git_ref: str, version: str, patch_id: str):
    import shutil
    import subprocess
    from pathlib import Path

    work = Path("/tmp/tela-build")
    shutil.rmtree(work, ignore_errors=True)
    src = work / "src"
    cg_prefix = work / "codec_gazer"
    build_dir = work / "build"
    install_raw = work / "install_raw"
    stage_root = work / "stage"
    stage = stage_root / "tela"
    work.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"
    env["CC"] = "gcc-13"
    env["CXX"] = "g++-13"

    def run(cmd: list[str], *, cwd: Path | None = None) -> str:
        print(f"+ {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
            )
        return proc.stdout

    run(["git", "init", "-q", str(src)])
    run(["git", "-C", str(src), "remote", "add", "origin", repo_url])
    run(["git", "-C", str(src), "fetch", "--depth", "1", "origin", git_ref])
    run(["git", "-C", str(src), "checkout", "--detach", "FETCH_HEAD"])

    serve_cuda_cpp = src / "native" / "apps" / "tela" / "serve_cuda.cpp"
    http_cpp = src / "native" / "apps" / "tela" / "serve" / "http.cpp"
    if serve_cuda_cpp.is_file() and "reserve_and_back(" in serve_cuda_cpp.read_text(encoding="utf-8"):
        print("[tela-builder] Upstream serve_cuda.cpp already includes DecodedRefs::reserve_and_back; skipping legacy patch.", flush=True)
    elif http_cpp.is_file():
        http_cpp.write_text(_apply_ref_grant_patch_text(http_cpp.read_text(encoding="utf-8")), encoding="utf-8")
    else:
        raise RuntimeError(f"Neither {serve_cuda_cpp} (with reserve_and_back) nor {http_cpp} found.")

    # 1. Build patched FFmpeg 5.1 codec_gazer (`--ref-tokens codec`).
    cg_script = src / "scripts" / "build_codec_gazer.sh"
    if not cg_script.is_file():
        raise RuntimeError(f"Missing codec_gazer build script at {cg_script}")
    run(["bash", str(cg_script), str(cg_prefix)], cwd=src)

    # 2. Configure & build Tela sm_120 with static cudart + static libstdc++/libgcc.
    jobs = str(max(1, os.cpu_count() or 16))
    static_cxx_ldflags = "-static-libstdc++ -static-libgcc"
    run(
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            str(src / "native"),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_C_COMPILER=gcc-13",
            "-DCMAKE_CXX_COMPILER=g++-13",
            "-DCMAKE_CUDA_HOST_COMPILER=g++-13",
            "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc",
            "-DCMAKE_CUDA_ARCHITECTURES=120",
            "-DCMAKE_CUDA_RUNTIME_LIBRARY=Static",
            f"-DCMAKE_EXE_LINKER_FLAGS={static_cxx_ldflags}",
            f"-DCMAKE_SHARED_LINKER_FLAGS={static_cxx_ldflags}",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib",
            "-DTELA_TESTS=OFF",
            "-DTELA_ROOFLINE_BENCH=OFF",
            f"-DTELA_CODEC_GAZER_ROOT={cg_prefix}",
        ]
    )
    run(["cmake", "--build", str(build_dir), "--parallel", jobs])
    run(["cmake", "--install", str(build_dir), "--prefix", str(install_raw)])

    # 3. Assemble lean runtime tree (`bin/tela`, `lib/libtela_w4a4.so`, `lib/libav*.so*`, `assets`, `presets`).
    (stage / "bin").mkdir(parents=True, exist_ok=True)
    (stage / "lib").mkdir(parents=True, exist_ok=True)

    raw_bin = install_raw / "bin" / "tela"
    if not raw_bin.is_file():
        raise RuntimeError(f"Expected installed binary at {raw_bin}")
    shutil.copy2(raw_bin, stage / "bin" / "tela")
    (stage / "bin" / "tela").chmod(0o755)

    # Copy `libtela_w4a4.so*` (skipping the unused 61 MB C-ABI `libtela.so`) + codec_gazer `libav*.so*`.
    for search_dir in (install_raw / "lib", build_dir, cg_prefix / "lib"):
        if not search_dir.is_dir():
            continue
        for candidate in sorted(search_dir.iterdir()):
            name = candidate.name
            if name.startswith("libtela_w4a4.so") or name.startswith(("libavcodec.so", "libavformat.so", "libavutil.so")):
                dest = stage / "lib" / name
                if dest.exists() or dest.is_symlink():
                    continue
                if candidate.is_symlink():
                    dest.symlink_to(os.readlink(candidate))
                elif candidate.is_file():
                    shutil.copy2(candidate, dest)

    for folder_name in ("assets", "presets"):
        src_folder = install_raw / folder_name
        if not src_folder.is_dir():
            src_folder = src / "native" / folder_name
        if src_folder.is_dir():
            shutil.copytree(src_folder, stage / folder_name, dirs_exist_ok=True)

    # Set self-relocatable RPATHs (`$ORIGIN/../lib` on bin/tela, `$ORIGIN` on lib/*.so*) and strip debug bloat.
    run(["patchelf", "--set-rpath", "$ORIGIN/../lib", str(stage / "bin" / "tela")])
    so_targets = [
        p for p in (stage / "lib").iterdir() if p.is_file() and not p.is_symlink()
    ]
    for so_file in so_targets:
        run(["patchelf", "--set-rpath", "$ORIGIN", str(so_file)])

    elf_targets = [stage / "bin" / "tela"] + so_targets
    for elf in elf_targets:
        run(["strip", "--strip-unneeded", str(elf)])

    # Record build provenance inside the archive.
    build_meta = {
        "version": version,
        "repo": repo_url,
        "git_ref": git_ref,
        "patch_id": patch_id,
        "cuda_arch": "sm_120",
        "cuda_toolkit": "13.0.2",
        "base_distro": "ubuntu-22.04",
        "max_glibc": "2.35",
    }
    (stage / "BUILD_INFO.json").write_text(json.dumps(build_meta, indent=2) + "\n", encoding="utf-8")

    # 4. Audit ELF NEEDED entries & GLIBC symbol floor.
    allowed_needed = {
        "libavformat.so.59",
        "libavcodec.so.59",
        "libavutil.so.57",
        "libtela_w4a4.so",
        "libcudart.so.13",
        "libcublasLt.so.13",
        "libcublas.so.13",
        "libcuda.so.1",
        "libm.so.6",
        "libc.so.6",
        "libpthread.so.0",
        "libdl.so.2",
        "librt.so.1",
        "ld-linux-x86-64.so.2",
    }
    needed_by_file: dict[str, list[str]] = {}
    max_glibc_seen = (2, 0)
    for elf in elf_targets:
        dyn = run(["readelf", "-d", str(elf)])
        needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dyn)
        needed_by_file[elf.name] = needed
        for forbidden in ("libstdc++.so", "libgcc_s.so"):
            if any(lib.startswith(forbidden) for lib in needed):
                raise RuntimeError(f"{elf.name} unexpectedly linked dynamically to {forbidden}: {needed}")
        unexpected = [lib for lib in needed if lib not in allowed_needed]
        if unexpected:
            raise RuntimeError(f"{elf.name} has unexpected NEEDED libraries {unexpected} (full: {needed})")
        syms = run(["objdump", "-T", str(elf)])
        for maj_s, min_s in re.findall(r"GLIBC_(\d+)\.(\d+)", syms):
            ver = (int(maj_s), int(min_s))
            if ver > max_glibc_seen:
                max_glibc_seen = ver
    if max_glibc_seen > (2, 35):
        raise RuntimeError(f"GLIBC symbol version {max_glibc_seen} exceeds Ubuntu 22.04 floor (2.35)")

    version_out = run([str(stage / "bin" / "tela"), "version"]).strip()

    # 5. Deterministic `.tar.gz` archive.
    tarball = work / "tela-artifact.tar.gz"
    subprocess.run(
        [
            "tar",
            "--sort=name",
            "--mtime=UTC 2026-01-01",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "-I",
            "gzip -9 -n",
            "-C",
            str(stage_root),
            "-cf",
            str(tarball),
            "tela",
        ],
        check=True,
        env=env,
    )
    payload = tarball.read_bytes()
    uncompressed_bytes = sum(
        p.stat().st_size for p in stage.rglob("*") if p.is_file() and not p.is_symlink()
    )
    print("[tela-builder] Verifying inside clean Ubuntu 22.04 container (cloud-to-cloud)...", flush=True)
    verify_report = verify_in_clean_ubuntu2204.remote(payload)
    report = {
        **build_meta,
        "tela_version_output": version_out,
        "needed": needed_by_file,
        "max_glibc_detected": f"{max_glibc_seen[0]}.{max_glibc_seen[1]}",
        "staged_files": sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file() or p.is_symlink()),
        "uncompressed_bytes": uncompressed_bytes,
        "compressed_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        **verify_report,
    }
    # Stream in <=1 MiB gRPC chunks so local HTTP proxies without `aiohttp-socks` never trigger `blob_download`.
    yield json.dumps(report).encode("utf-8")
    chunk_size = 1024 * 1024
    for offset in range(0, len(payload), chunk_size):
        yield payload[offset : offset + chunk_size]


@app.function(image=colab_verify_image, cpu=2.0, memory=4096, timeout=300)
def verify_in_clean_ubuntu2204(tarball_bytes: bytes) -> dict:
    """Verify the tarball runs on bare Ubuntu 22.04 (Colab baseline: no /usr/local/cuda, no gcc-13)."""
    import site
    import subprocess
    import tarfile
    from io import BytesIO
    from pathlib import Path

    root = Path("/tmp/colab-check")
    if root.exists():
        import shutil

        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=BytesIO(tarball_bytes), mode="r:gz") as tf:
        tf.extractall(root, filter="data")

    binary = root / "tela" / "bin" / "tela"
    w4a4 = root / "tela" / "lib" / "libtela_w4a4.so"
    assert binary.is_file(), f"Missing {binary}"
    assert w4a4.is_file(), f"Missing {w4a4}"

    # 1. Test completely bare (only `tela/lib` via $ORIGIN/../lib RPATH — no LD_LIBRARY_PATH at all!).
    bare_ldd = subprocess.run(["ldd", str(binary)], text=True, capture_output=True, check=True).stdout
    bare_w4a4_ldd = subprocess.run(["ldd", str(w4a4)], text=True, capture_output=True, check=True).stdout
    bare_missing = [
        line.strip()
        for line in (bare_ldd + "\n" + bare_w4a4_ldd).splitlines()
        if "not found" in line
    ]

    # 2. Symlink CUDA 13 user-space libraries (`libcudart.so.13`, `libcublasLt.so.13`, `libcublas.so.13`)
    # from PyTorch cu130's `site-packages/nvidia/**/lib` (`nvidia/cu13/lib` in CUDA 13 wheels) into `tela/lib/`
    # and verify `bin/tela` runs with ZERO `LD_LIBRARY_PATH` (via `$ORIGIN/../lib` RPATH alone) on clean Ubuntu 22.04!
    linked_cuda_libs: list[str] = []
    search_roots = [Path(sp) / "nvidia" for sp in (*site.getsitepackages(), site.getusersitepackages())]
    search_roots.append(Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia")
    wanted_prefixes = ("libcudart.so", "libcublasLt.so", "libcublas.so", "libnvJitLink.so")
    for nv_root in search_roots:
        if not nv_root.is_dir():
            continue
        for candidate in sorted(nv_root.rglob("lib*.so*")):
            if not candidate.name.startswith(wanted_prefixes):
                continue
            dest = root / "tela" / "lib" / candidate.name
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(candidate.resolve())
                linked_cuda_libs.append(str(candidate))

    clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    rpath_ldd = subprocess.run(["ldd", str(binary)], env=clean_env, text=True, capture_output=True, check=True).stdout
    rpath_w4a4_ldd = subprocess.run(["ldd", str(w4a4)], env=clean_env, text=True, capture_output=True, check=True).stdout
    env_missing = [
        line.strip()
        for line in (rpath_ldd + "\n" + rpath_w4a4_ldd).splitlines()
        if "not found" in line
    ]
    if env_missing:
        raise RuntimeError(f"Unresolved shared libraries on Ubuntu 22.04: {env_missing}\n{rpath_ldd}\n{rpath_w4a4_ldd}")

    ver = subprocess.run([str(binary), "version"], env=clean_env, text=True, capture_output=True, check=True).stdout.strip()
    serve_help = subprocess.run(
        [str(binary), "serve", "--help"], env=clean_env, text=True, capture_output=True, check=True
    ).stdout
    assert "--start-free" in serve_help, "Expected --start-free in `tela serve --help`"

    return {
        "ubuntu_2204_bare_missing_before_cuda_symlinks": bare_missing,
        "ubuntu_2204_linked_cuda_libs": linked_cuda_libs,
        "ubuntu_2204_rpath_only_missing": env_missing,
        "ubuntu_2204_version": ver,
    }


def _load_dotenv_profile() -> str | None:
    dotenv = REPO_ROOT / ".env"
    if not dotenv.is_file():
        return None
    for raw in dotenv.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "MODAL_PROFILE":
            val = v.strip().strip('"').strip("'")
            if val:
                return val
    return None


@app.local_entrypoint()
def main(output: str = DEFAULT_OUTPUT_RELPATH) -> None:
    out_path = Path(output)
    if not out_path.is_absolute():
        out_path = (REPO_ROOT / out_path).resolve()
    print(f"[tela-builder] Building patched Tela {TELA_VERSION} ({TELA_REF[:12]}) for sm_120 on Ubuntu 22.04...")
    stream = build_tela_tarball.remote_gen(TELA_REPO, TELA_REF, TELA_VERSION, TELA_PATCH_ID)
    header_bytes = next(stream)
    report = json.loads(header_bytes.decode("utf-8"))
    chunks = bytearray()
    for part in stream:
        chunks.extend(part)
    payload = bytes(chunks)
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != report["sha256"] or len(payload) != report["compressed_bytes"]:
        raise RuntimeError(
            f"Streamed archive checksum mismatch: expected {report['sha256']} ({report['compressed_bytes']} B), "
            f"got {actual_sha256} ({len(payload)} B)"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    summary = {**report, "output_path": str(out_path)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build portable sm_120 Tela artifact via Modal CPU.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_RELPATH)
    parser.add_argument("--profile", default="")
    cli_args = parser.parse_args()
    env = dict(os.environ)
    prof = cli_args.profile.strip() or env.get("MODAL_PROFILE", "").strip() or (_load_dotenv_profile() or "")
    if prof:
        env["MODAL_PROFILE"] = prof
    cmd = [sys.executable, "-m", "modal", "run", str(Path(__file__).resolve()), "--output", cli_args.output]
    raise SystemExit(subprocess.call(cmd, env=env))
