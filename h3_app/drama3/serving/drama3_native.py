"""Fast-startup single-process Native `drama3-serve` launcher (`dangvansam/drama-3-nvfp4` default).

Modeled after `zonos3_native.py`:
1. Pure-filesystem local checkpoint resolution (`HF_HUB_OFFLINE=1` before `import torch`).
2. `mincore(2)` OS page-cache residency probe + two-stage `Drama3ColdPrefetcher` launched at
   `t = 0.000s` before `import torch` (24 threads warming `hot_files.json` `.so`/`.pyc` and
   `TRITON_CACHE_DIR` / `CUDA_CACHE_PATH`, then 8 threads warming front safetensors shards).
3. Zero-page-fault contiguous-slab `Drama3NativeEngine` with persistent folded Modded-DAC codec,
   SHA-256 reference-code cache, post-reference `VoicePrefixCache`, and bucketed CUDA graphs.
4. OpenAI-compatible FastAPI HTTP endpoints (`GET /health`, `GET /v1/models`, `POST /v1/audio/speech`).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import concurrent.futures
import ctypes
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Any

DEFAULT_DRAMA3_NATIVE_MODEL = "dangvansam/drama-3-nvfp4"
DEFAULT_DRAMA3_NATIVE_PORT = 8097
HOT_FILES_MANIFEST = "drama3_hot_files.json"
NO_AUDIO_FRAMES = "generated no audio frames"


def _hf_hub_dirs() -> list[Path]:
    dirs: list[Path] = []
    d3_cache = os.environ.get("H3_DRAMA3_CACHE", "").strip()
    if d3_cache:
        dirs.append(Path(d3_cache).expanduser() / "hf_hub")
    for key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        raw = os.environ.get(key, "").strip()
        if raw:
            dirs.append(Path(raw).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        dirs.append(Path(hf_home).expanduser() / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    deduped: list[Path] = []
    for d in dirs:
        if d not in deduped:
            deduped.append(d)
    return deduped


def is_complete_drama3_dir(folder: Path) -> bool:
    """True when ``folder`` holds all required Drama 3 config, tokenizer, codec, and safetensors shards."""
    if not folder.is_dir():
        return False
    for req in ("config.json", "tokenizer.json", "codec.pth"):
        if not (folder / req).is_file():
            return False
    index_file = folder / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            wm = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map") or {}
            shards = set(wm.values())
            if not shards:
                return False
            return all((folder / shard).is_file() for shard in shards)
        except (OSError, ValueError, TypeError):
            return False
    return (folder / "model.safetensors").is_file()


def resolve_cached_drama3_dir(
    model_path_or_repo: str | Path,
    *,
    extra_roots: tuple[Path, ...] = (),
) -> Path | None:
    """Resolve a complete local Drama 3 checkpoint directory without importing `huggingface_hub`."""
    raw = str(model_path_or_repo or "").strip()
    if not raw:
        return None
    direct = Path(raw).expanduser()
    if is_complete_drama3_dir(direct):
        return direct.resolve()
    if "/" not in raw:
        return None

    prefix = raw.replace("/", "--") + "--"
    for root in extra_roots:
        if not root.is_dir():
            continue
        try:
            matches = sorted(
                (p for p in root.iterdir() if p.name.startswith(prefix) and is_complete_drama3_dir(p)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0].resolve()
        except OSError:
            pass

    slug = "models--" + raw.replace("/", "--")
    for hub in _hf_hub_dirs():
        repo_dir = hub / slug
        if not repo_dir.is_dir():
            continue
        candidates: list[Path] = []
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                sha = ref_main.read_text(encoding="utf-8").strip()
                if sha:
                    candidates.append(repo_dir / "snapshots" / sha)
            except OSError:
                pass
        snaps = repo_dir / "snapshots"
        if snaps.is_dir():
            try:
                for child in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    if child not in candidates:
                        candidates.append(child)
            except OSError:
                pass
        for cand in candidates:
            if is_complete_drama3_dir(cand):
                return cand.resolve()
    return None


def is_file_page_cached(path: str | Path, *, threshold: float = 0.75) -> bool:
    """Fast Linux `mincore(2)` check (~30 us) returning True when ``path`` is resident in OS page cache."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        rp = os.path.realpath(path)
        size = os.path.getsize(rp)
        page_size = os.sysconf("SC_PAGESIZE")
    except (OSError, ValueError, AttributeError):
        return False
    if size < page_size:
        return True
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
        libc.mmap.restype = ctypes.c_void_p
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munmap.restype = ctypes.c_int
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
        libc.mincore.restype = ctypes.c_int
    except OSError:
        return False

    map_failed = ctypes.c_void_p(-1).value
    window = min(size, 4 << 20)
    samples = 8
    step = max(page_size, ((size - window) // max(1, samples - 1)) // page_size * page_size)
    offsets = sorted({min((i * step) // page_size * page_size, (size - page_size) // page_size * page_size) for i in range(samples)})

    resident = 0
    total = 0
    fd = -1
    try:
        fd = os.open(rp, os.O_RDONLY)
        for off in offsets:
            span = min(window, size - off)
            if span <= 0:
                continue
            n_pages = (span + page_size - 1) // page_size
            vec = (ctypes.c_ubyte * n_pages)()
            addr = libc.mmap(None, span, 1, 1, fd, off)
            if addr is None or addr == map_failed:
                return False
            try:
                if libc.mincore(ctypes.c_void_p(addr), span, vec) != 0:
                    return False
                resident += sum(b & 1 for b in vec)
                total += n_pages
            finally:
                libc.munmap(ctypes.c_void_p(addr), span)
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    return total > 0 and (resident / float(total)) >= threshold


def collect_hot_runtime_files() -> list[list[Any]]:
    """Collect `[path, size_bytes]` of mapped `.so` libraries in `/proc/self/maps` and loaded `.pyc` modules."""
    found: set[str] = set()
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        try:
            for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                p = parts[5].strip()
                if not p.startswith("/") or p.endswith((" (deleted)", ".safetensors", ".pth")):
                    continue
                if p.startswith(("/dev/", "/proc/", "/sys/")):
                    continue
                if os.path.isfile(p):
                    found.add(p)
        except OSError:
            pass

    for mod in list(sys.modules.values()):
        for attr in ("__cached__", "__file__"):
            raw = getattr(mod, attr, None)
            if isinstance(raw, str) and raw.startswith("/") and os.path.isfile(raw):
                found.add(raw)
                break

    sized: list[tuple[str, int]] = []
    for p in found:
        try:
            sz = os.path.getsize(p)
            if sz > 0:
                sized.append((p, sz))
        except OSError:
            pass
    sized.sort(key=lambda item: (-item[1], item[0]))
    return [[p, sz] for p, sz in sized]


def save_hot_files_manifest(cache_root: Path | None) -> Path | None:
    if cache_root is None:
        return None
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        files = collect_hot_runtime_files()
        if not files:
            return None
        dest = cache_root / HOT_FILES_MANIFEST
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_root), prefix=".drama3_hot_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump({"version": 1, "python": sys.executable, "files": files}, fp)
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, dest)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        return dest
    except OSError:
        return None


def _effective_cpu_count() -> int:
    """Detect effective container vCPU quota (cgroup v2/v1) so `cpu=1` containers aren't oversubscribed."""
    host = os.cpu_count() or 4
    for quota_p, period_p in (
        (Path("/sys/fs/cgroup/cpu.max"), None),
        (Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")),
    ):
        try:
            if period_p is None and quota_p.is_file():
                parts = quota_p.read_text(encoding="utf-8").strip().split()
                if len(parts) == 2 and parts[0] != "max":
                    q, p = int(parts[0]), int(parts[1])
                    if q > 0 and p > 0:
                        return max(1, min(host, (q + p - 1) // p))
            elif period_p is not None and quota_p.is_file() and period_p.is_file():
                q = int(quota_p.read_text(encoding="utf-8").strip())
                p = int(period_p.read_text(encoding="utf-8").strip())
                if q > 0 and p > 0:
                    return max(1, min(host, (q + p - 1) // p))
        except (OSError, ValueError):
            pass
    return host


def _default_stage1_workers() -> int:
    # Modal allows containers to burst CPU freely even when `cpu=1` soft reservation is set.
    if os.environ.get("H3_MODAL_COMMIT_VOLUME", "").strip():
        return 24
    cpus = _effective_cpu_count()
    return min(24, max(2, cpus * 2))


def _discover_fallback_hot_files() -> list[str]:
    """Discover hot runtime `.so`/`.pyc` files on first boot before `drama3_hot_files.json` exists.

    Deliberately skips heavy unused libraries (`cudnn`, `cusolver`, `cufft`, `nccl` > 1.1 GiB)
    so Stage-1 prefetching only warms libraries `drama3-serve` actually loads!
    """
    exe = Path(os.path.abspath(sys.executable))
    roots = {exe.parent.parent / "lib"}
    try:
        roots.add(Path(sys.prefix) / "lib")
    except OSError:
        pass
    hot_nv = ("cublas", "cuda_runtime", "cuda_nvrtc", "nvjitlink", "curand", "cuda_cupti")
    candidates: list[str] = []
    for lib_root in roots:
        if not lib_root.is_dir():
            continue
        for sp in lib_root.glob("python*/site-packages"):
            for sub in (
                sp / "torch" / "lib",
                sp / "triton",
                sp / "safetensors",
                sp / "tokenizers",
                sp / "fastapi",
                sp / "starlette",
                sp / "uvicorn",
                sp / "pydantic",
                sp / "pydantic_core",
            ):
                if sub.is_dir():
                    for root, _, names in os.walk(sub):
                        for n in names:
                            if n.endswith(("libtorch_cuda.so", "libtorch_cpu.so", "libtorch.so", "libtorch_python.so", "libc10.so", "libc10_cuda.so")) or (
                                sub.name != "lib" and (n.endswith((".so", ".pyc")) or ".so." in n)
                            ):
                                candidates.append(os.path.join(root, n))
            nv_dir = sp / "nvidia"
            if nv_dir.is_dir():
                for pkg in nv_dir.iterdir():
                    if any(tok in pkg.name for tok in hot_nv):
                        for root, _, names in os.walk(pkg):
                            for n in names:
                                if n.endswith(".so") or ".so." in n:
                                    candidates.append(os.path.join(root, n))
    return candidates


def _is_runtime_page_cached() -> bool:
    """Check in ~30 us whether `libtorch_cpu.so` is already resident (e.g. Modal ComfyUI snapshot restore)."""
    exe = Path(os.path.abspath(sys.executable))
    for lib_root in (exe.parent.parent / "lib", Path(sys.prefix) / "lib"):
        if not lib_root.is_dir():
            continue
        for cand in lib_root.glob("python*/site-packages/torch/lib/libtorch_cpu.so"):
            if cand.is_file():
                return is_file_page_cached(cand)
    return False


class Drama3ColdPrefetcher:
    """Pre-import cache warmer for compiled Triton/CUDA kernels and hot runtime `.so`/`.pyc` files.

    On Modal (`/data` Volume separate from container rootfs `/usr/local`), once Stage 1 finishes
    warming runtime libraries, up to `stage2_workers` threads also pre-warm the front of each
    safetensors shard on `/data` during `import torch`, stopping immediately (`wait=False`) as soon
    as `Drama3NativeEngine.load()` begins multi-shard direct-to-VRAM streaming.
    """

    def __init__(
        self,
        model_dir: Path,
        cache_dir: Path | None,
        *,
        compile_cache_dir: Path | None = None,
        stage1_workers: int | None = None,
        stage2_workers: int = 8,
    ) -> None:
        if stage1_workers is None:
            stage1_workers = _default_stage1_workers()
        if compile_cache_dir is None:
            raw_cc = os.environ.get("H3_DRAMA3_COMPILE_CACHE", "").strip()
            compile_cache_dir = Path(raw_cc).expanduser() if raw_cc else cache_dir
        self.stop_event = threading.Event()
        self.stage1_bytes = 0
        self.stage2_bytes = 0
        self._lock = threading.Lock()
        self._has_preadv = hasattr(os, "preadv")
        is_modal = bool(os.environ.get("H3_MODAL_COMMIT_VOLUME", "").strip())

        hot_entries: list[tuple[str, int]] = []
        seen: set[str] = set()
        for env_key in ("TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR"):
            raw = os.environ.get(env_key, "").strip()
            if raw and os.path.isdir(raw):
                for root, _, names in os.walk(raw):
                    for n in names:
                        p = os.path.join(root, n)
                        if p not in seen:
                            seen.add(p)
                            hot_entries.append((p, -1))

        if cache_dir is not None and (cache_dir / "ref_codes").is_dir():
            for ref_pt in sorted((cache_dir / "ref_codes").glob("*.pt")):
                p = str(ref_pt)
                if p not in seen:
                    seen.add(p)
                    hot_entries.append((p, -1))

        loaded_manifest = False
        runtime_cached = _is_runtime_page_cached()
        if not runtime_cached and (is_modal or _effective_cpu_count() >= 4):
            for mdir in (compile_cache_dir, cache_dir):
                if mdir is None:
                    continue
                mpath = mdir / HOT_FILES_MANIFEST
                if not mpath.is_file():
                    continue
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    recorded_py = str(data.get("python") or "").strip()
                    if recorded_py and os.path.abspath(recorded_py) != os.path.abspath(sys.executable):
                        continue
                    for item in data.get("files") or ():
                        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str):
                            if item[0] not in seen:
                                seen.add(item[0])
                                hot_entries.append((item[0], int(item[1])))
                    loaded_manifest = True
                    break
                except (OSError, ValueError, TypeError):
                    pass
            if not loaded_manifest:
                for p in _discover_fallback_hot_files():
                    if p not in seen:
                        seen.add(p)
                        hot_entries.append((p, -1))

        hot_chunk = 8 << 20
        self._stage1_queue: collections.deque[tuple[str, int, int]] = collections.deque()
        for p, sz in hot_entries:
            if sz < 0:
                self._stage1_queue.append((p, 0, -1))
            elif sz > 0:
                for off in range(0, sz, hot_chunk):
                    self._stage1_queue.append((p, off, min(hot_chunk, sz - off)))

        self._stage2_queue: collections.deque[tuple[str, int, int]] = collections.deque()
        # On Modal (`/data` FUSE separate from `/usr/local` rootfs), pre-warm the front of each `/data`
        # shard once Stage 1 drains so `/data` FUSE connections & block caches are hot before `Engine.load`.
        if is_modal and stage2_workers > 0 and model_dir.is_dir():
            weight_chunk = 16 << 20
            front_cap = 256 << 20
            front_files: list[Path] = [model_dir / "config.json", model_dir / "tokenizer.json", model_dir / "model.safetensors.index.json"]
            if cache_dir is not None and cache_dir.is_dir():
                front_files.extend(sorted(cache_dir.glob("codec_folded_*.safetensors")))
            front_files.extend(sorted(model_dir.glob("model*.safetensors")))
            for wp in front_files:
                if not wp.is_file():
                    continue
                rp = os.path.realpath(wp)
                try:
                    sz = min(os.path.getsize(rp), front_cap)
                except OSError:
                    continue
                for off in range(0, sz, weight_chunk):
                    self._stage2_queue.append((rp, off, min(weight_chunk, sz - off)))

        self._stage2_slots = threading.Semaphore(max(1, stage2_workers))
        self._run_stage2 = bool(self._stage2_queue)
        total_items = len(self._stage1_queue) + len(self._stage2_queue)
        workers = min(stage1_workers, max(1, total_items))
        if total_items > 0:
            self._pool: concurrent.futures.ThreadPoolExecutor | None = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="drama3-ra"
            )
            self._futures = [self._pool.submit(self._worker, 16 << 20) for _ in range(workers)]
        else:
            self._pool = None
            self._futures = []

    def _worker(self, max_buf: int) -> None:
        if not self._has_preadv:
            return
        buf = bytearray(max_buf)
        mv = memoryview(buf)
        open_fds: dict[str, int] = {}

        def _read_slice(path: str, off: int, n: int) -> int:
            fd = open_fds.get(path)
            if fd is None:
                if len(open_fds) >= 32:
                    old_k, old_fd = next(iter(open_fds.items()))
                    open_fds.pop(old_k, None)
                    try:
                        os.close(old_fd)
                    except OSError:
                        pass
                fd = os.open(path, os.O_RDONLY)
                open_fds[path] = fd
            if n < 0:
                total = 0
                cur = off
                while not self.stop_event.is_set():
                    got = os.preadv(fd, [mv], cur)
                    if got <= 0:
                        break
                    total += got
                    cur += got
                return total
            return os.preadv(fd, [mv[:n]], off)

        try:
            while not self.stop_event.is_set():
                try:
                    p, off, n = self._stage1_queue.popleft()
                except IndexError:
                    break
                try:
                    got = _read_slice(p, off, n)
                    if got > 0:
                        with self._lock:
                            self.stage1_bytes += got
                except OSError:
                    pass

            if not self._run_stage2 or self.stop_event.is_set() or not self._stage2_slots.acquire(blocking=False):
                return
            try:
                while not self.stop_event.is_set():
                    try:
                        rp, off, n = self._stage2_queue.popleft()
                    except IndexError:
                        break
                    try:
                        got = _read_slice(rp, off, n)
                        if got > 0:
                            with self._lock:
                                self.stage2_bytes += got
                    except OSError:
                        pass
            finally:
                self._stage2_slots.release()
        finally:
            for fd in open_fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass

    def stop(self) -> tuple[float, float]:
        self.stop_event.set()
        self._stage1_queue.clear()
        self._stage2_queue.clear()
        if self._pool is not None:
            # Never block engine weight loading waiting on background readahead RPCs.
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        gib = float(1 << 30)
        return (self.stage1_bytes / gib, self.stage2_bytes / gib)


# ---------------------------------------------------------------------------
# OpenAI-Compatible FastAPI App (`/health`, `/v1/models`, `/v1/audio/speech`)
# ---------------------------------------------------------------------------


def _decode_inline_audio_field(raw_audio: str) -> bytes:
    text = str(raw_audio or "").strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    return base64.b64decode(text)


def _float_wav_to_pcm16_bytes(float_wav: bytes) -> bytes:
    import numpy as np

    if len(float_wav) <= 44:
        return b""
    samples = np.frombuffer(float_wav[44:], dtype="<f4")
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def build_drama3_app(
    engine,
    *,
    model_id: str = DEFAULT_DRAMA3_NATIVE_MODEL,
    allowed_media_dir: Path | None = None,
):
    from fastapi import Body, FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    globals()["Request"] = Request

    if __package__:
        from .drama3_engine import EngineOverloadedError
    else:
        from h3_app.drama3.serving.drama3_engine import EngineOverloadedError

    app = FastAPI(title="drama3-serve", docs_url=None, redoc_url=None)
    resolved_media_root = allowed_media_dir.resolve() if allowed_media_dir is not None else None

    @app.get("/health")
    def health():
        info = {
            "status": "ok",
            "engine": "drama3-serve",
            "model": model_id,
            "quantization": engine.cfg.quant_kind,
            "max_streams": engine.max_streams,
        }
        if hasattr(engine, "stats"):
            info.update(engine.stats())
        return info

    @app.get("/v1/models")
    def list_models():
        models = [{"id": model_id, "object": "model", "owned_by": "drama3-serve"}]
        if model_id != "fishaudio/drama-3":
            models.append({"id": "fishaudio/drama-3", "object": "model", "owned_by": "drama3-serve"})
        return {"object": "list", "data": models}

    @app.post("/v1/audio/speech")
    async def create_speech(request: Request, body: dict[str, Any] = Body(...)):
        text = str(body.get("input") or "")
        if not text.strip():
            return JSONResponse(status_code=400, content={"error": {"message": "input text must not be empty"}})

        raw_refs = body.get("references") or []
        if not isinstance(raw_refs, list):
            return JSONResponse(status_code=400, content={"error": {"message": "references must be a list"}})

        parsed_refs: list[tuple[Path | bytes, str]] = []
        for idx, item in enumerate(raw_refs):
            if not isinstance(item, dict):
                return JSONResponse(status_code=400, content={"error": {"message": f"references[{idx}] must be an object"}})
            transcript = str(item.get("text") or "").strip()
            if not transcript:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"references[{idx}].text must not be empty"}},
                )
            if item.get("audio_path"):
                ref_path = Path(str(item["audio_path"])).resolve()
                if resolved_media_root is not None and not ref_path.is_relative_to(resolved_media_root):
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"references[{idx}].audio_path is outside allowed_media_dir"}},
                    )
                if not ref_path.is_file():
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"Reference audio file not found: {ref_path}"}},
                    )
                parsed_refs.append((ref_path, transcript))
            elif item.get("audio"):
                try:
                    parsed_refs.append((_decode_inline_audio_field(str(item["audio"])), transcript))
                except Exception as exc:
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"Invalid base64 audio in references[{idx}]: {exc}"}},
                    )
            else:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"references[{idx}] requires audio_path or audio"}},
                )

        try:
            max_new_tokens = int(body.get("max_new_tokens") or 2048)
            temperature = float(body.get("temperature", 1.0))
            top_p = float(body.get("top_p", 0.9))
            top_k = int(body.get("top_k", 0))
            raw_seed = body.get("seed")
            seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
        except (TypeError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"error": {"message": f"Invalid sampling parameter: {exc}"}})

        if top_k >= (1 << 29):
            top_k = 0
        resp_fmt = str(body.get("response_format") or "wav").strip().lower()

        cancel_ev = threading.Event()

        disconnected = False
        async def _watch_disconnect() -> None:
            nonlocal disconnected
            while not cancel_ev.is_set():
                try:
                    if await request.is_disconnected():
                        disconnected = True
                        cancel_ev.set()
                        return
                except Exception:
                    return
                await asyncio.sleep(0.25)

        watcher = asyncio.create_task(_watch_disconnect())
        try:
            wav_bytes = await asyncio.to_thread(
                engine.synthesize_wav,
                text=text,
                references=parsed_refs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                cancel_event=cancel_ev,
            )
        except asyncio.CancelledError:
            cancel_ev.set()
            raise
        except EngineOverloadedError as exc:
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "2"},
                content={"error": {"message": str(exc)}},
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
        finally:
            cancel_ev.set()
            watcher.cancel()

        if disconnected:
            return Response(content=b"", status_code=499)

        if not wav_bytes:
            return JSONResponse(
                status_code=500,
                content={"error": {"message": f"Drama 3 {NO_AUDIO_FRAMES} for request"}},
            )
        if resp_fmt == "pcm":
            return Response(content=_float_wav_to_pcm16_bytes(wav_bytes), media_type="audio/pcm")
        return Response(content=wav_bytes, media_type="audio/wav")

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native fast-startup Drama 3 TTS server (drama3-serve)")
    parser.add_argument("--model-path", required=True, help="Local Drama 3 checkpoint folder or cached HF repo ID")
    parser.add_argument("--model-id", default=DEFAULT_DRAMA3_NATIVE_MODEL, help="Served model ID for /v1/models")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_DRAMA3_NATIVE_PORT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-streams", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--prefix-cache-entries", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--allowed-media-dir", type=Path, default=None)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    return parser.parse_args(argv)


def _peek_cli_arg(argv: list[str], flag: str, default: str = "") -> str:
    val = default
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            val = argv[i + 1]
            i += 2
            continue
        if tok.startswith(flag + "="):
            val = tok.split("=", 1)[1]
        i += 1
    return val


def main(argv: list[str] | None = None) -> None:
    t_boot = time.monotonic()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    early_model = _peek_cli_arg(raw_argv, "--model-path", DEFAULT_DRAMA3_NATIVE_MODEL)
    early_cache = _peek_cli_arg(raw_argv, "--cache-dir", os.environ.get("H3_DRAMA3_CACHE", ""))
    cache_dir = Path(early_cache).expanduser().resolve() if early_cache else None
    raw_compile_cache = os.environ.get("H3_DRAMA3_COMPILE_CACHE", "").strip()
    early_compile_cache = Path(raw_compile_cache).expanduser().resolve() if raw_compile_cache else cache_dir

    local_dir = resolve_cached_drama3_dir(early_model)
    prefetcher: Drama3ColdPrefetcher | None = None
    page_cached = False
    if local_dir is not None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        probe_shard = next(iter(sorted(local_dir.glob("model*.safetensors"))), local_dir / "codec.pth")
        page_cached = is_file_page_cached(probe_shard)
        fast_enabled = os.environ.get("H3_DRAMA3_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"}
        if fast_enabled and not page_cached and sys.platform.startswith("linux"):
            prefetcher = Drama3ColdPrefetcher(
                local_dir,
                cache_dir,
                compile_cache_dir=early_compile_cache,
                stage2_workers=8,
            )

    try:
        import torch
        import uvicorn

        if __package__:
            from .drama3_engine import Drama3NativeEngine
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
            from h3_app.drama3.serving.drama3_engine import Drama3NativeEngine

        args = parse_args(raw_argv)
        t_imports = time.monotonic() - t_boot
        resolved_dir = local_dir or resolve_cached_drama3_dir(args.model_path)
        if resolved_dir is None:
            raise SystemExit(f"[drama3-serve] Checkpoint directory is incomplete or missing: {args.model_path}")

        if prefetcher is not None:
            s1_gib, s2_gib = prefetcher.stop()
            prefetcher = None
            print(
                f"[drama3-serve] Cold prefetcher warmed {s1_gib:.2f} GiB runtime libs + {s2_gib:.2f} GiB weights",
                flush=True,
            )

        dev = torch.device(args.device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)

        def _stamp(msg: str) -> None:
            print(f"[drama3-serve] +{time.monotonic() - t_boot:6.2f}s  {msg}", flush=True)

        t_load0 = time.monotonic()
        engine = Drama3NativeEngine.load(
            resolved_dir,
            device=dev,
            max_streams=args.max_streams,
            max_seq_len=args.max_seq_len,
            cache_dir=args.cache_dir or cache_dir,
            capture_graphs=not args.no_cuda_graphs,
            start_worker=True,
            stamp=_stamp,
        )
        engine.prefix_cache_entries = max(0, int(args.prefix_cache_entries))
        load_s = time.monotonic() - t_load0
        total_s = time.monotonic() - t_boot
        mode = "warm-cache" if page_cached else "cold-disk"
        print(
            f"[drama3-serve] Engine ready in {total_s:.2f}s ({engine.cfg.quant_kind}, {mode}: "
            f"imports={t_imports:.2f}s, load+graphs={load_s:.2f}s, max_streams={engine.max_streams}) "
            f"on http://{args.host}:{args.port}",
            flush=True,
        )
        effective_cache = args.cache_dir or cache_dir
        effective_compile_cache = early_compile_cache or effective_cache
        # Flush `drama3_hot_files.json` synchronously before opening `/health` so Modal's
        # immediate post-health `persist_caches()` (`modal.Volume.commit()`) captures it cleanly.
        save_hot_files_manifest(effective_compile_cache)

        app = build_drama3_app(
            engine,
            model_id=args.model_id,
            allowed_media_dir=args.allowed_media_dir,
        )
        try:
            uvicorn.run(app, host=args.host, port=int(args.port), log_level="warning")
        finally:
            engine.stop()
    finally:
        if prefetcher is not None:
            prefetcher.stop()


if __name__ == "__main__":
    main()
