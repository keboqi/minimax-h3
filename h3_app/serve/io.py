"""Unified boot prefetcher & zero-page-fault pinned-ring safetensors DMA bulk loader (`h3_app.serve.io`).

Consolidates `Drama3BulkLoader`, `PinnedGpuBulkLoader`, `DirectSafetensorsLoader`, `MossBulkLoader`,
and the three `ColdPrefetcher` implementations into one cross-platform (Linux + Modal FUSE + Windows)
fast-startup I/O layer:
- `is_file_page_cached`: ~30 us Linux `mincore(2)` OS page-cache residency check.
- `ColdPrefetcher`: cgroup-aware 2-stage `preadv` warmer launched at `t = 0.000s` before `import torch`
  (Stage 1: mapped `.so`/`.pyc` from `h3_serve_hot_files.json` + Triton/CUDA caches; Stage 2: front
  safetensors headers & shards).
- `PinnedBulkLoader`: reusable `24 x 16 MiB` pinned-memory DMA ring + dedicated async CUDA H2D stream
  supporting contiguous MoE expert slabs (`[gate, up]` or `[up, gate]` single-copy interleaving),
  2D matrix row-slicing, batched 4-byte F32 scalar coalescing, and streaming on-GPU dtype casting
  without double FP32 staging.
"""

from __future__ import annotations

import collections
import concurrent.futures
from contextlib import nullcontext
import ctypes
import json
import os
from pathlib import Path
import queue
import struct
import sys
import tempfile
import threading
from typing import Any, Callable

HOT_FILES_MANIFEST = "h3_serve_hot_files.json"
_HAS_PREADV = hasattr(os, "preadv")
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL")


# ---------------------------------------------------------------------------
# CPU Quota, OS Page-Cache Probing & Hot Runtime Manifest
# ---------------------------------------------------------------------------


def effective_cpu_count() -> int:
    """Detect effective container vCPU quota (cgroup v2/v1) so small containers are not oversubscribed."""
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


def io_worker_count(cap: int = 24) -> int:
    """Select I/O reader concurrency (full burst on Modal FUSE volumes)."""
    if os.environ.get("H3_MODAL_COMMIT_VOLUME", "").strip():
        return cap
    return min(cap, max(4, effective_cpu_count() * 2))


def is_file_page_cached(path: str | Path, *, threshold: float = 0.75) -> bool:
    """Fast Linux `mincore(2)` check (~30 us) returning True when `path` is resident in OS page cache."""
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
        libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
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
    offsets = sorted(
        {min((i * step) // page_size * page_size, (size - page_size) // page_size * page_size) for i in range(samples)}
    )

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
                if not p.startswith("/") or p.endswith((" (deleted)", ".safetensors", ".pth", ".ckpt")):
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


def save_hot_files_manifest(cache_root: Path | None, *, filename: str = HOT_FILES_MANIFEST) -> Path | None:
    if cache_root is None or not sys.platform.startswith("linux"):
        return None
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        files = collect_hot_runtime_files()
        if not files:
            return None
        dest = cache_root / filename
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_root), prefix=".h3_hot_", suffix=".tmp")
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


def _discover_fallback_hot_files() -> list[str]:
    """Discover lean hot runtime `.so`/`.pyc` files on first boot before `h3_serve_hot_files.json` exists."""
    exe = Path(os.path.abspath(sys.executable))
    roots = {exe.parent.parent / "lib"}
    try:
        roots.add(Path(sys.prefix) / "lib")
    except OSError:
        pass
    hot_nv = ("cublas", "cuda_runtime", "cuda_nvrtc", "nvjitlink", "curand", "cuda_cupti", "cufft")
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
                            if n.endswith(
                                (
                                    "libtorch_cuda.so",
                                    "libtorch_cpu.so",
                                    "libtorch.so",
                                    "libtorch_python.so",
                                    "libc10.so",
                                    "libc10_cuda.so",
                                )
                            ) or (sub.name != "lib" and (n.endswith((".so", ".pyc")) or ".so." in n)):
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
    if not sys.platform.startswith("linux"):
        return False
    exe = Path(os.path.abspath(sys.executable))
    for lib_root in (exe.parent.parent / "lib", Path(sys.prefix) / "lib"):
        if not lib_root.is_dir():
            continue
        for cand in lib_root.glob("python*/site-packages/torch/lib/libtorch_cpu.so"):
            if cand.is_file():
                return is_file_page_cached(cand)
    return False


class ColdPrefetcher:
    """Two-stage pre-`import torch` cold-disk prefetcher for runtime libraries, kernel caches, and shard fronts."""

    def __init__(
        self,
        model_dirs: Path | list[Path] | tuple[Path, ...] = (),
        cache_dir: Path | None = None,
        *,
        compile_cache_dir: Path | None = None,
        stage1_workers: int | None = None,
        stage2_workers: int = 8,
    ) -> None:
        if isinstance(model_dirs, Path):
            model_dirs = (model_dirs,)
        self.stop_event = threading.Event()
        self.stage1_bytes = 0
        self.stage2_bytes = 0
        self._lock = threading.Lock()
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        if not sys.platform.startswith("linux") or not _HAS_PREADV:
            return
        if os.environ.get("H3_SERVE_FAST_STARTUP", "1").strip().lower() in {"0", "false", "no", "off"}:
            return

        if stage1_workers is None:
            stage1_workers = io_worker_count(24)
        if compile_cache_dir is None:
            raw_cc = os.environ.get("H3_SERVE_COMPILE_CACHE", "").strip()
            compile_cache_dir = Path(raw_cc).expanduser() if raw_cc else cache_dir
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

        if not _is_runtime_page_cached() and (is_modal or effective_cpu_count() >= 4):
            loaded_manifest = False
            for mdir in (compile_cache_dir, cache_dir):
                if mdir is None:
                    continue
                mpath = mdir / HOT_FILES_MANIFEST
                if not mpath.is_file():
                    continue
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    rec_py = str(data.get("python") or "").strip()
                    if rec_py and os.path.abspath(rec_py) != os.path.abspath(sys.executable):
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
        if stage2_workers > 0:
            weight_chunk = 16 << 20
            front_cap = 256 << 20
            front_files: list[Path] = []
            if cache_dir is not None and cache_dir.is_dir():
                front_files.extend(sorted(cache_dir.glob("codec_folded_*.safetensors")))
            for mdir in model_dirs:
                if not mdir.is_dir():
                    continue
                for meta_name in ("config.json", "model_config.json", "tokenizer.json", "model.safetensors.index.json"):
                    cand = mdir / meta_name
                    if cand.is_file():
                        front_files.append(cand)
                front_files.extend(sorted(mdir.glob("*.safetensors")))
            for wp in front_files:
                if not wp.is_file() or is_file_page_cached(wp):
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
        if total_items > 0:
            workers = min(stage1_workers, max(1, total_items))
            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-serve-ra")
            for _ in range(workers):
                self._pool.submit(self._worker, 16 << 20)

    def _worker(self, max_buf: int) -> None:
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
        if hasattr(self, "_stage1_queue"):
            self._stage1_queue.clear()
        if hasattr(self, "_stage2_queue"):
            self._stage2_queue.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        gib = float(1 << 30)
        return (self.stage1_bytes / gib, self.stage2_bytes / gib)


# ---------------------------------------------------------------------------
# Unified Zero-Page-Fault Pinned Ring Safetensors Bulk Loader
# ---------------------------------------------------------------------------


def _safetensors_dtype_table(torch_mod) -> dict[str, Any]:
    table = {
        "F64": torch_mod.float64,
        "F32": torch_mod.float32,
        "BF16": torch_mod.bfloat16,
        "F16": torch_mod.float16,
        "I64": torch_mod.int64,
        "I32": torch_mod.int32,
        "I16": torch_mod.int16,
        "I8": torch_mod.int8,
        "U8": torch_mod.uint8,
        "BOOL": torch_mod.bool,
    }
    if hasattr(torch_mod, "float8_e4m3fn"):
        table["F8_E4M3"] = torch_mod.float8_e4m3fn
    return table


class CudaStreamContext:
    """Enter both `torch.cuda.device(dev)` and `torch.cuda.stream(stream)` safely on worker threads."""

    def __init__(self, device: Any, stream: Any) -> None:
        import torch

        self._dev_ctx = torch.cuda.device(device)
        self._stream_ctx = torch.cuda.stream(stream)

    def __enter__(self):
        self._dev_ctx.__enter__()
        self._stream_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            return self._stream_ctx.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._dev_ctx.__exit__(exc_type, exc_val, exc_tb)


class PinnedBulkLoader:
    """Multi-shard concurrent safetensors DMA loader with pinned ring, contiguous slabs, and streaming GPU casts."""

    def __init__(
        self,
        device: Any = "cuda:0",
        *,
        chunk_bytes: int = 16 << 20,
        readers: int | None = None,
        slots: int = 24,
    ) -> None:
        import torch

        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.chunk_bytes = max(1 << 20, int(chunk_bytes))
        self.slots = max(2, int(slots))
        self.readers = readers or io_worker_count(24)
        self._dtype_table = _safetensors_dtype_table(torch)
        self._ring = torch.empty((self.slots, self.chunk_bytes), dtype=torch.uint8, pin_memory=self.is_cuda)
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.readers, thread_name_prefix="h3-serve-dma"
        )
        self._headers: dict[str, tuple[int, dict[str, Any], dict[str, str]]] = {}
        self._hdr_lock = threading.Lock()
        self._tls = threading.local()
        self._fd_lock = threading.Lock()
        self._all_fds: list[int] = []
        self._free_slots: queue.Queue[int] = queue.Queue()
        for s_idx in range(self.slots):
            self._free_slots.put(s_idx)
        self._slot_events: list[Any] = [None] * self.slots
        self._cuda_lock = threading.Lock()
        self._copy_stream = torch.cuda.Stream(self.device) if self.is_cuda else None

    def __enter__(self) -> "PinnedBulkLoader":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._fd_lock:
            fds = list(self._all_fds)
            self._all_fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        if self._copy_stream is not None:
            self._copy_stream.synchronize()
            self._copy_stream = None
        self._slot_events = [None] * self.slots
        self._ring = None

    def _get_fd(self, rp: str) -> int:
        if not _HAS_PREADV:
            return -1
        fd_map: dict[str, int] | None = getattr(self._tls, "fds", None)
        if fd_map is None:
            fd_map = {}
            self._tls.fds = fd_map
        fd = fd_map.get(rp)
        if fd is None:
            fd = os.open(rp, os.O_RDONLY)
            if _HAS_FADVISE:
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            fd_map[rp] = fd
            with self._fd_lock:
                self._all_fds.append(fd)
        return fd

    def read_header(self, path: str | Path) -> tuple[int, dict[str, Any], dict[str, str]]:
        rp = os.path.realpath(path)
        with self._hdr_lock:
            cached = self._headers.get(rp)
        if cached is not None:
            return cached
        with open(rp, "rb") as fp:
            (hdr_len,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(hdr_len))
        meta: dict[str, str] = header.pop("__metadata__", {}) or {}
        info = (8 + hdr_len, header, meta)
        with self._hdr_lock:
            self._headers[rp] = info
        return info

    def preload_headers(self, paths: list[Path]) -> None:
        unique = list({os.path.realpath(p) for p in paths})
        if len(unique) <= 1:
            for p in unique:
                self.read_header(p)
            return
        futs = [self._pool.submit(self.read_header, p) for p in unique]
        for f in futs:
            f.result()

    def discover_weight_map(self, model_dir: Path) -> dict[str, str]:
        """Resolve `tensor_name -> relative_shard_filename` from `model.safetensors.index.json` or shards."""
        index_file = model_dir / "model.safetensors.index.json"
        if index_file.is_file():
            return dict(json.loads(index_file.read_text(encoding="utf-8"))["weight_map"])
        single = model_dir / "model.safetensors"
        if single.is_file():
            _, hdr, _ = self.read_header(single)
            return {k: "model.safetensors" for k in hdr}
        shards = sorted(model_dir.glob("model*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No model*.safetensors found in {model_dir}")
        self.preload_headers(shards)
        wmap: dict[str, str] = {}
        for sh in shards:
            _, hdr, _ = self.read_header(sh)
            for k in hdr:
                wmap[k] = sh.name
        return wmap

    @staticmethod
    def coalesce_windows(
        entries: list[tuple[int, int, str]],
        chunk_bytes: int,
        max_gap: int = 256 << 10,
    ) -> list[tuple[int, int, list[tuple[str, int, int, int]]]]:
        windows: list[tuple[int, int, list[tuple[str, int, int, int]]]] = []
        cur_start = -1
        cur_end = -1
        cur_slices: list[tuple[str, int, int, int]] = []
        for t_off, t_len, name in entries:
            if t_len <= 0:
                continue
            pos = 0
            while pos < t_len:
                abs_pos = t_off + pos
                if cur_start < 0:
                    cur_start = abs_pos
                    cur_end = abs_pos
                elif abs_pos - cur_end > max_gap or cur_end - cur_start >= chunk_bytes:
                    windows.append((cur_start, cur_end - cur_start, cur_slices))
                    cur_slices = []
                    cur_start = abs_pos
                    cur_end = abs_pos
                room = chunk_bytes - (abs_pos - cur_start)
                if room <= 0:
                    windows.append((cur_start, cur_end - cur_start, cur_slices))
                    cur_slices = []
                    cur_start = abs_pos
                    cur_end = abs_pos
                    room = chunk_bytes
                take = min(t_len - pos, room)
                cur_slices.append((name, abs_pos - cur_start, pos, take))
                cur_end = abs_pos + take
                pos += take
        if cur_slices:
            windows.append((cur_start, cur_end - cur_start, cur_slices))
        return windows

    def _read_into_slot(self, rp: str, slot_idx: int, file_off: int, nbytes: int) -> None:
        assert self._ring is not None
        fd = self._get_fd(rp)
        if _HAS_PREADV and fd >= 0:
            ptr = self._ring[slot_idx].data_ptr()
            done = 0
            while done < nbytes:
                got = os.preadv(
                    fd,
                    [(ctypes.c_char * (nbytes - done)).from_address(ptr + done)],
                    file_off + done,
                )
                if got <= 0:
                    raise IOError(f"{rp}: short read at {file_off + done}")
                done += got
            return
        mv = memoryview(self._ring[slot_idx].numpy())[:nbytes]
        with open(rp, "rb") as fp:
            fp.seek(file_off)
            done = 0
            while done < nbytes:
                got = fp.readinto(mv[done:])
                if not got:
                    raise IOError(f"{rp}: short read at {file_off + done}")
                done += got

    def load_f32_scalars_cpu(self, path: str | Path, names: list[str]) -> dict[str, float]:
        """Read 4-byte `F32` scalar tensors into a CPU float dict in 1 coalesced pass."""
        if not names:
            return {}
        rp = os.path.realpath(path)
        base, header, _ = self.read_header(rp)
        entries: list[tuple[int, str]] = []
        for name in names:
            v = header[name]
            s0, s1 = v["data_offsets"]
            if v["dtype"] != "F32" or (s1 - s0) != 4:
                t_map, _ = self.load_tensors_to_device(rp, [name])
                val = float(t_map[name].float().reshape(()).item())
                del t_map
                rest = self.load_f32_scalars_cpu(rp, [n for n in names if n != name])
                rest[name] = val
                return rest
            entries.append((base + s0, name))
        entries.sort(key=lambda item: item[0])
        out: dict[str, float] = {}
        windows = self.coalesce_windows([(off, 4, nm) for off, nm in entries], self.chunk_bytes)
        fd = self._get_fd(rp)
        for w_off, w_len, w_slices in windows:
            buf = bytearray(w_len)
            if _HAS_PREADV and fd >= 0:
                mv = memoryview(buf)
                done = 0
                while done < w_len:
                    got = os.preadv(fd, [mv[done:]], w_off + done)
                    if got <= 0:
                        raise IOError(f"{rp}: short scalar read at {w_off + done}")
                    done += got
            else:
                with open(rp, "rb") as fp:
                    fp.seek(w_off)
                    fp.readinto(buf)
            for nm, w_rel, _t_rel, _slen in w_slices:
                (out[nm],) = struct.unpack_from("<f", buf, w_rel)
        return out

    def load_raw_span(
        self,
        path: str | Path,
        abs_offset: int,
        total_bytes: int,
        shape: tuple[int, ...],
        dtype: Any,
    ) -> Any:
        """Thread-safe out-of-order DMA of `[abs_offset, abs_offset + total_bytes)` directly to GPU."""
        import torch

        assert self._ring is not None
        rp = os.path.realpath(path)
        copy_stream = self._copy_stream
        if self.is_cuda and copy_stream is not None:
            with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                dst = torch.empty(shape, dtype=dtype, device=self.device)
        else:
            dst = torch.empty(shape, dtype=dtype, device=self.device)
        dst_bytes = dst.view(torch.uint8).reshape(-1)
        assert dst_bytes.numel() == total_bytes

        pending: dict[concurrent.futures.Future, tuple[int, int, int]] = {}
        max_inflight = max(2, self.slots)

        def _drain_completed(done_futs) -> None:
            assert self._ring is not None
            first_exc: BaseException | None = None
            for fut in done_futs:
                s_idx, rel_off, slen = pending.pop(fut)
                try:
                    fut.result()
                    slot_t = self._ring[s_idx]
                    if self.is_cuda and copy_stream is not None:
                        with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                            dst_bytes[rel_off : rel_off + slen].copy_(slot_t[:slen], non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(copy_stream)
                            self._slot_events[s_idx] = ev
                    else:
                        dst_bytes[rel_off : rel_off + slen].copy_(slot_t[:slen])
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                finally:
                    self._free_slots.put(s_idx)
            if first_exc is not None:
                raise first_exc

        done_ev = None
        try:
            for rel in range(0, total_bytes, self.chunk_bytes):
                while len(pending) >= max_inflight or (pending and self._free_slots.empty()):
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    _drain_completed(done)
                s_idx = self._free_slots.get()
                ev_prev = self._slot_events[s_idx]
                if ev_prev is not None:
                    ev_prev.synchronize()
                    self._slot_events[s_idx] = None
                slen = min(self.chunk_bytes, total_bytes - rel)
                fut = self._pool.submit(self._read_into_slot, rp, s_idx, abs_offset + rel, slen)
                pending[fut] = (s_idx, rel, slen)
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                _drain_completed(done)
            if self.is_cuda and copy_stream is not None:
                with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                    done_ev = torch.cuda.Event()
                    done_ev.record(copy_stream)
        finally:
            if pending:
                done, _ = concurrent.futures.wait(pending)
                for fut in done:
                    s_idx, _, _ = pending.pop(fut)
                    self._free_slots.put(s_idx)
        if done_ev is not None:
            done_ev.synchronize()
        return dst

    def load_row_slices_2d(
        self,
        path: str | Path,
        name: str,
        row_spans: list[tuple[int, int]],
        *,
        out_dtype: Any = None,
    ) -> Any:
        """Read only selected `[start_row, end_row)` slices of a 2D safetensors matrix directly to GPU."""
        import torch

        rp = os.path.realpath(path)
        base, header, _ = self.read_header(rp)
        v = header[name]
        src_dt = self._dtype_table[v["dtype"]]
        shape = tuple(v["shape"])
        if len(shape) != 2:
            t_map, _ = self.load_tensors_to_device(rp, [name])
            full = t_map.pop(name)
            out = torch.cat([full[r0:r1] for r0, r1 in row_spans], dim=0)
            return out.to(out_dtype).contiguous() if out_dtype is not None else out.contiguous()
        rows_total, cols = shape
        elem_bytes = torch.empty((), dtype=src_dt).element_size()
        row_bytes = cols * elem_bytes
        s0, _s1 = v["data_offsets"]
        tensor_abs = base + s0
        total_rows = sum(r1 - r0 for r0, r1 in row_spans)
        ctx = torch.cuda.device(self.device) if self.is_cuda else nullcontext()
        with ctx:
            dst = torch.empty((total_rows, cols), dtype=src_dt, device=self.device)
        cur_row = 0
        for r0, r1 in row_spans:
            if r0 < 0 or r1 > rows_total or r1 <= r0:
                raise IndexError(f"{name}: invalid row slice [{r0}:{r1}] for shape {shape}")
            cnt = r1 - r0
            span_t = self.load_raw_span(rp, tensor_abs + r0 * row_bytes, cnt * row_bytes, (cnt, cols), src_dt)
            dst[cur_row : cur_row + cnt].copy_(span_t)
            del span_t
            cur_row += cnt
        if out_dtype is not None and dst.dtype != out_dtype:
            dst = dst.to(out_dtype)
        return dst.contiguous()

    def load_tensors_to_device(
        self,
        path: str | Path,
        names: list[str] | None = None,
        *,
        dtype_map: dict[str, Any] | None = None,
        keep: Callable[[str], bool] | None = None,
        rename: Callable[[str], str] | None = None,
        dtype_for: Callable[[str, Any], Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Stream safetensors directly to `self.device` with optional filtering, renaming, and streaming GPU casts."""
        import torch

        assert self._ring is not None
        rp = os.path.realpath(path)
        base, header, meta = self.read_header(rp)
        wanted = list(header.keys()) if names is None else names
        entries: list[tuple[int, int, str, Any, tuple[int, ...], Any]] = []
        for raw_name in wanted:
            if keep is not None and not keep(raw_name):
                continue
            v = header[raw_name]
            src_dt = self._dtype_table[v["dtype"]]
            out_name = rename(raw_name) if rename is not None else raw_name
            if dtype_map and raw_name in dtype_map:
                dst_dt = dtype_map[raw_name]
            elif dtype_for is not None:
                dst_dt = dtype_for(raw_name, src_dt)
            else:
                dst_dt = src_dt
            s0, s1 = v["data_offsets"]
            entries.append((base + int(s0), int(s1 - s0), out_name, src_dt, tuple(v["shape"]), dst_dt))
        entries.sort(key=lambda e: e[0])
        if not entries:
            return {}, meta

        out: dict[str, torch.Tensor] = {}
        raw_gpu: dict[str, torch.Tensor] = {}
        staging_specs: dict[str, tuple[tuple[int, ...], Any, Any]] = {}
        remaining: dict[str, int] = {}
        copy_stream = self._copy_stream

        def _alloc_matching() -> None:
            for _off, nbytes, name, src_dt, shape, dst_dt in entries:
                if nbytes == 0:
                    out[name] = torch.empty(shape, dtype=dst_dt, device=self.device)
                elif src_dt == dst_dt:
                    t = torch.empty(shape, dtype=src_dt, device=self.device)
                    raw_gpu[name] = t
                    out[name] = t
                else:
                    staging_specs[name] = (shape, src_dt, dst_dt)
                    remaining[name] = nbytes

        if self.is_cuda and copy_stream is not None:
            with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                _alloc_matching()
        else:
            _alloc_matching()

        windows = self.coalesce_windows([(e[0], e[1], e[2]) for e in entries], self.chunk_bytes)
        pending: dict[concurrent.futures.Future, tuple[int, list[tuple[str, int, int, int]]]] = {}
        max_inflight = max(2, self.slots)

        def _apply_slices(slot_t, slices: list[tuple[str, int, int, int]], *, non_blocking: bool) -> None:
            for name, w_rel, t_rel, slen in slices:
                target = raw_gpu.get(name)
                if target is None:
                    shape, src_dt, _dst_dt = staging_specs[name]
                    target = torch.empty(shape, dtype=src_dt, device=self.device)
                    raw_gpu[name] = target
                dst_b = target.reshape(-1).view(torch.uint8)
                dst_b[t_rel : t_rel + slen].copy_(slot_t[w_rel : w_rel + slen], non_blocking=non_blocking)
                if name in remaining:
                    left = remaining[name] - slen
                    if left <= 0:
                        del remaining[name]
                        _shape, _src_dt, dst_dt = staging_specs.pop(name)
                        out[name] = raw_gpu.pop(name).to(dst_dt)
                    else:
                        remaining[name] = left

        def _drain_completed(done_futs) -> None:
            assert self._ring is not None
            first_exc: BaseException | None = None
            for fut in done_futs:
                s_idx, slices = pending.pop(fut)
                try:
                    fut.result()
                    slot_t = self._ring[s_idx]
                    if self.is_cuda and copy_stream is not None:
                        with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                            _apply_slices(slot_t, slices, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(copy_stream)
                            self._slot_events[s_idx] = ev
                    else:
                        _apply_slices(slot_t, slices, non_blocking=False)
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                finally:
                    self._free_slots.put(s_idx)
            if first_exc is not None:
                raise first_exc

        done_ev = None
        try:
            for w_off, w_len, w_slices in windows:
                while len(pending) >= max_inflight or (pending and self._free_slots.empty()):
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    _drain_completed(done)
                s_idx = self._free_slots.get()
                ev_prev = self._slot_events[s_idx]
                if ev_prev is not None:
                    ev_prev.synchronize()
                    self._slot_events[s_idx] = None
                fut = self._pool.submit(self._read_into_slot, rp, s_idx, w_off, w_len)
                pending[fut] = (s_idx, w_slices)
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                _drain_completed(done)
            if self.is_cuda and copy_stream is not None:
                with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                    done_ev = torch.cuda.Event()
                    done_ev.record(copy_stream)
        finally:
            if pending:
                done, _ = concurrent.futures.wait(pending)
                for fut in done:
                    s_idx, _ = pending.pop(fut)
                    self._free_slots.put(s_idx)
        if done_ev is not None:
            done_ev.synchronize()
        return out, meta

    def load_sharded_dir_to_device(
        self,
        model_dir: Path,
        *,
        keys: list[str] | set[str] | tuple[str, ...] | None = None,
        keep: Callable[[str], bool] | None = None,
        rename: Callable[[str], str] | None = None,
        dtype_for: Callable[[str], Any] | Callable[[str, Any], Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Load tensors across all safetensors shards in `model_dir`, returning `(tensors, metadata)`."""
        key_set = set(keys) if keys is not None else None
        wmap = self.discover_weight_map(model_dir)
        by_shard: dict[str, list[str]] = collections.defaultdict(list)
        for key, shard in wmap.items():
            if key_set is not None and key not in key_set:
                continue
            if keep is not None and not keep(key):
                continue
            by_shard[shard].append(key)
        shards = sorted(by_shard)
        self.preload_headers([model_dir / s for s in shards])
        merged: dict[str, Any] = {}
        merged_meta: dict[str, str] = {}
        for s in shards:
            part, meta = self.load_tensors_to_device(
                model_dir / s, by_shard[s], rename=rename, dtype_for=dtype_for
            )
            merged.update(part)
            merged_meta.update(meta)
        return merged, merged_meta

    def load_all_from_dir(
        self,
        model_dir: Path,
        *,
        keep: Callable[[str], bool] | None = None,
        rename: Callable[[str], str] | None = None,
        dtype_for: Callable[[str, Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Load tensors across all shards in `model_dir`."""
        merged, _ = self.load_sharded_dir_to_device(
            model_dir,
            keep=keep,
            rename=rename,
            dtype_for=dtype_for,
        )
        return merged

    def probe_contiguous_expert_slab(
        self,
        model_dir: Path,
        weight_map: dict[str, str],
        keys_by_proj: dict[str, list[str]],
        expected_dtype: Any,
    ) -> tuple[Path, int, int, int, dict[str, list[int]], dict[str, tuple[int, ...]]] | None:
        """Check whether `3 * E` expert tensors form one contiguous fixed-grid slab on disk."""
        import torch

        all_keys = [k for klist in keys_by_proj.values() for k in klist]
        if any(k not in weight_map for k in all_keys):
            return None
        shards = {weight_map[k] for k in all_keys}
        if len(shards) != 1:
            return None
        shard_path = model_dir / next(iter(shards))
        base, hdr, _ = self.read_header(shard_path)
        spans = [hdr[k]["data_offsets"] for k in all_keys]
        sizes = {s1 - s0 for s0, s1 in spans}
        if len(sizes) != 1:
            return None
        item_bytes = next(iter(sizes))
        elem_size = torch.empty((), dtype=expected_dtype).element_size()
        if item_bytes <= 0 or item_bytes % elem_size != 0:
            return None
        lo = min(s0 for s0, _ in spans)
        hi = max(s1 for _, s1 in spans)
        total_bytes = len(all_keys) * item_bytes
        if hi - lo != total_bytes:
            return None
        if any((hdr[k]["data_offsets"][0] - lo) % item_bytes != 0 for k in all_keys):
            return None
        slots_by_proj = {
            proj: [(hdr[k]["data_offsets"][0] - lo) // item_bytes for k in klist]
            for proj, klist in keys_by_proj.items()
        }
        shapes_by_proj = {proj: tuple(hdr[klist[0]]["shape"]) for proj, klist in keys_by_proj.items()}
        return (shard_path, base + lo, total_bytes, item_bytes // elem_size, slots_by_proj, shapes_by_proj)

    def materialize_interleaved_slab(
        self,
        info: tuple[Path, int, int, int, dict[str, list[int]], dict[str, tuple[int, ...]]],
        expected_dtype: Any,
        *,
        gate_first: bool = True,
        work_stream: Any = None,
    ) -> tuple[Any, Any]:
        """DMA one contiguous `3 * E` slab to GPU and return `(w13_interleaved, w2)` in single-copy `index_select`."""
        import torch

        shard_path, abs_off, total_bytes, elems_per_item, slots_by_proj, shapes_by_proj = info
        n_exp = len(slots_by_proj["gate_proj"])
        inter, cols_13 = shapes_by_proj["gate_proj"]
        d_rows, cols_2 = shapes_by_proj["down_proj"]

        slab = self.load_raw_span(shard_path, abs_off, total_bytes, (3 * n_exp, elems_per_item), expected_dtype)
        ctx = CudaStreamContext(self.device, work_stream) if (self.is_cuda and work_stream is not None) else nullcontext()
        with ctx:
            row_arange = torch.arange(inter, dtype=torch.int64, device=self.device)
            g_slots = (
                torch.tensor(slots_by_proj["gate_proj"], dtype=torch.int64, device=self.device)[:, None] * inter
                + row_arange[None, :]
            )
            u_slots = (
                torch.tensor(slots_by_proj["up_proj"], dtype=torch.int64, device=self.device)[:, None] * inter
                + row_arange[None, :]
            )
            pair = (g_slots, u_slots) if gate_first else (u_slots, g_slots)
            w13_row_idx = torch.stack(pair, dim=2).reshape(-1)
            w13 = slab.view(3 * n_exp * inter, cols_13).index_select(0, w13_row_idx).view(n_exp, 2 * inter, cols_13)

            d_slots = torch.tensor(slots_by_proj["down_proj"], dtype=torch.int64, device=self.device)
            w2 = slab.index_select(0, d_slots).view(n_exp, d_rows, cols_2)
        if work_stream is not None:
            work_stream.synchronize()
        del slab
        return w13, w2


__all__ = [
    "ColdPrefetcher",
    "CudaStreamContext",
    "HOT_FILES_MANIFEST",
    "PinnedBulkLoader",
    "collect_hot_runtime_files",
    "effective_cpu_count",
    "io_worker_count",
    "is_file_page_cached",
    "save_hot_files_manifest",
]
