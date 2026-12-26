"""Fast startup I/O, direct-to-GPU safetensors streaming, and concurrent batch scheduling for audio tools."""

from __future__ import annotations

import collections
import concurrent.futures
from contextlib import contextmanager, nullcontext
import contextvars
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable

from h3_gpu import has_full_studio

HOT_FILES_MANIFEST = "audio_tools_hot_files.json"
_HAS_PREADV = hasattr(os, "preadv")


# ---------------------------------------------------------------------------
# OS Page-Cache Detection, Cold Runtime Prefetching & Parallel Readahead
# ---------------------------------------------------------------------------


def is_file_page_cached(path: str | Path, *, threshold: float = 0.75) -> bool:
    """Fast Linux ``mincore(2)`` probe (~30 us) returning True when ``path`` is already in OS page cache."""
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


def _effective_cpu_count() -> int:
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


def _io_worker_count(cap: int = 16) -> int:
    if os.environ.get("H3_MODAL_COMMIT_VOLUME", "").strip():
        return cap
    return min(cap, max(4, _effective_cpu_count() * 2))


def collect_hot_runtime_files() -> list[list[Any]]:
    """Collect ``[path, size_bytes]`` of mapped ``.so`` libraries and loaded ``.pyc`` modules."""
    found: set[str] = set()
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        try:
            for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                p = parts[5].strip()
                if not p.startswith("/") or p.endswith((" (deleted)", ".safetensors", ".ckpt", ".pth")):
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
    """Persist mapped ``.so`` + ``.pyc`` runtime files for cold-container/reboot prefetching."""
    if cache_root is None or not sys.platform.startswith("linux"):
        return None
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        files = collect_hot_runtime_files()
        if not files:
            return None
        dest = cache_root / HOT_FILES_MANIFEST
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_root), prefix=".audio_hot_", suffix=".tmp")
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
    """Discover hot ``audio-tools-venv`` runtime ``.so``/``.pyc`` files before a manifest exists."""
    exe = Path(os.path.abspath(sys.executable))
    roots = {exe.parent.parent / "lib"}
    try:
        roots.add(Path(sys.prefix) / "lib")
    except OSError:
        pass
    hot_nv = ("cublas", "cuda_runtime", "cudnn", "cufft", "curand", "nvjitlink")
    candidates: list[str] = []
    for lib_root in roots:
        if not lib_root.is_dir():
            continue
        for sp in lib_root.glob("python*/site-packages"):
            for sub in (
                sp / "torch" / "lib",
                sp / "transformers",
                sp / "safetensors",
                sp / "tokenizers",
                sp / "qwen_tts",
                sp / "stable_audio_tools",
                sp / "flash_attn",
                sp / "einops",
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


class AudioColdPrefetcher:
    """Background cold-disk runtime library & checkpoint-front warmer launched before ``import torch``."""

    def __init__(self, cache_dir: Path | None, weight_paths: list[Path] | tuple[Path, ...] = ()) -> None:
        self.stop_event = threading.Event()
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        if not sys.platform.startswith("linux") or not _HAS_PREADV:
            return
        if os.environ.get("H3_AUDIO_FAST_STARTUP", "1").strip().lower() in {"0", "false", "no", "off"}:
            return

        is_modal = bool(os.environ.get("H3_MODAL_COMMIT_VOLUME", "").strip())
        hot_entries: list[tuple[str, int]] = []
        seen: set[str] = set()

        if not _is_runtime_page_cached() and (is_modal or _effective_cpu_count() >= 4):
            loaded_manifest = False
            if cache_dir is not None:
                mpath = cache_dir / HOT_FILES_MANIFEST
                if mpath.is_file():
                    try:
                        data = json.loads(mpath.read_text(encoding="utf-8"))
                        rec_py = str(data.get("python") or "").strip()
                        if not rec_py or os.path.abspath(rec_py) == os.path.abspath(sys.executable):
                            for item in data.get("files") or ():
                                if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str):
                                    if item[0] not in seen:
                                        seen.add(item[0])
                                        hot_entries.append((item[0], int(item[1])))
                            loaded_manifest = True
                    except (OSError, ValueError, TypeError):
                        pass
            if not loaded_manifest:
                for p in _discover_fallback_hot_files():
                    if p not in seen:
                        seen.add(p)
                        hot_entries.append((p, -1))

        chunk = 8 << 20
        self._queue: collections.deque[tuple[str, int, int]] = collections.deque()
        for p, sz in hot_entries:
            if sz < 0:
                self._queue.append((p, 0, -1))
            elif sz > 0:
                for off in range(0, sz, chunk):
                    self._queue.append((p, off, min(chunk, sz - off)))

        front_cap = 256 << 20
        weight_chunk = 16 << 20
        for wp in weight_paths:
            if not wp.is_file() or is_file_page_cached(wp):
                continue
            rp = os.path.realpath(wp)
            try:
                sz = min(os.path.getsize(rp), front_cap)
            except OSError:
                continue
            for off in range(0, sz, weight_chunk):
                self._queue.append((rp, off, min(weight_chunk, sz - off)))

        if not self._queue:
            return
        workers = min(_io_worker_count(24), len(self._queue))
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="audio-cold-ra")
        for _ in range(workers):
            self._pool.submit(self._worker, weight_chunk)

    def _worker(self, max_buf: int) -> None:
        buf = bytearray(max_buf)
        mv = memoryview(buf)
        open_fds: dict[str, int] = {}
        try:
            while not self.stop_event.is_set():
                try:
                    p, off, n = self._queue.popleft()
                except IndexError:
                    break
                try:
                    fd = open_fds.get(p)
                    if fd is None:
                        if len(open_fds) >= 32:
                            old_k, old_fd = next(iter(open_fds.items()))
                            open_fds.pop(old_k, None)
                            try:
                                os.close(old_fd)
                            except OSError:
                                pass
                        fd = os.open(p, os.O_RDONLY)
                        open_fds[p] = fd
                    if n < 0:
                        cur = off
                        while not self.stop_event.is_set():
                            if os.preadv(fd, [mv], cur) <= 0:
                                break
                            cur += max_buf
                    else:
                        os.preadv(fd, [mv[:n]], off)
                except OSError:
                    pass
        finally:
            for fd in open_fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass

    def stop(self) -> None:
        self.stop_event.set()
        if hasattr(self, "_queue"):
            self._queue.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


@contextmanager
def read_ahead(paths, *, max_workers: int | None = None, chunk_bytes: int = 16 << 20):
    """Warm the OS page cache in parallel during library imports without blocking once loading starts."""
    done = threading.Event()
    candidates: list[tuple[Path, int]] = []
    for raw in paths:
        path = Path(raw)
        try:
            if not path.is_file() or is_file_page_cached(path):
                continue
            size = path.stat().st_size
            if size > 0:
                candidates.append((path, size))
        except OSError:
            continue

    windows: collections.deque[tuple[Path, int, int]] = collections.deque()
    for path, size in candidates:
        for off in range(0, size, chunk_bytes):
            windows.append((path, off, min(chunk_bytes, size - off)))

    pool: concurrent.futures.ThreadPoolExecutor | None = None
    if windows:
        workers = min(max_workers or _io_worker_count(16), len(windows))
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="audio-ra")

        def _reader() -> None:
            buffer = bytearray(chunk_bytes)
            mv = memoryview(buffer)
            if _HAS_PREADV:
                open_fds: dict[Path, int] = {}
                try:
                    while not done.is_set():
                        try:
                            target, off, span = windows.popleft()
                        except IndexError:
                            break
                        try:
                            fd = open_fds.get(target)
                            if fd is None:
                                fd = os.open(str(target), os.O_RDONLY)
                                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                                    try:
                                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                                    except OSError:
                                        pass
                                open_fds[target] = fd
                            os.preadv(fd, [mv[:span]], off)
                        except OSError:
                            continue
                finally:
                    for fd in open_fds.values():
                        try:
                            os.close(fd)
                        except OSError:
                            pass
            else:
                open_streams: dict[Path, Any] = {}
                try:
                    while not done.is_set():
                        try:
                            target, off, span = windows.popleft()
                        except IndexError:
                            break
                        try:
                            stream = open_streams.get(target)
                            if stream is None:
                                stream = target.open("rb", buffering=0)
                                open_streams[target] = stream
                            stream.seek(off)
                            stream.readinto(mv[:span])
                        except OSError:
                            continue
                finally:
                    for stream in open_streams.values():
                        try:
                            stream.close()
                        except OSError:
                            pass

        for _ in range(workers):
            pool.submit(_reader)

    try:
        yield
    finally:
        done.set()
        windows.clear()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# Zero-Page-Fault Parallel Safetensors -> Pinned Ring -> Async GPU Loader
# ---------------------------------------------------------------------------


class DirectSafetensorsLoader:
    """Coalesced parallel safetensors loader streaming straight into pinned memory + async CUDA H2D DMA.

    Eliminates multi-gigabyte CPU ``mmap`` page-fault storms and double FP32 staging allocations by
    converting tensors whose target dtype differs from disk dtype immediately on GPU per tensor.
    """

    def __init__(
        self,
        *,
        device: Any = "cuda:0",
        chunk_bytes: int = 16 << 20,
        readers: int | None = None,
        slots: int = 12,
    ) -> None:
        import torch

        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.chunk_bytes = max(1 << 20, int(chunk_bytes))
        self.readers = readers or _io_worker_count(12)
        self.slots = max(2, int(slots))
        self._ring = torch.empty((self.slots, self.chunk_bytes), dtype=torch.uint8, pin_memory=self.is_cuda)
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.readers, thread_name_prefix="audio-st-dma"
        )

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._ring = None

    def __enter__(self) -> "DirectSafetensorsLoader":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False

    @staticmethod
    def read_header(path: str | Path) -> tuple[dict[str, Any], int]:
        with open(path, "rb") as fp:
            (hdr_len,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(hdr_len))
        header.pop("__metadata__", None)
        return header, 8 + hdr_len

    @staticmethod
    def coalesce_windows(
        entries: list[tuple[int, int, str]],
        chunk_bytes: int,
        max_gap: int = 256 << 10,
    ) -> list[tuple[int, int, list[tuple[str, int, int, int]]]]:
        """Group sorted ``(file_offset, nbytes, name)`` spans into coalesced ``chunk_bytes`` read windows."""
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

    def load_tensors(
        self,
        path: str | Path,
        *,
        keep: Callable[[str], bool] | None = None,
        dtype_for: Callable[[str, Any], Any] | None = None,
        rename: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        import torch

        dtype_table = {
            "F64": torch.float64,
            "F32": torch.float32,
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "I8": torch.int8,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        if hasattr(torch, "float8_e4m3fn"):
            dtype_table["F8_E4M3"] = torch.float8_e4m3fn

        rp = os.path.realpath(path)
        header, base = self.read_header(rp)

        entries: list[tuple[int, int, str, Any, tuple[int, ...], Any]] = []
        for raw_name, meta in header.items():
            if keep is not None and not keep(raw_name):
                continue
            src_dt = dtype_table[meta["dtype"]]
            out_name = rename(raw_name) if rename is not None else raw_name
            dst_dt = dtype_for(raw_name, src_dt) if dtype_for is not None else src_dt
            s0, s1 = meta["data_offsets"]
            entries.append((base + int(s0), int(s1 - s0), out_name, src_dt, tuple(meta["shape"]), dst_dt))
        entries.sort(key=lambda e: e[0])
        if not entries:
            return {}

        dev = self.device
        out: dict[str, torch.Tensor] = {}
        staging_specs: dict[str, tuple[tuple[int, ...], Any, Any]] = {}
        remaining: dict[str, int] = {}
        raw_gpu: dict[str, torch.Tensor] = {}

        ctx = torch.cuda.device(dev) if self.is_cuda else nullcontext()
        with ctx:
            for _off, nbytes, name, src_dt, shape, dst_dt in entries:
                if nbytes == 0:
                    out[name] = torch.empty(shape, dtype=dst_dt, device=dev)
                elif src_dt == dst_dt:
                    t = torch.empty(shape, dtype=dst_dt, device=dev)
                    out[name] = t
                    raw_gpu[name] = t
                else:
                    # Defer staging allocation until the tensor's first slice arrives, then cast & release immediately.
                    staging_specs[name] = (shape, src_dt, dst_dt)
                    remaining[name] = nbytes

        windows = self.coalesce_windows([(e[0], e[1], e[2]) for e in entries], self.chunk_bytes)
        copy_stream = torch.cuda.Stream(dev) if self.is_cuda else None
        if copy_stream is not None:
            copy_stream.wait_stream(torch.cuda.current_stream(dev))

        fd = os.open(rp, os.O_RDONLY) if _HAS_PREADV else -1
        if fd >= 0 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        tls = threading.local()
        opened_streams: list[Any] = []
        streams_lock = threading.Lock()

        def _read_slot(slot_idx: int, file_off: int, nbytes: int) -> None:
            mv = memoryview(self._ring[slot_idx].numpy())
            if fd >= 0:
                done = 0
                while done < nbytes:
                    got = os.preadv(fd, [mv[done:nbytes]], file_off + done)
                    if got <= 0:
                        raise IOError(f"{rp}: short read at {file_off + done}")
                    done += got
            else:
                fp = getattr(tls, "fp", None)
                if fp is None:
                    fp = open(rp, "rb", buffering=0)
                    tls.fp = fp
                    with streams_lock:
                        opened_streams.append(fp)
                fp.seek(file_off)
                done = 0
                while done < nbytes:
                    got = fp.readinto(mv[done:nbytes])
                    if not got or got <= 0:
                        raise IOError(f"{rp}: short read at {file_off + done}")
                    done += got

        events: list[Any] = [None] * self.slots
        in_flight: collections.deque[
            tuple[int, list[tuple[str, int, int, int]], concurrent.futures.Future]
        ] = collections.deque()

        def _apply_slices(slot_tensor, slices: list[tuple[str, int, int, int]], *, non_blocking: bool) -> None:
            for name, w_rel, t_rel, slen in slices:
                target = raw_gpu.get(name)
                if target is None:
                    shape, src_dt, _dst_dt = staging_specs[name]
                    target = torch.empty(shape, dtype=src_dt, device=dev)
                    raw_gpu[name] = target
                dst_bytes = target.view(torch.uint8).reshape(-1)
                dst_bytes[t_rel : t_rel + slen].copy_(slot_tensor[w_rel : w_rel + slen], non_blocking=non_blocking)
                if name in remaining:
                    left = remaining[name] - slen
                    if left <= 0:
                        del remaining[name]
                        _shape, _src_dt, dst_dt = staging_specs.pop(name)
                        out[name] = raw_gpu.pop(name).to(dst_dt)
                    else:
                        remaining[name] = left

        def _drain_oldest() -> None:
            slot_idx, slices, fut = in_flight.popleft()
            fut.result()
            slot_tensor = self._ring[slot_idx]
            if self.is_cuda and copy_stream is not None:
                with torch.cuda.device(dev), torch.cuda.stream(copy_stream):
                    _apply_slices(slot_tensor, slices, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(copy_stream)
                    events[slot_idx] = ev
            else:
                _apply_slices(slot_tensor, slices, non_blocking=False)

        try:
            for w_idx, (w_off, w_len, w_slices) in enumerate(windows):
                if len(in_flight) == self.slots:
                    _drain_oldest()
                s_idx = w_idx % self.slots
                if events[s_idx] is not None:
                    events[s_idx].synchronize()
                fut = self._pool.submit(_read_slot, s_idx, w_off, w_len)
                in_flight.append((s_idx, w_slices, fut))
            while in_flight:
                _drain_oldest()
            if copy_stream is not None:
                copy_stream.synchronize()
                copy_stream = None
        finally:
            if in_flight:
                concurrent.futures.wait([f for _s, _sl, f in in_flight])
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            for fp in opened_streams:
                try:
                    fp.close()
                except OSError:
                    pass
            if copy_stream is not None:
                copy_stream.synchronize()
        return out


# ---------------------------------------------------------------------------
# Batched Inference Execution with Parallel Overlapped WAV Commits
# ---------------------------------------------------------------------------


def batch_limit(name):
    default = 16 if has_full_studio() else 4
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


def serve_batches(items, *, plan, infer, write, keep_going, write_workers: int | None = None):
    """Group compatible jobs, split failed inference, and pipeline parallel WAV writes with GPU batches."""
    outputs = [None] * len(items)
    errors = [""] * len(items)
    if not items:
        return {"outputs": outputs, "errors": errors}
    groups: dict[tuple[Any, int], list[tuple[Any, int]]] = {}

    def fail(index, exc):
        if not keep_going:
            raise exc
        traceback.print_exc()
        errors[index] = f"{type(exc).__name__}: {exc}"

    for index, item in enumerate(items):
        try:
            key, limit, cost = plan(item)
            groups.setdefault((key, limit), []).append((cost, index))
        except Exception as exc:
            fail(index, exc)

    workers = max(1, int(write_workers if write_workers is not None else min(8, len(items))))
    use_async_writes = workers > 1 and len(items) > 1
    writer_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="audio-wav-write")
        if use_async_writes
        else None
    )
    pending_writes: list[tuple[int, concurrent.futures.Future]] = []

    def drain_writes() -> None:
        first_exc: Exception | None = None
        while pending_writes:
            idx, fut = pending_writes.pop(0)
            try:
                outputs[idx] = fut.result()
            except Exception as exc:
                if keep_going:
                    fail(idx, exc)
                elif first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def run(indices):
        try:
            results = infer([items[i] for i in indices])
            if len(results) != len(indices):
                raise RuntimeError(f"Expected {len(indices)} clips, received {len(results)}")
        except Exception as exc:
            if len(indices) == 1:
                drain_writes()
                fail(indices[0], exc)
                return
            print(
                f"[audio-tools] Splitting batch of {len(indices)} after {type(exc).__name__}",
                file=sys.stderr,
                flush=True,
            )
        else:
            if writer_pool is not None:
                for i, result in zip(indices, results):
                    pending_writes.append((i, writer_pool.submit(write, items[i], result)))
            else:
                for i, result in zip(indices, results):
                    try:
                        outputs[i] = write(items[i], result)
                    except Exception as exc:
                        fail(i, exc)
            return
        # Leave the exception scope before retrying so the traceback releases GPU tensors.
        middle = len(indices) // 2
        run(indices[:middle])
        run(indices[middle:])

    try:
        for (_, limit), group in groups.items():
            indices = [i for _, i in sorted(group)]
            for start in range(0, len(indices), limit):
                run(indices[start : start + limit])
        drain_writes()
    finally:
        if writer_pool is not None:
            writer_pool.shutdown(wait=True)
    return {"outputs": outputs, "errors": errors}


# ---------------------------------------------------------------------------
# Dynamic Cross-Thread Request Coalescer for Concurrent Callers
# ---------------------------------------------------------------------------


def _extract_coalescable_items(model: str, payload: dict) -> tuple[list[dict] | None, bool, bool]:
    """Return ``(items, has_items_key, keep_going)`` when ``payload`` can merge across concurrent callers."""
    if "items" in payload:
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            return None, True, False
        extra_keys = set(payload.keys()) - {"items", "keep_going"}
        if extra_keys:
            return None, True, False
        keep_going = True if model == "voice_design" else bool(payload.get("keep_going"))
        return list(raw_items), True, keep_going
    if model == "voice_design" and ("text" in payload or "output" in payload):
        return [dict(payload)], False, False
    if model == "stable_audio" and ("prompt" in payload or "output" in payload):
        return [dict(payload)], False, False
    return None, False, False


@dataclass
class _BatchTicket:
    model: str
    payload: dict
    runtime: Any
    free_gpu: Any
    hf_token: str | None
    items: list[dict] | None
    has_items_key: bool
    keep_going: bool
    job: Any
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    in_flight: bool = False
    reply: dict | None = None
    error: BaseException | None = None


class ConcurrentBatcher:
    """Coalesce concurrent ``audio_tools.run`` requests across threads into shared GPU batches.

    - Single callers with no queued peers send their payload verbatim with 0 ms overhead.
    - Concurrent callers arriving while a cold worker is starting or a GPU batch is running
      automatically merge into one batched ``items`` request on the next turn, with isolated
      per-caller outputs, errors, and cancellation handling.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._arrival = threading.Condition(self._lock)
        self._queue: collections.deque[_BatchTicket] = collections.deque()
        self._active = False

    def reset(self) -> None:
        with self._lock:
            self._arrival.notify_all()

    @staticmethod
    def _coalesce_window_seconds() -> float:
        raw = os.environ.get("H3_AUDIO_COALESCE_MS", "").strip()
        if raw:
            try:
                return max(0.0, float(raw) / 1000.0)
            except ValueError:
                pass
        return 0.002

    def submit(
        self,
        model: str,
        payload: dict,
        runtime: Any,
        *,
        free_gpu: Any,
        hf_token: str | None,
        slot_lock: threading.RLock,
        acquire_worker: Callable[..., Any],
        send_request: Callable[[Any, dict, float], dict],
        make_request_failed: Callable[[Any, str], Exception],
        check_cancelled: Callable[[], None],
        current_job_getter: Callable[[], Any],
        is_real_worker: Callable[[Any], bool] | None = None,
    ) -> dict:
        check_cancelled()
        items, has_items_key, keep_going = _extract_coalescable_items(model, payload)
        ticket = _BatchTicket(
            model=model,
            payload=payload,
            runtime=runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            items=items,
            has_items_key=has_items_key,
            keep_going=keep_going,
            job=current_job_getter(),
        )

        become_leader = False
        with self._lock:
            self._queue.append(ticket)
            self._arrival.notify_all()
            if not self._active:
                self._active = True
                become_leader = True

        if become_leader:
            self._lead_loop(
                slot_lock=slot_lock,
                acquire_worker=acquire_worker,
                send_request=send_request,
                make_request_failed=make_request_failed,
                is_real_worker=is_real_worker,
            )

        while not ticket.done.wait(timeout=0.05):
            try:
                check_cancelled()
            except BaseException:
                with self._lock:
                    if not ticket.in_flight and not ticket.done.is_set():
                        ticket.cancelled = True
                        ticket.done.set()
                        raise
                    ticket.cancelled = True
                # If already in-flight on GPU, wait cleanly for the runner to finish or reap.
                ticket.done.wait()
                break

        if ticket.error is not None:
            raise ticket.error
        check_cancelled()
        return ticket.reply if ticket.reply is not None else {}

    def _peek_next_ticket(self) -> _BatchTicket | None:
        with self._lock:
            while self._queue and self._queue[0].cancelled:
                t = self._queue.popleft()
                t.done.set()
            return self._queue[0] if self._queue else None

    def _pop_cohort(self, model: str, max_items: int) -> list[_BatchTicket]:
        with self._lock:
            while self._queue and self._queue[0].cancelled:
                t = self._queue.popleft()
                t.done.set()
            if not self._queue:
                return []
            first = self._queue.popleft()
            first.in_flight = True
            if first.model != model or first.items is None:
                return [first]

            cohort = [first]
            total_items = len(first.items)
            kept: collections.deque[_BatchTicket] = collections.deque()
            while self._queue:
                cand = self._queue.popleft()
                if cand.cancelled:
                    cand.done.set()
                    continue
                if (
                    cand.model == model
                    and cand.items is not None
                    and (total_items == 0 or total_items + len(cand.items) <= max_items)
                ):
                    cand.in_flight = True
                    cohort.append(cand)
                    total_items += len(cand.items)
                else:
                    kept.append(cand)
            while kept:
                self._queue.appendleft(kept.pop())
            return cohort

    def _maybe_wait_for_peers(self, model: str, target_items: int, window_s: float) -> None:
        if window_s <= 0:
            return
        deadline = time.monotonic() + window_s
        with self._lock:
            while True:
                queued_items = sum(
                    len(t.items)
                    for t in self._queue
                    if not t.cancelled and t.model == model and t.items is not None
                )
                if queued_items >= target_items:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._arrival.wait(timeout=remaining)

    def _lead_loop(
        self,
        *,
        slot_lock: threading.RLock,
        acquire_worker: Callable[..., Any],
        send_request: Callable[[Any, dict, float], dict],
        make_request_failed: Callable[[Any, str], Exception],
        is_real_worker: Callable[[Any], bool] | None,
    ) -> None:
        try:
            while True:
                head = self._peek_next_ticket()
                if head is None:
                    with self._lock:
                        while self._queue and self._queue[0].cancelled:
                            self._queue.popleft().done.set()
                        if not self._queue:
                            self._active = False
                            return
                    continue

                limit_env = (
                    "H3_QWEN_VOICE_BATCH_SIZE" if head.model == "voice_design" else "H3_STABLE_AUDIO_BATCH_SIZE"
                )
                per_batch = batch_limit(limit_env)
                max_coalesce = max(64, per_batch * 4)

                try:
                    with slot_lock:
                        worker = acquire_worker(
                            head.model,
                            head.runtime,
                            free_gpu=head.free_gpu,
                            hf_token=head.hf_token,
                        )
                        real_proc = bool(is_real_worker(worker)) if is_real_worker is not None else False
                        if real_proc and head.items is not None:
                            self._maybe_wait_for_peers(head.model, per_batch, self._coalesce_window_seconds())
                        cohort = self._pop_cohort(head.model, max_coalesce)
                        if not cohort:
                            continue
                        self._execute_cohort(
                            worker,
                            cohort,
                            send_request=send_request,
                            make_request_failed=make_request_failed,
                        )
                except BaseException as exc:
                    # Worker setup/download/VRAM failure before cohort pop: fail the head ticket cleanly.
                    with self._lock:
                        if self._queue and self._queue[0] is head:
                            self._queue.popleft()
                            head.error = exc
                            head.done.set()
        finally:
            with self._lock:
                if self._active:
                    self._active = False

    @staticmethod
    def _execute_cohort(
        worker: Any,
        cohort: list[_BatchTicket],
        *,
        send_request: Callable[[Any, dict, float], dict],
        make_request_failed: Callable[[Any, str], Exception],
    ) -> None:
        if len(cohort) == 1:
            sole = cohort[0]
            try:
                if sole.job is not None:
                    ctx = contextvars.copy_context()
                    # Run under the ticket's own job cancellation context if it happens to differ from leader's.
                    from h3_app.jobs import CURRENT_JOB

                    def _call_sole():
                        token = CURRENT_JOB.set(sole.job)
                        try:
                            return send_request(
                                worker, {"op": sole.model, **sole.payload}, sole.runtime.generation_timeout
                            )
                        finally:
                            CURRENT_JOB.reset(token)

                    sole.reply = ctx.run(_call_sole)
                else:
                    sole.reply = send_request(
                        worker, {"op": sole.model, **sole.payload}, sole.runtime.generation_timeout
                    )
            except BaseException as exc:
                sole.error = exc
            finally:
                sole.done.set()
            return

        # Coalesced multi-caller execution!
        model = cohort[0].model
        timeout = max(float(t.runtime.generation_timeout) for t in cohort)
        merged_items: list[dict] = []
        spans: list[tuple[_BatchTicket, int, int]] = []
        for t in cohort:
            assert t.items is not None
            start = len(merged_items)
            merged_items.extend(t.items)
            spans.append((t, start, len(merged_items)))

        if not merged_items:
            for t, _s, _e in spans:
                t.reply = {"ok": True, "loaded": sorted(getattr(worker, "loaded", ())), "outputs": [], "errors": []}
                t.done.set()
            return

        # Only propagate job cancellation into worker.request if EVERY caller in the cohort has cancelled;
        # otherwise let the shared GPU batch finish for the remaining live callers.
        from h3_app.jobs import CURRENT_JOB, JobCancelled

        class _CohortJobProxy:
            @property
            def cancelled(self):
                all_cancelled = all(
                    t.cancelled or (t.job is not None and t.job.cancelled.is_set()) for t in cohort
                )
                ev = threading.Event()
                if all_cancelled:
                    ev.set()
                return ev

            def check(self) -> None:
                if self.cancelled.is_set():
                    raise JobCancelled("All concurrent callers in audio batch were cancelled.")

        token = CURRENT_JOB.set(_CohortJobProxy())
        try:
            reply = send_request(
                worker,
                {"op": model, "items": merged_items, "keep_going": True},
                timeout,
            )
        except BaseException as exc:
            for t in cohort:
                if t.job is not None and t.job.cancelled.is_set():
                    try:
                        t.job.check()
                    except BaseException as job_exc:
                        t.error = job_exc
                    else:
                        t.error = exc
                else:
                    t.error = exc
                t.done.set()
            return
        finally:
            CURRENT_JOB.reset(token)

        all_outputs = list(reply.get("outputs") or [])
        all_errors = list(reply.get("errors") or [])
        loaded = list(reply.get("loaded") or sorted(getattr(worker, "loaded", ())))

        for t, start, end in spans:
            if t.job is not None and t.job.cancelled.is_set():
                try:
                    t.job.check()
                except BaseException as job_exc:
                    t.error = job_exc
                    t.done.set()
                    continue
            t_outputs = [all_outputs[i] if i < len(all_outputs) else None for i in range(start, end)]
            t_errors = [all_errors[i] if i < len(all_errors) else "" for i in range(start, end)]
            if not t.keep_going:
                first_err = next((e for e in t_errors if e), "")
                if not first_err and any(o is None for o in t_outputs):
                    first_err = f"{model} returned no output"
                if first_err:
                    t.error = make_request_failed(worker, first_err)
                    t.done.set()
                    continue
            if t.has_items_key:
                t.reply = {"ok": True, "loaded": loaded, "outputs": t_outputs, "errors": t_errors}
            else:
                t.reply = {"ok": True, "loaded": loaded, "outputs": t_outputs}
            t.done.set()
