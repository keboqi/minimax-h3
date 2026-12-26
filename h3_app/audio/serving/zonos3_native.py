"""Unified fast-startup native launcher for Zyphra `zonos3-serve` (Hopper SM90 & Blackwell SM120).

Optimizes repeat and post-reboot startups once weights and compiled kernel caches exist on disk:
1. Pure-filesystem local Hugging Face snapshot resolution (`HF_HUB_OFFLINE=1`, zero Hub network calls).
2. `mincore(2)` OS page-cache residency detection: skips disk readahead on warm restarts, and on cold
   post-reboot startups prioritizes warming the exact mapped `.so` libraries (`libtorch_cuda`, `libcublasLt`,
   `libcudnn_*`, `libcufft`, `tvm_ffi`, `cuda.bindings`), imported `.pyc` bytecode (`hot_files.json`), and
   `QUACK_CACHE_DIR` / `TRITON_CACHE_DIR` / `CUDA_CACHE_PATH` across 24 reader threads before streaming weights.
3. Zero-page-fault `PinnedGpuBulkLoader`: coalesced 16 MiB multi-threaded `preadv` into a reusable pinned
   ring buffer with overlapped async CUDA H2D DMA (eliminating ~8.9M 4 KiB kernel page faults and ~900
   per-tensor synchronous GPU barriers) plus `meta`-device zero-copy module binding for `Zonos3CodecDecoder`
   and `WaveEncoder`, concurrent with CPU BPE tokenizer loading and server module pre-imports.
4. Pipelined pinned-memory + vectorized LUT NVFP4 MoE weight repacking for Hopper SM90 (`H100` / `H200`),
   bit-for-bit identical to upstream `prepare_nvfp4_moe_weights` at ~4x speed overlapped with disk reads.
5. Lean CUDA graph capture (warming each distinct kernel specialization once instead of 50+ redundant eager
   76-layer codec passes) and lazy `Zonos3CodecEncoder` + `w2v-BERT` teacher loading when `wave_encoder`
   handles all context encoding (saving ~11s startup and ~2.64 GiB VRAM while preserving `/v1/audio/continuations`).
"""

from __future__ import annotations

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

SHARED_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "lm_dense.safetensors",
    "refcomp.safetensors",
    "codec_decoder.safetensors",
    "codec_encoder.safetensors",
    "teacher.safetensors",
)
EXPERT_FILE_BY_PRECISION: dict[str, str] = {
    "q8": "lm_experts_q8.safetensors",
    "bf16": "lm_experts_bf16.safetensors",
    "nvfp4": "lm_experts_nvfp4.safetensors",
}
# Revalidate the patched internals before extending support to another upstream revision.
FAST_STARTUP_REF = "afdf4d000d1423b11fca777fa0a9ed2958ef740c"
HOT_FILES_MANIFEST = "hot_files.json"


def _hf_hub_dirs() -> list[Path]:
    dirs: list[Path] = []
    zonos_cache = os.environ.get("ZONOS3_CACHE", "").strip() or os.environ.get("H3_ZONOS3_CACHE", "").strip()
    if zonos_cache:
        dirs.append(Path(zonos_cache).expanduser() / "hf_hub")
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


def is_complete_native_dir(folder: Path, precision: str = "nvfp4") -> bool:
    """True when ``folder`` holds all required native `zonos3/` safetensors & configs for ``precision``."""
    exp = EXPERT_FILE_BY_PRECISION.get(precision)
    if not exp or not folder.is_dir():
        return False
    for name in (*SHARED_REQUIRED_FILES, exp):
        if not (folder / name).is_file():
            return False
    try:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        wave = (cfg.get("model") or {}).get("wave_encoder")
        if wave and not (folder / str(wave)).is_file():
            return False
    except (OSError, ValueError, TypeError):
        return False
    return True


def resolve_cached_native_dir(
    artifact: str | Path,
    precision: str = "nvfp4",
    revision: str | None = None,
    *,
    extra_roots: tuple[Path, ...] = (),
    allow_stale: bool = False,
) -> Path | None:
    """Resolve a complete local `zonos3/` native artifact directory without importing `huggingface_hub`."""
    raw = str(artifact or "").strip()
    if not raw:
        return None
    direct = Path(raw).expanduser()
    if is_complete_native_dir(direct, precision):
        return direct.resolve()
    if is_complete_native_dir(direct / "zonos3", precision):
        return (direct / "zonos3").resolve()
    if "/" not in raw or revision:
        return None

    slug = "models--" + raw.replace("/", "--")
    slug_low = slug.lower()
    search_hubs = [*extra_roots, *_hf_hub_dirs()]
    for hub in search_hubs:
        if not hub.is_dir():
            continue
        repo_dirs: list[Path] = []
        exact = hub / slug
        if exact.is_dir():
            repo_dirs.append(exact)
        else:
            try:
                for entry in hub.iterdir():
                    if entry.name.lower() == slug_low and entry.is_dir():
                        repo_dirs.append(entry)
            except OSError:
                pass
        for repo_dir in repo_dirs:
            candidates: list[Path] = []
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                try:
                    sha = ref_main.read_text(encoding="utf-8").strip()
                    if sha:
                        candidates.append(repo_dir / "snapshots" / sha / "zonos3")
                except OSError:
                    pass
                if candidates and is_complete_native_dir(candidates[0], precision):
                    return candidates[0].resolve()
                if not allow_stale:
                    return None
            elif not allow_stale:
                continue
            snaps = repo_dir / "snapshots"
            if snaps.is_dir():
                try:
                    ordered = sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
                    for child in ordered:
                        cand = child / "zonos3"
                        if cand not in candidates:
                            candidates.append(cand)
                except OSError:
                    pass
            for cand in candidates:
                if is_complete_native_dir(cand, precision):
                    return cand.resolve()
    return None


def is_file_page_cached(path: str | Path, *, threshold: float = 0.75) -> bool:
    """Fast Linux `mincore(2)` check (~30 us) returning True when ``path`` is already in OS page cache."""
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

    prot_read = 1
    map_shared = 1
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
            addr = libc.mmap(None, span, prot_read, map_shared, fd, off)
            if addr is None or addr == map_failed:
                return False
            try:
                rc = libc.mincore(ctypes.c_void_p(addr), span, vec)
                if rc != 0:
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


def _resolve_cache_root() -> Path | None:
    for key in ("ZONOS3_CACHE", "H3_ZONOS3_CACHE"):
        raw = os.environ.get(key, "").strip()
        if raw:
            return Path(raw).expanduser()
    quack = os.environ.get("QUACK_CACHE_DIR", "").strip()
    if quack:
        qp = Path(quack).expanduser()
        return qp.parent.parent if qp.name.startswith("sm") else qp.parent
    return None


def collect_hot_runtime_files() -> list[list[Any]]:
    """Collect exact `[path, size_bytes]` of `.so` libraries in `/proc/self/maps` and loaded `.pyc` modules."""
    found: set[str] = set()
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        try:
            for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                p = parts[5].strip()
                if not p.startswith("/") or p.endswith(" (deleted)") or p.endswith(".safetensors"):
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


def save_hot_files_manifest(cache_root: Path | None = None) -> Path | None:
    """Persist the exact post-warmup mapped `.so` + `.pyc` file list for cold-reboot prefetching."""
    root = cache_root or _resolve_cache_root()
    if root is None:
        return None
    try:
        root.mkdir(parents=True, exist_ok=True)
        files = collect_hot_runtime_files()
        if not files:
            return None
        dest = root / HOT_FILES_MANIFEST
        fd, tmp_name = tempfile.mkstemp(dir=str(root), prefix=".hot_files_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump({"version": 1, "python": sys.executable, "files": files}, fp)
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
    """Fallback hot `.so` discovery when `hot_files.json` has not been recorded yet."""
    exe = Path(sys.executable).resolve()
    venv_root = exe.parent.parent
    lib_root = venv_root / "lib"
    if not lib_root.is_dir():
        return []
    hot_nvidia_Read = ("cublas", "cudnn", "cufft", "cuda_runtime", "cuda_nvrtc", "nvjitlink", "curand")
    candidates: list[str] = []
    for sp in lib_root.glob("python*/site-packages"):
        for sub in (
            sp / "torch" / "lib",
            sp / "triton",
            sp / "cutlass",
            sp / "nvidia_cutlass_dsl",
            sp / "apache_tvm_ffi",
            sp / "cuda",
            sp / "quack",
            sp / "zonos3",
            sp / "zyphra_textnorm",
        ):
            if sub.is_dir():
                for root, _, names in os.walk(sub):
                    for n in names:
                        if n.endswith((".so", ".pyc", ".py", ".json")) or ".so." in n:
                            candidates.append(os.path.join(root, n))
        nv_dir = sp / "nvidia"
        if nv_dir.is_dir():
            for pkg in nv_dir.iterdir():
                if any(tok in pkg.name for tok in hot_nvidia_Read):
                    for root, _, names in os.walk(pkg):
                        for n in names:
                            if n.endswith(".so") or ".so." in n:
                                candidates.append(os.path.join(root, n))
    return candidates


class ColdRebootPrefetcher:
    """Two-stage cold-disk prefetcher launched at `t = 0.000s` before `import torch`.

    Stage 1 (24 threads): warms exact mapped `.so` libraries (`hot_files.json`), `.pyc` modules,
      and `QUACK_CACHE_DIR` / `TRITON_CACHE_DIR` / `CUDA_CACHE_PATH` at full SSD bandwidth so
      `import torch`, `import zonos3`, and `Engine.warmup` lazy `dlopen`s hit 100% RAM cache.
    Stage 2 (8 threads): once Stage 1 drains, pre-warms front-of-pipeline model weights
      (`lm_dense`, `codec_decoder`, `refcomp`, `wave_encoder`, `lm_experts`) until `Engine.load`
      takes over with `PinnedGpuBulkLoader`.
    """

    def __init__(self, artifact_dir: Path, precision: str, *, stage1_workers: int = 24, stage2_workers: int = 8) -> None:
        self.stop_event = threading.Event()
        self.stage1_bytes = 0
        self.stage2_bytes = 0
        self._lock = threading.Lock()

        # Gather Stage 1 (hot runtime binaries + compiled kernel caches) without blocking main thread on 3000 cold stats
        hot_entries: list[tuple[str, int]] = []
        seen: set[str] = set()
        for env_key in ("QUACK_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
            raw = os.environ.get(env_key, "").strip()
            if raw and os.path.isdir(raw):
                for root, _, names in os.walk(raw):
                    for n in names:
                        p = os.path.join(root, n)
                        if p not in seen:
                            seen.add(p)
                            hot_entries.append((p, -1))

        manifest_entries: list[tuple[str, int]] = []
        cache_root = _resolve_cache_root()
        if cache_root is not None:
            mpath = cache_root / HOT_FILES_MANIFEST
            if mpath.is_file():
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("files"), list):
                        for item in data["files"]:
                            if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str):
                                manifest_entries.append((item[0], int(item[1])))
                            elif isinstance(item, str):
                                manifest_entries.append((item, -1))
                except (OSError, ValueError, TypeError):
                    manifest_entries = []
        if not manifest_entries:
            manifest_entries = [(p, -1) for p in _discover_fallback_hot_files()]

        for p, sz in manifest_entries:
            if p not in seen:
                seen.add(p)
                hot_entries.append((p, sz))

        hot_chunk = 8 << 20
        self._stage1_queue: collections.deque[tuple[str, int, int]] = collections.deque()
        for p, sz in hot_entries:
            if sz < 0:
                # Worker stats & reads the whole file in parallel
                self._stage1_queue.append((p, 0, -1))
            elif sz == 0:
                continue
            elif sz <= hot_chunk:
                self._stage1_queue.append((p, 0, sz))
            else:
                for off in range(0, sz, hot_chunk):
                    self._stage1_queue.append((p, off, min(hot_chunk, sz - off)))

        # Gather Stage 2 (front-of-pipeline model weights)
        has_wave = (artifact_dir / "wave_encoder.safetensors").is_file()
        weight_names = [
            "config.json",
            "tokenizer.json",
            "lm_dense.safetensors",
            "codec_decoder.safetensors",
            "refcomp.safetensors",
        ]
        if has_wave:
            weight_names.append("wave_encoder.safetensors")
        else:
            weight_names.extend(["codec_encoder.safetensors", "teacher.safetensors"])
        exp_name = EXPERT_FILE_BY_PRECISION.get(precision)
        if exp_name:
            weight_names.append(exp_name)

        weight_chunk = 16 << 20
        self._stage2_queue: collections.deque[tuple[str, int, int]] = collections.deque()
        for wn in weight_names:
            wp = artifact_dir / wn
            if not wp.is_file():
                continue
            rp = os.path.realpath(wp)
            try:
                sz = os.path.getsize(rp)
                fd = os.open(rp, os.O_RDONLY)
                try:
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                        os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_SEQUENTIAL)
                finally:
                    os.close(fd)
            except OSError:
                continue
            for off in range(0, sz, weight_chunk):
                self._stage2_queue.append((rp, off, min(weight_chunk, sz - off)))

        self._stage2_slots = threading.Semaphore(stage2_workers)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=stage1_workers, thread_name_prefix="zonos3-ra")
        self._futures = [self._pool.submit(self._worker, weight_chunk) for _ in range(stage1_workers)]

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
            # Drain 100% of Stage 1 (runtime .so/.pyc + kernel caches) at full 24-thread concurrency first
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

            # Only up to `stage2_workers` threads continue into Stage 2 model weight readahead
            if self.stop_event.is_set() or not self._stage2_slots.acquire(blocking=False):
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
        self._pool.shutdown(wait=True, cancel_futures=True)
        gib = float(1 << 30)
        return (self.stage1_bytes / gib, self.stage2_bytes / gib)


class PinnedGpuBulkLoader:
    """Zero-page-fault bulk safetensors loader: coalesced 16 MiB parallel `preadv` -> reusable pinned ring -> async H2D."""

    def __init__(self, chunk_bytes: int = 16 << 20, readers: int = 16, slots: int = 16) -> None:
        import torch

        self.chunk_bytes = chunk_bytes
        self.readers = readers
        self.slots = slots
        self._ring = torch.empty((slots, chunk_bytes), dtype=torch.uint8, pin_memory=True)
        self._ring.zero_()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=readers, thread_name_prefix="zonos3-bulk")

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._ring = None

    @staticmethod
    def coalesce_windows(
        entries: list[tuple[int, int, str]],
        chunk_bytes: int,
        max_gap: int = 256 << 10,
    ) -> list[tuple[int, int, list[tuple[str, int, int, int]]]]:
        """Group sorted `(file_offset, nbytes, name)` spans into coalesced `chunk_bytes` `preadv` windows."""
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

    def load_tensors_to_device(
        self,
        path: str | Path,
        device: Any,
        names: list[str] | None = None,
        dtype_map: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        import torch

        dtype_table = {
            "F64": torch.float64,
            "F32": torch.float32,
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F8_E4M3": torch.float8_e4m3fn,
            "I8": torch.int8,
            "U8": torch.uint8,
            "I16": torch.int16,
            "I32": torch.int32,
            "I64": torch.int64,
        }
        rp = os.path.realpath(path)
        with open(rp, "rb") as fp:
            (hdr_len,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(hdr_len))
        metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
        base = 8 + hdr_len
        wanted = list(header.keys()) if names is None else names

        entries: list[tuple[int, int, str, Any, tuple[int, ...], Any]] = []
        for name in wanted:
            v = header[name]
            src_dtype = dtype_table[v["dtype"]]
            dst_dtype = dtype_map.get(name, src_dtype) if dtype_map else src_dtype
            s0, s1 = v["data_offsets"]
            entries.append((base + s0, s1 - s0, name, src_dtype, tuple(v["shape"]), dst_dtype))
        entries.sort(key=lambda e: e[0])
        if not entries:
            return {}, metadata

        dev = torch.device(device)
        out: dict[str, torch.Tensor] = {}
        raw_gpu: dict[str, torch.Tensor] = {}
        is_cuda = dev.type == "cuda"
        ctx = torch.cuda.device(dev) if is_cuda else _NullContext()
        with ctx:
            for _off, nbytes, name, src_dt, shape, dst_dt in entries:
                if nbytes == 0:
                    out[name] = torch.empty(shape, dtype=dst_dt, device=dev)
                    continue
                t = torch.empty(shape, dtype=src_dt, device=dev)
                raw_gpu[name] = t
                out[name] = t

        windows = self.coalesce_windows([(e[0], e[1], e[2]) for e in entries], self.chunk_bytes)
        copy_stream = torch.cuda.Stream(dev) if is_cuda else None
        if copy_stream is not None:
            # The allocator can recycle storage still in use on the allocating stream.
            copy_stream.wait_stream(torch.cuda.current_stream(dev))
        fd = os.open(rp, os.O_RDONLY)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass

        events: list[Any] = [None] * self.slots
        in_flight: collections.deque[
            tuple[int, int, list[tuple[str, int, int, int]], concurrent.futures.Future]
        ] = collections.deque()

        def _pread_slot(slot_ptr: int, file_off: int, nbytes: int) -> None:
            done = 0
            while done < nbytes:
                got = os.preadv(
                    fd,
                    [(ctypes.c_char * (nbytes - done)).from_address(slot_ptr + done)],
                    file_off + done,
                )
                if got <= 0:
                    raise IOError(f"{rp}: short read at {file_off + done}")
                done += got

        def _drain_oldest() -> None:
            slot_idx, _wlen, slices, fut = in_flight.popleft()
            fut.result()
            slot_tensor = self._ring[slot_idx]
            if is_cuda and copy_stream is not None:
                with torch.cuda.device(dev), torch.cuda.stream(copy_stream):
                    for name, w_rel, t_rel, slen in slices:
                        dst_bytes = raw_gpu[name].view(torch.uint8).reshape(-1)
                        dst_bytes[t_rel : t_rel + slen].copy_(slot_tensor[w_rel : w_rel + slen], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(copy_stream)
                    events[slot_idx] = ev
            else:
                for name, w_rel, t_rel, slen in slices:
                    dst_bytes = raw_gpu[name].view(torch.uint8).reshape(-1)
                    dst_bytes[t_rel : t_rel + slen].copy_(slot_tensor[w_rel : w_rel + slen])

        try:
            for w_idx, (w_off, w_len, w_slices) in enumerate(windows):
                if len(in_flight) == self.slots:
                    _drain_oldest()
                s_idx = w_idx % self.slots
                if events[s_idx] is not None:
                    events[s_idx].synchronize()
                ptr = self._ring[s_idx].data_ptr()
                fut = self._pool.submit(_pread_slot, ptr, w_off, w_len)
                in_flight.append((s_idx, w_len, w_slices, fut))
            while in_flight:
                _drain_oldest()
            if copy_stream is not None:
                copy_stream.synchronize()
                copy_stream = None
            if dtype_map:
                with ctx:
                    for _off, _nbytes, name, src_dt, _shape, dst_dt in entries:
                        if dst_dt != src_dt and name in out:
                            out[name] = out[name].to(dst_dt)
        finally:
            concurrent.futures.wait([f for *_, f in in_flight])
            os.close(fd)
            if copy_stream is not None:
                # A read/copy failed with DMA still using the pinned ring.
                copy_stream.synchronize()
        return out, metadata


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


_SCALE_TABLE_CACHE: dict[Any, Any] = {}
_CODE_BIT_LUTS_CACHE: dict[Any, tuple[Any, Any, Any, Any]] = {}


def fast_prepare_nvfp4_moe_weights_sm90(
    w13_packed: Any,
    w13_block_scale: Any,
    w13_global_scale: Any,
    w2_packed: Any,
    w2_block_scale: Any,
    w2_global_scale: Any,
    *,
    device: Any = None,
    interleaved_up_gate: bool = False,
) -> dict[str, Any]:
    """Vectorized 4-LUT bit-exact replacement for Hopper SM90 `nvfp4_moe.prepare_nvfp4_moe_weights` (~4x faster)."""
    import torch
    from zonos3.kernels import nvfp4_moe as nm

    dev = (
        torch.device(device)
        if device is not None
        else (w13_packed.device if w13_packed.is_cuda else torch.device("cuda", torch.cuda.current_device()))
    )
    if dev not in _SCALE_TABLE_CACHE:
        _SCALE_TABLE_CACHE[dev] = nm.scale_code_table(dev)

    luts = _CODE_BIT_LUTS_CACHE.get(dev)
    if luts is None:
        pair_luts = torch.zeros((4, 256), dtype=torch.int32)
        for reg in range(4):
            for byte_val in range(256):
                lo_nib = byte_val & 0xF
                hi_nib = (byte_val >> 4) & 0xF
                word = 0
                for code_bit in range(4):
                    if (lo_nib >> code_bit) & 1:
                        word |= 1 << nm.CODE_SOURCE_BIT[(reg, 0, code_bit)]
                    if (hi_nib >> code_bit) & 1:
                        word |= 1 << nm.CODE_SOURCE_BIT[(reg, 1, code_bit)]
                if word >= (1 << 31):
                    word -= 1 << 32
                pair_luts[reg, byte_val] = word
        p_dev = pair_luts.to(dev)
        luts = (p_dev[0], p_dev[1], p_dev[2], p_dev[3])
        _CODE_BIT_LUTS_CACHE[dev] = luts

    def _fast_encode_words(registers: torch.Tensor) -> torch.Tensor:
        paired = registers[..., 0].to(torch.int32) | (registers[..., 1].to(torch.int32) << 4)
        return luts[0][paired[..., 0]] | luts[1][paired[..., 1]] | luts[2][paired[..., 2]] | luts[3][paired[..., 3]]

    orig_encode = nm.encode_code_words
    orig_scale = nm.scale_code_table
    nm.encode_code_words = _fast_encode_words
    nm.scale_code_table = lambda d: _SCALE_TABLE_CACHE.setdefault(torch.device(d), orig_scale(torch.device(d)))
    try:
        return nm.prepare_nvfp4_moe_weights(
            w13_packed,
            w13_block_scale,
            w13_global_scale,
            w2_packed,
            w2_block_scale,
            w2_global_scale,
            device=dev,
            experts_per_chunk=64,
            interleaved_up_gate=interleaved_up_gate,
        )
    finally:
        nm.encode_code_words = orig_encode
        nm.scale_code_table = orig_scale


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


def install_fast_startup(
    *,
    is_sm120: bool,
    prefetcher: ColdRebootPrefetcher | None = None,
    t_boot: float | None = None,
) -> dict[str, float]:
    """Install fast bulk pinned-ring GPU loading and lean graph-capture warmup into `zonos3`."""
    import torch
    from zonos3 import engine as z_eng
    from zonos3 import lm as z_lm
    from zonos3 import safetensors as z_st
    from zonos3.codec import codec as z_codec
    from zonos3.codec import stream as z_cstream
    from zonos3.kernels import common as z_common

    t0_boot = t_boot if t_boot is not None else time.monotonic()
    verbose_timing = os.environ.get("H3_ZONOS3_TIMING", "").strip() == "1"
    phase_durations: dict[str, float] = {}

    def _stamp(msg: str) -> None:
        if verbose_timing:
            print(f"[TIMING] +{time.monotonic() - t0_boot:7.3f}s  {msg}", flush=True)

    @classmethod
    def fast_engine_load(
        cls,
        artifact=z_eng.DEFAULT_REPO_ID,
        *,
        devices=(0,),
        precision="q8",
        revision=None,
        max_streams=16,
        kv_pages=1024,
        max_queue=64,
        prefix_cache_bytes=8 << 30,
        frontend_device=None,
        codec_device=None,
        encoder_graphs=False,
        warmup=True,
        metrics=None,
    ):
        from zonos3 import wave_encoder as z_we
        from zonos3.sampling import AUDIO_DEFAULT, TEXT_DEFAULT
        from zonos3.tokenizer import SuperBPE

        phase_durations["imports"] = time.monotonic() - t0_boot
        artifact_path = z_eng.resolve_artifact(artifact, precision=precision, revision=revision)
        if prefetcher is not None:
            s1_gib, s2_gib = prefetcher.stop()
            _stamp(f"stopped_cold_prefetcher (hot_libs={s1_gib:.2f} GiB, weights={s2_gib:.2f} GiB)")

        eng = cls()
        meta = json.loads((artifact_path / "config.json").read_text(encoding="utf-8"))
        eng.cfg = z_eng.ModelConfig.from_params(meta["model"])
        eng.meta = meta
        if eng.cfg.wave_encoder and not (artifact_path / eng.cfg.wave_encoder).is_file():
            raise FileNotFoundError(
                f"{artifact_path}: config.json specifies wave_encoder {eng.cfg.wave_encoder!r}, which is missing"
            )
        eng.max_queue = max_queue
        if metrics is not None:
            eng.metrics = metrics
        eng.audio_defaults = AUDIO_DEFAULT
        eng.text_defaults = TEXT_DEFAULT
        per = 1 if precision in ("q8", "nvfp4") else 2
        if len(devices) % per:
            raise ValueError(f"{precision} replicas need {per} device(s) each; got {list(devices)}")
        groups = [list(devices[i : i + per]) for i in range(0, len(devices), per)]
        fe_dev_idx = frontend_device if frontend_device is not None else devices[0]
        z_eng.check_memory(
            z_eng.memory_plan(
                artifact_path,
                eng.cfg,
                precision,
                groups,
                max_streams,
                kv_pages,
                codec_device,
                fe_dev_idx,
                encoder_graphs,
            )
        )

        def _preimport_server_and_kernels() -> None:
            import uvicorn  # noqa: F401
            from zonos3.codec.kernels import codec_decoder_kernels, codec_kernels  # noqa: F401
            from zonos3.kernels import attention, attnres, elementwise, embed, gdn, router, sample  # noqa: F401
            from zonos3.server import app as _srv_app  # noqa: F401
            from zonos3.server import metrics as _srv_metrics  # noqa: F401

        cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="zonos3-init")
        tok_fut = cpu_pool.submit(SuperBPE.load, artifact_path / "tokenizer.json")
        preimp_fut = cpu_pool.submit(_preimport_server_and_kernels)

        bulk = PinnedGpuBulkLoader(chunk_bytes=16 << 20, readers=16, slots=16)
        t_weights = time.monotonic()
        try:
            for i, group in enumerate(groups):
                t_lm = time.monotonic()
                devs = [torch.device("cuda", d) for d in group]
                cuts = [eng.cfg.n_layers * j // len(devs) for j in range(len(devs) + 1)]
                segments = [
                    z_lm.Segment(eng.cfg, devs[j], cuts[j], cuts[j + 1], max_streams, kv_pages)
                    for j in range(len(devs))
                ]
                lm = z_lm.LM(eng.cfg, segments, max_streams, kv_pages, max_prefill_rows=1024)

                dense_path = artifact_path / "lm_dense.safetensors"
                if len(devs) == 1:
                    d0 = devs[0]
                    dense_t, _ = bulk.load_tensors_to_device(dense_path, d0)
                    dense_by_dev = {d0: dense_t}
                else:
                    dense_by_dev = {}
                    for seg in segments:
                        needed = ["queries"]
                        if seg is lm.first:
                            needed += ["emb.audio0", "emb.audio1", "emb.text"]
                        if seg is lm.last:
                            needed += ["out_norm", "head.audio", "head.text"]
                        for l in range(seg.first, seg.last):
                            needed += [
                                f"l{l}.attn_norm",
                                f"l{l}.ffn_norm",
                                f"l{l}.{'gdn_in' if eng.cfg.is_gdn(l) else 'attn_in'}",
                                f"l{l}.wo",
                                f"l{l}.ffn_in",
                                f"l{l}.{'latent_up' if eng.cfg.is_moe(l) else 'ffn_out'}",
                            ]
                            if eng.cfg.is_gdn(l):
                                needed += [f"l{l}.conv", f"l{l}.A_log", f"l{l}.dt_bias", f"l{l}.out_weight"]
                            else:
                                needed += [f"l{l}.temp_abs"]
                            if eng.cfg.is_moe(l):
                                needed += [f"l{l}.router_bias"]
                        dense_by_dev[seg.device], _ = bulk.load_tensors_to_device(dense_path, seg.device, needed)
                _stamp(f"  bulk_loaded lm_dense ({time.monotonic() - t_lm:.3f}s)")

                t_exp = time.monotonic()
                experts_path = artifact_path / f"lm_experts_{precision}.safetensors"
                direct_gpu_experts = (precision != "nvfp4") or is_sm120
                exp_by_dev: dict[torch.device, dict[str, torch.Tensor]] = {}
                if direct_gpu_experts:
                    if len(devs) == 1:
                        exp_by_dev[devs[0]], _ = bulk.load_tensors_to_device(experts_path, devs[0])
                    else:
                        for seg in segments:
                            enames = []
                            for l in range(seg.first, seg.last):
                                if eng.cfg.is_moe(l):
                                    if precision == "nvfp4":
                                        enames += [
                                            f"l{l}.w13.packed",
                                            f"l{l}.w13.block_scale",
                                            f"l{l}.w13.global_scale",
                                            f"l{l}.w2.packed",
                                            f"l{l}.w2.block_scale",
                                            f"l{l}.w2.global_scale",
                                        ]
                                    elif precision == "q8":
                                        enames += [f"l{l}.w13.q", f"l{l}.w13.s", f"l{l}.w2.q", f"l{l}.w2.s"]
                                    else:
                                        enames += [f"l{l}.w13", f"l{l}.w2"]
                            exp_by_dev[seg.device], _ = bulk.load_tensors_to_device(experts_path, seg.device, enames)
                _stamp(f"  bulk_loaded lm_experts ({time.monotonic() - t_exp:.3f}s)")

                first_d, last_d = lm.first.device, lm.last.device
                lm.emb_a0 = dense_by_dev[first_d]["emb.audio0"]
                lm.emb_a1 = dense_by_dev[first_d]["emb.audio1"]
                lm.emb_t = dense_by_dev[first_d]["emb.text"]
                lm.out_norm = dense_by_dev[last_d]["out_norm"]
                lm.head = {
                    z_lm.AUDIO: dense_by_dev[last_d]["head.audio"],
                    z_lm.TEXT: dense_by_dev[last_d]["head.text"],
                }

                for seg in segments:
                    dt = dense_by_dev[seg.device]
                    et = exp_by_dev.get(seg.device, {})
                    seg.queries = dt["queries"]
                    repacked_map: dict[int, dict[str, torch.Tensor]] = {}
                    if not direct_gpu_experts:
                        # Hopper SM90 NVFP4: stream 2 MoE layers at a time directly to GPU via PinnedGpuBulkLoader
                        # (~1.35 GiB bounded scratch, zero CPU pageable page faults) -> vectorized GPU repack.
                        moe_layers = [l for l in range(seg.first, seg.last) if eng.cfg.is_moe(l)]
                        batch_layers = 2
                        for b0 in range(0, len(moe_layers), batch_layers):
                            chunk_layers = moe_layers[b0 : b0 + batch_layers]
                            chunk_names = [
                                f"l{l}.{sfx}"
                                for l in chunk_layers
                                for sfx in (
                                    "w13.packed",
                                    "w13.block_scale",
                                    "w13.global_scale",
                                    "w2.packed",
                                    "w2.block_scale",
                                    "w2.global_scale",
                                )
                            ]
                            gpu_chunk, _ = bulk.load_tensors_to_device(experts_path, seg.device, chunk_names)
                            for l in chunk_layers:
                                repacked_map[l] = fast_prepare_nvfp4_moe_weights_sm90(
                                    gpu_chunk.pop(f"l{l}.w13.packed"),
                                    gpu_chunk.pop(f"l{l}.w13.block_scale"),
                                    gpu_chunk.pop(f"l{l}.w13.global_scale"),
                                    gpu_chunk.pop(f"l{l}.w2.packed"),
                                    gpu_chunk.pop(f"l{l}.w2.block_scale"),
                                    gpu_chunk.pop(f"l{l}.w2.global_scale"),
                                    device=seg.device,
                                    interleaved_up_gate=True,
                                )
                            del gpu_chunk
                    for l in range(seg.first, seg.last):
                        w = z_lm.LayerWeights(
                            attn_norm=dt[f"l{l}.attn_norm"],
                            ffn_norm=dt[f"l{l}.ffn_norm"],
                            mixer_in=dt[f"l{l}.{'gdn_in' if eng.cfg.is_gdn(l) else 'attn_in'}"],
                            wo=dt[f"l{l}.wo"],
                            ffn_in=dt[f"l{l}.ffn_in"],
                            ffn_out=dt[f"l{l}.{'latent_up' if eng.cfg.is_moe(l) else 'ffn_out'}"],
                        )
                        if eng.cfg.is_gdn(l):
                            w.conv, w.A_log, w.dt_bias, w.out_weight = (
                                dt[f"l{l}.conv"],
                                dt[f"l{l}.A_log"],
                                dt[f"l{l}.dt_bias"],
                                dt[f"l{l}.out_weight"],
                            )
                        else:
                            w.temp_abs = dt[f"l{l}.temp_abs"]
                        if eng.cfg.is_moe(l):
                            w.router_bias = dt[f"l{l}.router_bias"]
                            if precision == "nvfp4":
                                if is_sm120:
                                    w.nvfp4 = (
                                        et[f"l{l}.w13.packed"],
                                        et[f"l{l}.w13.block_scale"],
                                        et[f"l{l}.w13.global_scale"],
                                        et[f"l{l}.w2.packed"],
                                        et[f"l{l}.w2.block_scale"],
                                        et[f"l{l}.w2.global_scale"],
                                    )
                                else:
                                    w.nvfp4 = repacked_map[l]
                            elif precision == "q8":
                                w.w13, w.s13, w.w2, w.s2 = (
                                    et[f"l{l}.w13.q"],
                                    et[f"l{l}.w13.s"],
                                    et[f"l{l}.w2.q"],
                                    et[f"l{l}.w2.s"],
                                )
                            else:
                                w.w13, w.w2 = et[f"l{l}.w13"], et[f"l{l}.w2"]
                        seg.layers[l] = w
                    if precision == "nvfp4" and not is_sm120:
                        from zonos3.kernels.nvfp4_moe import set_next_weight_prefetch
                        from zonos3.kernels.nvfp4_moe_prefill import nvfp4_moe_prefill_workspace

                        nvfp4_moe_prefill_workspace(seg.device)
                        for l in range(seg.first, seg.last - 1):
                            if eng.cfg.is_moe(l):
                                set_next_weight_prefetch(seg.layers[l].nvfp4, seg.layers[l + 1].mixer_in)

                lm._init_runtime()

                t_cd = time.monotonic()
                c_dev = torch.device("cuda", codec_device if codec_device is not None else group[-1])
                c_state, c_meta = bulk.load_tensors_to_device(artifact_path / z_codec.DECODER_FILE, c_dev)
                with torch.device("meta"):
                    c_dec_model = z_codec.Zonos3CodecDecoder()
                c_dec_model.load_state_dict(c_state, strict=True, assign=True)
                c_dec_model = c_dec_model.eval()
                c_dec_model.headroom_db = float(c_meta["headroom_db"])
                if c_dec_model.to_external_kernel.is_cuda:
                    c_dec_model.uses_fused_trunk = z_codec.is_kernel_device(c_dec_model.to_external_kernel)
                codec = z_cstream.CodecStreams(z_codec.Decoder(c_dec_model), c_dev, max_slots=max_streams)
                _stamp(f"  bulk_loaded codec_decoder ({time.monotonic() - t_cd:.3f}s)")

                t_rc = time.monotonic()
                rc_tensors, _ = bulk.load_tensors_to_device(artifact_path / "refcomp.safetensors", lm.first.device)
                eng.refcomp_weights[lm.first.device] = rc_tensors
                _stamp(f"  bulk_loaded refcomp ({time.monotonic() - t_rc:.3f}s)")

                eng.replicas.append(z_eng.Replica(eng, i, lm, codec, prefix_cache_bytes))

            eng._frontend_device = torch.device("cuda", fe_dev_idx)
            eng._frontend_stream = torch.cuda.Stream(eng._frontend_device)
            eng._frontend = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="zonos3-frontend")
            eng._artifact = artifact_path
            eng._encoder_graphs = encoder_graphs

            if eng.has_wave_encoder:
                t_we = time.monotonic()
                we_path = artifact_path / eng.cfg.wave_encoder
                with open(os.path.realpath(we_path), "rb") as wfp:
                    (wh_len,) = struct.unpack("<Q", wfp.read(8))
                    whdr = json.loads(wfp.read(wh_len))
                wmeta = whdr.pop("__metadata__", {}) or {}
                w_dtype_map = {k: torch.float32 for k in whdr}
                we_tensors, _ = bulk.load_tensors_to_device(we_path, eng._frontend_device, dtype_map=w_dtype_map)
                layout_dict = json.loads(wmeta["layout"])
                shapes_dict = {k: tuple(v["shape"]) for k, v in whdr.items()}
                orig_sinc = z_we.sinc_kernel
                try:
                    z_we.sinc_kernel = lambda *_a, **_kw: (torch.empty(0), 0)
                    with torch.device("meta"):
                        we_model = z_we.WaveEncoder(layout_dict, shapes_dict)
                finally:
                    z_we.sinc_kernel = orig_sinc
                we_state = we_model.checkpoint_state(we_tensors)
                missing, unexpected = we_model.load_state_dict(we_state, strict=False, assign=True)
                if missing or unexpected:
                    raise ValueError(f"wave encoder weights mismatch: missing={missing}, unexpected={unexpected}")
                rs_kernel, rs_width = orig_sinc(
                    we_model.sample_rate,
                    we_model.internal_sample_rate,
                    we_model._resample_gcd,
                    lowpass_filter_width=int(layout_dict["resample"]["lowpass_filter_width"]),
                    rolloff=float(layout_dict["resample"]["rolloff"]),
                )
                we_model._resample_width = rs_width
                we_model.resample_kernel = rs_kernel.to(eng._frontend_device)
                we_model.requires_grad_(False)
                we_model.eval()
                eng.wave_encoder = we_model
                _stamp(f"  bulk_loaded wave_encoder ({time.monotonic() - t_we:.3f}s)")

            eng.tokenizer = tok_fut.result()
            preimp_fut.result()
            phase_durations["weights"] = time.monotonic() - t_weights
            _stamp(f"all_weights_and_tokenizer_ready ({phase_durations['weights']:.3f}s)")
        finally:
            cpu_pool.shutdown(wait=False)
            bulk.close()
            z_st.close_readers()

        t_warm = time.monotonic()
        if warmup:
            eng.warmup()
        phase_durations["warmup"] = time.monotonic() - t_warm

        for r in eng.replicas:
            r.start()
        return eng

    z_eng.Engine.load = fast_engine_load

    def fast_lm_capture(self, sizes=None) -> None:
        sizes = sorted(sizes or range(1, self.max_streams + 1), reverse=True)
        pools = {seg.device: torch.cuda.graph_pool_handle() for seg in self.segments}
        capture_streams = {seg.device: torch.cuda.Stream(seg.device) for seg in self.segments}
        first_b = sizes[0] if sizes else 0
        for b in sizes:
            self._dry_inputs(b)
            self.graphs.pop(("step", b), None)
            if b == first_b or (not is_sm120 and b == 8):
                self.step(b)
                self.step(b)
            elif not is_sm120:
                self.step(b)
            graphs = []
            for si, seg in enumerate(self.segments):
                with torch.cuda.device(seg.device):
                    cs = capture_streams[seg.device]
                    cs.wait_stream(torch.cuda.current_stream(seg.device))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pools[seg.device], stream=cs):
                        self._decode_segment(si, b, hop=False)
                    torch.cuda.current_stream(seg.device).wait_stream(cs)
                    graphs.append(graph)
            self.graphs[("step", b)] = graphs
        for seg in self.segments:
            torch.cuda.synchronize(seg.device)
        self._reset_dry()

    z_lm.LM.capture = fast_lm_capture

    def fast_heads_capture(self) -> None:
        from zonos3.lm import _DRY, AUDIO, TEXT

        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(self.device)
            for kind in (AUDIO, TEXT):
                inp = self.inputs[kind]
                for m in range(self.rows, 0, -1):
                    for i in range(m):
                        if kind == AUDIO:
                            inp.set_audio(i, _DRY, [0.5] * 10, [-1] * 10, [False] * 10, i % self.lm.slots)
                        else:
                            inp.set_text(i, _DRY, 0.5)
                    inp.upload()
                    self.idx[:m].zero_()
                    if m == self.rows:
                        self._body(kind, m)
                        self._body(kind, m)
                    elif not is_sm120:
                        self._body(kind, m)
                    stream.wait_stream(torch.cuda.current_stream(self.device))
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        self._body(kind, m)
                    torch.cuda.current_stream(self.device).wait_stream(stream)
                    self.graphs[(kind, m)] = g
            self.recent.fill_(-1)
            torch.cuda.synchronize(self.device)

    z_lm.Heads.capture = fast_heads_capture

    @torch.inference_mode()
    def fast_codec_capture_graphs(self) -> None:
        current_stream = torch.cuda.current_stream(self.device)
        if self.capture_stream is None:
            self.capture_stream = torch.cuda.Stream(device=self.device)
            self.graph_pool = torch.cuda.graph_pool_handle()
        seen_rows: set[int] = set()
        seen_frames: set[int] = set()
        self.capture_stream.wait_stream(current_stream)
        for row_count in reversed(self.row_buckets):
            for frame_count in reversed(self.pass_frame_buckets):
                slot_pass = self.passes[(row_count, frame_count)]
                if slot_pass.graph is not None:
                    continue
                if row_count not in seen_rows or frame_count not in seen_frames:
                    with torch.cuda.stream(self.capture_stream):
                        self.run_pass(slot_pass)
                    seen_rows.add(row_count)
                    seen_frames.add(frame_count)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    pool=self.graph_pool,
                    stream=self.capture_stream,
                    capture_error_mode="thread_local",
                ):
                    slot_pass.spectra = self.run_pass(slot_pass)
                slot_pass.graph = graph
        current_stream.wait_stream(self.capture_stream)
        torch.cuda.synchronize(self.device)

    z_cstream.Zonos3DecoderSlots.capture_graphs = fast_codec_capture_graphs

    def fast_codec_capture_all(self) -> None:
        self._call(self.slots.capture_graphs)
        slot = self.acquire()
        assert slot is not None, "capture_all needs a free slot"
        warm_pushes = (1, 1, 16)
        codes = torch.zeros((1, z_cstream.CODEBOOK_COUNT, sum(warm_pushes)), dtype=torch.long)
        pos = 0
        for fc in warm_pushes:
            self.push([slot], codes[:, :, pos : pos + fc], [fc])
            pos += fc
        self.finish(slot)
        self.release(slot)
        torch.cuda.synchronize(self.device)

    z_cstream.CodecStreams.capture_all = fast_codec_capture_all

    orig_get_encoder = z_eng.Engine._encoder

    def lazy_warm_get_encoder(self):
        was_none = self.encoder is None
        enc = orig_get_encoder(self)
        if was_none:
            enc.encode(torch.zeros(z_eng.SAMPLE_RATE, device=self._frontend_device))
        return enc

    z_eng.Engine._encoder = lazy_warm_get_encoder

    def fast_warm_encoder(self) -> None:
        from zonos3.codec.codec_encoder import ENCODE_GRAPH_BUCKET_FRAMES, LANE_FRAMES

        dev = self._frontend_device
        eager_codec_enc = os.environ.get("H3_ZONOS3_WARM_CODEC_ENCODER", "").strip().lower() in {"1", "true", "yes"}

        def warm():
            if self.has_wave_encoder and not eager_codec_enc:
                self._wave_encoder().encode(torch.zeros(z_eng.SAMPLE_RATE, device=dev))
            else:
                enc = orig_get_encoder(self)
                buckets = (
                    (*range(ENCODE_GRAPH_BUCKET_FRAMES, LANE_FRAMES, ENCODE_GRAPH_BUCKET_FRAMES), LANE_FRAMES)
                    if self._encoder_graphs
                    else (ENCODE_GRAPH_BUCKET_FRAMES, LANE_FRAMES)
                )
                for frames in buckets:
                    enc.encode(torch.randn(frames * z_eng.SAMPLE_RATE // z_eng.FRAME_RATE, device=dev) * 0.01)
                if self.has_wave_encoder:
                    self._wave_encoder().encode(torch.zeros(z_eng.SAMPLE_RATE, device=dev))
            torch.cuda.synchronize(dev)

        with self._frontend_lock:
            self._on_frontend(warm)

    z_eng.Engine._warm_encoder = fast_warm_encoder

    if verbose_timing:
        def timed_fast_warmup(self):
            tw = time.monotonic()
            from zonos3.lm import PrefillItem

            cfg = self.cfg
            for r in self.replicas:
                lm = r.lm
                with torch.cuda.device(lm.first.device), torch.inference_mode():
                    t0 = time.monotonic()
                    for n in (3, 40, 80):
                        rows = torch.full((n, cfg.n_codebooks + 1), cfg.audio_pad_id, dtype=torch.long)
                        rows[:, cfg.n_codebooks] = cfg.text_pad
                        ov = torch.zeros(1, cfg.dim, dtype=torch.bfloat16, device=lm.first.device)
                        lm.prefill([PrefillItem(0, rows, ov, torch.tensor([1]), want=True)])
                        lm.release(0)
                    torch.cuda.synchronize(lm.first.device)
                    _stamp(f"  warmup.lm_prefill ({time.monotonic()-t0:.3f}s) [compiles={z_common.compiles}]")
                    t0 = time.monotonic()
                    lm.capture()
                    _stamp(f"  warmup.lm_capture ({time.monotonic()-t0:.3f}s)")
                    t0 = time.monotonic()
                    lm.heads.capture()
                    _stamp(f"  warmup.heads_capture ({time.monotonic()-t0:.3f}s)")
                with torch.cuda.device(r.codec.device), torch.inference_mode():
                    t0 = time.monotonic()
                    r.codec.capture_all()
                    _stamp(f"  warmup.codec_capture_all ({time.monotonic()-t0:.3f}s)")
            t0 = time.monotonic()
            self._warm_encoder()
            _stamp(f"  warmup._warm_encoder ({time.monotonic()-t0:.3f}s)")
            for r in self.replicas:
                r.warm = True
            _stamp(f"Engine.warmup total ({time.monotonic()-tw:.3f}s)")

        z_eng.Engine.warmup = timed_fast_warmup

    return phase_durations


def fast_startup_enabled(env) -> bool:
    return env.get("H3_ZONOS3_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"}


def _matches_native_revision(expected: str) -> bool:
    """Check the installed VCS commit recorded by pip/uv before replacing upstream internals."""
    from importlib import metadata

    try:
        source = json.loads(metadata.distribution("zonos3").read_text("direct_url.json") or "{}")
        return bool(expected) and source.get("vcs_info", {}).get("commit_id") == expected
    except (metadata.PackageNotFoundError, OSError, ValueError, AttributeError):
        return False


def main(argv: list[str] | None = None, *, require_sm120: bool = False) -> None:
    t_boot = time.monotonic()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    verbose_timing = os.environ.get("H3_ZONOS3_TIMING", "").strip() == "1"
    fast_enabled = fast_startup_enabled(os.environ)
    if fast_enabled and not _matches_native_revision(FAST_STARTUP_REF):
        print("[zonos3-native] Unverified upstream revision. Using upstream loading and warmup.", flush=True)
        fast_enabled = False

    def _stamp(msg: str) -> None:
        if verbose_timing:
            print(f"[TIMING] +{time.monotonic() - t_boot:7.3f}s  {msg}", flush=True)

    _stamp("native_entry_start")

    early_artifact = _peek_cli_arg(raw_argv, "--artifact", "Zyphra/ZONOS3-Small")
    early_precision = _peek_cli_arg(raw_argv, "--precision", "q8")
    early_revision = _peek_cli_arg(raw_argv, "--revision", "") or None
    local_dir = resolve_cached_native_dir(early_artifact, early_precision, early_revision)

    prefetcher: ColdRebootPrefetcher | None = None
    page_cached = False
    if local_dir is not None:
        print(f"[zonos3-native] Using cached artifact {local_dir}", flush=True)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        exp_file = local_dir / EXPERT_FILE_BY_PRECISION.get(early_precision, "lm_dense.safetensors")
        page_cached = is_file_page_cached(exp_file)
        if fast_enabled and not page_cached:
            prefetcher = ColdRebootPrefetcher(local_dir, early_precision, stage1_workers=24, stage2_workers=8)
            _stamp(f"cold_prefetcher_started ({local_dir})")
        else:
            _stamp(f"page_cache_warm ({local_dir})")

    try:
        import torch

        _stamp("imported_torch")
        from zonos3 import serve

        _stamp("imported_zonos3_serve")

        args = serve.parse_args(raw_argv)
        cap = (
            torch.cuda.get_device_capability(args.devices[0])
            if (args.devices and torch.cuda.is_available())
            else None
        )
        if require_sm120 and (args.precision != "nvfp4" or len(args.devices) != 1 or cap != (12, 0)):
            raise SystemExit("SM120 adapter requires a single SM120 GPU and native NVFP4 weights")

        is_sm120 = args.precision == "nvfp4" and len(args.devices) == 1 and cap == (12, 0)
        if args.devices:
            torch.cuda.set_device(args.devices[0])
        if is_sm120:
            if __package__:
                from . import zonos3_sm120 as sm
            else:
                import zonos3_sm120 as sm
            sm.install()

        phases: dict[str, float] = {}
        if fast_enabled:
            phases = install_fast_startup(is_sm120=is_sm120, prefetcher=prefetcher, t_boot=t_boot)

        effective_argv = list(raw_argv)
        if local_dir is not None:
            effective_argv = [*effective_argv, "--artifact", str(local_dir)]

        orig_build_server = serve.build_server

        def _hooked_build_server(*b_args, **b_kwargs):
            app, srv = orig_build_server(*b_args, **b_kwargs)
            total_s = time.monotonic() - t_boot
            mode = "warm-cache" if page_cached else "cold-disk"
            arch = "sm120" if is_sm120 else f"sm{cap[0]}{cap[1]}" if cap else "cuda"
            if phases:
                print(
                    f"[zonos3-native] Engine ready in {total_s:.2f}s ({arch}, {args.precision}, {mode}: "
                    f"imports={phases.get('imports', 0.0):.2f}s, weights={phases.get('weights', 0.0):.2f}s, "
                    f"warmup={phases.get('warmup', 0.0):.2f}s)",
                    flush=True,
                )
            threading.Thread(target=save_hot_files_manifest, name="zonos3-hot-manifest", daemon=True).start()
            return app, srv

        serve.build_server = _hooked_build_server
        try:
            serve.main(effective_argv)
        finally:
            serve.build_server = orig_build_server
    finally:
        if prefetcher is not None:
            prefetcher.stop()


if __name__ == "__main__":
    main()
