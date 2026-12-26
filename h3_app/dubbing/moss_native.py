"""Fast-startup single-process Native `moss-serve` HTTP server (`OpenMOSS-Team/MOSS-Transcribe-Diarize`).

Modeled after `drama3_native.py`:
1. Pure-filesystem local checkpoint resolution (`HF_HUB_OFFLINE=1` before `import torch`).
2. `mincore(2)` OS page-cache residency probe + background cold-disk prefetcher warming
   runtime `.so` libraries and `model*.safetensors` shards during `import torch`.
3. Continuous-batched `MossNativeEngine` with dynamic `PAGE_SIZE = 64` Paged KV Cache,
   bucketed decode CUDA graphs, and <0.5s host-RAM `/sleep` & `/wake_up`.
4. OpenAI-compatible FastAPI endpoints (`GET /health`, `GET /v1/models`,
   `POST /v1/audio/transcriptions` supporting both RFC-2046 `multipart/form-data` without
   requiring `python-multipart` and zero-copy local `application/json` `audio_path`).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import ctypes
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any

DEFAULT_MOSS_NATIVE_MODEL = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
DEFAULT_MOSS_NATIVE_PORT = 8097
HOT_FILES_MANIFEST = "moss_hot_files.json"


# ---------------------------------------------------------------------------
# Pure-Filesystem Checkpoint Discovery (Before `import torch`)
# ---------------------------------------------------------------------------


def _hf_hub_dirs() -> list[Path]:
    dirs: list[Path] = []
    moss_cache = os.environ.get("H3_MOSS_CACHE", "").strip()
    if moss_cache:
        dirs.append(Path(moss_cache).expanduser() / "hf_hub")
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


def is_complete_moss_dir(folder: Path) -> bool:
    """True when `folder` holds required MOSS config, tokenizer, and safetensors weights."""
    if not folder.is_dir():
        return False
    for req in ("config.json", "tokenizer.json"):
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
    if (folder / "model.safetensors").is_file():
        return True
    return any(folder.glob("model*.safetensors"))


def resolve_cached_moss_dir(
    model_path_or_repo: str | Path,
    *,
    extra_roots: tuple[Path, ...] = (),
) -> Path | None:
    """Resolve a complete local MOSS checkpoint directory without importing `huggingface_hub`."""
    raw = str(model_path_or_repo or "").strip()
    if not raw:
        return None
    direct = Path(raw).expanduser()
    if is_complete_moss_dir(direct):
        return direct.resolve()
    if "/" not in raw:
        return None

    prefix = raw.replace("/", "--") + "--"
    for root in extra_roots:
        if not root.is_dir():
            continue
        try:
            matches = sorted(
                (p for p in root.iterdir() if p.name.startswith(prefix) and is_complete_moss_dir(p)),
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
            if is_complete_moss_dir(cand):
                return cand.resolve()
    return None


# ---------------------------------------------------------------------------
# Cold-Disk Page-Cache Probe & Background Prefetcher
# ---------------------------------------------------------------------------


def is_file_page_cached(path: str | Path, *, threshold: float = 0.75) -> bool:
    """Fast Linux `mincore(2)` check returning True when `path` is resident in OS page cache."""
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


class MossColdPrefetcher:
    """Warm safetensors weight shards into OS page cache while Python imports `torch`."""

    def __init__(self, model_dir: Path, *, workers: int = 4) -> None:
        self._stop = threading.Event()
        self._bytes = 0
        self._lock = threading.Lock()
        shards = sorted(model_dir.glob("model*.safetensors"))
        chunk = 8 << 20
        tasks: list[tuple[Path, int, int]] = []
        for s in shards:
            try:
                sz = s.stat().st_size
            except OSError:
                continue
            for off in range(0, sz, chunk):
                tasks.append((s, off, min(chunk, sz - off)))
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks) or 1)))
        self._futs = [self._pool.submit(self._warm_slice, p, o, ln) for p, o, ln in tasks]

    def _warm_slice(self, path: Path, offset: int, length: int) -> None:
        if self._stop.is_set():
            return
        try:
            with path.open("rb") as fh:
                fh.seek(offset)
                got = len(fh.read(length))
            with self._lock:
                self._bytes += got
        except OSError:
            pass

    def stop(self) -> float:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            return self._bytes / float(1 << 30)


# ---------------------------------------------------------------------------
# Zero-Dependency RFC 2046 Multipart Parser & FastAPI App
# ---------------------------------------------------------------------------

_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^\s;]+))', re.IGNORECASE)
_DISP_NAME_RE = re.compile(r'\bname="([^"]+)"', re.IGNORECASE)
_DISP_FILENAME_RE = re.compile(r'\bfilename="([^"]*)"', re.IGNORECASE)


def parse_multipart_form_data(body: bytes, content_type: str) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse `multipart/form-data` without requiring `python-multipart` in minimal venvs."""
    m = _BOUNDARY_RE.search(content_type or "")
    if not m:
        raise ValueError("Missing boundary in multipart/form-data Content-Type")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    parts = body.split(delim)
    for raw_part in parts[1:]:
        if raw_part.startswith(b"--"):
            break
        if raw_part.startswith(b"\r\n"):
            raw_part = raw_part[2:]
        elif raw_part.startswith(b"\n"):
            raw_part = raw_part[1:]

        sep = b"\r\n\r\n"
        idx = raw_part.find(sep)
        if idx < 0:
            sep = b"\n\n"
            idx = raw_part.find(sep)
        if idx < 0:
            continue

        hdr_text = raw_part[:idx].decode("utf-8", errors="replace")
        payload = raw_part[idx + len(sep) :]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]

        disp_line = ""
        for line in hdr_text.splitlines():
            if line.lower().startswith("content-disposition:"):
                disp_line = line
                break
        if not disp_line:
            continue
        nm = _DISP_NAME_RE.search(disp_line)
        if not nm:
            continue
        field_name = nm.group(1)
        fn = _DISP_FILENAME_RE.search(disp_line)
        if fn is not None:
            files[field_name] = (fn.group(1), payload)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _is_within_allowed_dir(candidate: Path, allowed_root: Path | None) -> bool:
    if allowed_root is None:
        return True
    try:
        candidate.resolve().relative_to(allowed_root.resolve())
        return True
    except (OSError, ValueError):
        return False


def build_moss_app(
    engine: Any,
    *,
    model_id: str = DEFAULT_MOSS_NATIVE_MODEL,
    allowed_media_dir: Path | None = None,
) -> Any:
    """Construct the OpenAI-compatible FastAPI app for `moss-serve`."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, Response

    # Expose `Request` / `Response` in module globals so `from __future__ import annotations`
    # resolves `request: Request` cleanly without importing FastAPI at module load time.
    globals()["Request"] = Request
    globals()["Response"] = Response

    if __package__:
        from .moss_engine import EngineOverloadedError
    else:
        from h3_app.dubbing.moss_engine import EngineOverloadedError

    app = FastAPI(title="moss-serve", version="1.0.0")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_id,
            "sleeping": engine.is_sleeping,
            "max_streams": engine.max_streams,
            "kv_pages": engine.kv_pool.num_pages,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": "openmoss"}],
        }

    @app.get("/is_sleeping")
    async def is_sleeping() -> dict[str, Any]:
        return {"is_sleeping": engine.is_sleeping}

    @app.post("/sleep")
    async def sleep_endpoint() -> Response:
        try:
            await asyncio.to_thread(engine.sleep)
            return JSONResponse({"status": "sleeping", "is_sleeping": True})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})

    @app.post("/wake_up")
    async def wake_endpoint() -> dict[str, Any]:
        await asyncio.to_thread(engine.wake_up)
        return {"status": "awake", "is_sleeping": False}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions_endpoint(request: Request) -> Response:
        ctype = (request.headers.get("content-type") or "").lower()
        audio_source: str | Path | bytes | None = None
        params: dict[str, Any] = {}

        if "application/json" in ctype:
            try:
                body = await request.json()
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid JSON body: {exc}"}})
            if not isinstance(body, dict):
                return JSONResponse(status_code=400, content={"error": {"message": "JSON body must be an object"}})
            params = body
            raw_path = str(body.get("audio_path") or "").strip()
            raw_b64 = str(body.get("audio") or "").strip()
            if raw_path:
                p = Path(raw_path)
                if not _is_within_allowed_dir(p, allowed_media_dir):
                    return JSONResponse(
                        status_code=403,
                        content={"error": {"message": "audio_path is outside allowed_media_dir"}},
                    )
                if not p.is_file():
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"audio_path does not exist: {raw_path}"}},
                    )
                audio_source = p
            elif raw_b64:
                if raw_b64.startswith("data:") and "," in raw_b64:
                    raw_b64 = raw_b64.split(",", 1)[1]
                try:
                    audio_source = base64.b64decode(raw_b64)
                except Exception as exc:
                    return JSONResponse(status_code=400, content={"error": {"message": f"Invalid base64 audio: {exc}"}})
            else:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": "JSON request requires `audio_path` or base64 `audio`"}},
                )
        elif "multipart/form-data" in ctype:
            try:
                raw_body = await request.body()
                fields, files = parse_multipart_form_data(raw_body, request.headers.get("content-type", ""))
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid multipart body: {exc}"}})
            if "file" not in files:
                return JSONResponse(status_code=400, content={"error": {"message": "Multipart request requires `file`"}})
            audio_source = files["file"][1]
            params = fields
        else:
            return JSONResponse(
                status_code=415,
                content={"error": {"message": f"Unsupported Content-Type: {ctype or 'missing'}"}},
            )

        try:
            prompt = str(params.get("prompt") or "")
            language = str(params.get("language") or "auto")
            resp_fmt = str(params.get("response_format") or "verbose_json").strip().lower()
            temperature = float(params["temperature"]) if params.get("temperature") not in (None, "") else 0.0
            top_p = float(params["top_p"]) if params.get("top_p") not in (None, "") else 0.95
            top_k = int(params["top_k"]) if params.get("top_k") not in (None, "") else 50
            rep_pen = (
                float(params["repetition_penalty"])
                if params.get("repetition_penalty") not in (None, "")
                else 1.0
            )
            raw_max_tok = params.get("max_new_tokens")
            max_new_tokens = int(raw_max_tok) if raw_max_tok not in (None, "") else None
        except (TypeError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"error": {"message": f"Invalid parameter: {exc}"}})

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
            result = await asyncio.to_thread(
                engine.transcribe,
                audio_source,
                prompt=prompt,
                language=language,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rep_pen,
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
        except RuntimeError as exc:
            status = 503 if "asleep" in str(exc).lower() else 500
            return JSONResponse(status_code=status, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
        finally:
            cancel_ev.set()
            watcher.cancel()

        if disconnected:
            return Response(content=b"", status_code=499)

        if resp_fmt == "text":
            return PlainTextResponse(str(result.get("text") or ""))
        if resp_fmt == "json":
            return JSONResponse({"text": str(result.get("text") or "")})
        return JSONResponse(result)

    return app


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native fast-startup MOSS-Transcribe-Diarize server (moss-serve)")
    parser.add_argument("--model-path", required=True, help="Local MOSS checkpoint folder or cached HF repo ID")
    parser.add_argument("--model-id", default=DEFAULT_MOSS_NATIVE_MODEL, help="Served model ID for /v1/models")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_MOSS_NATIVE_PORT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-streams", type=int, default=8)
    parser.add_argument("--max-context-tokens", type=int, default=131072)
    parser.add_argument("--initial-kv-pages", type=int, default=256)
    parser.add_argument("--audio-cache-entries", type=int, default=16)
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
    early_model = _peek_cli_arg(raw_argv, "--model-path", DEFAULT_MOSS_NATIVE_MODEL)

    local_dir = resolve_cached_moss_dir(early_model)
    prefetcher: MossColdPrefetcher | None = None
    page_cached = False
    if local_dir is not None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        probe_shard = next(iter(sorted(local_dir.glob("model*.safetensors"))), None)
        if probe_shard is not None:
            page_cached = is_file_page_cached(probe_shard)
            fast_enabled = os.environ.get("H3_MOSS_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"}
            if fast_enabled and not page_cached:
                prefetcher = MossColdPrefetcher(local_dir, workers=4)

    try:
        import torch
        import uvicorn

        if __package__:
            from .moss_engine import MossNativeEngine
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from h3_app.dubbing.moss_engine import MossNativeEngine

        args = parse_args(raw_argv)
        t_imports = time.monotonic() - t_boot
        resolved_dir = local_dir or resolve_cached_moss_dir(args.model_path)
        if resolved_dir is None:
            raise SystemExit(f"[moss-serve] Checkpoint directory is incomplete or missing: {args.model_path}")

        if prefetcher is not None:
            warmed_gib = prefetcher.stop()
            prefetcher = None
            print(f"[moss-serve] Cold prefetcher warmed {warmed_gib:.2f} GiB weights", flush=True)

        dev = torch.device(args.device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)

        def _stamp(msg: str) -> None:
            print(f"[moss-serve] +{time.monotonic() - t_boot:6.2f}s  {msg}", flush=True)

        t_load0 = time.monotonic()
        engine = MossNativeEngine.load(
            resolved_dir,
            device=dev,
            max_streams=args.max_streams,
            max_context_tokens=args.max_context_tokens,
            initial_kv_pages=args.initial_kv_pages,
            audio_cache_entries=args.audio_cache_entries,
            capture_graphs=not args.no_cuda_graphs,
            start_worker=True,
            stamp=_stamp,
        )
        load_s = time.monotonic() - t_load0
        total_s = time.monotonic() - t_boot
        mode = "warm-cache" if page_cached else "cold-disk"
        print(
            f"[moss-serve] Engine ready in {total_s:.2f}s ({mode}: imports={t_imports:.2f}s, "
            f"load+graphs={load_s:.2f}s, max_streams={engine.max_streams}, kv_pages={engine.kv_pool.num_pages}) "
            f"on http://{args.host}:{args.port}",
            flush=True,
        )

        app = build_moss_app(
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
