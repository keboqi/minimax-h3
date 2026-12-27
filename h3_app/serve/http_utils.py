"""HTTP/multipart parsing, media path policy, model-ID routing, and leased execution helpers (`h3_app.serve.http_utils`)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import re
import threading
from typing import Any, Callable

from .audio_io import float_wav_to_pcm16_bytes
from .memory import EngineOverloadedError, ModelSupervisor
from .registry import kind_aliases

NO_AUDIO_FRAMES = "generated no audio frames"

_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^\s;]+))', re.IGNORECASE)
_DISP_NAME_RE = re.compile(r'\bname="([^"]+)"', re.IGNORECASE)
_DISP_FILENAME_RE = re.compile(r'\bfilename="([^"]*)"', re.IGNORECASE)


class ModelKindMismatchError(ValueError):
    """Raised when an explicit model ID is registered under a different runner kind than an endpoint requires."""


def parse_multipart_form_data(body: bytes, content_type: str) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Zero-dependency RFC-2046 `multipart/form-data` parser (no `python-multipart` required)."""
    m = _BOUNDARY_RE.search(content_type or "")
    if not m:
        raise ValueError("Missing boundary in multipart/form-data Content-Type")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    for raw_part in body.split(delim)[1:]:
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

        disp_line = next((ln for ln in hdr_text.splitlines() if ln.lower().startswith("content-disposition:")), "")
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


def decode_inline_audio_field(raw_val: str) -> bytes:
    val = str(raw_val or "").strip()
    if val.startswith("data:") and "," in val:
        val = val.split(",", 1)[1]
    return base64.b64decode(val)


class MediaPathPolicy:
    """Validates local media path references against an allowlist of local media roots."""

    def __init__(self, initial_dirs: list[Path] | None = None, *, restrict: bool = False) -> None:
        self._lock = threading.Lock()
        self._roots: list[Path] = []
        self.restrict = bool(restrict or initial_dirs)
        for d in initial_dirs or ():
            self.add_dir(d)

    def add_dir(self, folder: Path | str | None) -> None:
        if not folder:
            return
        resolved = Path(folder).expanduser().resolve()
        with self._lock:
            if resolved not in self._roots:
                self._roots.append(resolved)

    def is_allowed(self, candidate: Path) -> bool:
        with self._lock:
            if not self.restrict or not self._roots:
                return True
            roots = list(self._roots)
        try:
            rp = candidate.resolve()
        except OSError:
            return False
        return any(rp.is_relative_to(root) for root in roots)


class GatewayContext:
    """Shared gateway state, model/alias resolver, media validation, SSE, and leased execution helpers."""

    def __init__(
        self,
        supervisor: ModelSupervisor,
        *,
        model_kinds: dict[str, str] | None = None,
        allowed_media_dirs: list[Path] | None = None,
        restrict_media_paths: bool = False,
        default_cache_dir: Path | None = None,
        allow_dynamic_register: bool = True,
    ) -> None:
        self.supervisor = supervisor
        self.media_policy = MediaPathPolicy(allowed_media_dirs, restrict=restrict_media_paths)
        self.default_cache_dir = default_cache_dir
        self.allow_dynamic_register = bool(allow_dynamic_register)
        self._kinds_lock = threading.Lock()
        self._kinds_map: dict[str, str] = {}
        self._aliases: dict[str, str] = {}
        for existing_mid, existing_kind in (model_kinds or {}).items():
            self.record_kind(existing_mid, existing_kind)

    @staticmethod
    def stamp(msg: str) -> None:
        print(f"[h3-serve] {msg}", flush=True)

    def record_kind(self, model_id: str, kind: str) -> None:
        with self._kinds_lock:
            self._kinds_map[model_id] = kind
            for alias_id in kind_aliases(kind):
                if model_id != alias_id:
                    self._aliases.setdefault(alias_id, model_id)

    def kind_of(self, model_id: str) -> str:
        with self._kinds_lock:
            return self._kinds_map.get(model_id, "")

    def snapshot_kinds_and_aliases(self) -> tuple[dict[str, str], dict[str, str]]:
        with self._kinds_lock:
            return dict(self._kinds_map), dict(self._aliases)

    def resolve_model_id(self, requested: str | None, *, allowed_kinds: set[str] | None = None) -> str:
        req = str(requested or "").strip()
        reg = set(self.supervisor.registered_models())

        with self._kinds_lock:
            if req:
                target: str | None = None
                if req in reg:
                    target = req
                elif req in self._aliases and self._aliases[req] in reg:
                    target = self._aliases[req]
                else:
                    req_low = req.lower()
                    ci_reg = [m for m in reg if m.lower() == req_low]
                    if len(ci_reg) == 1:
                        target = ci_reg[0]
                    else:
                        ci_alias = [
                            self._aliases[a]
                            for a in self._aliases
                            if a.lower() == req_low and self._aliases[a] in reg
                        ]
                        if len(ci_alias) == 1:
                            target = ci_alias[0]

                if target is None:
                    raise KeyError(
                        f"Model {req!r} is not registered on h3-serve (registered: {sorted(reg)})"
                    )
                if allowed_kinds is not None:
                    actual_kind = self._kinds_map.get(target, "")
                    if actual_kind not in allowed_kinds:
                        raise ModelKindMismatchError(
                            f"Model {target!r} has kind {actual_kind!r}, which cannot serve endpoint requiring {sorted(allowed_kinds)}"
                        )
                return target

            candidates = (
                [m for m in reg if self._kinds_map.get(m) in allowed_kinds]
                if allowed_kinds is not None
                else list(reg)
            )
            if not candidates:
                raise KeyError(
                    f"No registered model on h3-serve matches kinds {sorted(allowed_kinds) if allowed_kinds else 'any'} "
                    f"(registered: {sorted(reg)})"
                )
            if len(candidates) == 1:
                return candidates[0]
            awake = [
                m
                for m in candidates
                if (r := self.supervisor.get_loaded(m)) is not None and not r.is_sleeping
            ]
            if len(awake) == 1:
                return awake[0]
            loaded = [m for m in candidates if self.supervisor.get_loaded(m) is not None]
            if len(loaded) == 1:
                return loaded[0]
            return sorted(candidates)[0]

    def resolve_for_endpoint(self, requested: Any, *, allowed_kinds: set[str]) -> tuple[str | None, Any]:
        """Resolve `(model_id, error_response)` with standard 400/404 JSON error responses."""
        from fastapi.responses import JSONResponse

        try:
            return self.resolve_model_id(requested, allowed_kinds=allowed_kinds), None
        except ModelKindMismatchError as exc:
            return None, JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return None, JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

    @staticmethod
    def start_disconnect_watcher(request: Any, cancel_ev: threading.Event) -> tuple[asyncio.Task[None], Callable[[], bool]]:
        disconnected = False

        async def _watch() -> None:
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

        return asyncio.create_task(_watch()), (lambda: disconnected)

    @staticmethod
    def sse_from_sync_iter(
        make_iter: Callable[[threading.Event], Any],
        *,
        on_finish: Callable[[], None],
        serialize: Callable[[Any], str] | None = None,
        emit_error_event: bool = False,
    ) -> Any:
        from fastapi.responses import StreamingResponse

        cancel_ev = threading.Event()

        async def _sse_gen():
            loop = asyncio.get_running_loop()
            q_async: asyncio.Queue[Any] = asyncio.Queue()

            def _put(val: Any) -> None:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(q_async.put_nowait, val)

            def _produce() -> None:
                try:
                    for item in make_iter(cancel_ev):
                        _put(item)
                    _put(None)
                except BaseException as exc:
                    _put(exc)
                finally:
                    on_finish()

            threading.Thread(target=_produce, daemon=True).start()
            try:
                while True:
                    item = await q_async.get()
                    if item is None:
                        yield "data: [DONE]\n\n"
                        break
                    if isinstance(item, BaseException):
                        if emit_error_event:
                            yield f"data: {json.dumps({'type': 'error', 'message': str(item)})}\n\n"
                            break
                        raise item
                    payload = serialize(item) if serialize is not None else str(item)
                    yield f"data: {payload}\n\n"
            finally:
                cancel_ev.set()

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    def resolve_media_source(
        self,
        item: dict[str, Any],
        label: str,
        *,
        path_keys: tuple[str, ...],
        b64_keys: tuple[str, ...],
        kind_noun: str,
    ) -> tuple[Path | bytes | None, Any]:
        from fastapi.responses import JSONResponse

        raw_path = next((str(item.get(k) or "").strip() for k in path_keys if str(item.get(k) or "").strip()), "")
        raw_b64 = next((str(item.get(k) or "").strip() for k in b64_keys if str(item.get(k) or "").strip()), "")
        if raw_path:
            p = Path(raw_path)
            if not self.media_policy.is_allowed(p):
                return None, JSONResponse(
                    status_code=403,
                    content={"error": {"message": f"{label} {path_keys[0]} is outside allowed_media_dir"}},
                )
            if not p.is_file():
                return None, JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"{label} {path_keys[0]} does not exist: {raw_path}"}},
                )
            return p.resolve(), None
        if raw_b64:
            try:
                return decode_inline_audio_field(raw_b64), None
            except Exception as exc:
                return None, JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"Invalid base64 {kind_noun} in {label}: {exc}"}},
                )
        return None, JSONResponse(
            status_code=400,
            content={"error": {"message": f"{label} requires `{path_keys[0]}` or base64 `{b64_keys[0]}`"}},
        )

    def resolve_media_batch(
        self,
        body: dict[str, Any],
        *,
        list_key: str,
        path_keys: tuple[str, ...],
        b64_keys: tuple[str, ...],
        kind_noun: str,
    ) -> tuple[list[Path | bytes] | None, list[dict[str, Any]] | None, Any]:
        """Resolve either `body[list_key]` (list of dicts) or single `body` media source."""
        from fastapi.responses import JSONResponse

        raw_items = body.get(list_key)
        sources: list[Path | bytes] = []
        items_out: list[dict[str, Any]] = []
        if isinstance(raw_items, list):
            for idx, item in enumerate(raw_items):
                if not isinstance(item, dict):
                    return None, None, JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"{list_key}[{idx}] must be an object"}},
                    )
                src, err_resp = self.resolve_media_source(
                    item,
                    f"{list_key}[{idx}]",
                    path_keys=path_keys,
                    b64_keys=b64_keys,
                    kind_noun=kind_noun,
                )
                if err_resp is not None:
                    return None, None, err_resp
                assert src is not None
                sources.append(src)
                items_out.append(item)
            return sources, items_out, None

        src, err_resp = self.resolve_media_source(
            body,
            "request",
            path_keys=path_keys,
            b64_keys=b64_keys,
            kind_noun=kind_noun,
        )
        if err_resp is not None:
            return None, None, err_resp
        assert src is not None
        return [src], [body], None

    def parse_references_list(
        self,
        raw_refs: Any,
        *,
        require_text: bool,
    ) -> tuple[list[tuple[Path | bytes, str]] | None, Any]:
        from fastapi.responses import JSONResponse

        if not raw_refs:
            return [], None
        if not isinstance(raw_refs, list):
            return None, JSONResponse(status_code=400, content={"error": {"message": "references must be a list"}})
        parsed: list[tuple[Path | bytes, str]] = []
        for idx, item in enumerate(raw_refs):
            if not isinstance(item, dict):
                return None, JSONResponse(
                    status_code=400, content={"error": {"message": f"references[{idx}] must be an object"}}
                )
            transcript = str(item.get("text") or "").strip()
            if require_text and not transcript:
                return None, JSONResponse(
                    status_code=400, content={"error": {"message": f"references[{idx}].text must not be empty"}}
                )
            if item.get("audio_path"):
                ref_path = Path(str(item["audio_path"])).resolve()
                if not self.media_policy.is_allowed(ref_path):
                    return None, JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"references[{idx}].audio_path is outside allowed_media_dir"}},
                    )
                if not ref_path.is_file():
                    return None, JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"Reference audio file not found: {ref_path}"}},
                    )
                parsed.append((ref_path, transcript))
            elif item.get("audio") or item.get("base64") or item.get("data"):
                raw_b64 = str(item.get("audio") or item.get("base64") or item.get("data"))
                try:
                    parsed.append((decode_inline_audio_field(raw_b64), transcript))
                except Exception as exc:
                    return None, JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"Invalid base64 audio in references[{idx}]: {exc}"}},
                    )
            else:
                return None, JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"references[{idx}] requires audio_path or audio"}},
                )
        return parsed, None

    async def run_leased_call(
        self,
        request: Any,
        mid: str,
        fn: Callable[[Any, threading.Event], Any],
        *,
        binary_media_type: str | None = None,
    ) -> Any:
        """Acquire a model lease, run `fn(runner, cancel_ev)` in a worker thread with disconnect watching, and format HTTP response."""
        from fastapi.responses import JSONResponse, Response

        try:
            lease = await asyncio.to_thread(self.supervisor.acquire_lease, mid)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        cancel_ev = threading.Event()
        watcher, was_disconnected = self.start_disconnect_watcher(request, cancel_ev)
        try:
            res = await asyncio.to_thread(fn, lease.runner, cancel_ev)
        except asyncio.CancelledError:
            cancel_ev.set()
            raise
        except EngineOverloadedError as exc:
            return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
        finally:
            cancel_ev.set()
            watcher.cancel()
            lease.release()

        if was_disconnected():
            return Response(content=b"" if binary_media_type else "", status_code=499)
        if binary_media_type and isinstance(res, (bytes, bytearray)):
            return Response(content=bytes(res), media_type=binary_media_type)
        return JSONResponse(res)


__all__ = [
    "GatewayContext",
    "MediaPathPolicy",
    "ModelKindMismatchError",
    "NO_AUDIO_FRAMES",
    "decode_inline_audio_field",
    "float_wav_to_pcm16_bytes",
    "parse_multipart_form_data",
]
