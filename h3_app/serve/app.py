"""Unified `h3-serve` FastAPI HTTP + WebSocket gateway (`h3_app.serve.app`).

Exposes OpenAI-compatible and H3 Studio lifecycle endpoints for all 8 consolidated models
sharing one CUDA context and `ModelSupervisor` with `<0.5s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
import re
import struct
import threading
from typing import Any, Callable

import numpy as np

from .memory import EngineOverloadedError, ModelSupervisor
from .registry import (
    ModelSpec,
    default_estimated_footprint_mib,
    effective_spec_signature,
    infer_model_kind,
    register_model_spec,
    resolve_local_checkpoint_dir,
)

NO_AUDIO_FRAMES = "generated no audio frames"


class ModelKindMismatchError(ValueError):
    """Raised when an explicit model ID is registered under a different runner kind than an endpoint requires."""

_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^\s;]+))', re.IGNORECASE)
_DISP_NAME_RE = re.compile(r'\bname="([^"]+)"', re.IGNORECASE)
_DISP_FILENAME_RE = re.compile(r'\bfilename="([^"]*)"', re.IGNORECASE)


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


def float_wav_to_pcm16_bytes(wav_bytes: bytes) -> bytes:
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return wav_bytes
    pos = 12
    fmt_tag = 1
    bits = 16
    data_bytes = b""
    while pos + 8 <= len(wav_bytes):
        cid = wav_bytes[pos : pos + 4]
        (csz,) = struct.unpack_from("<I", wav_bytes, pos + 4)
        b0 = pos + 8
        b1 = min(len(wav_bytes), b0 + csz)
        if cid == b"fmt " and csz >= 16:
            fmt_tag, _ch, _sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", wav_bytes, b0)
        elif cid == b"data":
            data_bytes = wav_bytes[b0:b1]
            break
        pos = b0 + csz + (csz & 1)
    if fmt_tag == 3 and bits == 32 and data_bytes:
        arr = np.frombuffer(data_bytes, dtype="<f4")
        return np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
    if fmt_tag == 1 and bits == 16 and data_bytes:
        return data_bytes
    return wav_bytes


class MediaPathPolicy:
    """Validates local `audio_path` references against an allowlist of local media roots."""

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


def build_h3_serve_app(
    supervisor: ModelSupervisor,
    *,
    model_kinds: dict[str, str] | None = None,
    allowed_media_dirs: list[Path] | None = None,
    restrict_media_paths: bool = False,
    default_cache_dir: Path | None = None,
    allow_dynamic_register: bool = True,
) -> Any:
    """Construct the unified `h3-serve` FastAPI HTTP + WebSocket application."""
    from fastapi import Body, FastAPI, Request, WebSocket
    from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

    globals()["Request"] = Request
    globals()["Response"] = Response
    globals()["WebSocket"] = WebSocket

    kinds_lock = threading.Lock()
    kinds_map: dict[str, str] = dict(model_kinds or {})
    aliases: dict[str, str] = {}
    media_policy = MediaPathPolicy(allowed_media_dirs, restrict=restrict_media_paths)

    def _record_kind(mid: str, kind: str) -> None:
        with kinds_lock:
            kinds_map[mid] = kind
            if kind == "drama3":
                for alias_id in ("fishaudio/drama-3", "drama-3"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "moss":
                for alias_id in ("OpenMOSS-Team/MOSS-Transcribe-Diarize", "moss-transcribe"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "s2pro" and mid != "fishaudio/s2-pro":
                aliases.setdefault("fishaudio/s2-pro", mid)
            if kind == "qwen_voice":
                for alias_id in ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen-voicedesign"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "qwen_aligner":
                for alias_id in ("Qwen/Qwen3-ForcedAligner-0.6B", "qwen3-forced-aligner", "qwen-aligner"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "qwen_asr":
                for alias_id in ("Qwen/Qwen3-ASR-1.7B", "qwen3-asr-1.7b", "qwen3-asr"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "cohere_transcribe":
                for alias_id in ("CohereLabs/cohere-transcribe-2.0", "cohere-transcribe-2.0", "cohere-transcribe"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "hymt2":
                for alias_id in ("tencent/Hy-MT2-1.8B", "hy-mt2-1.8b", "hymt2"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "depth_pro2":
                for alias_id in ("depthpro2", "depth-pro-2"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "moge3":
                for alias_id in ("moge3", "moge-3", "moge3-vitg"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "kandinsky_imagesr":
                for alias_id in ("kandinskylab/Kandinsky-ImageSR-2.0-Flash", "kandinsky-imagesr-flash", "kandinsky-imagesr"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "wespeaker":
                for alias_id in ("pyannote/wespeaker-voxceleb-resnet34-LM", "wespeaker"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "voice_isolator":
                for alias_id in ("inworld/voice-isolator-v1.5", "voice-isolator"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "nemotron_diar":
                for alias_id in ("nvidia/Nemotron-3-Diarization", "nemotron-3-diarization", "nemotron-diar"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "nemotron_transcribe":
                for alias_id in (
                    "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
                    "nemotron-3.5-transcribe",
                    "nemotron-transcribe",
                ):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "sr_corrnet":
                for alias_id in ("shinuh/sr-corrnet-ss-1ch-wsj-fix-2spk", "sr-corrnet"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "unlimited_svg":
                for alias_id in ("baidu/Unlimited-SVG", "unlimited-svg"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "stable_audio3":
                for alias_id in ("stabilityai/stable-audio-3-medium", "stable-audio-3-medium"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "zonos3":
                for alias_id in ("zonos3-small", "Zyphra/ZONOS3-Small"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)
            if kind == "fish_realtime" and mid != "fishaudio/realtime1-mini-thinker":
                aliases.setdefault("fishaudio/realtime1-mini-thinker", mid)
            if kind == "amphion_live":
                for alias_id in ("AmphionLive/AmphionLive-1.0-9B", "amphion-live", "amphionlive"):
                    if mid != alias_id:
                        aliases.setdefault(alias_id, mid)

    for existing_mid, existing_kind in list(kinds_map.items()):
        _record_kind(existing_mid, existing_kind)

    def _resolve_model_id(requested: str | None, *, allowed_kinds: set[str] | None = None) -> str:
        req = str(requested or "").strip()
        reg = set(supervisor.registered_models())

        with kinds_lock:
            if req:
                target: str | None = None
                if req in reg:
                    target = req
                elif req in aliases and aliases[req] in reg:
                    target = aliases[req]
                else:
                    req_low = req.lower()
                    ci_reg = [m for m in reg if m.lower() == req_low]
                    if len(ci_reg) == 1:
                        target = ci_reg[0]
                    else:
                        ci_alias = [aliases[a] for a in aliases if a.lower() == req_low and aliases[a] in reg]
                        if len(ci_alias) == 1:
                            target = ci_alias[0]

                if target is None:
                    raise KeyError(
                        f"Model {req!r} is not registered on h3-serve (registered: {sorted(reg)})"
                    )
                if allowed_kinds is not None:
                    actual_kind = kinds_map.get(target, "")
                    if actual_kind not in allowed_kinds:
                        raise ModelKindMismatchError(
                            f"Model {target!r} has kind {actual_kind!r}, which cannot serve endpoint requiring {sorted(allowed_kinds)}"
                        )
                return target

            # Automatic selection ONLY when caller omitted `model`
            candidates = (
                [m for m in reg if kinds_map.get(m) in allowed_kinds]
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
                if (r := supervisor.get_loaded(m)) is not None and not r.is_sleeping
            ]
            if len(awake) == 1:
                return awake[0]
            loaded = [m for m in candidates if supervisor.get_loaded(m) is not None]
            if len(loaded) == 1:
                return loaded[0]
            return sorted(candidates)[0]

    def _stamp(msg: str) -> None:
        print(f"[h3-serve] {msg}", flush=True)

    app = FastAPI(title="h3-serve", version="1.0.0")
    app.state.supervisor = supervisor
    app.state.media_policy = media_policy

    # ------------------------------------------------------------------
    # Health, Discovery & Lifecycle Endpoints
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health(model: str | None = None) -> Response:
        snap = supervisor.status_snapshot()
        models_dict = snap.get("models") or {}
        if model:
            try:
                resolved = _resolve_model_id(model)
            except KeyError:
                return JSONResponse(status_code=404, content={"status": "missing", "model": model})
            minfo = models_dict.get(resolved) or {"state": "unloaded"}
            return JSONResponse(
                {
                    "status": "ok",
                    "engine": "h3-serve",
                    "model": resolved,
                    "sleeping": minfo.get("state") == "sleeping",
                    **minfo,
                    "free_vram_mib": snap.get("free_vram_mib"),
                    "total_vram_mib": snap.get("total_vram_mib"),
                }
            )
        loaded_states = [v.get("state") for v in models_dict.values() if v.get("state") != "unloaded"]
        all_sleeping = bool(loaded_states) and all(st == "sleeping" for st in loaded_states)
        primary_model = next(iter(models_dict), "")
        return JSONResponse(
            {
                "status": "ok",
                "engine": "h3-serve",
                "model": primary_model,
                "sleeping": all_sleeping,
                **snap,
            }
        )

    @app.get("/is_sleeping")
    async def is_sleeping(model: str | None = None) -> dict[str, Any]:
        if model:
            try:
                resolved = _resolve_model_id(model)
                runner = supervisor.get_loaded(resolved)
                return {"is_sleeping": bool(runner is not None and runner.is_sleeping), "model": resolved}
            except KeyError:
                return {"is_sleeping": False, "model": model}
        snap = supervisor.status_snapshot().get("models") or {}
        loaded = [v for v in snap.values() if v.get("state") != "unloaded"]
        return {"is_sleeping": bool(loaded) and all(v.get("state") == "sleeping" for v in loaded)}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        snap = supervisor.status_snapshot().get("models") or {}
        data: list[dict[str, Any]] = []
        with kinds_lock:
            k_copy = dict(kinds_map)
            a_copy = dict(aliases)
        for mid in sorted(snap):
            data.append(
                {
                    "id": mid,
                    "object": "model",
                    "owned_by": "h3-serve",
                    "kind": k_copy.get(mid, ""),
                    **snap[mid],
                }
            )
        for alias_id, target_id in sorted(a_copy.items()):
            if alias_id not in snap and target_id in snap:
                data.append(
                    {
                        "id": alias_id,
                        "object": "model",
                        "owned_by": "h3-serve",
                        "alias_of": target_id,
                    }
                )
        return {"object": "list", "data": data}

    @app.post("/v1/models/register")
    async def register_model_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        if not allow_dynamic_register:
            return JSONResponse(status_code=403, content={"error": {"message": "Dynamic registration is disabled"}})
        client_host = (request.client.host if request.client else "") or ""
        if client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
            return JSONResponse(
                status_code=403,
                content={"error": {"message": "Dynamic model registration is restricted to loopback clients"}},
            )
        model_id = str(body.get("model_id") or "").strip()
        raw_path = str(body.get("model_path") or "").strip()
        raw_kind = str(body.get("kind") or "").strip().lower()
        options = body.get("options") if isinstance(body.get("options"), dict) else {}
        eager_load = bool(body.get("load", False))
        allowed_media = str(body.get("allowed_media_dir") or "").strip()
        if allowed_media:
            media_policy.add_dir(allowed_media)

        if not model_id or not raw_path:
            return JSONResponse(status_code=400, content={"error": {"message": "model_id and model_path are required"}})
        resolved_dir = resolve_local_checkpoint_dir(raw_path, kind=raw_kind)
        if resolved_dir is None:
            p = Path(raw_path).expanduser()
            if p.is_dir() or (raw_kind in {"depth_pro2", "moge3", "kandinsky_imagesr", "wespeaker", "voice_isolator", "sr_corrnet"} and p.is_file()):
                resolved_dir = p.resolve()
            else:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"Checkpoint directory is incomplete or missing: {raw_path}"}},
                )
        try:
            kind = raw_kind or infer_model_kind(model_id, resolved_dir)
            est_mib = float(body.get("estimated_footprint_mib") or default_estimated_footprint_mib(kind, resolved_dir))
            spec = ModelSpec(
                model_id=model_id,
                kind=kind,
                model_path=resolved_dir,
                estimated_footprint_mib=est_mib,
                options=dict(options),
            )
            new_sig = effective_spec_signature(spec, default_cache_dir=default_cache_dir)
            old_sig = supervisor.get_spec_signature(model_id)
            existing = supervisor.get_loaded(model_id)
            if existing is not None and old_sig != new_sig:
                if supervisor.is_model_busy(model_id):
                    return JSONResponse(
                        status_code=409,
                        content={
                            "error": {
                                "message": (
                                    f"Model {model_id!r} is currently busy with active requests and cannot be "
                                    "reconfigured in-flight."
                                )
                            }
                        },
                    )
                await asyncio.to_thread(supervisor.unload_model, model_id)
                existing = None
            if existing is None:
                register_model_spec(supervisor, spec, default_cache_dir=default_cache_dir, stamp=_stamp)
            _record_kind(model_id, kind)
            if eager_load:
                def _warm_load() -> None:
                    with supervisor.lease(model_id):
                        pass

                await asyncio.to_thread(_warm_load)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        snap = supervisor.status_snapshot().get("models", {}).get(model_id, {"state": "unloaded"})
        return JSONResponse({"status": "ok", "model_id": model_id, "kind": kind, **snap})

    @app.post("/sleep")
    async def sleep_endpoint(request: Request) -> Response:
        target_model = request.query_params.get("model", "").strip()
        if not target_model:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    target_model = str(body.get("model") or "").strip()
            except Exception:
                pass
        try:
            if target_model:
                resolved = _resolve_model_id(target_model)
                await asyncio.to_thread(supervisor.sleep_model, resolved)
                return JSONResponse({"status": "sleeping", "is_sleeping": True, "model": resolved})
            slept = await asyncio.to_thread(supervisor.sleep_all)
            busy = supervisor.busy_models()
            if busy:
                return JSONResponse(
                    status_code=409,
                    content={
                        "status": "busy",
                        "is_sleeping": False,
                        "slept": slept,
                        "busy": busy,
                        "error": {"message": f"Models busy with active requests: {busy}"},
                    },
                )
            return JSONResponse({"status": "sleeping", "is_sleeping": True, "slept": slept})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})

    @app.post("/wake_up")
    async def wake_endpoint(request: Request) -> Response:
        target_model = request.query_params.get("model", "").strip()
        if not target_model:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    target_model = str(body.get("model") or "").strip()
            except Exception:
                pass
        try:
            if target_model:
                resolved = _resolve_model_id(target_model)
                await asyncio.to_thread(supervisor.acquire, resolved)
                return JSONResponse({"status": "awake", "is_sleeping": False, "model": resolved})
            snap = supervisor.status_snapshot().get("models") or {}
            woke: list[str] = []
            for mid, info in snap.items():
                if info.get("state") == "sleeping":
                    await asyncio.to_thread(supervisor.wake_model, mid)
                    woke.append(mid)
            return JSONResponse({"status": "awake", "is_sleeping": False, "woke": woke})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/release")
    async def release_endpoint(request: Request) -> Response:
        need_mib = 0.0
        exclude: set[str] = set()
        unload_all = False
        force_unload = False
        try:
            body = await request.json()
            if isinstance(body, dict):
                need_mib = float(body.get("need_free_mib") or 0.0)
                raw_excl = body.get("exclude") or []
                if isinstance(raw_excl, list):
                    exclude = {str(x) for x in raw_excl if x}
                unload_all = bool(body.get("unload", False))
                force_unload = bool(body.get("force", False))
        except Exception:
            pass
        if unload_all:
            unloaded_models: list[str] = []
            busy_models: list[str] = []
            for mid in list(supervisor.registered_models()):
                if mid in exclude:
                    continue
                if not force_unload and supervisor.is_model_busy(mid):
                    busy_models.append(mid)
                    continue
                try:
                    if await asyncio.to_thread(supervisor.unload_model, mid, force=force_unload):
                        unloaded_models.append(mid)
                except RuntimeError:
                    busy_models.append(mid)
            return JSONResponse(
                {
                    "status": "partial_busy" if busy_models else "unloaded",
                    "unloaded": unloaded_models,
                    "busy": busy_models,
                    **supervisor.status_snapshot(),
                }
            )
        res = await asyncio.to_thread(supervisor.release_vram, need_mib, exclude=exclude)
        return JSONResponse({"status": "ok", "busy": supervisor.busy_models(), **res})

    @app.post("/v1/models/{model_id:path}/sleep")
    async def sleep_single_model(model_id: str) -> Response:
        try:
            resolved = _resolve_model_id(model_id)
            ok = await asyncio.to_thread(supervisor.sleep_model, resolved)
            return JSONResponse({"status": "sleeping" if ok else "unloaded", "model": resolved})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})

    @app.post("/v1/models/{model_id:path}/wake")
    async def wake_single_model(model_id: str) -> Response:
        try:
            resolved = _resolve_model_id(model_id)
            await asyncio.to_thread(supervisor.acquire, resolved)
            return JSONResponse({"status": "ready", "model": resolved})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/v1/models/{model_id:path}/unload")
    async def unload_single_model(model_id: str, force: bool = False) -> Response:
        try:
            resolved = _resolve_model_id(model_id)
            ok = await asyncio.to_thread(supervisor.unload_model, resolved, force=bool(force))
            return JSONResponse({"status": "unloaded", "was_loaded": ok, "model": resolved})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})

    # ------------------------------------------------------------------
    # Disconnect Watcher Helper
    # ------------------------------------------------------------------

    def _start_disconnect_watcher(request: Request, cancel_ev: threading.Event) -> tuple[asyncio.Task[None], Callable[[], bool]]:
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

    # ------------------------------------------------------------------
    # Speech & Voice Design Endpoints (`/v1/audio/speech`, `/v1/audio/voices*`)
    # ------------------------------------------------------------------

    def _parse_references_list(
        raw_refs: Any,
        *,
        require_text: bool,
    ) -> tuple[list[tuple[Path | bytes, str]] | None, JSONResponse | None]:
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
                if not media_policy.is_allowed(ref_path):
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

    @app.post("/v1/audio/speech")
    async def create_speech(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        text = str(body.get("input") if body.get("input") is not None else body.get("text") or "")
        if not text.strip():
            return JSONResponse(status_code=400, content={"error": {"message": "input text must not be empty"}})

        try:
            mid = _resolve_model_id(
                body.get("model"),
                allowed_kinds={"drama3", "s2pro", "qwen_voice", "zonos3"},
            )
            with kinds_lock:
                kind = kinds_map.get(mid, "")
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        parsed_refs, err_resp = _parse_references_list(
            body.get("references"),
            require_text=(kind == "drama3"),
        )
        if err_resp is not None:
            return err_resp
        assert parsed_refs is not None

        resp_fmt = str(body.get("response_format") or "wav").strip().lower()
        want_stream = bool(body.get("stream", False))

        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            runner = lease.runner
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        if want_stream and hasattr(runner, "synthesize_stream"):
            try:
                max_new_tokens = int(body.get("max_new_tokens") or 1024)
                temperature = float(body.get("temperature", 0.8))
                top_p = float(body.get("top_p", 0.8))
                top_k = int(body.get("top_k", 30))
                rep_pen = float(body.get("repetition_penalty", 1.1))
                raw_seed = body.get("seed")
                seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
            except (TypeError, ValueError) as exc:
                lease.release()
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid sampling parameter: {exc}"}})

            cancel_ev = threading.Event()

            async def _pcm_chunk_gen():
                loop = asyncio.get_running_loop()
                q_async: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()

                def _produce() -> None:
                    try:
                        for chunk_f32 in runner.synthesize_stream(  # type: ignore[attr-defined]
                            text=text,
                            references=parsed_refs,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=rep_pen,
                            seed=seed,
                            cancel_event=cancel_ev,
                        ):
                            pcm16 = np.clip(chunk_f32 * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
                            loop.call_soon_threadsafe(q_async.put_nowait, pcm16)
                        loop.call_soon_threadsafe(q_async.put_nowait, None)
                    except BaseException as exc:
                        loop.call_soon_threadsafe(q_async.put_nowait, exc)
                    finally:
                        lease.release()

                threading.Thread(target=_produce, daemon=True).start()
                try:
                    while True:
                        item = await q_async.get()
                        if item is None:
                            break
                        if isinstance(item, BaseException):
                            raise item
                        yield item
                finally:
                    cancel_ev.set()

            return StreamingResponse(_pcm_chunk_gen(), media_type="audio/pcm")

        cancel_ev = threading.Event()
        watcher, was_disconnected = _start_disconnect_watcher(request, cancel_ev)
        try:
            if kind == "s2pro":
                max_new_tokens = int(body.get("max_new_tokens") or 1024)
                temperature = float(body.get("temperature", 0.8))
                top_p = float(body.get("top_p", 0.8))
                top_k = int(body.get("top_k", 30))
                rep_pen = float(body.get("repetition_penalty", 1.1))
                raw_seed = body.get("seed")
                seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
                audio_bytes = await asyncio.to_thread(
                    runner.synthesize_wav,  # type: ignore[attr-defined]
                    text=text,
                    references=parsed_refs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                    seed=seed,
                    response_format=resp_fmt,
                    cancel_event=cancel_ev,
                )
            elif kind == "drama3":
                max_new_tokens = int(body.get("max_new_tokens") or 2048)
                temperature = float(body.get("temperature", 1.0))
                top_p = float(body.get("top_p", 0.9))
                top_k = int(body.get("top_k", 0))
                if top_k >= (1 << 29):
                    top_k = 0
                raw_seed = body.get("seed")
                seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
                audio_bytes = await asyncio.to_thread(
                    runner.synthesize_wav,  # type: ignore[attr-defined]
                    text=text,
                    references=parsed_refs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    cancel_event=cancel_ev,
                )
                if resp_fmt == "pcm" and audio_bytes:
                    audio_bytes = float_wav_to_pcm16_bytes(audio_bytes)
            else:
                # Generic speech dispatch for `qwen_voice` and `zonos3`
                audio_bytes = await asyncio.to_thread(
                    runner.synthesize_speech_http,  # type: ignore[attr-defined]
                    body=body,
                    references=parsed_refs,
                    cancel_event=cancel_ev,
                )
                if resp_fmt == "pcm" and audio_bytes:
                    audio_bytes = float_wav_to_pcm16_bytes(audio_bytes)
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
            lease.release()

        if was_disconnected():
            return Response(content=b"", status_code=499)
        if not audio_bytes:
            return JSONResponse(
                status_code=500,
                content={"error": {"message": f"{mid} {NO_AUDIO_FRAMES} for request"}},
            )
        media_type = "audio/pcm" if resp_fmt == "pcm" else "audio/wav"
        return Response(content=audio_bytes, media_type=media_type)

    @app.post("/v1/audio/voices/design")
    async def design_voice_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"qwen_voice", "zonos3"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        cancel_ev = threading.Event()
        watcher, was_disconnected = _start_disconnect_watcher(request, cancel_ev)
        try:
            result = await asyncio.to_thread(
                lease.runner.design_voice_http,  # type: ignore[attr-defined]
                body=body,
                cancel_event=cancel_ev,
            )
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
            return Response(content=b"", status_code=499)
        if isinstance(result, (bytes, bytearray)):
            return Response(content=bytes(result), media_type="audio/wav")
        return JSONResponse(result)

    @app.get("/v1/audio/voices")
    @app.get("/v1/voices")
    async def list_voices_endpoint(model: str | None = None) -> Response:
        try:
            mid = _resolve_model_id(model, allowed_kinds={"zonos3"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                voices = await asyncio.to_thread(lease.runner.list_voices_http)  # type: ignore[attr-defined]
            finally:
                lease.release()
            return JSONResponse({"voices": voices})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError:
            return JSONResponse({"voices": []})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/v1/audio/voices")
    @app.post("/v1/voices")
    async def create_voice_endpoint(request: Request) -> Response:
        ctype = (request.headers.get("content-type") or "").lower()
        params: dict[str, Any] = {}
        audio_bytes: bytes | None = None
        if "multipart/form-data" in ctype:
            raw_body = await request.body()
            try:
                fields, files = parse_multipart_form_data(raw_body, request.headers.get("content-type", ""))
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
            params = dict(fields)
            file_entry = files.get("audio_sample") or files.get("file")
            if file_entry is not None:
                audio_bytes = file_entry[1]
        else:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    params = body
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid JSON: {exc}"}})
            if params.get("audio_path"):
                p = Path(str(params["audio_path"])).resolve()
                if not media_policy.is_allowed(p) or not p.is_file():
                    return JSONResponse(status_code=400, content={"error": {"message": f"Invalid audio_path: {p}"}})
                audio_bytes = p.read_bytes()
            elif params.get("audio"):
                audio_bytes = decode_inline_audio_field(str(params["audio"]))

        if not audio_bytes:
            return JSONResponse(status_code=400, content={"error": {"message": "Voice creation requires audio sample"}})

        try:
            mid = _resolve_model_id(params.get("model"), allowed_kinds={"zonos3"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                res = await asyncio.to_thread(lease.runner.create_voice_http, audio_bytes=audio_bytes, params=params)  # type: ignore[attr-defined]
            finally:
                lease.release()
            return JSONResponse(res)
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except EngineOverloadedError as exc:
            return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.delete("/v1/audio/voices/{voice_name}")
    @app.delete("/v1/voices/{voice_name}")
    async def delete_voice_endpoint(voice_name: str, model: str | None = None) -> Response:
        try:
            mid = _resolve_model_id(model, allowed_kinds={"zonos3"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                deleted = await asyncio.to_thread(lease.runner.delete_voice_http, voice_name)  # type: ignore[attr-defined]
            finally:
                lease.release()
            if not deleted:
                return JSONResponse(status_code=404, content={"error": {"message": f"Voice {voice_name!r} not found"}})
            return JSONResponse({"deleted": True, "name": voice_name})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/v1/audio/turn_detection")
    async def turn_detection_endpoint(body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"fish_realtime"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                res = await asyncio.to_thread(lease.runner.step_atd_http, body)  # type: ignore[attr-defined]
            finally:
                lease.release()
            return JSONResponse(res)
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except EngineOverloadedError as exc:
            return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    # ------------------------------------------------------------------
    # Transcriptions & Translations (`/v1/audio/transcriptions|translations`)
    # ------------------------------------------------------------------

    async def _handle_audio_to_text(request: Request, *, task: str) -> Response:
        ctype = (request.headers.get("content-type") or "").lower()
        audio_source: Path | bytes | None = None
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
            raw_clips = body.get("clips")
            if isinstance(raw_clips, list):
                clips_resolved: list[dict[str, Any]] = []
                for idx, item in enumerate(raw_clips):
                    if not isinstance(item, dict):
                        return JSONResponse(status_code=400, content={"error": {"message": f"clips[{idx}] must be an object"}})
                    c_path = str(item.get("audio_path") or "").strip()
                    c_b64 = str(item.get("audio") or "").strip()
                    entry: dict[str, Any] = {
                        k: v for k, v in item.items() if k not in {"audio_path", "audio"}
                    }
                    if c_path:
                        p = Path(c_path)
                        if not media_policy.is_allowed(p):
                            return JSONResponse(
                                status_code=403,
                                content={"error": {"message": f"clips[{idx}] audio_path is outside allowed_media_dir"}},
                            )
                        if not p.is_file():
                            return JSONResponse(
                                status_code=400,
                                content={"error": {"message": f"clips[{idx}] audio_path does not exist: {c_path}"}},
                            )
                        entry["audio_path"] = p.resolve()
                    elif c_b64:
                        try:
                            entry["audio_bytes"] = decode_inline_audio_field(c_b64)
                        except Exception as exc:
                            return JSONResponse(
                                status_code=400,
                                content={"error": {"message": f"Invalid base64 audio in clips[{idx}]: {exc}"}},
                            )
                    else:
                        return JSONResponse(
                            status_code=400,
                            content={"error": {"message": f"clips[{idx}] requires `audio_path` or base64 `audio`"}},
                        )
                    clips_resolved.append(entry)
                params["_clips"] = clips_resolved
                audio_source = b""
            elif raw_path:
                p = Path(raw_path)
                if not media_policy.is_allowed(p):
                    return JSONResponse(
                        status_code=403, content={"error": {"message": "audio_path is outside allowed_media_dir"}}
                    )
                if not p.is_file():
                    return JSONResponse(
                        status_code=400, content={"error": {"message": f"audio_path does not exist: {raw_path}"}}
                    )
                audio_source = p.resolve()
            elif raw_b64:
                try:
                    audio_source = decode_inline_audio_field(raw_b64)
                except Exception as exc:
                    return JSONResponse(status_code=400, content={"error": {"message": f"Invalid base64 audio: {exc}"}})
            else:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": "JSON request requires `audio_path`, base64 `audio`, or `clips`"}},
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
                status_code=415, content={"error": {"message": f"Unsupported Content-Type: {ctype or 'missing'}"}}
            )

        allowed = {"zonos3"} if task == "translate" else {"moss", "zonos3", "qwen_asr", "cohere_transcribe", "nemotron_transcribe"}
        try:
            mid = _resolve_model_id(params.get("model"), allowed_kinds=allowed)
            with kinds_lock:
                kind = kinds_map.get(mid, "")
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            runner = lease.runner
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        try:
            prompt = str(params.get("prompt") or "")
            language = str(params.get("language") or "auto")
            resp_fmt = str(
                params.get("response_format")
                or ("verbose_json" if (kind == "moss" or "_clips" in params) else "json")
            ).strip().lower()
            temperature = float(params["temperature"]) if params.get("temperature") not in (None, "") else 0.0
            top_p = float(params["top_p"]) if params.get("top_p") not in (None, "") else 0.95
            top_k = int(params["top_k"]) if params.get("top_k") not in (None, "") else 50
            rep_pen = float(params["repetition_penalty"]) if params.get("repetition_penalty") not in (None, "") else 1.0
            raw_max_tok = params.get("max_new_tokens")
            max_new_tokens = int(raw_max_tok) if raw_max_tok not in (None, "") else None
        except (TypeError, ValueError) as exc:
            lease.release()
            return JSONResponse(status_code=400, content={"error": {"message": f"Invalid parameter: {exc}"}})

        cancel_ev = threading.Event()
        watcher, was_disconnected = _start_disconnect_watcher(request, cancel_ev)
        try:
            if kind == "moss":
                result = await asyncio.to_thread(
                    runner.transcribe,  # type: ignore[attr-defined]
                    audio_source,
                    prompt=prompt,
                    language=language,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                    max_new_tokens=max_new_tokens,
                    cancel_event=cancel_ev,
                )
            elif kind == "nemotron_transcribe":
                result = await asyncio.to_thread(
                    runner.transcribe_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_source if isinstance(audio_source, bytes) else None,
                    audio_path=audio_source if isinstance(audio_source, Path) else None,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens or 16384,
                    temperature=temperature,
                    cancel_event=cancel_ev,
                )
            elif kind == "qwen_asr":
                result = await asyncio.to_thread(
                    runner.transcribe_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_source if isinstance(audio_source, bytes) and "_clips" not in params else None,
                    audio_path=audio_source if isinstance(audio_source, Path) else None,
                    clips=params.get("_clips"),
                    language=None if language.lower() in {"", "auto", "auto-detect"} else language,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens or 4096,
                    temperature=temperature,
                    cancel_event=cancel_ev,
                )
            elif kind == "cohere_transcribe":
                result = await asyncio.to_thread(
                    runner.transcribe_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_source if isinstance(audio_source, bytes) and "_clips" not in params else None,
                    audio_path=audio_source if isinstance(audio_source, Path) else None,
                    clips=params.get("_clips"),
                    language=None if language.lower() in {"", "auto", "auto-detect"} else language,
                    transcript_mode=str(params.get("transcript_mode") or "verbatim"),
                    max_new_tokens=max_new_tokens or 1024,
                    cancel_event=cancel_ev,
                )
            else:
                result = await asyncio.to_thread(
                    runner.transcribe_or_translate_http,  # type: ignore[attr-defined]
                    audio_source=audio_source,
                    params=params,
                    task=task,
                    cancel_event=cancel_ev,
                )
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
            return Response(content="", status_code=499)
        if resp_fmt == "text":
            return PlainTextResponse(str(result.get("text") or ""))
        if resp_fmt == "json":
            return JSONResponse({"text": str(result.get("text") or "")})
        return JSONResponse(result)

    @app.post("/v1/audio/transcriptions")
    async def transcriptions_endpoint(request: Request) -> Response:
        return await _handle_audio_to_text(request, task="transcribe")

    @app.post("/v1/audio/translations")
    async def translations_endpoint(request: Request) -> Response:
        return await _handle_audio_to_text(request, task="translate")

    def _resolve_media_source(
        item: dict[str, Any],
        label: str,
        *,
        path_keys: tuple[str, ...],
        b64_keys: tuple[str, ...],
        kind_noun: str,
    ) -> tuple[Path | bytes | None, JSONResponse | None]:
        raw_path = next((str(item.get(k) or "").strip() for k in path_keys if str(item.get(k) or "").strip()), "")
        raw_b64 = next((str(item.get(k) or "").strip() for k in b64_keys if str(item.get(k) or "").strip()), "")
        if raw_path:
            p = Path(raw_path)
            if not media_policy.is_allowed(p):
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

    async def _run_leased_json_call(
        request: Request,
        mid: str,
        fn: Callable[[Any, threading.Event], Any],
    ) -> Response:
        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        cancel_ev = threading.Event()
        watcher, was_disconnected = _start_disconnect_watcher(request, cancel_ev)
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
            return Response(content="", status_code=499)
        return JSONResponse(res)

    # ------------------------------------------------------------------
    # Speaker Embeddings (`/v1/audio/embeddings` — WeSpeaker ResNet34-LM)
    # ------------------------------------------------------------------

    @app.post("/v1/audio/embeddings")
    async def audio_embeddings_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"wespeaker"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        raw_clips = body.get("clips")
        audio_sources: list[Path | bytes] = []
        if isinstance(raw_clips, list):
            for idx, item in enumerate(raw_clips):
                if not isinstance(item, dict):
                    return JSONResponse(status_code=400, content={"error": {"message": f"clips[{idx}] must be an object"}})
                src, err_resp = _resolve_media_source(
                    item, f"clips[{idx}]", path_keys=("audio_path",), b64_keys=("audio", "base64"), kind_noun="audio"
                )
                if err_resp is not None:
                    return err_resp
                assert src is not None
                audio_sources.append(src)
        else:
            src, err_resp = _resolve_media_source(
                body, "request", path_keys=("audio_path",), b64_keys=("audio", "base64"), kind_noun="audio"
            )
            if err_resp is not None:
                return err_resp
            assert src is not None
            audio_sources.append(src)

        normalize = bool(body.get("normalize", True))
        return_sim = bool(body.get("return_similarity", False))
        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.embed_http(
                audio_sources=audio_sources,
                normalize=normalize,
                return_similarity=return_sim,
                cancel_event=cancel_ev,
            ),
        )

    # ------------------------------------------------------------------
    # Voice Isolation / Stem Separation (`/v1/audio/separate`)
    # ------------------------------------------------------------------

    @app.post("/v1/audio/separate")
    async def audio_separate_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"voice_isolator", "sr_corrnet"})
            with kinds_lock:
                kind = kinds_map.get(mid, "")
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        raw_clips = body.get("clips")
        audio_sources: list[Path | bytes] = []
        if isinstance(raw_clips, list):
            for idx, item in enumerate(raw_clips):
                if not isinstance(item, dict):
                    return JSONResponse(status_code=400, content={"error": {"message": f"clips[{idx}] must be an object"}})
                src, err_resp = _resolve_media_source(
                    item, f"clips[{idx}]", path_keys=("audio_path",), b64_keys=("audio", "base64"), kind_noun="audio"
                )
                if err_resp is not None:
                    return err_resp
                assert src is not None
                audio_sources.append(src)
        else:
            src, err_resp = _resolve_media_source(
                body, "request", path_keys=("audio_path",), b64_keys=("audio", "base64"), kind_noun="audio"
            )
            if err_resp is not None:
                return err_resp
            assert src is not None
            audio_sources.append(src)

        if kind == "sr_corrnet":
            speaker_count = int(body.get("speaker_count", 2))
            return await _run_leased_json_call(
                request,
                mid,
                lambda runner, cancel_ev: runner.separate_http(
                    audio_sources=audio_sources,
                    speaker_count=speaker_count,
                    cancel_event=cancel_ev,
                ),
            )

        return_backing = bool(body.get("return_backing", True))
        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.separate_http(
                audio_sources=audio_sources,
                return_backing=return_backing,
                cancel_event=cancel_ev,
            ),
        )

    # ------------------------------------------------------------------
    # Speaker Diarization (`/v1/audio/diarize` — Nemotron 3 Diarization)
    # ------------------------------------------------------------------

    @app.post("/v1/audio/diarize")
    async def audio_diarize_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"nemotron_diar"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        src, err_resp = _resolve_media_source(
            body, "request", path_keys=("audio_path",), b64_keys=("audio", "base64"), kind_noun="audio"
        )
        if err_resp is not None:
            return err_resp
        assert src is not None
        onset = float(body.get("onset", 0.5))
        offset = float(body.get("offset", 0.5))
        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.diarize_http(
                audio_source=src,
                onset=onset,
                offset=offset,
                cancel_event=cancel_ev,
            ),
        )

    # ------------------------------------------------------------------
    # Word-Level Forced Alignment (`/v1/audio/align`)
    # ------------------------------------------------------------------

    @app.post("/v1/audio/align")
    async def align_audio_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"qwen_aligner"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        raw_clips = body.get("clips")
        raw_lines = body.get("lines")
        mode = "clips" if isinstance(raw_clips, list) else ("lines" if isinstance(raw_lines, list) else "single")

        clips_payload: list[dict[str, Any]] = []
        audio_sources: list[Path | bytes | None] = []
        single_source: Path | bytes | None = None

        if mode == "clips":
            for idx, item in enumerate(raw_clips):
                if not isinstance(item, dict):
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"clips[{idx}] must be an object"}},
                    )
                src, err_resp = _resolve_media_source(
                    item, f"clips[{idx}]", path_keys=("audio_path", "audio_file"), b64_keys=("audio", "base64"), kind_noun="audio"
                )
                if err_resp is not None:
                    return err_resp
                clips_payload.append(item)
                audio_sources.append(src)
        else:
            src, err_resp = _resolve_media_source(
                body, "request", path_keys=("audio_path", "audio_file"), b64_keys=("audio", "base64"), kind_noun="audio"
            )
            if err_resp is not None:
                return err_resp
            single_source = src
            if mode == "single":
                text = str(body.get("text") or "").strip()
                if not text:
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": "Provide `clips`, `lines`, or `text` to align"}},
                    )
                clips_payload = [
                    {
                        "text": text,
                        "language": str(body.get("language") or ""),
                        **({"duration": body["duration"]} if body.get("duration") is not None else {}),
                    }
                ]
                audio_sources = [single_source]

        def _exec(runner: Any, cancel_ev: threading.Event) -> dict[str, Any]:
            if mode == "lines":
                assert single_source is not None
                return runner.align_lines_request(
                    audio_source=single_source,
                    lines=[str(ln) for ln in raw_lines],
                    language=str(body.get("language") or ""),
                    cancel_event=cancel_ev,
                )
            return runner.align_words_request(
                clips=clips_payload,
                audio_sources=audio_sources,
                cancel_event=cancel_ev,
            )

        return await _run_leased_json_call(request, mid, _exec)

    # ------------------------------------------------------------------
    # Sound & Music DiT (`/v1/audio/sfx`)
    # ------------------------------------------------------------------

    @app.post("/v1/audio/sfx")
    async def create_sfx_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"stable_audio3"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        cancel_ev = threading.Event()
        watcher, was_disconnected = _start_disconnect_watcher(request, cancel_ev)
        try:
            result = await asyncio.to_thread(
                lease.runner.generate_sfx_http,  # type: ignore[attr-defined]
                body=body,
                cancel_event=cancel_ev,
            )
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
            return Response(content=b"", status_code=499)
        if isinstance(result, (bytes, bytearray)):
            return Response(content=bytes(result), media_type="audio/wav")
        return JSONResponse(result)

    # ------------------------------------------------------------------
    # Vision Geometry: Depth Pro 2 & MoGe-3 (`/v1/vision/geometry`)
    # ------------------------------------------------------------------

    @app.post("/v1/vision/geometry")
    async def vision_geometry_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"depth_pro2", "moge3"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        raw_images = body.get("images")
        image_sources: list[Path | bytes] = []
        if isinstance(raw_images, list):
            for idx, item in enumerate(raw_images):
                if not isinstance(item, dict):
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"images[{idx}] must be an object"}},
                    )
                src, err_resp = _resolve_media_source(
                    item, f"images[{idx}]", path_keys=("image_path",), b64_keys=("image", "base64"), kind_noun="image"
                )
                if err_resp is not None:
                    return err_resp
                assert src is not None
                image_sources.append(src)
        else:
            src, err_resp = _resolve_media_source(
                body, "request", path_keys=("image_path",), b64_keys=("image", "base64"), kind_noun="image"
            )
            if err_resp is not None:
                return err_resp
            assert src is not None
            image_sources.append(src)

        outputs_mode = str(body.get("outputs") or "depth").strip().lower()
        preset = str(body.get("preset") or "").strip() or None
        refine_steps = int(body.get("refine_steps", 3))

        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.estimate_geometry_http(
                image_sources=image_sources,
                outputs=outputs_mode,
                preset=preset,
                refine_steps=refine_steps,
                cancel_event=cancel_ev,
            ),
        )

    # ------------------------------------------------------------------
    # Image Super-Resolution (`/v1/vision/upscale` — Kandinsky ImageSR 2.0 Flash)
    # ------------------------------------------------------------------

    @app.post("/v1/vision/upscale")
    async def vision_upscale_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"kandinsky_imagesr"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        default_scale = float(body.get("scale", 2.0))
        default_creativity = float(body.get("creativity", 4.0))
        raw_images = body.get("images")
        image_sources: list[Path | bytes] = []
        scales: list[float] = []
        creativities: list[float] = []
        if isinstance(raw_images, list):
            for idx, item in enumerate(raw_images):
                if not isinstance(item, dict):
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"images[{idx}] must be an object"}},
                    )
                src, err_resp = _resolve_media_source(
                    item, f"images[{idx}]", path_keys=("image_path",), b64_keys=("image", "base64"), kind_noun="image"
                )
                if err_resp is not None:
                    return err_resp
                assert src is not None
                image_sources.append(src)
                scales.append(float(item.get("scale", default_scale)))
                creativities.append(float(item.get("creativity", default_creativity)))
        else:
            src, err_resp = _resolve_media_source(
                body, "request", path_keys=("image_path",), b64_keys=("image", "base64"), kind_noun="image"
            )
            if err_resp is not None:
                return err_resp
            assert src is not None
            image_sources.append(src)
            scales.append(default_scale)
            creativities.append(default_creativity)

        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.upscale_images_http(
                image_sources=image_sources,
                scales=scales,
                creativities=creativities,
                scale=default_scale,
                creativity=default_creativity,
                cancel_event=cancel_ev,
            ),
        )

    # ------------------------------------------------------------------
    # Image-to-SVG Vectorization (`/v1/vision/svg` — Unlimited-SVG)
    # ------------------------------------------------------------------

    @app.post("/v1/vision/svg")
    async def vision_svg_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"unlimited_svg"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        src, err_resp = _resolve_media_source(
            body, "request", path_keys=("image_path",), b64_keys=("image", "base64"), kind_noun="image"
        )
        if err_resp is not None:
            return err_resp
        assert src is not None
        raw_bytes = src.read_bytes() if isinstance(src, Path) else src
        temperature = float(body.get("temperature", 0.0))
        seed = int(body.get("seed", -1))
        max_new_tokens = int(body.get("max_new_tokens", 30000))
        image_size = int(body.get("image_size", 2048))
        prompt = str(body.get("prompt") or "<image> SVG:")
        preview_raw = str(body.get("preview_path") or "").strip()
        preview_path = Path(preview_raw) if preview_raw else None

        if bool(body.get("stream", False)):
            import json as _json

            try:
                lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            except Exception as exc:
                return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
            cancel_ev = threading.Event()

            async def _sse_svg():
                loop = asyncio.get_running_loop()
                q_async: asyncio.Queue[dict[str, Any] | BaseException | None] = asyncio.Queue()

                def _produce() -> None:
                    try:
                        for ev in lease.runner.vectorize_stream(  # type: ignore[attr-defined]
                            raw_bytes,
                            temperature=temperature,
                            seed=seed,
                            max_new_tokens=max_new_tokens,
                            image_size=image_size,
                            prompt=prompt,
                            preview_path=preview_path,
                            cancel_event=cancel_ev,
                        ):
                            loop.call_soon_threadsafe(q_async.put_nowait, ev)
                        loop.call_soon_threadsafe(q_async.put_nowait, None)
                    except BaseException as exc:
                        loop.call_soon_threadsafe(q_async.put_nowait, exc)
                    finally:
                        lease.release()

                threading.Thread(target=_produce, daemon=True).start()
                try:
                    while True:
                        item = await q_async.get()
                        if item is None:
                            yield "data: [DONE]\n\n"
                            break
                        if isinstance(item, BaseException):
                            yield f"data: {_json.dumps({'type': 'error', 'message': str(item)})}\n\n"
                            break
                        yield f"data: {_json.dumps(item)}\n\n"
                finally:
                    cancel_ev.set()

            return StreamingResponse(_sse_svg(), media_type="text/event-stream")

        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.vectorize_http(
                image_bytes=raw_bytes,
                temperature=temperature,
                seed=seed,
                max_new_tokens=max_new_tokens,
                image_size=image_size,
                prompt=prompt,
                preview_path=preview_path,
                cancel_event=cancel_ev,
            ),
        )

    # ------------------------------------------------------------------
    # Text Translation (`/v1/text/translate`)
    # ------------------------------------------------------------------

    @app.post("/v1/text/translate")
    async def translate_text_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"hymt2"})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})

        return await _run_leased_json_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.translate_lines_http(body, cancel_event=cancel_ev),
        )

    # ------------------------------------------------------------------
    # Multimodal Chat Completions (`/v1/chat/completions`)
    # ------------------------------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        try:
            mid = _resolve_model_id(body.get("model"), allowed_kinds={"fish_realtime", "zonos3", "hymt2"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            runner = lease.runner
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        if bool(body.get("stream", False)) and hasattr(runner, "chat_completions_stream_http"):
            cancel_ev = threading.Event()

            async def _sse_gen():
                loop = asyncio.get_running_loop()
                q_async: asyncio.Queue[str | BaseException | None] = asyncio.Queue()

                def _produce() -> None:
                    try:
                        for chunk_str in runner.chat_completions_stream_http(body=body, cancel_event=cancel_ev):  # type: ignore[attr-defined]
                            loop.call_soon_threadsafe(q_async.put_nowait, chunk_str)
                        loop.call_soon_threadsafe(q_async.put_nowait, None)
                    except BaseException as exc:
                        loop.call_soon_threadsafe(q_async.put_nowait, exc)
                    finally:
                        lease.release()

                threading.Thread(target=_produce, daemon=True).start()
                try:
                    while True:
                        item = await q_async.get()
                        if item is None:
                            yield "data: [DONE]\n\n"
                            break
                        if isinstance(item, BaseException):
                            raise item
                        yield f"data: {item}\n\n"
                finally:
                    cancel_ev.set()

            return StreamingResponse(_sse_gen(), media_type="text/event-stream")

        cancel_ev = threading.Event()
        watcher, was_disconnected = _start_disconnect_watcher(request, cancel_ev)
        try:
            res = await asyncio.to_thread(
                runner.chat_completions_http,  # type: ignore[attr-defined]
                body=body,
                cancel_event=cancel_ev,
            )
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
            return Response(content=b"", status_code=499)
        return JSONResponse(res)

    # ------------------------------------------------------------------
    # Full-Duplex Realtime WebSocket (`/v1/realtime`)
    # ------------------------------------------------------------------

    @app.websocket("/v1/realtime")
    async def realtime_websocket(ws: WebSocket) -> None:
        model_param = ws.query_params.get("model", "")
        try:
            mid = _resolve_model_id(model_param, allowed_kinds={"haru", "amphion_live"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
        except Exception as exc:
            await ws.close(code=1011, reason=str(exc)[:120])
            return
        try:
            await lease.runner.handle_realtime_websocket(ws)  # type: ignore[attr-defined]
        finally:
            lease.release()

    @app.websocket("/ws/amphionlive")
    async def amphionlive_websocket(ws: WebSocket) -> None:
        model_param = ws.query_params.get("model", "")
        try:
            mid = _resolve_model_id(model_param, allowed_kinds={"amphion_live"})
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
        except Exception as exc:
            await ws.close(code=1011, reason=str(exc)[:120])
            return
        try:
            await lease.runner.handle_realtime_websocket(ws)  # type: ignore[attr-defined]
        finally:
            lease.release()

    return app


__all__ = [
    "MediaPathPolicy",
    "ModelKindMismatchError",
    "NO_AUDIO_FRAMES",
    "build_h3_serve_app",
    "decode_inline_audio_field",
    "float_wav_to_pcm16_bytes",
    "parse_multipart_form_data",
]
