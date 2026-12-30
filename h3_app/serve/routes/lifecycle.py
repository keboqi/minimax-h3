"""Health, model discovery, dynamic registration, and VRAM sleep/wake/release routes (`h3_app.serve.routes.lifecycle`)."""

from __future__ import annotations

import asyncio
import os
import secrets
import threading
from typing import Any

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from ..execution import overloaded_response
from ..http_utils import GatewayContext
from ..memory import EngineOverloadedError, ModelBusyError
from ..registry import (
    ModelSpec,
    default_estimated_footprint_mib,
    infer_model_kind,
    register_model_spec,
    resolve_checkpoint_target,
)


async def _extract_target_model(request: Request) -> str:
    target = request.query_params.get("model", "").strip()
    if target:
        return target
    try:
        body = await request.json()
        if isinstance(body, dict):
            return str(body.get("model") or "").strip()
    except Exception:
        pass
    return ""


def register_lifecycle_routes(app: FastAPI, ctx: GatewayContext) -> None:
    supervisor = ctx.supervisor
    registration_lock = threading.Lock()

    # Only the spawning manager may fence admission. Standalone daemons have no control token.
    control_token = os.environ.get("H3_SERVE_CONTROL_TOKEN", "")

    @app.post("/internal/drain", include_in_schema=False)
    async def drain(request: Request) -> Response:
        token = request.headers.get("x-h3-control", "")
        if not control_token or not secrets.compare_digest(token.encode(), control_token.encode()):
            return Response(status_code=403)
        idle = await asyncio.to_thread(supervisor.drain_if_idle)
        return Response(status_code=204 if idle else 409)

    @app.get("/health")
    async def health(model: str | None = None) -> Response:
        snap = supervisor.status_snapshot()
        models_dict = snap.get("models") or {}
        if model:
            try:
                resolved = ctx.resolve_model_id(model)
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
                resolved = ctx.resolve_model_id(model)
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
        k_copy, a_copy = ctx.snapshot_kinds_and_aliases()
        data: list[dict[str, Any]] = []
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
        if not ctx.allow_dynamic_register:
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
        if not model_id or not raw_path:
            return JSONResponse(status_code=400, content={"error": {"message": "model_id and model_path are required"}})
        resolved_dir = resolve_checkpoint_target(raw_path, kind=raw_kind)
        if resolved_dir is None:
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

            def register() -> None:
                # Publish kind and alias changes in the same order as factory changes.
                with registration_lock:
                    register_model_spec(
                        supervisor, spec, default_cache_dir=ctx.default_cache_dir, stamp=ctx.stamp, reconfigure=True,
                    )
                    ctx.record_kind(model_id, kind)
                    if allowed_media:
                        ctx.media_policy.add_dir(allowed_media)
                    if eager_load:
                        with supervisor.lease(model_id):
                            pass

            await asyncio.to_thread(register)
        except EngineOverloadedError as exc:
            return overloaded_response(exc)
        except ModelBusyError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        snap = supervisor.status_snapshot().get("models", {}).get(model_id, {"state": "unloaded"})
        return JSONResponse({"status": "ok", "model_id": model_id, "kind": kind, **snap})

    @app.post("/sleep")
    async def sleep_endpoint(request: Request) -> Response:
        target_model = await _extract_target_model(request)
        try:
            if target_model:
                resolved = ctx.resolve_model_id(target_model)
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
        target_model = await _extract_target_model(request)
        try:
            if target_model:
                resolved = ctx.resolve_model_id(target_model)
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
        except EngineOverloadedError as exc:
            return overloaded_response(exc)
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
            resolved = ctx.resolve_model_id(model_id)
            ok = await asyncio.to_thread(supervisor.sleep_model, resolved)
            return JSONResponse({"status": "sleeping" if ok else "unloaded", "model": resolved})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})

    @app.post("/v1/models/{model_id:path}/wake")
    async def wake_single_model(model_id: str) -> Response:
        try:
            resolved = ctx.resolve_model_id(model_id)
            await asyncio.to_thread(supervisor.acquire, resolved)
            return JSONResponse({"status": "ready", "model": resolved})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except EngineOverloadedError as exc:
            return overloaded_response(exc)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/v1/models/{model_id:path}/unload")
    async def unload_single_model(model_id: str, force: bool = False) -> Response:
        try:
            resolved = ctx.resolve_model_id(model_id)
            ok = await asyncio.to_thread(supervisor.unload_model, resolved, force=bool(force))
            return JSONResponse({"status": "unloaded", "was_loaded": ok, "model": resolved})
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"error": {"message": str(exc)}})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": {"message": str(exc)}})
