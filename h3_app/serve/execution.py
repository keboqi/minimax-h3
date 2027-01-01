"""Request ownership and transport adapters for synchronous model runners."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from contextvars import copy_context
import json
import threading
from typing import Any, Callable, Iterable

from .memory import EngineOverloadedError, ModelBusyError, ModelSupervisor, RunnerLease


def overloaded_response(exc: EngineOverloadedError | ModelBusyError) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})


async def acquire_lease(supervisor: ModelSupervisor, mid: str) -> RunnerLease:
    """Return a lease to the caller or release it if loading outlives the request."""
    pending = asyncio.get_running_loop().run_in_executor(
        None, copy_context().run, supervisor.acquire_lease, mid,
    )

    def release_unclaimed(done: asyncio.Future[RunnerLease]) -> None:
        if not done.cancelled() and done.exception() is None:
            done.result().release()

    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        pending.add_done_callback(release_unclaimed)
        raise


async def _watch_disconnect(request: Any, cancel: threading.Event) -> bool:
    while not cancel.is_set():
        try:
            if await request.is_disconnected():
                cancel.set()
                return True
        except Exception:
            return False
        await asyncio.sleep(0.25)
    return False


async def run_leased_call(
    supervisor: ModelSupervisor,
    request: Any,
    mid: str,
    fn: Callable[[Any, threading.Event], Any],
    *,
    binary_media_type: str | None = None,
    stream: Callable[[RunnerLease], Any] | None = None,
) -> Any:
    """Transfer ownership to a stream or keep the lease until the worker exits."""
    from fastapi.responses import JSONResponse, Response

    cancel = threading.Event()
    watcher = None

    def invoke(lease: RunnerLease | None = None) -> Any:
        # Ordinary calls acquire and release on the same executor turn. Only
        # streaming setup needs to hand a live lease back to the event loop.
        if lease is None:
            if cancel.is_set():
                return None
            try:
                lease = supervisor.acquire_lease(mid)
            except Exception as exc:
                return load_error(exc)
        with lease as runner:
            if cancel.is_set():
                return None
            result = fn(runner, cancel)
        if cancel.is_set() or isinstance(result, Response):
            return result
        if binary_media_type and isinstance(result, (bytes, bytearray)):
            return Response(content=bytes(result), media_type=binary_media_type)
        return JSONResponse(result)

    def load_error(exc: Exception) -> Response:
        if isinstance(exc, (EngineOverloadedError, ModelBusyError)):
            return overloaded_response(exc)
        status = 404 if isinstance(exc, KeyError) else 500
        return JSONResponse(status_code=status, content={"error": {"message": str(exc)}})

    try:
        if request is not None:
            watcher = asyncio.create_task(_watch_disconnect(request, cancel))
        if stream is None:
            result = await asyncio.to_thread(invoke)
        else:
            try:
                lease = await acquire_lease(supervisor, mid)
            except Exception as exc:
                return load_error(exc)
            transferred = False
            try:
                if cancel.is_set():
                    return Response(status_code=499)
                response = stream(lease)
                if response is not None:
                    transferred = True
                    return response
                # A stream fallback already owns a lease. Even a queued worker
                # must run to release it if the awaiting task is cancelled.
                pending = asyncio.get_running_loop().run_in_executor(None, copy_context().run, invoke, lease)
                transferred = True
            finally:
                if not transferred:
                    lease.release()
            try:
                result = await asyncio.shield(pending)
            except asyncio.CancelledError:
                pending.add_done_callback(lambda done: None if done.cancelled() else done.exception())
                raise
        if watcher is not None and watcher.done() and watcher.result():
            return Response(status_code=499)
        return result
    except EngineOverloadedError as exc:
        return overloaded_response(exc)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
    finally:
        cancel.set()
        if watcher is not None:
            watcher.cancel()


def stream_response(
    make_iter: Callable[[threading.Event], Iterable[Any]],
    *,
    media_type: str,
    on_finish: Callable[[], None],
) -> Any:
    """Run one producer per stream, bounding queued chunks including pending loop callbacks."""
    from fastapi.responses import StreamingResponse

    cancel = threading.Event()
    slots = threading.Semaphore(8)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    end = object()
    started = False

    async def chunks():
        nonlocal started
        loop = asyncio.get_running_loop()

        def produce() -> None:
            terminal: Any = end
            try:
                for chunk in make_iter(cancel):
                    slots.acquire()
                    if cancel.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except BaseException as exc:
                terminal = exc
            finally:
                on_finish()
                if not cancel.is_set():
                    with suppress(RuntimeError):  # The event loop may already have closed.
                        loop.call_soon_threadsafe(queue.put_nowait, terminal)

        threading.Thread(target=produce, daemon=True, name="h3-stream").start()
        started = True
        try:
            while True:
                chunk = await queue.get()
                if chunk is end:
                    return
                if isinstance(chunk, BaseException):
                    raise chunk
                slots.release()
                yield chunk
        finally:
            cancel.set()
            slots.release()

    class Stream(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                # Sending headers or a chunk can fail outside the iterator.
                if started:
                    await self.body_iterator.aclose()
                else:
                    on_finish()

    return Stream(chunks(), media_type=media_type)


def sse_from_sync_iter(
    make_iter: Callable[[threading.Event], Iterable[Any]],
    *,
    on_finish: Callable[[], None],
    serialize: Callable[[Any], str] | None = None,
    emit_error_event: bool = False,
) -> Any:
    def events(cancel: threading.Event):
        try:
            for item in make_iter(cancel):
                yield f"data: {(serialize or str)(item)}\n\n"
        except Exception as exc:
            if not emit_error_event:
                raise
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
            return
        yield "data: [DONE]\n\n"

    return stream_response(events, media_type="text/event-stream", on_finish=on_finish)
