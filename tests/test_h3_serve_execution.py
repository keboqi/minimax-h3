"""Request ownership across cancellation, worker completion and streaming."""

import asyncio
import threading
import unittest
from unittest.mock import AsyncMock, Mock

from h3_app.serve.execution import run_leased_call, sse_from_sync_iter, stream_response
from h3_app.serve.memory import ModelSupervisor


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.supervisor = ModelSupervisor("cpu")
        self.runner = Mock(is_sleeping=False, active_requests=0)
        self.supervisor.register_runner("model", self.runner)

    async def wait_for_event(self, event):
        self.assertTrue(await asyncio.to_thread(event.wait, 3))

    async def test_disconnect_signals_worker_and_returns_499(self):
        request = Mock(is_disconnected=AsyncMock(return_value=True))

        def work(runner, cancel):
            self.assertTrue(cancel.wait(3))
            return {"text": "discarded"}

        response = await run_leased_call(self.supervisor, request, "model", work)
        self.assertEqual(response.status_code, 499)
        self.assertEqual(self.supervisor.lease_count("model"), 0)

    async def test_stream_setup_error_releases_lease_before_response(self):
        stream = Mock(side_effect=ValueError("invalid sampling options"))
        fallback = Mock()
        response = await run_leased_call(self.supervisor, None, "model", fallback, stream=stream)
        self.assertEqual(response.status_code, 400)
        self.assertFalse(self.supervisor.is_model_busy("model"))
        fallback.assert_not_called()

    async def test_cancel_while_loading_releases_unclaimed_lease(self):
        entered, resume, released = threading.Event(), threading.Event(), threading.Event()

        def load():
            entered.set()
            resume.wait(3)
            return self.runner

        sup = self.supervisor
        sup.register_factory("cold", load)
        release = sup._release_lease

        def track_release(mid, token):
            release(mid, token)
            released.set()

        sup._release_lease = track_release
        invoke = Mock()
        task = asyncio.create_task(run_leased_call(sup, None, "cold", invoke))
        await self.wait_for_event(entered)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        resume.set()
        await self.wait_for_event(released)
        self.assertEqual(sup.lease_count("cold"), 0)
        invoke.assert_not_called()

    async def test_cancel_does_not_release_an_unfinished_worker(self):
        entered, resume = threading.Event(), threading.Event()
        events = []

        def work(runner, cancel):
            events.append(cancel)
            entered.set()
            resume.wait(3)

        sup = self.supervisor
        task = asyncio.create_task(run_leased_call(sup, None, "model", work))
        await self.wait_for_event(entered)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        try:
            self.assertTrue(events[0].is_set())
            self.assertEqual(sup.lease_count("model"), 1)
            with self.assertRaises(RuntimeError):
                sup.unload_model("model")
        finally:
            resume.set()
        async with asyncio.timeout(3):
            while sup.is_model_busy("model"):
                await asyncio.sleep(0.01)

    async def test_stream_failure_before_first_chunk_releases_lease(self):
        async def fail_send(message):
            raise RuntimeError("headers failed")

        lease = self.supervisor.lease("model")
        response = stream_response(lambda _: iter([b"x"]), media_type="audio/pcm", on_finish=lease.release)
        with self.assertRaisesRegex(RuntimeError, "headers failed"):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, fail_send)
        self.assertFalse(self.supervisor.is_model_busy("model"))

    async def test_slow_stream_backpressure_and_early_close(self):
        produced = []
        filled, finished = threading.Event(), threading.Event()

        def data(cancel):
            for i in range(1000):
                produced.append(i)
                if i == 8:
                    filled.set()
                yield b"chunk"

        response = stream_response(data, media_type="audio/pcm", on_finish=finished.set)
        self.assertEqual(await anext(response.body_iterator), b"chunk")
        await self.wait_for_event(filled)
        await response.body_iterator.aclose()
        await self.wait_for_event(finished)
        self.assertLessEqual(len(produced), 10)

    async def test_sse_terminal_events(self):
        def failed(cancel):
            yield "partial"
            raise ValueError("bad chunk")

        for make_iter, terminal in (
            (lambda _: iter(["partial"]), "data: [DONE]\n\n"),
            (failed, 'data: {"type": "error", "message": "bad chunk"}\n\n'),
        ):
            finish = Mock()
            response = sse_from_sync_iter(make_iter, on_finish=finish, emit_error_event=True)
            self.assertEqual([item async for item in response.body_iterator], ["data: partial\n\n", terminal])
            finish.assert_called_once_with()
