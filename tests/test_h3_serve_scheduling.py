"""Deterministic CPU coverage for h3-serve admission, batching and shutdown."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
import unittest
import weakref

from h3_app.serve.memory import EngineOverloadedError
from h3_app.serve.sched import (
    CohortScheduler,
    ContinuousBatchScheduler,
    DeferAdmission,
    DuplexFrameScheduler,
    SlotScheduler,
)


@dataclass
class Request:
    name: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


class SchedulerTests(unittest.TestCase):
    @staticmethod
    def finish(req, error):
        req.error = error
        req.done.set()

    def test_idle_wave_waits_without_runner_lock_and_starts_when_cfg_slots_fill(self):
        batches = []
        waiting = threading.Event()
        lock = threading.Lock()

        def slots_needed(req):
            waiting.set()
            return 2

        scheduler = SlotScheduler(
            name="cfg", slots=16, slots_needed=slots_needed, idle_batch_wait_s=10,
            runner_lock=lock, admit=lambda req, slots, peers: req,
            step=lambda active: batches.append([r.name for r in active]) or [],
            release=lambda slot: None, finish=self.finish,
        )
        self.addCleanup(scheduler.stop)
        requests = [Request(str(i)) for i in range(8)]
        scheduler.enqueue(requests[:1])
        self.assertTrue(waiting.wait(2))
        self.assertTrue(lock.acquire(timeout=1))
        try:
            for req in requests[1:]:
                scheduler.enqueue([req])
        finally:
            lock.release()
        self.assertTrue(requests[-1].done.wait(2))
        self.assertEqual(batches, [[r.name for r in requests]])

    def test_multislot_admission_is_atomic_and_failed_prefill_releases_twins(self):
        admissions, released = [], []

        def admit(req, slots, peers):
            admissions.append((req.name, slots, len(peers)))
            if req.name == "bad":
                raise ValueError("twin prefill")
            return req

        scheduler = SlotScheduler(
            name="twins", slots=3, admit=admit, step=lambda active: [],
            slots_needed=lambda req: {"single": 1, "oversize": 4}.get(req.name, 3),
            release=released.append, finish=self.finish,
        )
        self.addCleanup(scheduler.stop)
        requests = [Request(key) for key in ("single", "bad", "oversize", "retry")]
        scheduler.enqueue(requests)
        for req in requests:
            self.assertTrue(req.done.wait(3))
        self.assertEqual(admissions, [
            ("single", (0,), 0), ("bad", (1, 2, 0), 0), ("retry", (1, 2, 0), 0),
        ])
        self.assertIsInstance(requests[1].error, ValueError)
        self.assertIsInstance(requests[2].error, EngineOverloadedError)
        self.assertIsNone(requests[3].error)
        self.assertEqual(released, [0, 1, 2, 0, 1, 2, 0])
        self.assertEqual(scheduler.active_count, 0)

    def test_deferred_shutdown_signals_queued_and_active_jobs(self):
        entered, resume = threading.Event(), threading.Event()

        def admit(req, slots, peers):
            if peers:
                raise DeferAdmission
            return req

        def step(active):
            entered.set()
            resume.wait(3)
            return active

        released = []
        scheduler = SlotScheduler(
            name="deferred", slots=2, admit=admit, step=step, release=released.append, finish=self.finish,
        )
        self.addCleanup(scheduler.stop)
        first, second = Request("first"), Request("second")
        scheduler.enqueue([first, second])
        with ThreadPoolExecutor(1) as pool:
            self.assertTrue(entered.wait(3))
            self.assertEqual(scheduler.queued_count(), 1)
            self.assertEqual(scheduler.active_count, 2)
            shutdown = pool.submit(scheduler.stop)
            try:
                self.assertTrue(second.done.wait(3))
                self.assertFalse(first.done.is_set())
            finally:
                resume.set()
            shutdown.result(timeout=3)
        self.assertEqual(released, [1, 0])
        self.assertIsInstance(first.error, RuntimeError)
        self.assertIsInstance(second.error, RuntimeError)

    def test_retry_releases_slot_before_readmission_and_completes_once(self):
        events = []

        def admit(req, slots, peers):
            events.append("admit")
            return req

        def finish(req, error):
            events.append("finish")
            self.finish(req, error)

        scheduler = SlotScheduler(
            name="opening", slots=1, admit=admit, step=lambda active: [],
            release=lambda slot: events.append("release"), retry=lambda req: events.count("admit") < 2,
            finish=finish,
        )
        self.addCleanup(scheduler.stop)
        req = Request("short")
        scheduler.enqueue([req])
        self.assertTrue(req.done.wait(3))
        self.assertEqual(events, ["admit", "release", "admit", "release", "finish"])

    def test_inline_shutdown_waits_for_running_decode(self):
        entered, resume = threading.Event(), threading.Event()
        released = []

        def step(active):
            entered.set()
            resume.wait(3)
            return active

        scheduler = SlotScheduler(
            name="inline", slots=1, runner_lock=threading.RLock(), admit=lambda req, slots, peers: req,
            step=step, release=released.append, finish=self.finish,
        )
        self.addCleanup(scheduler.stop)
        req = Request("inline")
        with ThreadPoolExecutor(2) as pool:
            run = pool.submit(scheduler.submit_or_run_inline, req)
            try:
                self.assertTrue(entered.wait(3))
                stop = pool.submit(scheduler.stop)
                with scheduler._condition:
                    self.assertTrue(scheduler._condition.wait_for(lambda: scheduler._stopped, timeout=3))
                self.assertFalse(stop.done())
                self.assertEqual(released, [])
            finally:
                resume.set()
            stop.result(timeout=3)
            run.result(timeout=3)
        self.assertIsInstance(req.error, RuntimeError)
        self.assertEqual(released, [0])

    def test_context_or_cleanup_failure_never_strands_a_waiter(self):
        def fail(*args):
            raise RuntimeError("device failure")

        for failure in ("context", "cleanup"):
            with self.subTest(failure=failure):
                scheduler = SlotScheduler(
                    name="device", slots=1, admit=lambda req, slots, peers: req,
                    step=lambda active: [], release=fail, finish=self.finish,
                    **({"worker_context": fail} if failure == "context" else {}),
                )
                self.addCleanup(scheduler.stop)
                first, queued = Request("first"), Request("queued")
                scheduler.enqueue([first, queued])
                self.assertTrue(first.done.wait(3))
                self.assertTrue(queued.done.wait(3))
                self.assertIsInstance(first.error, RuntimeError)
                self.assertIsInstance(queued.error, RuntimeError)
                self.assertEqual(scheduler.active_count, 0)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    scheduler.enqueue([Request("late")])

    def wait_queued(self, scheduler, count):
        deadline = time.monotonic() + 3
        while scheduler.queued_count() != count:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)

    def test_continuous_partial_failure_cancellation_and_slot_reuse(self):
        released, batches = [], []

        def prefill(req, slot):
            if req.name == "bad":
                raise ValueError("bad prompt")
            return req

        def decode(batch):
            batches.append([req.name for req in batch])
            return [1] * len(batch)

        scheduler = ContinuousBatchScheduler(
            name="tokens", slots=2, runner_lock=threading.Lock(), prefill=prefill,
            prepare=lambda req: True, decode=decode,
            advance=lambda req, token: req.name == "long" and len(batches) == 1,
            release=released.append,
        )
        self.addCleanup(scheduler.stop)
        requests = [Request(name) for name in ("long", "bad", "short", "cancelled")]
        requests[-1].cancel_event.set()
        with self.assertRaisesRegex(ValueError, "bad prompt"):
            scheduler.submit_many(requests)
        self.assertTrue(all(req.done.is_set() for req in requests))
        self.assertEqual(batches, [["long"], ["long", "short"]])
        self.assertEqual(released, [1, 0, 1])
        scheduler.submit_many([Request("next")])
        self.assertEqual(released[-1], 0)

    def test_continuous_stop_resolves_active_and_queued_requests(self):
        entered, resume = threading.Event(), threading.Event()

        def decode(batch):
            entered.set()
            resume.wait(3)
            return [1]

        released = []
        scheduler = ContinuousBatchScheduler(
            name="tokens", slots=1, runner_lock=threading.Lock(), prefill=lambda req, slot: req,
            prepare=lambda req: True, decode=decode, advance=lambda req, token: True, release=released.append,
        )
        self.addCleanup(scheduler.stop)
        active, pending = Request("active"), Request("pending")
        with ThreadPoolExecutor(2) as pool:
            request = pool.submit(scheduler.submit_many, [active, pending])
            self.assertTrue(entered.wait(3))
            shutdown = pool.submit(scheduler.stop)
            try:
                self.assertTrue(pending.done.wait(3))
                self.assertFalse(active.done.is_set())
            finally:
                resume.set()
            shutdown.result(timeout=3)
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                request.result(timeout=3)
        self.assertEqual(released, [0])
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            scheduler.submit_many([Request("late")])

    def test_continuous_capacity_and_malformed_decode_are_recoverable(self):
        released = []
        scheduler = ContinuousBatchScheduler(
            name="tokens", slots=2, runner_lock=threading.Lock(), prefill=lambda req, slot: req,
            prepare=lambda req: True, decode=lambda batch: [42], advance=lambda req, token: False,
            release=released.append, max_pending=2,
        )
        self.addCleanup(scheduler.stop)
        with self.assertRaises(EngineOverloadedError):
            scheduler.submit_many([Request(str(i)) for i in range(3)])
        self.assertEqual(released, [])
        requests = [Request("a"), Request("b")]
        with self.assertRaisesRegex(RuntimeError, "1 tokens for 2 slots"):
            scheduler.submit_many(requests)
        self.assertTrue(all(req.done.is_set() and req.error for req in requests))
        scheduler.submit_many([Request("c")])
        self.assertEqual(released, [0, 1, 0])

    def test_stop_interrupts_coalescing_and_fails_waiters(self):
        cohort = CohortScheduler(
            name="images", plan_fn=lambda _: (0, 2, 0), infer_fn=lambda batch: batch, coalesce_window_s=30,
        )
        duplex = DuplexFrameScheduler(
            name="frames", step_batch_fn=lambda batch: batch, prefill_chunk_fn=lambda value: value,
            coalesce_window_s=30,
        )
        with ThreadPoolExecutor(2) as pool:
            requests = [pool.submit(cohort.submit_many, [1]), pool.submit(duplex.submit_decode, "a", 1)]
            try:
                self.wait_queued(cohort, 1)
                self.wait_queued(duplex, 1)
            finally:
                cohort.stop()
                duplex.stop()
            for request in requests:
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    request.result(timeout=3)

    def test_failed_batch_and_singleton_release_workspace_before_retry(self):
        workspaces = []
        retained = []

        class Workspace:
            pass

        def infer(batch):
            retained.append(sum(ref() is not None for ref in workspaces))
            if "bad" in batch:
                workspace = Workspace()
                workspaces.append(weakref.ref(workspace))
                raise RuntimeError("out of memory")
            return batch

        scheduler = CohortScheduler(name="retry", plan_fn=lambda _: ("group", 2, 1), infer_fn=infer)
        self.addCleanup(scheduler.stop)
        outputs, errors = scheduler.submit_many(["bad", "good"], keep_going=True)
        self.assertEqual(outputs, [None, "good"])
        self.assertIn("out of memory", errors[0])
        self.assertEqual(retained, [0, 0, 0])

    def test_cohort_atomic_planning_limits_order_and_split_recovery(self):
        batches = []

        def plan(item):
            if item == "invalid":
                raise ValueError("invalid plan")
            return "group", 1 if item == "large" else 3, len(item)

        def infer(batch):
            batches.append(batch)
            if "bad" in batch:
                raise RuntimeError("bad item")
            return batch

        scheduler = CohortScheduler(name="images", plan_fn=plan, infer_fn=infer, coalesce_window_s=0)
        self.addCleanup(scheduler.stop)
        with self.assertRaises(ValueError):
            scheduler.submit_many(["orphan", "invalid"])
        outputs, errors = scheduler.submit_many(["tiny", "large", "bad", "x", "invalid"], keep_going=True)
        self.assertEqual(outputs, ["tiny", "large", None, "x", None])
        self.assertIn("bad item", errors[2])
        self.assertIn("invalid plan", errors[4])
        self.assertEqual(batches[0], ["x", "bad", "tiny"])
        self.assertEqual(batches[-1], ["large"])
        self.assertNotIn("orphan", [item for batch in batches for item in batch])

    def test_duplex_order_capacity_and_one_tick_per_session(self):
        entered, resume = threading.Event(), threading.Event()
        batches = []

        def prefill(value):
            entered.set()
            resume.wait(3)
            return value

        def decode(batch):
            batches.append(batch)
            return batch

        scheduler = DuplexFrameScheduler(
            name="frames", step_batch_fn=decode, prefill_chunk_fn=prefill,
            coalesce_window_s=0, max_pending=4, max_batch_size=2,
        )
        self.addCleanup(scheduler.stop)
        with ThreadPoolExecutor(5) as pool:
            first = pool.submit(scheduler.submit_prefill_chunk, "init", 0)
            self.assertTrue(entered.wait(3))
            pending = []
            try:
                for i, session in enumerate(["a", "a", "b", "a"], 1):
                    pending.append(pool.submit(scheduler.submit_decode, session, i))
                    self.wait_queued(scheduler, i)
                with self.assertRaises(EngineOverloadedError):
                    scheduler.submit_prefill_chunk("new", 5)
            finally:
                resume.set()
            self.assertEqual(first.result(timeout=3), 0)
            self.assertEqual([f.result(timeout=3) for f in pending], [1, 2, 3, 4])
        self.assertEqual(batches, [[1, 3], [2], [4]])

    def test_duplex_short_result_fails_every_caller_and_worker_recovers(self):
        scheduler = DuplexFrameScheduler(
            name="frames", step_batch_fn=lambda batch: batch[:1], prefill_chunk_fn=lambda value: value,
            max_batch_size=2, coalesce_window_s=2,
        )
        self.addCleanup(scheduler.stop)
        with ThreadPoolExecutor(2) as pool:
            requests = [pool.submit(scheduler.submit_decode, key, key) for key in ("a", "b")]
            for request in requests:
                with self.assertRaisesRegex(RuntimeError, "1 outputs for 2 frames"):
                    request.result(timeout=3)
        self.assertEqual(scheduler.submit_prefill_chunk("a", 7), 7)
