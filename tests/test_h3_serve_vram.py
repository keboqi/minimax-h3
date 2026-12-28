"""Pressure, accounting and recovery without requiring large GPU allocations."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from h3_app.serve.cache_pools import PagedKVPool
from h3_app.serve.execution import run_leased_call
from h3_app.serve.kernels import PAGE_SIZE
from h3_app.serve.memory import EngineOverloadedError, ModelSupervisor
from h3_app.serve.prefix_cache import PrefixCache
from h3_app.serve.sched import SlotScheduler


def pool(device="cpu"):
    return PagedKVPool(
        num_layers=1, num_kv_heads=1, head_dim=8, max_streams=2, max_context_tokens=PAGE_SIZE * 8,
        initial_pages=1, device=torch.device(device), dtype=torch.float32,
    )


class Runner:
    active_requests = 0
    is_sleeping = False

    def __init__(self):
        self.kv_pool = pool()
        self._prefix_cache = PrefixCache(2, self.kv_pool)
        self.stop = Mock()
        self.wake_up = Mock()

    def stats(self):
        return {}

    def footprint_mib(self):
        return 100

    def sleep(self):
        self.is_sleeping = True


@pytest.fixture
def free():
    with patch("h3_app.serve.memory.query_cuda_free_total_mib") as probe, patch("torch.cuda.empty_cache"):
        probe.return_value = (100, 1024)
        yield probe


def test_admission_rejects_before_load_and_wake_and_returns_503(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=1)
    factory = Mock()
    sup.register_factory("new", factory, estimated_footprint_mib=100)
    response = asyncio.run(run_leased_call(sup, None, "new", Mock()))
    assert response.status_code == 503 and response.headers["retry-after"] == "2"
    factory.assert_not_called()
    runner = Runner()
    runner.is_sleeping = True
    sup.register_runner("asleep", runner)
    with pytest.raises(EngineOverloadedError):
        sup.wake_model("asleep")
    runner.wake_up.assert_not_called()
    assert sup.status_snapshot()["pending_vram_mib"] == 0


def test_reclaim_stops_before_sleep_and_preserves_busy_and_excluded(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=0)
    runners = {name: Runner() for name in ("busy", "protected", "idle")}
    for name, runner in runners.items():
        sup.register_runner(name, runner)
        runner.kv_pool.require_slot_tokens(0, PAGE_SIZE)
        runner._prefix_cache.capture("voice", 0, (PAGE_SIZE,), "state")
        runner.kv_pool.free_slot(0)
    idle = runners["idle"]
    idle._graphs = SimpleNamespace(captured=True, clear=Mock())
    free.side_effect = lambda _: (0 if idle.kv_pool.num_pages else 512, 1024)
    with sup.lease("busy"):
        sup.release_vram(256, exclude={"protected"})
    assert not idle.is_sleeping and not idle._prefix_cache
    idle._graphs.clear.assert_not_called()
    for name in ("busy", "protected"):
        assert runners[name].kv_pool.num_pages == 1
        assert len(runners[name]._prefix_cache) == 1
    idle.kv_pool.require_slot_tokens(0, 1)
    assert idle.kv_pool.slot_pages[0] == [0]


def test_pressure_releases_graphs_then_workspace_then_weights(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=0)
    runner = Runner()
    order = []
    runner._graphs = SimpleNamespace(captured=True, clear=lambda: order.append("graphs"))
    runner.release_workspace = lambda: order.append("workspace") or True
    runner.sleep = lambda: order.append("sleep")
    sup.register_runner("idle", runner)
    with patch("h3_app.serve.memory.available_host_ram_gib", return_value=8):
        sup.release_vram(300)
    assert order == ["graphs", "workspace", "sleep"]
    runner.stop.assert_not_called()


def test_reserve_entire_replacement_and_fall_back_to_exact_growth(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=0)
    runner = Runner()
    sup.register_runner("a", runner)
    p = runner.kv_pool
    size = p.page_bytes / (1 << 20)
    p.require_slot_tokens(0, 1)
    free.return_value = (size, 1024)
    with pytest.raises(EngineOverloadedError):
        p.require_slot_tokens(1, 1)
    assert p.page_refcounts == [1] and not p.slot_pages[1]
    free.return_value = (2 * size, 1024)
    with patch.object(torch, "zeros_like", side_effect=RuntimeError("copy failed")):
        with pytest.raises(RuntimeError, match="copy failed"):
            p.require_slot_tokens(1, 1)
    assert sup.status_snapshot()["pending_vram_mib"] == 0
    p.require_slot_tokens(1, 1)
    assert p.num_pages == 2 and p.page_refcounts == [1, 1]
    assert not p.trim_idle()


def test_concurrent_prefills_cannot_spend_the_same_headroom(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=10, prefill_reserve_mib=50)
    entered = threading.Event()
    resume = threading.Event()

    def admit(*args):
        entered.set()
        assert resume.wait(3)

    def submit(name):
        runner = Runner()
        runner._scheduler = SlotScheduler(
            name=name, slots=1, admit=admit, step=lambda streams: [], release=lambda _: None,
            finish=lambda req, error: setattr(req, "error", error),
        )
        sup.register_runner(name, runner)
        req = SimpleNamespace()
        with sup.lease(name):
            runner._scheduler.submit_or_run_inline(req)
        return req.error

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(submit, "a")
        try:
            assert entered.wait(3)
            assert sup.status_snapshot()["pending_vram_mib"] == 50
            assert isinstance(workers.submit(submit, "b").result(timeout=2), EngineOverloadedError)
        finally:
            resume.set()
        assert first.result(timeout=2) is None
    assert sup.status_snapshot()["pending_vram_mib"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_trim_and_regrow():
    sup = ModelSupervisor("cuda", safety_margin_mib=0)
    runner = Runner()
    runner.kv_pool = pool("cuda")
    runner.weight = torch.zeros(1024, 256, device="cuda")
    runner.tied = runner.weight[1:]
    runner.weight_refs = lambda: [(runner, "weight"), (runner, "tied")]
    sup.register_runner("cuda", runner)
    p = runner.kv_pool
    assert sup.status_snapshot()["models"]["cuda"]["resident_weights_mib"] == 1
    p.require_slot_tokens(0, 2 * PAGE_SIZE)
    p.free_slot(0)
    assert p.trim_idle()
    assert p.k_pool.numel() == p.v_pool.numel() == 0
    p.require_slot_tokens(1, 1)
    assert p.k_pool.is_cuda and p.block_table[1, 0].item() == 0


def test_concurrent_kv_growth_is_charged_until_copy_finishes(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=0)
    a, b = Runner(), Runner()
    for name, runner in (("a", a), ("b", b)):
        sup.register_runner(name, runner)
        runner.kv_pool.require_slot_tokens(0, 1)
    free.return_value = (2 * a.kv_pool.page_bytes / (1 << 20), 1024)
    entered, resume = threading.Event(), threading.Event()
    zeros_like = torch.zeros_like

    def allocate(t):
        entered.set()
        assert resume.wait(3)
        return zeros_like(t)

    with sup.lease("a"), sup.lease("b"), ThreadPoolExecutor(max_workers=1) as worker:
        with patch.object(torch, "zeros_like", side_effect=allocate):
            first = worker.submit(a.kv_pool.require_slot_tokens, 1, 1)
            try:
                assert entered.wait(3)
                with pytest.raises(EngineOverloadedError):
                    b.kv_pool.require_slot_tokens(1, 1)
            finally:
                resume.set()
            first.result(timeout=2)
        b.kv_pool.require_slot_tokens(1, 1)
    assert a.kv_pool.num_pages == b.kv_pool.num_pages == 2
    assert sup.status_snapshot()["pending_vram_mib"] == 0


def test_load_failure_returns_budget_and_cpu_never_requires_cuda(free):
    sup = ModelSupervisor("cuda", safety_margin_mib=0)
    sup.register_factory("bad", Mock(side_effect=RuntimeError("broken")), estimated_footprint_mib=100)
    with pytest.raises(RuntimeError, match="broken"):
        sup.acquire("bad")
    assert sup.status_snapshot()["pending_vram_mib"] == 0
    assert sup.get_loaded("bad") is None
    cpu = ModelSupervisor("cpu")
    cpu.register_factory("ok", Runner)
    assert isinstance(cpu.acquire("ok"), Runner)
