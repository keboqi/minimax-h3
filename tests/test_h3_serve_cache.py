"""Page ownership, multi-pool prefix eviction and CUDA graph lifetime checks."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from h3_app.serve.cache_pools import PagedKVPool
from h3_app.serve.cuda_graphs import DecodeGraphs, TokenGraphs, WorkspaceGraphs, bucket_sizes
from h3_app.serve.kernels import PAGE_SIZE
from h3_app.serve.memory import EngineOverloadedError
from h3_app.serve.prefix_cache import PrefixCache


def make_pool(pages=6, device="cpu"):
    return PagedKVPool(
        num_layers=1, num_kv_heads=1, head_dim=2, max_streams=4, max_context_tokens=PAGE_SIZE * 6,
        initial_pages=1, max_pages=pages, reserve_scratch_slot=True,
        device=torch.device(device), dtype=torch.float32,
    )


class CacheTests(unittest.TestCase):
    def assert_empty(self, pool):
        self.assertEqual(sorted(pool.free_pages), list(range(pool.num_pages)))
        self.assertFalse(any(pool.page_refcounts))
        self.assertFalse(any(pool.slot_pages))
        self.assertTrue((pool.block_table == -1).all())

    def test_failed_reset_preserves_live_storage_outside_inference_mode(self):
        with torch.inference_mode():
            pool = make_pool()
            pool.require_slot_tokens(0, PAGE_SIZE)
            snap = pool.capture_prefix(0, PAGE_SIZE)
        generation = pool.generation
        with patch.object(torch, "zeros_like", side_effect=RuntimeError("allocation failed")):
            with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                pool.restore_initial(torch.device("cpu"))
        self.assertEqual(pool.generation, generation)
        self.assertTrue(pool.owns_snapshot(snap))
        self.assertEqual(pool.block_table[0, 0].item(), 0)
        pool.free_slot(0)
        pool.release_prefix_snapshot(snap)
        self.assert_empty(pool)

    def test_snapshots_survive_growth_but_not_storage_reset(self):
        pool = make_pool()
        pool.require_slot_tokens(0, PAGE_SIZE)
        snap = pool.capture_prefix(0, PAGE_SIZE)
        generation = pool.generation
        pool.require_slot_tokens(1, PAGE_SIZE)
        self.assertGreater(pool.generation, generation)
        self.assertTrue(pool.restore_prefix(2, snap, PAGE_SIZE))
        self.assertEqual(pool.page_refcounts[0], 3)
        pool.drop_all()
        self.assert_empty(pool)
        pool.restore_initial(torch.device("cpu"))
        pool.require_slot_tokens(0, 1)
        pool.release_prefix_snapshot(snap)
        self.assertFalse(pool.restore_prefix(0, snap, 1))
        self.assertEqual(pool.page_refcounts, [1])
        pool.free_slot(0)
        self.assert_empty(pool)

    def test_double_release_and_wrong_pool_are_harmless(self):
        pool, other = make_pool(), make_pool()
        pool.require_slot_tokens(0, PAGE_SIZE)
        snap = pool.capture_prefix(0, PAGE_SIZE)
        other.release_prefix_snapshot(snap)
        self.assertFalse(other.restore_prefix(1, snap, PAGE_SIZE))
        self.assertTrue(pool.owns_snapshot(snap))
        pool.release_prefix_snapshot(snap)
        pool.release_prefix_snapshot(snap)
        self.assertFalse(pool.restore_prefix(1, snap, PAGE_SIZE))
        self.assertEqual(pool.page_refcounts, [1])
        pool.free_slot(0)
        self.assert_empty(pool)

    def test_allocation_failures_roll_back_private_and_shared_pages(self):
        pool = make_pool()
        pool.require_slot_tokens(0, PAGE_SIZE + 1)
        snap = pool.capture_prefix(0, PAGE_SIZE + 1)
        pool.free_slot(0)
        with patch.object(pool, "_bind_pages", side_effect=RuntimeError("copy failed")):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                pool.restore_prefix(1, snap, PAGE_SIZE + 2)
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                pool.require_slot_tokens(2, 1)
        pool.release_prefix_snapshot(snap)
        self.assert_empty(pool)

    def test_lru_replacement_and_pressure_release_once(self):
        pool = make_pool(3)
        cache = PrefixCache[str](2, pool)
        for key in ("a", "b"):
            pool.require_slot_tokens(0, PAGE_SIZE)
            cache.capture(key, 0, (PAGE_SIZE,), key)
            pool.free_slot(0)
        self.assertEqual(cache.restore("a", 0, PAGE_SIZE, PAGE_SIZE), "a")
        pool.free_slot(0)
        pool.require_slot_tokens(0, PAGE_SIZE)
        cache.capture("c", 0, (PAGE_SIZE,), "c")
        cache.capture("c", 0, (PAGE_SIZE,), "replacement")
        self.assertIsNone(cache.restore("b", 1, PAGE_SIZE, PAGE_SIZE))
        pool.free_slot(0)
        self.assertEqual(cache.restore("c", 1, PAGE_SIZE, PAGE_SIZE * 3), "replacement")
        self.assertEqual(len(cache), 1)
        cache.clear()
        pool.free_slot(1)
        self.assert_empty(pool)

    def test_partial_capture_and_restore_across_pools(self):
        a, b = make_pool(), make_pool(1)
        cache = PrefixCache[str](1, a, b)
        a.require_slot_tokens(0, PAGE_SIZE)
        with self.assertRaises(ValueError):
            cache.capture("key", 0, (PAGE_SIZE, PAGE_SIZE), "invalid")
        self.assertEqual(a.page_refcounts, [1])
        b.require_slot_tokens(0, PAGE_SIZE)
        cache.capture("key", 0, (PAGE_SIZE, PAGE_SIZE - 1), "state")
        for pool in (a, b):
            pool.free_slot(0)
        self.assertIsNone(cache.restore("key", 1, PAGE_SIZE, PAGE_SIZE + 1))
        self.assertEqual(len(cache), 0)
        self.assert_empty(a)
        self.assert_empty(b)
        with self.assertRaises(EngineOverloadedError):
            b.require_slot_tokens(0, PAGE_SIZE + 1)

    def test_partner_reset_does_not_free_reused_slot(self):
        a, b = make_pool(), make_pool()
        cache = PrefixCache[str](1, a, b)
        for pool in (a, b):
            pool.require_slot_tokens(0, PAGE_SIZE)
        cache.capture("key", 0, (PAGE_SIZE, PAGE_SIZE), "state")
        b.drop_all()
        b.restore_initial(torch.device("cpu"))
        b.require_slot_tokens(0, 1)
        self.assertIsNone(cache.restore("key", 0, PAGE_SIZE, PAGE_SIZE))
        self.assertEqual(len(cache), 0)
        for pool in (a, b):
            self.assertEqual(pool.page_refcounts, [1])
            pool.free_slot(0)
            self.assert_empty(pool)

    def test_paired_restore_under_pressure_preserves_private_tails(self):
        pools = make_pool(3), make_pool(3)
        cache = PrefixCache[str](2, *pools)
        length = PAGE_SIZE + 2
        for key, value in (("target", 7), ("other", 9)):
            for pool in pools:
                pool.require_slot_tokens(0, length)
                pool.k_pool[:, pool.slot_pages[0][1]].fill_(value)
            cache.capture(key, 0, (length, length - 1), key)
            for pool in pools:
                pool.free_slot(0)
        self.assertEqual(cache.shared_pages("target", length), (1, 1))
        for _ in range(2):
            self.assertEqual(cache.restore("target", 1, length, 3 * PAGE_SIZE), "target")
            self.assertEqual(len(cache), 1)
            for pool in pools:
                shared, tail, _extra = pool.slot_pages[1]
                self.assertEqual(pool.page_refcounts[shared], 2)
                self.assertTrue((pool.k_pool[:, tail, 0] == 7).all())
                pool.k_pool[:, tail].zero_()
                pool.free_slot(1)
        cache.clear()
        for pool in pools:
            self.assert_empty(pool)

    def test_bucket_limits(self):
        self.assertEqual(bucket_sizes(7), (1, 2, 4, 7))
        self.assertEqual(bucket_sizes(48, 16), (1, 2, 4, 8, 16, 48))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaGraphTests(unittest.TestCase):
    @torch.inference_mode()
    def test_zonos3_lazy_graphs_follow_batch_size_and_pool_growth(self):
        from h3_app.serve.models.zonos3 import Zonos3SmallRunner

        runner = object.__new__(Zonos3SmallRunner)
        runner.device = torch.device("cuda")
        runner.max_streams = 4
        pool = runner.kv_pool = make_pool(device="cuda")
        runner.recurrent_pool = SimpleNamespace(scratch_slot=4, reset_slot=lambda _: None)
        runner._graphs = DecodeGraphs(pool)
        runner._capture_enabled = True
        runner._decode_inputs = None
        runner._decode_body = lambda x, slots, pos: x + (slots + pos)[:, None]
        runner.emb_audio0 = runner.emb_audio1 = runner.emb_text = torch.randn(8, 4, device="cuda")
        runner.dtype, runner.norm_eps = torch.float32, 1e-5
        for count in (3, 1, 3):
            self.assertEqual(runner._decode_bucket(count), count)
            data = torch.randint(0, 4, (5, count), device="cuda", dtype=torch.int32)
            runner._decode_inputs[:data.numel()].copy_(data.flatten())
            torch.testing.assert_close(runner._graphs.replay(count), runner._decode_packed(data))
            self.assertFalse(pool.slot_pages[4])
        pool.require_slot_tokens(0, PAGE_SIZE + 1)
        self.assertTrue(runner._graphs.stale)
        self.assertEqual(runner._decode_bucket(1), 1)
        self.assertIsNone(runner._graphs.select(3))
        with patch.object(runner._graphs, "capture", side_effect=RuntimeError("capture failed")):
            self.assertIsNone(runner._decode_bucket(2))
        self.assertFalse(runner._capture_enabled)
        self.assertFalse(pool.slot_pages[4])

    def test_token_padding_growth_and_recapture(self):
        pool = make_pool(device="cuda")
        pool.require_slot_tokens(0, 1)
        graphs = TokenGraphs(pool, position_dtype=torch.int32)

        def forward(tokens, slots, positions, lengths):
            return tokens + 2 * slots + positions + lengths + pool.k_pool[0, 0, 0, 0, 0]

        graphs.capture_tokens((1, 4), lambda _: forward)
        pool.k_pool.fill_(3)
        args = ([1, 2], [0, 1], [3, 4], [4, 5])
        self.assertEqual(graphs.select(2), 4)
        self.assertEqual(graphs.run(*args, forward).tolist(), [11, 16])
        pool.require_slot_tokens(1, PAGE_SIZE * 2)
        self.assertIsNone(graphs.select(2))
        with self.assertRaisesRegex(RuntimeError, "storage changed"):
            graphs.replay(4)
        pool.k_pool.fill_(7)
        self.assertEqual(graphs.run(*args, forward).tolist(), [15, 20])
        graphs.capture_tokens((2,), lambda _: forward)
        self.assertEqual(graphs.run(*args, forward).tolist(), [15, 20])
        pool.drop_all()
        pool.restore_initial(torch.device("cuda"))
        self.assertTrue(graphs.stale)

    def test_multiphase_replay_tracks_both_pools(self):
        a, b = make_pool(device="cuda"), make_pool(device="cuda")
        graphs = DecodeGraphs(a, b)
        result = torch.zeros(1, device="cuda")
        graphs.capture((1,), lambda _: {
            "tower": lambda: result.add_(2), "backbone": lambda: result.mul_(3),
        })
        result.zero_()
        graphs.replay(1, "tower")
        graphs.replay(1, "backbone")
        self.assertEqual(result.item(), 6)
        b.require_slot_tokens(0, PAGE_SIZE + 1)
        self.assertTrue(graphs.stale)
        self.assertIsNone(graphs.select(1))

    def test_workspace_padding_and_eager_fallback_preserve_live_rows(self):
        pool = make_pool(device="cuda")
        ws = SimpleNamespace(**{
            name: torch.zeros(4, device="cuda", dtype=torch.int32)
            for name in ("slot_ids", "positions", "seq_lens", "prev_token_count", "vq_mask")
        })

        def decode(size):
            ws.prev_token_count[:size].add_(ws.seq_lens[:size])

        graphs = WorkspaceGraphs(pool, decode)
        graphs.capture_workspace(ws)
        self.assertEqual(graphs.select(3), 4)
        self.assertFalse(pool.slot_pages[pool.scratch_slot])
        ws.seq_lens.fill_(5)
        ws.prev_token_count.fill_(10)
        graphs.run(ws, 3)
        self.assertEqual(ws.prev_token_count.tolist(), [15, 15, 15, 10])
        self.assertEqual(ws.positions[-1].item(), -1)
        pool.require_slot_tokens(0, PAGE_SIZE + 1)
        graphs.run(ws, 3)
        self.assertEqual(ws.prev_token_count.tolist(), [20, 20, 20, 10])
        self.assertTrue(graphs.stale)
