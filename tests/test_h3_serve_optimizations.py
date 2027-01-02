"""Regression tests for `h3-serve` host RAM probing, GPU sampler scalar/batch coercion, and runner optimizations."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only stdlib validation environments
    torch = None  # type: ignore[assignment]

from h3_app.serve.host_ram import available_host_ram_bytes, cgroup_reclaimable_bytes

GIB = 1 << 30


class HostRamProbeTests(unittest.TestCase):
    def test_root_limits_without_process_membership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            cg = Path(tmp) / "cgroup"
            proc.mkdir()
            (cg / "memory").mkdir(parents=True)
            (proc / "meminfo").write_text(f"MemAvailable: {64 * GIB // 1024} kB\n")
            (cg / "memory.max").write_text(str(16 * GIB))
            (cg / "memory.current").write_text(str(4 * GIB))
            self.assertEqual(available_host_ram_bytes(proc=proc, cgroup=cg), 12 * GIB)
            (cg / "memory" / "memory.limit_in_bytes").write_text(str(8 * GIB))
            (cg / "memory" / "memory.usage_in_bytes").write_text(str(3 * GIB))
            self.assertEqual(available_host_ram_bytes(proc=proc, cgroup=cg), 5 * GIB)
            with self.assertRaises(FileNotFoundError):
                available_host_ram_bytes(proc=proc, cgroup=cg, strict_cgroup=True)

    def test_cgroup_v2_and_v1_reclaimable_cache_and_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "proc"
            cg = root / "cgroup"
            (proc / "self").mkdir(parents=True)
            (cg / "memory" / "job").mkdir(parents=True)

            # Missing meminfo returns None in non-strict mode
            self.assertIsNone(available_host_ram_bytes(proc=proc, cgroup=cg, strict_cgroup=False))

            (proc / "meminfo").write_text(f"MemAvailable: {64 * 1024 * 1024} kB\n", encoding="utf-8")
            (proc / "self" / "cgroup").write_text("4:memory:/job\n", encoding="utf-8")

            # Strict mode raises when memory controller files are missing
            with self.assertRaisesRegex(RuntimeError, "Cannot determine container RAM headroom"):
                available_host_ram_bytes(proc=proc, cgroup=cg, strict_cgroup=True)

            # Cgroup v1 limit with reclaimable cache
            (cg / "memory" / "job" / "memory.limit_in_bytes").write_text(str(32 * GIB), encoding="utf-8")
            (cg / "memory" / "job" / "memory.usage_in_bytes").write_text(str(20 * GIB), encoding="utf-8")
            (cg / "memory" / "job" / "memory.stat").write_text(
                f"total_inactive_file {6 * GIB}\ntotal_active_file {4 * GIB}\ntotal_cache {11 * GIB}\ntotal_shmem {2 * GIB}\n",
                encoding="utf-8",
            )
            # reclaimable = min(6+4, 11-2) = 9 GiB -> effective_used = 11 GiB -> 32 - 11 = 21 GiB
            self.assertEqual(cgroup_reclaimable_bytes(cg / "memory" / "job" / "memory.stat", v2=False), 9 * GIB)
            self.assertEqual(available_host_ram_bytes(proc=proc, cgroup=cg, strict_cgroup=True), 21 * GIB)


@unittest.skipIf(torch is None, "PyTorch required")
class SamplingAndRunnerOptimizationTests(unittest.TestCase):
    def test_nvfp4_matrix_unpack_matches_reference_including_tail(self):
        from h3_app.serve.kernels.moe import dequantize_nvfp4_reference, unpack_nvfp4_matrix

        device = "cuda" if torch.cuda.is_available() else "cpu"
        packed = torch.arange(17 * 40, device=device).to(torch.uint8).view(17, 40)
        scales = torch.linspace(0, 2, 85, device=device).view(17, 5).to(torch.float8_e4m3fn)
        gs = torch.tensor([0.0123], device=device)
        for dtype in (torch.bfloat16, torch.float32):
            expected = dequantize_nvfp4_reference(packed, scales, gs, out_dtype=dtype)
            self.assertTrue(torch.equal(unpack_nvfp4_matrix(packed, scales, gs, out_dtype=dtype), expected))

    def test_zonos_delayed_end_and_distinct_history_penalty(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from h3_app.serve.models.zonos3 import Zonos3SmallRunner

        sample = Mock(return_value=torch.zeros(10, dtype=torch.long))
        runner = object.__new__(Zonos3SmallRunner)
        runner.n_codebooks, runner.eoa_id, runner.audio_pad_id = 10, 4, 5
        runner._sample_from_capped_rows = sample
        job = SimpleNamespace(
            rng=torch.Generator(), sampled_audio_rows=[[], []], repetition_penalty=2.0,
            recent_audio=torch.tensor([[0, 1, -1, 4, 5, 2]] * 96), recent_cursor=95,
            top_k=4, top_p=0.9, temperature=0.7, max_steps=100, audio_end_frame=None,
        )
        scores = torch.tensor([[2., -2., 1., 0., 3., 5.]] * 10)
        Zonos3SmallRunner._sample_audio_step(runner, job, scores)
        expected = scores.clone()
        expected[:, 5] = -torch.inf
        expected[2:, 4] = -torch.inf
        expected[0, 0], expected[1, 1], expected[5, 2] = 1., -4., 0.5
        self.assertTrue(torch.equal(sample.call_args.args[0], expected))
        self.assertEqual(job.recent_cursor, 0)
        self.assertEqual(job.recent_audio[-1].tolist(), [0] * 6)
        job.max_steps = 2
        forced = Zonos3SmallRunner._sample_audio_step(runner, job, scores)
        self.assertEqual(forced[0], runner.eoa_id)
        self.assertEqual(job.recent_audio[0].tolist(), forced[:6])
        self.assertEqual(job.audio_end_frame, 2)

    def test_qwen_subtalker_batched_inverse_cdf_matches_scalar(self):
        from h3_app.serve.models.qwen_voice import _sample_codes

        logits = torch.tensor([[2., 3., 3., 1.], [-3., -2., 2., 4.], [1., 0., 2., 3.]])
        uniforms = torch.tensor([0.95, 0., 0.5])
        for temperature, k, p in ((0., 1, 1.), (0.9, 1, 0.99), (1., 0, 1.), (0.7, 3, 0.9)):
            expected = []
            for row, draw in zip(logits, uniforms):
                if not temperature:
                    expected.append(row.argmax())
                    continue
                scores = row / temperature
                if k:
                    scores[scores < scores.topk(k).values[-1]] = -torch.inf
                order = torch.arange(len(row))
                if p < 1:
                    scores, order = scores.sort(descending=True)
                    drop = scores.softmax(0).cumsum(0) > p
                    drop[0] = False
                    scores[drop] = -torch.inf
                cdf = scores.softmax(0).cumsum(0)
                cdf[-1] = 1.
                expected.append(order[torch.searchsorted(cdf, draw)])
            actual = _sample_codes(logits, uniforms, temperature, k, p)
            torch.testing.assert_close(actual, torch.stack(expected), rtol=0, atol=0)

    def test_voice_scan_crosses_block_boundary(self):
        from h3_app.serve.models.voice_isolator import _selective_scan
        from h3_app.serve.kernels.norm_rope import HAS_TRITON

        device = "cuda" if HAS_TRITON and torch.cuda.is_available() else "cpu"
        gen = torch.Generator(device=device).manual_seed(73)

        def rand(*shape):
            return torch.rand(shape, generator=gen, device=device)

        inputs = (rand(2, 137, 19), rand(2, 137, 19), -rand(19, 16), rand(2, 137, 16),
                  rand(2, 137, 16), rand(19), rand(2, 137, 19))
        with torch.inference_mode():
            with patch("h3_app.serve.models.voice_isolator.can_use_triton", return_value=False):
                expected = _selective_scan(*inputs)
            torch.testing.assert_close(_selective_scan(*inputs), expected, rtol=1e-5, atol=1e-5)

    def test_unlimited_svg_rope_uses_llama_half_split_when_not_mla(self):
        from h3_app.serve.models.unlimited_svg import _apply_deepseek_rope, _build_deepseek_rope_cache

        torch.manual_seed(11)
        q = torch.randn(4, 2, 16)
        k = torch.randn(4, 2, 16)
        cos, sin = _build_deepseek_rope_cache(4, 16, 10000.0, torch.device("cpu"), torch.float32)
        q_mha, k_mha = _apply_deepseek_rope(q, k, cos, sin, use_mla=False)
        q_mla, k_mla = _apply_deepseek_rope(q, k, cos, sin, use_mla=True)
        # Standard LlamaAction rotate_half without de-interleaving
        half = 8
        expected_q = q * cos[:, None] + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin[:, None]
        expected_k = k * cos[:, None] + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin[:, None]
        torch.testing.assert_close(q_mha, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(k_mha, expected_k, rtol=0, atol=0)
        self.assertFalse(torch.allclose(q_mha, q_mla))

    def test_fp8_and_bf16_moe_kernels_match_reference(self):
        from h3_app.serve.kernels.moe import bf16_moe_forward, fp8_moe_forward
        from h3_app.serve.kernels.norm_rope import HAS_TRITON

        device = "cuda" if HAS_TRITON and torch.cuda.is_available() else "cpu"
        gen = torch.Generator(device=device).manual_seed(29)
        x = torch.randn((2, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        topk_ids = torch.tensor([[0, 2], [1, 3]], device=device, dtype=torch.int32)
        topk_w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device=device, dtype=torch.bfloat16)

        w13_bf = torch.randn((4, 256, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
        w2_bf = torch.randn((4, 256, 128), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
        with patch("h3_app.serve.kernels.moe.can_use_triton", return_value=False):
            ref_bf = bf16_moe_forward(x, topk_ids, topk_w, w13_bf, w2_bf, round_act_dtype=torch.bfloat16)
        act_bf = bf16_moe_forward(x, topk_ids, topk_w, w13_bf, w2_bf, round_act_dtype=torch.bfloat16)
        torch.testing.assert_close(act_bf, ref_bf, rtol=2e-2, atol=2e-2)

        w13_f8 = (torch.randn((4, 256, 256), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.float8_e4m3fn)
        s13_f8 = torch.rand((4, 2, 2), generator=gen, device=device, dtype=torch.float32) + 0.2
        w2_f8 = (torch.randn((4, 256, 128), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.float8_e4m3fn)
        s2_f8 = torch.rand((4, 2, 1), generator=gen, device=device, dtype=torch.float32) + 0.2
        with patch("h3_app.serve.kernels.moe.can_use_triton", return_value=False):
            ref_f8 = fp8_moe_forward(x, topk_ids, topk_w, w13_f8, s13_f8, w2_f8, s2_f8)
        act_f8 = fp8_moe_forward(x, topk_ids, topk_w, w13_f8, s13_f8, w2_f8, s2_f8)
        torch.testing.assert_close(act_f8, ref_f8, rtol=2e-2, atol=2e-2)

    def test_graph_capture_requires_supported_triton_attention(self) -> None:
        from h3_app.serve.kernels import paged_attn

        cuda = torch.device("cuda")
        supports = paged_attn.supports_paged_decode_graph
        with patch.object(paged_attn, "HAS_TRITON", False):
            self.assertFalse(supports(cuda, 128, 16, 8))
        with patch.object(paged_attn, "HAS_TRITON", True):
            self.assertTrue(supports(cuda, 128, 16, 8))
            self.assertFalse(supports(torch.device("cpu"), 128, 16, 8))
            self.assertFalse(supports(cuda, 32, 16, 8))
            self.assertFalse(supports(cuda, 128, 10, 8))

    def test_moss_normalizes_top_k_before_top_p_and_allows_disabled_top_p(self) -> None:
        from h3_app.serve.kernels.sampling import sample_next_tokens

        logits = torch.tensor([0.4, 0.3, 0.2, 0.1]).log().repeat(5, 1)
        # Force the sampler to prefer the lowest ranked surviving token.
        def fixed_noise(tensor):
            return tensor.copy_(torch.tensor([1.0, 0.1, 0.01, 0.001]))

        with patch.object(torch.Tensor, "exponential_", fixed_noise):
            picked = sample_next_tokens(
                logits,
                temperatures=[1.0, 1.0, 1.0, 1.0, 0.0],
                top_ks=[2, 2, 0, 0, 2],
                top_ps=[0.5, 0.0, 0.5, 1.0, 0.0],
            )
        self.assertEqual(picked.tolist(), [0, 1, 1, 3, 0])

    def test_sample_top_k_top_p_gpu_accepts_scalars_sequences_and_tensors(self) -> None:
        from h3_app.serve.kernels.sampling import sample_next_tokens, sample_top_k_top_p_gpu

        logits = torch.full((2, 16), -50.0, dtype=torch.float32)
        logits[0, 3] = 5.0
        logits[0, 4] = 5.0
        logits[1, 9] = 10.0

        # Scalar float / int arguments (previously crashed on temperature.float())
        out_scalar = sample_top_k_top_p_gpu(logits, temperature=0.7, top_k=2, top_p=0.95)
        self.assertEqual(tuple(out_scalar.shape), (2,))
        self.assertIn(int(out_scalar[0].item()), {3, 4})
        self.assertEqual(int(out_scalar[1].item()), 9)

        # Mixed greedy + stochastic sequence arguments
        out_seq = sample_top_k_top_p_gpu(logits, temperature=[0.0, 0.8], top_k=[5, 1], top_p=[0.9, 0.9])
        self.assertIn(int(out_seq[0].item()), {3, 4})
        self.assertEqual(int(out_seq[1].item()), 9)

        # Vectorized sample_next_tokens with repetition penalty
        pen_logits = torch.full((2, 8), 0.0, dtype=torch.float32)
        pen_logits[:, 2] = 6.0
        pen_logits[:, 5] = 5.0
        seen = torch.zeros((2, 8), dtype=torch.bool)
        seen[0, 2] = True  # row 0 penalizes token 2 -> 6.0 / 2.0 = 3.0 < 5.0 -> picks 5; row 1 picks 2
        picked = sample_next_tokens(
            pen_logits,
            temperatures=[0.0, 0.0],
            top_ks=[0, 0],
            top_ps=[1.0, 1.0],
            repetition_penalties=[2.0, 1.0],
            seen_token_masks=seen,
        )
        self.assertEqual(picked.tolist(), [5, 2])

    def test_qwen_asr_non_greedy_decode_tokens_runs_vectorized_without_scalar_crash(self) -> None:
        from h3_app.serve.models.qwen_asr import QwenASRModelRunner, _ActiveAsrStream, _AsrRequest
        import numpy as np

        dummy = object.__new__(QwenASRModelRunner)
        fake_logits = torch.full((2, 12), -40.0, dtype=torch.float32)
        fake_logits[0, 7] = 8.0
        fake_logits[1, 4] = 8.0

        req0 = _AsrRequest(
            samples=np.zeros(160, dtype=np.float32),
            context="",
            force_language=None,
            max_new_tokens=8,
            temperature=0.65,
            top_k=1,
            top_p=0.9,
            cancel_event=None,
        )
        req1 = _AsrRequest(
            samples=np.zeros(160, dtype=np.float32),
            context="",
            force_language=None,
            max_new_tokens=8,
            temperature=0.0,
            top_k=20,
            top_p=0.9,
            cancel_event=None,
        )
        streams = [_ActiveAsrStream(0, req0, 10, 1, [1]), _ActiveAsrStream(1, req1, 12, 2, [2])]
        self.assertEqual(dummy._sample_token(fake_logits[0], req0), 7)
        with patch.object(QwenASRModelRunner, "_decode_batch", return_value=fake_logits):
            self.assertEqual(dummy._decode_tokens(streams), [7, 4])


if __name__ == "__main__":
    unittest.main()
