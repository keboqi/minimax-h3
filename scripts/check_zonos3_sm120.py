"""Numerical smoke tests. Run with the native venv on SM120, no model files required."""
import sys
from pathlib import Path

import torch
from zonos3.nvfp4 import dequantize_nvfp4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_app/audio/serving"))
import zonos3_sm120 as sm


def check_projection(up):
    top, n, k = 2, 32, 640 if up else 2560
    ids = torch.tensor([1, 0, 0, 1], dtype=torch.int32)
    packed = torch.randint(256, (2, n, k // 2), dtype=torch.uint8)
    blocks = torch.rand(2, n, k // 16).to(torch.float8_e4m3fn)
    scales = torch.tensor([0.03, 0.01])
    x = torch.randn(2 if up else 4, k, dtype=torch.bfloat16)
    y = torch.empty(4, n // 2 if up else n)
    sm._project[(n // 8, 4)](x, ids, packed, blocks, scales, y, top, n, k, up, 8)
    w = dequantize_nvfp4(packed, blocks, scales, torch.float32)
    rows = x.float().repeat_interleave(top, dim=0) if up else x.float()
    ref = (w[ids] * rows[:, None]).sum(-1)
    if up:
        ref = ref[:, 0::2] * torch.nn.functional.silu(ref[:, 1::2])
    torch.testing.assert_close(y, ref, atol=2e-5, rtol=2e-5)


def check_delta():
    state = torch.randn(3, 4, 128, 128)
    ref = state.clone()
    q, k = (torch.nn.functional.normalize(torch.randn(5, 2, 128), dim=-1).bfloat16() for _ in range(2))
    v = torch.randn(5, 4, 128, dtype=torch.bfloat16)
    a, b = torch.rand(2, 5, 4)
    o = torch.empty_like(v)
    sm.delta_prefill(o, state, q, k, v, state, a, b, torch.tensor([0, 3, 5]), 128**-0.5,
                     state_indices=torch.tensor([2, 0], dtype=torch.int32))
    for t, slot in enumerate([2, 2, 2, 0, 0]):
        s = ref[slot]
        key, query = (z[t].float().repeat_interleave(2, dim=0)[:, None] for z in (k, q))
        s.mul_(a[t, :, None, None])
        s.add_(((v[t] - (s * key).sum(-1)) * b[t, :, None])[:, :, None] * key)
        torch.testing.assert_close(o[t].float(), (s * query).sum(-1) * 128**-0.5, atol=1e-4, rtol=.005)
    torch.testing.assert_close(state, ref)


def check_attention():
    pages = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    lengths = torch.tensor([40, 35], dtype=torch.int32)
    k, v = torch.randn(2, 4, 32, 2, 128, dtype=torch.bfloat16)
    q = torch.randn(5, 4, 128, dtype=torch.bfloat16)
    out, = sm.paged_attention(q, k, v, page_table=pages, seqused_k=lengths, causal=True,
                              cu_seqlens_q=torch.tensor([0, 2, 5], dtype=torch.int32), max_seqlen_q=3,
                              window_size_left=9)
    for i, (seq, end) in enumerate([(0, 39), (0, 40), (1, 33), (1, 34), (1, 35)]):
        keys, values = (z[pages[seq]].flatten(0, 1)[end-10:end].float().repeat_interleave(2, 1)
                        for z in (k, v))
        p = ((keys * q[i]).sum(-1) * 128**-0.5).softmax(0)
        torch.testing.assert_close(out[i].float(), (p[..., None] * values).sum(0), atol=1e-4, rtol=.005)


if __name__ == "__main__":
    torch.set_default_device("cuda")
    torch.manual_seed(42)
    check_projection(True)
    check_projection(False)
    check_delta()
    check_attention()
    print("SM120 NVFP4, DeltaNet and paged attention checks passed")
