"""Linux SM120 entry point for Zyphra's pinned zonos3-serve (native NVFP4 artifacts).

Keep engine, scheduling, codec, sampling and portable CuTe kernels upstream.
Replace Hopper-specific kernels only in this isolated server process.
"""
from functools import partial
import math
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, IDs, Packed, Blocks, Globals, Y, TOP: tl.constexpr, N: tl.constexpr,
             K: tl.constexpr, UP: tl.constexpr, ROWS: tl.constexpr):
    # One route per grid row. Unpack E2M1 into registers, never expand the whole model.
    pair = tl.program_id(1)
    expert = tl.load(IDs + pair)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    matrix_row = expert * N + row
    x_row = pair // TOP if UP else pair
    acc = tl.full((ROWS,), 0., tl.float32)
    for start in range(0, K, 128):
        col = start + tl.arange(0, 128)
        byte = tl.load(Packed + matrix_row[:, None] * (K // 2) + col[None, :] // 2)
        code = (byte.to(tl.int32) >> ((col[None, :] % 2) * 4)) & 15
        # Twice the magnitudes [0, .5, 1, 1.5, 2, 3, 4, 6], indexed by low three bits.
        mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
        scale = tl.load(Blocks + matrix_row[:, None] * (K // 16) + col[None, :] // 16)
        x = tl.load(X + x_row * K + col).to(tl.float32)
        w = tl.where(code < 8, mag, -mag) * scale.to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    acc *= tl.load(Globals + expert) * 0.5
    if UP:
        # Native w13 rows alternate up, gate.
        up, gate = tl.split(tl.reshape(acc, (ROWS // 2, 2)))
        dst = pair * (N // 2) + tl.program_id(0) * (ROWS // 2) + tl.arange(0, ROWS // 2)
        tl.store(Y + dst, up * gate * tl.sigmoid(gate))
    else:
        tl.store(Y + pair * N + row, acc)


def prepare_weights(*weights, device, interleaved_up_gate):
    if not interleaved_up_gate:
        raise ValueError("Expected native interleaved NVFP4 weights")
    return tuple(t.to(device) for t in weights)


def expert_ffn(raw, rstd, bias, prepared, ws, out, *, latent_up=None, residual=None):
    from zonos3.kernels.router import route

    n = raw.shape[0]
    ids, weights = ws.ids[:n], ws.w[:n]
    route(raw, rstd, bias, weights, ids)
    top = ids.shape[1]
    latent, hidden = ws.x_routed.shape[1], ws.act.shape[1]
    x = ws.x_routed[:n]
    x.copy_(raw[:, :latent])
    pairs = n * top
    _project[(2 * hidden // 8, pairs)](x, ids, *prepared[:3], ws.act, top, 2 * hidden, latent, True, 8)
    _project[(latent // 8, pairs)](ws.act, ids, *prepared[3:], ws.yr, top, latent, hidden, False, 8)
    rows = ws.yr[:pairs].view(n, top, latent)
    rows.mul_(weights.unsqueeze(-1))
    torch.sum(rows, dim=1, out=x)
    if latent_up is None:
        return out.copy_(x)
    return torch.addmm(residual, x, latent_up.T, out=out)


@triton.jit
def _delta(O, S, Q, K, V, Alpha, Beta, CU, Slots, Scale: tl.constexpr,
           HQ: tl.constexpr, HV: tl.constexpr, D: tl.constexpr):
    # Native state is [slot, value head, value channel, key channel].
    seq, head = tl.program_id(2), tl.program_id(1)
    slot = tl.load(Slots + seq)
    i = tl.program_id(0) * 8 + tl.arange(0, 8)
    j = tl.arange(0, D)
    ptr = S + ((slot * HV + head) * D + i[:, None]) * D + j[None, :]
    state = tl.load(ptr)
    for t in range(tl.load(CU + seq), tl.load(CU + seq + 1)):
        qk = (t * HQ + head // (HV // HQ)) * D + j
        q = tl.load(Q + qk).to(tl.float32)
        k = tl.load(K + qk).to(tl.float32)
        v = tl.load(V + (t * HV + head) * D + i).to(tl.float32)
        state *= tl.load(Alpha + t * HV + head)
        update = (v - tl.sum(state * k[None, :], 1)) * tl.load(Beta + t * HV + head)
        state += update[:, None] * k[None, :]
        tl.store(O + (t * HV + head) * D + i, tl.sum(state * q[None, :], 1) * Scale)
    tl.store(ptr, state)


def delta_prefill(o, state, q, k, v, initial, alpha, beta, cu, scale, *, state_indices):
    assert initial is state
    _, hv, d = v.shape
    _delta[(d // 8, hv, state_indices.numel())](
        o, state, q, k, v, alpha, beta, cu, state_indices, scale, q.shape[1], hv, d
    )


@triton.jit
def _paged(Q, K, V, O, Pages, Length, CU, PageStride, Scale: tl.constexpr,
           H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
           WINDOW: tl.constexpr, FIXED: tl.constexpr, WIDTH: tl.constexpr):
    seq, head, pos = tl.program_id(2), tl.program_id(1), tl.program_id(0)
    if FIXED:
        first = seq * FIXED
        count = FIXED
    else:
        first = tl.load(CU + seq)
        count = tl.load(CU + seq + 1) - first
        if pos >= count:
            return
    end = tl.load(Length + seq) - count + pos + 1
    start = tl.maximum(0, end - WINDOW - 1) if WINDOW >= 0 else 0
    d = tl.arange(0, WIDTH)
    off = ((first + pos) * H + head) * D + d
    q = tl.load(Q + off, d < D, 0).to(tl.float32)
    total = 0.
    peak = -float("inf")
    acc = tl.full((WIDTH,), 0., tl.float32)
    for base in range(start, end, 32):
        t = base + tl.arange(0, 32)
        page = tl.load(Pages + seq * PageStride + t // PAGE, t < end, 0)
        row = (page * PAGE + t % PAGE) * HK + head // (H // HK)
        idx = row[:, None] * D + d[None, :]
        mask = (t[:, None] < end) & (d[None, :] < D)
        k = tl.load(K + idx, mask, 0).to(tl.float32)
        v = tl.load(V + idx, mask, 0).to(tl.float32)
        logits = tl.where(t < end, tl.sum(k * q[None, :], 1) * Scale, -float("inf"))
        hi = tl.maximum(peak, tl.max(logits, 0))
        keep = tl.exp(peak - hi)
        p = tl.exp(logits - hi)
        total = total * keep + tl.sum(p, 0)
        acc = acc * keep + tl.sum(p[:, None] * v, 0)
        peak = hi
    tl.store(O + off, tl.where(total > 0, acc / total, 0.), d < D)


def paged_attention(q, k, v, *, page_table, seqused_k, causal, softmax_scale=None,
                    cu_seqlens_q=None, max_seqlen_q=None, window_size_left=-1,
                    window_size_right=0, pack_gqa=False, out=None):
    assert causal and window_size_right == 0 and k.is_contiguous() and v.is_contiguous()
    fixed = q.shape[1] if cu_seqlens_q is None else 0
    h, d = q.shape[-2:]
    q = q.contiguous()
    if out is None:
        out = torch.empty_like(q)
    assert out.is_contiguous() and page_table.stride(1) == 1
    _paged[(fixed or max_seqlen_q, h, page_table.shape[0])](
        q, k, v, out, page_table, seqused_k.contiguous(), cu_seqlens_q, page_table.stride(0),
        softmax_scale or 1 / math.sqrt(d), h, k.shape[-2], d, k.shape[1],
        window_size_left, fixed, triton.next_power_of_2(d)
    )
    return (out,)


def linear(x, w, residual=None, out=None):
    if residual is None:
        return torch.mm(x, w.T, out=out)
    return torch.addmm(residual, x, w.T, out=out)


def sample(logits, u, temperature, top_k, top_p, penalty, recent, allow_eoa, force,
           mask_bits, mask_id, out, recent_slots=None):
    from zonos3.kernels.sample import sample as cute_sample

    if logits.shape[1] != 1:
        return cute_sample(logits, u, temperature, top_k, top_p, penalty, recent, allow_eoa,
                           force, mask_bits, mask_id, out, recent_slots)
    # The text sampler alone needs 41088 * 4 bytes of shared memory for order keys.
    x = 15 * torch.tanh(logits[:, 0].float() / 15)
    bits = mask_bits.view(torch.int32).index_select(0, mask_id.clamp_min(0))
    shifts = torch.arange(32, device=x.device, dtype=torch.int32)
    allowed = ((bits.unsqueeze(-1) >> shifts) & 1).view_as(x).bool()
    x.masked_fill_((mask_id[:, None] >= 0) & ~allowed, -torch.inf)
    values, ids = torch.sort(x, descending=True, stable=True)
    scores = values[:, :128] / temperature[:, None].clamp_min(1e-8)
    rank = torch.arange(128, device=x.device)
    scores.masked_fill_((top_k[:, None] > 0) & (rank >= top_k[:, None]), -torch.inf)
    p = scores.softmax(-1)
    kept = p.masked_fill_((p.cumsum(-1) - p > top_p[:, None]) & (rank > 0), 0.)
    cdf = kept.cumsum(-1)
    pick = (cdf <= u * cdf[:, -1:]).sum(-1, keepdim=True).clamp_max(127)
    pick.masked_fill_(temperature[:, None] <= 0, 0)
    return out.copy_(torch.where(force >= 0, force, ids.gather(1, pick)))


def install():
    from zonos3 import sampling
    sampling.sample = sample
    from zonos3.kernels import common
    common.OPTIONS = "--enable-tvm-ffi --gpu-arch sm_120a"
    # common.compile binds its default options at definition time.
    common.compile = partial(common.compile, options=common.OPTIONS)

    from zonos3.kernels import attention, delta_rule, experts, linear as dense, nvfp4_moe, nvfp4_moe_prefill
    from zonos3.codec import stream

    dense.linear = linear
    attention._flash_attn_fwd = stream._flash_attn_fwd = paged_attention
    delta_rule.delta_rule_prefill_dsl_sm90 = delta_prefill
    nvfp4_moe.prepare_nvfp4_moe_weights = prepare_weights
    nvfp4_moe.set_next_weight_prefetch = lambda *args: None
    nvfp4_moe_prefill.nvfp4_moe_prefill_workspace = lambda device: None
    experts.nvfp4_expert_ffn = expert_ffn


def cached_args(argv, args):
    """Skip Hub requests on repeat starts, but only for a complete native snapshot."""
    from huggingface_hub import try_to_load_from_cache
    from zonos3.hub import DEFAULT_REPO_ID, NATIVE_FOLDER, required_files

    if args.artifact != DEFAULT_REPO_ID or args.revision or Path(args.artifact).is_dir():
        return argv
    config = try_to_load_from_cache(args.artifact, f"{NATIVE_FOLDER}/config.json")
    if isinstance(config, str):
        folder = Path(config).parent
        needed = (*required_files(args.precision), "wave_encoder.safetensors")
        if all((folder / name).is_file() for name in needed):
            return [*argv, "--artifact", str(folder)]
    return argv


if __name__ == "__main__":
    from zonos3 import serve

    args = serve.parse_args()
    if args.precision != "nvfp4" or len(args.devices) != 1 or torch.cuda.get_device_capability(args.devices[0]) != (12, 0):
        raise SystemExit("SM120 adapter requires a single SM120 GPU and native NVFP4 weights")
    torch.cuda.set_device(args.devices[0])
    install()
    serve.main(cached_args(sys.argv[1:], args))
