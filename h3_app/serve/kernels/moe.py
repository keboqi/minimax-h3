"""W4A16 NVFP4, W8A16 Block-128 FP8, and Per-Row Q8 MoE Triton & PyTorch kernels (`h3_app.serve.kernels.moe`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .norm_rope import HAS_TRITON, can_use_triton, tl, triton

E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_GROUP_SIZE = 16
FP8_BLOCK_SIZE = 128
_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _e2m1_lut(device: torch.device) -> torch.Tensor:
    lut = _E2M1_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor([*E2M1_TABLE, *(-v for v in E2M1_TABLE)], device=device, dtype=torch.float32)
        _E2M1_LUT_CACHE[device] = lut
    return lut


def route_topk_renorm(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(topk_ids [rows, top_k] int32, topk_weights [rows, top_k] router_logits.dtype)`."""
    probs = torch.softmax(router_logits.float(), dim=-1)
    weights, ids = torch.topk(probs, top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return ids.to(torch.int32), weights.to(router_logits.dtype)


def dequantize_nvfp4_reference(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    interleaved_gate_up: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference unpack for `W4A16_NVFP4` `[..., rows, cols // 2]` uint8 weights."""
    lut = _e2m1_lut(packed.device)
    lo = (packed & 0x0F).long()
    hi = ((packed >> 4) & 0x0F).long()
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).flatten(-2)
    bscale = block_scale.float().repeat_interleave(NVFP4_GROUP_SIZE, dim=-1)
    out = vals * bscale
    gs = global_scale.float()
    if interleaved_gate_up:
        if gs.ndim == packed.ndim - 1:
            rows = out.shape[-2]
            out = out.view(*out.shape[:-2], rows // 2, 2, out.shape[-1])
            out = out * gs.unsqueeze(-2).unsqueeze(-1)
            out = out.reshape(*packed.shape[:-2], rows, -1)
        else:
            while gs.ndim < out.ndim:
                gs = gs.unsqueeze(-1)
            out = out * gs
    else:
        while gs.ndim < out.ndim:
            gs = gs.unsqueeze(-1)
        out = out * gs
    return out.to(out_dtype)


if HAS_TRITON:
    @triton.jit
    def _unpack_nvfp4_matrix(packed, scales, global_scale, lut, out, count, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < count
        byte = tl.load(packed + i, valid, other=0).to(tl.int32)
        scale = tl.load(scales + i // 8, valid, other=0.).to(tl.float32)
        gs = tl.load(global_scale).to(tl.float32)
        lo = tl.load(lut + (byte & 15)) * scale * gs
        hi = tl.load(lut + (byte >> 4)) * scale * gs
        tl.store(out + 2 * i, lo, valid)
        tl.store(out + 2 * i + 1, hi, valid)


def unpack_nvfp4_matrix(packed, scales, global_scale, *, out_dtype):
    """Fuse E2M1 lookup and both scales, keeping the dense GEMM's rounding and reduction."""
    if (can_use_triton(packed) and packed.ndim == 2 and packed.dtype == torch.uint8
            and packed.is_contiguous() and scales.is_contiguous() and global_scale.numel() == 1
            and packed.shape[1] % 8 == 0 and scales.shape == (packed.shape[0], packed.shape[1] // 8)
            and 0 < packed.numel() < 2**30):
        out = torch.empty((packed.shape[0], packed.shape[1] * 2), device=packed.device, dtype=out_dtype)
        with torch.cuda.device(packed.device):
            _unpack_nvfp4_matrix[(triton.cdiv(packed.numel(), 512),)](
                packed, scales, global_scale, _e2m1_lut(packed.device), out, packed.numel(), 512,
            )
        return out
    return dequantize_nvfp4_reference(packed, scales, global_scale, out_dtype=out_dtype)


def dequantize_block_fp8_reference(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference unpack for `[..., rows, cols]` block-128 FP8 weights."""
    rows, cols = weight.shape[-2], weight.shape[-1]
    exp_scale = (
        scale_inv.float()
        .repeat_interleave(block_size, dim=-2)
        .repeat_interleave(block_size, dim=-1)[..., :rows, :cols]
    )
    return (weight.float() * exp_scale).to(out_dtype)


def _build_expert_tiles(
    topk_ids: torch.Tensor, block_m: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flat_ids = topk_ids.reshape(-1)
    sorted_experts, sorted_routes = torch.sort(flat_ids)
    unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
    tiles_per_expert = (counts + block_m - 1) // block_m
    total_tiles = int(tiles_per_expert.sum().item())
    if total_tiles == 0:
        empty = torch.empty(0, dtype=torch.int32, device=topk_ids.device)
        return sorted_routes.to(torch.int32), empty, empty, empty
    expert_offsets = torch.zeros_like(counts)
    if counts.numel() > 1:
        expert_offsets[1:] = counts.cumsum(0)[:-1]
    tile_expert_idx = torch.repeat_interleave(
        torch.arange(unique_experts.numel(), device=topk_ids.device, dtype=torch.int64),
        tiles_per_expert,
    )
    first_tile = torch.zeros_like(tiles_per_expert)
    if tiles_per_expert.numel() > 1:
        first_tile[1:] = tiles_per_expert.cumsum(0)[:-1]
    local_idx = torch.arange(total_tiles, device=topk_ids.device, dtype=torch.int64) - first_tile[tile_expert_idx]
    tile_starts = expert_offsets[tile_expert_idx] + local_idx * block_m
    tile_counts = (counts[tile_expert_idx] - local_idx * block_m).clamp(max=block_m)
    tile_experts = unique_experts[tile_expert_idx]
    return (
        sorted_routes.to(torch.int32),
        tile_experts.to(torch.int32),
        tile_starts.to(torch.int32),
        tile_counts.to(torch.int32),
    )


def _moe_weighted_sum(yr: torch.Tensor, topk_weights: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    rows, top_k = int(topk_weights.shape[0]), int(topk_weights.shape[1])
    hidden = int(yr.shape[-1])
    if can_use_triton(yr) and hidden <= 8192 and top_k <= 16 and yr.is_contiguous():
        w = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
        out = torch.empty((rows, hidden), dtype=out_dtype, device=yr.device)
        block_h = triton.next_power_of_2(hidden)
        _moe_weighted_sum_kernel[(rows,)](
            yr, w, out, top_k, hidden, block_h, num_warps=4 if block_h >= 1024 else 2,
        )
        return out
    weighted = yr.view(rows, top_k, hidden) * topk_weights.float().unsqueeze(-1)
    return weighted.sum(dim=1).to(out_dtype)


def nvfp4_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global: torch.Tensor,
    *,
    gate_first: bool = True,
    act_buf: torch.Tensor | None = None,
    yr_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute routed W4A16 NVFP4 MoE (`gate_first=True` for `[gate, up]`, `False` for `[up, gate]`).

    Accepts `w13_global` as either `[E, 2]` (ModelOpt separate gate/up scales) or `[E]` (Zyphra/vLLM shared scale).
    """
    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    two_inter = w13_packed.shape[1]
    inter = two_inter // 2
    pairs = rows * top_k
    if rows == 0:
        return torch.empty_like(x)

    num_experts = int(w13_packed.shape[0])
    if can_use_triton(x) and hidden % 128 == 0 and inter % 128 == 0:
        flat_ids = topk_ids.reshape(-1)
        act = act_buf[:pairs] if act_buf is not None else torch.empty((pairs, inter), dtype=torch.float32, device=x.device)
        yr = yr_buf[:pairs] if yr_buf is not None else torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        grouped_min_pairs = max(256, 6 * num_experts)
        if pairs >= grouped_min_pairs and act_buf is None and inter % 32 == 0 and hidden % 64 == 0:
            w13_g2 = w13_global.unsqueeze(-1).expand(-1, 2).contiguous() if w13_global.ndim == 1 else w13_global
            sorted_routes, tile_experts, tile_starts, tile_counts = _build_expert_tiles(topk_ids, block_m=16)
            num_tiles = tile_experts.numel()
            _nvfp4_moe_grouped_kernel[(two_inter // 64, num_tiles)](
                x,
                sorted_routes,
                tile_experts,
                tile_starts,
                tile_counts,
                w13_packed,
                w13_scale,
                w13_g2,
                act,
                top_k,
                two_inter,
                hidden,
                True,
                gate_first,
                16,
                64,
                64,
            )
            act_bf16 = act.to(torch.bfloat16)
            _nvfp4_moe_grouped_kernel[(hidden // 64, num_tiles)](
                act_bf16,
                sorted_routes,
                tile_experts,
                tile_starts,
                tile_counts,
                w2_packed,
                w2_scale,
                w2_global,
                yr,
                top_k,
                hidden,
                inter,
                False,
                gate_first,
                16,
                64,
                64,
            )
        else:
            shared_global = w13_global.ndim == 1
            bk_up = 256 if hidden % 256 == 0 else 128
            bk_dn = 256 if inter % 256 == 0 and inter >= 1024 else 128
            rows_up = 32
            rows_dn = 32 if pairs >= 128 else 16
            _nvfp4_moe_decode_kernel[(two_inter // rows_up, pairs)](
                x,
                flat_ids,
                w13_packed,
                w13_scale,
                w13_global,
                act,
                top_k,
                two_inter,
                hidden,
                True,
                gate_first,
                shared_global,
                rows_up,
                bk_up,
                num_warps=4,
            )
            _nvfp4_moe_decode_kernel[(hidden // rows_dn, pairs)](
                act,
                flat_ids,
                w2_packed,
                w2_scale,
                w2_global,
                yr,
                top_k,
                hidden,
                inter,
                False,
                gate_first,
                True,
                rows_dn,
                bk_dn,
                num_warps=4,
            )
        return _moe_weighted_sum(yr, topk_weights, x.dtype)

    w13_g2 = w13_global.unsqueeze(-1).expand(-1, 2).contiguous() if w13_global.ndim == 1 else w13_global

    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(topk_ids).tolist():
        mask = topk_ids == int(e)
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        w13 = dequantize_nvfp4_reference(
            w13_packed[e], w13_scale[e], w13_g2[e], interleaved_gate_up=True, out_dtype=torch.float32
        )
        w2 = dequantize_nvfp4_reference(
            w2_packed[e], w2_scale[e], w2_global[e], interleaved_gate_up=False, out_dtype=torch.float32
        )
        proj = xf[tok_idx] @ w13.T
        even, odd = proj[:, 0::2], proj[:, 1::2]
        gate, up = (even, odd) if gate_first else (odd, even)
        y = (F.silu(gate) * up) @ w2.T
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


def nvfp4_relu2_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scale: torch.Tensor,
    up_global: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_global: torch.Tensor,
) -> torch.Tensor:
    """Execute routed W4A16 NVFP4 ReLU² MoE (Nemotron-H: `relu(x @ W_up.T)^2 @ W_down.T`).

    Supports any `hidden` and `inter` divisible by 64 on Triton CUDA (e.g. `H=2688, I=1856`).
    """
    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    inter = up_packed.shape[1]
    pairs = rows * top_k
    if rows == 0:
        return torch.empty_like(x)

    if can_use_triton(x) and hidden % 64 == 0 and inter % 64 == 0:
        flat_ids = topk_ids.reshape(-1)
        act = torch.empty((pairs, inter), dtype=torch.bfloat16, device=x.device)
        yr = torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        if pairs >= 256:
            sorted_routes, tile_experts, tile_starts, tile_counts = _build_expert_tiles(topk_ids, block_m=16)
            num_tiles = tile_experts.numel()
            _nvfp4_relu2_moe_grouped_kernel[(inter // 64, num_tiles)](
                x,
                sorted_routes,
                tile_experts,
                tile_starts,
                tile_counts,
                up_packed,
                up_scale,
                up_global,
                act,
                top_k,
                inter,
                hidden,
                True,
                16,
                64,
                64,
            )
            _nvfp4_relu2_moe_grouped_kernel[(hidden // 64, num_tiles)](
                act,
                sorted_routes,
                tile_experts,
                tile_starts,
                tile_counts,
                down_packed,
                down_scale,
                down_global,
                yr,
                top_k,
                hidden,
                inter,
                False,
                16,
                64,
                64,
            )
        else:
            bk_up = 128 if hidden % 128 == 0 else 64
            bk_dn = 128 if inter % 128 == 0 else 64
            _nvfp4_relu2_moe_decode_kernel[(inter // 8, pairs)](
                x,
                flat_ids,
                up_packed,
                up_scale,
                up_global,
                act,
                top_k,
                inter,
                hidden,
                True,
                8,
                bk_up,
                num_warps=2,
            )
            _nvfp4_relu2_moe_decode_kernel[(hidden // 8, pairs)](
                act,
                flat_ids,
                down_packed,
                down_scale,
                down_global,
                yr,
                top_k,
                hidden,
                inter,
                False,
                8,
                bk_dn,
                num_warps=2,
            )
        return _moe_weighted_sum(yr, topk_weights, x.dtype)

    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(topk_ids).tolist():
        mask = topk_ids == int(e)
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        w_up = dequantize_nvfp4_reference(
            up_packed[e], up_scale[e], up_global[e], interleaved_gate_up=False, out_dtype=torch.float32
        )
        w_down = dequantize_nvfp4_reference(
            down_packed[e], down_scale[e], down_global[e], interleaved_gate_up=False, out_dtype=torch.float32
        )
        y = F.relu(xf[tok_idx] @ w_up.T).square() @ w_down.T
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


def fp8_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale_inv: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    *,
    gate_first: bool = True,
    act_buf: torch.Tensor | None = None,
    yr_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute routed block-128 FP8 MoE (`w13_weight` `[E, 2*I, K]`)."""
    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    two_inter = w13_weight.shape[1]
    inter = two_inter // 2
    pairs = rows * top_k
    if rows == 0:
        return torch.empty_like(x)

    if can_use_triton(x) and hidden % 128 == 0 and inter % 128 == 0:
        flat_ids = topk_ids.reshape(-1)
        act = act_buf[:pairs] if act_buf is not None else torch.empty((pairs, inter), dtype=torch.float32, device=x.device)
        yr = yr_buf[:pairs] if yr_buf is not None else torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        _fp8_moe_decode_kernel[(two_inter // 8, pairs)](
            x, flat_ids, w13_weight, w13_scale_inv, act, top_k, two_inter, hidden, hidden // 128, True, gate_first, 8
        )
        _fp8_moe_decode_kernel[(hidden // 8, pairs)](
            act, flat_ids, w2_weight, w2_scale_inv, yr, top_k, hidden, inter, inter // 128, False, gate_first, 8
        )
        return _moe_weighted_sum(yr, topk_weights, x.dtype)

    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(topk_ids).tolist():
        mask = topk_ids == int(e)
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        raw_inter = w13_weight[e].view(inter, 2, hidden)
        cat_w13 = torch.cat((raw_inter[:, 0, :], raw_inter[:, 1, :]), dim=0)
        deq_w13 = dequantize_block_fp8_reference(cat_w13, w13_scale_inv[e])
        deq_w2 = dequantize_block_fp8_reference(w2_weight[e], w2_scale_inv[e])
        proj = xf[tok_idx] @ deq_w13.T
        first, second = proj[:, :inter], proj[:, inter:]
        gate, up = (first, second) if gate_first else (second, first)
        y = (F.silu(gate) * up) @ deq_w2.T
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


def nvfp4_linear_forward(
    x: torch.Tensor,
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
) -> torch.Tensor:
    """W4A16 NVFP4 linear projection (`x [..., K] @ dequant(packed [N, K//2]).T`).

    Uses a zero-allocation Triton decode kernel for small decode batches (`rows <= 16`)
    avoiding full-matrix dequantization overhead and remaining 100% CUDA-graph safe.
    """
    orig_shape = x.shape
    cols = int(orig_shape[-1])
    rows = x.numel() // cols if cols > 0 else 0
    out_features = int(packed.shape[0])
    if rows == 0:
        return torch.empty((*orig_shape[:-1], out_features), dtype=x.dtype, device=x.device)

    x_2d = x.reshape(rows, cols)
    if (
        can_use_triton(x_2d)
        and rows <= 16
        and cols % 128 == 0
        and out_features % 8 == 0
        and packed.is_contiguous()
        and block_scale.is_contiguous()
    ):
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        y = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
        _nvfp4_linear_decode_kernel[(out_features // 8, rows)](
            x_c, packed, block_scale, global_scale, y, out_features, cols, 8
        )
        return y.reshape(*orig_shape[:-1], out_features)

    w = dequantize_nvfp4_reference(packed, block_scale, global_scale, out_dtype=x.dtype)
    return F.linear(x_2d, w).reshape(*orig_shape[:-1], out_features)


def bf16_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    interleaved: bool = False,
    gate_first: bool = True,
    round_act_dtype: torch.dtype | None = None,
    act_buf: torch.Tensor | None = None,
    yr_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute routed BF16/FP32 MoE (`w13 [E, 2*I, K]`, `w2 [E, K, I]`).

    Supports both:
    - Pair-interleaved `w13` (`interleaved=True, gate_first=False`: even=up, odd=gate — ZONOS3-Small)
    - Half-concatenated `w13` (`interleaved=False, gate_first=True`: first half=gate, second half=up — Qwen3.5-MoE)
    """
    rows, hidden = x.shape
    if rows == 0:
        return torch.empty_like(x)
    top_k = int(topk_ids.shape[1])
    inter = int(w13.shape[1]) // 2
    pairs = rows * top_k
    if (
        can_use_triton(x)
        and (rows <= 32 or act_buf is not None)
        and hidden % 64 == 0
        and inter % 64 == 0
        and w13.is_contiguous()
        and w2.is_contiguous()
        and (round_act_dtype is None or round_act_dtype == torch.bfloat16)
    ):
        x_c = x if x.is_contiguous() else x.contiguous()
        flat_ids = topk_ids.reshape(-1)
        act = act_buf[:pairs] if act_buf is not None else torch.empty((pairs, inter), dtype=torch.float32, device=x.device)
        yr = yr_buf[:pairs] if yr_buf is not None else torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        bk_up = 128 if hidden % 128 == 0 else 64
        bk_dn = 128 if inter % 128 == 0 else 64
        _bf16_moe_up_decode_kernel[(inter // 8, pairs)](
            x_c,
            flat_ids,
            w13,
            act,
            top_k,
            inter,
            hidden,
            interleaved,
            gate_first,
            round_act_dtype == torch.bfloat16,
            8,
            bk_up,
            num_warps=2,
        )
        _bf16_moe_down_decode_kernel[(hidden // 8, pairs)](
            act,
            flat_ids,
            w2,
            yr,
            hidden,
            inter,
            8,
            bk_dn,
            num_warps=2,
        )
        return _moe_weighted_sum(yr, topk_weights, x.dtype)

    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    use_bf16_mm = x.is_cuda and w13.dtype == torch.bfloat16
    x_mm = x.to(torch.bfloat16) if use_bf16_mm else x.float()
    for e in torch.unique(topk_ids).tolist():
        mask = topk_ids == int(e)
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        w13_e = w13[e] if use_bf16_mm else w13[e].float()
        w2_e = w2[e] if use_bf16_mm else w2[e].float()
        proj = (x_mm[tok_idx] @ w13_e.T).float()
        if interleaved:
            a, b = proj[:, 0::2], proj[:, 1::2]
        else:
            a, b = proj.chunk(2, dim=-1)
        gate, up = (a, b) if gate_first else (b, a)
        act = F.silu(gate) * up
        if round_act_dtype is not None:
            act = act.to(round_act_dtype)
        act_mm = act.to(torch.bfloat16) if use_bf16_mm else act.float()
        y = (act_mm @ w2_e.T).float()
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


def q8_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    gate_first: bool = False,
    act_buf: torch.Tensor | None = None,
    yr_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute routed per-row INT8/Q8 MoE (`w13_q [E, 2*I, K] int8`, `w13_s [E, 2*I]` or `[E, 2*I, 1]`)."""
    rows, hidden = x.shape
    if rows == 0:
        return torch.empty_like(x)
    num_experts = int(w13_q.shape[0])
    two_inter = int(w13_q.shape[1])
    inter = two_inter // 2
    top_k = int(topk_ids.shape[1])
    pairs = rows * top_k
    if (
        can_use_triton(x)
        and hidden % 64 == 0
        and inter % 64 == 0
        and w13_q.is_contiguous()
        and w2_q.is_contiguous()
    ):
        x_c = x if x.is_contiguous() else x.contiguous()
        s13 = w13_s.reshape(num_experts, two_inter).contiguous()
        s2 = w2_s.reshape(num_experts, hidden).contiguous()
        act_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        act = act_buf[:pairs] if act_buf is not None else torch.empty((pairs, inter), dtype=act_dtype, device=x.device)
        yr = yr_buf[:pairs] if yr_buf is not None else torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        if pairs >= 256 and rows > 32 and act_buf is None and inter % 32 == 0 and hidden % 64 == 0:
            sorted_routes, tile_experts, tile_starts, tile_counts = _build_expert_tiles(topk_ids, block_m=16)
            num_tiles = tile_experts.numel()
            _q8_moe_grouped_kernel[(two_inter // 64, num_tiles)](
                x_c,
                sorted_routes,
                tile_experts,
                tile_starts,
                tile_counts,
                w13_q,
                s13,
                act,
                top_k,
                two_inter,
                hidden,
                True,
                gate_first,
                16,
                64,
                64,
            )
            _q8_moe_grouped_kernel[(hidden // 64, num_tiles)](
                act,
                sorted_routes,
                tile_experts,
                tile_starts,
                tile_counts,
                w2_q,
                s2,
                yr,
                top_k,
                hidden,
                inter,
                False,
                gate_first,
                16,
                64,
                64,
            )
        else:
            flat_ids = topk_ids.reshape(-1)
            bk_up = 128 if hidden % 128 == 0 else 64
            bk_dn = 128 if inter % 128 == 0 else 64
            _q8_moe_up_decode_kernel[(inter // 8, pairs)](
                x_c,
                flat_ids,
                w13_q,
                s13,
                act,
                top_k,
                inter,
                hidden,
                gate_first,
                8,
                bk_up,
                num_warps=2,
            )
            _q8_moe_down_decode_kernel[(hidden // 8, pairs)](
                act,
                flat_ids,
                w2_q,
                s2,
                yr,
                hidden,
                inter,
                8,
                bk_dn,
                num_warps=2,
            )
        return _moe_weighted_sum(yr, topk_weights, x.dtype)

    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    # Zyphra's reference rounds the dequantized experts and both projections
    # to the activation dtype. Only routing weights and accumulation stay fp32.
    for e in torch.unique(topk_ids).tolist():
        tok_idx, k_idx = (topk_ids == e).nonzero(as_tuple=True)
        w13 = (w13_q[e].float() * w13_s[e].float().reshape(-1, 1)).to(x.dtype)
        w2 = (w2_q[e].float() * w2_s[e].float().reshape(-1, 1)).to(x.dtype)
        proj = x.index_select(0, tok_idx) @ w13.T
        even, odd = proj[:, 0::2], proj[:, 1::2]
        gate, up = (even, odd) if gate_first else (odd, even)
        y = (up * F.silu(gate)) @ w2.T
        out.index_add_(0, tok_idx, y.float() * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


if HAS_TRITON:

    @triton.jit
    def _moe_weighted_sum_kernel(
        Yr,
        Weights,
        Out,
        TOP: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        base = row * TOP * H + offs
        w_base = row * TOP
        for k in tl.static_range(0, TOP):
            w = tl.load(Weights + w_base + k).to(tl.float32)
            v = tl.load(Yr + base + k * H, mask=mask, other=0.0).to(tl.float32)
            acc += v * w
        tl.store(Out + row * H + offs, acc.to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _nvfp4_moe_decode_kernel(
        X,
        IDs,
        Packed,
        Blocks,
        Globals,
        Y,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        UP: tl.constexpr,
        GATE_FIRST: tl.constexpr,
        SHARED_GLOBAL: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        matrix_row = expert * N + row
        x_row = (pair // TOP) if UP else pair
        acc = tl.zeros((ROWS,), dtype=tl.float32)

        half_k: tl.constexpr = K // 2
        scale_k: tl.constexpr = K // 16
        half_bk: tl.constexpr = BLOCK_K // 2
        scale_bk: tl.constexpr = BLOCK_K // 16

        p_base = Packed + matrix_row[:, None] * half_k
        s_base = Blocks + matrix_row[:, None] * scale_k
        x_base = X + x_row * K
        offs_b = tl.arange(0, half_bk)
        offs_s = tl.arange(0, scale_bk)
        offs_k = tl.arange(0, BLOCK_K)

        for start in range(0, K, BLOCK_K):
            byte = tl.load(p_base + (start // 2) + offs_b[None, :]).to(tl.int32)
            lo = byte & 15
            hi = (byte >> 4) & 15
            mag_lo = ((0xC8643210 >> ((lo & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            mag_hi = ((0xC8643210 >> ((hi & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            w_lo = tl.where(lo < 8, mag_lo, -mag_lo)
            w_hi = tl.where(hi < 8, mag_hi, -mag_hi)

            scale = tl.load(s_base + (start // 16) + offs_s[None, :]).to(tl.float32)
            x_pair = tl.load(x_base + start + offs_k).to(tl.float32)
            x_lo, x_hi = tl.split(tl.reshape(x_pair, (half_bk, 2)))

            prod = w_lo * x_lo[None, :] + w_hi * x_hi[None, :]
            acc += tl.sum(tl.sum(tl.reshape(prod, (ROWS, scale_bk, 8)), axis=2) * scale, axis=1)

        if UP:
            even, odd = tl.split(tl.reshape(acc, (ROWS // 2, 2)))
            if SHARED_GLOBAL:
                g = tl.load(Globals + expert).to(tl.float32) * 0.5
                even = even * g
                odd = odd * g
            else:
                g0 = tl.load(Globals + expert * 2 + 0).to(tl.float32) * 0.5
                g1 = tl.load(Globals + expert * 2 + 1).to(tl.float32) * 0.5
                even = even * g0
                odd = odd * g1
            if GATE_FIRST:
                act = (even * tl.sigmoid(even)) * odd
            else:
                act = (odd * tl.sigmoid(odd)) * even
            dst = pair * (N // 2) + tl.program_id(0) * (ROWS // 2) + tl.arange(0, ROWS // 2)
            tl.store(Y + dst, act.to(Y.dtype.element_ty))
        else:
            g = tl.load(Globals + expert).to(tl.float32) * 0.5
            tl.store(Y + pair * N + row, (acc * g).to(Y.dtype.element_ty))

    @triton.jit
    def _nvfp4_moe_grouped_kernel(
        X,
        SortedRoutes,
        TileExperts,
        TileStarts,
        TileCounts,
        Packed,
        Blocks,
        Globals,
        Y,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        UP: tl.constexpr,
        GATE_FIRST: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tile_id = tl.program_id(1)
        pid_n = tl.program_id(0)
        expert = tl.load(TileExperts + tile_id).to(tl.int64)
        t_start = tl.load(TileStarts + tile_id)
        t_count = tl.load(TileCounts + tile_id)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < t_count
        route_idx = tl.load(SortedRoutes + t_start + offs_m, mask=m_mask, other=0)
        x_rows = (route_idx // TOP) if UP else route_idx

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        w_rows = expert * N + offs_n

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(X + x_rows[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(
                tl.bfloat16
            )
            byte = tl.load(Packed + w_rows[:, None] * (K // 2) + (offs_k[None, :] // 2))
            code = (byte.to(tl.int32) >> ((offs_k[None, :] % 2) * 4)) & 15
            mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            scale = tl.load(Blocks + w_rows[:, None] * (K // 16) + (offs_k[None, :] // 16)).to(tl.float32)
            w_deq = (tl.where(code < 8, mag, -mag) * scale).to(tl.bfloat16)
            acc += tl.dot(x_tile, tl.trans(w_deq))

        if UP:
            even, odd = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2)))
            g0 = tl.load(Globals + expert * 2 + 0).to(tl.float32) * 0.5
            g1 = tl.load(Globals + expert * 2 + 1).to(tl.float32) * 0.5
            even = even * g0
            odd = odd * g1
            if GATE_FIRST:
                act = (even * tl.sigmoid(even)) * odd
            else:
                act = (odd * tl.sigmoid(odd)) * even
            out_cols = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
            tl.store(Y + route_idx[:, None] * (N // 2) + out_cols[None, :], act.to(Y.dtype.element_ty), mask=m_mask[:, None])
        else:
            g = tl.load(Globals + expert).to(tl.float32) * 0.5
            tl.store(Y + route_idx[:, None] * N + offs_n[None, :], (acc * g).to(Y.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _fp8_moe_decode_kernel(
        X,
        IDs,
        Weight,
        ScaleInv,
        Y,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        SCALE_COLS: tl.constexpr,
        UP: tl.constexpr,
        GATE_FIRST: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        matrix_row = expert * N + row
        orig_row = ((row // 2) + (row % 2) * (N // 2)) if UP else row
        scale_row = expert * (N // 128) + (orig_row // 128)
        x_row = (pair // TOP) if UP else pair
        acc = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, 128):
            col = start + tl.arange(0, 128)
            w_f8 = tl.load(Weight + matrix_row[:, None] * K + col[None, :]).to(tl.float32)
            s_inv = tl.load(ScaleInv + scale_row * SCALE_COLS + (start // 128)).to(tl.float32)
            x = tl.load(X + x_row * K + col).to(tl.float32)
            acc += tl.sum((w_f8 * s_inv[:, None]) * x[None, :], axis=1)
        if UP:
            even, odd = tl.split(tl.reshape(acc, (ROWS // 2, 2)))
            act = ((even * tl.sigmoid(even)) * odd) if GATE_FIRST else ((odd * tl.sigmoid(odd)) * even)
            dst = pair * (N // 2) + tl.program_id(0) * (ROWS // 2) + tl.arange(0, ROWS // 2)
            tl.store(Y + dst, act.to(Y.dtype.element_ty))
        else:
            tl.store(Y + pair * N + row, acc.to(Y.dtype.element_ty))

    @triton.jit
    def _nvfp4_relu2_moe_decode_kernel(
        X,
        IDs,
        Packed,
        Blocks,
        Globals,
        Y,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        APPLY_RELU2: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        matrix_row = expert * N + row
        x_row = (pair // TOP) if APPLY_RELU2 else pair
        acc = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, BLOCK_K):
            col = start + tl.arange(0, BLOCK_K)
            byte = tl.load(Packed + matrix_row[:, None] * (K // 2) + (col[None, :] // 2))
            code = (byte.to(tl.int32) >> ((col[None, :] % 2) * 4)) & 15
            mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            scale = tl.load(Blocks + matrix_row[:, None] * (K // 16) + (col[None, :] // 16)).to(tl.float32)
            x = tl.load(X + x_row * K + col).to(tl.float32)
            w = tl.where(code < 8, mag, -mag) * scale
            acc += tl.sum(w * x[None, :], axis=1)
        g = tl.load(Globals + expert).to(tl.float32) * 0.5
        val = acc * g
        if APPLY_RELU2:
            val = tl.maximum(val, 0.0)
            val = val * val
        tl.store(Y + pair * N + row, val.to(Y.dtype.element_ty))

    @triton.jit
    def _nvfp4_relu2_moe_grouped_kernel(
        X,
        SortedRoutes,
        TileExperts,
        TileStarts,
        TileCounts,
        Packed,
        Blocks,
        Globals,
        Y,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        APPLY_RELU2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tile_id = tl.program_id(1)
        pid_n = tl.program_id(0)
        expert = tl.load(TileExperts + tile_id).to(tl.int64)
        t_start = tl.load(TileStarts + tile_id)
        t_count = tl.load(TileCounts + tile_id)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < t_count
        route_idx = tl.load(SortedRoutes + t_start + offs_m, mask=m_mask, other=0)
        x_rows = (route_idx // TOP) if APPLY_RELU2 else route_idx

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        w_rows = expert * N + offs_n

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(X + x_rows[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(
                tl.bfloat16
            )
            byte = tl.load(Packed + w_rows[:, None] * (K // 2) + (offs_k[None, :] // 2))
            code = (byte.to(tl.int32) >> ((offs_k[None, :] % 2) * 4)) & 15
            mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            scale = tl.load(Blocks + w_rows[:, None] * (K // 16) + (offs_k[None, :] // 16)).to(tl.float32)
            w_deq = (tl.where(code < 8, mag, -mag) * scale).to(tl.bfloat16)
            acc += tl.dot(x_tile, tl.trans(w_deq))

        g = tl.load(Globals + expert).to(tl.float32) * 0.5
        val = acc * g
        if APPLY_RELU2:
            val = tl.maximum(val, 0.0)
            val = val * val
        tl.store(Y + route_idx[:, None] * N + offs_n[None, :], val.to(Y.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _nvfp4_linear_decode_kernel(
        X,
        Packed,
        Blocks,
        GlobalScale,
        Y,
        N: tl.constexpr,
        K: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        m = tl.program_id(1)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        acc = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, 128):
            col = start + tl.arange(0, 128)
            byte = tl.load(Packed + row[:, None] * (K // 2) + (col[None, :] // 2))
            code = (byte.to(tl.int32) >> ((col[None, :] % 2) * 4)) & 15
            mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            scale = tl.load(Blocks + row[:, None] * (K // 16) + (col[None, :] // 16)).to(tl.float32)
            xv = tl.load(X + m * K + col).to(tl.float32)
            w = tl.where(code < 8, mag, -mag) * scale
            acc += tl.sum(w * xv[None, :], axis=1)
        g = tl.load(GlobalScale).to(tl.float32) * 0.5
        tl.store(Y + m * N + row, (acc * g).to(Y.dtype.element_ty))

    @triton.jit
    def _bf16_moe_up_decode_kernel(
        X,
        IDs,
        Weight,
        Y,
        TOP: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        GATE_FIRST: tl.constexpr,
        ROUND_BF16: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        x_row = pair // TOP
        if INTERLEAVED:
            mat_a = expert * (2 * INTER) + 2 * row
            mat_b = expert * (2 * INTER) + 2 * row + 1
        else:
            mat_a = expert * (2 * INTER) + row
            mat_b = expert * (2 * INTER) + INTER + row
        acc_a = tl.full((ROWS,), 0.0, tl.float32)
        acc_b = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, BLOCK_K):
            col = start + tl.arange(0, BLOCK_K)
            xv = tl.load(X + x_row * K + col).to(tl.float32)
            wa = tl.load(Weight + mat_a[:, None] * K + col[None, :]).to(tl.float32)
            wb = tl.load(Weight + mat_b[:, None] * K + col[None, :]).to(tl.float32)
            acc_a += tl.sum(wa * xv[None, :], axis=1)
            acc_b += tl.sum(wb * xv[None, :], axis=1)
        if GATE_FIRST:
            act = (acc_a * tl.sigmoid(acc_a)) * acc_b
        else:
            act = (acc_b * tl.sigmoid(acc_b)) * acc_a
        if ROUND_BF16:
            act = act.to(tl.bfloat16).to(tl.float32)
        tl.store(Y + pair * INTER + row, act.to(Y.dtype.element_ty))

    @triton.jit
    def _bf16_moe_down_decode_kernel(
        X,
        IDs,
        Weight,
        Y,
        N: tl.constexpr,
        K: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        mat_row = expert * N + row
        acc = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, BLOCK_K):
            col = start + tl.arange(0, BLOCK_K)
            xv = tl.load(X + pair * K + col).to(tl.float32)
            wv = tl.load(Weight + mat_row[:, None] * K + col[None, :]).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)
        tl.store(Y + pair * N + row, acc.to(Y.dtype.element_ty))

    @triton.jit
    def _q8_moe_up_decode_kernel(
        X,
        IDs,
        Weight,
        Scale,
        Y,
        TOP: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        GATE_FIRST: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        x_row = pair // TOP
        mat_a = expert * (2 * INTER) + 2 * row
        mat_b = expert * (2 * INTER) + 2 * row + 1
        acc_a = tl.full((ROWS,), 0.0, tl.float32)
        acc_b = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, BLOCK_K):
            col = start + tl.arange(0, BLOCK_K)
            xv = tl.load(X + x_row * K + col).to(tl.float32)
            wa = tl.load(Weight + mat_a[:, None] * K + col[None, :]).to(tl.float32)
            wb = tl.load(Weight + mat_b[:, None] * K + col[None, :]).to(tl.float32)
            acc_a += tl.sum(wa * xv[None, :], axis=1)
            acc_b += tl.sum(wb * xv[None, :], axis=1)
        sa = tl.load(Scale + mat_a).to(tl.float32)
        sb = tl.load(Scale + mat_b).to(tl.float32)
        acc_a = acc_a * sa
        acc_b = acc_b * sb
        if GATE_FIRST:
            act = (acc_a * tl.sigmoid(acc_a)) * acc_b
        else:
            act = (acc_b * tl.sigmoid(acc_b)) * acc_a
        tl.store(Y + pair * INTER + row, act.to(Y.dtype.element_ty))

    @triton.jit
    def _q8_moe_down_decode_kernel(
        X,
        IDs,
        Weight,
        Scale,
        Y,
        N: tl.constexpr,
        K: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        mat_row = expert * N + row
        acc = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, BLOCK_K):
            col = start + tl.arange(0, BLOCK_K)
            xv = tl.load(X + pair * K + col).to(tl.float32)
            wv = tl.load(Weight + mat_row[:, None] * K + col[None, :]).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)
        sv = tl.load(Scale + mat_row).to(tl.float32)
        tl.store(Y + pair * N + row, (acc * sv).to(Y.dtype.element_ty))

    @triton.jit
    def _q8_moe_grouped_kernel(
        X,
        SortedRoutes,
        TileExperts,
        TileStarts,
        TileCounts,
        Weight,
        Scale,
        Y,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        UP: tl.constexpr,
        GATE_FIRST: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tile_id = tl.program_id(1)
        pid_n = tl.program_id(0)
        expert = tl.load(TileExperts + tile_id).to(tl.int64)
        t_start = tl.load(TileStarts + tile_id)
        t_count = tl.load(TileCounts + tile_id)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < t_count
        route_idx = tl.load(SortedRoutes + t_start + offs_m, mask=m_mask, other=0)
        x_rows = (route_idx // TOP) if UP else route_idx

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        w_rows = expert * N + offs_n

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(X + x_rows[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0).to(
                tl.bfloat16
            )
            w_tile = tl.load(Weight + w_rows[:, None] * K + offs_k[None, :]).to(tl.bfloat16)
            acc += tl.dot(x_tile, tl.trans(w_tile))

        scale = tl.load(Scale + w_rows).to(tl.float32)
        acc = acc * scale[None, :]
        if UP:
            even, odd = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2)))
            if GATE_FIRST:
                act = (even * tl.sigmoid(even)) * odd
            else:
                act = (odd * tl.sigmoid(odd)) * even
            out_cols = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
            tl.store(
                Y + route_idx[:, None] * (N // 2) + out_cols[None, :],
                act.to(Y.dtype.element_ty),
                mask=m_mask[:, None],
            )
        else:
            tl.store(Y + route_idx[:, None] * N + offs_n[None, :], acc.to(Y.dtype.element_ty), mask=m_mask[:, None])
