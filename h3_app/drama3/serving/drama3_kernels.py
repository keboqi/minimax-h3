"""Triton & PyTorch kernels for Native `drama3-serve` (`FishOmniModel` / Qwen3.5-MoE + Codebook Tower).

Provides portable, zero-host-sync GPU kernels across SM80+ (A100, L40S, H100/H200, B200/B300,
RTX PRO 6000 SM120) with exact pure-PyTorch reference fallbacks for CPU testing and verification:
- W4A16 ModelOpt NVFP4 MoE (`dangvansam/drama-3-nvfp4`): skinny per-route CUDA-graphable decode
  kernel with fused interleaved `[gate, up]` SwiGLU + expert-grouped Tensor-Core (`tl.dot`) prefill.
- W8A16 block-128 FP8 MoE (`fishaudio/drama-3`): skinny decode + grouped prefill.
- Fused GatedDeltaNet causal depthwise `conv1d` + gates + L2-normalized recurrent state update +
  `RMSNormGated` (both single-step CUDA-graphable decode and variable-length prefill).
- `GemmaRMSNorm` (`(1 + weight) * rms_norm`), NeoX & interleaved partial RoPE, slot KV-cache writes,
  and Flash-Decoding GQA (`16 Q heads, 2 KV heads, D=256`).
- Zero-sync GPU semantic RAS (`RAS_WINDOW = 16`) and top-k / top-p codebook sampling.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - Windows / CPU-only CI fallback
    triton = None
    tl = None
    HAS_TRITON = False

E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_GROUP_SIZE = 16
FP8_BLOCK_SIZE = 128

RAS_WINDOW = 16
RAS_TEMPERATURE = 1.0
RAS_TOP_K = 30
RAS_TOP_P = 0.95
CODEBOOK_TOP_K = 30
MIN_TEMPERATURE = 1e-5


def can_use_triton(tensor: torch.Tensor) -> bool:
    return bool(HAS_TRITON and tensor.is_cuda)


# ---------------------------------------------------------------------------
# Norms & RoPE
# ---------------------------------------------------------------------------


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-centered RMSNorm (`(1.0 + weight) * rms_norm(x)`), computed in FP32."""
    dim = x.shape[-1]
    if can_use_triton(x) and x.ndim in (2, 3) and x.stride(-1) == 1 and dim <= 4096:
        orig_shape = x.shape
        if x.ndim == 2:
            bsz, heads = orig_shape[0], 1
            # Pass `sx_h = dim` (divisible by 16; multiplied by `h == 0`) to avoid a separate `sx_h == 0` compile
            sx_b, sx_h = x.stride(0), dim
        else:
            bsz, heads = orig_shape[0], orig_shape[1]
            sx_b, sx_h = x.stride(0), x.stride(1)
        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)
        if bsz > 0 and heads > 0:
            block_d = triton.next_power_of_2(dim)
            _gemma_rms_norm_kernel[(heads, bsz)](
                x,
                weight,
                out,
                sx_b,
                sx_h,
                eps,
                dim,
                block_d,
            )
        return out
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).to(x.dtype)


def rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Standard (non-zero-centered) RMSNorm multiplied by `silu(gate)` for GatedDeltaNet."""
    target_dt = out_dtype if out_dtype is not None else x.dtype
    dim = x.shape[-1]
    if (
        can_use_triton(x)
        and x.ndim in (2, 3)
        and gate.shape == x.shape
        and x.stride(-1) == 1
        and gate.stride(-1) == 1
        and dim <= 4096
    ):
        orig_shape = x.shape
        if x.ndim == 2:
            bsz, heads = orig_shape[0], 1
            sx_b, sx_h = x.stride(0), dim
            sg_b, sg_h = gate.stride(0), dim
        else:
            bsz, heads = orig_shape[0], orig_shape[1]
            sx_b, sx_h = x.stride(0), x.stride(1)
            sg_b, sg_h = gate.stride(0), gate.stride(1)
        out = torch.empty(orig_shape, dtype=target_dt, device=x.device)
        if bsz > 0 and heads > 0:
            block_d = triton.next_power_of_2(dim)
            _rms_norm_gated_kernel[(heads, bsz)](
                x,
                gate,
                weight,
                out,
                sx_b,
                sx_h,
                sg_b,
                sg_h,
                eps,
                dim,
                block_d,
            )
        return out
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (normed * weight.float()) * F.silu(gate.float())
    return out.to(target_dt)


def build_rope_cache(
    max_positions: int,
    rotary_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(cos, sin)` each `[max_positions, rotary_dim // 2]` in FP32."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / float(rotary_dim))
    )
    angles = torch.outer(torch.arange(max_positions, device=device, dtype=torch.float32), inv_freq)
    return angles.cos().contiguous(), angles.sin().contiguous()


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    *,
    interleaved: bool,
) -> torch.Tensor:
    """Apply partial RoPE to `x` `[rows, heads, head_dim]` at `positions` `[rows]`."""
    if (
        can_use_triton(x)
        and x.ndim == 3
        and x.stride(-1) == 1
        and rotary_dim > 0
        and (rotary_dim & (rotary_dim - 1)) == 0
        and x.shape[-1] <= 1024
    ):
        bsz, heads, head_dim = x.shape
        out = torch.empty((bsz, heads, head_dim), dtype=x.dtype, device=x.device)
        if bsz > 0 and heads > 0:
            half = rotary_dim // 2
            tail_len = max(1, head_dim - rotary_dim)
            tail_block = triton.next_power_of_2(tail_len)
            _partial_rope_kernel[(heads, bsz)](
                x,
                cos,
                sin,
                positions,
                out,
                x.stride(0),
                x.stride(1),
                cos.stride(0),
                head_dim,
                rotary_dim,
                half,
                tail_block,
                interleaved,
            )
        return out
    c = cos.index_select(0, positions).unsqueeze(1)  # [rows, 1, rotary_dim // 2]
    s = sin.index_select(0, positions).unsqueeze(1)
    rot = x[..., :rotary_dim].float()
    tail = x[..., rotary_dim:]
    if interleaved:
        even = rot[..., 0::2]
        odd = rot[..., 1::2]
        rotated = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)
    else:
        half = rotary_dim // 2
        x1 = rot[..., :half]
        x2 = rot[..., half:]
        rotated = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    return torch.cat((rotated.to(x.dtype), tail), dim=-1)


# ---------------------------------------------------------------------------
# NVFP4 & Block-FP8 Reference Dequantization (CPU & Parity Oracle)
# ---------------------------------------------------------------------------


def dequantize_nvfp4_reference(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    interleaved_gate_up: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference unpack for ModelOpt `W4A16_NVFP4` `[..., rows, cols // 2]` uint8 weights.

    - Low nibble holds even column `2*j`, high nibble holds odd column `2*j + 1`.
    - `block_scale` is `[..., rows, cols // 16]` `float8_e4m3fn`.
    - `global_scale` is `[...]` (for `w2`) or `[..., 2]` (for interleaved `[gate, up]` `w13`).
    """
    lut = torch.tensor(
        [*E2M1_TABLE, *(-v for v in E2M1_TABLE)],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = (packed & 0x0F).long()
    hi = ((packed >> 4) & 0x0F).long()
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).flatten(-2)  # [..., rows, cols]
    bscale = block_scale.float().repeat_interleave(NVFP4_GROUP_SIZE, dim=-1)
    out = vals * bscale
    gs = global_scale.float()
    if interleaved_gate_up:
        if gs.ndim == packed.ndim - 1:
            # [..., 2] -> apply gs[..., 0] to even rows (gate) and gs[..., 1] to odd rows (up)
            rows = out.shape[-2]
            out = out.view(*out.shape[:-2], rows // 2, 2, out.shape[-1])
            out = out * gs.unsqueeze(-2).unsqueeze(-1)
            out = out.reshape(*packed.shape[:-2], rows, -1)
        else:
            out = out * gs.unsqueeze(-1).unsqueeze(-1)
    else:
        while gs.ndim < out.ndim:
            gs = gs.unsqueeze(-1)
        out = out * gs
    return out.to(out_dtype)


def dequantize_block_fp8_reference(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference unpack for `fishaudio/drama-3` `[..., rows, cols]` block-128 FP8 weights."""
    rows, cols = weight.shape[-2], weight.shape[-1]
    exp_scale = (
        scale_inv.float()
        .repeat_interleave(block_size, dim=-2)
        .repeat_interleave(block_size, dim=-1)[..., :rows, :cols]
    )
    return (weight.float() * exp_scale).to(out_dtype)


# ---------------------------------------------------------------------------
# Triton Kernels (NVFP4 MoE, Block-FP8 MoE, GatedDeltaNet, Slot Flash-Decoding GQA)
# ---------------------------------------------------------------------------

if HAS_TRITON:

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
        ROWS: tl.constexpr,
    ):
        """Skinny per-route W4A16 NVFP4 projection with fused interleaved `[gate, up]` SwiGLU."""
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        matrix_row = expert * N + row
        x_row = (pair // TOP) if UP else pair
        acc = tl.full((ROWS,), 0.0, tl.float32)
        for start in range(0, K, 128):
            col = start + tl.arange(0, 128)
            byte = tl.load(Packed + matrix_row[:, None] * (K // 2) + (col[None, :] // 2))
            code = (byte.to(tl.int32) >> ((col[None, :] % 2) * 4)) & 15
            mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            scale = tl.load(Blocks + matrix_row[:, None] * (K // 16) + (col[None, :] // 16)).to(tl.float32)
            x = tl.load(X + x_row * K + col).to(tl.float32)
            w = tl.where(code < 8, mag, -mag) * scale
            acc += tl.sum(w * x[None, :], axis=1)
        if UP:
            # Interleaved rows: even row = gate, odd row = up
            gate, up = tl.split(tl.reshape(acc, (ROWS // 2, 2)))
            g_gate = tl.load(Globals + expert * 2 + 0).to(tl.float32) * 0.5
            g_up = tl.load(Globals + expert * 2 + 1).to(tl.float32) * 0.5
            gate = gate * g_gate
            up = up * g_up
            act = (gate * tl.sigmoid(gate)) * up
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
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Expert-grouped Tensor-Core (`tl.dot` BF16) W4A16 NVFP4 kernel for prompt prefill.

        Unpacks each `[BLOCK_N, BLOCK_K]` expert weight tile once for up to `BLOCK_M` routed tokens.
        When `UP=True`, `Packed` rows are interleaved `[gate_0, up_0, gate_1, up_1, ...]`, so
        `BLOCK_N` (multiple of 2) produces `BLOCK_N // 2` SwiGLU output channels per tile.
        """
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
            x_tile = tl.load(
                X + x_rows[:, None] * K + offs_k[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            byte = tl.load(Packed + w_rows[:, None] * (K // 2) + (offs_k[None, :] // 2))
            code = (byte.to(tl.int32) >> ((offs_k[None, :] % 2) * 4)) & 15
            mag = ((0xC8643210 >> ((code & 7) * 4).to(tl.uint32)) & 15).to(tl.float32)
            scale = tl.load(Blocks + w_rows[:, None] * (K // 16) + (offs_k[None, :] // 16)).to(tl.float32)
            w_deq = (tl.where(code < 8, mag, -mag) * scale).to(tl.bfloat16)
            acc += tl.dot(x_tile, tl.trans(w_deq))

        if UP:
            pair_acc = tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2))
            gate, up = tl.split(pair_acc)
            g_gate = tl.load(Globals + expert * 2 + 0).to(tl.float32) * 0.5
            g_up = tl.load(Globals + expert * 2 + 1).to(tl.float32) * 0.5
            gate = gate * g_gate
            up = up * g_up
            act = (gate * tl.sigmoid(gate)) * up
            out_cols = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
            tl.store(
                Y + route_idx[:, None] * (N // 2) + out_cols[None, :],
                act.to(Y.dtype.element_ty),
                mask=m_mask[:, None],
            )
        else:
            g = tl.load(Globals + expert).to(tl.float32) * 0.5
            out = acc * g
            tl.store(
                Y + route_idx[:, None] * N + offs_n[None, :],
                out.to(Y.dtype.element_ty),
                mask=m_mask[:, None],
            )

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
        ROWS: tl.constexpr,
    ):
        """Skinny per-route block-128 FP8 projection with fused interleaved `[gate, up]` SwiGLU."""
        pair = tl.program_id(1)
        expert = tl.load(IDs + pair).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        matrix_row = expert * N + row
        # For interleaved w13 (`UP=True`), original row before interleaving was `(row // 2) + (row % 2) * (N // 2)`.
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
            gate, up = tl.split(tl.reshape(acc, (ROWS // 2, 2)))
            act = (gate * tl.sigmoid(gate)) * up
            dst = pair * (N // 2) + tl.program_id(0) * (ROWS // 2) + tl.arange(0, ROWS // 2)
            tl.store(Y + dst, act.to(Y.dtype.element_ty))
        else:
            tl.store(Y + pair * N + row, acc.to(Y.dtype.element_ty))

    @triton.jit
    def _gdn_conv_step_kernel(
        QKV,
        ConvState,
        ConvWeight,
        SlotIDs,
        OutMixed,
        qkv_row_stride,
        CONV_DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused causal depthwise `conv1d` (`k=4`) state shift + `silu` for `B` decode streams."""
        b = tl.program_id(1)
        slot = tl.load(SlotIDs + b).to(tl.int64)
        c = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c < CONV_DIM

        state_base = ConvState + (slot * CONV_DIM + c) * 3
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)
        x_new = tl.load(QKV + b * qkv_row_stride + c, mask=mask, other=0.0)
        xf = x_new.to(tl.float32)

        w_base = ConvWeight + c * 4
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

        tl.store(state_base + 0, s1.to(ConvState.dtype.element_ty), mask=mask)
        tl.store(state_base + 1, s2.to(ConvState.dtype.element_ty), mask=mask)
        tl.store(state_base + 2, x_new.to(ConvState.dtype.element_ty), mask=mask)

        y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xf
        y_silu = y * tl.sigmoid(y)
        tl.store(OutMixed + b * CONV_DIM + c, y_silu.to(OutMixed.dtype.element_ty), mask=mask)

    @triton.jit
    def _gdn_recurrent_step_kernel(
        MixedQKV,
        A,
        B_in,
        GDecay,
        DtBias,
        State,
        SlotIDs,
        Out,
        a_row_stride,
        b_row_stride,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        D: tl.constexpr,
        ROWS_V: tl.constexpr,
    ):
        """Fused L2-normalized Gated Delta Rule step (`State [slots, HV, D_v, D_k]`) for `B` decode rows."""
        b = tl.program_id(2)
        vh = tl.program_id(1)
        vi = tl.program_id(0) * ROWS_V + tl.arange(0, ROWS_V)
        kh = vh // (HV // HQ)
        slot = tl.load(SlotIDs + b).to(tl.int64)
        dk = tl.arange(0, D)

        key_dim = HQ * D
        val_dim = HV * D
        conv_dim = 2 * key_dim + val_dim
        row_base = MixedQKV + b * conv_dim

        q_raw = tl.load(row_base + kh * D + dk).to(tl.float32)
        k_raw = tl.load(row_base + key_dim + kh * D + dk).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-12) * (1.0 / tl.sqrt(float(D)))
        k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-12)
        q = q_raw * q_inv
        k = k_raw * k_inv

        v = tl.load(row_base + 2 * key_dim + vh * D + vi).to(tl.float32)
        a_val = tl.load(A + b * a_row_stride + vh).to(tl.float32) + tl.load(DtBias + vh).to(tl.float32)
        # softplus(a_val) with numerical stability
        sp = tl.where(a_val > 20.0, a_val, tl.log(1.0 + tl.exp(a_val)))
        g = tl.load(GDecay + vh).to(tl.float32) * sp
        alpha = tl.exp(g)
        b_raw = tl.load(B_in + b * b_row_stride + vh).to(tl.float32)
        beta = tl.sigmoid(b_raw)

        s_ptr = State + ((slot * HV + vh) * D + vi[:, None]) * D + dk[None, :]
        s = tl.load(s_ptr).to(tl.float32)
        s = s * alpha
        upd = (v - tl.sum(s * k[None, :], axis=1)) * beta
        s = s + upd[:, None] * k[None, :]
        tl.store(s_ptr, s)

        out_v = tl.sum(s * q[None, :], axis=1)
        tl.store(Out + (b * HV + vh) * D + vi, out_v)

    @triton.jit
    def _gdn_prefill_kernel(
        MixedQKV,
        Alpha,
        Beta,
        State,
        SlotPtr,
        Out,
        T,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        D: tl.constexpr,
        ROWS_V: tl.constexpr,
    ):
        """Sequential-in-register Triton prefill for one slot across `T` tokens."""
        vh = tl.program_id(1)
        vi = tl.program_id(0) * ROWS_V + tl.arange(0, ROWS_V)
        kh = vh // (HV // HQ)
        slot = tl.load(SlotPtr).to(tl.int64)
        dk = tl.arange(0, D)

        key_dim = HQ * D
        val_dim = HV * D
        conv_dim = 2 * key_dim + val_dim

        s_ptr = State + ((slot * HV + vh) * D + vi[:, None]) * D + dk[None, :]
        s = tl.load(s_ptr).to(tl.float32)

        scale_q = 1.0 / tl.sqrt(float(D))
        for t in range(0, T):
            row_base = MixedQKV + t * conv_dim
            q_raw = tl.load(row_base + kh * D + dk).to(tl.float32)
            k_raw = tl.load(row_base + key_dim + kh * D + dk).to(tl.float32)
            q = q_raw * (tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-12) * scale_q)
            k = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-12)
            v = tl.load(row_base + 2 * key_dim + vh * D + vi).to(tl.float32)
            alpha = tl.load(Alpha + t * HV + vh).to(tl.float32)
            beta = tl.load(Beta + t * HV + vh).to(tl.float32)

            s = s * alpha
            upd = (v - tl.sum(s * k[None, :], axis=1)) * beta
            s = s + upd[:, None] * k[None, :]
            out_v = tl.sum(s * q[None, :], axis=1)
            tl.store(Out + (t * HV + vh) * D + vi, out_v)

        tl.store(s_ptr, s)

    @triton.jit
    def _slot_gqa_decode_kernel(
        Q,
        KCache,
        VCache,
        SlotIDs,
        Positions,
        Out,
        k_slot_stride,
        k_head_stride,
        k_seq_stride,
        SCALE: tl.constexpr,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """CUDA-graphable Flash-Decoding GQA over `[max_slots, HKV, max_seq, D]` slot KV cache."""
        b = tl.program_id(1)
        qh = tl.program_id(0)
        kvh = qh // (HQ // HKV)
        slot = tl.load(SlotIDs + b).to(tl.int64)
        pos = tl.load(Positions + b)
        end = tl.maximum(pos + 1, 0)
        # Idle padded rows in a bucketed CUDA graph pass `pos < 0`; emit zeros cleanly.
        d = tl.arange(0, D)
        q_off = (b * HQ + qh) * D + d
        if pos < 0:
            tl.store(Out + q_off, tl.zeros((D,), dtype=Out.dtype.element_ty))
            return

        q = tl.load(Q + q_off).to(tl.float32)
        k_base = KCache + slot * k_slot_stride + kvh * k_head_stride
        v_base = VCache + slot * k_slot_stride + kvh * k_head_stride

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((D,), dtype=tl.float32)
        for start_t in range(0, end, BLOCK_T):
            t = start_t + tl.arange(0, BLOCK_T)
            t_mask = t < end
            kv_offs = t[:, None] * k_seq_stride + d[None, :]
            k = tl.load(k_base + kv_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_base + kv_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            scores = tl.where(t_mask, tl.sum(k * q[None, :], axis=1) * SCALE, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(scores - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_ij

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(Out + q_off, out.to(Out.dtype.element_ty))

    @triton.jit
    def _gemma_rms_norm_kernel(
        X,
        Weight,
        Out,
        sx_b,
        sx_h,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-pass `(1.0 + weight) * rms_norm(x)` supporting strided 2D/3D views."""
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + b * sx_b + h * sx_h + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / float(D) + eps)
        y = x * inv_rms * (1.0 + w)
        tl.store(Out + (b * num_h + h) * D + cols, y.to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_gated_kernel(
        X,
        Gate,
        Weight,
        Out,
        sx_b,
        sx_h,
        sg_b,
        sg_h,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-pass `weight * rms_norm(x) * silu(gate)` supporting strided views."""
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + b * sx_b + h * sx_h + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(Gate + b * sg_b + h * sg_h + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / float(D) + eps)
        silu_g = g * tl.sigmoid(g)
        y = (x * inv_rms * w) * silu_g
        tl.store(Out + (b * num_h + h) * D + cols, y.to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _partial_rope_kernel(
        X,
        Cos,
        Sin,
        Positions,
        Out,
        sx_b,
        sx_h,
        cos_row_stride,
        D: tl.constexpr,
        ROT_DIM: tl.constexpr,
        HALF: tl.constexpr,
        TAIL_BLOCK: tl.constexpr,
        INTERLEAVED: tl.constexpr,
    ):
        """Fused NeoX / interleaved partial RoPE + tail passthrough on strided `[B, H, D]`."""
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        pos = tl.load(Positions + b).to(tl.int64)
        x_base = X + b * sx_b + h * sx_h
        out_base = Out + (b * num_h + h) * D
        k = tl.arange(0, HALF)
        c = tl.load(Cos + pos * cos_row_stride + k).to(tl.float32)
        s = tl.load(Sin + pos * cos_row_stride + k).to(tl.float32)
        if INTERLEAVED:
            even = tl.load(x_base + 2 * k).to(tl.float32)
            odd = tl.load(x_base + 2 * k + 1).to(tl.float32)
            tl.store(out_base + 2 * k, (even * c - odd * s).to(Out.dtype.element_ty))
            tl.store(out_base + 2 * k + 1, (odd * c + even * s).to(Out.dtype.element_ty))
        else:
            x1 = tl.load(x_base + k).to(tl.float32)
            x2 = tl.load(x_base + HALF + k).to(tl.float32)
            tl.store(out_base + k, (x1 * c - x2 * s).to(Out.dtype.element_ty))
            tl.store(out_base + HALF + k, (x2 * c + x1 * s).to(Out.dtype.element_ty))
        if D > ROT_DIM:
            tail = ROT_DIM + tl.arange(0, TAIL_BLOCK)
            tmask = tail < D
            tl.store(out_base + tail, tl.load(x_base + tail, mask=tmask, other=0.0), mask=tmask)


# ---------------------------------------------------------------------------
# High-Level MoE, GatedDeltaNet, Attention, and Sampling Dispatchers
# ---------------------------------------------------------------------------


def route_topk_renorm(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(topk_ids [rows, top_k] int32, topk_weights [rows, top_k] bf16/fp32)`."""
    probs = torch.softmax(router_logits.float(), dim=-1)
    weights, ids = torch.topk(probs, top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return ids.to(torch.int32), weights.to(router_logits.dtype)


def _build_expert_tiles(topk_ids: torch.Tensor, block_m: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group `flat_ids` (`[rows * top_k]`) into homogeneous expert tiles of size `<= block_m`."""
    flat_ids = topk_ids.reshape(-1)
    sorted_experts, sorted_routes = torch.sort(flat_ids)
    unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
    # Vectorized expansion into tiles of at most `block_m` routes per expert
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
    first_tile_of_expert = torch.zeros_like(tiles_per_expert)
    if tiles_per_expert.numel() > 1:
        first_tile_of_expert[1:] = tiles_per_expert.cumsum(0)[:-1]
    local_tile_idx = torch.arange(total_tiles, device=topk_ids.device, dtype=torch.int64) - first_tile_of_expert[tile_expert_idx]
    tile_starts = expert_offsets[tile_expert_idx] + local_tile_idx * block_m
    tile_counts = (counts[tile_expert_idx] - local_tile_idx * block_m).clamp(max=block_m)
    tile_experts = unique_experts[tile_expert_idx]
    return (
        sorted_routes.to(torch.int32),
        tile_experts.to(torch.int32),
        tile_starts.to(torch.int32),
        tile_counts.to(torch.int32),
    )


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
    act_buf: torch.Tensor | None = None,
    yr_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute routed W4A16 NVFP4 MoE for `x` `[rows, K]`, interleaved `w13` `[E, 2*I, K//2]`, `w2` `[E, K, I//2]`."""
    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    two_inter = w13_packed.shape[1]
    inter = two_inter // 2
    pairs = rows * top_k

    if can_use_triton(x):
        flat_ids = topk_ids.reshape(-1)
        act = act_buf[:pairs] if act_buf is not None else torch.empty((pairs, inter), dtype=torch.float32, device=x.device)
        yr = yr_buf[:pairs] if yr_buf is not None else torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        # Use Tensor-Core grouped kernel on large prefills (dynamic, outside CUDA graph)
        if pairs >= 256 and act_buf is None and inter % 32 == 0 and hidden % 64 == 0:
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
                w13_global,
                act,
                top_k,
                two_inter,
                hidden,
                True,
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
                16,
                64,
                64,
            )
        else:
            _nvfp4_moe_decode_kernel[(two_inter // 8, pairs)](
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
                8,
            )
            _nvfp4_moe_decode_kernel[(hidden // 8, pairs)](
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
                8,
            )
        weighted = yr.view(rows, top_k, hidden) * topk_weights.float().unsqueeze(-1)
        return weighted.sum(dim=1).to(x.dtype)

    # Pure-PyTorch CPU / fallback reference
    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    xf = x.float()
    unique_e = torch.unique(topk_ids).tolist()
    for e in unique_e:
        mask = topk_ids == int(e)
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        w13 = dequantize_nvfp4_reference(
            w13_packed[e],
            w13_scale[e],
            w13_global[e],
            interleaved_gate_up=True,
            out_dtype=torch.float32,
        )
        w2 = dequantize_nvfp4_reference(
            w2_packed[e],
            w2_scale[e],
            w2_global[e],
            interleaved_gate_up=False,
            out_dtype=torch.float32,
        )
        proj = xf[tok_idx] @ w13.T  # [M, 2*inter], interleaved [gate, up]
        gate = proj[:, 0::2]
        up = proj[:, 1::2]
        act = F.silu(gate) * up
        y = act @ w2.T  # [M, hidden]
        w_tok = topk_weights[tok_idx, k_idx].float().unsqueeze(-1)
        out.index_add_(0, tok_idx, y * w_tok)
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
    act_buf: torch.Tensor | None = None,
    yr_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute routed block-128 FP8 MoE (`fishaudio/drama-3`), interleaved `w13` `[E, 2*I, K]`."""
    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    two_inter = w13_weight.shape[1]
    inter = two_inter // 2
    pairs = rows * top_k

    if can_use_triton(x):
        flat_ids = topk_ids.reshape(-1)
        act = act_buf[:pairs] if act_buf is not None else torch.empty((pairs, inter), dtype=torch.float32, device=x.device)
        yr = yr_buf[:pairs] if yr_buf is not None else torch.empty((pairs, hidden), dtype=torch.float32, device=x.device)
        _fp8_moe_decode_kernel[(two_inter // 8, pairs)](
            x,
            flat_ids,
            w13_weight,
            w13_scale_inv,
            act,
            top_k,
            two_inter,
            hidden,
            hidden // 128,
            True,
            8,
        )
        _fp8_moe_decode_kernel[(hidden // 8, pairs)](
            act,
            flat_ids,
            w2_weight,
            w2_scale_inv,
            yr,
            top_k,
            hidden,
            inter,
            inter // 128,
            False,
            8,
        )
        weighted = yr.view(rows, top_k, hidden) * topk_weights.float().unsqueeze(-1)
        return weighted.sum(dim=1).to(x.dtype)

    out = torch.zeros((rows, hidden), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(topk_ids).tolist():
        mask = topk_ids == int(e)
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        # De-interleave w13 back to [gate; up] to apply block-128 scale_inv cleanly, then slice
        raw_inter = w13_weight[e].view(inter, 2, hidden)
        cat_w13 = torch.cat((raw_inter[:, 0, :], raw_inter[:, 1, :]), dim=0)
        deq_w13 = dequantize_block_fp8_reference(cat_w13, w13_scale_inv[e])
        deq_w2 = dequantize_block_fp8_reference(w2_weight[e], w2_scale_inv[e])
        proj = xf[tok_idx] @ deq_w13.T
        gate, up = proj[:, :inter], proj[:, inter:]
        y = (F.silu(gate) * up) @ deq_w2.T
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


def gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    b_in: torch.Tensor,
    a_in: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    slot_ids: torch.Tensor,
    conv_weight: torch.Tensor,
    g_decay: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    num_key_heads: int,
    num_value_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    mixed_buf: torch.Tensor | None = None,
    raw_out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-step GatedDeltaNet update for `B` decode rows (`State [max_slots, HV, D_v, D_k]`)."""
    bsz, conv_dim = qkv.shape
    val_dim = num_value_heads * head_dim
    key_dim = num_key_heads * head_dim

    if can_use_triton(qkv):
        mixed = (
            mixed_buf[:bsz]
            if mixed_buf is not None
            else torch.empty((bsz, conv_dim), dtype=qkv.dtype, device=qkv.device)
        )
        raw_out = (
            raw_out_buf[:bsz]
            if raw_out_buf is not None
            else torch.empty((bsz, num_value_heads, head_dim), dtype=torch.float32, device=qkv.device)
        )
        block_c = 256
        _gdn_conv_step_kernel[((conv_dim + block_c - 1) // block_c, bsz)](
            qkv,
            conv_state,
            conv_weight,
            slot_ids,
            mixed,
            qkv.stride(0),
            conv_dim,
            block_c,
        )
        _gdn_recurrent_step_kernel[(head_dim // 8, num_value_heads, bsz)](
            mixed,
            a_in,
            b_in,
            g_decay,
            dt_bias,
            recurrent_state,
            slot_ids,
            raw_out,
            a_in.stride(0),
            b_in.stride(0),
            num_key_heads,
            num_value_heads,
            head_dim,
            8,
        )
        normed = rms_norm_gated(raw_out, z.reshape(bsz, num_value_heads, head_dim), norm_weight, eps=eps, out_dtype=qkv.dtype)
        return normed.reshape(bsz, val_dim)

    # Pure-PyTorch reference fallback
    slots = slot_ids.long()
    prev = conv_state.index_select(0, slots)  # [B, conv_dim, 3]
    window = torch.cat((prev, qkv.unsqueeze(-1)), dim=-1)  # [B, conv_dim, 4]
    conv_state.index_copy_(0, slots, window[:, :, 1:].to(conv_state.dtype))
    mixed_f = F.silu((window.float() * conv_weight.float().view(1, conv_dim, 4)).sum(dim=-1))

    q, k, v = mixed_f.split((key_dim, key_dim, val_dim), dim=-1)
    q = F.normalize(q.view(bsz, num_key_heads, head_dim), dim=-1, eps=1e-12) * (head_dim ** -0.5)
    k = F.normalize(k.view(bsz, num_key_heads, head_dim), dim=-1, eps=1e-12)
    v = v.view(bsz, num_value_heads, head_dim)
    if num_value_heads != num_key_heads:
        rep = num_value_heads // num_key_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    g = g_decay.float().unsqueeze(0) * F.softplus(a_in.float() + dt_bias.float().unsqueeze(0))
    alpha = g.exp()  # [B, HV]
    beta = torch.sigmoid(b_in.float())  # [B, HV]

    s = recurrent_state.index_select(0, slots).float()  # [B, HV, D_v, D_k]
    s = s * alpha[:, :, None, None]
    v_prime = (s * k.unsqueeze(2)).sum(dim=-1)  # [B, HV, D_v]
    upd = (v - v_prime) * beta.unsqueeze(-1)
    s = s + upd.unsqueeze(-1) * k.unsqueeze(2)
    recurrent_state.index_copy_(0, slots, s.to(recurrent_state.dtype))

    out_v = (s * q.unsqueeze(2)).sum(dim=-1)  # [B, HV, D_v]
    normed = rms_norm_gated(out_v, z.view(bsz, num_value_heads, head_dim), norm_weight, eps=eps)
    return normed.reshape(bsz, val_dim).to(qkv.dtype)


def gdn_prefill_slot(
    qkv: torch.Tensor,
    z: torch.Tensor,
    b_in: torch.Tensor,
    a_in: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    slot_idx: int,
    conv_weight: torch.Tensor,
    g_decay: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    num_key_heads: int,
    num_value_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Prefill `T` tokens into `slot_idx`, continuing from `conv_state[slot_idx]` & `recurrent_state[slot_idx]`."""
    seq_len, conv_dim = qkv.shape
    val_dim = num_value_heads * head_dim
    key_dim = num_key_heads * head_dim

    prev_conv = conv_state[slot_idx]  # [conv_dim, 3]
    cat_qkv = torch.cat((prev_conv, qkv.T), dim=-1)  # [conv_dim, 3 + T]
    conv_state[slot_idx].copy_(cat_qkv[:, -3:])
    conv_out = F.conv1d(
        cat_qkv.unsqueeze(0).float(),
        conv_weight.float().view(conv_dim, 1, 4),
        groups=conv_dim,
    )[0]  # [conv_dim, T]
    mixed = F.silu(conv_out.T).contiguous()  # [T, conv_dim]

    g = g_decay.float().unsqueeze(0) * F.softplus(a_in.float() + dt_bias.float().unsqueeze(0))
    alpha = g.exp().contiguous()  # [T, HV]
    beta = torch.sigmoid(b_in.float()).contiguous()  # [T, HV]

    if can_use_triton(qkv):
        slot_tensor = torch.tensor([slot_idx], dtype=torch.int32, device=qkv.device)
        raw_out = torch.empty((seq_len, num_value_heads, head_dim), dtype=torch.float32, device=qkv.device)
        _gdn_prefill_kernel[(head_dim // 8, num_value_heads)](
            mixed,
            alpha,
            beta,
            recurrent_state,
            slot_tensor,
            raw_out,
            seq_len,
            num_key_heads,
            num_value_heads,
            head_dim,
            8,
        )
        normed = rms_norm_gated(raw_out, z.reshape(seq_len, num_value_heads, head_dim), norm_weight, eps=eps, out_dtype=qkv.dtype)
        return normed.reshape(seq_len, val_dim)

    # Pure-PyTorch chunk/step fallback
    q, k, v = mixed.split((key_dim, key_dim, val_dim), dim=-1)
    q = F.normalize(q.view(seq_len, num_key_heads, head_dim), dim=-1, eps=1e-12) * (head_dim ** -0.5)
    k = F.normalize(k.view(seq_len, num_key_heads, head_dim), dim=-1, eps=1e-12)
    v = v.view(seq_len, num_value_heads, head_dim)
    if num_value_heads != num_key_heads:
        rep = num_value_heads // num_key_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    s = recurrent_state[slot_idx].float().clone()  # [HV, D_v, D_k]
    outs = []
    for t in range(seq_len):
        s = s * alpha[t, :, None, None]
        vp = (s * k[t].unsqueeze(1)).sum(dim=-1)
        upd = (v[t] - vp) * beta[t].unsqueeze(-1)
        s = s + upd.unsqueeze(-1) * k[t].unsqueeze(1)
        outs.append((s * q[t].unsqueeze(1)).sum(dim=-1))
    recurrent_state[slot_idx].copy_(s.to(recurrent_state.dtype))
    raw_out = torch.stack(outs, dim=0)
    normed = rms_norm_gated(raw_out, z.view(seq_len, num_value_heads, head_dim), norm_weight, eps=eps)
    return normed.reshape(seq_len, val_dim).to(qkv.dtype)


def slot_kv_write_decode(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_ids: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Write `k, v` `[B, HKV, D]` into `k_cache, v_cache` `[max_slots, HKV, max_seq, D]` on GPU.

    Idle padded rows carry `positions < 0` and are redirected harmlessly to a scratch position
    only on their own scratch slot, or skipped via `where`.
    """
    safe_pos = positions.clamp(min=0, max=k_cache.shape[2] - 1).long()
    slots = slot_ids.long()
    valid = (positions >= 0).view(-1, 1, 1)
    cur_k = k_cache[slots, :, safe_pos, :]
    cur_v = v_cache[slots, :, safe_pos, :]
    k_cache[slots, :, safe_pos, :] = torch.where(valid, k, cur_k)
    v_cache[slots, :, safe_pos, :] = torch.where(valid, v, cur_v)


def slot_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal GQA decode (`q [B, HQ, D]`, `k_cache/v_cache [max_slots, HKV, max_seq, D]`)."""
    bsz, hq, head_dim = q.shape
    hkv = k_cache.shape[1]
    scale = 1.0 / math.sqrt(head_dim)
    res = out[:bsz] if out is not None else torch.empty_like(q)

    if can_use_triton(q) and head_dim in (64, 128, 256):
        q_c = q.contiguous()
        _slot_gqa_decode_kernel[(hq, bsz)](
            q_c,
            k_cache,
            v_cache,
            slot_ids,
            positions,
            res,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            scale,
            hq,
            hkv,
            head_dim,
            32,
        )
        return res

    # Pure-PyTorch CPU / fallback reference
    rep = hq // hkv
    for b in range(bsz):
        pos = int(positions[b].item())
        if pos < 0:
            res[b].zero_()
            continue
        slot = int(slot_ids[b].item())
        kb = k_cache[slot, :, : pos + 1, :].repeat_interleave(rep, dim=0).float()  # [HQ, L, D]
        vb = v_cache[slot, :, : pos + 1, :].repeat_interleave(rep, dim=0).float()
        qb = q[b].float().unsqueeze(1)  # [HQ, 1, D]
        scores = torch.matmul(qb, kb.transpose(-1, -2)) * scale
        probs = torch.softmax(scores, dim=-1)
        res[b].copy_(torch.matmul(probs, vb).squeeze(1).to(q.dtype))
    return res


# ---------------------------------------------------------------------------
# GPU-Resident Top-K / Top-P & Semantic RAS Sampling (CUDA-Graph Safe)
# ---------------------------------------------------------------------------


_RANK_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_RAS_CONST_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _cached_ranks(device: torch.device, vocab: int) -> torch.Tensor:
    key = (device, vocab)
    hit = _RANK_CACHE.get(key)
    if hit is None:
        hit = torch.arange(vocab, device=device, dtype=torch.int64).unsqueeze(0)
        _RANK_CACHE[key] = hit
    return hit


def _cached_ras_consts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hit = _RAS_CONST_CACHE.get(device)
    if hit is None:
        hit = (
            torch.tensor([RAS_TEMPERATURE], dtype=torch.float32, device=device),
            torch.tensor([RAS_TOP_K], dtype=torch.int64, device=device),
            torch.tensor([RAS_TOP_P], dtype=torch.float32, device=device),
            torch.zeros((1, 1), dtype=torch.int64, device=device),
        )
        _RAS_CONST_CACHE[device] = hit
    return hit


def sample_top_k_top_p_gpu(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    keep_top_p_crossing_token: bool = False,
    generator: torch.Generator | None = None,
    exp_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token ID per row in FP32 without host synchronization.

    Matches Fish Audio Drama 3's exact rule:
    - Semantic draws retain the token crossing `top_p` (`keep_top_p_crossing_token=True`).
    - Acoustic codebook heads exclude the token crossing `top_p` (`keep_top_p_crossing_token=False`).
    - Rank 0 is always retained; `top_k <= 0` means uncapped.
    """
    bsz, vocab = logits.shape
    temp_f = temperature.float()
    temp = temp_f.clamp(min=MIN_TEMPERATURE).unsqueeze(-1)
    scaled = logits.float() / temp
    sorted_logits, sorted_ids = torch.sort(scaled, dim=-1, descending=True)
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    dropped = cum_probs > top_p.float().unsqueeze(-1)
    if keep_top_p_crossing_token:
        dropped[:, 1:] = dropped[:, :-1].clone()
    eff_k = torch.where(top_k > 0, top_k, vocab)
    ranks = _cached_ranks(logits.device, vocab)
    dropped = dropped | (ranks >= eff_k.unsqueeze(-1))
    dropped[:, 0] = False
    probs = torch.softmax(sorted_logits.masked_fill(dropped, float("-inf")), dim=-1)
    noise = exp_noise if exp_noise is not None else torch.empty_like(probs).exponential_(1.0, generator=generator)
    greedy = temp_f <= MIN_TEMPERATURE
    _, _, _, zero_idx = _cached_ras_consts(logits.device)
    choice = torch.where(
        greedy.unsqueeze(-1),
        zero_idx.expand(bsz, 1),
        torch.argmax(probs / noise, dim=-1, keepdim=True),
    )
    return torch.gather(sorted_ids, -1, choice).squeeze(-1)


def sample_semantic_ras_gpu(
    audio_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    ras_window: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    semantic_start_id: int,
    codebook_size: int = 4096,
    generator: torch.Generator | None = None,
    first_noise: torch.Tensor | None = None,
    ras_noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(main_tokens [B], code_0 [B], is_semantic [B])` with Drama 3's 16-frame RAS window."""
    ras_temp, ras_topk, ras_topp, _ = _cached_ras_consts(audio_logits.device)
    first_idx = sample_top_k_top_p_gpu(
        audio_logits,
        temperature,
        top_k,
        top_p,
        keep_top_p_crossing_token=True,
        generator=generator,
        exp_noise=first_noise,
    )
    first_tokens = candidate_ids[first_idx]
    ras_idx = sample_top_k_top_p_gpu(
        audio_logits,
        ras_temp,
        ras_topk,
        ras_topp,
        keep_top_p_crossing_token=True,
        generator=generator,
        exp_noise=ras_noise,
    )
    ras_tokens = candidate_ids[ras_idx]
    is_first_sem = (first_tokens >= semantic_start_id) & (first_tokens < semantic_start_id + codebook_size)
    is_repeat = (ras_window == first_tokens.unsqueeze(-1)).any(dim=-1)
    main_tokens = torch.where(is_repeat & is_first_sem, ras_tokens, first_tokens)
    is_sem = (main_tokens >= semantic_start_id) & (main_tokens < semantic_start_id + codebook_size)
    code_0 = (main_tokens - semantic_start_id).clamp(0, codebook_size - 1)
    return main_tokens, code_0, is_sem
