"""RMSNorm, SwiGLU, and NeoX / Interleaved / 3D-mRoPE Triton & PyTorch kernels (`h3_app.serve.kernels.norm_rope`)."""

from __future__ import annotations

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


def can_use_triton(tensor: torch.Tensor) -> bool:
    return bool(HAS_TRITON and tensor.is_cuda)


def qwen3_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNorm (`weight * rms_norm(x)`), accumulated in FP32."""
    dim = x.shape[-1]
    if can_use_triton(x) and x.ndim in (2, 3) and x.stride(-1) == 1 and dim <= 4096:
        orig_shape = x.shape
        if x.ndim == 2:
            bsz, heads = orig_shape[0], 1
            sx_b, sx_h = x.stride(0), dim
        else:
            bsz, heads = orig_shape[0], orig_shape[1]
            sx_b, sx_h = x.stride(0), x.stride(1)
        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)
        if bsz > 0 and heads > 0:
            block_d = triton.next_power_of_2(dim)
            _qwen3_rms_norm_kernel[(heads, bsz)](x, weight, out, sx_b, sx_h, eps, dim, block_d)
        return out
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-centered Gemma/Qwen3.5 RMSNorm (`(1.0 + weight) * rms_norm(x)`), accumulated in FP32."""
    dim = x.shape[-1]
    if can_use_triton(x) and x.ndim in (2, 3) and x.stride(-1) == 1 and dim <= 4096:
        orig_shape = x.shape
        if x.ndim == 2:
            bsz, heads = orig_shape[0], 1
            sx_b, sx_h = x.stride(0), dim
        else:
            bsz, heads = orig_shape[0], orig_shape[1]
            sx_b, sx_h = x.stride(0), x.stride(1)
        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)
        if bsz > 0 and heads > 0:
            block_d = triton.next_power_of_2(dim)
            _gemma_rms_norm_kernel[(heads, bsz)](x, weight, out, sx_b, sx_h, eps, dim, block_d)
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
    """Standard RMSNorm multiplied by `silu(gate)` for GatedDeltaNet."""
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
            _rms_norm_gated_kernel[(heads, bsz)](x, gate, weight, out, sx_b, sx_h, sg_b, sg_h, eps, dim, block_d)
        return out
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (normed * weight.float()) * F.silu(gate.float())
    return out.to(target_dt)


def fused_silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute `F.silu(gate) * up` from concatenated `[..., 2 * inter]` projection."""
    half = gate_up.shape[-1] // 2
    if can_use_triton(gate_up) and gate_up.is_contiguous() and half <= 16384:
        rows = gate_up.numel() // (2 * half)
        out = torch.empty((*gate_up.shape[:-1], half), dtype=gate_up.dtype, device=gate_up.device)
        if rows > 0:
            block = min(1024, triton.next_power_of_2(half))
            _silu_mul_kernel[(triton.cdiv(half, block), rows)](gate_up, out, half, block)
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def build_rope_cache(
    max_positions: int,
    rotary_dim: int,
    theta: float,
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(cos, sin)` each `[max_positions, rotary_dim // 2]`."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32)[:half] / float(rotary_dim))
    )
    angles = torch.outer(torch.arange(max_positions, device=device, dtype=torch.float32), inv_freq)
    return angles.cos().to(dtype).contiguous(), angles.sin().to(dtype).contiguous()


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    *,
    interleaved: bool,
) -> torch.Tensor:
    """Apply partial or full RoPE to `x [rows, heads, head_dim]` at `positions [rows]` (idle `pos < 0` safe)."""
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
                positions.stride(0),
                cos.shape[0],
                head_dim,
                rotary_dim,
                half,
                tail_block,
                interleaved,
            )
        return out
    safe_pos = positions.clamp(min=0, max=cos.shape[0] - 1).to(torch.long)
    c = cos.index_select(0, safe_pos).float()
    s = sin.index_select(0, safe_pos).float()
    valid = (positions >= 0).unsqueeze(-1)
    c = torch.where(valid, c, torch.ones_like(c)).unsqueeze(1)
    s = torch.where(valid, s, torch.zeros_like(s)).unsqueeze(1)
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


def apply_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply full-head NeoX half-split RoPE jointly to `q [N, Hq, D]` and `k [N, Hk, D]`."""
    n_tok, q_heads, head_dim = q.shape
    k_heads = k.shape[1]
    half = head_dim // 2
    if can_use_triton(q) and head_dim <= 256 and (head_dim % 2 == 0):
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        if n_tok > 0:
            block_half = triton.next_power_of_2(half)
            _neox_rope_qk_kernel[(q_heads + k_heads, n_tok)](
                q_c,
                k_c,
                cos_table,
                sin_table,
                positions,
                q_out,
                k_out,
                positions.stride(0),
                cos_table.shape[0],
                q_heads,
                k_heads,
                head_dim,
                half,
                block_half,
            )
        return q_out, k_out
    return (
        apply_partial_rope(q, cos_table, sin_table, positions, head_dim, interleaved=False),
        apply_partial_rope(k, cos_table, sin_table, positions, head_dim, interleaved=False),
    )


def apply_mrope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    positions_3d: torch.Tensor,
    mrope_section: tuple[int, int, int],
    *,
    interleaved_mrope: bool = False,
    rotary_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Qwen 3D multimodal RoPE (`positions_3d [3, N]` or `[N]`) to `q [N, Hq, D]` and `k [N, Hk, D]`.

    When ``rotary_dim`` is provided and ``rotary_dim < head_dim`` (e.g. MiniCPM-o 5.5
    Qwen3.5-MoE partial Canvas M-RoPE with ``rotary_dim=64``, ``head_dim=256``,
    ``mrope_section=(11, 11, 10)``, ``interleaved_mrope=True``), only the leading
    ``rotary_dim`` channels are rotated while ``[..., rotary_dim:]`` pass through unchanged.
    """
    n_tok, _hq, head_dim = q.shape
    rot_dim = head_dim if rotary_dim is None else int(rotary_dim)
    if positions_3d.ndim == 1:
        if rot_dim == head_dim:
            return apply_neox_rope(q, k, cos_table, sin_table, positions_3d)
        return (
            apply_partial_rope(q, cos_table, sin_table, positions_3d, rot_dim, interleaved=False),
            apply_partial_rope(k, cos_table, sin_table, positions_3d, rot_dim, interleaved=False),
        )
    assert positions_3d.shape[0] == 3
    half = rot_dim // 2
    safe = positions_3d.clamp(min=0, max=cos_table.shape[0] - 1).to(torch.long)  # [3, N]
    valid = (positions_3d[0] >= 0).unsqueeze(-1)  # [N, 1]
    c3 = cos_table.index_select(0, safe.reshape(-1)).view(3, n_tok, half).float()
    s3 = sin_table.index_select(0, safe.reshape(-1)).view(3, n_tok, half).float()
    if interleaved_mrope:
        c = c3[0].clone()
        s = s3[0].clone()
        h_lim = mrope_section[1] * 3
        w_lim = mrope_section[2] * 3
        if h_lim > 1:
            c[:, 1:h_lim:3] = c3[1, :, 1:h_lim:3]
            s[:, 1:h_lim:3] = s3[1, :, 1:h_lim:3]
        if w_lim > 2:
            c[:, 2:w_lim:3] = c3[2, :, 2:w_lim:3]
            s[:, 2:w_lim:3] = s3[2, :, 2:w_lim:3]
    else:
        s0, s1, s2 = mrope_section
        c = torch.cat((c3[0, :, :s0], c3[1, :, s0 : s0 + s1], c3[2, :, s0 + s1 : s0 + s1 + s2]), dim=-1)
        s = torch.cat((s3[0, :, :s0], s3[1, :, s0 : s0 + s1], s3[2, :, s0 + s1 : s0 + s1 + s2]), dim=-1)
    c = torch.where(valid, c, torch.ones_like(c)).unsqueeze(1)
    s = torch.where(valid, s, torch.zeros_like(s)).unsqueeze(1)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        rot = x[..., :rot_dim].float()
        x1, x2 = rot[..., :half], rot[..., half:]
        rotated = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)
        if rot_dim < head_dim:
            return torch.cat((rotated, x[..., rot_dim:]), dim=-1)
        return rotated

    return _rot(q), _rot(k)


if HAS_TRITON:

    @triton.jit
    def _qwen3_rms_norm_kernel(X, Weight, Out, sx_b, sx_h, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + b * sx_b + h * sx_h + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / float(D) + eps)
        tl.store(Out + (b * num_h + h) * D + cols, (x * inv_rms * w).to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _gemma_rms_norm_kernel(X, Weight, Out, sx_b, sx_h, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + b * sx_b + h * sx_h + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / float(D) + eps)
        tl.store(Out + (b * num_h + h) * D + cols, (x * inv_rms * (1.0 + w)).to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_gated_kernel(
        X, Gate, Weight, Out, sx_b, sx_h, sg_b, sg_h, eps, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + b * sx_b + h * sx_h + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(Gate + b * sg_b + h * sg_h + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / float(D) + eps)
        y = (x * inv_rms * w) * (g * tl.sigmoid(g))
        tl.store(Out + (b * num_h + h) * D + cols, y.to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_kernel(gate_up_ptr, out_ptr, half, BLOCK: tl.constexpr):
        col_blk = tl.program_id(0)
        row_idx = tl.program_id(1)
        offs = col_blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < half
        in_base = row_idx * (2 * half)
        gate = tl.load(gate_up_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + in_base + half + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row_idx * half + offs, (gate * tl.sigmoid(gate)) * up, mask=mask)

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
        pos_stride,
        cos_max,
        D: tl.constexpr,
        ROT_DIM: tl.constexpr,
        HALF: tl.constexpr,
        TAIL_BLOCK: tl.constexpr,
        INTERLEAVED: tl.constexpr,
    ):
        b = tl.program_id(1)
        h = tl.program_id(0)
        num_h = tl.num_programs(0)
        pos = tl.load(Positions + b * pos_stride).to(tl.int64)
        valid = (pos >= 0) & (pos < cos_max)
        safe_pos = tl.minimum(tl.maximum(pos, 0), cos_max - 1)
        x_base = X + b * sx_b + h * sx_h
        out_base = Out + (b * num_h + h) * D
        k = tl.arange(0, HALF)
        c = tl.where(valid, tl.load(Cos + safe_pos * cos_row_stride + k, mask=valid, other=1.0).to(tl.float32), 1.0)
        s = tl.where(valid, tl.load(Sin + safe_pos * cos_row_stride + k, mask=valid, other=0.0).to(tl.float32), 0.0)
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

    @triton.jit
    def _neox_rope_qk_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        pos_ptr,
        q_out_ptr,
        k_out_ptr,
        pos_stride,
        cos_max,
        q_heads,
        k_heads,
        head_dim: tl.constexpr,
        half: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        h_idx = tl.program_id(0)
        tok_idx = tl.program_id(1)
        pos = tl.load(pos_ptr + tok_idx * pos_stride).to(tl.int64)
        valid = (pos >= 0) & (pos < cos_max)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < half
        safe_pos = tl.minimum(tl.maximum(pos, 0), cos_max - 1)
        cos = tl.where(valid, tl.load(cos_ptr + safe_pos * half + offs, mask=mask & valid, other=1.0).to(tl.float32), 1.0)
        sin = tl.where(valid, tl.load(sin_ptr + safe_pos * half + offs, mask=mask & valid, other=0.0).to(tl.float32), 0.0)
        if h_idx < q_heads:
            base = (tok_idx * q_heads + h_idx) * head_dim
            x1 = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + base + half + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(q_out_ptr + base + offs, x1 * cos - x2 * sin, mask=mask)
            tl.store(q_out_ptr + base + half + offs, x2 * cos + x1 * sin, mask=mask)
        else:
            kh = h_idx - q_heads
            if kh < k_heads:
                base = (tok_idx * k_heads + kh) * head_dim
                x1 = tl.load(k_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(k_ptr + base + half + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(k_out_ptr + base + offs, x1 * cos - x2 * sin, mask=mask)
                tl.store(k_out_ptr + base + half + offs, x2 * cos + x1 * sin, mask=mask)
