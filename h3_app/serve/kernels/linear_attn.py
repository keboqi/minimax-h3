"""Fused GatedDeltaNet linear-attention decode & prefill kernels (`h3_app.serve.kernels.linear_attn`)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .norm_rope import HAS_TRITON, can_use_triton, rms_norm_gated, tl, triton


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
    qk_eps: float = 1e-12,
    mixed_buf: torch.Tensor | None = None,
    raw_out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-step GatedDeltaNet update for `B` decode rows (`State [max_slots, HV, D_v, D_k]`)."""
    bsz, conv_dim = qkv.shape
    val_dim = num_value_heads * head_dim
    key_dim = num_key_heads * head_dim

    if can_use_triton(qkv) and head_dim % 8 == 0:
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
            qk_eps,
            8,
        )
        normed = rms_norm_gated(
            raw_out, z.reshape(bsz, num_value_heads, head_dim), norm_weight, eps=eps, out_dtype=qkv.dtype
        )
        return normed.reshape(bsz, val_dim)

    # Pure-PyTorch CPU / fallback reference
    slots = slot_ids.long()
    prev = conv_state.index_select(0, slots)
    window = torch.cat((prev, qkv.unsqueeze(-1)), dim=-1)
    conv_state.index_copy_(0, slots, window[:, :, 1:].to(conv_state.dtype))
    mixed_f = F.silu((window.float() * conv_weight.float().view(1, conv_dim, 4)).sum(dim=-1))

    q, k, v = mixed_f.split((key_dim, key_dim, val_dim), dim=-1)
    qv = q.view(bsz, num_key_heads, head_dim)
    kv = k.view(bsz, num_key_heads, head_dim)
    q = (qv * torch.rsqrt(qv.pow(2).sum(dim=-1, keepdim=True) + qk_eps)) * (head_dim ** -0.5)
    k = kv * torch.rsqrt(kv.pow(2).sum(dim=-1, keepdim=True) + qk_eps)
    v = v.view(bsz, num_value_heads, head_dim)
    if num_value_heads != num_key_heads:
        rep = num_value_heads // num_key_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    g = g_decay.float().unsqueeze(0) * F.softplus(a_in.float() + dt_bias.float().unsqueeze(0))
    alpha = g.exp()
    beta = torch.sigmoid(b_in.float())

    s = recurrent_state.index_select(0, slots).float()
    s = s * alpha[:, :, None, None]
    v_prime = (s * k.unsqueeze(2)).sum(dim=-1)
    upd = (v - v_prime) * beta.unsqueeze(-1)
    s = s + upd.unsqueeze(-1) * k.unsqueeze(2)
    recurrent_state.index_copy_(0, slots, s.to(recurrent_state.dtype))

    out_v = (s * q.unsqueeze(2)).sum(dim=-1)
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
    qk_eps: float = 1e-12,
) -> torch.Tensor:
    """Prefill `T` tokens into `slot_idx`, continuing from `conv_state[slot_idx]` & `recurrent_state[slot_idx]`."""
    seq_len, conv_dim = qkv.shape
    val_dim = num_value_heads * head_dim
    key_dim = num_key_heads * head_dim
    if seq_len == 0:
        return torch.empty((0, val_dim), dtype=qkv.dtype, device=qkv.device)

    prev_conv = conv_state[slot_idx]
    cat_qkv = torch.cat((prev_conv, qkv.T), dim=-1)
    conv_state[slot_idx].copy_(cat_qkv[:, -3:])
    conv_out = F.conv1d(
        cat_qkv.unsqueeze(0).float(),
        conv_weight.float().view(conv_dim, 1, 4),
        groups=conv_dim,
    )[0]
    mixed = F.silu(conv_out.T).contiguous()

    g = g_decay.float().unsqueeze(0) * F.softplus(a_in.float() + dt_bias.float().unsqueeze(0))
    alpha = g.exp().contiguous()
    beta = torch.sigmoid(b_in.float()).contiguous()

    if can_use_triton(qkv) and head_dim % 8 == 0:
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
            qk_eps,
            8,
        )
        normed = rms_norm_gated(
            raw_out, z.reshape(seq_len, num_value_heads, head_dim), norm_weight, eps=eps, out_dtype=qkv.dtype
        )
        return normed.reshape(seq_len, val_dim)

    q, k, v = mixed.split((key_dim, key_dim, val_dim), dim=-1)
    qv = q.view(seq_len, num_key_heads, head_dim)
    kv = k.view(seq_len, num_key_heads, head_dim)
    q = (qv * torch.rsqrt(qv.pow(2).sum(dim=-1, keepdim=True) + qk_eps)) * (head_dim ** -0.5)
    k = kv * torch.rsqrt(kv.pow(2).sum(dim=-1, keepdim=True) + qk_eps)
    v = v.view(seq_len, num_value_heads, head_dim)
    if num_value_heads != num_key_heads:
        rep = num_value_heads // num_key_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

    s = recurrent_state[slot_idx].float().clone()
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


if HAS_TRITON:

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
        tl.store(OutMixed + b * CONV_DIM + c, (y * tl.sigmoid(y)).to(OutMixed.dtype.element_ty), mask=mask)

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
        QK_EPS: tl.constexpr,
        ROWS_V: tl.constexpr,
    ):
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
        q = q_raw * (tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + QK_EPS) * (1.0 / tl.sqrt(float(D))))
        k = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + QK_EPS)
        v = tl.load(row_base + 2 * key_dim + vh * D + vi).to(tl.float32)

        a_val = tl.load(A + b * a_row_stride + vh).to(tl.float32) + tl.load(DtBias + vh).to(tl.float32)
        sp = tl.where(a_val > 20.0, a_val, tl.log(1.0 + tl.exp(a_val)))
        alpha = tl.exp(tl.load(GDecay + vh).to(tl.float32) * sp)
        beta = tl.sigmoid(tl.load(B_in + b * b_row_stride + vh).to(tl.float32))

        s_ptr = State + ((slot * HV + vh) * D + vi[:, None]) * D + dk[None, :]
        s = tl.load(s_ptr).to(tl.float32) * alpha
        upd = (v - tl.sum(s * k[None, :], axis=1)) * beta
        s = s + upd[:, None] * k[None, :]
        tl.store(s_ptr, s)
        tl.store(Out + (b * HV + vh) * D + vi, tl.sum(s * q[None, :], axis=1))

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
        QK_EPS: tl.constexpr,
        ROWS_V: tl.constexpr,
    ):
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
            q = q_raw * (tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + QK_EPS) * scale_q)
            k = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + QK_EPS)
            v = tl.load(row_base + 2 * key_dim + vh * D + vi).to(tl.float32)
            alpha = tl.load(Alpha + t * HV + vh).to(tl.float32)
            beta = tl.load(Beta + t * HV + vh).to(tl.float32)
            s = s * alpha
            upd = (v - tl.sum(s * k[None, :], axis=1)) * beta
            s = s + upd[:, None] * k[None, :]
            tl.store(Out + (t * HV + vh) * D + vi, tl.sum(s * q[None, :], axis=1))

        tl.store(s_ptr, s)
