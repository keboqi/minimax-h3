"""Fused Mamba-2 Structured State Space Duality (SSD) prefill & decode kernels (`h3_app.serve.kernels.mamba2`).

Supports Nemotron-H (`NemotronHForCausalLM`, e.g. Nemotron 3.5 Transcribe 30B-A4B NVFP4):
- Causal depthwise conv1d + SiLU on `[x, B, C]` with per-slot rolling `conv_state [max_slots, conv_dim, d_conv]`.
- Exact chunked SSD prefill (`chunk_size=128`) populating final `conv_state` and FP32 `ssm_state [max_slots, H, P, N]`.
- Triton-fused single-step Mamba-2 decode kernel on CUDA with exact PyTorch fallback on CPU.
- Group-wise `RMSNormGated` (`y * silu(z)` normalized per group of `d_inner // n_groups`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .norm_rope import HAS_TRITON, can_use_triton, tl, triton


def rms_norm_gated_grouped(
    y: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    n_groups: int = 8,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Mamba-2 grouped RMSNormGated: `RMSNorm_group(y * silu(z)) * weight`.

    `y`, `z`: `[..., d_inner]`; `weight`: `[d_inner]`.
    """
    orig_shape = y.shape
    d_inner = orig_shape[-1]
    gated = y.float() * F.silu(z.float())
    if n_groups > 1 and d_inner % n_groups == 0:
        g_dim = d_inner // n_groups
        g = gated.view(*orig_shape[:-1], n_groups, g_dim)
        rms = torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (g * rms).reshape(orig_shape)
    else:
        rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = gated * rms
    return (normed * weight.float()).to(y.dtype)


def mamba2_ssd_prefill(
    xbc_raw: torch.Tensor,
    z: torch.Tensor,
    dt_raw: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    slot: int,
    *,
    n_heads: int,
    head_dim: int,
    state_size: int,
    n_groups: int,
    chunk_size: int = 128,
    time_step_min: float = 0.0,
    time_step_max: float = float("inf"),
    eps: float = 1e-5,
) -> torch.Tensor:
    """Chunked Mamba-2 SSD prefill for a single sequence `S` into `slot`.

    Inputs:
      - `xbc_raw`: `[S, d_inner + 2 * n_groups * state_size]`
      - `z`: `[S, d_inner]`
      - `dt_raw`: `[S, n_heads]`
      - `conv_weight`: `[conv_dim, 1, d_conv]`
      - `conv_state`: `[max_slots, conv_dim, d_conv]` (updated in-place with last `d_conv` raw inputs)
      - `ssm_state`: `[max_slots, n_heads, head_dim, state_size]` FP32 (updated in-place)
    Returns:
      - `out`: `[S, d_inner]` in `xbc_raw.dtype`
    """
    seq_len, conv_dim = xbc_raw.shape
    d_inner = n_heads * head_dim
    d_conv = int(conv_weight.shape[-1])
    out_dtype = xbc_raw.dtype

    # 1. Causal depthwise conv1d + SiLU, saving final `d_conv` inputs to `conv_state[slot]`
    xbc_t = xbc_raw.transpose(0, 1).unsqueeze(0)  # [1, conv_dim, S]
    if seq_len >= d_conv:
        conv_state[slot].copy_(xbc_t[0, :, -d_conv:])
    else:
        conv_state[slot].zero_()
        conv_state[slot, :, d_conv - seq_len :].copy_(xbc_t[0])

    conv_out = F.conv1d(
        xbc_t,
        conv_weight.to(xbc_t.dtype),
        bias=conv_bias.to(xbc_t.dtype) if conv_bias is not None else None,
        padding=d_conv - 1,
        groups=conv_dim,
    )[0, :, :seq_len].transpose(0, 1)  # [S, conv_dim]
    conv_out = F.silu(conv_out)

    gn = n_groups * state_size
    x = conv_out[:, :d_inner].view(seq_len, n_heads, head_dim).float()
    B = conv_out[:, d_inner : d_inner + gn].view(seq_len, n_groups, state_size).float()
    C = conv_out[:, d_inner + gn :].view(seq_len, n_groups, state_size).float()

    # Expand B, C from n_groups -> n_heads
    heads_per_group = n_heads // n_groups
    if heads_per_group > 1:
        B = B.repeat_interleave(heads_per_group, dim=1)  # [S, H, N]
        C = C.repeat_interleave(heads_per_group, dim=1)  # [S, H, N]

    # 2. Discretization parameters
    dt = F.softplus(dt_raw.float() + dt_bias.float().unsqueeze(0))  # [S, H]
    if time_step_min > 0.0 or time_step_max < float("inf"):
        dt = dt.clamp(min=time_step_min, max=time_step_max)
    A = -torch.exp(A_log.float())  # [H]
    dA = dt * A.unsqueeze(0)  # [S, H] (log-space decay <= 0)
    x_dt = x * dt.unsqueeze(-1)  # [S, H, P]

    # 3. Chunked SSD (Structured State Space Duality)
    # Pad sequence length to a multiple of `chunk_size`
    c_sz = max(1, min(int(chunk_size), seq_len))
    pad_len = (c_sz - (seq_len % c_sz)) % c_sz
    if pad_len > 0:
        x_dt = F.pad(x_dt, (0, 0, 0, 0, 0, pad_len))
        B = F.pad(B, (0, 0, 0, 0, 0, pad_len))
        C = F.pad(C, (0, 0, 0, 0, 0, pad_len))
        dA = F.pad(dA, (0, 0, 0, pad_len))

    n_chunks = x_dt.shape[0] // c_sz
    # Reshape into [n_chunks, c_sz, H, ...]
    x_c = x_dt.view(n_chunks, c_sz, n_heads, head_dim)
    B_c = B.view(n_chunks, c_sz, n_heads, state_size)
    C_c = C.view(n_chunks, c_sz, n_heads, state_size)
    dA_c = dA.view(n_chunks, c_sz, n_heads)
    dA_cumsum = torch.cumsum(dA_c, dim=1)  # [n_chunks, c_sz, H]

    # Causal intra-chunk decay matrix L: [n_chunks, H, c_sz, c_sz]
    # L[i, j] = exp(dA_cumsum[i] - dA_cumsum[j]) for i >= j, else 0
    cs_h = dA_cumsum.permute(0, 2, 1)  # [n_chunks, H, c_sz]
    seg_diff = cs_h.unsqueeze(-1) - cs_h.unsqueeze(-2)  # [n_chunks, H, c_sz, c_sz]
    tril_mask = torch.tril(torch.ones((c_sz, c_sz), dtype=torch.bool, device=x.device))
    L = torch.exp(seg_diff.masked_fill(~tril_mask, -1e9)).masked_fill(~tril_mask, 0.0)

    # Intra-chunk diagonal output: Y_diag[c, i, h, p] = sum_{j<=i} L[c, h, i, j] * (C[i]·B[j]) * x_dt[j]
    cb = torch.einsum("cihn,cjhn->chij", C_c, B_c)  # [n_chunks, H, c_sz, c_sz]
    y_diag = torch.einsum("chij,cjhp->cihp", cb * L, x_c)  # [n_chunks, c_sz, H, P]

    # Inter-chunk state propagation
    # Chunk-local final state: sum_j exp(dA_cumsum[-1] - dA_cumsum[j]) * (x_dt[j] ⊗ B[j])
    decay_to_end = torch.exp((dA_cumsum[:, -1:, :] - dA_cumsum).clamp(max=0.0))  # [n_chunks, c_sz, H]
    chunk_states = torch.einsum("cjh,cjhp,cjhn->chpn", decay_to_end, x_c, B_c)  # [n_chunks, H, P, N]
    chunk_decay = torch.exp(dA_cumsum[:, -1, :].clamp(max=0.0))  # [n_chunks, H]

    state = torch.zeros((n_heads, head_dim, state_size), dtype=torch.float32, device=x.device)
    y_off_list = []
    decay_from_start = torch.exp(dA_cumsum.clamp(max=0.0))  # [n_chunks, c_sz, H]
    for ci in range(n_chunks):
        # Off-diagonal contribution from incoming `state`: C[i] @ state * exp(dA_cumsum[i])
        y_off_c = torch.einsum("ih,ihn,hpn->ihp", decay_from_start[ci], C_c[ci], state)
        y_off_list.append(y_off_c)
        # Advance state to end of chunk `ci`
        state = state * chunk_decay[ci].view(n_heads, 1, 1) + chunk_states[ci]

    # If padded, the true final state is at position `seq_len - 1` inside the last chunk!
    if pad_len > 0:
        valid_last = c_sz - pad_len
        # Re-compute exact state at `valid_last - 1` from incoming state of last chunk
        prev_state = torch.zeros((n_heads, head_dim, state_size), dtype=torch.float32, device=x.device)
        for ci in range(n_chunks - 1):
            prev_state = prev_state * chunk_decay[ci].view(n_heads, 1, 1) + chunk_states[ci]
        last_cs = dA_cumsum[-1, :valid_last, :]  # [valid_last, H]
        d_end = torch.exp((last_cs[-1:, :] - last_cs).clamp(max=0.0))
        local_end = torch.einsum("jh,jhp,jhn->hpn", d_end, x_c[-1, :valid_last], B_c[-1, :valid_last])
        end_decay = torch.exp(last_cs[-1, :].clamp(max=0.0))
        state = prev_state * end_decay.view(n_heads, 1, 1) + local_end

    ssm_state[slot].copy_(state)

    y_off = torch.stack(y_off_list, dim=0)  # [n_chunks, c_sz, H, P]
    y = (y_diag + y_off).reshape(n_chunks * c_sz, n_heads, head_dim)[:seq_len]
    y = y + x * D.float().view(1, n_heads, 1)
    y_flat = y.reshape(seq_len, d_inner).to(out_dtype)
    return rms_norm_gated_grouped(y_flat, z, norm_weight, n_groups=n_groups, eps=eps)


def mamba2_ssm_decode_step(
    xbc_raw: torch.Tensor,
    z: torch.Tensor,
    dt_raw: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    n_heads: int,
    head_dim: int,
    state_size: int,
    n_groups: int,
    time_step_min: float = 0.0,
    time_step_max: float = float("inf"),
    eps: float = 1e-5,
) -> torch.Tensor:
    """Single-step Mamba-2 decode for `B` rows (`xbc_raw [B, conv_dim]`, `z [B, d_inner]`, `dt_raw [B, H]`)."""
    bsz, conv_dim = xbc_raw.shape
    d_inner = n_heads * head_dim
    d_conv = int(conv_weight.shape[-1])
    out_dtype = xbc_raw.dtype
    gn = n_groups * state_size
    heads_per_group = n_heads // n_groups

    # 1. Roll `conv_state` and compute depthwise conv1d + SiLU
    slots_long = slot_ids.to(torch.long)
    cur_conv = conv_state.index_select(0, slots_long)  # [B, conv_dim, d_conv]
    new_conv = torch.cat((cur_conv[:, :, 1:], xbc_raw.to(cur_conv.dtype).unsqueeze(-1)), dim=-1)
    conv_state.index_copy_(0, slots_long, new_conv)

    cw = conv_weight.squeeze(1).to(torch.float32)  # [conv_dim, d_conv]
    conv_out = (new_conv.float() * cw.unsqueeze(0)).sum(dim=-1)
    if conv_bias is not None:
        conv_out = conv_out + conv_bias.float().unsqueeze(0)
    conv_out = F.silu(conv_out)

    x = conv_out[:, :d_inner].view(bsz, n_heads, head_dim)
    B = conv_out[:, d_inner : d_inner + gn].view(bsz, n_groups, state_size)
    C = conv_out[:, d_inner + gn :].view(bsz, n_groups, state_size)

    dt = F.softplus(dt_raw.float() + dt_bias.float().unsqueeze(0))  # [B, H]
    if time_step_min > 0.0 or time_step_max < float("inf"):
        dt = dt.clamp(min=time_step_min, max=time_step_max)
    dA = torch.exp(dt * (-torch.exp(A_log.float()).unsqueeze(0)))  # [B, H]

    if can_use_triton(x) and state_size in (64, 128, 256) and head_dim % 8 == 0:
        y = torch.empty((bsz, n_heads, head_dim), dtype=torch.float32, device=x.device)
        _mamba2_ssm_step_kernel[(head_dim // 8, n_heads, bsz)](
            x.contiguous(),
            B.contiguous(),
            C.contiguous(),
            dt.contiguous(),
            dA.contiguous(),
            D.float().contiguous(),
            ssm_state,
            slot_ids.to(torch.int32).contiguous(),
            y,
            n_heads,
            heads_per_group,
            head_dim,
            state_size,
            8,
        )
    else:
        B_exp = B.repeat_interleave(heads_per_group, dim=1) if heads_per_group > 1 else B
        C_exp = C.repeat_interleave(heads_per_group, dim=1) if heads_per_group > 1 else C
        st = ssm_state.index_select(0, slots_long).float()  # [B, H, P, N]
        st = st * dA.unsqueeze(-1).unsqueeze(-1) + (x * dt.unsqueeze(-1)).unsqueeze(-1) * B_exp.unsqueeze(-2)
        ssm_state.index_copy_(0, slots_long, st.to(ssm_state.dtype))
        y = torch.einsum("bhpn,bhn->bhp", st, C_exp) + x * D.float().view(1, n_heads, 1)

    y_flat = y.reshape(bsz, d_inner).to(out_dtype)
    return rms_norm_gated_grouped(y_flat, z, norm_weight, n_groups=n_groups, eps=eps)


if HAS_TRITON:

    @triton.jit
    def _mamba2_ssm_step_kernel(
        x_ptr,
        B_ptr,
        C_ptr,
        dt_ptr,
        dA_ptr,
        D_ptr,
        state_ptr,
        slots_ptr,
        y_ptr,
        n_heads,
        heads_per_group,
        HEAD_DIM: tl.constexpr,
        STATE_SIZE: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        p_blk = tl.program_id(0)
        h_idx = tl.program_id(1)
        b_idx = tl.program_id(2)

        slot = tl.load(slots_ptr + b_idx).to(tl.int32)
        g_idx = h_idx // heads_per_group
        n_groups = n_heads // heads_per_group

        p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
        n_offs = tl.arange(0, STATE_SIZE)

        dt_val = tl.load(dt_ptr + b_idx * n_heads + h_idx)
        dA_val = tl.load(dA_ptr + b_idx * n_heads + h_idx)
        D_val = tl.load(D_ptr + h_idx)

        x_base = (b_idx * n_heads + h_idx) * HEAD_DIM + p_offs
        x_vec = tl.load(x_ptr + x_base)  # [BLOCK_P]
        bc_base = (b_idx * n_groups + g_idx) * STATE_SIZE + n_offs
        B_vec = tl.load(B_ptr + bc_base)  # [STATE_SIZE]
        C_vec = tl.load(C_ptr + bc_base)  # [STATE_SIZE]

        st_base = ((slot * n_heads + h_idx) * HEAD_DIM + p_offs[:, None]) * STATE_SIZE + n_offs[None, :]
        st = tl.load(state_ptr + st_base).to(tl.float32)
        st = st * dA_val + (x_vec[:, None] * dt_val) * B_vec[None, :]
        tl.store(state_ptr + st_base, st)

        y_vec = tl.sum(st * C_vec[None, :], axis=1) + x_vec * D_val
        tl.store(y_ptr + x_base, y_vec)


__all__ = [
    "mamba2_ssd_prefill",
    "mamba2_ssm_decode_step",
    "rms_norm_gated_grouped",
]
