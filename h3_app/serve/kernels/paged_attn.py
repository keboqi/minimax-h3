"""Block-table Paged Flash-Decoding GQA & fixed-slot Tower GQA kernels (`h3_app.serve.kernels.paged_attn`)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .norm_rope import HAS_TRITON, can_use_triton, tl, triton

PAGE_SIZE = 64


def supports_paged_decode_graph(device: torch.device, head_dim: int, q_heads: int, kv_heads: int) -> bool:
    """The eager paged attention fallback reads lengths on the host during decode."""
    return (
        HAS_TRITON and device.type == "cuda" and head_dim in (64, 128, 256)
        and kv_heads > 0 and q_heads % kv_heads == 0
    )


# ---------------------------------------------------------------------------
# Block-Table Paged KV Cache (`[num_pages, PAGE_SIZE, HKV, D]`)
# ---------------------------------------------------------------------------


def prefill_indices(slot_pages: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve physical page and offset once for all layers of a prefill."""
    return slot_pages.index_select(0, positions // PAGE_SIZE).long(), positions % PAGE_SIZE


def paged_kv_write_prefill(
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    slot_pages: torch.Tensor,
    start_pos: int,
) -> None:
    """Write variable-length prefill `k_seq, v_seq [L, Hkv, D]` into `k_pool_layer [num_pages, P, Hkv, D]`."""
    seq_len = int(k_seq.shape[0])
    if seq_len <= 0:
        return
    positions = torch.arange(start_pos, start_pos + seq_len, device=k_seq.device, dtype=torch.long)
    phys_pages, offsets = prefill_indices(slot_pages, positions)
    k_pool_layer[phys_pages, offsets] = k_seq
    v_pool_layer[phys_pages, offsets] = v_seq


def gather_paged_kv(
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    slot_pages: torch.Tensor,
    total_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather `[total_len, Hkv, D]` contiguous prefix KV for chunked prefill or CPU verification."""
    if total_len <= 0:
        empty_shape = (0, k_pool_layer.shape[2], k_pool_layer.shape[3])
        return (
            torch.empty(empty_shape, dtype=k_pool_layer.dtype, device=k_pool_layer.device),
            torch.empty(empty_shape, dtype=v_pool_layer.dtype, device=v_pool_layer.device),
        )
    num_blocks = (int(total_len) + PAGE_SIZE - 1) // PAGE_SIZE
    pages = slot_pages[:num_blocks].to(torch.long)
    k_cat = k_pool_layer.index_select(0, pages).reshape(
        num_blocks * PAGE_SIZE, k_pool_layer.shape[2], k_pool_layer.shape[3]
    )
    v_cat = v_pool_layer.index_select(0, pages).reshape(
        num_blocks * PAGE_SIZE, v_pool_layer.shape[2], v_pool_layer.shape[3]
    )
    return k_cat[:total_len], v_cat[:total_len]


def paged_kv_write_decode(
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    block_table: torch.Tensor,
    active_slots: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Write single-token decode `k_new, v_new [B, Hkv, D]` into `k_pool_layer` (idle `positions < 0` safe)."""
    bsz, kv_heads, head_dim = k_new.shape
    if bsz == 0:
        return
    if (
        can_use_triton(k_new)
        and k_pool_layer.is_contiguous()
        and v_pool_layer.is_contiguous()
        and head_dim <= 256
    ):
        k_c = k_new if k_new.is_contiguous() else k_new.contiguous()
        v_c = v_new if v_new.is_contiguous() else v_new.contiguous()
        block_d = triton.next_power_of_2(head_dim)
        _paged_kv_write_decode_kernel[(kv_heads, bsz)](
            k_c,
            v_c,
            k_pool_layer,
            v_pool_layer,
            block_table,
            active_slots,
            positions,
            block_table.stride(0),
            kv_heads,
            head_dim,
            PAGE_SIZE,
            block_d,
        )
        return

    for b in range(bsz):
        pos = int(positions[b].item())
        if pos < 0:
            continue
        slot = int(active_slots[b].item())
        page = int(block_table[slot, pos // PAGE_SIZE].item())
        if page < 0:
            continue
        off = pos % PAGE_SIZE
        k_pool_layer[page, off] = k_new[b]
        v_pool_layer[page, off] = v_new[b]


def paged_gqa_decode(
    q: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    block_table: torch.Tensor,
    active_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    window_size_left: int = -1,
    softmax_scale: float | None = None,
    head_scale: torch.Tensor | None = None,
    max_kv_splits: int = 32,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-K Paged Flash-Decoding GQA (`q [B, Hq, D]`, `k_pool_layer [num_pages, P, Hkv, D]`).

    Supports full causal attention (`window_size_left = -1`), local sliding-window attention
    (`window_size_left >= 0`, attending to `[max(0, seq_len - 1 - window_size_left), seq_len)`),
    and optional per-head temperature scaling (`head_scale [Hq]`, e.g. ZONOS3 `temp_abs`).
    """
    bsz, q_heads, head_dim = q.shape
    kv_heads = k_pool_layer.shape[2]
    res = out[:bsz] if out is not None else torch.empty_like(q)
    if bsz == 0:
        return res
    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(float(head_dim)))
    q_eff = (q * head_scale.view(1, q_heads, 1).to(q.dtype)) if head_scale is not None else q

    if (
        supports_paged_decode_graph(q_eff.device, head_dim, q_heads, kv_heads)
        and k_pool_layer.is_contiguous()
        and v_pool_layer.is_contiguous()
    ):
        q_c = q_eff.contiguous()
        if workspace is not None:
            mid_o, mid_lse = workspace
            num_splits = int(mid_lse.shape[2])
            if (
                mid_o.shape != (bsz, q_heads, num_splits, head_dim)
                or mid_lse.shape != (bsz, q_heads, num_splits)
                or not mid_o.is_contiguous()
                or not mid_lse.is_contiguous()
            ):
                raise ValueError(
                    f"paged_gqa_decode workspace shape mismatch: mid_o={tuple(mid_o.shape)} "
                    f"(contig={mid_o.is_contiguous()}), mid_lse={tuple(mid_lse.shape)} "
                    f"(contig={mid_lse.is_contiguous()}), expected ({bsz}, {q_heads}, {num_splits}, {head_dim})"
                )
        else:
            num_splits = max(1, int(max_kv_splits))
            mid_o = torch.empty((bsz, q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device)
            mid_lse = torch.empty((bsz, q_heads, num_splits), dtype=torch.float32, device=q.device)
        gqa_group = q_heads // kv_heads
        _paged_gqa_splitk_stage1_kernel[(q_heads, num_splits, bsz)](
            q_c,
            k_pool_layer,
            v_pool_layer,
            block_table,
            active_slots,
            seq_lens,
            mid_o,
            mid_lse,
            scale,
            block_table.stride(0),
            block_table.shape[1],
            q_heads,
            kv_heads,
            gqa_group,
            window_size_left,
            num_splits,
            PAGE_SIZE,
            head_dim,
        )
        _paged_gqa_splitk_stage2_kernel[(q_heads, bsz)](
            mid_o,
            mid_lse,
            seq_lens,
            res,
            q_heads,
            num_splits,
            head_dim,
        )
        return res

    # Pure-PyTorch CPU / fallback reference
    res.zero_()
    gqa_group = q_heads // kv_heads
    for b in range(bsz):
        slen = int(seq_lens[b].item())
        if slen <= 0:
            continue
        slot = int(active_slots[b].item())
        k_seq, v_seq = gather_paged_kv(k_pool_layer, v_pool_layer, block_table[slot], slen)
        if window_size_left >= 0:
            start_t = max(0, slen - 1 - int(window_size_left))
            k_seq = k_seq[start_t:]
            v_seq = v_seq[start_t:]
        qb = q_eff[b].float().unsqueeze(0).unsqueeze(2)
        kb = k_seq.float().permute(1, 0, 2).repeat_interleave(gqa_group, dim=0).unsqueeze(0)
        vb = v_seq.float().permute(1, 0, 2).repeat_interleave(gqa_group, dim=0).unsqueeze(0)
        attn = F.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        res[b].copy_(attn.squeeze(0).squeeze(1).to(q.dtype))
    return res


# ---------------------------------------------------------------------------
# Fixed-Slot Dense KV Cache (`[max_slots, HKV, max_seq, D]`, for Short Towers)
# ---------------------------------------------------------------------------


def slot_kv_write_decode(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_ids: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Write `k, v [B, HKV, D]` into `k_cache, v_cache [max_slots, HKV, max_seq, D]` (CUDA-graph safe)."""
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

    rep = hq // hkv
    for b in range(bsz):
        pos = int(positions[b].item())
        if pos < 0:
            res[b].zero_()
            continue
        slot = int(slot_ids[b].item())
        kb = k_cache[slot, :, : pos + 1, :].repeat_interleave(rep, dim=0).float()
        vb = v_cache[slot, :, : pos + 1, :].repeat_interleave(rep, dim=0).float()
        qb = q[b].float().unsqueeze(1)
        scores = torch.matmul(qb, kb.transpose(-1, -2)) * scale
        probs = torch.softmax(scores, dim=-1)
        res[b].copy_(torch.matmul(probs, vb).squeeze(1).to(q.dtype))
    return res


if HAS_TRITON:

    @triton.jit
    def _paged_kv_write_decode_kernel(
        k_new_ptr,
        v_new_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_table_ptr,
        slots_ptr,
        pos_ptr,
        bt_stride_s,
        kv_heads,
        head_dim: tl.constexpr,
        PAGE_SZ: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        h_idx = tl.program_id(0)
        b_idx = tl.program_id(1)
        pos = tl.load(pos_ptr + b_idx)
        if pos < 0:
            return
        slot = tl.load(slots_ptr + b_idx)
        logical_blk = pos // PAGE_SZ
        page_off = pos % PAGE_SZ
        phys_page = tl.load(block_table_ptr + slot * bt_stride_s + logical_blk)
        if phys_page < 0:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < head_dim
        src_base = (b_idx * kv_heads + h_idx) * head_dim
        dst_base = ((phys_page * PAGE_SZ + page_off) * kv_heads + h_idx) * head_dim
        tl.store(k_pool_ptr + dst_base + offs, tl.load(k_new_ptr + src_base + offs, mask=mask, other=0.0), mask=mask)
        tl.store(v_pool_ptr + dst_base + offs, tl.load(v_new_ptr + src_base + offs, mask=mask, other=0.0), mask=mask)

    @triton.jit
    def _paged_gqa_splitk_stage1_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_table_ptr,
        slots_ptr,
        seq_lens_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        bt_stride_s,
        max_blocks,
        q_heads,
        kv_heads,
        gqa_group,
        win_left,
        NUM_SPLITS: tl.constexpr,
        PAGE_SZ: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        qh = tl.program_id(0)
        split_idx = tl.program_id(1)
        b_idx = tl.program_id(2)

        seq_len = tl.load(seq_lens_ptr + b_idx).to(tl.int32)
        lse_idx = (b_idx * q_heads + qh) * NUM_SPLITS + split_idx
        o_base = lse_idx * HEAD_DIM
        d_offs = tl.arange(0, HEAD_DIM)

        if seq_len <= 0:
            tl.store(mid_lse_ptr + lse_idx, -float("inf"))
            tl.store(mid_o_ptr + o_base + d_offs, 0.0)
            return

        min_tok = tl.where(win_left >= 0, tl.maximum(0, seq_len - 1 - win_left), 0).to(tl.int32)
        first_page = min_tok // PAGE_SZ
        total_pages = (seq_len + PAGE_SZ - 1) // PAGE_SZ
        active_pages = tl.maximum(0, total_pages - first_page)
        pages_per_split = (active_pages + NUM_SPLITS - 1) // NUM_SPLITS
        start_page = first_page + split_idx * pages_per_split
        end_page = tl.minimum(total_pages, start_page + pages_per_split)

        if start_page >= end_page:
            tl.store(mid_lse_ptr + lse_idx, -float("inf"))
            tl.store(mid_o_ptr + o_base + d_offs, 0.0)
            return

        slot = tl.load(slots_ptr + b_idx)
        kvh = qh // gqa_group
        q_vec = tl.load(q_ptr + (b_idx * q_heads + qh) * HEAD_DIM + d_offs).to(tl.float32) * scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        p_offs = tl.arange(0, PAGE_SZ)

        for logical_page in range(start_page, end_page):
            if logical_page < max_blocks:
                phys_page = tl.load(block_table_ptr + slot * bt_stride_s + logical_page)
                tok_pos = logical_page * PAGE_SZ + p_offs
                valid = (tok_pos >= min_tok) & (tok_pos < seq_len) & (phys_page >= 0)
                safe_page = tl.maximum(phys_page, 0)
                kv_ptrs = (
                    ((safe_page * PAGE_SZ + p_offs[:, None]) * kv_heads + kvh) * HEAD_DIM + d_offs[None, :]
                )
                k_tile = tl.load(k_pool_ptr + kv_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
                scores = tl.where(valid, tl.sum(k_tile * q_vec[None, :], axis=1), -float("inf"))
                block_max = tl.max(scores, axis=0)
                if block_max > -float("inf"):
                    m_new = tl.maximum(m_i, block_max)
                    alpha = tl.exp(m_i - m_new)
                    p = tl.exp(scores - m_new)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    v_tile = tl.load(v_pool_ptr + kv_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
                    acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                    m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
        tl.store(mid_o_ptr + o_base + d_offs, acc * inv_l)
        tl.store(mid_lse_ptr + lse_idx, lse)

    @triton.jit
    def _paged_gqa_splitk_stage2_kernel(
        mid_o_ptr,
        mid_lse_ptr,
        seq_lens_ptr,
        out_ptr,
        q_heads,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        qh = tl.program_id(0)
        b_idx = tl.program_id(1)
        d_offs = tl.arange(0, HEAD_DIM)
        out_base = (b_idx * q_heads + qh) * HEAD_DIM
        seq_len = tl.load(seq_lens_ptr + b_idx)
        if seq_len <= 0:
            tl.store(out_ptr + out_base + d_offs, 0.0)
            return
        lse_base = (b_idx * q_heads + qh) * NUM_SPLITS
        s_offs = tl.arange(0, NUM_SPLITS)
        lse = tl.load(mid_lse_ptr + lse_base + s_offs).to(tl.float32)
        m = tl.max(lse, axis=0)
        if m == -float("inf"):
            tl.store(out_ptr + out_base + d_offs, 0.0)
            return
        weights = tl.exp(lse - m)
        denom = tl.sum(weights, axis=0)
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        for s in range(NUM_SPLITS):
            w_s = tl.load(mid_lse_ptr + lse_base + s).to(tl.float32)
            if w_s > -float("inf"):
                factor = tl.exp(w_s - m) / denom
                o_s = tl.load(mid_o_ptr + (lse_base + s) * HEAD_DIM + d_offs).to(tl.float32)
                acc += factor * o_s
        tl.store(out_ptr + out_base + d_offs, acc.to(out_ptr.dtype.element_ty))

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
        b = tl.program_id(1)
        qh = tl.program_id(0)
        kvh = qh // (HQ // HKV)
        slot = tl.load(SlotIDs + b).to(tl.int64)
        pos = tl.load(Positions + b)
        end = tl.maximum(pos + 1, 0)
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
