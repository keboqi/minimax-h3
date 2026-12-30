"""Qwen3.5 hybrid attention shared by Fish Realtime and Haru."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..kernels.linear_attn import gdn_decode_step, gdn_prefill_slot
from ..kernels.norm_rope import apply_partial_rope, build_rope_cache, gemma_rms_norm
from ..kernels.paged_attn import gather_paged_kv, paged_gqa_decode, paged_kv_write_decode, paged_kv_write_prefill


class Qwen35Backbone:
    """Runners supply the layer weights, projection format, FFN and GDN epsilon."""

    def _init_attention(self, streams: int) -> None:
        self.rebuild_rope()
        shape = (streams, self.num_heads, 32)
        self._splitk_o = torch.empty((*shape, self.head_dim), dtype=torch.float32, device=self.device)
        self._splitk_lse = torch.empty(shape, dtype=torch.float32, device=self.device)

    def rebuild_rope(self, min_len: int = 0) -> None:
        self.rope_cos, self.rope_sin = build_rope_cache(
            max(self.max_seq_len + 64, min_len), self.rotary_dim, self.rope_theta, self.device, dtype=self.dtype
        )

    def prefill_slot(self, slot: int, x_in: torch.Tensor, *, start_pos: int = 0) -> torch.Tensor:
        if not len(x_in):
            return torch.empty((0, self.hidden_size), dtype=self.dtype, device=self.device)
        end = start_pos + len(x_in)
        self.kv_pool.require_slot_tokens(slot, end)
        if end > self.rope_cos.shape[0]:
            self.rebuild_rope(end + 256)
        positions = torch.arange(start_pos, end, dtype=torch.int32, device=self.device)
        return self._forward_layers(x_in, slot, positions, start_pos=start_pos)

    def prepare_decode_slots(self, slots: list[int], positions: list[int]) -> None:
        """Reserve paged KV blocks and extend RoPE cache on host without GPU->CPU syncs."""
        end = 0
        for slot, pos in zip(slots, positions, strict=True):
            length = int(pos) + 1
            if length > 0:
                self.kv_pool.require_slot_tokens(int(slot), length)
                if length > end:
                    end = length
        if end > self.rope_cos.shape[0]:
            self.rebuild_rope(end + 256)

    def decode_step_prepared(
        self,
        x_in: torch.Tensor,
        *,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Sync-free, CUDA-graph-safe batched decode step after `prepare_decode_slots`."""
        return self._forward_layers(x_in, slot_ids, positions, seq_lens=seq_lens)

    def decode_step_batch(
        self, x_in: torch.Tensor, *, slot_ids: torch.Tensor, positions: torch.Tensor,
    ) -> torch.Tensor:
        lengths = (positions + 1).to(torch.int32)
        host_lengths = lengths.tolist()
        for slot, length in zip(slot_ids.tolist(), host_lengths, strict=True):
            self.kv_pool.require_slot_tokens(slot, length)
        end = max(host_lengths, default=0)
        if end > self.rope_cos.shape[0]:
            self.rebuild_rope(end + 256)
        return self._forward_layers(x_in, slot_ids, positions, seq_lens=lengths)

    def _forward_layers(
        self, x: torch.Tensor, slots: int | torch.Tensor, positions: torch.Tensor, *,
        start_pos: int = 0, seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_decode = seq_lens is not None
        x = x.to(device=self.device, dtype=self.dtype)
        pool = self.recurrent_pool
        mixed_buf = getattr(self, "_gdn_mixed_buf", None) if is_decode else None
        raw_out_buf = getattr(self, "_gdn_raw_out_buf", None) if is_decode else None
        for lw in self.layers:
            u = gemma_rms_norm(x, lw.in_norm_w, eps=self.rms_norm_eps)
            if lw.is_full_attn:
                delta = self._attention(lw, u, slots, positions, start_pos, seq_lens)
            else:
                fused_w = getattr(lw, "in_proj_all_w", None)
                if fused_w is not None:
                    qkv, z, b_in, a_in = F.linear(u, fused_w).split(lw.gdn_proj_dims, dim=-1)
                else:
                    qkv = F.linear(u, lw.in_qkv_w)
                    z = F.linear(u, lw.in_z_w)
                    b_in = F.linear(u, lw.in_b_w)
                    a_in = F.linear(u, lw.in_a_w)
                if is_decode:
                    out = gdn_decode_step(
                        qkv, z, b_in, a_in,
                        pool.conv[lw.gdn_ord], pool.recurrent[lw.gdn_ord], slots,
                        lw.conv1d_w, lw.g_decay, lw.dt_bias, lw.gdn_norm_w,
                        num_key_heads=self.lin_key_heads, num_value_heads=self.lin_val_heads,
                        head_dim=self.lin_head_dim, eps=self.rms_norm_eps, qk_eps=self.gdn_qk_eps,
                        mixed_buf=mixed_buf, raw_out_buf=raw_out_buf,
                    )
                else:
                    out = gdn_prefill_slot(
                        qkv, z, b_in, a_in,
                        pool.conv[lw.gdn_ord], pool.recurrent[lw.gdn_ord], slots,
                        lw.conv1d_w, lw.g_decay, lw.dt_bias, lw.gdn_norm_w,
                        num_key_heads=self.lin_key_heads, num_value_heads=self.lin_val_heads,
                        head_dim=self.lin_head_dim, eps=self.rms_norm_eps, qk_eps=self.gdn_qk_eps,
                    )
                delta = F.linear(out, lw.gdn_out_w)
            x = (x.float() + delta.float()).to(self.dtype)
            u = gemma_rms_norm(x, lw.post_norm_w, eps=self.rms_norm_eps)
            x = (x.float() + self._ffn(lw, u).float()).to(self.dtype)
        return gemma_rms_norm(x, self.final_norm_w, eps=self.rms_norm_eps)

    def _attention(self, lw, u, slots, positions, start, seq_lens) -> torch.Tensor:
        n = len(u)
        qg, k, v = lw.project_qkv(u)
        q, gate = qg.view(n, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        k = k.view(n, self.num_kv_heads, self.head_dim)
        v = v.view(n, self.num_kv_heads, self.head_dim).contiguous()
        q = gemma_rms_norm(q.contiguous(), lw.q_norm_w, eps=self.rms_norm_eps)
        k = gemma_rms_norm(k.contiguous(), lw.k_norm_w, eps=self.rms_norm_eps)
        q = apply_partial_rope(q, self.rope_cos, self.rope_sin, positions, self.rotary_dim, interleaved=False)
        k = apply_partial_rope(k, self.rope_cos, self.rope_sin, positions, self.rotary_dim, interleaved=False)
        pool = self.kv_pool
        kp, vp = pool.k_pool[lw.attn_ord], pool.v_pool[lw.attn_ord]
        if seq_lens is None:
            pages = pool.block_table[slots]
            paged_kv_write_prefill(kp, vp, k, v, pages, start_pos=start)
            mask = None
            if start:
                k, v = gather_paged_kv(kp, vp, pages, start + n)
                mask = torch.arange(start + n, device=self.device)[None, :] <= positions[:, None]
            if self.num_heads != self.num_kv_heads:
                repeats = self.num_heads // self.num_kv_heads
                k = k.repeat_interleave(repeats, dim=1)
                v = v.repeat_interleave(repeats, dim=1)
            out = F.scaled_dot_product_attention(
                *(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)), attn_mask=mask, is_causal=start == 0,
            ).squeeze(0).transpose(0, 1)
        else:
            paged_kv_write_decode(kp, vp, k, v, pool.block_table, slots, positions)
            out = paged_gqa_decode(
                q, kp, vp, pool.block_table, slots, seq_lens,
                workspace=(self._splitk_o[:n], self._splitk_lse[:n]),
            )
        gated = out.reshape(n, -1).float() * torch.sigmoid(gate.reshape(n, -1).float())
        return lw.project_output(gated.to(self.dtype))
