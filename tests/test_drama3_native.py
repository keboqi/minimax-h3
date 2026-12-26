"""Unit, numerical parity, bulk-slab loader, and HTTP API tests for Native `drama3-serve`."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from h3_app.drama3.serving import config as d3_config, generate, native_server, server, speech
from h3_app.drama3.serving.drama3_codec import (
    FRAME_LENGTH,
    NUM_CODEBOOKS,
    ReferenceCodesCache,
    SAMPLE_RATE,
    fold_codec_weight_norm,
)
from h3_app.drama3.serving.drama3_engine import (
    Drama3BulkLoader,
    Drama3EngineConfig,
    Drama3NativeEngine,
    EngineOverloadedError,
    build_prompt_prefix_and_suffix,
    encode_float32_wav,
)
from h3_app.drama3.serving.drama3_kernels import (
    RAS_WINDOW,
    apply_partial_rope,
    build_rope_cache,
    dequantize_block_fp8_reference,
    dequantize_nvfp4_reference,
    fp8_moe_forward,
    gdn_decode_step,
    gdn_prefill_slot,
    gemma_rms_norm,
    nvfp4_moe_forward,
    rms_norm_gated,
    route_topk_renorm,
    sample_semantic_ras_gpu,
    slot_gqa_decode,
    slot_kv_write_decode,
)
from h3_app.drama3.serving.drama3_native import (
    DEFAULT_DRAMA3_NATIVE_MODEL,
    NO_AUDIO_FRAMES,
    build_drama3_app,
    is_complete_drama3_dir,
    resolve_cached_drama3_dir,
)
from h3_requirements import DRAMA3_NVFP4_HF_REPO, DRAMA3_NVFP4_HF_REVISION, drama3_native_install_commands


def _pack_test_nvfp4(codes_u8: torch.Tensor) -> torch.Tensor:
    """Pack `[..., rows, cols]` uint8 4-bit codes (`0..15`) into `[..., rows, cols // 2]` uint8."""
    return (codes_u8[..., 0::2] | (codes_u8[..., 1::2] << 4)).contiguous()


def _build_synthetic_nvfp4_checkpoint(root: Path, *, num_experts: int = 4, contiguous_experts: bool = True) -> Path:
    """Write a complete sharded mini-Drama3 NVFP4 checkpoint matching `dangvansam/drama-3-nvfp4`'s schema."""
    root.mkdir(parents=True, exist_ok=True)
    vocab_size = 64
    eos_id = 10
    sem_start = 16
    codebook_size = 16
    sem_end = sem_start + codebook_size - 1
    hidden = 32
    inter = 16
    shared_inter = 16
    tower_inter = 32

    cfg = {
        "architectures": ["FishOmniModel"],
        "model_type": "fish_omni",
        "speech_template_version": "reference-bracket-v1",
        "eos_token_id": eos_id,
        "pad_token_id": 0,
        "audio_pad_token_id": 1,
        "semantic_start_token_id": sem_start,
        "semantic_end_token_id": sem_end,
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        },
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0},
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": shared_inter,
        },
        "audio_decoder_config": {
            "dim": hidden,
            "n_head": 4,
            "n_local_heads": 2,
            "head_dim": 16,
            "rotary_percent": 0.5,
            "rope_base": 10000.0,
            "intermediate_size": tower_inter,
            "norm_eps": 1e-6,
            "shared_enrichment_layers": 2,
            "num_codebooks": NUM_CODEBOOKS,
            "vocab_size": codebook_size,
            "vq_backbone_codebooks": 1,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "codec.pth").write_bytes(b"stub")

    g = torch.Generator().manual_seed(1234)

    def bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16).contiguous()

    shard1: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": bf16(vocab_size, hidden),
        "model.language_model.norm.weight": bf16(hidden),
        "lm_head.weight": bf16(vocab_size, hidden),
        "audio_decoder.codebook_embeddings.weight": bf16(codebook_size * NUM_CODEBOOKS, hidden),
    }
    for i in range(2):
        p = f"audio_decoder_mtp_shared.layers.{i}"
        shard1.update({
            f"{p}.semantic_embedding.weight": bf16(codebook_size, hidden),
            f"{p}.enorm.weight": bf16(hidden),
            f"{p}.hnorm.weight": bf16(hidden),
            f"{p}.eh_proj.weight": bf16(hidden, 2 * hidden),
            f"{p}.transformer_layer.attention_norm.weight": bf16(hidden),
            f"{p}.transformer_layer.attention.wqkv.weight": bf16(2 * 4 * 16 + 2 * 2 * 16, hidden),
            f"{p}.transformer_layer.attention.q_norm.weight": bf16(16),
            f"{p}.transformer_layer.attention.k_norm.weight": bf16(16),
            f"{p}.transformer_layer.attention.wo.weight": bf16(hidden, 4 * 16),
            f"{p}.transformer_layer.ffn_norm.weight": bf16(hidden),
            f"{p}.transformer_layer.feed_forward.w1.weight": bf16(tower_inter, hidden),
            f"{p}.transformer_layer.feed_forward.w3.weight": bf16(tower_inter, hidden),
            f"{p}.transformer_layer.feed_forward.w2.weight": bf16(hidden, tower_inter),
            f"{p}.final_layernorm.weight": bf16(hidden),
        })
    for i in range(NUM_CODEBOOKS - 1):
        p = f"audio_decoder_mtp.layers.{i}"
        shard1.update({
            f"{p}.codebook_embedding.weight": bf16(codebook_size, hidden),
            f"{p}.enorm.weight": bf16(hidden),
            f"{p}.hnorm.weight": bf16(hidden),
            f"{p}.eh_proj.weight": bf16(hidden, 2 * hidden),
            f"{p}.transformer_layer.attention_norm.weight": bf16(hidden),
            f"{p}.transformer_layer.attention.wqkv.weight": bf16(2 * 4 * 16 + 2 * 2 * 16, hidden),
            f"{p}.transformer_layer.attention.q_norm.weight": bf16(16),
            f"{p}.transformer_layer.attention.k_norm.weight": bf16(16),
            f"{p}.transformer_layer.attention.wo.weight": bf16(hidden, 4 * 16),
            f"{p}.transformer_layer.ffn_norm.weight": bf16(hidden),
            f"{p}.transformer_layer.feed_forward.w1.weight": bf16(tower_inter, hidden),
            f"{p}.transformer_layer.feed_forward.w3.weight": bf16(tower_inter, hidden),
            f"{p}.transformer_layer.feed_forward.w2.weight": bf16(hidden, tower_inter),
            f"{p}.final_layernorm.weight": bf16(hidden),
            f"audio_decoder_mtp.heads.{i}.weight": bf16(codebook_size, hidden),
        })

    # Layer 0: linear_attention (`conv_dim = 2*2*16 + 4*16 = 128`, `val_dim = 64`)
    shard1.update({
        "model.language_model.layers.0.input_layernorm.weight": bf16(hidden),
        "model.language_model.layers.0.post_attention_layernorm.weight": bf16(hidden),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": bf16(128, hidden),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": bf16(64, hidden),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": bf16(4, hidden),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": bf16(4, hidden),
        "model.language_model.layers.0.linear_attn.conv1d.weight": bf16(128, 1, 4),
        "model.language_model.layers.0.linear_attn.A_log": torch.zeros(4, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.dt_bias": torch.zeros(4, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.out_proj.weight": bf16(hidden, 64),
        "model.language_model.layers.0.mlp.gate.weight": bf16(num_experts, hidden),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": bf16(1, hidden),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": bf16(shared_inter, hidden),
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": bf16(shared_inter, hidden),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": bf16(hidden, shared_inter),
    })
    # Layer 1: full_attention (`HQ=4, HKV=2, D=16`)
    shard1.update({
        "model.language_model.layers.1.input_layernorm.weight": bf16(hidden),
        "model.language_model.layers.1.post_attention_layernorm.weight": bf16(hidden),
        "model.language_model.layers.1.self_attn.q_proj.weight": bf16(2 * 4 * 16, hidden),
        "model.language_model.layers.1.self_attn.k_proj.weight": bf16(2 * 16, hidden),
        "model.language_model.layers.1.self_attn.v_proj.weight": bf16(2 * 16, hidden),
        "model.language_model.layers.1.self_attn.q_norm.weight": bf16(16),
        "model.language_model.layers.1.self_attn.k_norm.weight": bf16(16),
        "model.language_model.layers.1.self_attn.o_proj.weight": bf16(hidden, 4 * 16),
        "model.language_model.layers.1.mlp.gate.weight": bf16(num_experts, hidden),
        "model.language_model.layers.1.mlp.shared_expert_gate.weight": bf16(1, hidden),
        "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight": bf16(shared_inter, hidden),
        "model.language_model.layers.1.mlp.shared_expert.up_proj.weight": bf16(shared_inter, hidden),
        "model.language_model.layers.1.mlp.shared_expert.down_proj.weight": bf16(hidden, shared_inter),
    })

    shard2: dict[str, torch.Tensor] = {}
    shard3: dict[str, torch.Tensor] = {}
    for l_idx in range(2):
        for e in range(num_experts):
            target = shard2 if (contiguous_experts or e % 2 == 0) else shard3
            ep = f"model.language_model.layers.{l_idx}.mlp.experts.{e}"
            for proj, rows, cols in (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)):
                codes = torch.randint(0, 16, (rows, cols), generator=g, dtype=torch.uint8)
                target[f"{ep}.{proj}.weight"] = _pack_test_nvfp4(codes)
                scales = (torch.rand((rows, cols // 16), generator=g) * 0.5 + 0.1).to(torch.float8_e4m3fn)
                target[f"{ep}.{proj}.weight_scale"] = scales
                target[f"{ep}.{proj}.weight_scale_2"] = torch.tensor(0.01, dtype=torch.float32)
                target[f"{ep}.{proj}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)

    save_file(shard1, str(root / "model-00001.safetensors"))
    save_file(shard2, str(root / "model-00002.safetensors"))
    weight_map = {**{k: "model-00001.safetensors" for k in shard1}, **{k: "model-00002.safetensors" for k in shard2}}
    if shard3:
        save_file(shard3, str(root / "model-00003.safetensors"))
        weight_map.update({k: "model-00003.safetensors" for k in shard3})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    return root


class _FakeTokenizer:
    def encode(self, text: str):
        # Deterministic byte-mapped token IDs inside [2..9] (outside semantic [16..31] & eos=10)
        ids = [(b % 8) + 2 for b in text.encode("utf-8")[:16]] or [2]
        return SimpleNamespace(ids=ids)


class _FakeCodec:
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        frames = max(1, audio.shape[-1] // FRAME_LENGTH)
        return torch.ones((audio.shape[0], NUM_CODEBOOKS, frames), dtype=torch.int64)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        frames = codes.shape[-1]
        t = torch.arange(frames * FRAME_LENGTH, dtype=torch.float32) / SAMPLE_RATE
        wave = 0.25 * torch.sin(2.0 * np.pi * 220.0 * t)
        return wave.unsqueeze(0).expand(codes.shape[0], -1)


class KernelAndPromptParityTests(unittest.TestCase):
    def test_nvfp4_dequantize_and_moe_forward_match_manual_swiglu(self):
        torch.manual_seed(7)
        num_e, inter, hidden = 3, 16, 32
        gate_codes = torch.randint(0, 16, (num_e, inter, hidden), dtype=torch.uint8)
        up_codes = torch.randint(0, 16, (num_e, inter, hidden), dtype=torch.uint8)
        down_codes = torch.randint(0, 16, (num_e, hidden, inter), dtype=torch.uint8)

        g_pack = _pack_test_nvfp4(gate_codes)
        u_pack = _pack_test_nvfp4(up_codes)
        w13_pack = torch.stack((g_pack, u_pack), dim=2).reshape(num_e, 2 * inter, hidden // 2).contiguous()

        g_sc = (torch.rand(num_e, inter, hidden // 16) + 0.2).to(torch.float8_e4m3fn)
        u_sc = (torch.rand(num_e, inter, hidden // 16) + 0.2).to(torch.float8_e4m3fn)
        w13_sc = torch.stack((g_sc, u_sc), dim=2).reshape(num_e, 2 * inter, hidden // 16).contiguous()
        w13_glob = torch.tensor([[0.02, 0.03], [0.01, 0.01], [0.04, 0.02]], dtype=torch.float32)

        w2_pack = _pack_test_nvfp4(down_codes)
        w2_sc = (torch.rand(num_e, hidden, inter // 16) + 0.2).to(torch.float8_e4m3fn)
        w2_glob = torch.tensor([0.015, 0.025, 0.02], dtype=torch.float32)

        x = torch.randn(4, hidden, dtype=torch.bfloat16)
        logits = torch.randn(4, num_e, dtype=torch.bfloat16)
        ids, weights = route_topk_renorm(logits, 2)

        actual = nvfp4_moe_forward(x, ids, weights, w13_pack, w13_sc, w13_glob, w2_pack, w2_sc, w2_glob)

        # Manual per-expert reference using separate gate and up matrices
        expected = torch.zeros((4, hidden), dtype=torch.float32)
        for b in range(4):
            for k in range(2):
                e = int(ids[b, k].item())
                gw = dequantize_nvfp4_reference(g_pack[e], g_sc[e], w13_glob[e, 0])
                uw = dequantize_nvfp4_reference(u_pack[e], u_sc[e], w13_glob[e, 1])
                dw = dequantize_nvfp4_reference(w2_pack[e], w2_sc[e], w2_glob[e])
                act = F.silu(x[b].float() @ gw.T) * (x[b].float() @ uw.T)
                expected[b] += (act @ dw.T) * weights[b, k].float()
        torch.testing.assert_close(actual.float(), expected.to(torch.bfloat16).float(), atol=1e-3, rtol=1e-2)

    def test_block_fp8_moe_forward_matches_dequantized_reference(self):
        torch.manual_seed(11)
        num_e, inter, hidden = 2, 128, 128
        gate_w = torch.randn(num_e, inter, hidden).clamp(-2, 2).to(torch.float8_e4m3fn)
        up_w = torch.randn(num_e, inter, hidden).clamp(-2, 2).to(torch.float8_e4m3fn)
        down_w = torch.randn(num_e, hidden, inter).clamp(-2, 2).to(torch.float8_e4m3fn)
        w13_inter = torch.stack((gate_w, up_w), dim=2).reshape(num_e, 2 * inter, hidden).contiguous()
        w13_sc = torch.full((num_e, 2, 1), 0.05, dtype=torch.float32)
        w2_sc = torch.full((num_e, 1, 1), 0.04, dtype=torch.float32)

        x = torch.randn(3, hidden, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32)
        weights = torch.full((3, 2), 0.5, dtype=torch.bfloat16)
        actual = fp8_moe_forward(x, ids, weights, w13_inter, w13_sc, down_w, w2_sc)

        expected = torch.zeros((3, hidden), dtype=torch.float32)
        for b in range(3):
            for k in range(2):
                e = int(ids[b, k].item())
                gw = dequantize_block_fp8_reference(gate_w[e], w13_sc[e, 0:1])
                uw = dequantize_block_fp8_reference(up_w[e], w13_sc[e, 1:2])
                dw = dequantize_block_fp8_reference(down_w[e], w2_sc[e])
                expected[b] += ((F.silu(x[b].float() @ gw.T) * (x[b].float() @ uw.T)) @ dw.T) * 0.5
        torch.testing.assert_close(actual.float(), expected.to(torch.bfloat16).float(), atol=2e-3, rtol=2e-2)

    def test_gdn_prefill_matches_step_by_step_decode_and_updates_states_identically(self):
        torch.manual_seed(19)
        hq, hv, d = 2, 4, 16
        conv_dim = 2 * hq * d + hv * d
        seq_len = 7
        qkv = torch.randn(seq_len, conv_dim, dtype=torch.bfloat16)
        z = torch.randn(seq_len, hv * d, dtype=torch.bfloat16)
        b_in = torch.randn(seq_len, hv, dtype=torch.bfloat16)
        a_in = torch.randn(seq_len, hv, dtype=torch.bfloat16)
        conv_w = (torch.randn(conv_dim, 4) * 0.2).to(torch.bfloat16)
        g_decay = -torch.rand(hv, dtype=torch.float32) - 0.1
        dt_bias = torch.randn(hv, dtype=torch.float32) * 0.1
        norm_w = torch.ones(d, dtype=torch.bfloat16)

        conv_pre = torch.zeros((2, conv_dim, 3), dtype=torch.bfloat16)
        rec_pre = torch.zeros((2, hv, d, d), dtype=torch.float32)
        out_pre = gdn_prefill_slot(
            qkv, z, b_in, a_in, conv_pre, rec_pre, 1, conv_w, g_decay, dt_bias, norm_w,
            num_key_heads=hq, num_value_heads=hv, head_dim=d,
        )

        conv_step = torch.zeros((2, conv_dim, 3), dtype=torch.bfloat16)
        rec_step = torch.zeros((2, hv, d, d), dtype=torch.float32)
        slot_ids = torch.tensor([1], dtype=torch.int32)
        step_outs = [
            gdn_decode_step(
                qkv[t : t + 1], z[t : t + 1], b_in[t : t + 1], a_in[t : t + 1],
                conv_step, rec_step, slot_ids, conv_w, g_decay, dt_bias, norm_w,
                num_key_heads=hq, num_value_heads=hv, head_dim=d,
            )[0]
            for t in range(seq_len)
        ]
        out_step = torch.stack(step_outs, dim=0)
        torch.testing.assert_close(out_pre.float(), out_step.float(), atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(conv_pre[1], conv_step[1])
        torch.testing.assert_close(rec_pre[1], rec_step[1], atol=1e-4, rtol=1e-4)

        # Verify multi-row B=4 decode with non-contiguous `.split()` views from fused `in_proj_all`
        fused = torch.cat((qkv[:4], z[:4], b_in[:4], a_in[:4]), dim=-1)
        qkv_s, z_s, b_s, a_s = fused.split((conv_dim, hv * d, hv, hv), dim=-1)
        self.assertFalse(qkv_s.is_contiguous())
        conv_b4 = torch.zeros((4, conv_dim, 3), dtype=torch.bfloat16)
        rec_b4 = torch.zeros((4, hv, d, d), dtype=torch.float32)
        out_b4 = gdn_decode_step(
            qkv_s, z_s, b_s, a_s, conv_b4, rec_b4, torch.arange(4, dtype=torch.int32),
            conv_w, g_decay, dt_bias, norm_w, num_key_heads=hq, num_value_heads=hv, head_dim=d,
        )
        for row_idx in range(4):
            c1 = torch.zeros((1, conv_dim, 3), dtype=torch.bfloat16)
            r1 = torch.zeros((1, hv, d, d), dtype=torch.float32)
            o1 = gdn_decode_step(
                qkv_s[row_idx : row_idx + 1].contiguous(),
                z_s[row_idx : row_idx + 1].contiguous(),
                b_s[row_idx : row_idx + 1].contiguous(),
                a_s[row_idx : row_idx + 1].contiguous(),
                c1, r1, torch.tensor([0], dtype=torch.int32),
                conv_w, g_decay, dt_bias, norm_w, num_key_heads=hq, num_value_heads=hv, head_dim=d,
            )
            torch.testing.assert_close(out_b4[row_idx].float(), o1[0].float(), atol=1e-3, rtol=1e-2)

    def test_strided_norms_and_partial_rope_match_contiguous_reference(self):
        torch.manual_seed(31)
        big = torch.randn(5, 4 * 16 + 2 * 16, dtype=torch.bfloat16)
        q_slice = big[:, : 4 * 16].view(5, 4, 16)
        k_slice = big[:, 4 * 16 :].view(5, 2, 16)
        self.assertFalse(q_slice.is_contiguous())
        w = (torch.randn(16) * 0.1).to(torch.bfloat16)
        torch.testing.assert_close(
            gemma_rms_norm(q_slice, w, 1e-6),
            gemma_rms_norm(q_slice.contiguous(), w, 1e-6),
        )
        raw_fp32 = torch.randn(5, 4, 16, dtype=torch.float32)
        gn = rms_norm_gated(raw_fp32, q_slice, w, 1e-6, out_dtype=torch.bfloat16)
        self.assertEqual(gn.dtype, torch.bfloat16)
        torch.testing.assert_close(
            gn,
            rms_norm_gated(raw_fp32, q_slice.contiguous(), w, 1e-6, out_dtype=torch.bfloat16),
        )
        cos, sin = build_rope_cache(32, 8, 10000.0, torch.device("cpu"))
        pos = torch.tensor([0, 3, 7, 11, 15], dtype=torch.int32)
        for inter in (False, True):
            torch.testing.assert_close(
                apply_partial_rope(q_slice, cos, sin, pos, 8, interleaved=inter),
                apply_partial_rope(q_slice.contiguous(), cos, sin, pos, 8, interleaved=inter),
            )
            torch.testing.assert_close(
                apply_partial_rope(k_slice, cos, sin, pos, 8, interleaved=inter),
                apply_partial_rope(k_slice.contiguous(), cos, sin, pos, 8, interleaved=inter),
            )

    def test_slot_gqa_decode_matches_sdpa_and_zeros_padded_rows(self):
        torch.manual_seed(23)
        hq, hkv, d, max_seq = 4, 2, 16, 32
        kc = torch.randn(3, hkv, max_seq, d, dtype=torch.bfloat16)
        vc = torch.randn(3, hkv, max_seq, d, dtype=torch.bfloat16)
        q = torch.randn(2, hq, d, dtype=torch.bfloat16)
        k_new = torch.randn(2, hkv, d, dtype=torch.bfloat16)
        v_new = torch.randn(2, hkv, d, dtype=torch.bfloat16)
        slots = torch.tensor([0, 2], dtype=torch.int32)
        pos = torch.tensor([5, -1], dtype=torch.int32)  # row 1 is an idle padded bucket row
        slot_kv_write_decode(kc, vc, k_new, v_new, slots, pos)
        out = slot_gqa_decode(q, kc, vc, slots, pos)

        self.assertEqual(float(out[1].abs().max().item()), 0.0)
        ref = F.scaled_dot_product_attention(
            q[0:1].transpose(0, 1).unsqueeze(0),
            kc[0, :, :6, :].unsqueeze(0),
            vc[0, :, :6, :].unsqueeze(0),
            enable_gqa=True,
        )[0, :, 0, :]
        torch.testing.assert_close(out[0].float(), ref.float(), atol=2e-3, rtol=2e-2)

    def test_ras_sampler_redraws_only_repeated_semantic_tokens(self):
        cand = torch.tensor([10, 16, 17, 18], dtype=torch.int64)  # 10=EOS, 16..18=semantic
        # Strongly peak semantic token 16 (`cand[1]`) so greedy/low-temp first draw always picks 16
        logits = torch.tensor([[0.0, 20.0, 5.0, 4.0], [20.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        ras_win = torch.full((2, RAS_WINDOW), -1, dtype=torch.int64)
        ras_win[0, -1] = 16  # repeated semantic token -> triggers RAS draw
        ras_win[1, -1] = 10  # repeated EOS token -> must NOT trigger RAS redraw; stays EOS (10)
        gen = torch.Generator().manual_seed(42)
        main, c0, is_sem = sample_semantic_ras_gpu(
            logits, cand, ras_win,
            torch.tensor([1e-5, 1e-5]),
            torch.tensor([0, 0]),
            torch.tensor([0.9, 0.9]),
            semantic_start_id=16,
            codebook_size=3,
            generator=gen,
        )
        self.assertEqual(int(main[1].item()), 10)
        self.assertFalse(bool(is_sem[1].item()))
        self.assertTrue(bool(is_sem[0].item()))
        self.assertEqual(int(c0[0].item()), int(main[0].item()) - 16)

    def test_prompt_prefix_and_suffix_normalize_leading_whitespace_around_speaker_tags(self):
        tok = _FakeTokenizer()
        codes = torch.zeros((NUM_CODEBOOKS, 3), dtype=torch.int64)
        pre1, suf1, key1 = build_prompt_prefix_and_suffix(
            "Hello world.",
            [("  <|speaker:2|> Ref text.", codes)],
            lambda s: tok.encode(s).ids,
            semantic_start_id=16,
        )
        pre2, suf2, key2 = build_prompt_prefix_and_suffix(
            "Different line, same speaker!",
            [("  <|speaker:2|> Ref text.", codes)],
            lambda s: tok.encode(s).ids,
            semantic_start_id=16,
        )
        self.assertEqual(key1, key2)
        self.assertTrue(torch.equal(pre1, pre2))
        self.assertFalse(torch.equal(suf1, suf2))
        # Audio frames sit inside prefix with semantic_start_id offset in column 0
        self.assertTrue((pre1[:, 0] == 16).any())


class EngineBulkLoaderAndHttpAppTests(unittest.TestCase):
    def test_contiguous_slab_and_fallback_loaders_produce_identical_weights_and_prefix_cache_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_contig = _build_synthetic_nvfp4_checkpoint(root / "contig", contiguous_experts=True)
            dir_split = _build_synthetic_nvfp4_checkpoint(root / "split", contiguous_experts=False)
            self.assertTrue(is_complete_drama3_dir(dir_contig))
            self.assertEqual(resolve_cached_drama3_dir(dir_contig), dir_contig.resolve())

            with patch("tokenizers.Tokenizer.from_file", return_value=_FakeTokenizer()):
                eng_a = Drama3NativeEngine.load(dir_contig, device="cpu", max_streams=4, max_seq_len=256, load_codec=False, capture_graphs=False, start_worker=False)
                eng_b = Drama3NativeEngine.load(dir_split, device="cpu", max_streams=4, max_seq_len=256, load_codec=False, capture_graphs=False, start_worker=False)
            eng_a.codec = _FakeCodec()
            eng_b.codec = _FakeCodec()
            eng_a.ref_cache = ReferenceCodesCache(root / "ref_cache")

            # Audio head sliced strictly to 1 + codebook_size = 17 rows (instead of full 64 vocab rows)
            self.assertEqual(tuple(eng_a.audio_head.shape), (17, 32))
            for la, lb in zip(eng_a.backbone_layers, eng_b.backbone_layers):
                torch.testing.assert_close(la.w13_packed, lb.w13_packed)
                torch.testing.assert_close(la.w13_scale.float(), lb.w13_scale.float())
                torch.testing.assert_close(la.w2_packed, lb.w2_packed)

            # Verify VoicePrefixCache hit produces identical hidden state and KV caches as cold prefill
            ref_codes = torch.ones((NUM_CODEBOOKS, 4), dtype=torch.int64)
            from h3_app.drama3.serving.drama3_engine import _SpeechJob

            job1 = _SpeechJob("First line.", [("Ref transcript.", ref_codes)], 8, 1.0, 0.9, 0, 123, concurrent.futures.Future())
            job2 = _SpeechJob("Second line.", [("Ref transcript.", ref_codes)], 8, 1.0, 0.9, 0, 123, concurrent.futures.Future())
            eng_a._admit_job(0, job1)  # populates _prefix_cache
            self.assertEqual(len(eng_a._prefix_cache), 1)
            cached_slot = eng_a._admit_job(1, job2)  # hits _prefix_cache

            eng_b.prefix_cache_entries = 0
            uncached_slot = eng_b._admit_job(0, job2)
            torch.testing.assert_close(cached_slot.hidden.float(), uncached_slot.hidden.float(), atol=1e-3, rtol=1e-2)
            self.assertEqual(cached_slot.pos, uncached_slot.pos)

            # Parallel multi-stream synthesis + seeded determinism + HTTP API
            eng_a.start()
            self.addCleanup(eng_a.stop)
            codes_s1 = eng_a.generate_codes(text="Seeded take.", references=[("Ref.", ref_codes)], max_new_tokens=6, seed=99)
            codes_s2 = eng_a.generate_codes(text="Seeded take.", references=[("Ref.", ref_codes)], max_new_tokens=6, seed=99)
            self.assertTrue(torch.equal(codes_s1, codes_s2))

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(eng_a.generate_codes, text=f"Line {i}.", references=[("Ref.", ref_codes)], max_new_tokens=5)
                    for i in range(4)
                ]
                batch_codes = [f.result(timeout=30) for f in futs]
            self.assertEqual(len(batch_codes), 4)

            media_dir = root / "media"
            media_dir.mkdir()
            ref_wav = media_dir / "voice.wav"
            ref_wav.write_bytes(encode_float32_wav(np.ones(4410, dtype=np.float32) * 0.1, SAMPLE_RATE))
            outside_wav = root / "outside.wav"
            outside_wav.write_bytes(ref_wav.read_bytes())

            app = build_drama3_app(eng_a, model_id=DEFAULT_DRAMA3_NATIVE_MODEL, allowed_media_dir=media_dir)
            client = TestClient(app)
            health_json = client.get("/health").json()
            self.assertEqual(health_json["quantization"], "nvfp4")
            self.assertIn("active_streams", health_json)
            self.assertIn("prefix_cache_size", health_json)
            self.assertEqual(client.get("/v1/models").json()["data"][0]["id"], DEFAULT_DRAMA3_NATIVE_MODEL)

            # Queue overload backpressure returns HTTP 503 with Retry-After
            with patch.object(eng_a, "synthesize_wav", side_effect=EngineOverloadedError("queue full")):
                busy_res = client.post("/v1/audio/speech", json={"input": "Busy."})
                self.assertEqual(busy_res.status_code, 503)
                self.assertEqual(busy_res.headers.get("retry-after"), "2")

            # Pre-cancelled job aborts cleanly without hanging or leaking slots
            cancel_ev = concurrent.futures.Future()  # unused dummy; test threading.Event cancellation
            del cancel_ev
            import threading as _th
            pre_cancel = _th.Event()
            pre_cancel.set()
            self.assertEqual(eng_a.synthesize_wav(text="Aborted.", max_new_tokens=6, cancel_event=pre_cancel), b"")

            # Reject audio_path escaping allowed_media_dir
            escaped = client.post("/v1/audio/speech", json={
                "input": "Hello.",
                "references": [{"audio_path": str(outside_wav), "text": "Ref."}],
                "max_new_tokens": 4,
            })
            self.assertEqual(escaped.status_code, 400)
            self.assertIn("outside allowed_media_dir", escaped.text)

            # Valid staged audio_path & base64 inline reference
            with patch.object(eng_a, "generate_codes", return_value=torch.ones((NUM_CODEBOOKS, 3), dtype=torch.int64)):
                ok_res = client.post("/v1/audio/speech", json={
                    "input": "Hello world.",
                    "references": [{"audio_path": str(ref_wav), "text": "Ref."}],
                    "max_new_tokens": 6,
                    "seed": 77,
                })
                self.assertEqual(ok_res.status_code, 200)
                self.assertEqual(ok_res.content[:4], b"RIFF")

                b64_res = client.post("/v1/audio/speech", json={
                    "input": "Inline ref.",
                    "references": [{"audio": base64.b64encode(ref_wav.read_bytes()).decode("ascii"), "text": "Ref."}],
                    "response_format": "pcm",
                })
                self.assertEqual(b64_res.status_code, 200)
                self.assertGreater(len(b64_res.content), 0)

            # Empty generation surfaces HTTP 500 with NO_AUDIO_FRAMES for automatic best_take retry
            with patch.object(eng_a, "generate_codes", return_value=torch.zeros((NUM_CODEBOOKS, 0), dtype=torch.int64)):
                empty_res = client.post("/v1/audio/speech", json={"input": "Silent."})
                self.assertEqual(empty_res.status_code, 500)
                self.assertIn(NO_AUDIO_FRAMES, empty_res.text)

    def test_fold_codec_weight_norm_and_reference_codes_cache_persistence(self):
        v = torch.tensor([[[3.0, 4.0]]], dtype=torch.float32)
        g = torch.tensor([[[10.0]]], dtype=torch.float32)
        folded = fold_codec_weight_norm({
            "conv.weight_g": g,
            "conv.weight_v": v,
            "attn.freqs_cis": torch.ones(4),
            "alpha": torch.tensor([1.0]),
        })
        self.assertNotIn("attn.freqs_cis", folded)
        torch.testing.assert_close(folded["conv.weight"], torch.tensor([[[6.0, 8.0]]]))

        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "refs"
            c1 = ReferenceCodesCache(cdir, max_entries=2)
            codes = torch.arange(30, dtype=torch.int64).view(10, 3)
            c1.put("abc123", codes)
            c2 = ReferenceCodesCache(cdir, max_entries=2)
            loaded = c2.get("abc123")
            self.assertIsNotNone(loaded)
            self.assertTrue(torch.equal(loaded, codes))


class ManagedNativeServerAndDefaultsTests(unittest.TestCase):
    def test_nvfp4_and_drama3_serve_are_global_defaults_except_l4(self):
        for profile in ("default", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=True):
                cfg = d3_config.default_drama3_settings()
                self.assertEqual(cfg.backend, d3_config.BACKEND_DRAMA3_SERVE)
                self.assertEqual(cfg.native_checkpoint, "nvfp4")
                self.assertEqual(cfg.sglang_checkpoint, "nvfp4")
                self.assertIn(DRAMA3_NVFP4_HF_REPO, cfg.active_model_label)
        with patch.dict(os.environ, {"H3_GPU_PROFILE": "l4"}, clear=True):
            l4_cfg = d3_config.default_drama3_settings()
            self.assertEqual(l4_cfg.backend, d3_config.BACKEND_COMFYUI)
            self.assertEqual(l4_cfg.native_checkpoint, "nvfp4")

    def test_native_server_vram_coexistence_command_and_seed_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(script_dir=root, comfy_dir=root / "ComfyUI")
            with patch.dict(os.environ, {}, clear=True):
                ns = native_server.NativeServerSettings.from_environment(runtime)
            self.assertEqual(ns.checkpoint, "nvfp4")
            self.assertEqual(ns.pin.repo, DRAMA3_NVFP4_HF_REPO)
            self.assertEqual(ns.pin.revision, DRAMA3_NVFP4_HF_REVISION)
            self.assertEqual(ns.port, 8097)

            srv = native_server.Drama3NativeServer(ns)
            self.assertEqual(srv.startup_poll_seconds, 0.15)
            cmds = drama3_native_install_commands(Path("/opt/h3/drama3-serve"))
            self.assertIn("--managed-python", cmds[0])
            self.assertIn("Python.h", cmds[-1][-1])
            srv.running = lambda: True
            # 28.5 GiB footprint on a 95.6 GiB RTX PRO 6000 leaves ~65 GiB (>48 GiB) so image jobs don't evict it!
            with patch.object(server, "gpu_memory", return_value=(60 * 1024, 97887, "")):
                self.assertTrue(srv.leaves_image_room())

            cmd = srv.command()
            self.assertIn("--model-id", cmd)
            self.assertEqual(cmd[cmd.index("--model-id") + 1], DRAMA3_NVFP4_HF_REPO)
            payload = srv.payload(
                text="要去银行{yin2 hang2}。",
                reference=root / "ref.wav",
                transcript="Ref.",
                max_new_tokens=512,
                sampling={"temperature": 0.9, "top_p": 0.9, "top_k": 0, "seed": 42},
            )
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["top_k"], 0)
            self.assertIn("<|phoneme_start|>yin2<|phoneme_end|>", payload["input"])

    def test_line_speaker_and_generate_route_to_drama3_serve_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(
                script_dir=root,
                comfy_dir=root / "ComfyUI",
                input_dir=root / "input",
                output_dir=root / "output",
                outputs_dir=root / "outputs",
            )
            fake_native = MagicMock()
            fake_native.label = "drama3-serve"
            fake_native.take_engine_id = "drama3_serve:nvfp4"
            with patch.dict(os.environ, {}, clear=True), \
                    patch.object(speech, "shared_native_server", return_value=fake_native), \
                    patch.object(generate, "shared_native_server", return_value=fake_native):
                spk = speech.LineSpeaker(runtime)
                self.assertIs(spk.server, fake_native)
                self.assertEqual(spk.take_engine_id, "drama3_serve:nvfp4")
                cfg, settings, srv, lbl = generate._resolve_backend(runtime)
                self.assertEqual(cfg.backend, "drama3_serve")
                self.assertIsInstance(settings, native_server.NativeServerSettings)
                self.assertIs(srv, fake_native)
                self.assertEqual(lbl, "drama3-serve")

    def test_modal_persistent_volume_cache_tiering_compiler_env_and_snapshot_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vol = root / "modal_data"
            runtime = SimpleNamespace(script_dir=root / "opt_h3", comfy_dir=root / "opt_h3" / "ComfyUI")
            (runtime.script_dir).mkdir(parents=True, exist_ok=True)
            modal_env = {
                "H3_DRAMA3_NATIVE_DATA": str(vol / "drama3-serving"),
                "H3_DRAMA3_MODELS": str(vol / "models" / "drama3_serving"),
                "H3_DRAMA3_CACHE": str(vol / "models" / "drama3_cache"),
                "H3_GPU_PROFILE": "h100",
            }
            with patch.dict(os.environ, modal_env, clear=True):
                ns_h100 = native_server.NativeServerSettings.from_environment(runtime)
                self.assertEqual(ns_h100.cache_dir, vol / "models" / "drama3_cache")
                self.assertEqual(ns_h100.compile_cache_dir, vol / "models" / "drama3_cache" / "h100")
                srv_h100 = native_server.Drama3NativeServer(ns_h100)
                with patch.object(native_server.worker_env, "compiler_env", return_value={"CC": "gcc", "CXX": "g++"}):
                    senv = srv_h100.server_env()
                self.assertEqual(senv["CC"], "gcc")
                self.assertEqual(senv["CXX"], "g++")
                self.assertEqual(senv["H3_DRAMA3_CACHE"], str(vol / "models" / "drama3_cache"))
                self.assertEqual(senv["H3_DRAMA3_COMPILE_CACHE"], str(vol / "models" / "drama3_cache" / "h100"))
                self.assertEqual(senv["TRITON_CACHE_DIR"], str(vol / "models" / "drama3_cache" / "h100" / "triton"))
                self.assertEqual(senv["CUDA_CACHE_PATH"], str(vol / "models" / "drama3_cache" / "h100" / "cuda"))
                self.assertEqual(senv["TORCHINDUCTOR_CACHE_DIR"], str(vol / "models" / "drama3_cache" / "h100" / "torchinductor"))
                self.assertEqual(senv["XDG_CACHE_HOME"], str(vol / "models" / "drama3_cache" / "h100" / "xdg"))
                self.assertTrue((vol / "models" / "drama3_cache" / "ref_codes").is_dir())
                # `--cache-dir` points at the GPU-agnostic root so `codec_folded_*.safetensors` & `ref_codes/` reuse across GPUs
                cmd = srv_h100.command()
                self.assertEqual(cmd[cmd.index("--cache-dir") + 1], str(vol / "models" / "drama3_cache"))

            with patch.dict(os.environ, {**modal_env, "H3_GPU_PROFILE": "default"}, clear=True):
                ns_def = native_server.NativeServerSettings.from_environment(runtime)
                self.assertEqual(ns_def.cache_dir, ns_h100.cache_dir)
                self.assertEqual(ns_def.compile_cache_dir, vol / "models" / "drama3_cache")

            # Verify SNAPSHOT_CAPTURE skips `checkpoint.prepare_helper` during Modal snapshot capture
            server.SNAPSHOT_CAPTURE.set()
            try:
                fake_popen = MagicMock()
                with patch.object(native_server.checkpoint, "prepare_helper") as prep_mock, \
                        patch.object(native_server.subprocess, "Popen", return_value=fake_popen):
                    srv_h100._start()
                    srv_h100.process = None
                    if srv_h100._log is not None:
                        srv_h100._log.close()
                        srv_h100._log = None
                prep_mock.assert_not_called()
            finally:
                server.SNAPSHOT_CAPTURE.clear()

    def test_folded_codec_cache_is_mtime_and_path_independent_and_fuse_flock_safe(self):
        import errno
        import sys as _sys
        from h3_app.drama3.serving.drama3_codec import ensure_folded_codec_safetensors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "mount_a"
            dir_b = root / "mount_b"
            cache_dir = root / "persistent_cache"
            dir_a.mkdir()
            dir_b.mkdir()
            raw = {
                "conv.weight_g": torch.tensor([[[2.0]], [[4.0]]]),
                "conv.weight_v": torch.tensor([[[1.0, 0.0]], [[0.0, 3.0]]]),
            }
            pth_a = dir_a / "codec.pth"
            pth_b = dir_b / "codec.pth"
            torch.save(raw, pth_a)
            pth_b.write_bytes(pth_a.read_bytes())
            os.utime(pth_b, (1_700_000_000, 1_700_000_000))

            # Simulate Modal FUSE volume returning ENOSYS from `fcntl.flock`
            fake_fcntl = SimpleNamespace(
                LOCK_EX=2,
                flock=MagicMock(side_effect=OSError(errno.ENOSYS, "Function not implemented")),
            )
            with patch.dict(_sys.modules, {"fcntl": fake_fcntl}), \
                    patch("torch.load", wraps=torch.load) as load_spy:
                folded_a = ensure_folded_codec_safetensors(pth_a, cache_dir)
                self.assertEqual(load_spy.call_count, 1)
                # Different mount directory AND shifted mtime must still hit the cached `.safetensors`!
                folded_b = ensure_folded_codec_safetensors(pth_b, cache_dir)
                self.assertEqual(folded_a, folded_b)
                self.assertEqual(load_spy.call_count, 1)

    def test_cold_prefetcher_skips_stale_python_manifest_and_ensure_model_commits_volume(self):
        from h3_app.drama3.serving.drama3_native import Drama3ColdPrefetcher, HOT_FILES_MANIFEST

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = _build_synthetic_nvfp4_checkpoint(root / "ckpt")
            shared_cache = root / "drama3_cache"
            compile_cache = shared_cache / "h100"
            (shared_cache / "ref_codes").mkdir(parents=True)
            compile_cache.mkdir(parents=True)
            ref_pt = shared_cache / "ref_codes" / "voice1.pt"
            ref_pt.write_bytes(b"pt")
            stale_so = root / "stale_lib.so"
            stale_so.write_bytes(b"so")
            (compile_cache / HOT_FILES_MANIFEST).write_text(
                json.dumps({"version": 1, "python": "/nonexistent/old/python", "files": [[str(stale_so), 2]]}),
                encoding="utf-8",
            )
            pf = Drama3ColdPrefetcher(ckpt, shared_cache, compile_cache_dir=compile_cache, stage1_workers=2, stage2_workers=1)
            pf.stop()
            # Ensure `ensure_model` calls `persist_caches()` after writing `.h3-complete`
            runtime = SimpleNamespace(script_dir=root, comfy_dir=root / "ComfyUI")
            ns = native_server.NativeServerSettings.from_environment(runtime)
            with patch("huggingface_hub.snapshot_download") as dl_mock, \
                    patch("h3_models.hub_snapshot_bytes", return_value=1024), \
                    patch.object(server, "persist_caches") as persist_spy:
                dl_mock.side_effect = lambda repo, revision, local_dir, token=None: Path(local_dir).mkdir(parents=True, exist_ok=True)
                target = server.ensure_model(ns, log=lambda _m: None)
            self.assertTrue((target / ".h3-complete").is_file())
            persist_spy.assert_called_once()

    def test_venv_symlink_preserved_modal_skips_checkpoint_helper_and_row_slice_loader(self):
        from h3_app.drama3.serving.drama3_engine import Drama3BulkLoader
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Verify `resolve_drama3_native_python` preserves venv symlinks (`abspath`, never `.resolve()`)
            #    and places any Modal fallback venv under persistent `data_dir / "venv"`.
            fake_exe = str(root / "venv" / "bin" / "python")
            with patch.object(native_server, "is_cpu_only", return_value=False), \
                    patch.object(native_server.sys, "platform", "linux"), \
                    patch.object(native_server.sys, "executable", fake_exe), \
                    patch.object(native_server, "_python_supports_drama3_native", return_value=True):
                chosen = native_server.resolve_drama3_native_python(root / "opt_h3", root / "data_d3")
                self.assertEqual(str(chosen), os.path.abspath(fake_exe))

            with patch.dict(os.environ, {"H3_MODAL_COMMIT_VOLUME": "minimax-h3-data"}, clear=False), \
                    patch.object(native_server, "is_cpu_only", return_value=False), \
                    patch.object(native_server.sys, "platform", "linux"), \
                    patch.object(native_server, "_python_supports_drama3_native", return_value=False), \
                    patch.object(native_server.worker_env, "prepare_venv", return_value=root / "data_d3/venv/bin/python") as pv_mock:
                native_server.resolve_drama3_native_python(root / "opt_h3", root / "data_d3")
                self.assertEqual(pv_mock.call_args.args[0], Path(os.path.abspath(root / "data_d3" / "venv")))

            # 2. Verify Modal containers skip `checkpoint.prepare_helper` even outside SNAPSHOT_CAPTURE
            runtime = SimpleNamespace(script_dir=root / "opt_h3", comfy_dir=root / "opt_h3" / "ComfyUI")
            (runtime.script_dir).mkdir(parents=True, exist_ok=True)
            with patch.dict(os.environ, {"H3_MODAL_COMMIT_VOLUME": "minimax-h3-data"}, clear=False):
                ns = native_server.NativeServerSettings.from_environment(runtime)
                srv = native_server.Drama3NativeServer(ns)
                with patch.object(native_server.checkpoint, "prepare_helper") as prep_mock, \
                        patch.object(native_server.subprocess, "Popen", return_value=MagicMock()):
                    srv._start()
                    srv.process = None
                    if srv._log is not None:
                        srv._log.close()
                        srv._log = None
                prep_mock.assert_not_called()

            # 3. Verify `load_row_slices_2d` & `load_f32_scalars_cpu` match exact tensor values
            st_path = root / "slice_test.safetensors"
            mat = torch.arange(100 * 16, dtype=torch.float32).reshape(100, 16).to(torch.bfloat16)
            save_file(
                {
                    "lm_head.weight": mat,
                    "s0": torch.tensor(1.25, dtype=torch.float32),
                    "s1": torch.tensor(-3.5, dtype=torch.float32),
                },
                str(st_path),
            )
            bulk = Drama3BulkLoader(torch.device("cpu"), chunk_bytes=4096, readers=4, slots=4)
            try:
                scalars = bulk.load_f32_scalars_cpu(st_path, ["s1", "s0"])
                self.assertAlmostEqual(scalars["s0"], 1.25, places=6)
                self.assertAlmostEqual(scalars["s1"], -3.5, places=6)
                sliced = bulk.load_row_slices_2d(st_path, "lm_head.weight", [(3, 4), (20, 36)], out_dtype=torch.bfloat16)
                expected = torch.cat((mat[3:4], mat[20:36]), dim=0)
                torch.testing.assert_close(sliced, expected)
            finally:
                bulk.close()


if __name__ == "__main__":
    unittest.main()
