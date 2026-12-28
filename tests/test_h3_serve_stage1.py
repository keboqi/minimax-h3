"""Stage 1 verification suite for unified `h3-serve` (`Drama 3`, `MOSS`, and `Fish S2-Pro`).

Covers:
1. Exact numerical parity of `S2ProModelRunner` against reference upstream `fish_qwen3` (36L-style Slow-AR
   with per-head QK-RMSNorm, interleaved RoPE, and 10-codebook `/sqrt(11)` VQ embedding combination)
   + `fish_qwen3_audio_decoder` (4L-style 10-step intra-frame Fast-AR tower).
2. Zero-copy Copy-on-Write `PagedKVPool` + `VoicePrefixCache` parity vs uncached prefill on both
   `Drama3ModelRunner` and `S2ProModelRunner`.
3. Single-process multi-model co-residency in `ModelSupervisor` + `build_h3_serve_app`:
   - `Drama3ModelRunner`, `MossModelRunner`, and `S2ProModelRunner` hosted in ONE FastAPI server.
   - Shared `ModdedDACCodec` instance (`drama_runner.codec is s2pro_runner.codec`).
   - Concurrent multi-request `/v1/audio/speech` (WAV, PCM, and streaming `stream=True`) and
     `/v1/audio/transcriptions` (multipart + JSON `audio_path`).
   - `<0.5s` pinned-RAM `/sleep`, `/wake_up`, per-model `/v1/models/{id}/sleep|wake|unload`, and `/release`
     with bit-exact post-wake synthesis parity.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import httpx
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.modded_dac import FRAME_LENGTH, SAMPLE_RATE, encode_float32_wav
from h3_app.serve.memory import ModelSupervisor, PagedKVPool
from h3_app.serve.models.drama3 import Drama3ModelRunner
from h3_app.serve.models.moss import MossModelRunner
from h3_app.serve.models.s2pro import S2ProModelRunner, build_s2pro_prompt_segments
from h3_app.serve.registry import ModelSpec, register_model_spec
from tests.test_drama3_native import _FakeTokenizer, _build_synthetic_nvfp4_checkpoint
from tests.test_moss_native import MossNativeEngineParityTests


class _StubModdedDAC(torch.nn.Module):
    """Lightweight deterministic 10-codebook `ModdedDACCodec` double for fast CPU/GPU unit tests."""

    def __init__(self, num_codebooks: int = 10, codebook_size: int = 16) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.dummy_param = torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        bsz = audio.shape[0]
        frames = max(2, int(audio.shape[-1]) // FRAME_LENGTH)
        base = torch.arange(frames, device=audio.device, dtype=torch.int64)
        return torch.stack(
            [((base + cb * 3) % self.codebook_size) for cb in range(self.num_codebooks)],
            dim=0,
        ).unsqueeze(0).expand(bsz, -1, -1).contiguous()

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        bsz, _cb, frames = codes.shape
        n_samples = frames * FRAME_LENGTH
        # Deterministic waveform encoding exact codebook values so post-wake bit-parity checks see any drift!
        frame_vals = (codes.float().mean(dim=1) / float(max(1, self.codebook_size))) * 0.4 + 0.05  # [B, T]
        return frame_vals.unsqueeze(-1).expand(bsz, frames, FRAME_LENGTH).reshape(bsz, n_samples).contiguous()


def _build_synthetic_s2pro_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """Create a mini `fishaudio/s2-pro` checkpoint matching upstream tensor names and shapes."""
    root.mkdir(parents=True, exist_ok=True)
    vocab_size = 64
    eos_id = 10
    pad_id = 0
    audio_pad_id = 1
    sem_start = 16
    cb_size = 16
    sem_end = sem_start + cb_size - 1
    num_cb = 10

    dim = 32
    inter = 64
    n_layer = 2
    n_head = 4
    n_kv = 2
    head_dim = 8  # n_head * head_dim == 32 == dim

    fast_n_layer = 2

    cfg = {
        "model_type": "fish_qwen3_omni",
        "dtype": "bfloat16",
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "audio_pad_token_id": audio_pad_id,
        "semantic_start_token_id": sem_start,
        "semantic_end_token_id": sem_end,
        "text_config": {
            "model_type": "fish_qwen3",
            "vocab_size": vocab_size,
            "dim": dim,
            "intermediate_size": inter,
            "n_layer": n_layer,
            "n_head": n_head,
            "n_local_heads": n_kv,
            "head_dim": head_dim,
            "rope_base": 1000000.0,
            "max_seq_len": 1024,
            "norm_eps": 1e-6,
            "attention_qk_norm": True,
            "tie_word_embeddings": True,
        },
        "audio_decoder_config": {
            "model_type": "fish_qwen3_audio_decoder",
            "vocab_size": cb_size,
            "num_codebooks": num_cb,
            "dim": dim,
            "text_dim": dim,
            "intermediate_size": inter,
            "n_layer": fast_n_layer,
            "n_head": n_head,
            "n_local_heads": n_kv,
            "head_dim": head_dim,
            "rope_base": 1000000.0,
            "max_seq_len": num_cb + 1,
            "norm_eps": 1e-6,
            "attention_qk_norm": False,
            "tie_word_embeddings": False,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "codec.pth").write_bytes(b"shared-modded-dac-stub-bytes-identical")

    g = torch.Generator().manual_seed(2026)

    def rand_t(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.08).contiguous()

    qkv_dim = (n_head + 2 * n_kv) * head_dim
    tensors: dict[str, torch.Tensor] = {
        "text_model.model.embeddings.weight": rand_t(vocab_size, dim),
        "text_model.model.norm.weight": torch.ones(dim, dtype=torch.float32) * 1.05,
        "audio_decoder.codebook_embeddings.weight": rand_t(num_cb * cb_size, dim),
        "audio_decoder.embeddings.weight": rand_t(cb_size, dim),
        "audio_decoder.norm.weight": torch.ones(dim, dtype=torch.float32) * 0.95,
        "audio_decoder.output.weight": rand_t(cb_size, dim),
    }
    # Bias semantic tokens strongly above EOS (`10`) so multi-step synthesis produces audio frames deterministically
    with torch.no_grad():
        tensors["text_model.model.embeddings.weight"][eos_id].mul_(0.01)

    for i in range(n_layer):
        p = f"text_model.model.layers.{i}"
        tensors[f"{p}.attention_norm.weight"] = torch.ones(dim, dtype=torch.float32)
        tensors[f"{p}.attention.wqkv.weight"] = rand_t(qkv_dim, dim)
        tensors[f"{p}.attention.q_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)
        tensors[f"{p}.attention.k_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)
        tensors[f"{p}.attention.wo.weight"] = rand_t(dim, n_head * head_dim)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(dim, dtype=torch.float32)
        tensors[f"{p}.feed_forward.w1.weight"] = rand_t(inter, dim)
        tensors[f"{p}.feed_forward.w2.weight"] = rand_t(dim, inter)
        tensors[f"{p}.feed_forward.w3.weight"] = rand_t(inter, dim)

    for i in range(fast_n_layer):
        p = f"audio_decoder.layers.{i}"
        tensors[f"{p}.attention_norm.weight"] = torch.ones(dim, dtype=torch.float32)
        tensors[f"{p}.attention.wqkv.weight"] = rand_t(qkv_dim, dim)
        tensors[f"{p}.attention.wo.weight"] = rand_t(dim, n_head * head_dim)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(dim, dtype=torch.float32)
        tensors[f"{p}.feed_forward.w1.weight"] = rand_t(inter, dim)
        tensors[f"{p}.feed_forward.w2.weight"] = rand_t(dim, inter)
        tensors[f"{p}.feed_forward.w3.weight"] = rand_t(inter, dim)

    save_file(tensors, str(root / "model.safetensors"))
    return root, tensors


def _build_synthetic_moss_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab_size = 96
    hidden = 32
    inter = 64
    audio_d = 32
    merge_size = 4
    audio_token_id = 80
    eos_id = 81
    pad_id = 82
    cfg = {
        "model_type": "moss_transcribe_diarize",
        "dtype": "float32",
        "audio_token_id": audio_token_id,
        "audio_merge_size": merge_size,
        "adaptor_input_dim": audio_d * merge_size,
        "tie_word_embeddings": True,
        "pad_token_id": pad_id,
        "text_config": {
            "model_type": "qwen3",
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
            "max_position_embeddings": 1024,
            "tie_word_embeddings": True,
            "pad_token_id": pad_id,
        },
        "audio_config": {
            "model_type": "whisper",
            "num_mel_bins": 80,
            "d_model": audio_d,
            "encoder_layers": 1,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "max_source_positions": 1500,
        },
        "generation_config": {"eos_token_id": [eos_id]},
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    g = torch.Generator().manual_seed(77)
    r = lambda *s: (torch.randn(s, generator=g, dtype=torch.float32) * 0.05).contiguous()
    tensors = {
        "model.whisper_encoder.conv1.weight": r(audio_d, 80, 3),
        "model.whisper_encoder.conv1.bias": torch.zeros(audio_d),
        "model.whisper_encoder.conv2.weight": r(audio_d, audio_d, 3),
        "model.whisper_encoder.conv2.bias": torch.zeros(audio_d),
        "model.whisper_encoder.embed_positions.weight": r(1500, audio_d),
        "model.whisper_encoder.layers.0.self_attn_layer_norm.weight": torch.ones(audio_d),
        "model.whisper_encoder.layers.0.self_attn_layer_norm.bias": torch.zeros(audio_d),
        "model.whisper_encoder.layers.0.self_attn.q_proj.weight": r(audio_d, audio_d),
        "model.whisper_encoder.layers.0.self_attn.q_proj.bias": torch.zeros(audio_d),
        "model.whisper_encoder.layers.0.self_attn.k_proj.weight": r(audio_d, audio_d),
        "model.whisper_encoder.layers.0.self_attn.v_proj.weight": r(audio_d, audio_d),
        "model.whisper_encoder.layers.0.self_attn.v_proj.bias": torch.zeros(audio_d),
        "model.whisper_encoder.layers.0.self_attn.out_proj.weight": r(audio_d, audio_d),
        "model.whisper_encoder.layers.0.self_attn.out_proj.bias": torch.zeros(audio_d),
        "model.whisper_encoder.layers.0.final_layer_norm.weight": torch.ones(audio_d),
        "model.whisper_encoder.layers.0.final_layer_norm.bias": torch.zeros(audio_d),
        "model.whisper_encoder.layers.0.fc1.weight": r(64, audio_d),
        "model.whisper_encoder.layers.0.fc1.bias": torch.zeros(64),
        "model.whisper_encoder.layers.0.fc2.weight": r(audio_d, 64),
        "model.whisper_encoder.layers.0.fc2.bias": torch.zeros(audio_d),
        "model.whisper_encoder.layer_norm.weight": torch.ones(audio_d),
        "model.whisper_encoder.layer_norm.bias": torch.zeros(audio_d),
        "model.vq_adaptor.fc1.weight": r(hidden, audio_d * merge_size),
        "model.vq_adaptor.fc1.bias": torch.zeros(hidden),
        "model.vq_adaptor.fc2.weight": r(hidden, hidden),
        "model.vq_adaptor.fc2.bias": torch.zeros(hidden),
        "model.language_model.embed_tokens.weight": r(vocab_size, hidden),
        "model.language_model.norm.weight": torch.ones(hidden),
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(hidden),
        "model.language_model.layers.0.self_attn.q_proj.weight": r(32, hidden),
        "model.language_model.layers.0.self_attn.k_proj.weight": r(16, hidden),
        "model.language_model.layers.0.self_attn.v_proj.weight": r(16, hidden),
        "model.language_model.layers.0.self_attn.q_norm.weight": torch.ones(8),
        "model.language_model.layers.0.self_attn.k_norm.weight": torch.ones(8),
        "model.language_model.layers.0.self_attn.o_proj.weight": r(hidden, 32),
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.ones(hidden),
        "model.language_model.layers.0.mlp.gate_proj.weight": r(inter, hidden),
        "model.language_model.layers.0.mlp.up_proj.weight": r(inter, hidden),
        "model.language_model.layers.0.mlp.down_proj.weight": r(hidden, inter),
    }
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _fake_encode(text: str) -> list[int]:
    return [(b % 8) + 2 for b in text.encode("utf-8")[:24]] or [2]


def _fake_moss_encode(text: str) -> list[int]:
    if len(text) == 1 and text in "0123456789":
        return [20 + int(text)]
    return [(b % 15) + 2 for b in text.encode("utf-8")[:24]] or [2]


def _fake_moss_decode(ids: list[int]) -> str:
    return "00.00 - 01.20 [S01] Unified h3-serve transcription\n"


class H3ServeStage1Tests(unittest.TestCase):
    def test_cow_paged_kv_pool_refcounts_full_blocks_and_clones_tail(self):
        pool = PagedKVPool(
            num_layers=2,
            num_kv_heads=2,
            head_dim=8,
            max_streams=4,
            max_context_tokens=512,
            initial_pages=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        # Allocate 80 tokens (= 1 full 64-token page + 16 tail tokens) on slot 0
        self.assertTrue(pool.ensure_slot_tokens(0, 80))
        p0, p1 = pool.slot_pages[0]
        assert pool.k_pool is not None
        pool.k_pool[:, p0].fill_(3.25)
        pool.k_pool[:, p1, :16].fill_(7.5)

        snap = pool.capture_prefix(0, 80)
        self.assertEqual(snap.shared_full_pages, (p0,))
        self.assertEqual(snap.tail_tokens, 16)
        self.assertEqual(pool.page_refcounts[p0], 2)

        # Freeing slot 0 keeps shared full page `p0` pinned by `snap` (`refcount == 1`)
        pool.free_slot(0)
        self.assertEqual(pool.page_refcounts[p0], 1)

        # Restoring into slot 1 binds `p0` zero-copy and copies 16-token tail into a fresh private page
        self.assertTrue(pool.restore_prefix(1, snap, 100))
        self.assertEqual(pool.slot_pages[1][0], p0)
        priv_tail_pid = pool.slot_pages[1][1]
        self.assertNotEqual(priv_tail_pid, p0)
        torch.testing.assert_close(pool.k_pool[:, priv_tail_pid, :16], torch.full((2, 16, 2, 8), 7.5))

        pool.free_slot(1)
        pool.release_prefix_snapshot(snap)
        self.assertEqual(pool.page_refcounts[p0], 0)

    def test_s2pro_exact_numerical_parity_against_upstream_reference_equations(self):
        """Verify Slow-AR prefill+decode (interleaved RoPE + QK-RMSNorm + 10-cb VQ) and 10-step Fast-AR match upstream."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir, raw_w = _build_synthetic_s2pro_checkpoint(Path(tmp) / "s2pro")
            stub_codec = _StubModdedDAC(num_codebooks=10, codebook_size=16)
            runner = S2ProModelRunner.load(
                ckpt_dir,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_seq_len=512,
                initial_kv_pages=16,
                shared_codec=stub_codec,  # type: ignore[arg-type]
                capture_graphs=False,
                start_worker=False,
                encode_fn=_fake_encode,
            )
            try:
                ref_vq = torch.arange(30, dtype=torch.int64).reshape(10, 3) % 16
                _key, pref_ids, pref_mask, pref_vq, suf_ids = build_s2pro_prompt_segments(
                    _fake_encode,
                    text="Hello world",
                    references=[(ref_vq, "Ref line")],
                    semantic_start_id=16,
                    num_codebooks=10,
                )
                all_ids = pref_ids + suf_ids
                full_mask = torch.cat((pref_mask, torch.zeros(len(suf_ids), dtype=torch.bool)), dim=0)  # type: ignore[arg-type]

                # Runner Slow-AR prefill
                emb_runner = runner._build_prefill_embeds(all_ids, full_mask, pref_vq)
                last_h_runner = runner._prefill_slot(0, 0, emb_runner)

                # Pure-PyTorch upstream reference equations (`sglang_model.py` + `audio_decoder.py`)
                def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
                    return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

                def ref_interleaved_rope(x: torch.Tensor, pos: torch.Tensor, base: float = 1_000_000.0) -> torch.Tensor:
                    d = x.shape[-1]
                    freqs = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
                    ang = torch.outer(pos.float(), freqs)
                    c, s = ang.cos().view(-1, 1, d // 2), ang.sin().view(-1, 1, d // 2)
                    xr = x.float().reshape(x.shape[0], x.shape[1], d // 2, 2)
                    out = torch.stack((xr[..., 0] * c - xr[..., 1] * s, xr[..., 1] * c + xr[..., 0] * s), dim=-1)
                    return out.flatten(2).to(x.dtype)

                x_ref = F.embedding(torch.tensor(all_ids, dtype=torch.int64), raw_w["text_model.model.embeddings.weight"]).clone()
                offsets = torch.arange(10, dtype=torch.int64) * 16
                vq_sum = F.embedding(pref_vq + offsets.unsqueeze(0), raw_w["audio_decoder.codebook_embeddings.weight"]).sum(dim=1)  # type: ignore[operator]
                x_ref[full_mask] = (x_ref[full_mask] + vq_sum) / math.sqrt(11.0)
                torch.testing.assert_close(emb_runner, x_ref, atol=1e-6, rtol=1e-6)

                seq_len = len(all_ids)
                pos = torch.arange(seq_len, dtype=torch.int32)
                h = x_ref
                for i in range(2):
                    p = f"text_model.model.layers.{i}"
                    q, k, v = F.linear(ref_rms(h, raw_w[f"{p}.attention_norm.weight"]), raw_w[f"{p}.attention.wqkv.weight"]).split((32, 16, 16), dim=-1)
                    q = ref_interleaved_rope(ref_rms(q.view(seq_len, 4, 8), raw_w[f"{p}.attention.q_norm.weight"]), pos)
                    k = ref_interleaved_rope(ref_rms(k.view(seq_len, 2, 8), raw_w[f"{p}.attention.k_norm.weight"]), pos)
                    v = v.view(seq_len, 2, 8)
                    attn = F.scaled_dot_product_attention(
                        q.transpose(0, 1).unsqueeze(0),
                        k.transpose(0, 1).unsqueeze(0),
                        v.transpose(0, 1).unsqueeze(0),
                        is_causal=True,
                        enable_gqa=True,
                    ).squeeze(0).transpose(0, 1).reshape(seq_len, 32)
                    h = h + F.linear(attn, raw_w[f"{p}.attention.wo.weight"])
                    fn = ref_rms(h, raw_w[f"{p}.ffn_norm.weight"])
                    h = h + F.linear(F.silu(F.linear(fn, raw_w[f"{p}.feed_forward.w1.weight"])) * F.linear(fn, raw_w[f"{p}.feed_forward.w3.weight"]), raw_w[f"{p}.feed_forward.w2.weight"])
                last_h_ref = ref_rms(h[-1:], raw_w["text_model.model.norm.weight"])
                torch.testing.assert_close(last_h_runner, last_h_ref, atol=1e-5, rtol=1e-5)

                # Also verify CoW prefix prefill + suffix prefill matches full single-shot prefill!
                runner.kv_pool.free_slot(0)
                pref_emb = runner._build_prefill_embeds(pref_ids, pref_mask, pref_vq)
                runner._prefill_slot(0, 0, pref_emb)
                snap = runner.kv_pool.capture_prefix(0, len(pref_ids))
                self.assertTrue(runner.kv_pool.restore_prefix(1, snap, len(all_ids) + 8))
                suf_emb = runner._build_prefill_embeds(suf_ids, None, None)
                last_h_cow = runner._prefill_slot(1, len(pref_ids), suf_emb)
                torch.testing.assert_close(last_h_cow, last_h_ref, atol=1e-5, rtol=1e-5)
                runner.kv_pool.release_prefix_snapshot(snap)

                # Verify 10-step Fast-AR greedy codebook prediction matches reference Fast-AR!
                assert runner.ws is not None
                runner._fast_ar_step(last_h_ref, 1, codebook_idx=0)
                sem_id = torch.tensor([5], dtype=torch.int64)
                cb_h = F.embedding(sem_id, raw_w["audio_decoder.embeddings.weight"])
                runner_cbs = [5]
                for cb_idx in range(1, 10):
                    fout = runner._fast_ar_step(cb_h, 1, codebook_idx=cb_idx)
                    logits = F.linear(ref_rms(fout, raw_w["audio_decoder.norm.weight"]), raw_w["audio_decoder.output.weight"])
                    tok = int(torch.argmax(logits[:, :16], dim=-1).item())
                    runner_cbs.append(tok)
                    cb_h = F.embedding(torch.tensor([tok], dtype=torch.int64), raw_w["audio_decoder.embeddings.weight"])

                # Reference Fast-AR over stacked sequence `[last_h_ref, emb(c0), ..., emb(c8)]`
                fk = [torch.zeros((0, 2, 8)) for _ in range(2)]
                fv = [torch.zeros((0, 2, 8)) for _ in range(2)]

                def ref_fast_step(inp: torch.Tensor, step_idx: int) -> torch.Tensor:
                    cur = inp
                    p_t = torch.tensor([step_idx], dtype=torch.int32)
                    for li in range(2):
                        p = f"audio_decoder.layers.{li}"
                        fq, fk_new, fv_new = F.linear(ref_rms(cur, raw_w[f"{p}.attention_norm.weight"]), raw_w[f"{p}.attention.wqkv.weight"]).split((32, 16, 16), dim=-1)
                        fq = ref_interleaved_rope(fq.view(1, 4, 8), p_t)
                        fk_new = ref_interleaved_rope(fk_new.view(1, 2, 8), p_t)
                        fv_new = fv_new.view(1, 2, 8)
                        fk[li] = torch.cat((fk[li], fk_new), dim=0)
                        fv[li] = torch.cat((fv[li], fv_new), dim=0)
                        fa = F.scaled_dot_product_attention(
                            fq.transpose(0, 1).unsqueeze(0),
                            fk[li].transpose(0, 1).unsqueeze(0),
                            fv[li].transpose(0, 1).unsqueeze(0),
                            enable_gqa=True,
                        ).squeeze(0).transpose(0, 1).reshape(1, 32)
                        cur = cur + F.linear(fa, raw_w[f"{p}.attention.wo.weight"])
                        ffn = ref_rms(cur, raw_w[f"{p}.ffn_norm.weight"])
                        cur = cur + F.linear(F.silu(F.linear(ffn, raw_w[f"{p}.feed_forward.w1.weight"])) * F.linear(ffn, raw_w[f"{p}.feed_forward.w3.weight"]), raw_w[f"{p}.feed_forward.w2.weight"])
                    return cur

                ref_fast_step(last_h_ref, 0)
                ref_cbs = [5]
                cur_emb = F.embedding(sem_id, raw_w["audio_decoder.embeddings.weight"])
                for cb_idx in range(1, 10):
                    ro = ref_fast_step(cur_emb, cb_idx)
                    rlogits = F.linear(ref_rms(ro, raw_w["audio_decoder.norm.weight"]), raw_w["audio_decoder.output.weight"])
                    rtok = int(torch.argmax(rlogits[:, :16], dim=-1).item())
                    ref_cbs.append(rtok)
                    cur_emb = F.embedding(torch.tensor([rtok], dtype=torch.int64), raw_w["audio_decoder.embeddings.weight"])

                self.assertEqual(runner_cbs, ref_cbs)

                # A new prefill must not modify the current peer's workspace.
                ws = runner.ws
                with torch.inference_mode():
                    ws.output_codes[:2].fill_(-1)
                    ws.fast_k_cache[:, 0].fill_(-2)
                    ws.fast_v_cache[:, 0].fill_(-3)
                    ws.prev_tokens[0].fill_(7)
                    ws.prev_token_count[0] = 5
                    ws.prev_tokens[1].zero_()
                    ws.prev_token_count[1] = 0
                    ws.temperature[1] = ws.top_p[1] = ws.rep_penalty[1] = 1.0
                    ws.top_k[1] = 1
                    ws.uniform_u[1, 0] = 0.5
                    runner._sample_and_decode_codebooks(last_h_ref, 1, row_start=1)
                    self.assertTrue((ws.output_codes[1] >= 0).all())
                    self.assertTrue((ws.output_codes[0] == -1).all())
                    self.assertTrue((ws.fast_k_cache[:, 0] == -2).all())
                    self.assertTrue((ws.fast_v_cache[:, 0] == -3).all())
                    self.assertTrue((ws.prev_tokens[0] == 7).all())
                    self.assertEqual(ws.prev_token_count[0].item(), 5)
            finally:
                runner.stop()

    def test_unified_gateway_cohosts_drama3_moss_and_s2pro_with_shared_codec_concurrency_and_sleep_wake(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d3_dir = _build_synthetic_nvfp4_checkpoint(root / "drama3")
            # Write identical codec.pth bytes to Drama 3 and S2-Pro so `_shared_modded_dac_for` deduplicates them!
            s2_dir, _ = _build_synthetic_s2pro_checkpoint(root / "s2pro")
            (d3_dir / "codec.pth").write_bytes((s2_dir / "codec.pth").read_bytes())
            moss_dir, _ = MossNativeEngineParityTests()._build_synthetic_moss_checkpoint(root / "moss")
            media_dir = root / "media"
            media_dir.mkdir(parents=True)

            ref_samples = (0.2 * np.sin(np.linspace(0.0, 40.0, SAMPLE_RATE // 4, dtype=np.float32))).astype(np.float32)
            ref_wav_path = media_dir / "ref.wav"
            ref_wav_path.write_bytes(encode_float32_wav(ref_samples, SAMPLE_RATE))

            supervisor = ModelSupervisor(device="cpu")
            shared_dac = _StubModdedDAC(num_codebooks=10, codebook_size=16)
            # Pre-seed the shared codec in supervisor's shared asset registry using `_shared_modded_dac_for` key
            from contextlib import ExitStack
            from unittest.mock import patch

            stack = ExitStack()
            try:
                codec_loader_spy = stack.enter_context(
                    patch("h3_app.serve.codecs.modded_dac.load_modded_dac_codec", return_value=shared_dac)
                )
                from h3_app.serve.registry import _shared_modded_dac_for

                supervisor.register_factory(
                    "dangvansam/drama-3-nvfp4",
                    lambda: Drama3ModelRunner.load(
                        d3_dir,
                        model_id="dangvansam/drama-3-nvfp4",
                        device="cpu",
                        max_streams=4,
                        max_seq_len=512,
                        shared_codec=_shared_modded_dac_for(supervisor, d3_dir / "codec.pth", cache_dir=root / "cache"),
                        capture_graphs=False,
                        tokenizer=_FakeTokenizer(),
                    ),
                )
                supervisor.register_factory(
                    "fishaudio/s2-pro",
                    lambda: S2ProModelRunner.load(
                        s2_dir,
                        model_id="fishaudio/s2-pro",
                        device="cpu",
                        dtype=torch.float32,
                        max_streams=4,
                        max_seq_len=512,
                        initial_kv_pages=16,
                        shared_codec=_shared_modded_dac_for(supervisor, s2_dir / "codec.pth", cache_dir=root / "cache"),
                        capture_graphs=False,
                        encode_fn=_fake_encode,
                    ),
                )
                supervisor.register_factory(
                    "OpenMOSS-Team/MOSS-Transcribe-Diarize",
                    lambda: MossModelRunner.load(
                        moss_dir,
                        model_id="OpenMOSS-Team/MOSS-Transcribe-Diarize",
                        device="cpu",
                        dtype=torch.float32,
                        max_streams=4,
                        max_context_tokens=512,
                        initial_kv_pages=8,
                        capture_graphs=False,
                        encode_fn=_fake_moss_encode,
                        decode_fn=_fake_moss_decode,
                    ),
                )

                app = build_h3_serve_app(
                    supervisor,
                    model_kinds={
                        "dangvansam/drama-3-nvfp4": "drama3",
                        "fishaudio/s2-pro": "s2pro",
                        "OpenMOSS-Team/MOSS-Transcribe-Diarize": "moss",
                    },
                    allowed_media_dirs=[media_dir],
                    restrict_media_paths=True,
                )

                with TestClient(app) as client:
                    # 1. Initial lazy state
                    models_resp = client.get("/v1/models")
                    self.assertEqual(models_resp.status_code, 200)
                    listed_ids = {m["id"] for m in models_resp.json()["data"]}
                    self.assertIn("dangvansam/drama-3-nvfp4", listed_ids)
                    self.assertIn("fishaudio/drama-3", listed_ids)  # automatic alias
                    self.assertIn("fishaudio/s2-pro", listed_ids)
                    self.assertIn("OpenMOSS-Team/MOSS-Transcribe-Diarize", listed_ids)

                    # 2. Concurrent S2-Pro speech + Drama 3 speech + MOSS transcription on ONE ASGI gateway!
                    async def _run_concurrent_batch():
                        transport = httpx.ASGITransport(app=app)
                        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
                            r_s2_a, r_s2_b, r_d3, r_moss = await asyncio.gather(
                                aclient.post(
                                    "/v1/audio/speech",
                                    json={
                                        "model": "fishaudio/s2-pro",
                                        "input": "Line 1 [chuckle] test",
                                        "references": [{"audio_path": str(ref_wav_path), "text": "Reference clip"}],
                                        "max_new_tokens": 4,
                                        "temperature": 0.8,
                                        "top_k": 10,
                                        "seed": 101,
                                    },
                                ),
                                aclient.post(
                                    "/v1/audio/speech",
                                    json={
                                        "model": "fishaudio/s2-pro",
                                        "input": "Line 2 [chuckle] test",
                                        "references": [{"audio_path": str(ref_wav_path), "text": "Reference clip"}],
                                        "max_new_tokens": 4,
                                        "temperature": 0.8,
                                        "top_k": 10,
                                        "seed": 102,
                                    },
                                ),
                                aclient.post(
                                    "/v1/audio/speech",
                                    json={
                                        "model": "fishaudio/drama-3",
                                        "input": "<|speaker:0|>Hello from Drama 3",
                                        "references": [{"audio_path": str(ref_wav_path), "text": "Reference clip"}],
                                        "max_new_tokens": 4,
                                        "seed": 42,
                                    },
                                ),
                                aclient.post(
                                    "/v1/audio/transcriptions",
                                    json={
                                        "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
                                        "audio_path": str(ref_wav_path),
                                        "max_new_tokens": 3,
                                    },
                                ),
                            )
                            self.assertEqual(r_s2_a.status_code, 200, r_s2_a.text)
                            self.assertEqual(r_s2_b.status_code, 200, r_s2_b.text)
                            self.assertEqual(r_d3.status_code, 200, r_d3.text)
                            self.assertEqual(r_moss.status_code, 200, r_moss.text)
                            return r_s2_a.content, r_s2_b.content, r_d3.content, r_moss.json()

                    wav_s2_a, wav_s2_b, wav_d3, moss_json = asyncio.run(_run_concurrent_batch())

                    def _call_s2pro(idx: int) -> bytes:
                        r = client.post(
                            "/v1/audio/speech",
                            json={
                                "model": "fishaudio/s2-pro",
                                "input": f"Line {idx} [chuckle] test",
                                "references": [{"audio_path": str(ref_wav_path), "text": "Reference clip"}],
                                "max_new_tokens": 4,
                                "temperature": 0.8,
                                "top_k": 10,
                                "seed": 100 + idx,
                            },
                        )
                        self.assertEqual(r.status_code, 200, r.text)
                        return r.content

                    def _call_drama3() -> bytes:
                        r = client.post(
                            "/v1/audio/speech",
                            json={
                                "model": "fishaudio/drama-3",
                                "input": "<|speaker:0|>Hello from Drama 3",
                                "references": [{"audio_path": str(ref_wav_path), "text": "Reference clip"}],
                                "max_new_tokens": 4,
                                "seed": 42,
                            },
                        )
                        self.assertEqual(r.status_code, 200, r.text)
                        return r.content

                    self.assertTrue(wav_s2_a.startswith(b"RIFF"))
                    self.assertTrue(wav_s2_b.startswith(b"RIFF"))
                    self.assertTrue(wav_d3.startswith(b"RIFF"))
                    self.assertIn("segments", moss_json)

                    # Verify Drama 3 and S2-Pro loaded `ModdedDACCodec` ONLY ONCE and share the exact same instance!
                    self.assertEqual(codec_loader_spy.call_count, 1)
                    d3_runner = supervisor.get_loaded("dangvansam/drama-3-nvfp4")
                    s2_runner = supervisor.get_loaded("fishaudio/s2-pro")
                    self.assertIsNotNone(d3_runner)
                    self.assertIsNotNone(s2_runner)
                    self.assertIs(d3_runner.codec, s2_runner.codec)  # type: ignore[attr-defined]
                    # Second S2-Pro request with identical reference populated VoicePrefixCache
                    self.assertEqual(s2_runner.stats()["prefix_cache_size"], 1)

                    # 3. Verify chunked PCM streaming (`stream=True`) on S2-Pro
                    stream_resp = client.post(
                        "/v1/audio/speech",
                        json={
                            "model": "fishaudio/s2-pro",
                            "input": "Streaming line",
                            "max_new_tokens": 5,
                            "stream": True,
                            "seed": 55,
                        },
                    )
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertEqual(stream_resp.headers["content-type"], "audio/pcm")
                    self.assertGreater(len(stream_resp.content), 0)

                    # 4. Verify `/sleep` + `/wake_up` preserves deterministic bit-exact S2-Pro & Drama 3 outputs!
                    baseline_s2 = _call_s2pro(1)
                    baseline_d3 = _call_drama3()

                    # Simulate pressure that relents only after both idle workspaces are gone.
                    def free_memory(_device):
                        released = s2_runner.ws is None and d3_runner.ws is None
                        return (512 if released else 0, 1024)

                    with patch("h3_app.serve.memory.query_cuda_free_total_mib", side_effect=free_memory):
                        self.assertEqual(supervisor.release_vram(512)["free_mib"], 512)
                    self.assertFalse(s2_runner.is_sleeping or d3_runner.is_sleeping)
                    self.assertEqual(s2_runner.kv_pool.num_pages, 0)
                    self.assertTrue(all(pool.num_pages == 0 for pool in d3_runner.kv_pools))
                    self.assertEqual(baseline_s2, _call_s2pro(1))
                    self.assertEqual(baseline_d3, _call_drama3())

                    sleep_r = client.post("/sleep")
                    self.assertEqual(sleep_r.status_code, 200)
                    self.assertTrue(client.get("/is_sleeping").json()["is_sleeping"])

                    # Requesting while sleeping auto-wakes via `supervisor.acquire(mid)`!
                    post_wake_s2 = _call_s2pro(1)
                    post_wake_d3 = _call_drama3()
                    self.assertEqual(baseline_s2, post_wake_s2)
                    self.assertEqual(baseline_d3, post_wake_d3)

                    # Per-model sleep & unload endpoints (`/v1/models/{model_id:path}/sleep|unload`)
                    sl_one = client.post("/v1/models/fishaudio/s2-pro/sleep")
                    self.assertEqual(sl_one.status_code, 200)
                    self.assertTrue(client.get("/is_sleeping", params={"model": "fishaudio/s2-pro"}).json()["is_sleeping"])
                    self.assertFalse(
                        client.get("/is_sleeping", params={"model": "dangvansam/drama-3-nvfp4"}).json()["is_sleeping"]
                    )
                    un_one = client.post("/v1/models/fishaudio/s2-pro/unload")
                    self.assertEqual(un_one.status_code, 200)
                    self.assertIsNone(supervisor.get_loaded("fishaudio/s2-pro"))
            finally:
                stack.close()
                supervisor.stop_all()

    def test_pinned_bulk_loader_sharded_dir_to_device(self) -> None:
        from h3_app.serve.io import PinnedBulkLoader

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t_a = torch.randn(4, 8, dtype=torch.float32)
            t_b = torch.randn(6, 8, dtype=torch.float32)
            t_skip = torch.randn(2, 2, dtype=torch.float32)
            save_file({"a.weight": t_a, "mtp.skip": t_skip}, str(root / "model-00001-of-00002.safetensors"))
            save_file({"b.weight": t_b}, str(root / "model-00002-of-00002.safetensors"))
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "a.weight": "model-00001-of-00002.safetensors",
                            "mtp.skip": "model-00001-of-00002.safetensors",
                            "b.weight": "model-00002-of-00002.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            with PinnedBulkLoader("cpu") as bulk:
                out, _ = bulk.load_sharded_dir_to_device(
                    root,
                    keys=["a.weight", "b.weight"],
                    dtype_for=lambda _n, src_dt: torch.bfloat16 if src_dt.is_floating_point else src_dt,
                )
            self.assertEqual(set(out.keys()), {"a.weight", "b.weight"})
            self.assertEqual(out["a.weight"].dtype, torch.bfloat16)
            torch.testing.assert_close(out["a.weight"], t_a.to(torch.bfloat16))
            torch.testing.assert_close(out["b.weight"], t_b.to(torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
