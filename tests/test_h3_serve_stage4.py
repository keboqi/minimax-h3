"""Stage 4 verification suite for unified `h3-serve` (`Haru-4B` & `Haru-122B-A10B-Preview-NVFP4` Full-Duplex).

Covers:
1. Bit-exact streaming-vs-whole-clip equivalence of causal 33-state `VibeVoiceCodec` (`encode` & `decode`).
2. Numerical parity of `HaruDuplexRunner` for BOTH dense `Haru-4B` and ModelOpt NVFP4 MoE `Haru-122B-NVFP4`
   (3-stream fusion, Gemma `(1+w)` vs 1-centered `w` RMSNorm split, prefill vs step-by-step decode,
   float32 `stream_weight` `[PAD, EOP]` recompute + `eop_bias`, added `expert_bias` router with unbiased
   softmax + sigmoid-gated shared expert, `DryRepetitionState`, `HaruStreamDetokenizer`, and single-pass
   1-step `MeanFlowHead` `omega_embed(1 - 1 / guidance_scale)`).
3. Unified `h3-serve` `WS /v1/realtime?duplex=1` cross-wired dual-host podcast session (`speak_first=True`
   Host A + `speak_first=False` Host B batched concurrently via `DuplexFrameScheduler`) + byte-for-byte
   `/sleep` -> `/wake_up` restoration parity.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
from safetensors.torch import save_file
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.kernels.moe import E2M1_TABLE
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.haru import HaruDuplexRunner
from h3_app.serve.sched.duplex import DryRepetitionState, FixedFramePcmAppendBuffer, HaruStreamDetokenizer


def _pack_modelopt_nvfp4_2d(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[R, C]` (`C % 16 == 0`) into `(packed U8 [R, C//2], scale F8 [R, C//16], scale_2 F32 [])`."""
    rows, cols = w_fp32.shape
    assert cols % 16 == 0
    lut = torch.tensor(E2M1_TABLE, dtype=torch.float32)
    scale_2 = (w_fp32.abs().max() / 24.0).clamp(min=1e-4)
    blocks = w_fp32.view(rows, cols // 16, 16)
    bscale = (blocks.abs().amax(dim=-1) / (6.0 * scale_2)).clamp(min=1e-3, max=448.0).to(torch.float8_e4m3fn)
    eff = bscale.float().unsqueeze(-1) * scale_2
    normed = blocks / eff.clamp(min=1e-12)
    signs = (normed < 0).to(torch.uint8) * 8
    dists = (normed.abs().unsqueeze(-1) - lut.view(1, 1, 1, 8)).abs()
    mags = torch.argmin(dists, dim=-1).to(torch.uint8)
    codes = (signs | mags).view(rows, cols)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, bscale.contiguous(), scale_2.to(torch.float32)


_HARU_SPECS = {"<|im_start|>": 2, "<|im_end|>": 3}
_HARU_SPEC_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>")


def _fake_haru_encode(text: str) -> list[int]:
    out: list[int] = []
    pos = 0
    for m in _HARU_SPEC_RE.finditer(text):
        if m.start() > pos:
            out.extend(10 + (b % 40) for b in text[pos : m.start()].encode("utf-8"))
        out.append(_HARU_SPECS[m.group(0)])
        pos = m.end()
    if pos < len(text):
        out.extend(10 + (b % 40) for b in text[pos:].encode("utf-8"))
    return out


def _fake_haru_decode(ids: list[int]) -> str:
    return "".join(chr(97 + ((i - 10) % 26)) for i in ids if i >= 10)


def _build_synthetic_haru_checkpoint(root: Path, *, is_moe: bool = False) -> Path:
    """Create a complete mini `Haru-4B` (dense) or `Haru-122B-NVFP4` (ModelOpt NVFP4 MoE) checkpoint."""
    root.mkdir(parents=True, exist_ok=True)

    vocab = 96
    pad_id = 92
    eop_id = 91
    eos_id = 90
    hidden = 32  # divisible by 16 for NVFP4!
    n_layers = 4  # 3 linear_attention + 1 full_attention
    n_heads = 4
    n_kv = 2
    head_dim = 8  # rotary_dim = 4
    lin_kh = 2
    lin_vh = 4
    lin_hd = 8  # conv_dim = 64, val_dim = 32
    latent_dim = 8

    # Mini VibeVoiceCodec: 2 down/up stages with strides [2, 4] -> frame_samples = 8!
    # C_enc = [8, 16, 32], C_dec = [32, 16, 8]
    cfg = {
        "model_type": "haru",
        "sample_rate": 24000,
        "frame_samples": 8,
        "frame_rate": 3000.0,
        "latent_dim": latent_dim,
        "pad_token_id": pad_id,
        "eop_token_id": eop_id,
        "lm": {
            "model_type": "qwen3_5_moe_text" if is_moe else "qwen3_5_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": 64,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": lin_hd,
            "linear_value_head_dim": lin_hd,
            "linear_num_key_heads": lin_kh,
            "linear_num_value_heads": lin_vh,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000000.0},
            "tie_word_embeddings": not is_moe,
            "eos_token_id": eos_id,
            **(
                {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 16,
                    "shared_expert_intermediate_size": 16,
                }
                if is_moe
                else {}
            ),
        },
        "codec": {
            "latent_dim": latent_dim,
            "base_channels": 8,
            "ratios": [4, 2],
            "encoder_depths": [1, 1, 2],
            "decoder_depths": [2, 1, 1],
            "norm_eps": 1e-5,
            "latent_std": 0.5,
        },
        "head": {
            "hidden_size": hidden,
            "latent_dim": latent_dim,
            "num_layers": 2,
            "ffn_ratio": 2.0,
            "norm_eps": 1e-5,
            "interval_embed": 7.0,
            "num_steps": 1,
            "guidance_scale": 1.5,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(98765 if not is_moe else 54321)
    r = lambda *s: (torch.randn(s, generator=g, dtype=torch.float32) * 0.08).contiguous()

    w: dict[str, torch.Tensor] = {
        "latent_scale": torch.tensor(0.8, dtype=torch.float32),
        "latent_bias": torch.tensor(-0.1, dtype=torch.float32),
        "lm.embed_tokens.weight": r(vocab, hidden),
        "lm.norm.weight": r(hidden) * 0.1,
    }
    if is_moe:
        w["lm_head.weight"] = r(vocab, hidden)

    for pfx in ("model_audio_proj", "user_audio_proj"):
        w.update(
            {
                f"{pfx}.fc1.weight": r(hidden, latent_dim),
                f"{pfx}.fc1.bias": r(hidden),
                f"{pfx}.norm.weight": torch.ones(hidden),
                f"{pfx}.fc2.weight": r(hidden, hidden),
                f"{pfx}.fc2.bias": r(hidden),
            }
        )

    # MeanFlowHead (2 layers, ffn = 2 * hidden = 64)
    w["head.latent_proj.weight"] = r(hidden, latent_dim)
    w["head.cond_proj.weight"] = r(hidden, hidden)
    for se in ("t_embed", "dt_embed", "h_embed", "omega_embed"):
        w[f"head.{se}.fc1.weight"] = r(hidden, 256)
        w[f"head.{se}.fc2.weight"] = r(hidden, hidden)
    for hi in range(2):
        hp = f"head.layers.{hi}"
        w.update(
            {
                f"{hp}.norm.weight": torch.ones(hidden),
                f"{hp}.ada.weight": r(3 * hidden, hidden),
                f"{hp}.ffn.gate_proj.weight": r(2 * hidden, hidden),
                f"{hp}.ffn.up_proj.weight": r(2 * hidden, hidden),
                f"{hp}.ffn.down_proj.weight": r(hidden, 2 * hidden),
            }
        )
    w["head.final.ada.weight"] = r(2 * hidden, hidden)
    w["head.final.proj.weight"] = r(latent_dim, hidden)

    # VibeVoiceCodec (`C_enc = [8, 16, 32]`, `enc_strides = [2, 4]`, `C_dec = [32, 16, 8]`, `dec_strides = [4, 2]`)
    def _add_vibe_block(bp: str, ch: int) -> None:
        w.update(
            {
                f"{bp}.norm.weight": torch.ones(ch),
                f"{bp}.conv.weight": r(ch, 1, 7),
                f"{bp}.conv.bias": r(ch),
                f"{bp}.gamma": torch.full((ch,), 0.4),
                f"{bp}.ffn_norm.weight": torch.ones(ch),
                f"{bp}.fc1.weight": r(2 * ch, ch),
                f"{bp}.fc1.bias": r(2 * ch),
                f"{bp}.fc2.weight": r(ch, 2 * ch),
                f"{bp}.fc2.bias": r(ch),
                f"{bp}.ffn_gamma": torch.full((ch,), 0.4),
            }
        )

    w["codec.encoder.stem.weight"] = r(8, 1, 7)
    w["codec.encoder.stem.bias"] = r(8)
    w["codec.encoder.down.0.weight"] = r(16, 8, 4)   # stride=2
    w["codec.encoder.down.0.bias"] = r(16)
    w["codec.encoder.down.1.weight"] = r(32, 16, 8)  # stride=4
    w["codec.encoder.down.1.bias"] = r(32)
    for s_idx, (ch, depth) in enumerate(((8, 1), (16, 1), (32, 2))):
        for b_idx in range(depth):
            _add_vibe_block(f"codec.encoder.stages.{s_idx}.{b_idx}", ch)
    w["codec.encoder.head.weight"] = r(latent_dim, 32, 7)
    w["codec.encoder.head.bias"] = r(latent_dim)

    w["codec.decoder.stem.weight"] = r(32, latent_dim, 7)
    w["codec.decoder.stem.bias"] = r(32)
    w["codec.decoder.up.0.weight"] = r(32, 16, 8)  # ConvTranspose1d [C_in, C_out, 2*s], stride=4
    w["codec.decoder.up.0.bias"] = r(16)
    w["codec.decoder.up.1.weight"] = r(16, 8, 4)   # stride=2
    w["codec.decoder.up.1.bias"] = r(8)
    for s_idx, (ch, depth) in enumerate(((32, 2), (16, 1), (8, 1))):
        for b_idx in range(depth):
            _add_vibe_block(f"codec.decoder.stages.{s_idx}.{b_idx}", ch)
    w["codec.decoder.head.weight"] = r(1, 8, 7)
    w["codec.decoder.head.bias"] = r(1)

    # Backbone layers
    for li in range(n_layers):
        lp = f"lm.layers.{li}"
        w[f"{lp}.input_layernorm.weight"] = r(hidden) * 0.1
        w[f"{lp}.post_attention_layernorm.weight"] = r(hidden) * 0.1
        if li == 3:
            w[f"{lp}.self_attn.q_proj.weight"] = r(n_heads * 2 * head_dim, hidden)
            w[f"{lp}.self_attn.k_proj.weight"] = r(n_kv * head_dim, hidden)
            w[f"{lp}.self_attn.v_proj.weight"] = r(n_kv * head_dim, hidden)
            w[f"{lp}.self_attn.o_proj.weight"] = r(hidden, n_heads * head_dim)
            w[f"{lp}.self_attn.q_norm.weight"] = r(head_dim) * 0.1
            w[f"{lp}.self_attn.k_norm.weight"] = r(head_dim) * 0.1
        else:
            conv_dim = 2 * lin_kh * lin_hd + lin_vh * lin_hd
            val_dim = lin_vh * lin_hd
            w[f"{lp}.linear_attn.in_proj_qkv.weight"] = r(conv_dim, hidden)
            w[f"{lp}.linear_attn.in_proj_z.weight"] = r(val_dim, hidden)
            w[f"{lp}.linear_attn.in_proj_b.weight"] = r(lin_vh, hidden)
            w[f"{lp}.linear_attn.in_proj_a.weight"] = r(lin_vh, hidden)
            w[f"{lp}.linear_attn.conv1d.weight"] = r(conv_dim, 1, 4)
            w[f"{lp}.linear_attn.A_log"] = torch.zeros(lin_vh)
            w[f"{lp}.linear_attn.dt_bias"] = torch.zeros(lin_vh)
            w[f"{lp}.linear_attn.norm.weight"] = torch.ones(lin_hd)
            w[f"{lp}.linear_attn.out_proj.weight"] = r(hidden, val_dim)

        if not is_moe:
            w[f"{lp}.mlp.gate_proj.weight"] = r(64, hidden)
            w[f"{lp}.mlp.up_proj.weight"] = r(64, hidden)
            w[f"{lp}.mlp.down_proj.weight"] = r(hidden, 64)
        else:
            w[f"{lp}.mlp.gate.weight"] = r(4, hidden)
            w[f"{lp}.mlp.expert_bias"] = r(4) * 0.25
            w[f"{lp}.mlp.shared_expert.gate_proj.weight"] = r(16, hidden)
            w[f"{lp}.mlp.shared_expert.up_proj.weight"] = r(16, hidden)
            w[f"{lp}.mlp.shared_expert.down_proj.weight"] = r(hidden, 16)
            w[f"{lp}.mlp.shared_expert_gate.weight"] = r(1, hidden)
            for e in range(4):
                ep = f"{lp}.mlp.experts.{e}"
                for proj_name, out_r, in_c in (("gate_proj", 16, hidden), ("up_proj", 16, hidden), ("down_proj", hidden, 16)):
                    pk, sc, s2 = _pack_modelopt_nvfp4_2d(r(out_r, in_c))
                    w[f"{ep}.{proj_name}.weight"] = pk
                    w[f"{ep}.{proj_name}.weight_scale"] = sc
                    w[f"{ep}.{proj_name}.weight_scale_2"] = s2
                    w[f"{ep}.{proj_name}.input_scale"] = torch.tensor(0.05, dtype=torch.float32)

    save_file(w, str(root / "model.safetensors"))
    return root


class H3ServeStage4Tests(unittest.TestCase):
    def test_vibevoice_codec_streaming_equals_whole_clip_and_dry_detokenizer_helpers(self):
        """Verify 33-state causal `VibeVoiceCodec` whole-clip encode/decode is bit-identical to
        frame-by-frame streaming, plus `DryRepetitionState`, `HaruStreamDetokenizer`, and `FixedFramePcmAppendBuffer`."""
        # 1. FixedFramePcmAppendBuffer
        buf = FixedFramePcmAppendBuffer(frame_samples=8)
        self.assertEqual(len(buf.append(np.arange(5, dtype=np.float32))), 0)
        frames = buf.append(np.arange(5, 19, dtype=np.float32))
        self.assertEqual(len(frames), 2)
        self.assertEqual(buf.buffered_samples, 3)
        np.testing.assert_array_equal(frames[0], np.arange(8, dtype=np.float32))

        # 2. DryRepetitionState (`multiplier=0.8, base=1.75`, exempt `{90, 91, 92}`)
        dry = DryRepetitionState(exempt_ids={90, 91, 92})
        for t in (12, 15, 18, 92, 12, 15):  # 92 (PAD) is exempt and skipped -> [12, 15, 18, 12, 15]
            dry.record(t)
        logits = torch.zeros(96, dtype=torch.float32)
        dry.apply_inplace(logits)
        # Suffix `[12, 15]` of length L=2 matched before candidate `18` -> penalty = 0.8 * (1.75 ** 1) = 1.4!
        self.assertAlmostEqual(float(logits[18].item()), -0.8 * 1.75, places=5)
        self.assertEqual(float(logits[92].item()), 0.0)

        # 3. HaruStreamDetokenizer collapses silent PAD/EOP runs into a single space
        detok = HaruStreamDetokenizer(_fake_haru_decode, silent_ids={91, 92}, eos_id=90)
        self.assertEqual(detok.push(92), "")  # leading silence suppressed
        self.assertEqual(detok.push(10), "a")
        self.assertEqual(detok.push(92), " ")
        self.assertEqual(detok.push(91), "")  # consecutive silent frame emits nothing
        self.assertEqual(detok.push(11), "b")

        # 4. VibeVoiceCodec streaming vs whole-clip exact parity (`< 1e-6`)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _build_synthetic_haru_checkpoint(Path(tmp) / "haru4b", is_moe=False)
            runner = HaruDuplexRunner.load(
                ckpt,
                device="cpu",
                dtype=torch.float32,
                encode_text_fn=_fake_haru_encode,
                decode_tokens_fn=_fake_haru_decode,
            )
            try:
                codec = runner.codec
                pcm_4f = torch.sin(torch.linspace(0, 9.0, 4 * codec.frame_samples)).unsqueeze(0)  # [1, 32]
                whole_lat = codec.encode(pcm_4f)  # [1, 4, 8]

                stream_st = codec.new_state()
                part_lats = [
                    codec.encode(pcm_4f[:, f * 8 : (f + 1) * 8], state=stream_st)
                    for f in range(4)
                ]
                cat_lat = torch.cat(part_lats, dim=1)
                self.assertLess(float((whole_lat - cat_lat).abs().max().item()), 1e-6)

                whole_wav = codec.decode(whole_lat)  # [1, 32]
                part_wavs = [codec.decode(whole_lat[:, f : f + 1, :], state=stream_st) for f in range(4)]
                cat_wav = torch.cat(part_wavs, dim=1)
                self.assertLess(float((whole_wav - cat_wav).abs().max().item()), 1e-6)
            finally:
                runner.stop()

    def test_haru_4b_dense_and_122b_nvfp4_moe_prefill_vs_decode_and_meanflow_head(self):
        """Verify both `Haru-4B` (dense) and `Haru-122B-NVFP4` (ModelOpt NVFP4 MoE + `expert_bias` + shared expert)
        achieve `< 1e-5` prefill-vs-decode parity and valid 1-step `MeanFlowHead` guided outputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for is_moe in (False, True):
                ckpt = _build_synthetic_haru_checkpoint(root / ("moe" if is_moe else "dense"), is_moe=is_moe)
                runner = HaruDuplexRunner.load(
                    ckpt,
                    device="cpu",
                    dtype=torch.float32,
                    max_sessions=4,
                    max_seq_len=128,
                    encode_text_fn=_fake_haru_encode,
                    decode_tokens_fn=_fake_haru_decode,
                )
                try:
                    self.assertEqual(runner.is_moe, is_moe)
                    toks = torch.tensor([11, 14, 92, 91, 15, 19], dtype=torch.long)
                    m_lat = torch.randn(6, 8) * 0.3
                    u_lat = torch.randn(6, 8) * 0.3
                    m_mask = torch.tensor([False, False, True, True, True, True])
                    u_mask = torch.tensor([False, False, False, True, True, True])
                    x_emb = runner.embed_streams(toks, m_lat, u_lat, model_mask=m_mask, user_mask=u_mask)

                    runner.kv_pool.free_slot(0)
                    runner.recurrent_pool.reset_slot(0)
                    h_full = runner.prefill_slot(0, x_emb, start_pos=0)

                    runner.kv_pool.free_slot(1)
                    runner.recurrent_pool.reset_slot(1)
                    h_p4 = runner.prefill_slot(1, x_emb[:4], start_pos=0)
                    sl1 = torch.tensor([1], dtype=torch.int32)
                    h_d4 = runner.decode_step_batch(x_emb[4:5], slot_ids=sl1, positions=torch.tensor([4], dtype=torch.int32))
                    h_d5 = runner.decode_step_batch(x_emb[5:6], slot_ids=sl1, positions=torch.tensor([5], dtype=torch.int32))
                    self.assertLess(float((h_full - torch.cat([h_p4, h_d4, h_d5], dim=0)).abs().max().item()), 1e-5)

                    # Distilled CFG `omega_embed`: `guidance_scale=1.0` vs `1.7` produces distinct guided latents
                    noise = torch.ones((1, 8), dtype=torch.float32) * 0.25
                    z_g1 = runner.head.sample(h_d5, noise, torch.tensor([1.0]))
                    z_g17 = runner.head.sample(h_d5, noise, torch.tensor([1.7]))
                    self.assertEqual(z_g1.shape, (1, 8))
                    self.assertTrue(torch.isfinite(z_g17).all())
                    self.assertGreater(float((z_g17 - z_g1).abs().max().item()), 1e-5)
                finally:
                    runner.stop()

    def test_realtime_websocket_dual_host_crosswired_duplex_and_sleep_wake_parity(self):
        """Run a live cross-wired 2-host podcast session (`ws_a` `speak_first=True`, `ws_b` `speak_first=False`)
        over `WS /v1/realtime?duplex=1` on `Haru-122B-NVFP4` MoE, then verify `/sleep` -> `/wake_up` exact parity."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _build_synthetic_haru_checkpoint(Path(tmp) / "haru_moe", is_moe=True)
            supervisor = ModelSupervisor(device="cpu")
            supervisor.register_factory(
                "higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
                lambda: HaruDuplexRunner.load(
                    ckpt,
                    model_id="higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
                    device="cpu",
                    dtype=torch.float32,
                    max_sessions=4,
                    max_seq_len=256,
                    encode_text_fn=_fake_haru_encode,
                    decode_tokens_fn=_fake_haru_decode,
                ),
            )
            app = build_h3_serve_app(
                supervisor,
                model_kinds={"higurashi-ai/Haru-122B-A10B-Preview-NVFP4": "haru"},
            )
            ref_wav = encode_pcm16_wav(np.sin(np.linspace(0, 10.0, 64)).astype(np.float32) * 0.3, 24000)
            ref_uri = "data:audio/wav;base64," + base64.b64encode(ref_wav).decode("ascii")

            def _read_until_audio(ws) -> tuple[bytes, str]:
                tx_parts: list[str] = []
                for _ in range(16):
                    ev = json.loads(ws.receive_text())
                    et = ev.get("type")
                    if et == "response.output_audio_transcript.delta":
                        tx_parts.append(ev.get("delta", ""))
                    elif et == "response.output_audio.delta":
                        return base64.b64decode(ev["delta"]), "".join(tx_parts)
                    elif et == "error":
                        raise AssertionError(f"WS error: {ev}")
                raise AssertionError("Did not receive response.output_audio.delta")

            try:
                with TestClient(app) as client:
                    # 1. Dual-host cross-wired session (`ws_a` + `ws_b` stepped concurrently!)
                    with (
                        client.websocket_connect("/v1/realtime?duplex=1") as ws_a,
                        client.websocket_connect("/v1/realtime?duplex=1") as ws_b,
                    ):
                        ws_a.send_text(
                            json.dumps(
                                {
                                    "type": "session.update",
                                    "session": {
                                        "instructions": "Name: Alex.",
                                        "ref_audio": ref_uri,
                                        "temperature": 0.7,
                                        "extra_body": {
                                            "guidance_scale": 1.6,
                                            "speak_first": True,
                                            "eop_bias": 0.05,
                                            "seed": 42,
                                        },
                                    },
                                }
                            )
                        )
                        ws_b.send_text(
                            json.dumps(
                                {
                                    "type": "session.update",
                                    "session": {
                                        "instructions": "Name: Maya.",
                                        "ref_audio": ref_uri,
                                        "temperature": 0.7,
                                        "extra_body": {
                                            "guidance_scale": 1.6,
                                            "speak_first": False,
                                            "eop_bias": 0.05,
                                            "seed": 99,
                                        },
                                    },
                                }
                            )
                        )
                        for ws in (ws_a, ws_b):
                            self.assertEqual(json.loads(ws.receive_text())["type"], "session.created")
                            self.assertEqual(json.loads(ws.receive_text())["type"], "session.updated")

                        silence_b64 = base64.b64encode(np.zeros(8, dtype="<f4").tobytes()).decode("ascii")
                        ws_a.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": silence_b64}))
                        ws_b.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": silence_b64}))
                        pcm_a0, tx_a0 = _read_until_audio(ws_a)
                        pcm_b0, _ = _read_until_audio(ws_b)
                        # `speak_first=True` forces Host A's Frame 0 to emit a real non-silent text token!
                        self.assertTrue(len(tx_a0.strip()) >= 1)
                        self.assertEqual(len(pcm_a0), 8 * 2)  # 8 int16 samples = 16 bytes
                        self.assertEqual(len(pcm_b0), 8 * 2)

                        # Cross-wire 3 live ticks concurrently across threads so `DuplexFrameScheduler` batches `B=2`!
                        last_a, last_b = pcm_a0, pcm_b0
                        trace_a_before: list[bytes] = [pcm_a0]
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            for _ in range(3):
                                feed_to_a = (np.frombuffer(last_b, dtype="<i2").astype("<f4") / 32768.0).tobytes()
                                feed_to_b = (np.frombuffer(last_a, dtype="<i2").astype("<f4") / 32768.0).tobytes()

                                def _step_one(sock, b64_f):
                                    sock.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": b64_f}))
                                    return _read_until_audio(sock)

                                fa = pool.submit(_step_one, ws_a, base64.b64encode(feed_to_a).decode("ascii"))
                                fb = pool.submit(_step_one, ws_b, base64.b64encode(feed_to_b).decode("ascii"))
                                (last_a, _), (last_b, _) = fa.result(), fb.result()
                                trace_a_before.append(last_a)

                        ws_a.send_text(json.dumps({"type": "session.close"}))
                        ws_b.send_text(json.dumps({"type": "session.close"}))
                        self.assertEqual(json.loads(ws_a.receive_text())["type"], "session.closed")
                        self.assertEqual(json.loads(ws_b.receive_text())["type"], "session.closed")

                    # 2. `/sleep` -> `/wake_up` deterministic bit-exact parity!
                    self.assertEqual(client.post("/sleep").status_code, 200)
                    self.assertTrue(client.get("/is_sleeping").json()["is_sleeping"])

                    with client.websocket_connect("/v1/realtime?duplex=1") as ws_wake:
                        ws_wake.send_text(
                            json.dumps(
                                {
                                    "type": "session.update",
                                    "session": {
                                        "instructions": "Name: Alex.",
                                        "ref_audio": ref_uri,
                                        "temperature": 0.7,
                                        "extra_body": {
                                            "guidance_scale": 1.6,
                                            "speak_first": True,
                                            "eop_bias": 0.05,
                                            "seed": 42,
                                        },
                                    },
                                }
                            )
                        )
                        ws_wake.receive_text()
                        ws_wake.receive_text()
                        ws_wake.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": silence_b64}))
                        pcm_a0_wake, tx_a0_wake = _read_until_audio(ws_wake)
                        self.assertEqual(pcm_a0, pcm_a0_wake)
                        self.assertEqual(tx_a0, tx_a0_wake)
                        ws_wake.send_text(json.dumps({"type": "session.close"}))
            finally:
                supervisor.stop_all()

    def test_vibevoice_codec_slot_pool_parity_and_scheduler_target_batch(self):
        """Verify batched `VibeVoiceCodecSlotPool` matches independent `VibeVoiceCodecState` (< 1e-6),
        and `DuplexFrameScheduler` dispatches immediately once `target_batch_fn()` sessions arrive."""
        import time
        from h3_app.serve.sched.duplex import DuplexFrameScheduler

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _build_synthetic_haru_checkpoint(Path(tmp) / "haru_pool", is_moe=False)
            runner = HaruDuplexRunner.load(
                ckpt,
                device="cpu",
                dtype=torch.float32,
                max_sessions=4,
                encode_text_fn=_fake_haru_encode,
                decode_tokens_fn=_fake_haru_decode,
            )
            try:
                codec = runner.codec
                fs = codec.frame_samples
                g = torch.Generator().manual_seed(777)
                pcm_s0 = torch.randn((4, fs), generator=g, dtype=torch.float32) * 0.3
                pcm_s1 = torch.randn((4, fs), generator=g, dtype=torch.float32) * 0.3

                st0 = codec.new_state()
                st1 = codec.new_state()
                pool = codec.new_slot_pool(max_slots=3)
                slots_with_scratch = torch.tensor([0, 1, pool.scratch_slot], dtype=torch.long)

                for step in range(4):
                    ref_e0 = codec.encode(pcm_s0[step : step + 1], state=st0)
                    ref_e1 = codec.encode(pcm_s1[step : step + 1], state=st1)
                    batched_in = torch.stack([pcm_s0[step], pcm_s1[step], torch.zeros(fs)], dim=0)
                    got_e = codec.encode_frame_slots(batched_in, slots_with_scratch, pool)
                    self.assertLess(float((got_e[0:1] - ref_e0).abs().max().item()), 1e-6)
                    self.assertLess(float((got_e[1:2] - ref_e1).abs().max().item()), 1e-6)

                    ref_d0 = codec.decode(ref_e0, state=st0)
                    ref_d1 = codec.decode(ref_e1, state=st1)
                    got_d = codec.decode_frame_slots(got_e, slots_with_scratch, pool)
                    self.assertLess(float((got_d[0:1] - ref_d0).abs().max().item()), 1e-6)
                    self.assertLess(float((got_d[1:2] - ref_d1).abs().max().item()), 1e-6)

                # Verify batched top-k + top-p sampling parity (`top_p = 0.92`, production Haru setting)
                s0 = runner.open_session({"temperature": 0.78, "extra_body": {"top_k": 20, "top_p": 0.92, "seed": 11}})
                s1 = runner.open_session({"temperature": 0.78, "extra_body": {"top_k": 20, "top_p": 0.92, "seed": 22}})
                try:
                    logits_pair = torch.randn((2, 96), generator=g, dtype=torch.float32)
                    u_pair = [0.35, 0.72]
                    batched_toks = runner._sample_tokens_batch([s0, s1], logits_pair.clone(), u_pair)
                    single_0 = runner._sample_tokens_batch([s0], logits_pair[0:1].clone(), [u_pair[0]])[0]
                    single_1 = runner._sample_tokens_batch([s1], logits_pair[1:2].clone(), [u_pair[1]])[0]
                    self.assertEqual(batched_toks, [single_0, single_1])
                finally:
                    runner.close_session(s0)
                    runner.close_session(s1)
            finally:
                runner.stop()

        # Verify `target_batch_fn` skips the 250 ms coalesce window as soon as all 2 sessions submit!
        batch_sizes: list[int] = []
        sched = DuplexFrameScheduler[int, int](
            name="test-target",
            step_batch_fn=lambda items: (batch_sizes.append(len(items)) or [x * 2 for x in items]),
            prefill_chunk_fn=lambda x: x,
            coalesce_window_s=0.25,
            max_batch_size=8,
            target_batch_fn=lambda: 2,
        )
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                t0 = time.perf_counter()
                f0 = pool.submit(sched.submit_decode, "a", 3)
                f1 = pool.submit(sched.submit_decode, "b", 5)
                res = (f0.result(), f1.result())
                dt = time.perf_counter() - t0
            self.assertEqual(res, (6, 10))
            self.assertLess(dt, 0.12)
            self.assertIn(2, batch_sizes)
        finally:
            sched.stop()


if __name__ == "__main__":
    unittest.main()
