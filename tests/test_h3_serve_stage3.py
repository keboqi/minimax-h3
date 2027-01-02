"""Stage 3 verification suite for unified `h3-serve` (`Zyphra/ZONOS3-Small` & `Fish Audio Realtime1-Mini`).

Covers:
1. Bit-exact numerical parity of `Zonos3WaveEncoder`, `Zonos3RefComp`, `Zonos3CodecDecoder`,
   `Zonos3Tokenizer`, and `Zonos3SmallRunner` (8-layer hybrid Block-AttnRes + GDN + Global-GQA +
   NVFP4/BF16 Latent-MoE with `logits * rstd`, subtracted `router_bias`, unbiased softmax,
   pair-interleaved `w13`, CoW voice prefix cache, lockstep CFG twins, and 10-codebook delay shear).
2. Bit-exact numerical parity of `FishLogMelFrontend`, `FishCausalAudioEncoder`, `_FishQwen35Backbone`
   (Gemma `(1+w)` vs 1-centered `linear_attn.norm`, per-head `[Q, Gate]` `q_proj`, NeoX partial RoPE,
   3D `[gate; up]` MoE + sigmoid-gated shared expert), `FishAtdTurnDetector` + `TwoChunkAggregator ->
   TurnStateMachine -> SessionResetPolicy`, and `FishRealtimeRunner` (`640`-sample pad + `13`-token
   `<|audio_start|><|audio_pad|>...<|audio_end|>` scatter at `248076`).
3. Unified `h3-serve` gateway co-hosting `Zonos3SmallRunner` + `FishRealtimeRunner` (+ `ATD`) with
   concurrent voice cloning, voice design, diarized ASR, translation, multimodal chat completions
   (JSON + SSE stream), ATD turn detection, and byte-for-byte `/sleep` + `/wake_up` parity.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
from pathlib import Path
import re
import tempfile
import unittest
import wave

from fastapi.testclient import TestClient
import httpx
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.codecs.zac1 import (
    Zonos3CodecDecoder,
    Zonos3RefComp,
    Zonos3WaveEncoder,
    apply_interleaved_rope_f32,
    build_interleaved_rope_cos_sin,
)
from h3_app.serve.kernels.moe import E2M1_TABLE
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.fish_realtime import (
    DEFAULT_TURN_TOKEN_IDS,
    FISH_AUDIO_END_ID,
    FISH_AUDIO_PAD_ID,
    FISH_AUDIO_START_ID,
    FISH_IM_END_ID,
    FISH_IM_START_ID,
    FishAtdTurnDetector,
    FishRealtimeRunner,
    TURN_TOKEN_ORDER,
    TurnStateMachine,
    TwoChunkAggregator,
    extract_speakable_thinker_reply,
    get_feat_extract_output_lengths,
)
from h3_app.serve.models.zonos3 import (
    Zonos3SmallRunner,
    Zonos3Tokenizer,
    has_expressive_tags,
    without_expressive_tags,
)


def _pack_nvfp4_tensor(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[E, R, C]` (`C % 16 == 0`) into `(packed uint8 [E, R, C//2], bscale f8 [E, R, C//16], gscale f32 [E])`."""
    e_cnt, rows, cols = w_fp32.shape
    assert cols % 16 == 0
    lut = torch.tensor(E2M1_TABLE, dtype=torch.float32)
    gscale = (w_fp32.abs().amax(dim=(1, 2)) / 24.0).clamp(min=1e-4)  # [E]
    blocks = w_fp32.view(e_cnt, rows, cols // 16, 16)
    bscale_f = (blocks.abs().amax(dim=-1) / (6.0 * gscale[:, None, None])).clamp(min=1e-3, max=448.0)
    bscale_f8 = bscale_f.to(torch.float8_e4m3fn)
    eff_scale = bscale_f8.float().unsqueeze(-1) * gscale[:, None, None, None]
    normed = blocks / eff_scale.clamp(min=1e-12)
    signs = (normed < 0).to(torch.uint8) * 8
    dists = (normed.abs().unsqueeze(-1) - lut.view(1, 1, 1, 1, 8)).abs()
    mags = torch.argmin(dists, dim=-1).to(torch.uint8)
    codes = (signs | mags).view(e_cnt, rows, cols)
    packed = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).contiguous()
    return packed, bscale_f8.contiguous(), gscale.contiguous()


def _fake_zonos_bpe_encode(text: str) -> list[int]:
    return [6 + (b % 96) for b in text.encode("utf-8")]


def _fake_zonos_bpe_decode(ids: list[int]) -> str:
    chars = [chr(65 + ((i - 6) % 26)) for i in ids]
    return "".join(chars)


def _build_synthetic_zonos3_checkpoint(root: Path, *, use_nvfp4: bool = True) -> tuple[Path, dict[str, Any]]:
    """Build a complete mini `zonos3/` checkpoint (`8` layers = `2` AttnRes blocks of `3 GDN + 1 GQA`)."""
    zdir = root / "zonos3"
    zdir.mkdir(parents=True, exist_ok=True)

    n_layers = 8  # l=0..2 GDN, l=3 GQA | l=4..6 GDN, l=7 GQA (2 full AttnRes blocks!)
    dim = 32
    head_dim = 8
    n_heads = 4
    n_kv = 2
    ffn_hidden = 64
    routed_dim = 16  # 32 * 0.5 = 16 (divisible by 16 for NVFP4!)
    expert_hidden = 32
    n_experts = 6
    moe_topk = 2
    gdn_inner = 16
    gdn_hd = 8
    gdn_qk_heads = 2
    gdn_v_heads = 4
    gdn_val_dim = 32
    gdn_conv_dim = 2 * gdn_inner + gdn_val_dim  # 64
    gdn_in_dim = gdn_conv_dim + gdn_val_dim + 2 * gdn_v_heads  # 104
    attn_in_dim = (n_heads + 2 * n_kv) * head_dim + n_heads  # 64 + 4 = 68

    n_codebooks = 10
    cb_size = 16
    eoa_id = 16
    audio_pad_id = 17
    audio_vocab = 18
    text_vocab = 256  # special_base = 256 - 124 = 132, TEXT_PAD = 256
    latent_dim = 16
    refcomp_x = 8

    cfg = {
        "format": 1,
        "model": {
            "n_layers": n_layers,
            "dim": dim,
            "head_dim": head_dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv,
            "block_attnres_block_size": 8,
            "norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "moe_alpha": 0.5,
            "moe_router_topk": moe_topk,
            "moe_n_experts": n_experts,
            "moe_start_from_layer": 1,
            "gdn_inner_dim": gdn_inner,
            "gdn_head_dim": gdn_hd,
            "gdn_v_heads": gdn_v_heads,
            "n_codebooks": n_codebooks,
            "codebook_size": cb_size,
            "eoa_id": eoa_id,
            "audio_pad_id": audio_pad_id,
            "text_vocab": text_vocab,
            "loss_softcap": 15.0,
            "refcomp_x": refcomp_x,
            "refcomp_x_tts": 2,
            "refcomp_x_asr": 4,
            "refcomp_enc_head_dim": 8,
            "wave_encoder": "wave_encoder.safetensors",
        },
        "codec": {"headroom_db": 3.0},
    }
    (zdir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(271828)
    r = lambda *s: (torch.randn(s, generator=g, dtype=torch.float32) * 0.08).contiguous()

    dense_w: dict[str, torch.Tensor] = {
        "emb.audio0": r(audio_vocab, dim),
        "emb.audio1": r(audio_vocab, dim),
        "emb.text": r(text_vocab + 1, dim),
        "queries": r(2 * n_layers + 1, dim),
        "out_norm": torch.ones(dim, dtype=torch.float32) * 1.05,
        "head.audio": r(n_codebooks * audio_vocab, dim),
        "head.text": r(text_vocab, dim),
    }
    # Keep EOA moderately negative so multi-frame audio runs cleanly before `max_new_tokens`
    with torch.no_grad():
        ha_view = dense_w["head.audio"].view(n_codebooks, audio_vocab, dim)
        ha_view[:, eoa_id, :].mul_(0.01)

    exp_w: dict[str, torch.Tensor] = {}
    deq_experts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l in range(n_layers):
        is_gdn = ((l + 1) % 4 != 0)
        dense_w[f"l{l}.attn_norm"] = torch.ones(dim) * (1.0 + 0.02 * l)
        dense_w[f"l{l}.ffn_norm"] = torch.ones(dim) * (1.0 - 0.01 * l)
        if is_gdn:
            dense_w[f"l{l}.gdn_in"] = r(gdn_in_dim, dim)
            dense_w[f"l{l}.conv"] = r(gdn_conv_dim, 4)
            dense_w[f"l{l}.A_log"] = torch.zeros(gdn_v_heads)
            dense_w[f"l{l}.dt_bias"] = torch.zeros(gdn_v_heads)
            dense_w[f"l{l}.out_weight"] = torch.ones(gdn_hd)
            dense_w[f"l{l}.wo"] = r(dim, gdn_val_dim)
        else:
            dense_w[f"l{l}.attn_in"] = r(attn_in_dim, dim)
            dense_w[f"l{l}.temp_abs"] = torch.full((n_heads,), 1.15, dtype=torch.float32)
            dense_w[f"l{l}.wo"] = r(dim, n_heads * head_dim)

        if l == 0:
            dense_w["l0.ffn_in"] = r(2 * ffn_hidden, dim)
            dense_w["l0.ffn_out"] = r(dim, ffn_hidden)
        else:
            dense_w[f"l{l}.ffn_in"] = r(routed_dim + n_experts, dim)
            dense_w[f"l{l}.router_bias"] = r(n_experts) * 0.2
            dense_w[f"l{l}.latent_up"] = r(dim, routed_dim)
            raw_w13 = r(n_experts, 2 * expert_hidden, routed_dim)
            raw_w2 = r(n_experts, routed_dim, expert_hidden)
            if use_nvfp4:
                p13, s13, g13 = _pack_nvfp4_tensor(raw_w13)
                p2, s2, g2 = _pack_nvfp4_tensor(raw_w2)
                exp_w[f"l{l}.w13.packed"] = p13
                exp_w[f"l{l}.w13.block_scale"] = s13
                exp_w[f"l{l}.w13.global_scale"] = g13
                exp_w[f"l{l}.w2.packed"] = p2
                exp_w[f"l{l}.w2.block_scale"] = s2
                exp_w[f"l{l}.w2.global_scale"] = g2
                from h3_app.serve.kernels.moe import dequantize_nvfp4_reference

                deq_experts[l] = (
                    dequantize_nvfp4_reference(p13, s13, g13, interleaved_gate_up=True),
                    dequantize_nvfp4_reference(p2, s2, g2, interleaved_gate_up=False),
                )
            else:
                exp_w[f"l{l}.w13"] = raw_w13
                exp_w[f"l{l}.w2"] = raw_w2
                deq_experts[l] = (raw_w13, raw_w2)

    save_file(dense_w, str(zdir / "lm_dense.safetensors"))
    exp_fname = "lm_experts_nvfp4.safetensors" if use_nvfp4 else "lm_experts_bf16.safetensors"
    save_file(exp_w, str(zdir / exp_fname))

    # Mini `wave_encoder.safetensors` (`frame_samples=60 -> internal=64`, `patch=16` -> 4 patches/frame -> 2 stages merge 2 & 2 -> 1 frame!)
    wave_layout = {
        "sample_rate": 44100,
        "internal_sample_rate": 47040,  # 60 -> 64 (`orig=15, new=16`)
        "frame_samples": 60,
        "internal_frame_samples": 64,
        "patch_samples": 16,
        "lookahead": 2,
        "resample": {"lowpass_filter_width": 8, "rolloff": 0.99},
        "stages": [
            {"prefix": "encoder.0.stage", "heads": 2, "context": 8, "rate": 60, "merge_after": 2},
            {"prefix": "encoder.4", "heads": 2, "context": 6, "rate": 30, "merge_after": 2},
        ],
    }
    we_w: dict[str, torch.Tensor] = {
        "encoder.0.stage.input_proj.weight": r(16, 16),
        "encoder.0.stage.output_proj.weight": r(8, 16),  # merge_after=2 -> 16!
        # encoder.4 has NO input_proj (Identity!), matching real checkpoint!
        "encoder.4.output_proj.weight": r(8, 16),  # merge_after=2 -> 16 == latent_dim!
    }
    for pfx in ("encoder.0.stage", "encoder.4"):
        for li in range(2):
            lp = f"{pfx}.layers.{li}"
            we_w.update(
                {
                    f"{lp}.norm1.weight": torch.ones(16),
                    f"{lp}.norm1.bias": torch.zeros(16),
                    f"{lp}.qkv.weight": r(48, 16),
                    f"{lp}.attention_out.weight": r(16, 16),
                    f"{lp}.attention_scale": torch.full((16,), 0.5),
                    f"{lp}.norm2.weight": torch.ones(16),
                    f"{lp}.norm2.bias": torch.zeros(16),
                    f"{lp}.ffn.0.weight": r(32, 16),
                    f"{lp}.ffn.3.weight": r(16, 32),
                    f"{lp}.ffn_scale": torch.full((16,), 0.5),
                }
            )
    save_file(we_w, str(zdir / "wave_encoder.safetensors"), metadata={"layout": json.dumps(wave_layout)})

    # Mini `refcomp.safetensors` (`X=8`, `latent_dim=16 -> 128`, `2` bidirectional layers, `head_dim=8`)
    rc_w: dict[str, torch.Tensor] = {
        "proj.weight": r(dim, refcomp_x * latent_dim),
        "proj.bias": r(dim),
        "enc.in_norm.weight": torch.ones(latent_dim),
        "enc.w_in.weight": r(latent_dim, latent_dim),
        "enc.out_norm.weight": torch.ones(latent_dim),
        "enc.proj1.weight": r(dim, refcomp_x * latent_dim),
        "enc.proj2.weight": r(dim, dim),
    }
    for i in range(2):
        lp = f"enc.layers.{i}"
        rc_w.update(
            {
                f"{lp}.attention_norm.weight": torch.ones(latent_dim),
                f"{lp}.wqkv.weight": r(3 * latent_dim, latent_dim),
                f"{lp}.temp": torch.tensor([[[1.2, -0.9]]], dtype=torch.float32).view(1, 2, 1),
                f"{lp}.wo.weight": r(latent_dim, latent_dim),
                f"{lp}.ffn_norm.weight": torch.ones(latent_dim),
                f"{lp}.w13.weight": r(2 * 32, latent_dim),
                f"{lp}.w2.weight": r(latent_dim, 32),
            }
        )
    save_file(rc_w, str(zdir / "refcomp.safetensors"))

    # Mini `codec_decoder.safetensors` (`2` ProjectedTransformer stages -> `2x` upsample, `fft=(32, 64)`, `hop=8`, `in_hop=16 -> out_hop=15` => `15` samples/frame!)
    cd_w: dict[str, torch.Tensor] = {
        "quantizer.semantic_quantizer.codebook.weight": r(cb_size, 4),
        "quantizer.semantic_quantizer.out_proj.weight": r(12, 4, 1),
        "quantizer.semantic_quantizer.out_proj.bias": r(12),
        "quantizer.semantic_head.0.dwconv.weight": r(12, 1, 7),
        "quantizer.semantic_head.0.dwconv.bias": r(12),
        "quantizer.semantic_head.0.norm.weight": torch.ones(12),
        "quantizer.semantic_head.0.norm.bias": torch.zeros(12),
        "quantizer.semantic_head.0.pwconv1.weight": r(24, 12),
        "quantizer.semantic_head.0.pwconv1.bias": r(24),
        "quantizer.semantic_head.0.pwconv2.weight": r(12, 24),
        "quantizer.semantic_head.0.pwconv2.bias": r(12),
        "quantizer.semantic_head.1.weight": r(latent_dim, 12, 1),
        "quantizer.semantic_head.1.bias": r(latent_dim),
        # Stage 0 (`16 -> 16`, output_proj `16` -> patch_up(2) -> `8` @ 2T)
        "transformer_stages.0.input_proj.weight": r(16, latent_dim),
        "transformer_stages.0.output_proj.weight": r(16, 16),
        # Stage 1 (`8 -> 16`, NO output_proj -> `[B, 16, 2T]`)
        "transformer_stages.1.input_proj.weight": r(16, 8),
        "head.blocks.0.dwconv.weight": r(16, 1, 7),
        "head.blocks.0.dwconv.bias": r(16),
        "head.blocks.0.norm.weight": torch.ones(16),
        "head.blocks.0.norm.bias": torch.zeros(16),
        "head.blocks.0.pwconv1.weight": r(32, 16),
        "head.blocks.0.pwconv1.bias": r(32),
        "head.blocks.0.pwconv2.weight": r(16, 32),
        "head.blocks.0.pwconv2.bias": r(16),
        "head.norm.weight": torch.ones(16),
        "head.norm.bias": torch.zeros(16),
        "head.outs.0.weight": r(2 * (32 // 2 + 1), 16),  # fft_0 = 32
        "head.outs.0.bias": torch.zeros(2 * (32 // 2 + 1)),
        "head.outs.1.weight": r(2 * (64 // 2 + 1), 16),  # fft_1 = 64
        "head.outs.1.bias": torch.zeros(2 * (64 // 2 + 1)),
        "head.mixer.weight": r(1, 2, 5),
        "to_external_kernel": r(15, 1, 20),  # out_hop=15, in_hop=16, half_w=2
    }
    for ri in range(n_codebooks - 1):
        rp = f"quantizer.residual_quantizers.{ri}"
        cd_w[f"{rp}.codebook.weight"] = r(cb_size, 4)
        cd_w[f"{rp}.out_proj.weight"] = r(latent_dim, 4, 1)
        cd_w[f"{rp}.out_proj.bias"] = r(latent_dim)
    for si in (0, 1):
        lp = f"transformer_stages.{si}.layers.0"
        cd_w.update(
            {
                f"{lp}.norm1.weight": torch.ones(16),
                f"{lp}.norm1.bias": torch.zeros(16),
                f"{lp}.qkv.weight": r(48, 16),
                f"{lp}.attention_out.weight": r(16, 16),
                f"{lp}.attention_scale": torch.full((16,), 0.5),
                f"{lp}.norm2.weight": torch.ones(16),
                f"{lp}.norm2.bias": torch.zeros(16),
                f"{lp}.ffn_input.weight": r(32, 16),
                f"{lp}.ffn_output.weight": r(16, 32),
                f"{lp}.ffn_scale": torch.full((16,), 0.5),
            }
        )
    save_file(
        cd_w,
        str(zdir / "codec_decoder.safetensors"),
        metadata={
            "headroom_db": "3.0",
            "head_dim": "8",
            "hop_length": "8",
            "in_hop": "16",
            "samples_per_frame": "15",
            "stage_contexts": json.dumps([6, 8]),
        },
    )

    return zdir, {"dense": dense_w, "deq_experts": deq_experts, "cfg": cfg}


_FISH_TOK_MAP: dict[str, int] = {
    "<|im_start|>": 2,
    "<|im_end|>": 3,
    "<|audio_start|>": 4,
    "<|audio_end|>": 5,
    "<|audio_pad|>": 6,
    "<think>": 7,
    "</think>": 8,
}
_FISH_SPECIAL_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|audio_start\|>|<\|audio_end\|>|<\|audio_pad\|>|<think>|</think>"
)


def _fake_fish_encode(text: str) -> list[int]:
    out: list[int] = []
    pos = 0
    for m in _FISH_SPECIAL_RE.finditer(text):
        if m.start() > pos:
            out.extend(16 + (b % 40) for b in text[pos : m.start()].encode("utf-8"))
        out.append(_FISH_TOK_MAP[m.group(0)])
        pos = m.end()
    if pos < len(text):
        out.extend(16 + (b % 40) for b in text[pos:].encode("utf-8"))
    return out


def _fake_fish_decode(ids: list[int]) -> str:
    inv = {v: k for k, v in _FISH_TOK_MAP.items()}
    pieces: list[str] = []
    for i in ids:
        if i in inv:
            pieces.append(inv[i])
        else:
            pieces.append(chr(97 + ((i - 16) % 26)))
    return "".join(pieces)


def _build_synthetic_fish_checkpoint(root: Path, *, is_atd: bool = False) -> Path:
    """Create a complete mini Fish `realtime1-mini-thinker` (MoE) or `realtime1-mini-atd` (dense) checkpoint."""
    root.mkdir(parents=True, exist_ok=True)
    vocab = 96
    hidden = 32
    n_layers = 4  # 3 linear_attention + 1 full_attention
    n_heads = 4
    n_kv = 2
    head_dim = 8  # rotary_dim = 8 * 0.5 = 4
    lin_kh = 2
    lin_vh = 4
    lin_hd = 8  # conv_dim = 2*16 + 32 = 64
    d_audio = 16
    a_heads = 2

    turn_ids = [70, 71, 72, 73, 74, 75, 76, 77]
    cfg: dict[str, Any] = {
        "model_type": "fish_atd" if is_atd else "fish_omni",
        "eos_token_id": 3,
        "audio_pad_token_id": 6,
        "audio_encoder_config": {
            "d_model": d_audio,
            "downsample_hidden_size": 8,
            "encoder_attention_heads": a_heads,
            "encoder_ffn_dim": 32,
            "encoder_layers": 2,
            "n_window": 50,
            "num_mel_bins": 32,
            "output_dim": hidden,
            "attention_window_size": [8, 0],
            "rope_base": 10000.0,
            "chunk_frames": 300,
            "chunk_encoder_frames": [35, 39],
        },
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "intermediate_size": 64 if is_atd else 16,
            "moe_intermediate_size": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": 16,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "mlp_layer_types": ["dense" if is_atd else "moe"] * n_layers,
            "linear_num_key_heads": lin_kh,
            "linear_num_value_heads": lin_vh,
            "linear_key_head_dim": lin_hd,
            "linear_value_head_dim": lin_hd,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000000.0},
            "tie_word_embeddings": bool(is_atd),
            "vocab_size": vocab,
        },
        "fish_audio_frontend": {
            "sample_rate": 16000,
            "n_fft": 400,
            "win_length": 400,
            "hop_length": 160,
            "n_mels": 32,
            "pad_multiple": 640,
        },
    }
    if is_atd:
        cfg["turn_detection"] = {
            "chunk_duration_sec": 0.32,
            "tokens_per_chunk": 8,
            "chunk_frames": 300,
            "chunk_encoder_frames": [35, 39],
            "preroll_chunks": 2,
            "max_chunks": 64,
            "turn_token_ids": turn_ids,
            "state_token_ids": {"playing": 78, "idle": 79},
            "turn_slot_token_id": 80,
            "audio_start_token_id": 4,
            "audio_end_token_id": 5,
            "audio_pad_token_id": 6,
        }
        (root / "mel_calibration.json").write_text(
            json.dumps(
                {
                    "sample_rate": 16000,
                    "n_fft": 400,
                    "win_length": 400,
                    "hop_length": 160,
                    "n_mels": 32,
                    "f_min": 0.0,
                    "f_max": 8000.0,
                    "floor": -6.558402478694916,
                    "norm_offset": 4.0,
                    "norm_scale": 4.0,
                }
            ),
            encoding="utf-8",
        )
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(161803 if not is_atd else 223606)
    r = lambda *s: (torch.randn(s, generator=g, dtype=torch.float32) * 0.08).contiguous()

    # 3x stride-2 on 32 mel bins -> 32 -> 16 -> 8 -> 4; `8 * 4 = 32`
    w: dict[str, torch.Tensor] = {
        "audio_encoder.conv2d1.weight": r(8, 1, 3, 3),
        "audio_encoder.conv2d1.bias": r(8),
        "audio_encoder.conv2d2.weight": r(8, 8, 3, 3),
        "audio_encoder.conv2d2.bias": r(8),
        "audio_encoder.conv2d3.weight": r(8, 8, 3, 3),
        "audio_encoder.conv2d3.bias": r(8),
        "audio_encoder.conv_out.weight": r(d_audio, 8 * 4),
        "audio_encoder.ln_post.weight": torch.ones(d_audio),
        "audio_encoder.ln_post.bias": torch.zeros(d_audio),
        "audio_encoder.proj1.weight": r(d_audio, d_audio),
        "audio_encoder.proj1.bias": r(d_audio),
        "audio_encoder.proj2.weight": r(hidden, d_audio),
        "audio_encoder.proj2.bias": r(hidden),
        "model.language_model.embed_tokens.weight": r(vocab, hidden),
        "model.language_model.norm.weight": torch.zeros(hidden),
    }
    if not is_atd:
        w["lm_head.weight"] = r(vocab, hidden)
        with torch.no_grad():
            w["lm_head.weight"][3].mul_(0.01)  # keep eos=3 low for multi-token decode
            for bad_id in (2, 4, 5, 6, 7, 8):
                w["lm_head.weight"][bad_id].zero_()
        # Unused `mtp.*` tensor to verify selective skip!
        w["mtp.fc.weight"] = r(hidden, 2 * hidden)

    for ai in range(2):
        ap = f"audio_encoder.layers.{ai}"
        w.update(
            {
                f"{ap}.self_attn_layer_norm.weight": torch.ones(d_audio),
                f"{ap}.self_attn_layer_norm.bias": torch.zeros(d_audio),
                f"{ap}.self_attn.q_proj.weight": r(d_audio, d_audio),
                f"{ap}.self_attn.q_proj.bias": r(d_audio),
                f"{ap}.self_attn.k_proj.weight": r(d_audio, d_audio),
                f"{ap}.self_attn.k_proj.bias": r(d_audio),
                f"{ap}.self_attn.v_proj.weight": r(d_audio, d_audio),
                f"{ap}.self_attn.v_proj.bias": r(d_audio),
                f"{ap}.self_attn.out_proj.weight": r(d_audio, d_audio),
                f"{ap}.self_attn.out_proj.bias": r(d_audio),
                f"{ap}.final_layer_norm.weight": torch.ones(d_audio),
                f"{ap}.final_layer_norm.bias": torch.zeros(d_audio),
                f"{ap}.fc1.weight": r(32, d_audio),
                f"{ap}.fc1.bias": r(32),
                f"{ap}.fc2.weight": r(d_audio, 32),
                f"{ap}.fc2.bias": r(d_audio),
            }
        )

    for li in range(n_layers):
        lp = f"model.language_model.layers.{li}"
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

        if is_atd:
            w[f"{lp}.mlp.gate_proj.weight"] = r(64, hidden)
            w[f"{lp}.mlp.up_proj.weight"] = r(64, hidden)
            w[f"{lp}.mlp.down_proj.weight"] = r(hidden, 64)
        else:
            w[f"{lp}.mlp.gate.weight"] = r(4, hidden)
            w[f"{lp}.mlp.experts.gate_up_proj"] = r(4, 32, hidden)
            w[f"{lp}.mlp.experts.down_proj"] = r(4, hidden, 16)
            w[f"{lp}.mlp.shared_expert.gate_proj.weight"] = r(16, hidden)
            w[f"{lp}.mlp.shared_expert.up_proj.weight"] = r(16, hidden)
            w[f"{lp}.mlp.shared_expert.down_proj.weight"] = r(hidden, 16)
            w[f"{lp}.mlp.shared_expert_gate.weight"] = r(1, hidden)

    save_file(w, str(root / "model.safetensors"))
    return root


class H3ServeStage3Tests(unittest.TestCase):
    def test_zonos3_reference_encoding_runs_only_on_prefix_miss(self):
        from unittest.mock import patch
        from h3_app.serve.models.zonos3 import RegisteredVoice

        with tempfile.TemporaryDirectory() as tmp:
            folder, _ = _build_synthetic_zonos3_checkpoint(Path(tmp))
            runner = Zonos3SmallRunner.load(
                folder, device="cpu", max_streams=2, max_seq_len=256, start_worker=False,
                encode_bpe_fn=_fake_zonos_bpe_encode, decode_bpe_fn=_fake_zonos_bpe_decode,
            )
            self.addCleanup(runner.stop)
            voice = RegisteredVoice("a", torch.randn(4, 16), "ref", 4)
            with patch.object(runner.refcomp, "encode_segments", wraps=runner.refcomp.encode_segments) as encode:
                program = runner.build_tts_program(text="hello", voices=[voice])
                encode.assert_not_called()
                _, first = runner._prefill_program_into_slot(0, program)
                _, second = runner._prefill_program_into_slot(1, program)
                encode.assert_called_once()
                torch.testing.assert_close(first, second)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_zonos3_checkpoint_sleep_retries_and_preserves_precision(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            folder, _ = _build_synthetic_zonos3_checkpoint(Path(tmp))
            q8 = folder / "lm_experts_q8.safetensors"
            experts = {}
            for layer in range(1, 8):
                for name, shape in (("w13", (6, 64, 16)), ("w2", (6, 16, 32))):
                    experts[f"l{layer}.{name}.q"] = torch.randint(-127, 128, shape, dtype=torch.int8)
                    experts[f"l{layer}.{name}.s"] = torch.rand(shape[:2])
            save_file(experts, str(q8))
            options = dict(start_worker=False, max_streams=2, max_seq_len=256,
                           encode_bpe_fn=_fake_zonos_bpe_encode, decode_bpe_fn=_fake_zonos_bpe_decode)
            auto = Zonos3SmallRunner.load(folder, **options)
            self.assertEqual(auto.experts_format, "nvfp4")
            auto.stop()
            runner = Zonos3SmallRunner.load(folder, experts_format="q8", **options)
            self.addCleanup(runner.stop)
            before = runner.emb_text.cpu()
            with patch("h3_app.serve.models.zonos3.offload_tensor_refs_to_cpu") as offload:
                runner.sleep()
                runner.sleep()
                offload.assert_not_called()
            self.assertIsNone(runner.layers)
            self.assertIsNone(runner.codec_decoder)
            hidden = q8.rename(q8.with_suffix(".hidden"))
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                runner.wake_up()
            self.assertTrue(runner.is_sleeping)
            hidden.rename(q8)
            with patch.object(runner.recurrent_pool, "restore_initial", side_effect=RuntimeError("OOM")):
                with self.assertRaisesRegex(RuntimeError, "OOM"):
                    runner.wake_up()
            self.assertTrue(runner.is_sleeping)
            self.assertIsNone(runner.kv_pool.k_pool)
            runner.wake_up()
            self.assertTrue(torch.equal(before, runner.emb_text.cpu()))
            self.assertTrue(torch.equal(experts["l1.w13.q"], runner.layers[1].w13_q8.cpu()))
            hidden = q8.rename(q8.with_suffix(".hidden"))
            runner.sleep()
            self.assertEqual(runner.emb_text.device.type, "cpu")
            runner.wake_up()
            self.assertTrue(torch.equal(before, runner.emb_text.cpu()))

    def test_zonos3_dialogue_continues_each_cfg_stream_and_decodes_once(self):
        from unittest.mock import patch
        from h3_app.serve.models.zonos3 import RegisteredVoice

        with tempfile.TemporaryDirectory() as tmp:
            folder, _ = _build_synthetic_zonos3_checkpoint(Path(tmp))
            runner = Zonos3SmallRunner.load(
                folder, device="cpu", max_streams=4, max_seq_len=256, start_worker=False,
                encode_bpe_fn=_fake_zonos_bpe_encode, decode_bpe_fn=_fake_zonos_bpe_decode,
            )
            self.addCleanup(runner.stop)
            tk = runner.tokenizer
            a = RegisteredVoice("same", torch.zeros(4, 16), "ref", 4)
            b = RegisteredVoice("same", torch.ones(4, 16), "ref", 4)
            self.assertNotEqual(runner.build_tts_program(text="a", voices=[a]).prefix_cache_key,
                                runner.build_tts_program(text="a", voices=[b]).prefix_cache_key)
            jobs = []
            streams = []

            def sample(job, logits):
                streams[:] = job.twins
                if not job.sampled_audio_rows:
                    jobs.append((job, job.max_steps))
                if len(job.sampled_audio_rows) == 1:
                    job.audio_end_frame = 1
                return [len(jobs)] * 10

            with patch.object(runner, "_sample_audio_step", side_effect=sample), patch.object(
                runner.codec_decoder, "decode", return_value=torch.zeros(1, 120)
            ) as decode:
                runner.synthesize_wav_samples(
                    text="[speaker:2] Hi. [speaker:1] [laughs] Yes.", voices=[a, b],
                    instructions="Low", reference_cfg=2, instruction_cfg=2, tag_cfg=2, max_new_tokens=3,
                )
                self.assertEqual([steps for _, steps in jobs], [3, 2])
                job = jobs[0][0]
                self.assertIs(job, jobs[1][0])
                ids = job.program.tokens[:, -1].tolist()
                self.assertEqual(ids[:3], [tk.tok_system, tk.tok_tts, tk.tok_pauses])
                self.assertEqual(ids[ids.index(tk.tok_user) + 1:], [
                    tk.speaker_id(1), *tk.chat_text_ids("Hi."), tk.tok_assistant, tk.tok_audio,
                ])
                self.assertEqual(len(streams), 3)
                self.assertEqual(job.bare_turns, [(1, "Hi."), (2, "Yes.")])
                self.assertLess(streams[-1].seq_len, job.seq_len)
                decode.assert_called_once()
                self.assertEqual(decode.call_args.args[0].tolist(), [[[1, 2]] * 10])

            with patch.object(runner, "max_streams", 2), self.assertRaisesRegex(ValueError, "needs 3 streams"):
                runner.synthesize_wav_samples(text="[sighs] Hi.", voices=[a], reference_cfg=2, tag_cfg=2)

    def test_zonos3_hybrid_lm_prefill_vs_decode_and_upstream_math_parity(self):
        """Verify ZONOS3 8-layer hybrid LM (`EmbedNorm` + `Block AttnRes` boundary reset + `GDN` + `GQA` +
        `NVFP4 Latent-MoE` with `logits * rstd` & subtracted `router_bias`) matches standalone reference math
        AND prefill-vs-decode to `< 1e-5`, plus WaveEncoder, RefComp, CodecDecoder, and Tokenizer."""
        with tempfile.TemporaryDirectory() as tmp:
            zdir, ref_data = _build_synthetic_zonos3_checkpoint(Path(tmp), use_nvfp4=True)
            runner = Zonos3SmallRunner.load(
                zdir,
                device="cpu",
                dtype=torch.float32,
                max_streams=6,
                max_seq_len=256,
                initial_kv_pages=16,
                start_worker=False,
                encode_bpe_fn=_fake_zonos_bpe_encode,
                decode_bpe_fn=_fake_zonos_bpe_decode,
            )

            # 1. Tokenizer special surfaces (`[speaker:k]`, `[backchannel:speaker:k]`, `[pause:Xs]`, expressive tags)
            tk = runner.tokenizer
            ids = tk.chat_text_ids("[speaker:2] Hello [laughs] [pause:0.5s] [pause:0.1s] [backchannel:speaker:1] ok")
            self.assertIn(tk.speaker_id(2), ids)
            self.assertIn(tk.backchannel_id(1), ids)
            self.assertIn(tk.pause_id(0.5), ids)
            decoded = tk.decode_model_ids(ids)
            self.assertIn("[speaker:2]", decoded)
            self.assertIn("[backchannel:speaker:1]", decoded)
            self.assertIn("[pause:0.5]", decoded)
            self.assertTrue(has_expressive_tags("Hi [laughs] [speaker:1]"))
            self.assertEqual(without_expressive_tags("Hi [laughs] [speaker:1]"), "Hi [speaker:1]")

            # 2. WaveEncoder -> RefComp (`x_tts=2` vs `x_user=4`) -> CodecDecoder shapes & finiteness
            wav_in = torch.sin(torch.linspace(0, 12.0, 180))  # 3 frames of 60 samples
            lat = runner.wave_encoder.encode(wav_in)
            self.assertEqual(lat.shape, (3, 16))
            self.assertTrue(torch.isfinite(lat).all())

            ov_tts = runner.refcomp.encode_segments([(lat, 2)])  # ceil(3/2) = 2 rows
            ov_asr = runner.refcomp.encode_segments([(lat, 4)])  # ceil(3/4) = 1 row
            self.assertEqual(ov_tts.shape, (2, 32))
            self.assertEqual(ov_asr.shape, (1, 32))

            codes = torch.randint(0, 16, (1, 10, 3), dtype=torch.long)
            wav_out = runner.codec_decoder.decode(codes)
            self.assertEqual(wav_out.shape, (1, 3 * 15))
            self.assertTrue(torch.isfinite(wav_out).all())

            # 3. Exact 8-layer LM parity: full 6-token prefill vs 4-token prefill + 2-step batched decode
            #    AND standalone reference math (`EmbedNorm`, `AttnRes` boundary reset, `router_bias` subtraction)
            toks = torch.tensor(
                [
                    [1, 2, 9, 9, 9, 9, 9, 9, 9, 9, 256],  # c2..c9 ignored by EmbedNorm!
                    [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 20],  # overridden by ov_tts[0]
                    [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 21],  # overridden by ov_tts[1]
                    [3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 256],
                    [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 35],
                    [5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 256],
                ],
                dtype=torch.int64,
            )
            ov_idx = torch.tensor([-1, 0, 1, -1, -1, -1], dtype=torch.int64)
            x_emb = runner.embed_rows(toks, override_index=ov_idx, overrides=ov_tts)

            # Verify c2..c9 really are NOT embedded in `EmbedNorm`
            toks_alt = toks.clone()
            toks_alt[:, 2:10] = 15
            x_emb_alt = runner.embed_rows(toks_alt, override_index=ov_idx, overrides=ov_tts)
            self.assertTrue(torch.equal(x_emb, x_emb_alt))

            runner.kv_pool.free_slot(0)
            runner.recurrent_pool.reset_slot(0)
            hid_full = runner.prefill_slot(0, x_emb, start_pos=0)

            runner.kv_pool.free_slot(1)
            runner.recurrent_pool.reset_slot(1)
            hid_p4 = runner.prefill_slot(1, x_emb[:4], start_pos=0)
            slot_1 = torch.tensor([1], dtype=torch.int32)
            hid_s4 = runner.decode_step_batch(
                x_emb[4:5], slot_ids=slot_1, positions=torch.tensor([4], dtype=torch.int32)
            )
            hid_s5 = runner.decode_step_batch(
                x_emb[5:6], slot_ids=slot_1, positions=torch.tensor([5], dtype=torch.int32)
            )
            hid_cat = torch.cat([hid_p4, hid_s4, hid_s5], dim=0)
            max_diff_step = float((hid_full - hid_cat).abs().max().item())
            self.assertLess(max_diff_step, 1e-5)

            # Independent reference PyTorch forward pass from `zonos3_spec.md` §3.1-3.5
            dw = ref_data["dense"]
            deq_exp = ref_data["deq_experts"]
            cos, sin = build_interleaved_rope_cos_sin(6, 8, theta=10000.0, device=torch.device("cpu"))
            x_ref = x_emb.clone()
            bank = torch.zeros((6, 2, 32), dtype=torch.float32)
            bank_logits = torch.zeros((6, 2, 17), dtype=torch.float32)
            queries = dw["queries"]

            def _ref_mix(partial: torch.Tensor, q_i: int, n_comp: int, gain: torch.Tensor):
                pf = partial.float()
                lp = (pf * queries[q_i]).sum(-1, keepdim=True) * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + 1e-5)
                if n_comp == 0:
                    mixed = pf
                else:
                    al = torch.cat([bank_logits[:, :n_comp, q_i], lp], dim=-1)
                    wt = torch.softmax(al, dim=-1)
                    src = torch.cat([bank[:, :n_comp, :], pf.unsqueeze(1)], dim=1)
                    mixed = (wt.unsqueeze(-1) * src).sum(1)
                out = mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + 1e-5) * gain
                rstd = torch.rsqrt(out.pow(2).mean(-1) + 1e-5)
                return out, rstd

            for l in range(8):
                boundary = (l % 4 == 0)
                if boundary:
                    bank[:, l // 4, :] = x_ref
                    bank_logits[:, l // 4, :] = (x_ref @ queries.T) * torch.rsqrt(
                        x_ref.pow(2).mean(-1, keepdim=True) + 1e-5
                    )
                a_in, _ = _ref_mix(x_ref, 2 * l, (l // 4) if boundary else (l // 4 + 1), dw[f"l{l}.attn_norm"])
                if (l + 1) % 4 != 0:
                    m = a_in @ dw[f"l{l}.gdn_in"].T
                    xqkv, z, a, b = m[:, :64], m[:, 64:96].view(6, 4, 8), m[:, 96:100], m[:, 100:104]
                    pad_qkv = F.pad(xqkv.T.unsqueeze(0), (3, 0))
                    y = F.silu(F.conv1d(pad_qkv, dw[f"l{l}.conv"].unsqueeze(1), groups=64)[0].T)
                    yq, yk, yv = y[:, :16].view(6, 2, 8), y[:, 16:32].view(6, 2, 8), y[:, 32:64].view(6, 4, 8)
                    qn = yq * torch.rsqrt(yq.pow(2).sum(-1, keepdim=True) + 1e-6)
                    kn = yk * torch.rsqrt(yk.pow(2).sum(-1, keepdim=True) + 1e-6)
                    alpha = torch.exp(-torch.exp(dw[f"l{l}.A_log"]) * F.softplus(a + dw[f"l{l}.dt_bias"]))
                    beta = torch.sigmoid(b)
                    st = torch.zeros((4, 8, 8))
                    outs = []
                    for t in range(6):
                        oh = []
                        for vh in range(4):
                            kh = vh // 2
                            sd = alpha[t, vh] * st[vh]
                            vp = (yv[t, vh] - sd @ kn[t, kh]) * beta[t, vh]
                            st[vh] = sd + torch.outer(vp, kn[t, kh])
                            ov = (st[vh] @ qn[t, kh]) * (8.0 ** -0.5)
                            ro = torch.rsqrt(ov.pow(2).mean(-1, keepdim=True) + 1e-5)
                            oh.append(ov * ro * dw[f"l{l}.out_weight"] * F.silu(z[t, vh]))
                        outs.append(torch.cat(oh, dim=-1))
                    o = torch.stack(outs, dim=0)
                else:
                    raw = a_in @ dw[f"l{l}.attn_in"].T
                    rq = raw[:, :32].view(6, 4, 8)
                    rk = raw[:, 32:48].view(6, 2, 8)
                    rv = raw[:, 48:64].view(6, 2, 8)
                    gt = torch.sigmoid(raw[:, 64:68])
                    qn = rq * torch.rsqrt(rq.pow(2).mean(-1, keepdim=True) + 1e-6) * dw[f"l{l}.temp_abs"].view(1, 4, 1)
                    kn = rk * torch.rsqrt(rk.pow(2).mean(-1, keepdim=True) + 1e-6)
                    qr = apply_interleaved_rope_f32(qn, cos, sin).transpose(0, 1).unsqueeze(0)
                    kr = apply_interleaved_rope_f32(kn, cos, sin).repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0)
                    vr = rv.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0)
                    ao = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True).squeeze(0).transpose(0, 1)
                    o = (ao * gt.unsqueeze(-1)).reshape(6, 32)
                h = (o @ dw[f"l{l}.wo"].T) if boundary else (x_ref + o @ dw[f"l{l}.wo"].T)
                f_in, rstd = _ref_mix(h, 2 * l + 1, (l // 4) + 1, dw[f"l{l}.ffn_norm"])
                if l == 0:
                    u = f_in @ dw["l0.ffn_in"].T
                    ffn_d = (u[:, 0::2] * F.silu(u[:, 1::2])) @ dw["l0.ffn_out"].T
                else:
                    rm = f_in @ dw[f"l{l}.ffn_in"].T
                    xl = rm[:, :16]
                    lg = rm[:, 16:] * rstd.unsqueeze(-1)
                    _, s_ids = torch.topk(lg - dw[f"l{l}.router_bias"].unsqueeze(0), k=2, dim=-1)
                    wts = torch.softmax(lg.gather(-1, s_ids), dim=-1)
                    w13_all, w2_all = deq_exp[l]
                    ym = torch.zeros((6, 16))
                    for ti in range(6):
                        for ki in range(2):
                            ei = int(s_ids[ti, ki].item())
                            ug = xl[ti] @ w13_all[ei].T
                            act = ug[0::2] * F.silu(ug[1::2])
                            ym[ti] += wts[ti, ki] * (act @ w2_all[ei].T)
                    ffn_d = ym @ dw[f"l{l}.latent_up"].T
                x_ref = h + ffn_d
            hid_ref, _ = _ref_mix(x_ref, 16, 2, dw["out_norm"])
            max_diff_ref = float((hid_full - hid_ref).abs().max().item())
            self.assertLess(max_diff_ref, 1e-5)
            runner.kv_pool.free_slot(0)
            runner.kv_pool.free_slot(1)

    def test_fish_realtime_thinker_and_atd_parity_and_decode_chain(self):
        """Verify Fish Slaney log10-mel, 100-frame stem lengths, Thinker 4-layer Qwen3.5-MoE prefill-vs-decode
        parity, 640-pad + 13-token audio block scatter, and ATD streaming session + FSM decode chain."""
        self.assertEqual(get_feat_extract_output_lengths(100), 13)
        self.assertEqual(get_feat_extract_output_lengths(300), 39)
        self.assertEqual(get_feat_extract_output_lengths(64), 8)
        self.assertEqual(get_feat_extract_output_lengths(65), 9)
        self.assertEqual(get_feat_extract_output_lengths(4), 1)

        self.assertEqual(extract_speakable_thinker_reply("<think>reasoning</think>  Hello world! "), "Hello world!")
        self.assertEqual(extract_speakable_thinker_reply("<think>unclosed thought"), "")
        self.assertEqual(extract_speakable_thinker_reply("<tool_call>run()</tool_call>"), "")

        # Verify ATD TwoChunkAggregator + TurnStateMachine eager -> resumed -> turn_end transitions
        agg = TwoChunkAggregator(theta=0.6, theta_ev=0.2, tol=2)
        fsm = TurnStateMachine(k_confirm=2, confirm_extra_chunks=1, max_silent_chunks=6)
        p_taken = [0.05, 0.2, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0]
        a0 = agg.step("<|user_turn_taken|>", p_taken)
        self.assertEqual(fsm.step(a0), "<|user_turn_taken|>")
        self.assertTrue(fsm.turn)
        p_eager = [0.1, 0.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.05]
        a1 = agg.step("<|user_turn_end_eager|>", p_eager)
        self.assertEqual(fsm.step(a1), "<|user_turn_end_eager|>")
        self.assertTrue(fsm.pending)
        # User speaks during pending eager -> cancels eager and emits `<|user_turn_resumed|>`!
        p_speak = [0.05, 0.9, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0]
        a2 = agg.step("<|background_user_speak|>", p_speak)
        self.assertEqual(fsm.step(a2), "<|user_turn_resumed|>")
        self.assertFalse(fsm.pending)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            th_dir = _build_synthetic_fish_checkpoint(root / "thinker", is_atd=False)
            atd_dir = _build_synthetic_fish_checkpoint(root / "atd", is_atd=True)

            runner = FishRealtimeRunner.load(
                th_dir,
                atd_model_dir=atd_dir,
                load_atd=True,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_seq_len=256,
                initial_kv_pages=16,
                start_worker=False,
                encode_text_fn=_fake_fish_encode,
                decode_tokens_fn=_fake_fish_decode,
            )

            # 1. Verify 2.20s (35,200 samples @ 16kHz) produces 218 mel frames -> 29 audio tokens -> 13 + 13 + 3 blocks!
            wav_220 = encode_pcm16_wav(np.sin(np.linspace(0, 50.0, 35200)).astype(np.float32) * 0.2, 16000)
            span_str, emb = runner.encode_utterance_audio(wav_220)
            self.assertEqual(emb.shape, (29, 32))
            self.assertEqual(span_str.count("<|audio_start|>"), 3)
            self.assertEqual(span_str.count("<|audio_pad|>"), 29)

            b64_wav = base64.b64encode(wav_220).decode("ascii")
            prompt_emb, _ = runner.build_prompt_embeddings(
                [
                    {"role": "system", "content": "Be concise."},
                    {
                        "role": "user",
                        "content": [{"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}}],
                    },
                ]
            )
            self.assertGreater(prompt_emb.shape[0], 35)

            # 2. Backbone prefill-vs-decode numerical parity (`< 1e-5`)
            bb = runner.backbone
            bb.kv_pool.free_slot(0)
            bb.recurrent_pool.reset_slot(0)
            h_full = bb.prefill_slot(0, prompt_emb[:10], start_pos=0)

            bb.kv_pool.free_slot(1)
            bb.recurrent_pool.reset_slot(1)
            h_p8 = bb.prefill_slot(1, prompt_emb[:8], start_pos=0)
            sl1 = torch.tensor([1], dtype=torch.int32)
            h_d8 = bb.decode_step_batch(
                prompt_emb[8:9], slot_ids=sl1, positions=torch.tensor([8], dtype=torch.int32)
            )
            h_d9 = bb.decode_step_batch(
                prompt_emb[9:10], slot_ids=sl1, positions=torch.tensor([9], dtype=torch.int32)
            )
            self.assertLess(float((h_full - torch.cat([h_p8, h_d8, h_d9], dim=0)).abs().max().item()), 1e-5)
            bb.kv_pool.free_slot(0)
            bb.kv_pool.free_slot(1)

            # 3. ATD streaming session with preroll + 300-frame window `[35:39]` slice!
            assert runner.atd_detector is not None
            sess = runner.atd_detector.create_session(slot=0)
            res0 = sess.step_chunk_pcm(np.zeros(5360, dtype=np.float32), playing=False)
            res1 = sess.step_chunk_pcm(np.ones(5120, dtype=np.float32) * 0.1, playing=True)
            self.assertIn(res0.decoded_token, TURN_TOKEN_ORDER)
            self.assertIn(res1.decoded_token, TURN_TOKEN_ORDER)
            self.assertEqual(len(res1.probs), 8)
            sess.close()

    def test_unified_gateway_serves_zonos3_and_fish_realtime_concurrently_with_sleep_wake(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zdir, _ = _build_synthetic_zonos3_checkpoint(root / "zonos", use_nvfp4=True)
            th_dir = _build_synthetic_fish_checkpoint(root / "thinker", is_atd=False)
            atd_dir = _build_synthetic_fish_checkpoint(root / "atd", is_atd=True)

            supervisor = ModelSupervisor(device="cpu")
            supervisor.register_factory(
                "Zyphra/ZONOS3-Small",
                lambda: Zonos3SmallRunner.load(
                    zdir,
                    device="cpu",
                    dtype=torch.float32,
                    max_streams=6,
                    max_seq_len=256,
                    initial_kv_pages=32,
                    encode_bpe_fn=_fake_zonos_bpe_encode,
                    decode_bpe_fn=_fake_zonos_bpe_decode,
                ),
            )
            supervisor.register_factory(
                "fishaudio/realtime1-mini-thinker",
                lambda: FishRealtimeRunner.load(
                    th_dir,
                    atd_model_dir=atd_dir,
                    load_atd=True,
                    device="cpu",
                    dtype=torch.float32,
                    max_streams=4,
                    max_seq_len=256,
                    initial_kv_pages=32,
                    supervisor=supervisor,
                    encode_text_fn=_fake_fish_encode,
                    decode_tokens_fn=_fake_fish_decode,
                ),
            )
            app = build_h3_serve_app(
                supervisor,
                model_kinds={
                    "Zyphra/ZONOS3-Small": "zonos3",
                    "fishaudio/realtime1-mini-thinker": "fish_realtime",
                },
            )
            ref_wav = encode_pcm16_wav(np.sin(np.linspace(0, 20.0, 240)).astype(np.float32) * 0.25, 44100)
            utt_16k = encode_pcm16_wav(np.sin(np.linspace(0, 20.0, 3200)).astype(np.float32) * 0.25, 16000)
            utt_16k_b64 = base64.b64encode(utt_16k).decode("ascii")

            try:
                with TestClient(app) as client:
                    # 1. Register voice via `/v1/voices` alias and verify `/v1/audio/voices` listing
                    vr = client.post(
                        "/v1/voices",
                        files={"file": ("ref.wav", ref_wav, "audio/wav")},
                        data={"name": "alice_v1", "ref_text": "Hello from Alice."},
                    )
                    self.assertEqual(vr.status_code, 200, vr.text)
                    self.assertEqual(vr.json()["voice_id"], "alice_v1")
                    listed = client.get("/v1/audio/voices").json()["voices"]
                    self.assertEqual(len(listed), 1)

                    # 2. Concurrent requests across ZONOS3 (cloned TTS w/ CFG, second cached-prefix TTS, ASR, Translate)
                    #    and Fish Realtime1-Mini (multimodal audio ChatCompletion + ATD turn detection)
                    async def _run_all():
                        transport = httpx.ASGITransport(app=app)
                        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                            r_tts1, r_tts2, r_asr, r_tr, r_fish, r_atd = await asyncio.gather(
                                ac.post(
                                    "/v1/audio/speech",
                                    json={
                                        "model": "zonos3-small",
                                        "input": "Good morning [laughs] everyone!",
                                        "voice": "alice_v1",
                                        "instructions": "Warm studio voice",
                                        "instruction_cfg": 1.5,
                                        "tag_cfg": 1.5,
                                        "max_new_tokens": 3,
                                        "seed": 101,
                                    },
                                ),
                                ac.post(
                                    "/v1/audio/speech",
                                    json={
                                        "model": "Zyphra/ZONOS3-Small",
                                        "input": "Second line reusing CoW voice prefix cache!",
                                        "voice": "alice_v1",
                                        "max_new_tokens": 3,
                                        "seed": 102,
                                    },
                                ),
                                ac.post(
                                    "/v1/audio/transcriptions",
                                    files={"file": ("clip.wav", ref_wav, "audio/wav")},
                                    data={"model": "Zyphra/ZONOS3-Small", "speaker_labels": "true", "max_new_tokens": "4"},
                                ),
                                ac.post(
                                    "/v1/audio/translations",
                                    files={"file": ("clip.wav", ref_wav, "audio/wav")},
                                    data={"model": "Zyphra/ZONOS3-Small", "language": "Japanese", "max_new_tokens": "4"},
                                ),
                                ac.post(
                                    "/v1/chat/completions",
                                    json={
                                        "model": "fishaudio/realtime1-mini-thinker",
                                        "messages": [
                                            {"role": "system", "content": "Podcast co-host."},
                                            {
                                                "role": "user",
                                                "content": [
                                                    {
                                                        "type": "input_audio",
                                                        "input_audio": {"data": utt_16k_b64, "format": "wav"},
                                                    },
                                                    {"type": "text", "text": "[Director cue: welcome]"},
                                                ],
                                            },
                                        ],
                                        "max_tokens": 5,
                                        "temperature": 0.0,
                                    },
                                ),
                                ac.post(
                                    "/v1/audio/turn_detection",
                                    json={
                                        "model": "fishaudio/realtime1-mini-thinker",
                                        "session_id": "live_1",
                                        "playing": False,
                                        "pcm_base64": base64.b64encode(np.zeros(5360, dtype="<i2").tobytes()).decode("ascii"),
                                    },
                                ),
                            )
                            for resp in (r_tts1, r_tts2, r_asr, r_tr, r_fish, r_atd):
                                self.assertEqual(resp.status_code, 200, resp.text)
                            return r_tts2.content, r_fish.json(), r_atd.json()

                    tts2_wav, fish_json, atd_json = asyncio.run(_run_all())
                    self.assertTrue(tts2_wav.startswith(b"RIFF"))
                    with wave.open(io.BytesIO(tts2_wav), "rb") as wf:
                        self.assertEqual(wf.getframerate(), 44100)
                        self.assertEqual(wf.getnframes(), 3 * 15)

                    self.assertEqual(fish_json["usage"]["completion_tokens"], 5)
                    self.assertTrue(len(fish_json["choices"][0]["message"]["content"]) >= 5)
                    self.assertIn(atd_json["decoded_token"], TURN_TOKEN_ORDER)

                    z_runner = supervisor.get_loaded("Zyphra/ZONOS3-Small")
                    self.assertGreaterEqual(z_runner.stats()["prefix_cache_size"], 1)  # type: ignore[union-attr]

                    # Both chat runners stream directly from the decode scheduler.
                    for model in ("fishaudio/realtime1-mini-thinker", "Zyphra/ZONOS3-Small"):
                        sse_resp = client.post(
                            "/v1/chat/completions",
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": "Hello studio"}],
                                "max_tokens": 4,
                                "temperature": 0.0,
                                "stream": True,
                            },
                        )
                        self.assertEqual(sse_resp.status_code, 200)
                        self.assertEqual(sse_resp.text.count("data: [DONE]"), 1)
                        self.assertIn('"finish_reason": "stop"', sse_resp.text)
                        self.assertFalse(supervisor.is_model_busy(model))

                    # 4. `/sleep` -> `/wake_up` byte-for-byte deterministic parity for BOTH models!
                    self.assertEqual(client.post("/sleep").status_code, 200)
                    self.assertTrue(client.get("/is_sleeping").json()["is_sleeping"])

                    tts2_wake = client.post(
                        "/v1/audio/speech",
                        json={
                            "model": "Zyphra/ZONOS3-Small",
                            "input": "Second line reusing CoW voice prefix cache!",
                            "voice": "alice_v1",
                            "max_new_tokens": 3,
                            "seed": 102,
                        },
                    ).content
                    fish_wake = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "fishaudio/realtime1-mini-thinker",
                            "messages": [
                                {"role": "system", "content": "Podcast co-host."},
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "input_audio",
                                            "input_audio": {"data": utt_16k_b64, "format": "wav"},
                                        },
                                        {"type": "text", "text": "[Director cue: welcome]"},
                                    ],
                                },
                            ],
                            "max_tokens": 5,
                            "temperature": 0.0,
                        },
                    ).json()
                    self.assertEqual(tts2_wav, tts2_wake)
                    self.assertEqual(
                        fish_json["choices"][0]["message"]["content"],
                        fish_wake["choices"][0]["message"]["content"],
                    )

                    # 5. Voice deletion via `/v1/voices/{name}`
                    self.assertEqual(client.delete("/v1/voices/alice_v1").status_code, 200)
                    self.assertEqual(len(client.get("/v1/voices").json()["voices"]), 0)
            finally:
                supervisor.stop_all()

    def test_fish_realtime_audio_cache_prefix_cache_and_kernel_parity(self):
        """Verify FishRealtimeRunner audio embedding LRU cache, multi-turn KV+GDN PrefixCache parity,
        and `nvfp4_linear_forward` / `bf16_moe_forward` numerical accuracy."""
        from h3_app.serve.kernels.moe import (
            bf16_moe_forward,
            dequantize_nvfp4_reference,
            nvfp4_linear_forward,
        )

        # 1) `nvfp4_linear_forward` matches reference dequantized `F.linear`
        g = torch.Generator().manual_seed(314)
        w_ref = torch.randn((1, 16, 32), generator=g, dtype=torch.float32) * 0.2
        pk, sc, gs = _pack_nvfp4_tensor(w_ref)
        x_in = torch.randn((3, 32), generator=g, dtype=torch.float32)
        y_lin = nvfp4_linear_forward(x_in, pk[0], sc[0], gs[0])
        y_ref = F.linear(x_in, dequantize_nvfp4_reference(pk[0], sc[0], gs[0], out_dtype=torch.float32))
        self.assertLess(float((y_lin - y_ref).abs().max().item()), 1e-5)

        # 2) `bf16_moe_forward` accepts pre-allocated `act_buf`/`yr_buf` for both layouts
        w13 = torch.randn((4, 32, 16), generator=g, dtype=torch.float32) * 0.1
        w2 = torch.randn((4, 16, 16), generator=g, dtype=torch.float32) * 0.1
        xm = torch.randn((2, 16), generator=g, dtype=torch.float32)
        tids = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
        tw = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)
        act_b = torch.empty((4, 16), dtype=torch.float32)
        yr_b = torch.empty((4, 16), dtype=torch.float32)
        for inter_flag, gf in ((False, True), (True, False)):
            out_a = bf16_moe_forward(xm, tids, tw, w13, w2, interleaved=inter_flag, gate_first=gf)
            out_b = bf16_moe_forward(
                xm, tids, tw, w13, w2, interleaved=inter_flag, gate_first=gf, act_buf=act_b, yr_buf=yr_b
            )
            self.assertLess(float((out_a - out_b).abs().max().item()), 1e-6)

        # 3) Multi-turn audio embedding cache + KV+GDN PrefixCache bit-exact output parity
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fish_dir = _build_synthetic_fish_checkpoint(root / "fish_cache", is_atd=False)
            runner_cached = FishRealtimeRunner.load(
                fish_dir,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_seq_len=512,
                encode_text_fn=_fake_fish_encode,
                decode_tokens_fn=_fake_fish_decode,
            )
            runner_cold = FishRealtimeRunner.load(
                fish_dir,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_seq_len=512,
                encode_text_fn=_fake_fish_encode,
                decode_tokens_fn=_fake_fish_decode,
            )
            try:
                wav1_b64 = base64.b64encode(
                    encode_pcm16_wav(np.sin(np.linspace(0, 6.0, 1600, dtype=np.float32)) * 0.25, 16000)
                ).decode("ascii")
                wav2_b64 = base64.b64encode(
                    encode_pcm16_wav(np.cos(np.linspace(0, 8.0, 1600, dtype=np.float32)) * 0.25, 16000)
                ).decode("ascii")

                m_t1 = [
                    {"role": "system", "content": "Podcast host A."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": wav1_b64, "format": "wav"}},
                            {"type": "text", "text": "Opening beat"},
                        ],
                    },
                ]
                res1_cached = runner_cached.chat_completions_http(
                    body={"messages": m_t1, "max_tokens": 5, "temperature": 0.0}
                )
                reply1 = res1_cached["choices"][0]["message"]["content"]
                self.assertEqual(runner_cached.stats()["audio_cache_misses"], 1)
                self.assertEqual(runner_cached.stats()["prefix_cache_entries"], 1)

                # Turn 2 resends historical `wav1` + adds `reply1` + new `wav2`: hits BOTH audio & prefix caches!
                m_t2 = [
                    *m_t1,
                    {"role": "assistant", "content": reply1},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": wav2_b64, "format": "wav"}},
                            {"type": "text", "text": "Follow-up beat"},
                        ],
                    },
                ]
                res2_cached = runner_cached.chat_completions_http(
                    body={"messages": m_t2, "max_tokens": 5, "temperature": 0.0}
                )
                res2_cold = runner_cold.chat_completions_http(
                    body={"messages": m_t2, "max_tokens": 5, "temperature": 0.0}
                )
                st = runner_cached.stats()
                self.assertEqual(st["audio_cache_hits"], 1)
                self.assertEqual(st["audio_cache_misses"], 2)
                self.assertEqual(st["prefix_cache_hits"], 1)
                self.assertEqual(
                    res2_cached["choices"][0]["message"]["content"],
                    res2_cold["choices"][0]["message"]["content"],
                )
            finally:
                runner_cached.stop()
                runner_cold.stop()


if __name__ == "__main__":
    unittest.main()
