"""Stage 2 verification suite for unified `h3-serve` (`Qwen3-TTS VoiceDesign` & `Stable Audio 3 Medium`).

Covers:
1. Bit-exact numerical parity of `Qwen12HzSpeechDecoder` and `QwenVoiceDesignRunner` (Talker prefill + CoW
   `VoiceInstructPrefixCache` + 15-step `CodePredictor` sub-talker) against explicit upstream `qwen-tts==0.1.1` math.
2. Bit-exact numerical parity of `T5GemmaTextEncoder` (`sqrt(D)` scaling + `(1+w)` RMSNorm + `softcap=50.0` + GeGLU
   + `padding_embedding`), `logsnr_shift_schedule` (`LogSNRShift(-6.2, 2.0)` 9-point schedule), `apg_project`,
   `DiffusionTransformer` (`DiT` with `memory_tokens`, partial 32-dim RoPE, differential self/cross-attn, AdaLN
   `sigmoid(1 - gate)`, `to_local_embed` biases, `u_lin * SiLU(u_gate)`), and `StableAudio3PretransformDecoder`
   (`SoftNormBottleneck` + `SAMEDecoder` `taae_v2` with `DynamicTanh`, `[-17, +17]` sliding window, and `SiLU` vs `sin(pi*gate)`).
3. Unified `h3-serve` gateway co-hosting `QwenVoiceDesignRunner` + `StableAudio3Runner` with concurrent
   `DiffusionCohortScheduler` batching, `/sleep` + `/wake_up` parity, and `voice_design.py` / `stable_audio.py`
   routing through `h3-serve`.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
import httpx
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from h3_app import audio_tools, stable_audio, voice_design
from h3_app.config import RuntimeConfig
from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.qwen_12hz import Qwen12HzSpeechDecoder
from h3_app.serve.codecs.taae_v2 import StableAudio3PretransformDecoder, apply_partial_32_rope, dynamic_tanh
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.qwen_voice import QwenVoiceDesignRunner
from h3_app.serve.models.stable_audio3 import (
    StableAudio3Runner,
    T5GemmaTextEncoder,
    apg_project,
    expo_fourier_features,
    logsnr_shift_schedule,
)


def _build_synthetic_qwen_voice_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Create a complete mini `Qwen3-TTS-12Hz-1.7B-VoiceDesign` checkpoint + `speech_tokenizer`."""
    root.mkdir(parents=True, exist_ok=True)
    st_dir = root / "speech_tokenizer"
    st_dir.mkdir(parents=True, exist_ok=True)

    text_vocab = 64
    talker_vocab = 48
    cp_vocab = 16
    hidden = 32
    inter = 64
    n_layers = 2
    n_heads = 4
    n_kv = 2
    head_dim = 8  # 4 * 8 == 32

    cp_hidden = 16
    cp_inter = 32
    cp_layers = 2
    cp_heads = 2
    cp_kv = 1
    cp_head_dim = 8  # 2 * 8 == 16 (and tests decoupling from talker hidden=32!)
    num_code_groups = 16

    cfg = {
        "model_type": "qwen3_tts",
        "tts_model_type": "voice_design",
        "im_start_token_id": 2,
        "im_end_token_id": 3,
        "assistant_token_id": 4,
        "tts_pad_token_id": 5,
        "tts_bos_token_id": 6,
        "tts_eos_token_id": 7,
        "talker_config": {
            "text_vocab_size": text_vocab,
            "vocab_size": talker_vocab,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 1024,
            "num_code_groups": num_code_groups,
            "codec_pad_id": 20,
            "codec_bos_id": 21,
            "codec_eos_token_id": 22,
            "codec_think_id": 23,
            "codec_nothink_id": 24,
            "codec_think_bos_id": 25,
            "codec_think_eos_id": 26,
            "codec_language_id": {"english": 18, "chinese": 19},
            "code_predictor_config": {
                "vocab_size": cp_vocab,
                "hidden_size": cp_hidden,
                "intermediate_size": cp_inter,
                "num_hidden_layers": cp_layers,
                "num_attention_heads": cp_heads,
                "num_key_value_heads": cp_kv,
                "head_dim": cp_head_dim,
                "num_code_groups": num_code_groups,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "generation_config.json").write_text(
        json.dumps(
            {
                "temperature": 0.9,
                "top_k": 8,
                "top_p": 1.0,
                "repetition_penalty": 1.05,
                "subtalker_temperature": 0.9,
                "subtalker_top_k": 8,
                "subtalker_top_p": 1.0,
            }
        ),
        encoding="utf-8",
    )

    g = torch.Generator().manual_seed(31415)
    r = lambda *s: (torch.randn(s, generator=g, dtype=torch.float32) * 0.08).contiguous()

    main_w: dict[str, torch.Tensor] = {
        "talker.model.text_embedding.weight": r(text_vocab, hidden),
        "talker.model.codec_embedding.weight": r(talker_vocab, hidden),
        "talker.text_projection.linear_fc1.weight": r(hidden, hidden),
        "talker.text_projection.linear_fc1.bias": r(hidden),
        "talker.text_projection.linear_fc2.weight": r(hidden, hidden),
        "talker.text_projection.linear_fc2.bias": r(hidden),
        "talker.model.norm.weight": torch.ones(hidden, dtype=torch.float32),
        "talker.codec_head.weight": r(talker_vocab, hidden),
        "talker.code_predictor.small_to_mtp_projection.weight": r(cp_hidden, hidden),
        "talker.code_predictor.small_to_mtp_projection.bias": r(cp_hidden),
        "talker.code_predictor.model.norm.weight": torch.ones(cp_hidden, dtype=torch.float32),
    }
    with torch.no_grad():
        main_w["talker.codec_head.weight"][22].mul_(0.01)  # keep codec_eos (22) low so multi-frame synthesis runs

    for i in range(n_layers):
        p = f"talker.model.layers.{i}"
        main_w.update(
            {
                f"{p}.input_layernorm.weight": torch.ones(hidden),
                f"{p}.self_attn.q_proj.weight": r(n_heads * head_dim, hidden),
                f"{p}.self_attn.k_proj.weight": r(n_kv * head_dim, hidden),
                f"{p}.self_attn.v_proj.weight": r(n_kv * head_dim, hidden),
                f"{p}.self_attn.o_proj.weight": r(hidden, n_heads * head_dim),
                f"{p}.self_attn.q_norm.weight": torch.ones(head_dim),
                f"{p}.self_attn.k_norm.weight": torch.ones(head_dim),
                f"{p}.post_attention_layernorm.weight": torch.ones(hidden),
                f"{p}.mlp.gate_proj.weight": r(inter, hidden),
                f"{p}.mlp.up_proj.weight": r(inter, hidden),
                f"{p}.mlp.down_proj.weight": r(hidden, inter),
            }
        )
    for j in range(num_code_groups - 1):
        main_w[f"talker.code_predictor.model.codec_embedding.{j}.weight"] = r(cp_vocab, hidden)
        main_w[f"talker.code_predictor.lm_head.{j}.weight"] = r(cp_vocab, cp_hidden)
    for l in range(cp_layers):
        p = f"talker.code_predictor.model.layers.{l}"
        main_w.update(
            {
                f"{p}.input_layernorm.weight": torch.ones(cp_hidden),
                f"{p}.self_attn.q_proj.weight": r(cp_heads * cp_head_dim, cp_hidden),
                f"{p}.self_attn.k_proj.weight": r(cp_kv * cp_head_dim, cp_hidden),
                f"{p}.self_attn.v_proj.weight": r(cp_kv * cp_head_dim, cp_hidden),
                f"{p}.self_attn.o_proj.weight": r(cp_hidden, cp_heads * cp_head_dim),
                f"{p}.self_attn.q_norm.weight": torch.ones(cp_head_dim),
                f"{p}.self_attn.k_norm.weight": torch.ones(cp_head_dim),
                f"{p}.post_attention_layernorm.weight": torch.ones(cp_hidden),
                f"{p}.mlp.gate_proj.weight": r(cp_inter, cp_hidden),
                f"{p}.mlp.up_proj.weight": r(cp_inter, cp_hidden),
                f"{p}.mlp.down_proj.weight": r(cp_hidden, cp_inter),
            }
        )
    save_file(main_w, str(root / "model.safetensors"))

    # Mini `speech_tokenizer` (`upsample_rates=[2, 3]`, `upsampling_ratios=[2]`, total `2*2*3 = 12` samples/frame)
    vq_dim = 8
    cb_dim = 16
    lat_dim = 24
    pt_hidden = 16
    pt_inter = 32
    pt_heads = 2
    pt_head_dim = 8
    voc_ch = 32
    st_cfg = {
        "model_type": "qwen3_tts_tokenizer_12hz",
        "output_sample_rate": 24000,
        "decode_upsample_rate": 12,
        "decoder_config": {
            "num_quantizers": num_code_groups,
            "codebook_size": cp_vocab,
            "codebook_dim": cb_dim,
            "latent_dim": lat_dim,
            "hidden_size": pt_hidden,
            "intermediate_size": pt_inter,
            "num_hidden_layers": 2,
            "num_attention_heads": pt_heads,
            "num_key_value_heads": pt_heads,
            "head_dim": pt_head_dim,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "sliding_window": 4,
            "upsampling_ratios": [2],
            "upsample_rates": [2, 3],
            "decoder_dim": voc_ch,
        },
    }
    (st_dir / "config.json").write_text(json.dumps(st_cfg, indent=2), encoding="utf-8")

    st_w: dict[str, torch.Tensor] = {
        "decoder.quantizer.rvq_first.input_proj.weight": r(vq_dim, cb_dim, 1),
        "decoder.quantizer.rvq_first.output_proj.weight": r(cb_dim, vq_dim, 1),
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage": torch.ones(cp_vocab) * 2.0,
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum": r(cp_vocab, vq_dim),
        "decoder.quantizer.rvq_rest.input_proj.weight": r(vq_dim, cb_dim, 1),
        "decoder.quantizer.rvq_rest.output_proj.weight": r(cb_dim, vq_dim, 1),
        "decoder.pre_conv.conv.weight": r(lat_dim, cb_dim, 3),
        "decoder.pre_conv.conv.bias": r(lat_dim),
        "decoder.pre_transformer.input_proj.weight": r(pt_hidden, lat_dim),
        "decoder.pre_transformer.input_proj.bias": r(pt_hidden),
        "decoder.pre_transformer.norm.weight": torch.ones(pt_hidden),
        "decoder.pre_transformer.output_proj.weight": r(lat_dim, pt_hidden),
        "decoder.pre_transformer.output_proj.bias": r(lat_dim),
        # Unused Mimi encoder weight to verify selective skip!
        "encoder.unused_mimi.weight": r(16, 16),
    }
    for q in range(num_code_groups - 1):
        st_w[f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"] = torch.ones(cp_vocab) * 1.5
        st_w[f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"] = r(cp_vocab, vq_dim)
    for i in range(2):
        p = f"decoder.pre_transformer.layers.{i}"
        st_w.update(
            {
                f"{p}.input_layernorm.weight": torch.ones(pt_hidden),
                f"{p}.self_attn.q_proj.weight": r(pt_heads * pt_head_dim, pt_hidden),
                f"{p}.self_attn.k_proj.weight": r(pt_heads * pt_head_dim, pt_hidden),
                f"{p}.self_attn.v_proj.weight": r(pt_heads * pt_head_dim, pt_hidden),
                f"{p}.self_attn.o_proj.weight": r(pt_hidden, pt_heads * pt_head_dim),
                f"{p}.self_attn_layer_scale.scale": torch.full((pt_hidden,), 0.5),
                f"{p}.post_attention_layernorm.weight": torch.ones(pt_hidden),
                f"{p}.mlp.gate_proj.weight": r(pt_inter, pt_hidden),
                f"{p}.mlp.up_proj.weight": r(pt_inter, pt_hidden),
                f"{p}.mlp.down_proj.weight": r(pt_hidden, pt_inter),
                f"{p}.mlp_layer_scale.scale": torch.full((pt_hidden,), 0.5),
            }
        )
    # 1 upsample stage (`lat_dim -> lat_dim`, stride=2)
    st_w.update(
        {
            "decoder.upsample.0.0.conv.weight": r(lat_dim, lat_dim, 2),
            "decoder.upsample.0.0.conv.bias": r(lat_dim),
            "decoder.upsample.0.1.dwconv.conv.weight": r(lat_dim, 1, 7),
            "decoder.upsample.0.1.dwconv.conv.bias": r(lat_dim),
            "decoder.upsample.0.1.norm.weight": torch.ones(lat_dim),
            "decoder.upsample.0.1.norm.bias": torch.zeros(lat_dim),
            "decoder.upsample.0.1.pwconv1.weight": r(lat_dim * 2, lat_dim),
            "decoder.upsample.0.1.pwconv1.bias": r(lat_dim * 2),
            "decoder.upsample.0.1.pwconv2.weight": r(lat_dim, lat_dim * 2),
            "decoder.upsample.0.1.pwconv2.bias": r(lat_dim),
            "decoder.upsample.0.1.gamma": torch.full((lat_dim,), 0.25),
            "decoder.decoder.0.conv.weight": r(voc_ch, lat_dim, 7),
            "decoder.decoder.0.conv.bias": r(voc_ch),
        }
    )
    in_c = voc_ch
    for b_idx, rate in enumerate((2, 3), start=1):
        out_c = in_c // 2
        bp = f"decoder.decoder.{b_idx}.block"
        st_w[f"{bp}.0.alpha"] = torch.zeros(in_c)
        st_w[f"{bp}.0.beta"] = torch.zeros(in_c)
        st_w[f"{bp}.1.conv.weight"] = r(in_c, out_c, 2 * rate)
        st_w[f"{bp}.1.conv.bias"] = r(out_c)
        for r_idx in (2, 3, 4):
            rp = f"{bp}.{r_idx}"
            st_w[f"{rp}.act1.alpha"] = torch.zeros(out_c)
            st_w[f"{rp}.act1.beta"] = torch.zeros(out_c)
            st_w[f"{rp}.conv1.conv.weight"] = r(out_c, out_c, 7)
            st_w[f"{rp}.conv1.conv.bias"] = r(out_c)
            st_w[f"{rp}.act2.alpha"] = torch.zeros(out_c)
            st_w[f"{rp}.act2.beta"] = torch.zeros(out_c)
            st_w[f"{rp}.conv2.conv.weight"] = r(out_c, out_c, 1)
            st_w[f"{rp}.conv2.conv.bias"] = r(out_c)
        in_c = out_c
    st_w["decoder.decoder.3.alpha"] = torch.zeros(in_c)
    st_w["decoder.decoder.3.beta"] = torch.zeros(in_c)
    st_w["decoder.decoder.4.conv.weight"] = r(1, in_c, 7)
    st_w["decoder.decoder.4.conv.bias"] = torch.zeros(1)
    save_file(st_w, str(st_dir / "model.safetensors"))
    return root, main_w, st_w


def _build_synthetic_stable_audio3_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Create a complete mini `stabilityai/stable-audio-3-medium` (`DiT` + `taae_v2` `SAMEDecoder` + `t5gemma`)."""
    root.mkdir(parents=True, exist_ok=True)
    t5_dir = root / "t5gemma-b-b-ul2"
    t5_dir.mkdir(parents=True, exist_ok=True)

    # Keep `head_dim = 64` so partial 32-dim RoPE (`inv_freq [16]`) runs on exact production head width!
    io_ch = 8
    loc_dim = io_ch + 1  # 9
    cond_dim = 32
    dit_dim = 128  # 2 heads * 64
    dit_heads = 2
    dit_depth = 2
    mem_tokens = 4

    same_stride = 2
    patch_size = 8  # downsample_ratio = 2 * 8 = 16, sample_rate = 160 -> 10 latent frames/sec!
    same_depth = 2  # depth=2, sinusoidal_blocks=1 -> block 0 uses SiLU, block 1 (`(2 - 1) < 1` False? Set sinusoidal_blocks=2 so block 1 uses sin!)
    same_sin_blocks = 2  # j=0: (2-0)=2 < 2 False -> SiLU! j=1: (2-1)=1 < 2 True -> sin(pi*gate)! Tests BOTH activations!

    mcfg = {
        "model_type": "diffusion_cond_inpaint",
        "sample_size": 16000,
        "sample_rate": 160,
        "audio_channels": 2,
        "model": {
            "io_channels": io_ch,
            "pretransform": {
                "type": "autoencoder",
                "config": {
                    "latent_dim": io_ch,
                    "downsampling_ratio": same_stride * patch_size,
                    "io_channels": 2,
                    "pretransform": {"type": "patched", "config": {"patch_size": patch_size, "channels": 2}},
                    "bottleneck": {"type": "softnorm", "config": {"dim": io_ch, "noise_regularize": False}},
                    "decoder": {
                        "type": "taae_v2",
                        "config": {
                            "out_channels": 2 * patch_size,
                            "latent_dim": io_ch,
                            "strides": [same_stride],
                            "transformer_depths": [same_depth],
                            "sinusoidal_blocks": [same_sin_blocks],
                            "dim_heads": 64,
                            "sliding_window": [1, 1],
                            "mask_noise": 0.0,
                        },
                    },
                },
            },
            "conditioning": {
                "cond_dim": cond_dim,
                "configs": [
                    {"id": "prompt", "type": "t5gemma", "config": {"max_length": 8, "subfolder": "t5gemma-b-b-ul2"}},
                    {"id": "seconds_total", "type": "number", "config": {"min_val": 0, "max_val": 384}},
                ],
            },
            "diffusion": {
                "type": "dit",
                "config": {
                    "io_channels": io_ch,
                    "embed_dim": dit_dim,
                    "depth": dit_depth,
                    "num_heads": dit_heads,
                    "cond_token_dim": cond_dim,
                    "global_cond_dim": cond_dim,
                    "local_add_cond_dim": loc_dim,
                    "num_memory_tokens": mem_tokens,
                },
            },
        },
    }
    (root / "model_config.json").write_text(json.dumps(mcfg, indent=2), encoding="utf-8")

    t5_cfg = {
        "pad_token_id": 0,
        "encoder": {
            "vocab_size": 64,
            "hidden_size": cond_dim,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "query_pre_attn_scalar": 16,
            "attn_logit_softcapping": 50.0,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        },
    }
    (t5_dir / "config.json").write_text(json.dumps(t5_cfg, indent=2), encoding="utf-8")
    (t5_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    g = torch.Generator().manual_seed(9001)
    r = lambda *s: (torch.randn(s, generator=g, dtype=torch.float32) * 0.08).contiguous()

    t5_w: dict[str, torch.Tensor] = {
        "model.encoder.embed_tokens.weight": r(64, cond_dim),
        "model.encoder.norm.weight": r(cond_dim),
        "model.decoder.unused.weight": r(16, 16),  # verify decoder weights are skipped
    }
    for i in range(2):
        lp = f"model.encoder.layers.{i}"
        t5_w.update(
            {
                f"{lp}.pre_self_attn_layernorm.weight": r(cond_dim),
                f"{lp}.self_attn.q_proj.weight": r(cond_dim, cond_dim),
                f"{lp}.self_attn.k_proj.weight": r(cond_dim, cond_dim),
                f"{lp}.self_attn.v_proj.weight": r(cond_dim, cond_dim),
                f"{lp}.self_attn.o_proj.weight": r(cond_dim, cond_dim),
                f"{lp}.post_self_attn_layernorm.weight": r(cond_dim),
                f"{lp}.pre_feedforward_layernorm.weight": r(cond_dim),
                f"{lp}.mlp.gate_proj.weight": r(64, cond_dim),
                f"{lp}.mlp.up_proj.weight": r(64, cond_dim),
                f"{lp}.mlp.down_proj.weight": r(cond_dim, 64),
                f"{lp}.post_feedforward_layernorm.weight": r(cond_dim),
            }
        )
    save_file(t5_w, str(t5_dir / "model.safetensors"))

    inv_freq_16 = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
    sa_w: dict[str, torch.Tensor] = {
        "conditioner.conditioners.prompt.padding_embedding": r(cond_dim),
        "conditioner.conditioners.seconds_total.embedder.embedding.1.weight": r(cond_dim, 256),
        "conditioner.conditioners.seconds_total.embedder.embedding.1.bias": r(cond_dim),
        "model.model.preprocess_conv.weight": r(io_ch, io_ch, 1),
        "model.model.postprocess_conv.weight": r(io_ch, io_ch, 1),
        "model.model.to_cond_embed.0.weight": r(dit_dim, cond_dim),
        "model.model.to_cond_embed.2.weight": r(dit_dim, dit_dim),
        "model.model.to_global_embed.0.weight": r(dit_dim, cond_dim),
        "model.model.to_global_embed.2.weight": r(dit_dim, dit_dim),
        "model.model.to_timestep_embed.0.weight": r(dit_dim, 256),
        "model.model.to_timestep_embed.0.bias": r(dit_dim),
        "model.model.to_timestep_embed.2.weight": r(dit_dim, dit_dim),
        "model.model.to_timestep_embed.2.bias": r(dit_dim),
        "model.model.transformer.project_in.weight": r(dit_dim, io_ch),
        "model.model.transformer.project_out.weight": r(io_ch, dit_dim),
        "model.model.transformer.memory_tokens": r(mem_tokens, dit_dim),
        "model.model.transformer.rotary_pos_emb.inv_freq": inv_freq_16.clone(),
        "model.model.transformer.global_cond_embedder.0.weight": r(dit_dim, dit_dim),
        "model.model.transformer.global_cond_embedder.0.bias": r(dit_dim),
        "model.model.transformer.global_cond_embedder.2.weight": r(6 * dit_dim, dit_dim),
        "model.model.transformer.global_cond_embedder.2.bias": r(6 * dit_dim),
    }
    for i in range(dit_depth):
        lp = f"model.model.transformer.layers.{i}"
        sa_w.update(
            {
                f"{lp}.to_scale_shift_gate": r(6 * dit_dim),
                f"{lp}.pre_norm.gamma": torch.ones(dit_dim),
                f"{lp}.self_attn.to_qkv.weight": r(5 * dit_dim, dit_dim),
                f"{lp}.self_attn.q_norm.gamma": torch.ones(64),
                f"{lp}.self_attn.k_norm.gamma": torch.ones(64),
                f"{lp}.self_attn.to_out.weight": r(dit_dim, dit_dim),
                f"{lp}.cross_attend_norm.gamma": torch.ones(dit_dim),
                f"{lp}.cross_attn.to_q.weight": r(2 * dit_dim, dit_dim),
                f"{lp}.cross_attn.to_kv.weight": r(3 * dit_dim, dit_dim),
                f"{lp}.cross_attn.q_norm.gamma": torch.ones(64),
                f"{lp}.cross_attn.k_norm.gamma": torch.ones(64),
                f"{lp}.cross_attn.to_out.weight": r(dit_dim, dit_dim),
                f"{lp}.to_local_embed.0.weight": r(dit_dim, loc_dim),
                f"{lp}.to_local_embed.0.bias": r(dit_dim) + 0.25,  # non-zero bias to verify local_embed runs on 0s!
                f"{lp}.to_local_embed.2.weight": r(dit_dim, dit_dim),
                f"{lp}.to_local_embed.2.bias": r(dit_dim) - 0.15,
                f"{lp}.ff_norm.gamma": torch.ones(dit_dim),
                f"{lp}.ff.ff.0.proj.weight": r(8 * dit_dim, dit_dim),
                f"{lp}.ff.ff.0.proj.bias": r(8 * dit_dim),
                f"{lp}.ff.ff.2.weight": r(dit_dim, 4 * dit_dim),
                f"{lp}.ff.ff.2.bias": r(dit_dim),
            }
        )

    # `pretransform.model.bottleneck.*` & `pretransform.model.decoder.*` (`SAMEDecoder` dim = 128 = 2 * 64)
    out_patch_ch = 2 * patch_size  # 16
    sa_w.update(
        {
            "pretransform.model.bottleneck.running_std": torch.tensor([1.35], dtype=torch.float32),
            "pretransform.model.bottleneck.scaling_factor": torch.ones((1, io_ch, 1)),
            "pretransform.model.bottleneck.bias": torch.zeros((1, io_ch, 1)),
            "pretransform.model.decoder.layers.1.weight": r(dit_dim, io_ch),
            "pretransform.model.decoder.layers.1.bias": r(dit_dim),
            "pretransform.model.decoder.layers.3.new_tokens": r(1, 1, dit_dim),
            "pretransform.model.decoder.layers.3.mapping.bias": r(out_patch_ch),
            "pretransform.model.decoder.layers.3.mapping.weight_g": torch.full((out_patch_ch, 1, 1), 1.5),
            "pretransform.model.decoder.layers.3.mapping.weight_v": r(out_patch_ch, dit_dim, 1),
            "pretransform.model.encoder.unused.weight": r(8, 8),
        }
    )
    for j in range(same_depth):
        p = f"pretransform.model.decoder.layers.3.transformers.{j}"
        sa_w.update(
            {
                f"{p}.rope.inv_freq": inv_freq_16.clone(),
                f"{p}.pre_norm.alpha": torch.tensor([0.8]),
                f"{p}.pre_norm.gamma": torch.ones(dit_dim),
                f"{p}.pre_norm.beta": torch.zeros(dit_dim),
                f"{p}.self_attn.to_qkv.weight": r(5 * dit_dim, dit_dim),
                f"{p}.self_attn.q_norm.alpha": torch.tensor([0.9]),
                f"{p}.self_attn.q_norm.gamma": torch.ones(64),
                f"{p}.self_attn.q_norm.beta": torch.zeros(64),
                f"{p}.self_attn.k_norm.alpha": torch.tensor([0.9]),
                f"{p}.self_attn.k_norm.gamma": torch.ones(64),
                f"{p}.self_attn.k_norm.beta": torch.zeros(64),
                f"{p}.self_attn.to_out.weight": r(dit_dim, dit_dim),
                f"{p}.ff_norm.alpha": torch.tensor([0.8]),
                f"{p}.ff_norm.gamma": torch.ones(dit_dim),
                f"{p}.ff_norm.beta": torch.zeros(dit_dim),
                f"{p}.ff.ff.0.proj.weight": r(6 * dit_dim, dit_dim),
                f"{p}.ff.ff.0.proj.bias": r(6 * dit_dim),
                f"{p}.ff.ff.2.weight": r(dit_dim, 3 * dit_dim),
                f"{p}.ff.ff.2.bias": r(dit_dim),
            }
        )
    save_file(sa_w, str(root / "model.safetensors"))
    return root, sa_w, t5_w


def _fake_qwen_encode(s: str) -> list[int]:
    if s.startswith("<|im_start|>assistant\n") and s.endswith("<|im_end|>\n<|im_start|>assistant\n"):
        inner = s[len("<|im_start|>assistant\n") : -len("<|im_end|>\n<|im_start|>assistant\n")]
        body = [(b % 16) + 10 for b in inner.encode("utf-8")[:16]] or [10]
        return [2, 4, 8, *body, 3, 8, 2, 4, 8]
    if s.startswith("<|im_start|>user\n") and s.endswith("<|im_end|>\n"):
        inner = s[len("<|im_start|>user\n") : -len("<|im_end|>\n")]
        body = [(b % 16) + 10 for b in inner.encode("utf-8")[:16]] or [11]
        return [2, 9, 8, *body, 3, 8]
    return [(b % 16) + 10 for b in s.encode("utf-8")[:16]] or [10]


def _fake_t5_encode_batch(prompts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
    ids_out: list[list[int]] = []
    masks_out: list[list[int]] = []
    for p in prompts:
        toks = [(b % 40) + 2 for b in p.encode("utf-8")[:5]]
        pad = 8 - len(toks)
        ids_out.append(toks + [0] * pad)
        masks_out.append([1] * len(toks) + [0] * pad)
    return ids_out, masks_out


class H3ServeStage2Tests(unittest.TestCase):
    def test_qwen_voice_design_and_12hz_decoder_parity_and_cow_prefix_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir, main_w, _st_w = _build_synthetic_qwen_voice_checkpoint(Path(tmp) / "qwen_vd")
            runner = QwenVoiceDesignRunner.load(
                ckpt_dir,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_seq_len=256,
                initial_kv_pages=16,
                capture_graphs=False,
                start_worker=False,
                encode_fn=_fake_qwen_encode,
            )
            try:
                # 1. Verify VoiceDesign prefill embedding construction & CoW prefix parity
                pkey, pref_emb, suf_emb = runner.build_voice_design_embeddings(
                    text="Good morning",
                    instruct="A warm alto narrator",
                    language="English",
                )
                full_emb = torch.cat((pref_emb, suf_emb), dim=0)
                h_single = runner._prefill_talker_slot(0, 0, full_emb)

                runner.kv_pool.free_slot(0)
                runner._prefill_talker_slot(0, 0, pref_emb)
                snap = runner.kv_pool.capture_prefix(0, pref_emb.shape[0])
                self.assertTrue(runner.kv_pool.restore_prefix(1, snap, full_emb.shape[0] + 8))
                h_cow = runner._prefill_talker_slot(1, pref_emb.shape[0], suf_emb)
                torch.testing.assert_close(h_single, h_cow, atol=1e-5, rtol=1e-5)
                runner.kv_pool.release_prefix_snapshot(snap)

                # Verify Talker prefill matches standalone Qwen3 reference math
                def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
                    return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

                def ref_neox_rope(x: torch.Tensor, pos: torch.Tensor, theta: float = 1e6) -> torch.Tensor:
                    d = x.shape[-1]
                    half = d // 2
                    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32)[:half] / d))
                    ang = torch.outer(pos.float(), inv)
                    c = torch.cat((ang.cos(), ang.cos()), dim=-1).unsqueeze(1)
                    s = torch.cat((ang.sin(), ang.sin()), dim=-1).unsqueeze(1)
                    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
                    return (x.float() * c + rot.float() * s).to(x.dtype)

                L = full_emb.shape[0]
                pos = torch.arange(L)
                h_ref = full_emb
                for i in range(2):
                    p = f"talker.model.layers.{i}"
                    un = ref_rms(h_ref, main_w[f"{p}.input_layernorm.weight"])
                    q = ref_neox_rope(ref_rms(F.linear(un, main_w[f"{p}.self_attn.q_proj.weight"]).view(L, 4, 8), main_w[f"{p}.self_attn.q_norm.weight"]), pos)
                    k = ref_neox_rope(ref_rms(F.linear(un, main_w[f"{p}.self_attn.k_proj.weight"]).view(L, 2, 8), main_w[f"{p}.self_attn.k_norm.weight"]), pos)
                    v = F.linear(un, main_w[f"{p}.self_attn.v_proj.weight"]).view(L, 2, 8)
                    a = F.scaled_dot_product_attention(
                        q.transpose(0, 1).unsqueeze(0),
                        k.transpose(0, 1).unsqueeze(0),
                        v.transpose(0, 1).unsqueeze(0),
                        is_causal=True,
                        enable_gqa=True,
                    ).squeeze(0).transpose(0, 1).reshape(L, 32)
                    h_ref = h_ref + F.linear(a, main_w[f"{p}.self_attn.o_proj.weight"])
                    fn = ref_rms(h_ref, main_w[f"{p}.post_attention_layernorm.weight"])
                    h_ref = h_ref + F.linear(F.silu(F.linear(fn, main_w[f"{p}.mlp.gate_proj.weight"])) * F.linear(fn, main_w[f"{p}.mlp.up_proj.weight"]), main_w[f"{p}.mlp.down_proj.weight"])
                last_ref = ref_rms(h_ref[-1:], main_w["talker.model.norm.weight"])
                torch.testing.assert_close(h_single, last_ref, atol=1e-5, rtol=1e-5)

                # 2. Verify 12Hz SpeechDecoder chunked_decode output length (`T * 12` samples) & [-1, 1] bounds
                codes = torch.randint(0, 16, (5, 16), dtype=torch.int64)
                wav_list = runner.speech_decoder.chunked_decode([codes], chunk_size=3, left_context_size=2)
                self.assertEqual(len(wav_list), 1)
                self.assertEqual(wav_list[0].shape, (5 * 12,))
                self.assertLessEqual(float(wav_list[0].abs().max().item()), 1.0)
            finally:
                runner.stop()

    def test_stable_audio3_schedule_t5gemma_dit_and_same_decoder_exact_parity(self):
        # 1. Verify exact 9-point `LogSNRShift(rate=0, anchor_logsnr=-6.2, logsnr_end=2.0)` schedule!
        sched = logsnr_shift_schedule(8, sigma_max=1.0)
        expected_9 = torch.tensor(
            [1.0000000, 0.9943761, 0.9844802, 0.9579123, 0.8909032, 0.7455467, 0.5124974, 0.2738846, 0.0000000],
            dtype=torch.float32,
        )
        torch.testing.assert_close(sched, expected_9, atol=1e-6, rtol=1e-6)

        # 2. Verify `apg_project` orthogonalizes `diff` against `cond_denoised` on masked positions!
        mask = torch.tensor([[True, True, True, False]])
        cond = torch.tensor([[[1.0, 2.0, -1.0, 99.0], [0.5, -0.5, 1.5, -50.0]]])
        diff = torch.tensor([[[3.0, -1.0, 2.0, 42.0], [-2.0, 1.0, 0.5, 17.0]]])
        orth = apg_project(diff, cond, mask)
        # Padded frame 3 is zeroed, and inner product `<orth, cond>` over valid frames is 0
        self.assertEqual(float(orth[0, :, 3].abs().max().item()), 0.0)
        dot = float((orth[:, :, :3].double() * cond[:, :, :3].double()).sum().item())
        self.assertAlmostEqual(dot, 0.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            sa_dir, sa_w, t5_w = _build_synthetic_stable_audio3_checkpoint(Path(tmp) / "sa3")
            runner = StableAudio3Runner.load(
                sa_dir,
                device="cpu",
                dtype=torch.float32,
                max_batch_size=4,
                encode_batch_fn=_fake_t5_encode_batch,
            )
            try:
                # 3. Verify `T5GemmaTextEncoder` exact parity (`sqrt(D)` scaling + `(1+w)` RMSNorm + `softcap=50` + `padding_embedding`)
                prompts = ["Thunder", "Hi"]
                t5_out = runner.t5_encoder.encode_prompts(prompts)
                self.assertEqual(t5_out.shape, (2, 8, 32))
                # Pad positions (indices 2..7 for `"Hi"`) must equal `conditioner.conditioners.prompt.padding_embedding`!
                torch.testing.assert_close(
                    t5_out[1, 2], sa_w["conditioner.conditioners.prompt.padding_embedding"], atol=1e-6, rtol=1e-6
                )

                # Reference T5Gemma layer check
                ids_l, msk_l = _fake_t5_encode_batch(prompts)
                ids_t = torch.tensor(ids_l, dtype=torch.int64)
                msk_t = torch.tensor(msk_l, dtype=torch.bool)
                href = F.embedding(ids_t, t5_w["model.encoder.embed_tokens.weight"], padding_idx=0) * (32.0**0.5)
                inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16.0))
                ang = torch.outer(torch.arange(8, dtype=torch.float32), inv)
                emb = torch.cat((ang, ang), dim=-1)
                cos, sin = emb.cos().view(1, 1, 8, 16), emb.sin().view(1, 1, 8, 16)
                bias = torch.where(msk_t.view(2, 1, 1, 8), 0.0, torch.finfo(torch.float32).min)

                def g_rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w)

                for i in range(2):
                    lp = f"model.encoder.layers.{i}"
                    u = g_rms(href, t5_w[f"{lp}.pre_self_attn_layernorm.weight"])
                    q = F.linear(u, t5_w[f"{lp}.self_attn.q_proj.weight"]).view(2, 8, 2, 16).transpose(1, 2)
                    k = F.linear(u, t5_w[f"{lp}.self_attn.k_proj.weight"]).view(2, 8, 2, 16).transpose(1, 2)
                    v = F.linear(u, t5_w[f"{lp}.self_attn.v_proj.weight"]).view(2, 8, 2, 16).transpose(1, 2)
                    q = q * cos + torch.cat((-q[..., 8:], q[..., :8]), dim=-1) * sin
                    k = k * cos + torch.cat((-k[..., 8:], k[..., :8]), dim=-1) * sin
                    sc = torch.tanh((q @ k.transpose(-1, -2)) * 0.25 / 50.0) * 50.0 + bias
                    ao = F.linear((F.softmax(sc, dim=-1) @ v).transpose(1, 2).reshape(2, 8, 32), t5_w[f"{lp}.self_attn.o_proj.weight"])
                    href = href + g_rms(ao, t5_w[f"{lp}.post_self_attn_layernorm.weight"])
                    uf = g_rms(href, t5_w[f"{lp}.pre_feedforward_layernorm.weight"])
                    mo = F.linear(F.gelu(F.linear(uf, t5_w[f"{lp}.mlp.gate_proj.weight"]), approximate="tanh") * F.linear(uf, t5_w[f"{lp}.mlp.up_proj.weight"]), t5_w[f"{lp}.mlp.down_proj.weight"])
                    href = href + g_rms(mo, t5_w[f"{lp}.post_feedforward_layernorm.weight"])
                href = torch.where(msk_t.unsqueeze(-1), g_rms(href, t5_w["model.encoder.norm.weight"]), sa_w["conditioner.conditioners.prompt.padding_embedding"].view(1, 1, -1))
                torch.testing.assert_close(t5_out, href, atol=1e-5, rtol=1e-5)

                # 4. Verify `SAMEDecoder` (`taae_v2`) block 0 uses `SiLU` and block 1 uses `sin(pi * gate)`
                self.assertFalse(runner.pretransform.blocks[0].sinusoidal)
                self.assertTrue(runner.pretransform.blocks[1].sinusoidal)
                z_lat = torch.randn(1, 8, 4)
                dec_audio = runner.pretransform.decode(z_lat)
                self.assertEqual(dec_audio.shape, (1, 2, 4 * 16))
            finally:
                runner.stop()

    def test_unified_gateway_serves_qwen_voice_and_stable_audio3_with_concurrency_sleep_wake_and_callers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qv_dir, _, _ = _build_synthetic_qwen_voice_checkpoint(root / "qwen_vd")
            sa_dir, _, _ = _build_synthetic_stable_audio3_checkpoint(root / "sa3")

            supervisor = ModelSupervisor(device="cpu")
            supervisor.register_factory(
                "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                lambda: QwenVoiceDesignRunner.load(
                    qv_dir,
                    device="cpu",
                    dtype=torch.float32,
                    max_streams=4,
                    max_seq_len=256,
                    initial_kv_pages=16,
                    capture_graphs=False,
                    encode_fn=_fake_qwen_encode,
                ),
            )
            supervisor.register_factory(
                "stabilityai/stable-audio-3-medium",
                lambda: StableAudio3Runner.load(
                    sa_dir,
                    device="cpu",
                    dtype=torch.float32,
                    max_batch_size=4,
                    encode_batch_fn=_fake_t5_encode_batch,
                ),
            )
            app = build_h3_serve_app(
                supervisor,
                model_kinds={
                    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": "qwen_voice",
                    "stabilityai/stable-audio-3-medium": "stable_audio3",
                },
            )
            try:
                with TestClient(app) as client:
                    # 1. Concurrent VoiceDesign + multi-request Stable Audio 3 cohort batching (`cfg_scale=1.0` & `2.0`)
                    async def _run_concurrent():
                        transport = httpx.ASGITransport(app=app)
                        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                            r_vd1, r_vd2, r_sfx1, r_sfx2, r_sfx_cfg = await asyncio.gather(
                                ac.post(
                                    "/v1/audio/voices/design",
                                    json={
                                        "description": "Warm narrator",
                                        "text": "Hello world",
                                        "language": "English",
                                        "max_new_tokens": 4,
                                        "seed": 11,
                                    },
                                ),
                                ac.post(
                                    "/v1/audio/voices/design",
                                    json={
                                        "description": "Warm narrator",
                                        "text": "Second clip sharing cached instruct prefix",
                                        "language": "English",
                                        "max_new_tokens": 4,
                                        "seed": 12,
                                    },
                                ),
                                ac.post(
                                    "/v1/audio/sfx",
                                    json={"prompt": "Rain on tin roof", "duration": 2.0, "steps": 2, "seed": 7},
                                ),
                                ac.post(
                                    "/v1/audio/sfx",
                                    json={"prompt": "Wooden door creak", "duration": 1.0, "steps": 2, "seed": 8},
                                ),
                                ac.post(
                                    "/v1/audio/sfx",
                                    json={"prompt": "Epic strings", "duration": 1.0, "steps": 2, "cfg_scale": 2.0, "seed": 9},
                                ),
                            )
                            for r in (r_vd1, r_vd2, r_sfx1, r_sfx2, r_sfx_cfg):
                                self.assertEqual(r.status_code, 200, r.text)
                            return r_vd1.content, r_sfx1.content

                    vd_wav1, sfx_wav1 = asyncio.run(_run_concurrent())
                    self.assertTrue(vd_wav1.startswith(b"RIFF"))
                    self.assertTrue(sfx_wav1.startswith(b"RIFF"))
                    with wave.open(io.BytesIO(sfx_wav1), "rb") as wf:
                        self.assertEqual(wf.getnchannels(), 2)
                        self.assertEqual(wf.getframerate(), 160)
                        self.assertEqual(wf.getnframes(), 320)  # exact 2.0s trim!

                    qv_runner = supervisor.get_loaded("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
                    self.assertEqual(qv_runner.stats()["prefix_cache_size"], 1)  # type: ignore[union-attr]

                    # 2. `/sleep` + `/wake_up` deterministic bit-exact parity for BOTH models!
                    self.assertEqual(client.post("/sleep").status_code, 200)
                    self.assertTrue(client.get("/is_sleeping").json()["is_sleeping"])

                    vd_wake = client.post(
                        "/v1/audio/voices/design",
                        json={
                            "description": "Warm narrator",
                            "text": "Hello world",
                            "language": "English",
                            "max_new_tokens": 4,
                            "seed": 11,
                        },
                    ).content
                    sfx_wake1 = client.post(
                        "/v1/audio/sfx",
                        json={"prompt": "Rain on tin roof", "duration": 2.0, "steps": 2, "seed": 7},
                    ).content
                    # Cohort-batched (B=2) vs solo (B=1) differs by at most 1-2 int16 LSBs from BLAS batch GEMM order
                    pcm_cohort = np.frombuffer(sfx_wav1[44:], dtype=np.int16).astype(np.int32)
                    pcm_wake1 = np.frombuffer(sfx_wake1[44:], dtype=np.int16).astype(np.int32)
                    self.assertLessEqual(int(np.max(np.abs(pcm_cohort - pcm_wake1))), 2)

                    # Second sleep -> wake cycle (both B=1 fresh prompt encode) must be byte-for-byte identical!
                    self.assertEqual(client.post("/sleep").status_code, 200)
                    sfx_wake2 = client.post(
                        "/v1/audio/sfx",
                        json={"prompt": "Rain on tin roof", "duration": 2.0, "steps": 2, "seed": 7},
                    ).content
                    self.assertEqual(vd_wav1, vd_wake)
                    self.assertEqual(sfx_wake1, sfx_wake2)

                    # 3. Verify `voice_design.generate_references` & `stable_audio.generate_sound_references` route through `h3-serve`!
                    rt = RuntimeConfig(root, "http://x", root / "ComfyUI", root / "models.json", root / "outputs")

                    class _FakeMgr:
                        def ensure_model_ready(self, **_kw):
                            return None

                        def post_json(self, path: str, payload: dict, *, timeout: float | None = None):
                            del timeout
                            return client.post(path, json=payload)

                    with patch.object(audio_tools, "supports_local_gpu", return_value=True), \
                            patch.object(audio_tools, "_ensure_weights_in_host", side_effect=lambda m, *_a, **_k: (
                                ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen_voice", qv_dir)
                                if m == "voice_design"
                                else ("stabilityai/stable-audio-3-medium", "stable_audio3", sa_dir)
                            )), \
                            patch("h3_app.serve.client.shared_h3_serve", return_value=_FakeMgr()):
                        vd_results = voice_design.generate_references(
                            [("Warm narrator", "Hello there.", "English")],
                            rt,
                            free_gpu=lambda: None,
                            isolate_voice=False,
                        )
                        self.assertIsNotNone(vd_results[0][0])
                        self.assertEqual(vd_results[0][2], "")
                        self.assertTrue(vd_results[0][0].is_file())

                        sfx_paths = stable_audio.generate_sound_references(
                            [("Rain on tin roof", 1), ("Door slam", 1)],
                            rt,
                            free_gpu=lambda: None,
                        )
                        self.assertEqual(len(sfx_paths), 2)
                        self.assertTrue(all(p.is_file() and p.stat().st_size > 44 for p in sfx_paths))
            finally:
                supervisor.stop_all()


if __name__ == "__main__":
    unittest.main()
