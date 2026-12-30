"""Unit & parity tests for native zero-ONNX MiniCPM-o 5.5 (`h3-serve` runner, Vision, Token2wav, M-RoPE)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import struct
import wave

import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch

from h3_app.serve.codecs.token2wav import (
    CAMPPlus,
    CausalConditionalCFM,
    CausalMaskedDiffWithXvec,
    DiT,
    HiFTGenerator,
    S3TokenizerV2,
    TOKEN2WAV_SAMPLE_RATE,
    Token2WavCodec,
    Token2WavFlushPolicy,
    UpsampleConformerEncoderV2,
    kaldi_fbank_80,
    load_campplus_from_onnx,
    load_s3_tokenizer_weights_from_onnx,
    parse_onnx_graph,
    prompt_mel_spectrogram,
    whisper_log_mel_spectrogram,
)
from h3_app.serve.kernels.norm_rope import apply_mrope_3d, build_rope_cache
from h3_app.serve.models._minicpm_vision import (
    CanvasImageSpec,
    CanvasStreamPositions,
    MiniCPMImagePreprocessor,
    MiniCPMVisionTower,
)
from h3_app.serve.models.minicpm_o import (
    DuplexTokenTable,
    MiniCPMOmniRunner,
    MiniCPMTTSDecoder,
    MiniCPMWhisperAudioTower,
    StreamingMelProcessor,
)
from h3_app.serve.registry import (
    MODEL_KINDS,
    infer_model_kind,
    is_complete_checkpoint_dir,
)


# ---------------------------------------------------------------------------
# Helpers: minimal protobuf encoder (for pure-Python ONNX reader tests)
# ---------------------------------------------------------------------------


def _pb_varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_len(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_vi(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _pb_tensor(name: str, arr: np.ndarray, *, data_type: int = 1, use_raw: bool = True) -> bytes:
    parts = bytearray()
    for d in arr.shape:
        parts.extend(_pb_vi(1, int(d)))
    parts.extend(_pb_vi(2, data_type))
    parts.extend(_pb_len(8, name.encode("utf-8")))
    if use_raw:
        parts.extend(_pb_len(9, arr.tobytes()))
    else:
        if data_type == 1:
            parts.extend(_pb_len(4, arr.astype("<f4").tobytes()))
        elif data_type == 7:
            packed = b"".join(_pb_varint(int(x)) for x in arr.reshape(-1))
            parts.extend(_pb_len(7, packed))
    return bytes(parts)


def _pb_node(name: str, op_type: str, inputs: list[str], outputs: list[str]) -> bytes:
    parts = bytearray()
    for i in inputs:
        parts.extend(_pb_len(1, i.encode("utf-8")))
    for o in outputs:
        parts.extend(_pb_len(2, o.encode("utf-8")))
    parts.extend(_pb_len(3, name.encode("utf-8")))
    parts.extend(_pb_len(4, op_type.encode("utf-8")))
    return bytes(parts)


def _build_onnx_model(nodes: list[bytes], tensors: list[bytes]) -> bytes:
    graph = bytearray()
    for n in nodes:
        graph.extend(_pb_len(1, n))
    for t in tensors:
        graph.extend(_pb_len(5, t))
    return _pb_len(7, bytes(graph))


def _make_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _pack_nvfp4_zeros(out_f: int, in_f: int) -> tuple[torch.Tensor, torch.Tensor]:
    packed = torch.zeros((out_f, in_f // 2), dtype=torch.uint8)
    scale = torch.ones((out_f, in_f // 16), dtype=torch.float8_e4m3fn)
    return packed, scale


def _write_mini_tokenizer(model_dir: Path, vocab_size: int = 128) -> dict[str, int]:
    specials = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<unit>",
        "</unit>",
        "<image>",
        "</image>",
        "<slice>",
        "</slice>",
        "<user_video_slot>",
        "</user_video_slot>",
        "<user_audio_slot>",
        "</user_audio_slot>",
        "<ai_spoken_slot>",
        "</ai_spoken_slot>",
        "<|listen|>",
        "<|speak|>",
        "<|tts_bos|>",
        "<|tts_eos|>",
        "<|tts_pad|>",
        "<|chunk_eos|>",
        "<|chunk_tts_eos|>",
        "<|turn_eos|>",
        "\n",
        "system",
        "hello",
        "world",
        "podcast",
        "camera",
        "yes",
    ]
    vocab = {tok: idx for idx, tok in enumerate(specials)}
    while len(vocab) < vocab_size:
        vocab[f"tok_{len(vocab)}"] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(model_dir / "tokenizer.json"))
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "unk_token": "<unk>"}), encoding="utf-8"
    )
    return vocab


def _write_mini_checkpoint(
    model_dir: Path,
    *,
    quant_format: str = "modelopt",  # "modelopt" | "compressed_tensors" | "bf16"
    with_vocoder: bool = False,
) -> dict[str, int]:
    """Create a miniature valid MiniCPM-o 5.5 checkpoint directory in any of the 3 weight formats."""
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = 128
    vocab = _write_mini_tokenizer(model_dir, vocab_size=vocab_size)

    # Small dimensions divisible by 16 (NVFP4 group size) and 4 (2x2 vision merge)
    h_llm = 32
    inter_moe = 16
    num_experts = 4
    num_layers = 4  # 3 linear_attn + 1 full_attn
    head_dim = 16
    n_heads = 2
    n_kv_heads = 1
    lin_kh, lin_vh, lin_hd = 2, 2, 16
    v_h, v_inter, v_heads, v_layers = 16, 32, 2, 4
    a_d, a_ffn, a_heads, a_layers = 16, 32, 2, 2
    tts_h, tts_inter, tts_heads, tts_layers, tts_codes = 16, 32, 2, 2, 65

    cfg = {
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "hidden_size": h_llm,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rope_parameters": {
            "partial_rotary_factor": 0.5,  # rotary_dim=8, half=4 -> mrope_section (2, 1, 1)
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": inter_moe,
        "shared_expert_intermediate_size": inter_moe,
        "linear_num_key_heads": lin_kh,
        "linear_num_value_heads": lin_vh,
        "linear_key_head_dim": lin_hd,
        "linear_value_head_dim": lin_hd,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "full_attention_interval": 4,
        "mrope_mode": "canvas",
        "duplex_slot_protocol": True,
        "init_vision": True,
        "init_audio": True,
        "init_tts": True,
        "drop_vision_last_layer": False,
        "insert_layer_id": 1,
        "downsample_mode": "16x",
        "audio_pool_step": 5,
        "vision_config": {
            "hidden_size": v_h,
            "intermediate_size": v_inter,
            "num_attention_heads": v_heads,
            "num_hidden_layers": v_layers,
            "image_size": 112,
            "patch_size": 14,
            "layer_norm_eps": 1e-6,
            "window_kernel_size": [2, 2],
        },
        "audio_config": {
            "d_model": a_d,
            "encoder_attention_heads": a_heads,
            "encoder_ffn_dim": a_ffn,
            "encoder_layers": a_layers,
            "num_mel_bins": 80,
            "max_source_positions": 1500,
        },
        "tts_config": {
            "hidden_size": tts_h,
            "intermediate_size": tts_inter,
            "num_attention_heads": tts_heads,
            "num_key_value_heads": tts_heads,
            "num_hidden_layers": tts_layers,
            "max_position_embeddings": 512,
            "num_audio_tokens": tts_codes,
            "num_text_tokens": vocab_size,
            "llm_dim": h_llm,
            "projector_type": "mlp",
            "normalize_projected_hidden": True,
            "normalize_projected_hidden_type": "l2_norm",
            "audio_bos_token_id": vocab["<|tts_bos|>"],
            "text_eos_token_id": vocab["<|tts_eos|>"],
        },
    }
    if quant_format in ("modelopt", "compressed_tensors"):
        cfg["quantization_config"] = {"quant_method": quant_format}
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model_dir / "preprocessor_config.json").write_text(
        json.dumps({"scale_resolution": 112, "patch_size": 14, "max_slice_nums": 4, "norm_mean": [0.5]*3, "norm_std": [0.5]*3}),
        encoding="utf-8",
    )

    torch.manual_seed(42)
    sd: dict[str, torch.Tensor] = {}

    # Ignored MTP tensor to verify loader skips mtp.*
    sd["mtp.layers.0.dummy.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)

    # LLM embeddings / norm / lm_head
    sd["llm.model.embed_tokens.weight"] = torch.randn(vocab_size, h_llm, dtype=torch.bfloat16) * 0.02
    sd["llm.model.norm.weight"] = torch.zeros(h_llm, dtype=torch.bfloat16)
    sd["llm.lm_head.weight"] = torch.randn(vocab_size, h_llm, dtype=torch.bfloat16) * 0.02

    def _add_attn_proj(key_prefix: str, out_f: int, in_f: int, *, fp8_in_modelopt: bool = True, nvfp4_in_ct: bool = False):
        if quant_format == "modelopt" and fp8_in_modelopt:
            w = (torch.randn(out_f, in_f) * 0.05).to(torch.float8_e4m3fn)
            sd[f"{key_prefix}.weight"] = w
            sd[f"{key_prefix}.weight_scale"] = torch.tensor([0.05], dtype=torch.float32)
        elif quant_format == "compressed_tensors" and nvfp4_in_ct:
            p, s = _pack_nvfp4_zeros(out_f, in_f)
            sd[f"{key_prefix}.weight_packed"] = p
            sd[f"{key_prefix}.weight_scale"] = s
            sd[f"{key_prefix}.weight_global_scale"] = torch.tensor([2.0], dtype=torch.float32)
            sd[f"{key_prefix}.input_global_scale"] = torch.tensor([1.0], dtype=torch.float32)
        else:
            sd[f"{key_prefix}.weight"] = torch.randn(out_f, in_f, dtype=torch.bfloat16) * 0.02

    def _add_nvfp4_proj(key_prefix: str, out_f: int, in_f: int):
        if quant_format == "modelopt":
            p, s = _pack_nvfp4_zeros(out_f, in_f)
            sd[f"{key_prefix}.weight"] = p
            sd[f"{key_prefix}.weight_scale"] = s
            sd[f"{key_prefix}.weight_scale_2"] = torch.tensor(0.05, dtype=torch.float32)
            sd[f"{key_prefix}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
        elif quant_format == "compressed_tensors":
            p, s = _pack_nvfp4_zeros(out_f, in_f)
            sd[f"{key_prefix}.weight_packed"] = p
            sd[f"{key_prefix}.weight_scale"] = s
            sd[f"{key_prefix}.weight_global_scale"] = torch.tensor([20.0], dtype=torch.float32)
            sd[f"{key_prefix}.input_global_scale"] = torch.tensor([1.0], dtype=torch.float32)
        else:
            sd[f"{key_prefix}.weight"] = torch.randn(out_f, in_f, dtype=torch.bfloat16) * 0.02

    conv_dim = 2 * lin_kh * lin_hd + lin_vh * lin_hd
    for i in range(num_layers):
        lp = f"llm.model.layers.{i}"
        sd[f"{lp}.input_layernorm.weight"] = torch.zeros(h_llm, dtype=torch.bfloat16)
        sd[f"{lp}.post_attention_layernorm.weight"] = torch.zeros(h_llm, dtype=torch.bfloat16)
        if i == 3:
            _add_attn_proj(f"{lp}.self_attn.q_proj", n_heads * 2 * head_dim, h_llm, nvfp4_in_ct=True)
            _add_attn_proj(f"{lp}.self_attn.k_proj", n_kv_heads * head_dim, h_llm, nvfp4_in_ct=True)
            _add_attn_proj(f"{lp}.self_attn.v_proj", n_kv_heads * head_dim, h_llm, nvfp4_in_ct=True)
            _add_attn_proj(f"{lp}.self_attn.o_proj", h_llm, n_heads * head_dim, nvfp4_in_ct=True)
            sd[f"{lp}.self_attn.q_norm.weight"] = torch.zeros(head_dim, dtype=torch.bfloat16)
            sd[f"{lp}.self_attn.k_norm.weight"] = torch.zeros(head_dim, dtype=torch.bfloat16)
        else:
            _add_attn_proj(f"{lp}.linear_attn.in_proj_qkv", conv_dim, h_llm)
            _add_attn_proj(f"{lp}.linear_attn.in_proj_z", lin_vh * lin_hd, h_llm)
            sd[f"{lp}.linear_attn.in_proj_b.weight"] = torch.randn(lin_vh, h_llm, dtype=torch.bfloat16) * 0.02
            sd[f"{lp}.linear_attn.in_proj_a.weight"] = torch.randn(lin_vh, h_llm, dtype=torch.bfloat16) * 0.02
            sd[f"{lp}.linear_attn.conv1d.weight"] = torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16) * 0.02
            sd[f"{lp}.linear_attn.A_log"] = torch.zeros(lin_vh, dtype=torch.float32)
            sd[f"{lp}.linear_attn.dt_bias"] = torch.zeros(lin_vh, dtype=torch.bfloat16)
            sd[f"{lp}.linear_attn.norm.weight"] = torch.ones(lin_hd, dtype=torch.bfloat16)
            _add_attn_proj(f"{lp}.linear_attn.out_proj", h_llm, lin_vh * lin_hd)

        # MoE router + experts + shared expert
        sd[f"{lp}.mlp.gate.weight"] = torch.randn(num_experts, h_llm, dtype=torch.bfloat16) * 0.02
        if quant_format == "bf16":
            sd[f"{lp}.mlp.experts.gate_up_proj"] = torch.randn(num_experts, 2 * inter_moe, h_llm, dtype=torch.bfloat16) * 0.02
            sd[f"{lp}.mlp.experts.down_proj"] = torch.randn(num_experts, h_llm, inter_moe, dtype=torch.bfloat16) * 0.02
        else:
            for e in range(num_experts):
                _add_nvfp4_proj(f"{lp}.mlp.experts.{e}.gate_proj", inter_moe, h_llm)
                _add_nvfp4_proj(f"{lp}.mlp.experts.{e}.up_proj", inter_moe, h_llm)
                _add_nvfp4_proj(f"{lp}.mlp.experts.{e}.down_proj", h_llm, inter_moe)
        _add_nvfp4_proj(f"{lp}.mlp.shared_expert.gate_proj", inter_moe, h_llm)
        _add_nvfp4_proj(f"{lp}.mlp.shared_expert.up_proj", inter_moe, h_llm)
        _add_nvfp4_proj(f"{lp}.mlp.shared_expert.down_proj", h_llm, inter_moe)
        sd[f"{lp}.mlp.shared_expert_gate.weight"] = torch.randn(1, h_llm, dtype=torch.bfloat16) * 0.02

    # Vision tower weights (vpm.* + resampler.*)
    vt = MiniCPMVisionTower(
        vision_hidden_size=v_h,
        vision_intermediate_size=v_inter,
        vision_num_heads=v_heads,
        vision_num_layers=v_layers,
        image_size=112,
        patch_size=14,
        insert_layer_id=1,
        llm_hidden_size=h_llm,
    )
    for k, v in vt.state_dict().items():
        sd[k] = v.to(torch.bfloat16)

    # Audio tower weights (apm.* + audio_projection_layer.*)
    at = MiniCPMWhisperAudioTower(
        d_model=a_d,
        encoder_attention_heads=a_heads,
        encoder_ffn_dim=a_ffn,
        encoder_layers=a_layers,
        llm_hidden_size=h_llm,
    )
    for k, v in at.state_dict().items():
        sd[k] = v.to(torch.bfloat16)

    # TTS decoder weights (tts.* with weight_norm parametrizations)
    sd["tts.emb_text.weight"] = torch.randn(vocab_size, tts_h, dtype=torch.bfloat16) * 0.02
    sd["tts.emb_code.0.weight"] = torch.randn(tts_codes, tts_h, dtype=torch.bfloat16) * 0.02
    sd["tts.head_code.0.parametrizations.weight.original0"] = torch.ones(tts_codes, 1, dtype=torch.bfloat16)
    sd["tts.head_code.0.parametrizations.weight.original1"] = torch.randn(tts_codes, tts_h, dtype=torch.bfloat16) * 0.02
    sd["tts.model.norm.weight"] = torch.ones(tts_h, dtype=torch.bfloat16)
    sd["tts.projector_semantic.linear1.weight"] = torch.randn(tts_h, h_llm, dtype=torch.bfloat16) * 0.02
    sd["tts.projector_semantic.linear1.bias"] = torch.zeros(tts_h, dtype=torch.bfloat16)
    sd["tts.projector_semantic.linear2.weight"] = torch.randn(tts_h, tts_h, dtype=torch.bfloat16) * 0.02
    sd["tts.projector_semantic.linear2.bias"] = torch.zeros(tts_h, dtype=torch.bfloat16)
    sd["tts.projector_semantic_norm.weight"] = torch.ones(tts_h, dtype=torch.bfloat16)
    sd["tts.projector_semantic_norm.bias"] = torch.zeros(tts_h, dtype=torch.bfloat16)
    for i in range(tts_layers):
        tp = f"tts.model.layers.{i}"
        sd[f"{tp}.input_layernorm.weight"] = torch.ones(tts_h, dtype=torch.bfloat16)
        sd[f"{tp}.post_attention_layernorm.weight"] = torch.ones(tts_h, dtype=torch.bfloat16)
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            sd[f"{tp}.self_attn.{p}.weight"] = torch.randn(tts_h, tts_h, dtype=torch.bfloat16) * 0.02
        sd[f"{tp}.mlp.gate_proj.weight"] = torch.randn(tts_inter, tts_h, dtype=torch.bfloat16) * 0.02
        sd[f"{tp}.mlp.up_proj.weight"] = torch.randn(tts_inter, tts_h, dtype=torch.bfloat16) * 0.02
        sd[f"{tp}.mlp.down_proj.weight"] = torch.randn(tts_h, tts_inter, dtype=torch.bfloat16) * 0.02

    save_file(sd, str(model_dir / "model.safetensors"))

    if with_vocoder:
        vdir = model_dir / "assets" / "token2wav_causal_vocoder"
        vdir.mkdir(parents=True, exist_ok=True)
        # Touch flow.pt marker for registry completeness check
        (vdir / "flow.pt").write_bytes(b"placeholder")
    return vocab


def _make_mini_token2wav_codec() -> Token2WavCodec:
    """Fast miniature pure-PyTorch Token2WavCodec (no external files, ~2 ms per chunk on CPU)."""
    torch.manual_seed(7)
    camp = CAMPPlus(feat_dim=80, embedding_size=16, growth_rate=4, bn_size=2, init_channels=16)
    s3 = S3TokenizerV2(n_mels=128, n_audio_state=64, n_audio_head=1, n_audio_layer=1, n_codebook_size=6561)
    enc = UpsampleConformerEncoderV2(
        input_size=32, output_size=32, pre_lookahead_len=3, num_blocks=1, num_up_blocks=1, attention_heads=2, linear_units=64
    )
    dit = DiT(in_channels=320, out_channels=80, mlp_ratio=2.0, depth=1, num_heads=2, head_dim=16, hidden_size=32)
    flow = CausalMaskedDiffWithXvec(encoder=enc, decoder=CausalConditionalCFM(dit, inference_cfg_rate=0.7), input_size=32, output_size=80, spk_embed_dim=16, vocab_size=6561)
    hift = HiFTGenerator(
        in_channels=80,
        base_channels=32,
        nb_harmonics=4,
        sampling_rate=24000,
        upsample_rates=(8, 5, 3),
        upsample_kernel_sizes=(16, 11, 7),
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 3),),
        source_resblock_kernel_sizes=(3, 3, 3),
        source_resblock_dilation_sizes=((1, 3), (1, 3), (1, 3)),
    )
    return Token2WavCodec(
        campplus=camp, audio_tokenizer=s3, flow=flow, hift=hift, device="cpu", flow_dtype=torch.float32, n_timesteps=2
    )


# ---------------------------------------------------------------------------
# 1. Pure-Python ONNX Protobuf Reader & Zero-ONNX CAMPPlus / S3TokenizerV2
# ---------------------------------------------------------------------------


def test_pure_python_onnx_parser_dtypes(tmp_path: Path):
    f32 = np.array([[1.25, -2.5], [3.0, 0.5]], dtype=np.float32)
    f32_typed = np.array([0.25, -0.75, 4.0], dtype=np.float32)
    i64_typed = np.array([-3, 0, 42], dtype=np.int64)
    bf16_u16 = torch.tensor([1.0, -2.0], dtype=torch.bfloat16).view(torch.uint16).numpy()

    onnx_bytes = _build_onnx_model(
        nodes=[_pb_node("/enc/conv1/Conv", "Conv", ["x", "w_f32", "b_typed"], ["y"])],
        tensors=[
            _pb_tensor("w_f32", f32, data_type=1, use_raw=True),
            _pb_tensor("b_typed", f32_typed, data_type=1, use_raw=False),
            _pb_tensor("idx_i64", i64_typed, data_type=7, use_raw=False),
            _pb_tensor("w_bf16", bf16_u16, data_type=16, use_raw=True),
        ],
    )
    p = tmp_path / "mini.onnx"
    p.write_bytes(onnx_bytes)

    nodes, inits = parse_onnx_graph(p)
    assert len(nodes) == 1
    assert nodes[0].op_type == "Conv"
    assert nodes[0].inputs == ("x", "w_f32", "b_typed")
    assert torch.allclose(inits["w_f32"], torch.from_numpy(f32))
    assert torch.allclose(inits["b_typed"], torch.from_numpy(f32_typed))
    assert torch.equal(inits["idx_i64"], torch.from_numpy(i64_typed))
    assert inits["w_bf16"].dtype == torch.bfloat16
    assert torch.allclose(inits["w_bf16"].float(), torch.tensor([1.0, -2.0]))


def test_campplus_synthetic_onnx_roundtrip(tmp_path: Path):
    """Build a synthetic ONNX matching exact CAMPPlus BN-folded node names and load with strict=True."""
    ref = CAMPPlus().eval()
    ref_sd = ref.state_dict()
    nodes: list[bytes] = []
    tensors: list[bytes] = []

    def _add_conv(node_name: str, key_prefix: str, has_bias: bool):
        w_key = f"{key_prefix}.weight"
        w_init = f"onnx::{w_key}"
        tensors.append(_pb_tensor(w_init, ref_sd[w_key].numpy(), data_type=1))
        inps = ["x", w_init]
        if has_bias:
            b_key = f"{key_prefix}.bias"
            b_init = f"onnx::{b_key}"
            tensors.append(_pb_tensor(b_init, ref_sd[b_key].numpy(), data_type=1))
            inps.append(b_init)
        nodes.append(_pb_node(node_name, "Conv", inps, ["y"]))

    def _add_bn(node_name: str, key_prefix: str, affine: bool = True):
        inps = ["x"]
        if affine:
            for suffix in ("weight", "bias", "running_mean", "running_var"):
                k = f"{key_prefix}.{suffix}"
                tensors.append(_pb_tensor(k, ref_sd[k].numpy(), data_type=1))
                inps.append(k)
        else:
            inps.extend(["const_scale", "const_bias"])
            for suffix in ("running_mean", "running_var"):
                k = f"{key_prefix}.{suffix}"
                tensors.append(_pb_tensor(k, ref_sd[k].numpy(), data_type=1))
                inps.append(k)
        nodes.append(_pb_node(node_name, "BatchNormalization", inps, ["y"]))

    # Head convs (all folded BN -> bias=True)
    _add_conv("/head/conv1/Conv", "head.conv1", True)
    for lyr in (1, 2):
        _add_conv(f"/head/layer{lyr}/layer{lyr}.0/conv1/Conv", f"head.layer{lyr}.0.conv1", True)
        _add_conv(f"/head/layer{lyr}/layer{lyr}.0/conv2/Conv", f"head.layer{lyr}.0.conv2", True)
        _add_conv(f"/head/layer{lyr}/layer{lyr}.0/shortcut/shortcut.0/Conv", f"head.layer{lyr}.0.shortcut.0", True)
        _add_conv(f"/head/layer{lyr}/layer{lyr}.1/conv1/Conv", f"head.layer{lyr}.1.conv1", True)
        _add_conv(f"/head/layer{lyr}/layer{lyr}.1/conv2/Conv", f"head.layer{lyr}.1.conv2", True)
    _add_conv("/head/conv2/Conv", "head.conv2", True)
    _add_conv("/xvector/tdnn/linear/Conv", "xvector.tdnn.linear", True)

    for b_idx, n_lyrs in enumerate((12, 24, 16), start=1):
        for k in range(1, n_lyrs + 1):
            p = f"xvector.block{b_idx}.tdnnd{k}"
            npref = f"/xvector/block{b_idx}/tdnnd{k}"
            _add_bn(f"{npref}/nonlinear1/batchnorm/BatchNormalization", f"{p}.nonlinear1.batchnorm", True)
            _add_conv(f"{npref}/linear1/Conv", f"{p}.linear1", True)
            _add_conv(f"{npref}/cam_layer/linear_local/Conv", f"{p}.cam_layer.linear_local", False)
            _add_conv(f"{npref}/cam_layer/linear1/Conv", f"{p}.cam_layer.linear1", True)
            _add_conv(f"{npref}/cam_layer/linear2/Conv", f"{p}.cam_layer.linear2", True)
        _add_bn(f"/xvector/transit{b_idx}/nonlinear/batchnorm/BatchNormalization", f"xvector.transit{b_idx}.nonlinear.batchnorm", True)
        _add_conv(f"/xvector/transit{b_idx}/linear/Conv", f"xvector.transit{b_idx}.linear", bias := (b_idx == 3))
        del bias

    _add_conv("/xvector/dense/linear/Conv", "xvector.dense.linear", False)
    _add_bn("/xvector/dense/nonlinear/batchnorm/BatchNormalization", "xvector.dense.nonlinear.batchnorm", False)

    onnx_path = tmp_path / "campplus.onnx"
    onnx_path.write_bytes(_build_onnx_model(nodes, tensors))
    loaded = load_campplus_from_onnx(onnx_path)
    x = torch.randn(1, 60, 80)
    with torch.inference_mode():
        y_ref = ref(x)
        y_got = loaded(x)
    assert y_got.shape == (1, 192)
    assert torch.allclose(y_ref, y_got, atol=1e-5)


def test_token2wav_codec_streaming_and_offline():
    codec = _make_mini_token2wav_codec()
    t = np.arange(16000, dtype=np.float32) / 16000.0
    ref_wav = _make_wav_bytes(0.15 * np.sin(2.0 * np.pi * 220.0 * t), sr=16000)
    prompt = codec.prepare_prompt(ref_wav)
    assert prompt.speaker_embedding.shape == (1, 16)
    assert prompt.prompt_mel.shape[2] == 80
    # Cached hit returns identical object
    assert codec.prepare_prompt(ref_wav) is prompt

    # Streaming decode with OpenBMB turn-start policy (silence prefix + mel floor + seam notch)
    state = codec.open_stream(prompt, policy=Token2WavFlushPolicy(silence_prefix=3, first_flush_min=10, short_turn_pad_to=8))
    assert state.token_buffer == [4218, 4218, 4218]
    wav1 = codec.push_tokens(state, [10, 20, 30, 40, 50, 60, 70], is_last_chunk=False, force_flush=True)
    assert wav1 is not None and wav1.size > 0 and np.isfinite(wav1).all()
    wav2 = codec.push_tokens(state, [80, 90, 100], is_last_chunk=True)
    assert wav2 is not None and wav2.size > 0 and np.isfinite(wav2).all()
    assert state.token_buffer == []

    # Turn reset restores base caches cleanly
    state.reset_turn()
    assert state.emitted_samples == 0
    assert state.token_buffer == [4218, 4218, 4218]

    # Offline decode
    offline = codec.decode_offline([10, 20, 30, 40, 50], prompt)
    assert offline.size > 0 and np.isfinite(offline).all()


# ---------------------------------------------------------------------------
# 2. Partial Interleaved Canvas 3D M-RoPE Parity
# ---------------------------------------------------------------------------


def test_apply_mrope_3d_partial_interleaved_parity():
    torch.manual_seed(0)
    n_tok, hq, hk, head_dim, rot_dim = 6, 4, 2, 256, 64
    section = (11, 11, 10)
    cos_tab, sin_tab = build_rope_cache(64, rot_dim, 10_000_000.0, torch.device("cpu"), dtype=torch.float32)
    q = torch.randn(n_tok, hq, head_dim)
    k = torch.randn(n_tok, hk, head_dim)
    pos3d = torch.tensor(
        [
            [0, 1, 2, 2, 2, 5],  # T
            [0, 1, 2, 2, 3, 5],  # H
            [0, 1, 2, 3, 2, 5],  # W
        ],
        dtype=torch.long,
    )

    q_out, k_out = apply_mrope_3d(
        q, k, cos_tab, sin_tab, pos3d, section, interleaved_mrope=True, rotary_dim=rot_dim
    )
    # Tail channels [64:256] must be completely untouched
    assert torch.equal(q_out[..., rot_dim:], q[..., rot_dim:])
    assert torch.equal(k_out[..., rot_dim:], k[..., rot_dim:])

    # Reference per-frequency check on rotated channels [0:64]
    half = rot_dim // 2
    ref_c = torch.zeros(n_tok, half)
    ref_s = torch.zeros(n_tok, half)
    for f in range(half):
        if f % 3 == 1 and f < section[1] * 3:
            axis = 1
        elif f % 3 == 2 and f < section[2] * 3:
            axis = 2
        else:
            axis = 0
        ref_c[:, f] = cos_tab[pos3d[axis], f]
        ref_s[:, f] = sin_tab[pos3d[axis], f]
    q1, q2 = q[..., :half], q[..., half:rot_dim]
    q_ref = torch.cat((q1 * ref_c.unsqueeze(1) - q2 * ref_s.unsqueeze(1), q2 * ref_c.unsqueeze(1) + q1 * ref_s.unsqueeze(1)), dim=-1)
    assert torch.allclose(q_out[..., :rot_dim], q_ref, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Vision Tower (Layer-6 Window Merger + Resampler + CanvasStreamPositions)
# ---------------------------------------------------------------------------


def test_minicpm_vision_tower_16x_and_canvas_positions():
    tower = MiniCPMVisionTower(
        vision_hidden_size=16,
        vision_intermediate_size=32,
        vision_num_heads=2,
        vision_num_layers=4,
        image_size=112,
        patch_size=14,
        insert_layer_id=1,
        downsample_mode="16x",
        llm_hidden_size=32,
        scale_resolution=112,
        max_slice_nums=4,
    ).eval()

    img = Image.fromarray(np.random.randint(0, 255, (224, 336, 3), dtype=np.uint8))
    embeds_single, tgt_single, grid_single = tower.encode_frame(img, max_slice_nums=1)
    assert len(embeds_single) == 1
    assert grid_single == (0, 0)
    hp, wp = int(tgt_single[0, 0]), int(tgt_single[0, 1])
    assert hp % 4 == 0 and wp % 4 == 0
    assert embeds_single[0].shape == ((hp // 4) * (wp // 4), 32)
    assert torch.isfinite(embeds_single[0]).all()

    # Multi-slice HD path
    embeds_hd, tgt_hd, (rows, cols) = tower.encode_frame(img, max_slice_nums=4)
    assert len(embeds_hd) == 1 + rows * cols
    assert rows * cols > 1
    assert all(e.shape[1] == 32 and torch.isfinite(e).all() for e in embeds_hd)

    # CanvasStreamPositions advances monotonic text_pos and compressed 3D pos
    cpos = CanvasStreamPositions()
    p_txt = cpos.text(3)
    assert p_txt.shape == (4, 3) and p_txt[0].tolist() == [0, 1, 2]
    spec = CanvasImageSpec(thumb_tokens=4, thumb_grid=(2, 2))
    p_img = cpos.image(spec)
    assert p_img.shape == (4, 6)  # <image> + 4 thumb + </image>
    assert p_img[0].tolist() == [3, 4, 5, 6, 7, 8]
    # T stays at base=3 across the image group, H/W span [3..4] with halo at 2 and 5
    assert p_img[1].tolist() == [3, 3, 3, 3, 3, 3]
    assert cpos.pos == 3 + 2 + 1


# ---------------------------------------------------------------------------
# 4. MiniCPMOmniRunner End-to-End across all 3 Quant Formats + Sleep/Wake + WS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quant_format", ["modelopt", "compressed_tensors", "bf16"])
def test_minicpm_runner_loads_all_three_formats_and_steps_omni(tmp_path: Path, quant_format: str):
    ckpt = tmp_path / f"minicpm_{quant_format}"
    _write_mini_checkpoint(ckpt, quant_format=quant_format, with_vocoder=False)

    runner = MiniCPMOmniRunner.load(
        ckpt,
        model_id=f"test/minicpm-{quant_format}",
        device="cpu",
        dtype=torch.float32,
        max_sessions=2,
        max_seq_len=512,
        load_vision=True,
        load_tts=True,
        load_token2wav=False,
    )
    # Inject fast miniature zero-ONNX Token2WavCodec so full audio synthesis executes end-to-end
    runner.token2wav = _make_mini_token2wav_codec()
    assert runner.is_nvfp4 == (quant_format != "bf16")
    assert runner.vision_tower is not None
    assert runner.tts_decoder is not None
    assert runner.slot_protocol is True

    sess = runner.open_session()
    t = np.arange(16000, dtype=np.float32) / 16000.0
    ref_wav = _make_wav_bytes(0.1 * np.sin(2.0 * np.pi * 260.0 * t), sr=16000)
    prep = runner.prepare_session(
        sess.session_id,
        system_prompt="You are a concise podcast co-host.",
        ref_audio=ref_wav,
        speak_threshold=0.0,
        max_new_speak_tokens=6,
    )
    assert prep["kv_tokens"] > 0 and prep["has_vision"] and prep["has_tts"]

    # Unit 0: forced listen with audio + camera frame + text cue
    frame = Image.fromarray(np.full((112, 112, 3), 120, dtype=np.uint8))
    res_listen = runner.step_unit(
        sess.session_id,
        audio_16k=np.zeros(16480, dtype=np.float32),
        frames=[frame],
        text_list=["hello"],
        force_listen=True,
        greedy=True,
    )
    assert res_listen["is_listen"] is True
    assert res_listen["ls_decision"] == "forced_listen"
    assert res_listen["audio_waveform"].shape == (TOKEN2WAV_SAMPLE_RATE,)

    # Unit 1: force speak (speak_threshold=0.0) -> generates tokens + TTS codes + 24 kHz waveform
    res_speak = runner.step_unit(
        sess.session_id,
        audio_16k=np.zeros(16000, dtype=np.float32),
        frames=[frame],
        force_listen=False,
        speak_threshold=0.0,
        greedy=True,
    )
    assert res_speak["is_listen"] is False
    assert res_speak["p_speak"] is not None and 0.0 <= res_speak["p_speak"] <= 1.0
    assert res_speak["n_tts_tokens"] >= 0
    assert np.isfinite(res_speak["audio_waveform"]).all()

    # Sleep while session active must fail cleanly; closing session allows sleep/wake round-trip
    with pytest.raises(RuntimeError):
        runner.sleep()
    runner.close_session(sess.session_id)
    runner.sleep()
    assert runner.is_sleeping is True
    runner.wake_up()
    assert runner.is_sleeping is False
    runner.stop()


def test_minicpm_registry_detection_and_realtime_ws(tmp_path: Path):
    ckpt = tmp_path / "Xylolabs--MiniCPM-o-5_5-NVFP4"
    _write_mini_checkpoint(ckpt, quant_format="modelopt", with_vocoder=True)

    assert "minicpm_o" in MODEL_KINDS
    assert infer_model_kind("Xylolabs/MiniCPM-o-5_5-NVFP4", ckpt) == "minicpm_o"
    assert infer_model_kind("openbmb/MiniCPM-o-5_5", ckpt) == "minicpm_o"
    assert is_complete_checkpoint_dir(ckpt, "minicpm_o") is True

    # Test real FastAPI WS /v1/realtime and /ws/minicpmo routes via register_vision_text_routes
    import sys
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_app.serve.routes.vision_text import register_vision_text_routes

    runner = MiniCPMOmniRunner.load(
        ckpt,
        model_id="Xylolabs/MiniCPM-o-5_5-NVFP4",
        device="cpu",
        dtype=torch.float32,
        max_sessions=2,
        max_seq_len=512,
        load_token2wav=False,
    )
    runner.token2wav = _make_mini_token2wav_codec()

    class _StubLease:
        def __init__(self, r):
            self.runner = r
            self.released = False

        def release(self) -> None:
            self.released = True

    leases: list[_StubLease] = []

    async def _acquire_lease(_mid: str) -> _StubLease:
        lease = _StubLease(runner)
        leases.append(lease)
        return lease

    ctx = SimpleNamespace(
        resolve_model_id=lambda model_param, allowed_kinds=None: (
            "Xylolabs/MiniCPM-o-5_5-NVFP4"
            if (allowed_kinds is None or "minicpm_o" in allowed_kinds)
            else (_ for _ in ()).throw(ValueError("disallowed"))
        ),
        acquire_lease=_acquire_lease,
    )
    app = FastAPI()
    register_vision_text_routes(app, ctx)  # type: ignore[arg-type]

    client = TestClient(app)
    for ws_path in ("/v1/realtime?model=Xylolabs/MiniCPM-o-5_5-NVFP4", "/ws/minicpmo"):
        with client.websocket_connect(ws_path) as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"
            assert created["session"]["has_vision"] is True

            ws.send_json({"type": "session.start", "instructions": "hello podcast", "max_new_speak_tokens": 5})
            updated = ws.receive_json()
            assert updated["type"] == "session.updated"

            # Stage a 1 FPS JPEG video frame + step a unit
            img_buf = io.BytesIO()
            Image.new("RGB", (112, 112), color=(40, 80, 120)).save(img_buf, format="JPEG")
            ws.send_json({"type": "input_video_frame", "frame": base64.b64encode(img_buf.getvalue()).decode("ascii")})
            pcm_b64 = base64.b64encode(np.zeros(16480, dtype="<i2").tobytes()).decode("ascii")
            ws.send_json({"type": "unit.step", "audio": pcm_b64, "sample_rate": 16000, "force_listen": True, "greedy": True})

            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "unit.done":
                    break
            done = events[-1]
            assert done["is_listen"] is True
            assert done["unit_index"] == 1
            ws.send_json({"type": "session.close"})

    assert len(leases) == 2 and all(lease.released for lease in leases)
    assert runner.active_requests == 0
    runner.stop()

    # Zero-ONNX / zero-transformers runtime guarantee
    for forbidden in ("onnx", "onnxruntime", "transformers", "torchaudio", "librosa", "einops", "minicpmo_utils"):
        assert forbidden not in sys.modules, f"Forbidden runtime dependency loaded: {forbidden}"
