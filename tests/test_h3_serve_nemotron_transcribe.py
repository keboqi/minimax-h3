"""Unit tests for Mamba-2 SSD kernels and native `NemotronTranscribeRunner` in `h3-serve`."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.kernels import mamba2_ssd_prefill, mamba2_ssm_decode_step
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.nemotron_transcribe import (
    NemotronTranscribeRunner,
    _ctc_viterbi_align_words,
    _extract_diarization_segments,
)
from h3_app.serve.registry import MODEL_KINDS, ModelSpec, infer_model_kind, register_model_spec


def _make_wav_bytes(dur_s: float = 0.5, sr: int = 16000) -> bytes:
    t = np.linspace(0, dur_s, int(sr * dur_s), dtype=np.float32)
    pcm = (np.sin(2 * np.pi * 440.0 * t) * 0.25 * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _pack_nvfp4_zeros_or_pattern(out_dim: int, in_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build valid ModelOpt NVFP4 `(weight U8, weight_scale F8_E4M3, weight_scale_2 F32)`."""
    assert in_dim % 16 == 0
    packed = torch.randint(0, 256, (out_dim, in_dim // 2), dtype=torch.uint8)
    bscale = torch.ones((out_dim, in_dim // 16), dtype=torch.float32).to(torch.float8_e4m3fn)
    gscale = torch.tensor(0.02, dtype=torch.float32)
    return packed, bscale, gscale


def test_mamba2_ssd_prefill_matches_step_decode() -> None:
    torch.manual_seed(7)
    seq_len = 19  # non-multiple of chunk_size=8 to test padded tail state
    n_heads, head_dim, state_size, n_groups, d_conv = 4, 8, 16, 2, 4
    d_inner = n_heads * head_dim
    conv_dim = d_inner + 2 * n_groups * state_size

    xbc = torch.randn(seq_len, conv_dim) * 0.3
    z = torch.randn(seq_len, d_inner) * 0.3
    dt = torch.randn(seq_len, n_heads) * 0.2
    conv_w = torch.randn(conv_dim, 1, d_conv) * 0.2
    conv_b = torch.randn(conv_dim) * 0.1
    A_log = torch.randn(n_heads) * 0.1 - 1.0
    D = torch.ones(n_heads) * 0.5
    dt_bias = torch.randn(n_heads) * 0.1
    norm_w = torch.ones(d_inner)

    cs_prefill = torch.zeros(1, conv_dim, d_conv)
    ss_prefill = torch.zeros(1, n_heads, head_dim, state_size)
    y_prefill = mamba2_ssd_prefill(
        xbc, z, dt, conv_w, conv_b, A_log, D, dt_bias, norm_w,
        cs_prefill, ss_prefill, 0,
        n_heads=n_heads, head_dim=head_dim, state_size=state_size, n_groups=n_groups, chunk_size=8,
    )

    cs_step = torch.zeros(1, conv_dim, d_conv)
    ss_step = torch.zeros(1, n_heads, head_dim, state_size)
    slots = torch.tensor([0], dtype=torch.int32)
    ys = []
    for t in range(seq_len):
        yt = mamba2_ssm_decode_step(
            xbc[t : t + 1], z[t : t + 1], dt[t : t + 1],
            conv_w, conv_b, A_log, D, dt_bias, norm_w,
            cs_step, ss_step, slots,
            n_heads=n_heads, head_dim=head_dim, state_size=state_size, n_groups=n_groups,
        )
        ys.append(yt)
    y_step = torch.cat(ys, dim=0)

    assert torch.allclose(y_prefill, y_step, atol=1e-4, rtol=1e-4)
    assert torch.allclose(cs_prefill, cs_step, atol=1e-6)
    assert torch.allclose(ss_prefill, ss_step, atol=1e-4, rtol=1e-4)


def _build_synthetic_nemotron_transcribe_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "llm_backbone").mkdir(parents=True, exist_ok=True)

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<spk:0>": 3, "Hello": 4, "world.": 5, "<unk>": 6}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(root / "tokenizer.json"))

    h = 32  # divisible by 16 for NVFP4!
    asr_d = 32
    feat_in = 16
    sf = 4
    mamba_heads, mamba_hd, state_sz, n_groups, d_conv = 4, 8, 16, 2, 4
    d_inner = mamba_heads * mamba_hd
    conv_dim = d_inner + 2 * n_groups * state_sz

    top_cfg = {
        "pretrained_llm": "llm_backbone",
        "prompt_format": "nemotron3p5",
        "audio_locator_tag": "<|audio|>",
        "encoder_chunk_size_seconds": 30.0,
        "perception": {
            "output_dim": h,
            "encoder": {
                "feat_in": feat_in,
                "d_model": asr_d,
                "n_heads": 2,
                "n_layers": 1,
                "ff_expansion": 2,
                "subsampling_factor": sf,
                "rotary_fraction": 0.5,
                "rope_base": 10000.0,
            },
        },
    }
    llm_cfg = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "vocab_size": len(vocab),
        "hidden_size": h,
        "layers_block_type": ["mamba", "moe", "attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rope_theta": 10000.0,
        "layer_norm_epsilon": 1e-5,
        "max_position_embeddings": 256,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mamba_num_heads": mamba_heads,
        "mamba_head_dim": mamba_hd,
        "ssm_state_size": state_sz,
        "n_groups": n_groups,
        "conv_kernel": d_conv,
        "chunk_size": 8,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "moe_shared_expert_intermediate_size": 16,
        "n_shared_experts": 1,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
    }
    (root / "config.json").write_text(json.dumps(top_cfg), encoding="utf-8")
    (root / "llm_backbone" / "config.json").write_text(json.dumps(llm_cfg), encoding="utf-8")

    torch.manual_seed(11)
    perc: dict[str, torch.Tensor] = {
        "perception.preprocessor.featurizer.fb": torch.rand(1, feat_in, 257) * 0.05,
        "perception.preprocessor.featurizer.window": torch.hann_window(400),
        "perception.encoder.asr_encoder.pre_encode.proj.weight": torch.randn(asr_d, feat_in * sf) * 0.02,
        "perception.encoder.asr_encoder.embed_norm.weight": torch.ones(asr_d),
        "perception.encoder.asr_encoder.embed_norm.bias": torch.zeros(asr_d),
        "perception.encoder.asr_encoder.final_norm.weight": torch.ones(asr_d),
        "perception.encoder.asr_encoder.final_norm.bias": torch.zeros(asr_d),
        "perception.encoder.asr_norm.weight": torch.ones(asr_d),
        "perception.encoder.asr_norm.bias": torch.zeros(asr_d),
        "perception.proj.weight": torch.randn(h, asr_d) * 0.02,
        "perception.proj.bias": torch.zeros(h),
    }
    p0 = "perception.encoder.asr_encoder.layers.0"
    perc[f"{p0}.norm1.weight"] = torch.ones(asr_d)
    perc[f"{p0}.norm1.bias"] = torch.zeros(asr_d)
    perc[f"{p0}.norm2.weight"] = torch.ones(asr_d)
    perc[f"{p0}.norm2.bias"] = torch.zeros(asr_d)
    perc[f"{p0}.attn.q_norm.weight"] = torch.ones(asr_d // 2)
    perc[f"{p0}.attn.q_norm.bias"] = torch.zeros(asr_d // 2)
    perc[f"{p0}.attn.k_norm.weight"] = torch.ones(asr_d // 2)
    perc[f"{p0}.attn.k_norm.bias"] = torch.zeros(asr_d // 2)
    # FP8 E4M3 weights in perception encoder
    for name, shape in [
        (f"{p0}.attn.w_qkv", (asr_d * 3, asr_d)),
        (f"{p0}.attn.out_proj", (asr_d, asr_d)),
        (f"{p0}.ffn.net.0", (asr_d * 2, asr_d)),
        (f"{p0}.ffn.net.3", (asr_d, asr_d * 2)),
    ]:
        perc[f"{name}.weight"] = (torch.randn(*shape) * 0.05).to(torch.float8_e4m3fn)
        perc[f"{name}.weight_scale"] = torch.tensor(0.1, dtype=torch.float32)
        if not name.endswith("w_qkv"):
            perc[f"{name}.bias"] = torch.zeros(shape[0])
    save_file(perc, str(root / "perception.safetensors"))

    bb: dict[str, torch.Tensor] = {
        "backbone.embeddings.weight": torch.randn(len(vocab), h) * 0.02,
        "backbone.norm_f.weight": torch.ones(h),
        "lm_head.weight": torch.randn(len(vocab), h) * 0.02,
        # Layer 0: Mamba-2 (FP8 in_proj/out_proj)
        "backbone.layers.0.norm.weight": torch.ones(h),
        "backbone.layers.0.mixer.in_proj.weight": (torch.randn(d_inner + conv_dim + mamba_heads, h) * 0.05).to(torch.float8_e4m3fn),
        "backbone.layers.0.mixer.in_proj.weight_scale": torch.tensor(0.1, dtype=torch.float32),
        "backbone.layers.0.mixer.out_proj.weight": (torch.randn(h, d_inner) * 0.05).to(torch.float8_e4m3fn),
        "backbone.layers.0.mixer.out_proj.weight_scale": torch.tensor(0.1, dtype=torch.float32),
        "backbone.layers.0.mixer.conv1d.weight": torch.randn(conv_dim, 1, d_conv) * 0.05,
        "backbone.layers.0.mixer.conv1d.bias": torch.zeros(conv_dim),
        "backbone.layers.0.mixer.A_log": torch.zeros(mamba_heads),
        "backbone.layers.0.mixer.D": torch.ones(mamba_heads),
        "backbone.layers.0.mixer.dt_bias": torch.zeros(mamba_heads),
        "backbone.layers.0.mixer.norm.weight": torch.ones(d_inner),
        # Layer 1: MoE (NVFP4 experts + shared expert)
        "backbone.layers.1.norm.weight": torch.ones(h),
        "backbone.layers.1.mixer.gate.weight": torch.randn(4, h) * 0.05,
        "backbone.layers.1.mixer.gate.e_score_correction_bias": torch.zeros(4),
        # Layer 2: GQA Attention (NVFP4)
        "backbone.layers.2.norm.weight": torch.ones(h),
    }
    for e in range(4):
        w, bs, gs = _pack_nvfp4_zeros_or_pattern(16, h)
        bb[f"backbone.layers.1.mixer.experts.{e}.up_proj.weight"] = w
        bb[f"backbone.layers.1.mixer.experts.{e}.up_proj.weight_scale"] = bs
        bb[f"backbone.layers.1.mixer.experts.{e}.up_proj.weight_scale_2"] = gs
        w, bs, gs = _pack_nvfp4_zeros_or_pattern(h, 16)
        bb[f"backbone.layers.1.mixer.experts.{e}.down_proj.weight"] = w
        bb[f"backbone.layers.1.mixer.experts.{e}.down_proj.weight_scale"] = bs
        bb[f"backbone.layers.1.mixer.experts.{e}.down_proj.weight_scale_2"] = gs
    for name, shape in [
        ("backbone.layers.1.mixer.shared_experts.up_proj", (16, h)),
        ("backbone.layers.1.mixer.shared_experts.down_proj", (h, 16)),
        ("backbone.layers.2.mixer.q_proj", (32, h)),
        ("backbone.layers.2.mixer.k_proj", (16, h)),
        ("backbone.layers.2.mixer.v_proj", (16, h)),
        ("backbone.layers.2.mixer.o_proj", (h, 32)),
    ]:
        w, bs, gs = _pack_nvfp4_zeros_or_pattern(*shape)
        bb[f"{name}.weight"] = w
        bb[f"{name}.weight_scale"] = bs
        bb[f"{name}.weight_scale_2"] = gs

    save_file(bb, str(root / "model-00001-of-00001.safetensors"))
    return root


def test_registry_disables_nemotron_graph_on_load_and_wake(tmp_path: Path) -> None:
    model_dir = _build_synthetic_nemotron_transcribe_dir(tmp_path / "nemotron")
    spec = ModelSpec(model_id="nemotron", kind="nemotron_transcribe", model_path=model_dir)
    with patch("h3_app.serve.models.nemotron_transcribe.supports_paged_decode_graph") as probe:
        runner = MODEL_KINDS[spec.kind].load_runner(ModelSupervisor("cpu"), spec, None, False, lambda _: None)
        try:
            runner.sleep()
            runner.wake_up()
            probe.assert_not_called()
        finally:
            runner.stop()


def test_nemotron_transcribe_load_sleep_wake_and_http(tmp_path: Path) -> None:
    model_dir = _build_synthetic_nemotron_transcribe_dir(tmp_path / "Nemotron-3.5-Transcribe")
    assert infer_model_kind("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4", model_dir) == "nemotron_transcribe"

    runner = NemotronTranscribeRunner.load(model_dir, device="cpu", dtype=torch.float32)
    try:
        wav = _make_wav_bytes(0.5)
        out1 = runner.transcribe_audio_bytes(wav, max_new_tokens=6)
        assert isinstance(out1["text"], str) and out1["duration_s"] > 0.0

        runner.sleep()
        assert runner.is_sleeping
        runner.wake_up()
        assert not runner.is_sleeping

        out2 = runner.transcribe_audio_bytes(wav, max_new_tokens=6)
        assert out1["text"] == out2["text"]
    finally:
        runner.stop()

    # HTTP `/v1/audio/transcriptions` integration test
    supervisor = ModelSupervisor(device="cpu")
    spec = ModelSpec(
        model_id="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
        kind="nemotron_transcribe",
        model_path=model_dir,
    )
    register_model_spec(supervisor, spec)
    app = build_h3_serve_app(
        supervisor,
        model_kinds={"nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4": "nemotron_transcribe"},
    )
    client = TestClient(app)
    b64_wav = base64.b64encode(_make_wav_bytes(0.4)).decode("ascii")
    r = client.post(
        "/v1/audio/transcriptions",
        json={
            "model": "nemotron-3.5-transcribe",
            "audio": b64_wav,
            "max_new_tokens": 5,
            "response_format": "verbose_json",
        },
    )
    assert r.status_code == 200, r.text
    payload = r.json()
    assert "text" in payload
    assert isinstance(payload.get("choices"), list)
    assert isinstance(payload.get("ctc_timestamps"), dict)
    assert isinstance(payload["ctc_timestamps"].get("words"), list)


def test_nemotron_transcribe_diarizer_and_ctc_head_load_sleep_wake(tmp_path: Path) -> None:
    model_dir = _build_synthetic_nemotron_transcribe_dir(tmp_path / "Nemotron-Full")
    # Augment config.json with diarization_model & ctc_timestamps metadata
    top_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    top_cfg["perception"]["encoder"]["spk_kernel_scale"] = 1.0
    top_cfg["perception"]["encoder"]["diarization_model"] = {"encoder": {"n_heads": 4}}
    top_cfg["ctc_timestamps"] = {
        "decoder_config": {
            "vocabulary": ["<unk>", "▁Hello", "▁world."],
            "transformer": {"n_heads": 2},
        }
    }
    (model_dir / "config.json").write_text(json.dumps(top_cfg), encoding="utf-8")

    # Add embedded Sortformer diarizer weights into perception.safetensors
    from safetensors.torch import load_file

    perc = {k: v.clone() for k, v in load_file(str(model_dir / "perception.safetensors")).items()}
    diar_d, feat_in, sf, n_spk = 32, 16, 4, 8
    dp = "perception.encoder.diarization_model"
    perc[f"{dp}.encoder.pre_encode.proj.weight"] = torch.randn(diar_d, feat_in * sf) * 0.02
    perc[f"{dp}.encoder.embed_norm.weight"] = torch.ones(diar_d)
    perc[f"{dp}.encoder.embed_norm.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.encoder.layers.0.norm1.weight"] = torch.ones(diar_d)
    perc[f"{dp}.encoder.layers.0.norm1.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.encoder.layers.0.attn.w_qkv.weight"] = torch.randn(diar_d * 3, diar_d) * 0.02
    perc[f"{dp}.encoder.layers.0.attn.out_proj.weight"] = torch.randn(diar_d, diar_d) * 0.02
    perc[f"{dp}.encoder.layers.0.attn.out_proj.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.encoder.layers.0.norm2.weight"] = torch.ones(diar_d)
    perc[f"{dp}.encoder.layers.0.norm2.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.encoder.layers.0.ffn.net.0.weight"] = torch.randn(diar_d * 2, diar_d) * 0.02
    perc[f"{dp}.encoder.layers.0.ffn.net.0.bias"] = torch.zeros(diar_d * 2)
    perc[f"{dp}.encoder.layers.0.ffn.net.3.weight"] = torch.randn(diar_d, diar_d * 2) * 0.02
    perc[f"{dp}.encoder.layers.0.ffn.net.3.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.encoder.final_norm.weight"] = torch.ones(diar_d)
    perc[f"{dp}.encoder.final_norm.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.sortformer_modules.encoder_proj.weight"] = torch.randn(diar_d, diar_d) * 0.02
    perc[f"{dp}.sortformer_modules.encoder_proj.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.sortformer_modules.first_hidden_to_hidden.weight"] = torch.randn(diar_d, diar_d) * 0.02
    perc[f"{dp}.sortformer_modules.first_hidden_to_hidden.bias"] = torch.zeros(diar_d)
    perc[f"{dp}.sortformer_modules.single_hidden_to_spks.weight"] = torch.zeros(n_spk, diar_d)
    # Bias speaker 0 active (> 0.5 after sigmoid) so diarization emits a segment
    spk_bias = torch.full((n_spk,), -4.0)
    spk_bias[0] = 4.0
    perc[f"{dp}.sortformer_modules.single_hidden_to_spks.bias"] = spk_bias
    # High-resolution 8x subpixel_upsample Conv1d [tf_d * 8, tf_d, 3]
    perc[f"{dp}.sortformer_modules.subpixel_upsample.weight"] = torch.randn(diar_d * 8, diar_d, 3) * 0.02
    perc[f"{dp}.sortformer_modules.subpixel_upsample.bias"] = torch.zeros(diar_d * 8)
    perc["perception.encoder.diar_norm.weight"] = torch.ones(n_spk)
    perc["perception.encoder.diar_norm.bias"] = torch.zeros(n_spk)
    save_file(perc, str(model_dir / "perception.safetensors"))

    # Add model-ctc-bf16.safetensors
    asr_d, ctc_vocab_sz = 32, 4  # 3 tokens + 1 blank
    cp = "ctc_timestamp.decoder"
    ctc: dict[str, torch.Tensor] = {
        f"{cp}.upsample.weight": torch.randn(asr_d, asr_d, 2) * 0.02,
        f"{cp}.upsample.bias": torch.zeros(asr_d),
        f"{cp}.transformer.embed_norm.weight": torch.ones(asr_d),
        f"{cp}.transformer.embed_norm.bias": torch.zeros(asr_d),
        f"{cp}.transformer.layers.0.norm1.weight": torch.ones(asr_d),
        f"{cp}.transformer.layers.0.norm1.bias": torch.zeros(asr_d),
        f"{cp}.transformer.layers.0.attn.q_norm.weight": torch.ones(asr_d // 2),
        f"{cp}.transformer.layers.0.attn.q_norm.bias": torch.zeros(asr_d // 2),
        f"{cp}.transformer.layers.0.attn.k_norm.weight": torch.ones(asr_d // 2),
        f"{cp}.transformer.layers.0.attn.k_norm.bias": torch.zeros(asr_d // 2),
        f"{cp}.transformer.layers.0.attn.w_qkv.weight": torch.randn(asr_d * 3, asr_d) * 0.02,
        f"{cp}.transformer.layers.0.attn.out_proj.weight": torch.randn(asr_d, asr_d) * 0.02,
        f"{cp}.transformer.layers.0.attn.out_proj.bias": torch.zeros(asr_d),
        f"{cp}.transformer.layers.0.norm2.weight": torch.ones(asr_d),
        f"{cp}.transformer.layers.0.norm2.bias": torch.zeros(asr_d),
        f"{cp}.transformer.layers.0.ffn.net.0.weight": torch.randn(asr_d * 2, asr_d) * 0.02,
        f"{cp}.transformer.layers.0.ffn.net.0.bias": torch.zeros(asr_d * 2),
        f"{cp}.transformer.layers.0.ffn.net.3.weight": torch.randn(asr_d, asr_d * 2) * 0.02,
        f"{cp}.transformer.layers.0.ffn.net.3.bias": torch.zeros(asr_d),
        f"{cp}.transformer.final_norm.weight": torch.ones(asr_d),
        f"{cp}.transformer.final_norm.bias": torch.zeros(asr_d),
        f"{cp}.residual_scale": torch.tensor(0.1),
        f"{cp}.decoder_layers.0.weight": torch.randn(ctc_vocab_sz, asr_d, 1) * 0.02,
        f"{cp}.decoder_layers.0.bias": torch.zeros(ctc_vocab_sz),
    }
    save_file(ctc, str(model_dir / "model-ctc-bf16.safetensors"))

    runner = NemotronTranscribeRunner.load(model_dir, device="cpu", dtype=torch.float32)
    try:
        st = runner.stats()
        assert st["has_diarizer"] is True
        assert st["has_ctc_head"] is True
        wav = _make_wav_bytes(0.5)
        out1 = runner.transcribe_audio_bytes(wav, max_new_tokens=6)
        diar = out1["ctc_timestamps"]["diarization"]
        assert len(diar) == 1 and diar[0]["speaker"] == "speaker_0" and diar[0]["end"] > diar[0]["start"]

        runner.sleep()
        runner.wake_up()
        out2 = runner.transcribe_audio_bytes(wav, max_new_tokens=6)
        assert out1["text"] == out2["text"]
        assert out2["ctc_timestamps"]["diarization"] == diar
    finally:
        runner.stop()


def test_ctc_viterbi_and_diarization_segments() -> None:
    # 20 frames at 40 ms = 0.80 s; blank_id = 3; token 1 peaks at frames 3..5, token 2 peaks at frames 12..15
    lp = np.full((20, 4), -10.0, dtype=np.float32)
    lp[:, 3] = -0.05  # blank default
    lp[3:6, 1] = -0.01
    lp[3:6, 3] = -8.0
    lp[12:16, 2] = -0.01
    lp[12:16, 3] = -8.0
    words = _ctc_viterbi_align_words(
        lp,
        [("Hello", "speaker_0"), ("world", "speaker_1")],
        [[1], [2]],
        blank_id=3,
        frame_s=0.04,
        duration_s=0.80,
    )
    assert len(words) == 2
    assert words[0] == {"word": "Hello", "start": 0.12, "end": 0.24, "speaker": "speaker_0"}
    assert words[1] == {"word": "world", "start": 0.48, "end": 0.64, "speaker": "speaker_1"}

    probs = np.zeros((10, 4), dtype=np.float32)
    probs[1:5, 0] = 0.9
    probs[3:8, 2] = 0.8
    segs = _extract_diarization_segments(probs, frame_s=0.08)
    assert segs == [
        {"start": 0.08, "end": 0.4, "speaker": "speaker_0"},
        {"start": 0.24, "end": 0.64, "speaker": "speaker_2"},
    ]
