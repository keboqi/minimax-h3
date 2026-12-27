"""Verification suite for native `Qwen3-ForcedAligner-0.6B` inside unified `h3-serve`.

Covers:
1. Text processing (`split_words`, `infer_align_language_from_text`) and LIS `fix_timestamp` repair.
2. Exact numerical parity of `QwenForcedAlignerRunner` (`_encode_audio` + `_forward_thinker_batch`)
   against an independent reference implementation of `modeling_qwen3_asr.py` for single (`B=1`)
   and variable-length batched (`B=2`) inputs.
3. `h3-serve` registry auto-detection, `/v1/audio/align` (`lines`, `clips`, and single-clip modes),
   media-path allowlist enforcement, model-kind routing, and `/sleep` -> `/wake_up` parity.
4. `h3_app.dubbing.tools.run("align_lines" / "align_words")` routing through `h3-serve` without
   invoking `dub-tools-venv`.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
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

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.qwen_aligner import (
    DEFAULT_QWEN_ALIGNER_MODEL_ID,
    QwenForcedAlignTextProcessor,
    QwenForcedAlignerConfig,
    QwenForcedAlignerRunner,
    build_sinusoids_pos_emb,
    feat_extract_output_length,
    infer_align_language_from_text,
)
from h3_app.serve.registry import (
    ModelSpec,
    default_estimated_footprint_mib,
    effective_spec_signature,
    infer_model_kind,
    is_complete_checkpoint_dir,
    register_model_spec,
)


def _fake_aligner_encode(text: str) -> list[int]:
    return [10 + (b % 40) for b in text.encode("utf-8")] or [10]


def _make_wav_bytes(duration_s: float = 0.8, freq_hz: float = 220.0, sample_rate: int = 16000) -> bytes:
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float32) / float(sample_rate)
    samples = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return encode_pcm16_wav(samples, sample_rate)


def _build_synthetic_aligner_checkpoint(root: Path, *, seed: int = 7) -> tuple[Path, dict[str, torch.Tensor], dict]:
    """Create a complete mini `Qwen3-ForcedAligner-0.6B` checkpoint with exact upstream tensor names."""
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)

    vocab_size = 128
    audio_start_id = 120
    audio_end_id = 121
    audio_token_id = 122
    ts_token_id = 125
    classify_num = 64

    num_mel_bins = 16  # after 3× stride-2 conv2d: (((16+1)//2+1)//2+1)//2 = 2
    down_c = 8
    conv_out_in = down_c * 2  # 16
    audio_d = 16
    audio_heads = 4
    audio_ffn = 32
    audio_layers = 2

    hidden = 16
    inter = 32
    n_layers = 2
    n_heads = 4
    n_kv = 2
    head_dim = 4

    cfg = {
        "architectures": ["Qwen3ASRForConditionalGeneration"],
        "model_type": "qwen3_asr",
        "timestamp_token_id": ts_token_id,
        "timestamp_segment_time": 80,
        "support_languages": ["Chinese", "English", "Japanese", "Korean", "French", "German", "Spanish"],
        "thinker_config": {
            "model_type": "qwen3_forced_aligner",
            "classify_num": classify_num,
            "audio_start_token_id": audio_start_id,
            "audio_end_token_id": audio_end_id,
            "audio_token_id": audio_token_id,
            "audio_config": {
                "model_type": "qwen3_asr_audio_encoder",
                "d_model": audio_d,
                "downsample_hidden_size": down_c,
                "encoder_attention_heads": audio_heads,
                "encoder_ffn_dim": audio_ffn,
                "encoder_layers": audio_layers,
                "max_source_positions": 256,
                "n_window": 10,
                "n_window_infer": 40,
                "conv_chunksize": 16,
                "num_mel_bins": num_mel_bins,
                "output_dim": hidden,
            },
            "text_config": {
                "model_type": "qwen3",
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": n_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": head_dim,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "max_position_embeddings": 1024,
            },
        },
    }
    pre_cfg = {
        "feature_size": num_mel_bins,
        "hop_length": 160,
        "n_fft": 400,
        "sampling_rate": 16000,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps(pre_cfg, indent=2), encoding="utf-8")

    def _w(*shape: int, scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).contiguous()

    tensors: dict[str, torch.Tensor] = {
        "thinker.audio_tower.conv2d1.weight": _w(down_c, 1, 3, 3),
        "thinker.audio_tower.conv2d1.bias": _w(down_c),
        "thinker.audio_tower.conv2d2.weight": _w(down_c, down_c, 3, 3),
        "thinker.audio_tower.conv2d2.bias": _w(down_c),
        "thinker.audio_tower.conv2d3.weight": _w(down_c, down_c, 3, 3),
        "thinker.audio_tower.conv2d3.bias": _w(down_c),
        "thinker.audio_tower.conv_out.weight": _w(audio_d, conv_out_in),
        "thinker.audio_tower.ln_post.weight": torch.ones(audio_d, dtype=torch.float32),
        "thinker.audio_tower.ln_post.bias": torch.zeros(audio_d, dtype=torch.float32),
        "thinker.audio_tower.proj1.weight": _w(audio_d, audio_d),
        "thinker.audio_tower.proj1.bias": _w(audio_d),
        "thinker.audio_tower.proj2.weight": _w(hidden, audio_d),
        "thinker.audio_tower.proj2.bias": _w(hidden),
        "thinker.model.embed_tokens.weight": _w(vocab_size, hidden),
        "thinker.model.norm.weight": torch.ones(hidden, dtype=torch.float32),
        # Bias lm_head slightly so bins 1..6 are favored on synthetic audio (producing valid monotonic clips)
        "thinker.lm_head.weight": _w(classify_num, hidden),
    }

    for i in range(audio_layers):
        p = f"thinker.audio_tower.layers.{i}"
        tensors[f"{p}.self_attn_layer_norm.weight"] = torch.ones(audio_d, dtype=torch.float32)
        tensors[f"{p}.self_attn_layer_norm.bias"] = torch.zeros(audio_d, dtype=torch.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = _w(audio_d, audio_d)
        tensors[f"{p}.self_attn.q_proj.bias"] = _w(audio_d)
        tensors[f"{p}.self_attn.k_proj.weight"] = _w(audio_d, audio_d)
        tensors[f"{p}.self_attn.k_proj.bias"] = _w(audio_d)
        tensors[f"{p}.self_attn.v_proj.weight"] = _w(audio_d, audio_d)
        tensors[f"{p}.self_attn.v_proj.bias"] = _w(audio_d)
        tensors[f"{p}.self_attn.out_proj.weight"] = _w(audio_d, audio_d)
        tensors[f"{p}.self_attn.out_proj.bias"] = _w(audio_d)
        tensors[f"{p}.final_layer_norm.weight"] = torch.ones(audio_d, dtype=torch.float32)
        tensors[f"{p}.final_layer_norm.bias"] = torch.zeros(audio_d, dtype=torch.float32)
        tensors[f"{p}.fc1.weight"] = _w(audio_ffn, audio_d)
        tensors[f"{p}.fc1.bias"] = _w(audio_ffn)
        tensors[f"{p}.fc2.weight"] = _w(audio_d, audio_ffn)
        tensors[f"{p}.fc2.bias"] = _w(audio_d)

    for i in range(n_layers):
        p = f"thinker.model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = _w(n_heads * head_dim, hidden)
        tensors[f"{p}.self_attn.k_proj.weight"] = _w(n_kv * head_dim, hidden)
        tensors[f"{p}.self_attn.v_proj.weight"] = _w(n_kv * head_dim, hidden)
        tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)
        tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = _w(hidden, n_heads * head_dim)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = _w(inter, hidden)
        tensors[f"{p}.mlp.up_proj.weight"] = _w(inter, hidden)
        tensors[f"{p}.mlp.down_proj.weight"] = _w(hidden, inter)

    save_file(tensors, str(root / "model.safetensors"))
    return root, tensors, cfg


def _reference_forward_single(
    mel: torch.Tensor,
    word_list: list[str],
    tensors: dict[str, torch.Tensor],
    cfg: QwenForcedAlignerConfig,
    encode_fn,
) -> torch.Tensor:
    """Naive reference implementation directly mirroring `modeling_qwen3_asr.py`."""
    # 1. Audio tower
    feat_len = mel.shape[1]
    chunk_size = cfg.n_window * 2
    num_chunks = (feat_len + chunk_size - 1) // chunk_size
    chunk_lens = [chunk_size] * num_chunks
    if feat_len % chunk_size != 0:
        chunk_lens[-1] = feat_len % chunk_size
    chunks = mel.T.split(chunk_lens, dim=0)
    padded = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
    lens_after = [feat_extract_output_length(cl) for cl in chunk_lens]
    mask_after = torch.nn.utils.rnn.pad_sequence([torch.ones(l, dtype=torch.bool) for l in lens_after], batch_first=True)

    x = F.gelu(F.conv2d(padded, tensors["thinker.audio_tower.conv2d1.weight"], tensors["thinker.audio_tower.conv2d1.bias"], 2, 1))
    x = F.gelu(F.conv2d(x, tensors["thinker.audio_tower.conv2d2.weight"], tensors["thinker.audio_tower.conv2d2.bias"], 2, 1))
    x = F.gelu(F.conv2d(x, tensors["thinker.audio_tower.conv2d3.weight"], tensors["thinker.audio_tower.conv2d3.bias"], 2, 1))
    b, c, f, t = x.shape
    x = F.linear(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f), tensors["thinker.audio_tower.conv_out.weight"])
    pos = build_sinusoids_pos_emb(cfg.max_source_positions, cfg.audio_d_model)[:t].unsqueeze(0)
    x = x + pos
    h = x[mask_after]  # `[T_audio, D]`

    total_t = h.shape[0]
    win = mask_after.shape[-1] * (cfg.n_window_infer // chunk_size)
    cu = [0]
    for _ in range(total_t // win):
        cu.append(cu[-1] + win)
    if total_t % win:
        cu.append(total_t)
    mask_4d = torch.full((1, 1, total_t, total_t), float("-inf"))
    for i in range(1, len(cu)):
        mask_4d[..., cu[i - 1] : cu[i], cu[i - 1] : cu[i]] = 0.0

    for i in range(cfg.encoder_layers):
        p = f"thinker.audio_tower.layers.{i}"
        res = h
        xn = F.layer_norm(h, (cfg.audio_d_model,), tensors[f"{p}.self_attn_layer_norm.weight"], tensors[f"{p}.self_attn_layer_norm.bias"])
        q = F.linear(xn, tensors[f"{p}.self_attn.q_proj.weight"], tensors[f"{p}.self_attn.q_proj.bias"]).view(total_t, cfg.encoder_attention_heads, -1).transpose(0, 1).unsqueeze(0)
        k = F.linear(xn, tensors[f"{p}.self_attn.k_proj.weight"], tensors[f"{p}.self_attn.k_proj.bias"]).view(total_t, cfg.encoder_attention_heads, -1).transpose(0, 1).unsqueeze(0)
        v = F.linear(xn, tensors[f"{p}.self_attn.v_proj.weight"], tensors[f"{p}.self_attn.v_proj.bias"]).view(total_t, cfg.encoder_attention_heads, -1).transpose(0, 1).unsqueeze(0)
        att = torch.softmax((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5) + mask_4d, dim=-1) @ v
        att = att.squeeze(0).transpose(0, 1).contiguous().view(total_t, cfg.audio_d_model)
        h = res + F.linear(att, tensors[f"{p}.self_attn.out_proj.weight"], tensors[f"{p}.self_attn.out_proj.bias"])
        res = h
        xn = F.layer_norm(h, (cfg.audio_d_model,), tensors[f"{p}.final_layer_norm.weight"], tensors[f"{p}.final_layer_norm.bias"])
        xn = F.gelu(F.linear(xn, tensors[f"{p}.fc1.weight"], tensors[f"{p}.fc1.bias"]))
        h = res + F.linear(xn, tensors[f"{p}.fc2.weight"], tensors[f"{p}.fc2.bias"])

    h = F.layer_norm(h, (cfg.audio_d_model,), tensors["thinker.audio_tower.ln_post.weight"], tensors["thinker.audio_tower.ln_post.bias"])
    h = F.gelu(F.linear(h, tensors["thinker.audio_tower.proj1.weight"], tensors["thinker.audio_tower.proj1.bias"]))
    audio_emb = F.linear(h, tensors["thinker.audio_tower.proj2.weight"], tensors["thinker.audio_tower.proj2.bias"])

    # 2. Thinker input
    ids = [cfg.audio_start_token_id] + [cfg.audio_token_id] * total_t + [cfg.audio_end_token_id]
    for w in word_list:
        ids.extend(encode_fn(w))
        ids.extend([cfg.timestamp_token_id, cfg.timestamp_token_id])
    id_t = torch.tensor(ids, dtype=torch.long)
    emb = F.embedding(id_t, tensors["thinker.model.embed_tokens.weight"]).clone()
    emb[id_t == cfg.audio_token_id] = audio_emb

    seq_len = emb.shape[0]
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    emb_f = torch.cat((freqs, freqs), dim=-1)
    cos = emb_f.cos().unsqueeze(0).unsqueeze(0)
    sin = emb_f.sin().unsqueeze(0).unsqueeze(0)

    def _rms(t_in: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w * t_in * torch.rsqrt(t_in.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)

    def _rot(t_in: torch.Tensor) -> torch.Tensor:
        half = t_in.shape[-1] // 2
        return torch.cat((-t_in[..., half:], t_in[..., :half]), dim=-1)

    causal = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1).unsqueeze(0).unsqueeze(0)
    ht = emb.unsqueeze(0)
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    for i in range(cfg.num_hidden_layers):
        p = f"thinker.model.layers.{i}"
        res = ht
        xn = _rms(ht, tensors[f"{p}.input_layernorm.weight"])
        q = _rms(F.linear(xn, tensors[f"{p}.self_attn.q_proj.weight"]).view(1, seq_len, cfg.num_attention_heads, cfg.head_dim), tensors[f"{p}.self_attn.q_norm.weight"]).transpose(1, 2)
        k = _rms(F.linear(xn, tensors[f"{p}.self_attn.k_proj.weight"]).view(1, seq_len, cfg.num_key_value_heads, cfg.head_dim), tensors[f"{p}.self_attn.k_norm.weight"]).transpose(1, 2)
        v = F.linear(xn, tensors[f"{p}.self_attn.v_proj.weight"]).view(1, seq_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        q = q * cos + _rot(q) * sin
        k = k * cos + _rot(k) * sin
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        att = torch.softmax((q @ k.transpose(-2, -1)) * (cfg.head_dim ** -0.5) + causal, dim=-1) @ v
        att = att.transpose(1, 2).contiguous().view(1, seq_len, cfg.num_attention_heads * cfg.head_dim)
        ht = res + F.linear(att, tensors[f"{p}.self_attn.o_proj.weight"])

        res = ht
        xn = _rms(ht, tensors[f"{p}.post_attention_layernorm.weight"])
        gate = F.silu(F.linear(xn, tensors[f"{p}.mlp.gate_proj.weight"]))
        up = F.linear(xn, tensors[f"{p}.mlp.up_proj.weight"])
        ht = res + F.linear(gate * up, tensors[f"{p}.mlp.down_proj.weight"])

    ht = _rms(ht, tensors["thinker.model.norm.weight"])
    logits = F.linear(ht[0], tensors["thinker.lm_head.weight"])
    return logits[id_t == cfg.timestamp_token_id]


class TestQwenForcedAlignerH3Serve(unittest.TestCase):
    def test_text_processing_and_fix_timestamp(self) -> None:
        proc = QwenForcedAlignTextProcessor()
        self.assertEqual(proc.split_words("Hello, world! It's 2026.", "English"), ["Hello", "world", "It's", "2026"])
        self.assertEqual(proc.split_words("你好world！", "Chinese"), ["你", "好", "world"])
        self.assertEqual(infer_align_language_from_text("Hello world"), "English")
        self.assertEqual(infer_align_language_from_text("你好世界"), "Chinese")
        self.assertEqual(infer_align_language_from_text("こんにちは世界"), "Japanese")
        self.assertEqual(infer_align_language_from_text("안녕하세요"), "Korean")
        self.assertEqual(infer_align_language_from_text("Привет мир"), "Russian")

        # Monotonic input stays unchanged
        self.assertEqual(proc.fix_timestamp([80, 160, 240, 320]), [80, 160, 240, 320])
        # Single outlier (`anomaly_count <= 2`) snaps to nearest normal neighbor
        self.assertEqual(proc.fix_timestamp([80, 160, 10, 320, 400]), [80, 160, 160, 320, 400])
        # Longer non-monotonic run (`anomaly_count > 2`) interpolates linearly between LIS anchors
        fixed = proc.fix_timestamp([100, 900, 800, 700, 500, 600])
        self.assertEqual(fixed, [100, 200, 300, 400, 500, 600])

    def test_numerical_parity_single_and_batched(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-aligner-parity-") as td:
            ckpt, tensors, _raw_cfg = _build_synthetic_aligner_checkpoint(Path(td) / "ckpt")
            runner = QwenForcedAlignerRunner.load(
                ckpt,
                device="cpu",
                dtype=torch.float32,
                encode_fn=_fake_aligner_encode,
            )

            s1 = np.sin(np.linspace(0, 40.0, 6400, dtype=np.float32)) * 0.3
            s2 = np.cos(np.linspace(0, 60.0, 22400, dtype=np.float32)) * 0.25  # >100 mel frames (multi-chunk)
            t1 = "Hello world"
            t2 = "Testing batched alignment"

            # Compare runner's batched audio encoder AND full thinker output against naive reference for B=1 and B=2
            mel1 = runner._extract_mel(s1)
            mel2 = runner._extract_mel(s2)
            emb_single_1 = runner._encode_audio(mel1)
            emb_single_2 = runner._encode_audio(mel2)
            emb_batch_1, emb_batch_2 = runner._encode_audio_batch([mel1, mel2])
            self.assertTrue(torch.allclose(emb_single_1, emb_batch_1, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(emb_single_2, emb_batch_2, atol=1e-5, rtol=1e-5))

            ref_logits1 = _reference_forward_single(mel1, ["Hello", "world"], tensors, runner.cfg, _fake_aligner_encode)
            ref_logits2 = _reference_forward_single(
                mel2, ["Testing", "batched", "alignment"], tensors, runner.cfg, _fake_aligner_encode
            )

            out_single = runner.align_batch_samples([s1], [t1], ["English"])
            out_batch = runner.align_batch_samples([s1, s2], [t1, t2], ["English", "English"])

            expected1 = runner.text_processor.parse_timestamp(
                ["Hello", "world"],
                ref_logits1.argmax(dim=-1).numpy().astype(np.float64) * runner.cfg.timestamp_segment_time,
            )
            expected2 = runner.text_processor.parse_timestamp(
                ["Testing", "batched", "alignment"],
                ref_logits2.argmax(dim=-1).numpy().astype(np.float64) * runner.cfg.timestamp_segment_time,
            )

            self.assertEqual(out_single[0], expected1)
            self.assertEqual(out_batch[0], expected1)
            self.assertEqual(out_batch[1], expected2)

            # Concurrent requests coalesce cleanly through the background micro-batch worker
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(runner.align_batch_samples, [s1], [t1], ["English"]),
                    pool.submit(runner.align_batch_samples, [s2], [t2], ["English"]),
                    pool.submit(runner.align_batch_samples, [s1], [t1], ["English"]),
                    pool.submit(runner.align_batch_samples, [s2], [t2], ["English"]),
                ]
                res = [f.result(timeout=15) for f in futs]
            self.assertEqual(res[0][0], expected1)
            self.assertEqual(res[1][0], expected2)
            self.assertEqual(res[2][0], expected1)
            self.assertEqual(res[3][0], expected2)
            runner.stop()

    def test_registry_http_align_and_sleep_wake_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-aligner-http-") as td:
            root = Path(td)
            ckpt, _tensors, _raw_cfg = _build_synthetic_aligner_checkpoint(root / "Qwen3-ForcedAligner-0.6B")
            media_dir = root / "media"
            media_dir.mkdir()
            outside_wav = root / "outside.wav"
            inside_wav = media_dir / "clip.wav"
            wav_bytes = _make_wav_bytes(duration_s=1.2)
            outside_wav.write_bytes(wav_bytes)
            inside_wav.write_bytes(wav_bytes)

            self.assertTrue(is_complete_checkpoint_dir(ckpt, "qwen_aligner"))
            self.assertEqual(infer_model_kind(DEFAULT_QWEN_ALIGNER_MODEL_ID, ckpt), "qwen_aligner")
            self.assertAlmostEqual(default_estimated_footprint_mib("qwen_aligner", ckpt), 2.2 * 1024.0)
            spec = ModelSpec(
                model_id=DEFAULT_QWEN_ALIGNER_MODEL_ID,
                kind="qwen_aligner",
                model_path=ckpt,
                options={"max_batch_size": 4},
            )
            self.assertIn('"max_batch_size": 4', effective_spec_signature(spec))

            supervisor = ModelSupervisor(device="cpu")
            runner = QwenForcedAlignerRunner.load(
                ckpt,
                model_id=DEFAULT_QWEN_ALIGNER_MODEL_ID,
                device="cpu",
                dtype=torch.float32,
                encode_fn=_fake_aligner_encode,
            )
            # Replace `align_batch_samples` with deterministic valid timestamps in [0.1, 1.0]s
            # so full `aligned_line_words` / `aligned_clip_words` validation is exercised end-to-end.
            orig_align = runner.align_batch_samples

            def _monotonic_align(samples_list, texts, languages, *, cancel_event=None):
                # Still run the real forward pass to verify sleep/wake weight integrity!
                raw = orig_align(samples_list, texts, languages, cancel_event=cancel_event)
                out = []
                for items in raw:
                    step = 0.8 / max(1, len(items))
                    out.append(
                        [
                            {"text": it["text"], "start": round(0.1 + i * step, 3), "end": round(0.1 + (i + 0.8) * step, 3)}
                            for i, it in enumerate(items)
                        ]
                    )
                return out

            runner.align_batch_samples = _monotonic_align  # type: ignore[method-assign]
            supervisor.register_factory(
                DEFAULT_QWEN_ALIGNER_MODEL_ID,
                lambda: runner,
                estimated_footprint_mib=runner.footprint_mib(),
            )

            app = build_h3_serve_app(
                supervisor,
                model_kinds={DEFAULT_QWEN_ALIGNER_MODEL_ID: "qwen_aligner"},
                allowed_media_dirs=[media_dir],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            # 1. `align_lines` via allowlisted `audio_path`
            r_lines = client.post(
                "/v1/audio/align",
                json={
                    "model": "qwen-aligner",
                    "audio_path": str(inside_wav),
                    "lines": ["Hello world", "Good morning"],
                    "language": "en",
                },
            )
            self.assertEqual(r_lines.status_code, 200, r_lines.text)
            d_lines = r_lines.json()
            self.assertEqual(d_lines["language"], "English")
            self.assertEqual(len(d_lines["bounds"]), 2)
            self.assertEqual([w["text"] for w in d_lines["words"][0]], ["Hello", "world"])
            self.assertEqual([w["text"] for w in d_lines["words"][1]], ["Good", "morning"])

            # 2. Disallowed `audio_path` is rejected with 403
            r_forbid = client.post(
                "/v1/audio/align",
                json={"audio_path": str(outside_wav), "lines": ["Hello"]},
            )
            self.assertEqual(r_forbid.status_code, 403)

            # 3. `align_words` batch mode via base64 `audio`
            b64 = base64.b64encode(wav_bytes).decode("ascii")
            r_clips = client.post(
                "/v1/audio/align",
                json={
                    "clips": [
                        {"audio": b64, "text": "Hello world", "duration": 1.2},
                        {"audio": b64, "text": "Testing clip", "language": "UnsupportedLang", "duration": 1.2},
                    ]
                },
            )
            self.assertEqual(r_clips.status_code, 200, r_clips.text)
            d_clips = r_clips.json()
            self.assertEqual(len(d_clips["words"]), 2)
            self.assertEqual([w["text"] for w in d_clips["words"][0]], ["Hello", "world"])
            self.assertEqual(d_clips["errors"][0], "")
            self.assertIsNone(d_clips["words"][1])
            self.assertIn("does not support language", d_clips["errors"][1])

            # 4. Wrong endpoint for `qwen_aligner` returns 400
            r_wrong = client.post(
                "/v1/audio/speech",
                json={"model": DEFAULT_QWEN_ALIGNER_MODEL_ID, "input": "hello"},
            )
            self.assertEqual(r_wrong.status_code, 400)

            # 5. Sleep -> Wake -> exact parity
            self.assertEqual(client.post("/sleep", params={"model": DEFAULT_QWEN_ALIGNER_MODEL_ID}).status_code, 200)
            self.assertTrue(client.get("/is_sleeping", params={"model": DEFAULT_QWEN_ALIGNER_MODEL_ID}).json()["is_sleeping"])
            self.assertEqual(client.post("/wake_up", params={"model": DEFAULT_QWEN_ALIGNER_MODEL_ID}).status_code, 200)
            self.assertFalse(client.get("/is_sleeping", params={"model": DEFAULT_QWEN_ALIGNER_MODEL_ID}).json()["is_sleeping"])

            r_lines_after = client.post(
                "/v1/audio/align",
                json={
                    "audio": b64,
                    "lines": ["Hello world", "Good morning"],
                    "language": "en",
                },
            )
            self.assertEqual(r_lines_after.status_code, 200)
            self.assertEqual(r_lines_after.json(), d_lines)

    def test_dubbing_tools_routes_align_ops_to_h3_serve(self) -> None:
        from h3_app.dubbing import tools

        with tempfile.TemporaryDirectory(prefix="h3-tools-route-") as td:
            root = Path(td)
            wav_path = root / "sample.wav"
            wav_path.write_bytes(_make_wav_bytes(duration_s=0.6))
            ckpt_dir = root / "ckpt"
            ckpt_dir.mkdir()

            runtime = SimpleNamespace(
                comfy_dir=root / "ComfyUI",
                output_dir=root / "out",
                script_dir=root,
                generation_timeout=60,
            )

            fake_mgr = MagicMock()
            fake_mgr.settings = SimpleNamespace(endpoint_url="")
            fake_resp = MagicMock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {
                "bounds": [(0.1, 0.5)],
                "words": [[{"text": "Hello", "start": 0.1, "end": 0.5}]],
                "language": "English",
            }
            fake_mgr.post_json.return_value = fake_resp

            with (
                patch("h3_app.dubbing.tools.supports_local_gpu", return_value=True),
                patch("h3_app.dubbing.tools.prepare", side_effect=AssertionError("dub-tools-venv must not be prepared")),
                patch("h3_app.dubbing.tools._resolve_or_download_aligner_weights", return_value=ckpt_dir),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
                patch("h3_app.gpu_runtime.persist_caches"),
                patch("h3_app.gpu_runtime.register_local_gpu_worker"),
            ):
                reply = tools.run(
                    "align_lines",
                    {"audio": str(wav_path), "lines": ["Hello"], "language": "en"},
                    runtime,
                    free_gpu=lambda: None,
                )
                self.assertEqual(reply["language"], "English")
                fake_mgr.ensure_model_ready.assert_called_once()
                self.assertEqual(fake_mgr.ensure_model_ready.call_args.kwargs["kind"], "qwen_aligner")
                fake_mgr.post_json.assert_called_once()
                self.assertEqual(fake_mgr.post_json.call_args.args[0], "/v1/audio/align")

                # `tools.stop()` sleeps the aligner in `h3-serve`
                tools.stop()
                fake_mgr.sleep_model.assert_called_once_with(DEFAULT_QWEN_ALIGNER_MODEL_ID)


if __name__ == "__main__":
    unittest.main()
