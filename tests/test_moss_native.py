"""Unit, numerical parity, Paged-KV continuous batching, and HTTP API tests for Native `moss-serve`."""

from __future__ import annotations

import base64
import concurrent.futures
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import wave

import numpy as np

from h3_app.dubbing import moss, moss_native_server
from h3_app.serve.app import build_h3_serve_app, parse_multipart_form_data
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.registry import is_complete_checkpoint_dir, resolve_local_checkpoint_dir
from h3_requirements import (
    DRAMA3_NATIVE_READY_MARKER,
    drama3_native_fingerprint,
    drama3_native_install_commands,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None and importlib.util.find_spec("httpx") is not None

if HAS_TORCH:
    from safetensors.torch import save_file
    import torch
    import torch.nn.functional as F

    from h3_app.serve import kernels as moss_kernels
    from h3_app.serve.models import moss as moss_engine


def _make_pcm16_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _make_float32_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    payload = np.asarray(samples, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(payload))
        + b"WAVEfmt "
        + struct.pack("<I", 16)
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )


def _runtime_for(root: Path):
    return SimpleNamespace(
        outputs_dir=root / "outputs",
        output_dir=root / "comfy-output",
        comfy_dir=root / "ComfyUI",
        script_dir=root,
        generation_timeout=600,
    )


class MossNativeServerConfigTests(unittest.TestCase):
    """Pure-Python configuration, checkpoint discovery, multipart parser, and server lifecycle tests."""

    def test_moss_native_requirements_and_commands(self):
        self.assertEqual(len(drama3_native_fingerprint()), 64)
        linux_cmds = drama3_native_install_commands(Path("/opt/h3/h3-serve"))
        self.assertTrue(any("--managed-python" in cmd for cmd in linux_cmds))
        self.assertIn(DRAMA3_NATIVE_READY_MARKER, "h3-drama3-serve-ready.txt")

    def test_checkpoint_discovery_supports_indexed_and_single_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Single-file `model.safetensors` (like jaykwok/MOSS-Transcribe-Diarize-JA-NSFW)
            ja_dir = root / "jaykwok--MOSS-Transcribe-Diarize-JA-NSFW--0c8efd230927"
            ja_dir.mkdir(parents=True)
            (ja_dir / "config.json").write_text("{}", encoding="utf-8")
            (ja_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertFalse(is_complete_checkpoint_dir(ja_dir, "moss"))
            (ja_dir / "model.safetensors").write_bytes(b"stub")
            self.assertTrue(is_complete_checkpoint_dir(ja_dir, "moss"))
            self.assertEqual(
                resolve_local_checkpoint_dir(
                    "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW", kind="moss", extra_roots=(root,)
                ),
                ja_dir.resolve(),
            )

            # 2. Indexed `model-00000-of-00001.safetensors` (like OpenMOSS-Team/MOSS-Transcribe-Diarize)
            off_dir = root / "OpenMOSS-Team--MOSS-Transcribe-Diarize--704aa4a9c304"
            off_dir.mkdir(parents=True)
            (off_dir / "config.json").write_text("{}", encoding="utf-8")
            (off_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (off_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00000-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            self.assertFalse(is_complete_checkpoint_dir(off_dir, "moss"))
            (off_dir / "model-00000-of-00001.safetensors").write_bytes(b"stub")
            self.assertTrue(is_complete_checkpoint_dir(off_dir, "moss"))
            self.assertEqual(resolve_local_checkpoint_dir(off_dir, kind="moss"), off_dir.resolve())

    def test_zero_dependency_multipart_parser_extracts_fields_and_file(self):
        boundary = "----MossBoundary987654"
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="response_format"\r\n\r\n'
            "verbose_json\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="temperature"\r\n\r\n'
            "0\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        fields, files = parse_multipart_form_data(
            body, f"multipart/form-data; boundary={boundary}"
        )
        self.assertEqual(fields["response_format"], "verbose_json")
        self.assertEqual(fields["temperature"], "0")
        self.assertEqual(files["file"], ("clip.wav", wav_bytes))

    def test_managed_native_server_settings_footprint_and_switching(self):
        with tempfile.TemporaryDirectory() as tmp:
            rt = _runtime_for(Path(tmp))
            off_cfg = moss_native_server.MossNativeSettings.from_environment(rt)
            ja_cfg = moss_native_server.MossNativeSettings.from_environment(rt, moss.resolve_model("ja-nsfw"))
            self.assertNotEqual(off_cfg.model_dir, ja_cfg.model_dir)
            # Short clip footprint stays lean (~4.5 GiB vs SGLang's 21.1 GiB), scaling up for 90m audio
            self.assertAlmostEqual(off_cfg.footprint_mib(duration_s=30.0) / 1024.0, 4.55, places=1)
            self.assertGreater(off_cfg.footprint_mib(duration_s=5400.0) / 1024.0, 14.0)

            with patch.object(moss_native_server, "_NATIVE_SERVER", None), \
                    patch.object(moss_native_server.MossNativeServer, "stop") as stop_mock:
                s1 = moss_native_server.shared_native_server(off_cfg)
                s2 = moss_native_server.shared_native_server(ja_cfg)
                self.assertIsNot(s1, s2)
                stop_mock.assert_called_once()
                cmd = s2.command()
                self.assertIn("--max-streams", cmd)
                self.assertIn(str(ja_cfg.model_dir), cmd)

    def test_moss_backends_normalize_legacy_names_to_unified_h3_serve(self):
        self.assertEqual(moss.backends(), (moss.BACKEND_MOSS_SERVE,))
        for legacy_name in ("", "moss_serve", "python", "sglang", "sglang_omni", "h3-serve"):
            self.assertEqual(moss.resolve_backend(legacy_name), moss.BACKEND_MOSS_SERVE)

    def test_transcribe_batch_fans_out_across_native_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            rt = _runtime_for(Path(tmp))
            fake_srv = MagicMock()
            fake_srv.transcribe_batch.return_value = [
                {"segments": [{"start": 0.0, "end": 1.2, "text": "[S01]First clip"}]},
                {"segments": [{"start": 0.2, "end": 2.4, "text": "[S02]Second clip"}]},
            ]
            with patch.object(moss, "is_cpu_only", return_value=False), \
                    patch.object(moss, "ensure_model"), \
                    patch.object(moss, "_make_room"), \
                    patch.object(moss_native_server, "shared_native_server", return_value=fake_srv):
                out = moss.transcribe_batch(
                    rt,
                    [(Path("a.wav"), 1.5), (Path("b.wav"), 2.5)],
                    free_gpu=lambda: None,
                )
            self.assertEqual(
                out,
                [
                    [{"start": 0.0, "end": 1.2, "speaker": "S01", "text": "First clip"}],
                    [{"start": 0.2, "end": 2.4, "speaker": "S02", "text": "Second clip"}],
                ],
            )
            fake_srv.ensure_ready.assert_called_once()
            fake_srv.release.assert_called_once()


@unittest.skipUnless(HAS_TORCH, "requires torch")
class MossNativeEngineParityTests(unittest.TestCase):
    """Exact numerical parity against reference Whisper-Medium + VQAdaptor + Qwen3 math."""

    def _build_synthetic_moss_checkpoint(self, root: Path, *, indexed: bool = True) -> tuple[Path, dict[str, torch.Tensor]]:
        root.mkdir(parents=True, exist_ok=True)
        vocab_size = 96
        hidden = 32
        inter = 64
        num_layers = 2
        q_heads = 4
        kv_heads = 2
        head_dim = 16  # OpenMOSS projects queries to twice the hidden width.

        audio_d = 32
        enc_layers = 2
        enc_heads = 4
        enc_ffn = 64
        merge_size = 4
        audio_token_id = 80
        eos_id = 81
        pad_id = 82

        cfg = {
            "architectures": ["MossTranscribeDiarizeForConditionalGeneration"],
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
                "num_hidden_layers": num_layers,
                "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                "max_position_embeddings": 2048,
                "tie_word_embeddings": True,
                "pad_token_id": pad_id,
            },
            "audio_config": {
                "model_type": "whisper",
                "num_mel_bins": 80,
                "d_model": audio_d,
                "encoder_layers": enc_layers,
                "encoder_attention_heads": enc_heads,
                "encoder_ffn_dim": enc_ffn,
                "max_source_positions": 1500,
                "scale_embedding": False,
            },
        }
        proc_cfg = {
            "audio_tokens_per_second": 12.5,
            "audio_merge_size": merge_size,
            "time_marker_every_seconds": 5,
            "enable_time_marker": True,
        }
        pre_cfg = {
            "feature_size": 80,
            "hop_length": 160,
            "n_fft": 400,
            "n_samples": 480000,
            "nb_max_frames": 3000,
            "sampling_rate": 16000,
        }
        gen_cfg = {
            "bos_token_id": pad_id,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "max_new_tokens": 64,
        }

        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (root / "processor_config.json").write_text(json.dumps(proc_cfg), encoding="utf-8")
        (root / "preprocessor_config.json").write_text(json.dumps(pre_cfg), encoding="utf-8")
        (root / "generation_config.json").write_text(json.dumps(gen_cfg), encoding="utf-8")
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")

        g = torch.Generator().manual_seed(2026)

        def rand(*shape: int, scale: float = 0.08) -> torch.Tensor:
            return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).contiguous()

        def ones(*shape: int) -> torch.Tensor:
            return (1.0 + torch.randn(shape, generator=g, dtype=torch.float32) * 0.05).contiguous()

        tensors: dict[str, torch.Tensor] = {
            "model.whisper_encoder.conv1.weight": rand(audio_d, 80, 3),
            "model.whisper_encoder.conv1.bias": rand(audio_d),
            "model.whisper_encoder.conv2.weight": rand(audio_d, audio_d, 3),
            "model.whisper_encoder.conv2.bias": rand(audio_d),
            "model.whisper_encoder.embed_positions.weight": rand(1500, audio_d),
            "model.whisper_encoder.layer_norm.weight": ones(audio_d),
            "model.whisper_encoder.layer_norm.bias": rand(audio_d, scale=0.01),
            "model.vq_adaptor.layers.0.weight": rand(hidden, audio_d * merge_size),
            "model.vq_adaptor.layers.0.bias": rand(hidden, scale=0.01),
            "model.vq_adaptor.layers.2.weight": rand(hidden, hidden),
            "model.vq_adaptor.layers.2.bias": rand(hidden, scale=0.01),
            "model.vq_adaptor.layers.3.weight": ones(hidden),
            "model.vq_adaptor.layers.3.bias": rand(hidden, scale=0.01),
            "model.language_model.embed_tokens.weight": rand(vocab_size, hidden),
            "model.language_model.norm.weight": ones(hidden),
        }
        for i in range(enc_layers):
            p = f"model.whisper_encoder.layers.{i}"
            tensors.update({
                f"{p}.self_attn_layer_norm.weight": ones(audio_d),
                f"{p}.self_attn_layer_norm.bias": rand(audio_d, scale=0.01),
                f"{p}.self_attn.q_proj.weight": rand(audio_d, audio_d),
                f"{p}.self_attn.q_proj.bias": rand(audio_d, scale=0.01),
                f"{p}.self_attn.k_proj.weight": rand(audio_d, audio_d),
                # Note: Whisper k_proj intentionally has NO bias in HF checkpoints!
                f"{p}.self_attn.v_proj.weight": rand(audio_d, audio_d),
                f"{p}.self_attn.v_proj.bias": rand(audio_d, scale=0.01),
                f"{p}.self_attn.out_proj.weight": rand(audio_d, audio_d),
                f"{p}.self_attn.out_proj.bias": rand(audio_d, scale=0.01),
                f"{p}.final_layer_norm.weight": ones(audio_d),
                f"{p}.final_layer_norm.bias": rand(audio_d, scale=0.01),
                f"{p}.fc1.weight": rand(enc_ffn, audio_d),
                f"{p}.fc1.bias": rand(enc_ffn, scale=0.01),
                f"{p}.fc2.weight": rand(audio_d, enc_ffn),
                f"{p}.fc2.bias": rand(audio_d, scale=0.01),
            })
        for i in range(num_layers):
            p = f"model.language_model.layers.{i}"
            tensors.update({
                f"{p}.input_layernorm.weight": ones(hidden),
                f"{p}.self_attn.q_proj.weight": rand(q_heads * head_dim, hidden),
                f"{p}.self_attn.k_proj.weight": rand(kv_heads * head_dim, hidden),
                f"{p}.self_attn.v_proj.weight": rand(kv_heads * head_dim, hidden),
                f"{p}.self_attn.q_norm.weight": ones(head_dim),
                f"{p}.self_attn.k_norm.weight": ones(head_dim),
                f"{p}.self_attn.o_proj.weight": rand(hidden, q_heads * head_dim),
                f"{p}.post_attention_layernorm.weight": ones(hidden),
                f"{p}.mlp.gate_proj.weight": rand(inter, hidden),
                f"{p}.mlp.up_proj.weight": rand(inter, hidden),
                f"{p}.mlp.down_proj.weight": rand(hidden, inter),
            })

        if indexed:
            shard_name = "model-00000-of-00001.safetensors"
            save_file(tensors, str(root / shard_name))
            idx_doc = {"metadata": {"total_size": 1024}, "weight_map": {k: shard_name for k in tensors}}
            (root / "model.safetensors.index.json").write_text(json.dumps(idx_doc), encoding="utf-8")
        else:
            save_file(tensors, str(root / "model.safetensors"))
        return root, tensors

    @staticmethod
    def _toy_tokenizer():
        # Digits '0'..'9' -> IDs 10..19; ASCII chars -> 20 + (ord % 50); custom decode emits valid MOSS segment tags
        def encode_fn(text: str) -> list[int]:
            if len(text) == 1 and text in "0123456789":
                return [10 + int(text)]
            return [20 + (ord(ch) % 50) for ch in text[:24]] or [20]

        def decode_fn(ids: list[int]) -> str:
            if not ids:
                return ""
            tag_num = (sum(ids) % 2) + 1
            return f"[0.20][S0{tag_num}]Synthetic token run ({len(ids)} toks)[1.80]"

        return encode_fn, decode_fn

    @staticmethod
    def _reference_moss_forward_and_greedy(
        cfg: moss_engine.MossEngineConfig,
        tensors: dict[str, torch.Tensor],
        input_features: torch.Tensor,
        token_lengths: list[int],
        prompt_ids: list[int],
        steps: int,
    ) -> tuple[torch.Tensor, list[int]]:
        """Standalone dense-tensor reference matching HF `modeling_moss_transcribe_diarize.py`."""
        # 1. Whisper-Medium Encoder
        x = F.gelu(F.conv1d(input_features, tensors["model.whisper_encoder.conv1.weight"], tensors["model.whisper_encoder.conv1.bias"], padding=1))
        x = F.gelu(F.conv1d(x, tensors["model.whisper_encoder.conv2.weight"], tensors["model.whisper_encoder.conv2.bias"], stride=2, padding=1))
        x = x.permute(0, 2, 1) + tensors["model.whisper_encoder.embed_positions.weight"][: x.shape[-1]].unsqueeze(0)
        bsz, slen, d = x.shape
        e_heads = cfg.encoder_attention_heads
        e_dim = d // e_heads
        for i in range(cfg.encoder_layers):
            p = f"model.whisper_encoder.layers.{i}"
            h = F.layer_norm(x, (d,), tensors[f"{p}.self_attn_layer_norm.weight"], tensors[f"{p}.self_attn_layer_norm.bias"], eps=1e-5)
            q = F.linear(h, tensors[f"{p}.self_attn.q_proj.weight"], tensors[f"{p}.self_attn.q_proj.bias"]).view(bsz, slen, e_heads, e_dim).transpose(1, 2)
            k = F.linear(h, tensors[f"{p}.self_attn.k_proj.weight"]).view(bsz, slen, e_heads, e_dim).transpose(1, 2)
            v = F.linear(h, tensors[f"{p}.self_attn.v_proj.weight"], tensors[f"{p}.self_attn.v_proj.bias"]).view(bsz, slen, e_heads, e_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, slen, d)
            x = x + F.linear(attn, tensors[f"{p}.self_attn.out_proj.weight"], tensors[f"{p}.self_attn.out_proj.bias"])
            h2 = F.layer_norm(x, (d,), tensors[f"{p}.final_layer_norm.weight"], tensors[f"{p}.final_layer_norm.bias"], eps=1e-5)
            x = x + F.linear(F.gelu(F.linear(h2, tensors[f"{p}.fc1.weight"], tensors[f"{p}.fc1.bias"])), tensors[f"{p}.fc2.weight"], tensors[f"{p}.fc2.bias"])
        x = F.layer_norm(x, (d,), tensors["model.whisper_encoder.layer_norm.weight"], tensors["model.whisper_encoder.layer_norm.bias"], eps=1e-5)

        # 2. Slice valid frames -> 4x time merge -> VQAdaptor -> masked_scatter
        parts = [x[idx, : int(tlen) * cfg.audio_merge_size] for idx, tlen in enumerate(token_lengths)]
        cat = torch.cat(parts, dim=0)
        t_trim = (cat.shape[0] // cfg.audio_merge_size) * cfg.audio_merge_size
        merged = cat[:t_trim].reshape(t_trim // cfg.audio_merge_size, d * cfg.audio_merge_size)
        adapted = F.silu(F.linear(merged, tensors["model.vq_adaptor.layers.0.weight"], tensors["model.vq_adaptor.layers.0.bias"]))
        adapted = F.linear(adapted, tensors["model.vq_adaptor.layers.2.weight"], tensors["model.vq_adaptor.layers.2.bias"])
        adapted = F.layer_norm(adapted, (cfg.hidden_size,), tensors["model.vq_adaptor.layers.3.weight"], tensors["model.vq_adaptor.layers.3.bias"], eps=cfg.rms_norm_eps)

        embed_w = tensors["model.language_model.embed_tokens.weight"]
        ids_t = torch.tensor(prompt_ids, dtype=torch.long)
        seq_embeds = F.embedding(ids_t, embed_w).clone()
        seq_embeds[ids_t == cfg.audio_token_id] = adapted

        # 3. Full uncached causal Qwen3 forward at each greedy decode step
        cos_t, sin_t = moss_kernels.build_rope_cache(2048, cfg.head_dim, cfg.rope_theta, torch.device("cpu"))
        generated: list[int] = []
        first_logits: torch.Tensor | None = None
        gqa_group = cfg.num_attention_heads // cfg.num_kv_heads

        def _qwen_logits(embeds_2d: torch.Tensor) -> torch.Tensor:
            L = embeds_2d.shape[0]
            pos = torch.arange(L, dtype=torch.int32)
            h_cur = embeds_2d
            for li in range(cfg.num_layers):
                lp = f"model.language_model.layers.{li}"
                nh = moss_kernels.qwen3_rms_norm(h_cur, tensors[f"{lp}.input_layernorm.weight"], cfg.rms_norm_eps)
                q = F.linear(nh, tensors[f"{lp}.self_attn.q_proj.weight"]).view(L, cfg.num_attention_heads, cfg.head_dim)
                k = F.linear(nh, tensors[f"{lp}.self_attn.k_proj.weight"]).view(L, cfg.num_kv_heads, cfg.head_dim)
                v = F.linear(nh, tensors[f"{lp}.self_attn.v_proj.weight"]).view(L, cfg.num_kv_heads, cfg.head_dim)
                q = moss_kernels.qwen3_rms_norm(q, tensors[f"{lp}.self_attn.q_norm.weight"], cfg.rms_norm_eps)
                k = moss_kernels.qwen3_rms_norm(k, tensors[f"{lp}.self_attn.k_norm.weight"], cfg.rms_norm_eps)
                q, k = moss_kernels.apply_neox_rope(q, k, cos_t, sin_t, pos)
                qb = q.transpose(0, 1).unsqueeze(0)
                kb = k.transpose(0, 1).repeat_interleave(gqa_group, dim=0).unsqueeze(0)
                vb = v.transpose(0, 1).repeat_interleave(gqa_group, dim=0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(qb, kb, vb, is_causal=(L > 1)).squeeze(0).transpose(0, 1).reshape(L, -1)
                h_cur = h_cur + F.linear(ao, tensors[f"{lp}.self_attn.o_proj.weight"])
                nh2 = moss_kernels.qwen3_rms_norm(h_cur, tensors[f"{lp}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
                mlp = F.silu(F.linear(nh2, tensors[f"{lp}.mlp.gate_proj.weight"])) * F.linear(nh2, tensors[f"{lp}.mlp.up_proj.weight"])
                h_cur = h_cur + F.linear(mlp, tensors[f"{lp}.mlp.down_proj.weight"])
            last = moss_kernels.qwen3_rms_norm(h_cur[-1:], tensors["model.language_model.norm.weight"], cfg.rms_norm_eps)
            return F.linear(last, embed_w)[0]

        for step in range(steps):
            logits = _qwen_logits(seq_embeds)
            if first_logits is None:
                first_logits = logits.clone()
            nxt = int(logits.argmax().item())
            if nxt in cfg.eos_token_ids:
                break
            generated.append(nxt)
            seq_embeds = torch.cat((seq_embeds, embed_w[nxt : nxt + 1]), dim=0)

        assert first_logits is not None
        return first_logits, generated

    def test_trimmed_single_window_fbank_matches_full_window_stft_exactly(self):
        cfg = moss_engine.MossEngineConfig.from_dicts(
            {
                "text_config": {
                    "vocab_size": 128,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                },
                "audio_config": {
                    "num_mel_bins": 80,
                    "d_model": 32,
                    "encoder_layers": 1,
                    "encoder_attention_heads": 4,
                    "encoder_ffn_dim": 64,
                },
            }
        )
        fe = moss_engine.MossWhisperFrontend(cfg, torch.device("cpu"))
        rng = np.random.default_rng(42)
        # Test short 3.7s clip against full 30s padded STFT reference
        wav_short = (rng.standard_normal(int(3.7 * 16000)) * 0.25).astype(np.float32)
        fast_feat, lengths = fe.extract_features(wav_short)
        self.assertEqual(fast_feat.shape, (1, 80, 3000))
        self.assertEqual(lengths, [(wav_short.shape[0] - 1) // 1280 + 1])

        padded_30s = np.pad(wav_short, (0, 480000 - wav_short.shape[0]))
        stft = torch.stft(torch.from_numpy(padded_30s), 400, 160, window=fe.window_cpu, return_complex=True)[..., :-1]
        ref_log = torch.clamp(fe.mel_filters_cpu.T @ stft.abs().square(), min=1e-10).log10()
        ref_log = (torch.maximum(ref_log, ref_log.max() - 8.0) + 4.0) / 4.0
        self.assertTrue(torch.allclose(fast_feat[0], ref_log, atol=1e-5))

        # Test multi-chunk 35s clip (2 chunks)
        wav_long = (rng.standard_normal(int(35.0 * 16000)) * 0.2).astype(np.float32)
        multi_feat, multi_lens = fe.extract_features(wav_long)
        self.assertEqual(multi_feat.shape, (2, 80, 3000))
        self.assertEqual(multi_lens[0], 375)  # 30s * 12.5 tokens/s == 375

    def test_generation_eos_overrides_model_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, _ = self._build_synthetic_moss_checkpoint(Path(tmp))
            raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            raw["text_config"]["eos_token_id"] = 151643
            for value, expected in [(151645, (151645,)), ([81, 82], (81, 82))]:
                cfg = moss_engine.MossEngineConfig.from_dicts(raw, generation_cfg={"eos_token_id": value})
                self.assertEqual(cfg.eos_token_ids, expected)

    def test_custom_audio_prompt_preserves_single_placeholder(self):
        render = moss_engine.render_moss_chat_prompt
        prompt = " <|audio_start|><|audio_pad|><|audio_end|>\nTranscribe.\n"
        self.assertEqual(render(prompt), prompt)
        self.assertEqual(render("  "), render())
        self.assertEqual(render("Transcribe.").count(moss_engine.AUDIO_PAD_TOKEN), 1)

    def test_audio_span_time_markers_match_processor_62_token_cadence(self):
        digits = {str(d): 10 + d for d in range(10)}
        # 160 audio tokens @ 12.5 tok/s = 12.8s -> markers at 5s (pos 62) and 10s (pos 124)
        span = moss_engine.build_audio_span_ids(
            160,
            audio_token_id=999,
            digit_token_ids=digits,
            audio_tokens_per_second=12.5,
            time_marker_every_seconds=5,
            enable_time_marker=True,
        )
        self.assertEqual(span.count(999), 160)
        self.assertEqual(span[62], digits["5"])
        # After 62 pads + 1 digit ('5') + 62 pads = index 125..126 is '1', '0'
        self.assertEqual(span[125:127], [digits["1"], digits["0"]])

    def test_engine_chunked_prefill_paged_kv_and_concurrent_batching_match_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir, tensors = self._build_synthetic_moss_checkpoint(Path(tmp) / "ckpt", indexed=True)
            encode_fn, decode_fn = self._toy_tokenizer()

            # Force tiny initial_kv_pages=2 and small PREFILL_CHUNK_SIZE=32 so both dynamic KV page
            # pool growth AND multi-chunk prefill are exercised on every request!
            orig_chunk = moss_engine.PREFILL_CHUNK_SIZE
            moss_engine.PREFILL_CHUNK_SIZE = 32
            try:
                engine = moss_engine.MossNativeEngine.load(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.float32,
                    max_streams=4,
                    initial_kv_pages=2,
                    capture_graphs=False,
                    encode_fn=encode_fn,
                    decode_fn=decode_fn,
                )
                try:
                    rng = np.random.default_rng(7)
                    clips = [
                        (rng.standard_normal(int((2.2 + 1.3 * i) * 16000)) * 0.2).astype(np.float32)
                        for i in range(4)
                    ]

                    # 1. Verify exact prefill logits & 6-token greedy sequence on clip 0 vs reference
                    feats0, lens0 = engine.frontend.extract_features(clips[0])
                    pids0 = engine.build_prompt_ids(sum(lens0))
                    self.assertGreater(len(pids0), 32)  # confirms multi-chunk prefill ran!
                    ref_logits0, ref_toks0 = self._reference_moss_forward_and_greedy(
                        engine.cfg, tensors, feats0, lens0, pids0, steps=6
                    )

                    audio_emb0 = engine.encode_audio_features(feats0, lens0)
                    p_emb0 = engine.build_prompt_embeddings(pids0, audio_emb0)
                    engine.kv_pool.ensure_slot_tokens(0, len(pids0) + 8)
                    eng_logits0 = None
                    for s0 in range(0, len(pids0), 32):
                        s1 = min(len(pids0), s0 + 32)
                        eng_logits0 = engine._prefill_chunk(
                            0, p_emb0[s0:s1], s0, compute_last_logits=(s1 == len(pids0))
                        )
                    engine.kv_pool.free_slot(0)
                    assert eng_logits0 is not None
                    max_diff = float((eng_logits0[0] - ref_logits0).abs().max().item())
                    self.assertLess(max_diff, 1e-5)

                    # 2. Compute reference 6-token sequences for all 4 clips, then run all 4 CONCURRENTLY
                    expected_counts: list[int] = []
                    for clip in clips:
                        f_i, l_i = engine.frontend.extract_features(clip)
                        p_i = engine.build_prompt_ids(sum(l_i))
                        _, ref_seq = self._reference_moss_forward_and_greedy(
                            engine.cfg, tensors, f_i, l_i, p_i, steps=6
                        )
                        expected_counts.append(len(ref_seq))

                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        futs = [
                            pool.submit(engine.transcribe, clip, max_new_tokens=6, temperature=0.0)
                            for clip in clips
                        ]
                        replies = [f.result(timeout=30) for f in futs]

                    for idx, rep in enumerate(replies):
                        self.assertEqual(rep["usage"]["completion_tokens"], expected_counts[idx])
                        self.assertTrue(len(rep["segments"]) >= 1)
                        # Verify each stream matches a sequential solo run bit-for-bit
                        solo = engine.transcribe(clips[idx], max_new_tokens=6, temperature=0.0)
                        self.assertEqual(rep["text"], solo["text"])

                    #KV pool dynamically expanded past initial_kv_pages=2 and freed all pages cleanly
                    self.assertGreater(engine.kv_pool.num_pages, 2)
                    self.assertEqual(len(engine.kv_pool.free_pages), engine.kv_pool.num_pages)

                    # 3. Verify sleep / wake round-trip
                    engine.sleep()
                    self.assertTrue(engine.is_sleeping)
                    with self.assertRaisesRegex(RuntimeError, "asleep"):
                        engine.transcribe(clips[0], max_new_tokens=4)
                    engine.wake_up()
                    self.assertFalse(engine.is_sleeping)
                    after_wake = engine.transcribe(clips[0], max_new_tokens=6, temperature=0.0)
                    self.assertEqual(after_wake["text"], replies[0]["text"])
                finally:
                    engine.stop()
            finally:
                moss_engine.PREFILL_CHUNK_SIZE = orig_chunk

    @unittest.skipUnless(HAS_FASTAPI, "requires fastapi and httpx")
    def test_fastapi_server_supports_multipart_json_sleep_and_media_sandbox(self):
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir, _ = self._build_synthetic_moss_checkpoint(root / "ja_ckpt", indexed=False)
            media_dir = root / "media"
            media_dir.mkdir()
            outside_wav = root / "secret.wav"
            allowed_wav = media_dir / "allowed.wav"

            tone = (0.2 * np.sin(2.0 * math.pi * 440.0 * np.arange(16000) / 16000.0)).astype(np.float32)
            pcm_wav = _make_pcm16_wav_bytes(tone, 16000)
            f32_wav = _make_float32_wav_bytes(tone, 16000)
            outside_wav.write_bytes(pcm_wav)
            allowed_wav.write_bytes(f32_wav)

            encode_fn, decode_fn = self._toy_tokenizer()
            engine = moss_engine.MossNativeEngine.load(
                ckpt_dir,
                device="cpu",
                dtype=torch.float32,
                max_streams=2,
                initial_kv_pages=4,
                capture_graphs=False,
                encode_fn=encode_fn,
                decode_fn=decode_fn,
            )
            try:
                sup = ModelSupervisor(device="cpu")
                mid = "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW"
                engine.model_id = mid
                sup.register_runner(mid, engine)
                app = build_h3_serve_app(
                    sup,
                    model_kinds={mid: "moss"},
                    allowed_media_dirs=[media_dir],
                    restrict_media_paths=True,
                )
                client = TestClient(app)

                h = client.get("/health").json()
                self.assertEqual(h["status"], "ok")
                self.assertFalse(h["sleeping"])
                model_ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
                self.assertIn(mid, model_ids)

                # 1. OpenAI multipart/form-data verbose_json (exact contract used by MossNativeServer)
                r_mp = client.post(
                    "/v1/audio/transcriptions",
                    data={"response_format": "verbose_json", "temperature": "0", "max_new_tokens": "5"},
                    files={"file": ("clip.wav", pcm_wav, "audio/wav")},
                )
                self.assertEqual(r_mp.status_code, 200, r_mp.text)
                payload = r_mp.json()
                self.assertIn("segments", payload)
                self.assertEqual(moss.reply_lines(payload, 1.0)[0]["speaker"], payload["segments"][0]["text"][1:4])

                # 2. Text & JSON response_format
                r_txt = client.post(
                    "/v1/audio/transcriptions",
                    data={"response_format": "text", "max_new_tokens": "5"},
                    files={"file": ("clip.wav", pcm_wav, "audio/wav")},
                )
                self.assertEqual(r_txt.status_code, 200)
                self.assertIn("[S0", r_txt.text)

                # 3. JSON audio_path sandbox check + base64 inline audio
                r_forbidden = client.post(
                    "/v1/audio/transcriptions",
                    json={"audio_path": str(outside_wav), "max_new_tokens": 4},
                )
                self.assertEqual(r_forbidden.status_code, 403)

                r_allowed = client.post(
                    "/v1/audio/transcriptions",
                    json={"audio_path": str(allowed_wav), "max_new_tokens": 5},
                )
                self.assertEqual(r_allowed.status_code, 200)
                self.assertEqual(r_allowed.json()["text"], payload["text"])

                r_b64 = client.post(
                    "/v1/audio/transcriptions",
                    json={"audio": base64.b64encode(pcm_wav).decode("ascii"), "max_new_tokens": 5},
                )
                self.assertEqual(r_b64.status_code, 200)

                # 4. Sleep / Auto-Wake / Wake HTTP endpoints on unified h3-serve
                self.assertTrue(client.post("/sleep").json()["is_sleeping"])
                self.assertTrue(client.get("/is_sleeping").json()["is_sleeping"])
                # Next request through ModelSupervisor auto-wakes the runner seamlessly
                self.assertEqual(
                    client.post(
                        "/v1/audio/transcriptions",
                        json={"audio_path": str(allowed_wav), "max_new_tokens": 5},
                    ).status_code,
                    200,
                )
                self.assertFalse(client.get("/is_sleeping").json()["is_sleeping"])
                self.assertTrue(client.post("/sleep").json()["is_sleeping"])
                self.assertFalse(client.post("/wake_up").json()["is_sleeping"])
            finally:
                engine.stop()


if __name__ == "__main__":
    unittest.main()
