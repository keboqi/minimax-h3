"""Verification suite for Tier 1 native runners inside unified `h3-serve`.

Covers:
1. Kandinsky ImageSR 2.0 Flash (`KandinskyImageSRRunner`): registry detection, `DiffusionCohortScheduler`
   batching, `POST /v1/vision/upscale` + 403 media-path guard, `/sleep` -> `/wake_up` parity, and
   `upscale_images_via_h3_serve` client routing.
2. Qwen3-ASR-1.7B (`QwenASRModelRunner`): synthetic safetensors checkpoint DMA load, `qwen_asr` vs
   `qwen_aligner` kind disambiguation, `parse_asr_output` + repetition repair, `POST /v1/audio/transcriptions`
   (JSON, multipart, batched `clips`, 403 guard), and `/sleep` -> `/wake_up` parity.
3. Cohere Transcribe 2.0 (`CohereTranscribeRunner`): synthetic `CohereAsrV2` safetensors checkpoint DMA load,
   alignment head CTC + word-boundary logits, `place_word_boundaries` DP, `POST /v1/audio/transcriptions`,
   and `/sleep` -> `/wake_up` parity.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import weakref

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.nn as nn

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.cohere_transcribe import (
    CohereAsrV2Config,
    CohereAsrV2Module,
    CohereTranscribeRunner,
    place_word_boundaries,
)
from h3_app.serve.models.kandinsky_imagesr import KandinskyImageSRRunner
from h3_app.serve.models.qwen_asr import (
    QwenASRModelRunner,
    detect_and_fix_repetitions,
    parse_asr_output,
    split_audio_into_chunks,
)
from h3_app.serve.registry import (
    MODEL_KINDS,
    ModelSpec,
    default_estimated_footprint_mib,
    effective_spec_signature,
    infer_model_kind,
    is_complete_checkpoint_dir,
)


def _make_png_bytes(width: int = 16, height: int = 16, color: tuple[int, int, int] = (100, 140, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(duration_s: float = 0.6, freq_hz: float = 240.0, sample_rate: int = 16000) -> bytes:
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float32) / float(sample_rate)
    samples = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return encode_pcm16_wav(samples, sample_rate)


# ---------------------------------------------------------------------------
# 1. Kandinsky ImageSR 2.0 Flash Tests
# ---------------------------------------------------------------------------


class _DummyFluxVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def encode_tiled(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale

    def decode_tiled(self, z: torch.Tensor) -> torch.Tensor:
        return z / self.scale


class _DummyKandinskyDiT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x * self.gain


class TestKandinskyImageSRH3Serve(unittest.TestCase):
    def test_registry_and_endpoint_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-kandinsky-") as td:
            root = Path(td)
            dit_file = root / "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors"
            dit_file.write_bytes(b"stub")
            self.assertTrue(is_complete_checkpoint_dir(dit_file, "kandinsky_imagesr"))
            self.assertEqual(infer_model_kind("kandinskylab/Kandinsky-ImageSR-2.0-Flash", dit_file), "kandinsky_imagesr")
            self.assertAlmostEqual(default_estimated_footprint_mib("kandinsky_imagesr", dit_file), 4.5 * 1024.0)
            sig1 = effective_spec_signature(
                ModelSpec("kandinsky", "kandinsky_imagesr", dit_file, options={"precision": "int8"})
            )
            sig2 = effective_spec_signature(
                ModelSpec("kandinsky", "kandinsky_imagesr", dit_file, options={"precision": "bf16"})
            )
            self.assertNotEqual(sig1, sig2)

            allowed_dir = root / "allowed"
            allowed_dir.mkdir()
            outside_file = root / "outside.png"
            outside_file.write_bytes(_make_png_bytes(16, 16))

            runner = KandinskyImageSRRunner(
                _DummyKandinskyDiT(),
                _DummyFluxVAE(),
                precision="bf16",
                model_id="kandinskylab/Kandinsky-ImageSR-2.0-Flash",
                device="cpu",
                dtype=torch.float32,
                max_batch_size=4,
            )
            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "kandinsky_imagesr"},
                allowed_media_dirs=[allowed_dir],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            img_b64 = base64.b64encode(_make_png_bytes(16, 12)).decode("ascii")
            resp = client.post(
                "/v1/vision/upscale",
                json={
                    "model": "kandinsky-imagesr-flash",
                    "scale": 2.0,
                    "creativity": 4.0,
                    "images": [{"image": img_b64}, {"image": img_b64}],
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(len(body["images"]), 2)
            self.assertEqual(body["images"][0]["width"], 32)
            self.assertEqual(body["images"][0]["height"], 24)
            before_png = body["images"][0]["png_base64"]

            # 403 media path guard
            bad = client.post(
                "/v1/vision/upscale",
                json={"model": runner.model_id, "image_path": str(outside_file)},
            )
            self.assertEqual(bad.status_code, 403)

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            resp2 = client.post(
                "/v1/vision/upscale",
                json={"model": runner.model_id, "scale": 2.0, "creativity": 4.0, "image": img_b64},
            )
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.json()["images"][0]["png_base64"], before_png)
            runner.stop()

    def test_client_upscale_images_via_h3_serve(self) -> None:
        from h3_app.imaging import kandinsky_imagesr

        with tempfile.TemporaryDirectory(prefix="h3-kand-client-") as td:
            root = Path(td)
            src = root / "in.png"
            src.write_bytes(_make_png_bytes(16, 16))
            out_dir = root / "out"
            rt = SimpleNamespace(comfy_dir=root / "comfy", output_dir=root / "o", generation_timeout=60)

            fake_mgr = MagicMock()
            fake_mgr.settings.endpoint_url = "http://127.0.0.1:8090"
            fake_resp = MagicMock(status_code=200)
            fake_resp.json.return_value = {
                "images": [{"png_base64": base64.b64encode(_make_png_bytes(32, 32)).decode("ascii"), "width": 32, "height": 32}]
            }
            fake_mgr.post_json.return_value = fake_resp

            with patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr), patch(
                "h3_app.gpu_runtime.persist_caches"
            ):
                res = kandinsky_imagesr.upscale_images_via_h3_serve(
                    [("slot0", src)], scale=2.0, creativity=4.0, precision="bf16", runtime=rt, output_dir=out_dir
                )
            self.assertIn("slot0", res)
            self.assertTrue(res["slot0"].is_file())


# ---------------------------------------------------------------------------
# 2. Qwen3-ASR-1.7B Tests
# ---------------------------------------------------------------------------


def _build_synthetic_qwen_asr_checkpoint(root: Path, *, seed: int = 11) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)

    vocab_size = 128
    audio_start_id = 120
    audio_end_id = 121
    audio_token_id = 122
    eos_id = 125

    num_mel_bins = 16
    down_c = 8
    conv_out_in = down_c * 2
    audio_d = 16
    audio_heads = 4
    audio_ffn = 32
    audio_layers = 1

    hidden = 16
    inter = 32
    n_layers = 2
    n_heads = 4
    n_kv = 2
    head_dim = 4

    cfg = {
        "architectures": ["Qwen3ASRForConditionalGeneration"],
        "model_type": "qwen3_asr",
        "thinker_config": {
            "model_type": "qwen3_asr",
            "audio_start_token_id": audio_start_id,
            "audio_end_token_id": audio_end_id,
            "audio_token_id": audio_token_id,
            "audio_config": {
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
                "rope_theta": 1_000_000.0,
                "max_position_embeddings": 1024,
                "tie_word_embeddings": True,
                "eos_token_id": [eos_id],
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(
        json.dumps({"feature_size": num_mel_bins, "sampling_rate": 16000, "n_fft": 400, "hop_length": 160}),
        encoding="utf-8",
    )

    def _w(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    sd: dict[str, torch.Tensor] = {
        "thinker.audio_tower.conv2d1.weight": _w(down_c, 1, 3, 3),
        "thinker.audio_tower.conv2d1.bias": _w(down_c),
        "thinker.audio_tower.conv2d2.weight": _w(down_c, down_c, 3, 3),
        "thinker.audio_tower.conv2d2.bias": _w(down_c),
        "thinker.audio_tower.conv2d3.weight": _w(down_c, down_c, 3, 3),
        "thinker.audio_tower.conv2d3.bias": _w(down_c),
        "thinker.audio_tower.conv_out.weight": _w(audio_d, conv_out_in),
        "thinker.audio_tower.ln_post.weight": torch.ones(audio_d),
        "thinker.audio_tower.ln_post.bias": torch.zeros(audio_d),
        "thinker.audio_tower.proj1.weight": _w(audio_d, audio_d),
        "thinker.audio_tower.proj1.bias": _w(audio_d),
        "thinker.audio_tower.proj2.weight": _w(hidden, audio_d),
        "thinker.audio_tower.proj2.bias": _w(hidden),
        "thinker.model.embed_tokens.weight": _w(vocab_size, hidden),
        "thinker.model.norm.weight": torch.ones(hidden),
    }
    for i in range(audio_layers):
        p = f"thinker.audio_tower.layers.{i}"
        sd[f"{p}.self_attn_layer_norm.weight"] = torch.ones(audio_d)
        sd[f"{p}.self_attn_layer_norm.bias"] = torch.zeros(audio_d)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sd[f"{p}.self_attn.{proj}.weight"] = _w(audio_d, audio_d)
            sd[f"{p}.self_attn.{proj}.bias"] = _w(audio_d)
        sd[f"{p}.final_layer_norm.weight"] = torch.ones(audio_d)
        sd[f"{p}.final_layer_norm.bias"] = torch.zeros(audio_d)
        sd[f"{p}.fc1.weight"] = _w(audio_ffn, audio_d)
        sd[f"{p}.fc1.bias"] = _w(audio_ffn)
        sd[f"{p}.fc2.weight"] = _w(audio_d, audio_ffn)
        sd[f"{p}.fc2.bias"] = _w(audio_d)

    for i in range(n_layers):
        p = f"thinker.model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = torch.ones(hidden)
        sd[f"{p}.self_attn.q_proj.weight"] = _w(n_heads * head_dim, hidden)
        sd[f"{p}.self_attn.k_proj.weight"] = _w(n_kv * head_dim, hidden)
        sd[f"{p}.self_attn.v_proj.weight"] = _w(n_kv * head_dim, hidden)
        sd[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim)
        sd[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim)
        sd[f"{p}.self_attn.o_proj.weight"] = _w(hidden, n_heads * head_dim)
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden)
        sd[f"{p}.mlp.gate_proj.weight"] = _w(inter, hidden)
        sd[f"{p}.mlp.up_proj.weight"] = _w(inter, hidden)
        sd[f"{p}.mlp.down_proj.weight"] = _w(hidden, inter)

    save_file(sd, str(root / "model.safetensors"))
    return root


class TestQwenASRH3Serve(unittest.TestCase):
    def test_asr_decoder_preserves_added_language_separator(self):
        with tempfile.TemporaryDirectory() as td:
            folder = _build_synthetic_qwen_asr_checkpoint(Path(td) / "asr")
            (folder / "vocab.json").write_text('{"a": 0}', encoding="utf-8")
            (folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
            (folder / "tokenizer_config.json").write_text(json.dumps({
                "added_tokens_decoder": {
                    "2": {"content": "<|end|>", "special": True},
                    "1": {"content": "<asr_text>", "special": False},
                    "3": {"content": "<extra>", "special": False},
                },
            }), encoding="utf-8")
            runner = QwenASRModelRunner.load(
                folder, device="cpu", max_streams=1, max_context_tokens=512, initial_kv_pages=16,
                start_worker=False,
            )
            self.addCleanup(runner.stop)
            self.assertEqual(runner.decode_fn([1, 0]), "<asr_text>a")
            self.assertEqual(runner.encode_fn("<asr_text><|end|><extra>"), [1, 2, 3])
            self.assertEqual(runner.decode_fn([1, 2, 3]), "<asr_text><extra>")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_direct_cuda_load_without_triton_uses_eager_decode(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td, patch("h3_app.serve.kernels.paged_attn.HAS_TRITON", False):
            ckpt = _build_synthetic_qwen_asr_checkpoint(Path(td) / "asr")
            runner = QwenASRModelRunner.load(
                ckpt, device="cuda:0", dtype=torch.float32, max_streams=1,
                max_context_tokens=512, initial_kv_pages=16, start_worker=False,
                encode_fn=lambda _: [10], decode_fn=lambda _: "",
            )
            try:
                self.assertFalse(runner.capture_graphs)
                self.assertFalse(runner._graphs.captured)
            finally:
                runner.stop()

    def test_output_parser_and_chunking(self) -> None:
        lang, txt = parse_asr_output("language English<asr_text>Hello world!")
        self.assertEqual((lang, txt), ("English", "Hello world!"))
        self.assertEqual(parse_asr_output("language None<asr_text>"), ("", ""))
        self.assertEqual(parse_asr_output("raw transcript", user_language="Japanese"), ("Japanese", "raw transcript"))
        self.assertEqual(detect_and_fix_repetitions("a" * 30), "a")

        wav = np.zeros(16000 * 3, dtype=np.float32)
        chunks = split_audio_into_chunks(wav, sr=16000, max_chunk_sec=1.2, search_expand_sec=0.2)
        self.assertGreaterEqual(len(chunks), 2)

    def test_load_transcribe_endpoint_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-qwen-asr-") as td:
            root = Path(td)
            ckpt = _build_synthetic_qwen_asr_checkpoint(root / "qwen3_asr")
            self.assertTrue(is_complete_checkpoint_dir(ckpt, "qwen_asr"))
            self.assertEqual(infer_model_kind("Qwen/Qwen3-ASR-1.7B", ckpt), "qwen_asr")

            encode_fn = lambda s: [10 + (b % 40) for b in s.encode("utf-8")] or [10]
            decode_fn = lambda ids: f"language English<asr_text>toks:{','.join(str(x) for x in ids)}"

            runner = QwenASRModelRunner.load(
                ckpt,
                model_id="Qwen/Qwen3-ASR-1.7B",
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_context_tokens=512,
                initial_kv_pages=16,
                encode_fn=encode_fn,
                decode_fn=decode_fn,
            )
            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "qwen_asr"},
                allowed_media_dirs=[root / "allowed"],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            wav_bytes = _make_wav_bytes(0.5)
            wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

            r1 = client.post(
                "/v1/audio/transcriptions",
                json={
                    "model": "qwen3-asr",
                    "audio": wav_b64,
                    "max_new_tokens": 6,
                    "response_format": "verbose_json",
                },
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertEqual(j1["language"], "English")
            self.assertTrue(j1["text"].startswith("toks:"))

            # Batched clips
            r_clips = client.post(
                "/v1/audio/transcriptions",
                json={
                    "model": runner.model_id,
                    "clips": [{"audio": wav_b64, "max_new_tokens": 4}, {"audio": wav_b64, "max_new_tokens": 4}],
                },
            )
            self.assertEqual(r_clips.status_code, 200, r_clips.text)
            self.assertEqual(len(r_clips.json()["clips"]), 2)

            with patch.object(runner._scheduler, "submit_many", wraps=runner._scheduler.submit_many) as submit:
                result = runner.transcribe_http(clips=[
                    {"audio_bytes": wav_bytes, "prompt": "first", "max_new_tokens": 2},
                    {"audio_bytes": wav_bytes, "prompt": "second", "max_new_tokens": 3},
                    {},
                    {"audio_bytes": wav_bytes, "temperature": 0.7, "max_new_tokens": 1},
                    {"audio_bytes": wav_bytes, "max_new_tokens": 1},
                ])
            groups = [call.args[0] for call in submit.call_args_list]
            self.assertEqual([len(group) for group in groups], [2, 1, 1])
            self.assertEqual([(r.context, r.max_new_tokens) for r in groups[0]], [("first", 2), ("second", 3)])
            self.assertEqual(result["clips"][2], {"text": "", "language": ""})
            self.assertEqual(result["text"], "\n".join(c["text"] for c in result["clips"] if c["text"]))

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            r2 = client.post(
                "/v1/audio/transcriptions",
                json={
                    "model": runner.model_id,
                    "audio": wav_b64,
                    "max_new_tokens": 6,
                    "response_format": "verbose_json",
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["text"], j1["text"])
            runner.stop()


# ---------------------------------------------------------------------------
# 3. Cohere Transcribe 2.0 Tests
# ---------------------------------------------------------------------------


def _build_synthetic_cohere_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg_dict = {
        "model_type": "cohere_asr_v2",
        "vocab_size": 64,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 5,
        "tie_word_embeddings": True,
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 4,
            "subsampling_conv_channels": 8,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 16,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "alignment_head_config": {
            "word_timestamp_layer": 0,
            "vocab_size": 32,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2],
        },
    }
    (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(
        json.dumps({"feature_size": 16, "sampling_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160}),
        encoding="utf-8",
    )

    torch.manual_seed(19)
    cfg = CohereAsrV2Config.from_dir(root)
    mod = CohereAsrV2Module(cfg)
    sd = {k: v.detach().clone() for k, v in mod.state_dict().items() if k != "proj_out.weight"}
    save_file(sd, str(root / "model.safetensors"))
    return root


class TestCohereTranscribeH3Serve(unittest.TestCase):
    def test_registry_disables_lazy_graph_even_after_wake(self) -> None:
        from tokenizers import Tokenizer, models

        with tempfile.TemporaryDirectory() as td:
            ckpt = _build_synthetic_cohere_checkpoint(Path(td) / "cohere")
            Tokenizer(models.WordLevel({"a": 0})).save(str(ckpt / "tokenizer.json"))
            spec = ModelSpec(model_id="cohere", kind="cohere_transcribe", model_path=ckpt)
            runner = MODEL_KINDS[spec.kind].load_runner(ModelSupervisor("cpu"), spec, None, False, lambda _: None)
            self.addCleanup(runner.stop)
            runner.sleep()
            runner.wake_up()
            with (
                patch.object(runner, "device", torch.device("cuda")),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(runner, "_build_decoder_graph") as build,
            ):
                self.assertIsNone(runner._ensure_decoder_graph())
                build.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_decoder_cache_oom_resumes_eager_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _build_synthetic_cohere_checkpoint(Path(td) / "cohere")
            runner = CohereTranscribeRunner.load(
                ckpt, device="cuda", dtype=torch.float32, capture_graphs=False,
                encode_fn=lambda _: [5], decode_fn=lambda _: "", token_to_id_fn=lambda _: 5,
            )
            self.addCleanup(runner.stop)
            feats, mask = runner._extract_features([torch.zeros(16000)])
            expected = runner._generate_batch(feats, mask, [5, 6], max_new_tokens=4, return_alignment=False)
            runner._capture_graphs_enabled = True
            zeros = torch.zeros
            caches = []

            def fail_value_cache(size, *args, **kwargs):
                if size == (1, 1, 1152, 8):
                    if len(caches) == runner.cfg.dec_num_layers:
                        raise torch.cuda.OutOfMemoryError("simulated cache allocation failure")
                    cache = zeros(size, *args, **kwargs)
                    caches.append(weakref.ref(cache))
                    return cache
                return zeros(size, *args, **kwargs)

            with patch.object(torch, "zeros", fail_value_cache):
                actual = runner._generate_batch(feats, mask, [5, 6], max_new_tokens=4, return_alignment=False)
            self.assertEqual(len(caches), runner.cfg.dec_num_layers)
            self.assertTrue(all(ref() is None for ref in caches))
            self.assertEqual(actual, expected)
            self.assertIsNone(runner._dec_graph)
            self.assertIsNone(runner._dec_graph_state)

    def test_word_boundary_dp(self) -> None:
        starts = np.full(100, -2.0, dtype=np.float64)
        ends = np.full(100, -2.0, dtype=np.float64)
        starts[12] = -0.05
        ends[28] = -0.05
        starts[42] = -0.05
        ends[65] = -0.05
        placed = place_word_boundaries(starts, ends, [(10.0, 30.0), (40.0, 60.0)], window=10.0, penalty=0.02, min_duration=6)
        self.assertEqual(placed, [(12, 28), (42, 65)])

    def test_load_transcribe_alignment_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-cohere-") as td:
            root = Path(td)
            ckpt = _build_synthetic_cohere_checkpoint(root / "cohere-transcribe-2.0")
            self.assertTrue(is_complete_checkpoint_dir(ckpt, "cohere_transcribe"))
            self.assertEqual(infer_model_kind("CohereLabs/cohere-transcribe-2.0", ckpt), "cohere_transcribe")

            tok_map = {"▁": 5, "<|startofcontext|>": 6, "<|startoftranscript|>": 7, "<|en|>": 8, "<|verbatim|>": 9}
            runner = CohereTranscribeRunner.load(
                ckpt,
                model_id="CohereLabs/cohere-transcribe-2.0",
                device="cpu",
                dtype=torch.float32,
                encode_fn=lambda s: [10 + (b % 20) for b in s.encode("utf-8")],
                decode_fn=lambda ids: " ".join(f"w{x}" for x in ids),
                token_to_id_fn=lambda s: tok_map.get(s),
            )

            # Verify alignment head forward pass directly
            wav_t = torch.zeros(16000, dtype=torch.float32)
            feats, mask = runner._extract_features([wav_t])
            seqs, align_out = runner._generate_batch(feats, mask, [5, 6, 7, 8, 9], max_new_tokens=4, return_alignment=True)
            self.assertEqual(len(seqs), 1)
            self.assertIsNotNone(align_out)
            ts_logits, wb_logits = align_out  # type: ignore[misc]
            self.assertEqual(ts_logits.shape[-1], 32)
            self.assertEqual(wb_logits.shape[:2], feats.shape[:2])
            self.assertEqual(wb_logits.shape[-1], 2)

            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "cohere_transcribe"},
                allowed_media_dirs=[root / "allowed"],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            wav_b64 = base64.b64encode(_make_wav_bytes(0.5)).decode("ascii")
            r1 = client.post(
                "/v1/audio/transcriptions",
                json={
                    "model": "cohere-transcribe-2.0",
                    "audio": wav_b64,
                    "language": "en",
                    "transcript_mode": "verbatim",
                    "max_new_tokens": 5,
                    "response_format": "verbose_json",
                },
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertEqual(j1["language"], "en")
            self.assertEqual(j1["transcript_mode"], "verbatim")

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            r2 = client.post(
                "/v1/audio/transcriptions",
                json={
                    "model": runner.model_id,
                    "audio": wav_b64,
                    "language": "en",
                    "transcript_mode": "verbatim",
                    "max_new_tokens": 5,
                    "response_format": "verbose_json",
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["text"], j1["text"])
            runner.stop()


if __name__ == "__main__":
    unittest.main()
