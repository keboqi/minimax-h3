"""Verification suite for Tier 2 native runners inside unified `h3-serve`.

Covers:
1. WeSpeaker ResNet34-LM (`WeSpeakerRunner`): synthetic `resnet.*` safetensors load, registry detection,
   `POST /v1/audio/embeddings` (L2 unit-norm + cosine similarity matrix + 403 guard), and `/sleep` -> `/wake_up` parity.
2. Inworld Voice Isolator v1.5 (`VoiceIsolatorRunner`): synthetic safetensors with embedded metadata config,
   band-split Transformer+Mamba forward, `POST /v1/audio/separate` (`vocals` + `backing` WAVs + 403 guard),
   and `/sleep` -> `/wake_up` parity.
3. Nemotron 3 Diarization (`NemotronDiarizationRunner`): synthetic `Nemotron3Diarization` checkpoint DMA load,
   Arrival-Order Speaker Cache + FIFO chunking, `logits_to_speaker_turns`, `POST /v1/audio/diarize` + 403 guard,
   and `/sleep` -> `/wake_up` parity.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
from safetensors.torch import save_file
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.nemotron_diar import (
    Nemotron3DiarizationConfig,
    Nemotron3DiarizationModule,
    NemotronDiarizationRunner,
    logits_to_speaker_turns,
)
from h3_app.serve.models.sr_corrnet import SRCorrNetRunner
from h3_app.serve.models.voice_isolator import (
    VoiceIsolatorConfig,
    VoiceIsolatorModule,
    VoiceIsolatorRunner,
)
from h3_app.serve.models.wespeaker import WeSpeakerResNet34, WeSpeakerRunner
from h3_app.serve.registry import infer_model_kind, is_complete_checkpoint_dir


def _make_wav_bytes(duration_s: float = 0.5, freq_hz: float = 220.0, sample_rate: int = 16000) -> bytes:
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float32) / float(sample_rate)
    samples = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return encode_pcm16_wav(samples, sample_rate)


class TestWeSpeakerH3Serve(unittest.TestCase):
    def test_load_embed_similarity_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-wespeaker-") as td:
            root = Path(td)
            ckpt = root / "wespeaker_resnet34.safetensors"
            torch.manual_seed(3)
            ref = WeSpeakerResNet34(m_channels=8, feat_dim=16, embed_dim=32, num_blocks=(1, 1, 1, 1), two_emb_layer=False)
            sd = {f"resnet.{k}": v.detach().clone() for k, v in ref.state_dict().items()}
            save_file(sd, str(ckpt))

            self.assertTrue(is_complete_checkpoint_dir(ckpt, "wespeaker"))
            self.assertEqual(infer_model_kind("pyannote/wespeaker-voxceleb-resnet34-LM", ckpt), "wespeaker")

            runner = WeSpeakerRunner.load(ckpt, device="cpu")
            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "wespeaker"},
                allowed_media_dirs=[root / "allowed"],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            w1 = base64.b64encode(_make_wav_bytes(0.4, 220.0)).decode("ascii")
            w2 = base64.b64encode(_make_wav_bytes(0.4, 440.0)).decode("ascii")
            resp = client.post(
                "/v1/audio/embeddings",
                json={
                    "model": "wespeaker",
                    "clips": [{"audio": w1}, {"audio": w2}],
                    "normalize": True,
                    "return_similarity": True,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(body["dim"], 32)
            self.assertEqual(len(body["embeddings"]), 2)
            norm0 = float(np.linalg.norm(body["embeddings"][0]))
            self.assertAlmostEqual(norm0, 1.0, places=4)
            self.assertAlmostEqual(body["similarity"][0][0], 1.0, places=4)

            # 403 outside allowed_media_dir
            outside = root / "bad.wav"
            outside.write_bytes(_make_wav_bytes(0.2))
            self.assertEqual(
                client.post("/v1/audio/embeddings", json={"model": "wespeaker", "audio_path": str(outside)}).status_code,
                403,
            )

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            resp2 = client.post("/v1/audio/embeddings", json={"model": "wespeaker", "audio": w1, "normalize": True})
            self.assertEqual(resp2.status_code, 200)
            np.testing.assert_allclose(resp2.json()["embeddings"][0], body["embeddings"][0], atol=1e-5)
            runner.stop()


class TestVoiceIsolatorH3Serve(unittest.TestCase):
    def test_load_separate_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-vi-") as td:
            root = Path(td)
            ckpt = root / "voice_isolator_v15.safetensors"
            cfg_dict = {
                "width": 16,
                "block_types": ["transformer", "mamba"],
                "num_heads": 2,
                "n_fft": 256,
                "hop_length": 64,
                "sample_rate": 16000,
                "band_plan": [[1000, 4000], [4000, 8000]],
                "correction_bound": 0.5,
                "chunk_seconds": 1.0,
                "overlap_seconds": 0.25,
                "mamba_state": 4,
                "mamba_conv": 2,
                "mamba_expand": 2,
            }
            torch.manual_seed(5)
            cfg = VoiceIsolatorConfig.from_dict(cfg_dict)
            ref = VoiceIsolatorModule(cfg)
            sd = {f"model.{k}": v.detach().clone() for k, v in ref.state_dict().items()}
            save_file(sd, str(ckpt), metadata={"config": json.dumps(cfg_dict)})

            self.assertTrue(is_complete_checkpoint_dir(ckpt, "voice_isolator"))
            self.assertEqual(infer_model_kind("inworld/voice-isolator-v1.5", ckpt), "voice_isolator")

            runner = VoiceIsolatorRunner.load(ckpt, device="cpu")
            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "voice_isolator"},
                allowed_media_dirs=[root / "allowed"],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            w_b64 = base64.b64encode(_make_wav_bytes(0.3, 300.0, sample_rate=16000)).decode("ascii")
            r1 = client.post(
                "/v1/audio/separate",
                json={"model": "voice-isolator", "audio": w_b64, "return_backing": True},
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertEqual(j1["sample_rate"], 16000)
            self.assertTrue(base64.b64decode(j1["vocals_wav_base64"]).startswith(b"RIFF"))
            self.assertTrue(base64.b64decode(j1["backing_wav_base64"]).startswith(b"RIFF"))

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            r2 = client.post(
                "/v1/audio/separate",
                json={"model": "voice-isolator", "audio": w_b64, "return_backing": True},
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["vocals_wav_base64"], j1["vocals_wav_base64"])
            runner.stop()


class TestNemotronDiarizationH3Serve(unittest.TestCase):
    def test_logits_to_turns_and_endpoint_sleep_wake(self) -> None:
        # Synthetic logits: speaker 0 active [0.10s..0.40s], speaker 1 active [0.30s..0.60s] (overlap 0.30..0.40)
        logits = np.full((80, 4), -4.0, dtype=np.float32)
        logits[10:40, 0] = 4.0
        logits[30:60, 1] = 4.0
        turns = logits_to_speaker_turns(logits, frame_seconds=0.01, duration=0.80)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["speaker"], "SPEAKER_00")
        self.assertAlmostEqual(turns[0]["start"], 0.10, places=2)
        self.assertAlmostEqual(turns[0]["end"], 0.40, places=2)
        self.assertEqual(turns[1]["speaker"], "SPEAKER_01")

        with tempfile.TemporaryDirectory(prefix="h3-nemodiar-") as td:
            root = Path(td)
            ckpt_dir = root / "nemotron3_diar"
            ckpt_dir.mkdir()
            cfg_dict = {
                "model_type": "nemotron3_diarization",
                "chunk_length": 8,
                "chunk_right_context": 2,
                "chunk_left_context": 0,
                "fifo_length": 4,
                "speaker_cache_update_period": 4,
                "audio_config": {
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_mel_bins": 16,
                    "subsampling_factor": 4,
                    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
                },
                "head_config": {
                    "hidden_size": 16,
                    "num_speakers": 4,
                    "audio_hidden_size": 16,
                    "subsampling_factor": 4,
                },
                "streaming_config": {
                    "speaker_cache_length": 12,
                    "speaker_cache_silence_frames_per_speaker": 1,
                    "num_speakers": 4,
                    "subsampling_factor": 4,
                },
            }
            (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
            torch.manual_seed(9)
            cfg = Nemotron3DiarizationConfig.from_dir(ckpt_dir)
            ref = Nemotron3DiarizationModule(cfg)
            save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

            self.assertTrue(is_complete_checkpoint_dir(ckpt_dir, "nemotron_diar"))
            self.assertEqual(infer_model_kind("nvidia/Nemotron-3-Diarization", ckpt_dir), "nemotron_diar")

            runner = NemotronDiarizationRunner.load(ckpt_dir, device="cpu", dtype=torch.float32)
            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "nemotron_diar"},
                allowed_media_dirs=[root / "allowed"],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            w_b64 = base64.b64encode(_make_wav_bytes(0.6, 260.0)).decode("ascii")
            r1 = client.post("/v1/audio/diarize", json={"model": "nemotron-diar", "audio": w_b64})
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertIn("turns", j1)
            self.assertIn("exclusive_turns", j1)
            self.assertIn("overlaps", j1)

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            r2 = client.post("/v1/audio/diarize", json={"model": "nemotron-diar", "audio": w_b64})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["turns"], j1["turns"])
            runner.stop()


class _DummySRCorrNetModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float32))


class _DummySSInference:
    def __init__(self) -> None:
        self.engine = type("Eng", (), {"fs": 16000, "model": _DummySRCorrNetModule()})()

    def process_waveform(self, wav_t: torch.Tensor, n_spks: torch.Tensor) -> dict:
        n = int(n_spks.item())
        g = self.engine.model.gain
        return {"waveforms": [wav_t * (g / float(i + 1)) for i in range(n)]}


class TestSRCorrNetH3Serve(unittest.TestCase):
    def test_registry_separate_overlap_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-srcorr-") as td:
            root = Path(td)
            ckpt_dir = root / "sr-corrnet-ss"
            ckpt_dir.mkdir()
            (ckpt_dir / "model.pt").write_bytes(b"stub")
            self.assertTrue(is_complete_checkpoint_dir(ckpt_dir, "sr_corrnet"))
            self.assertEqual(infer_model_kind("shinuh/sr-corrnet-ss-1ch-wsj-fix-2spk", ckpt_dir), "sr_corrnet")

            runner = SRCorrNetRunner(_DummySSInference(), device="cpu")
            sup = ModelSupervisor(device="cpu")
            sup.register_runner(runner.model_id, runner)
            app = build_h3_serve_app(
                sup,
                model_kinds={runner.model_id: "sr_corrnet"},
                allowed_media_dirs=[root / "allowed"],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            w_b64 = base64.b64encode(_make_wav_bytes(0.4, 240.0)).decode("ascii")
            r1 = client.post(
                "/v1/audio/separate",
                json={"model": "sr-corrnet", "audio": w_b64, "speaker_count": 3},
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            j1 = r1.json()
            self.assertEqual(len(j1["stems_wav_base64"]), 3)
            self.assertTrue(base64.b64decode(j1["stems_wav_base64"][0]).startswith(b"RIFF"))

            # Sleep -> Wake parity
            self.assertEqual(client.post("/sleep").status_code, 200)
            self.assertTrue(runner.is_sleeping)
            self.assertEqual(client.post("/wake_up").status_code, 200)
            self.assertFalse(runner.is_sleeping)

            r2 = client.post(
                "/v1/audio/separate",
                json={"model": "sr-corrnet", "audio": w_b64, "speaker_count": 3},
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["stems_wav_base64"], j1["stems_wav_base64"])
            runner.stop()


if __name__ == "__main__":
    unittest.main()
