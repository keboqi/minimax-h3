"""Tests for Qwen3-TTS VoiceDesign & Stable Audio 3 Medium weight layout and unified `h3-serve` routing."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from h3_app import audio_tools, audio_tools_worker as worker_module
from h3_app.errors import H3Error


class AudioToolsLayoutTests(unittest.TestCase):
    def test_voice_design_snapshot_detection_and_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(worker_module.weights_ready("voice_design", root))
            snap = (
                worker_module.voice_design_cache(root)
                / "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign"
                / "snapshots"
                / "abc123"
            )
            (snap / "speech_tokenizer").mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"0")
            (snap / "speech_tokenizer" / "config.json").write_text("{}", encoding="utf-8")
            (snap / "speech_tokenizer" / "model.safetensors").write_bytes(b"0")
            self.assertEqual(
                worker_module.resolve_voice_design_snapshot(worker_module.voice_design_cache(root)),
                snap.resolve(),
            )
            self.assertTrue(worker_module.weights_ready("voice_design", root))

    def test_stable_audio_readiness_and_config_patching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(worker_module.weights_ready("stable_audio", root))
            sa_dir = worker_module.stable_audio_dir(root)
            for rel in worker_module.STABLE_AUDIO_FILES:
                target = sa_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}", encoding="utf-8")
            self.assertTrue(worker_module.weights_ready("stable_audio", root))

            raw_cfg = {
                "conditioning": {
                    "configs": [
                        {"config": {"model_name": worker_module.T5GEMMA_ID, "repo_id": worker_module.STABLE_AUDIO_ID}},
                    ]
                },
                "pretransform_ckpt_path": "missing_pretransform.ckpt",
            }
            patched = worker_module.patch_stable_audio_config(json.loads(json.dumps(raw_cfg)), sa_dir)
            cond = patched["conditioning"]["configs"][0]["config"]
            self.assertEqual(cond["model_path"], str(sa_dir / worker_module.T5GEMMA_SUBFOLDER))
            self.assertNotIn("repo_id", cond)
            self.assertNotIn("pretransform_ckpt_path", patched)


class AudioToolsUnifiedServeRoutingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        models = self.root / "ComfyUI" / "models"
        snap = (
            worker_module.voice_design_cache(models)
            / "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign"
            / "snapshots"
            / "sha1"
        )
        (snap / "speech_tokenizer").mkdir(parents=True)
        for rel in ("config.json", "model.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"):
            (snap / rel).write_bytes(b"{}")
        (worker_module.voice_design_cache(models) / worker_module.VOICE_DESIGN_MARKER).write_text(
            worker_module.VOICE_DESIGN_ID, encoding="utf-8"
        )
        sa_dir = worker_module.stable_audio_dir(models)
        for rel in worker_module.STABLE_AUDIO_FILES:
            p = sa_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"{}")
        self.runtime = SimpleNamespace(
            script_dir=self.root,
            comfy_dir=self.root / "ComfyUI",
            output_dir=self.root / "ComfyUI" / "output",
            generation_timeout=60.0,
        )
        audio_tools.stop()

    def tearDown(self):
        audio_tools.stop()
        self._tmp.cleanup()

    def test_voice_design_and_stable_audio_route_to_shared_h3_serve_and_sleep_on_evict(self):
        fake_mgr = MagicMock()

        def fake_post_json(endpoint: str, body: dict, timeout: float = 60.0):
            del timeout
            if endpoint == "/v1/audio/voices/design" and "items" not in body:
                return SimpleNamespace(status_code=200, content=b"RIFF_SINGLE_WAV", text="")
            items_out = [
                {"audio_base64": base64.b64encode(f"WAV_{idx}".encode("ascii")).decode("ascii"), "error": ""}
                for idx, _ in enumerate(body.get("items") or ())
            ]
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"items": items_out},
                text="",
            )

        fake_mgr.post_json.side_effect = fake_post_json

        out_vd = self.root / "vd_single.wav"
        out_sa1 = self.root / "sa1.wav"
        out_sa2 = self.root / "sa2.wav"

        with (
            patch("h3_app.audio_tools.supports_local_gpu", return_value=True),
            patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
        ):
            res_vd = audio_tools.run(
                "voice_design",
                {"description": "Warm narrator", "text": "Hello world.", "output": str(out_vd)},
                self.runtime,
                free_gpu=lambda: None,
            )
            self.assertEqual(res_vd, {"ok": True, "output": str(out_vd)})
            self.assertEqual(out_vd.read_bytes(), b"RIFF_SINGLE_WAV")

            res_sa = audio_tools.run(
                "stable_audio",
                {
                    "items": [
                        {"prompt": "rain on window", "duration": 3, "output": str(out_sa1)},
                        {"prompt": "distant thunder", "duration": 5, "output": str(out_sa2)},
                    ]
                },
                self.runtime,
                free_gpu=lambda: None,
            )
            self.assertTrue(res_sa["ok"])
            self.assertEqual(out_sa1.read_bytes(), b"WAV_0")
            self.assertEqual(out_sa2.read_bytes(), b"WAV_1")
            self.assertEqual(audio_tools.loaded_models(), {"voice_design", "stable_audio"})

            # Coexisting Drama 3 families keep models warm in h3-serve
            audio_tools.release_for_job("drama3")
            self.assertEqual(audio_tools.loaded_models(), {"voice_design", "stable_audio"})

            # Other GPU job families sleep both models in h3-serve
            audio_tools.release_for_job("h3")
            self.assertEqual(audio_tools.loaded_models(), set())
            slept_ids = {call.args[0] for call in fake_mgr.sleep_model.call_args_list}
            self.assertEqual(slept_ids, {worker_module.VOICE_DESIGN_ID, worker_module.STABLE_AUDIO_ID})

    def test_preload_returns_false_when_vram_stays_short(self):
        fake_mgr = MagicMock()
        with (
            patch("h3_app.audio_tools.supports_local_gpu", return_value=True),
            patch("h3_app.gpu_runtime.gpu_memory", return_value=(1024.0, 24576.0, "ComfyUI")),
            patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
        ):
            freed = []
            ok = audio_tools.preload("voice_design", self.runtime, free_gpu=lambda: freed.append(True))
            self.assertFalse(ok)
            self.assertEqual(freed, [True])
            fake_mgr.ensure_model_ready.assert_not_called()

    def test_http_error_raises_h3_error(self):
        fake_mgr = MagicMock()
        fake_mgr.post_json.return_value = SimpleNamespace(status_code=500, text="boom", content=b"")
        with (
            patch("h3_app.audio_tools.supports_local_gpu", return_value=True),
            patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
        ):
            with self.assertRaisesRegex(H3Error, "h3-serve VoiceDesign failed"):
                audio_tools.run(
                    "voice_design",
                    {"description": "Warm", "text": "Hi", "output": str(self.root / "fail.wav")},
                    self.runtime,
                    free_gpu=lambda: None,
                )


if __name__ == "__main__":
    unittest.main()
