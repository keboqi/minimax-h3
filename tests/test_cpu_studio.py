"""Full Prism Studio UI runs on CPU with H3_CPU_ONLY=1 and fails fast on GPU actions."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h3_gpu
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error


ROOT = Path(__file__).resolve().parents[1]

_SUBPROCESS_BOOT_SCRIPT = """
import json
import os
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

class Blocked:
    NAMES = {
        "scipy", "torch", "torchaudio", "torchvision", "transformers", "diffusers",
        "accelerate", "peft", "safetensors", "soundfile", "librosa", "qwen_asr",
        "audio_separator", "tensorrt", "sageattention", "kornia", "ultralytics",
        "pedalboard", "decord", "einops", "timm", "imageio",
    }
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in self.NAMES:
            raise ModuleNotFoundError(f"Blocked GPU package: {name}", name=name)

sys.meta_path.insert(0, Blocked())

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

with TemporaryDirectory() as directory:
    root = Path(directory)
    os.environ["COMFY_DIR"] = str(root / "ComfyUI")
    os.environ["GRADIO_OUTPUT_DIR"] = str(root / "output")
    os.environ["H3_WORKSPACE_DIR"] = str(root / "h3-workspace")
    os.environ["MODELS_CONFIG"] = str(root / "h3_models.json")
    os.environ["COMFY_URL"] = "http://127.0.0.1:1"
    os.environ["H3_CPU_ONLY"] = "1"

    from h3_gpu import CPU_ONLY_MESSAGE
    from h3_app.dubbing import pipeline, session as sessions
    from h3_app.workspace_store import WorkspaceStore
    from h3_ui import application as app
    from h3_ui.media_console import media_runtime
    import h3_workshop

    class FakeVolume:
        def commit(self):
            pass

    manager = h3_workshop.ModelManager(root, FakeVolume())
    runtime = media_runtime(root, Path.cwd())
    for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    store = WorkspaceStore(root / "h3-workspace")
    demo = h3_workshop.build_ui(manager, (runtime, store))
    try:
        assert not any(getattr(block, "label", None) in {"Models", "Jobs"} for block in demo.blocks.values())
        server = h3_workshop._server(demo, runtime, host="127.0.0.1", port=7860)
        client = TestClient(server.config.app)

        for route in (
            "/", "/h3/", "/image/", "/song/", "/ltx/",
            "/media/", "/remake/", "/soundstage/", "/storyboard/", "/dubbing/", "/system/",
        ):
            response = client.get(route)
            assert response.status_code == 200, (route, response.status_code)

        boots = {}
        for route in (
            "/h3/api/boot", "/image/api/boot", "/song/api/boot", "/ltx/api/boot",
            "/media/api/boot", "/remake/api/boot", "/soundstage/api/boot",
            "/storyboard/api/boot", "/dubbing/api/boot", "/system/api/boot",
        ):
            response = client.get(route)
            assert response.status_code == 200, (route, response.status_code, response.text)
            boots[route] = response.json()

        assert boots["/system/api/boot"]["models"]["managed"] is True
        assert "jobs" in boots["/system/api/boot"]

        assert boots["/storyboard/api/boot"]["gpu"] is False
        assert boots["/remake/api/boot"]["gpu"] is True
        assert boots["/soundstage/api/boot"]["gpu"] is False
        assert boots["/dubbing/api/boot"]["gpu"] is False
        assert {item["label"] for item in boots["/dubbing/api/boot"]["pipelines"]} == {
            "Gemini (cloud)", "Gemini Transcribe 1", "MAI Transcribe 2.5", "Gemini by hand",
        }
        assert "Remake · Picture 1" in boots["/media/api/boot"]["set_as"]

        api = "/dubbing/api"
        source = client.post(f"{api}/upload", files={"file": ("speech.wav", b"test audio")}).json()["source"]
        reply = json.dumps({"segments": [
            {"start": 0.2, "end": 1, "source_text": "Hello.", "translated_text": "Bonjour."},
        ]})
        with (
            patch.object(pipeline, "_to_pcm", side_effect=lambda source, target, **_: Path(shutil.copy(source, target))),
            patch.object(pipeline, "probe_audio_seconds", return_value=2.0),
            patch.object(pipeline.tools, "run", side_effect=AssertionError("Analysis called a GPU worker")),
        ):
            response = client.post(f"{api}/analyze", json={
                "source": source["path"], "pipeline": pipeline.PIPELINE_MANUAL, "manual_reply": reply,
                "target_language": "French", "separate": True,
            })
            assert response.status_code == 200, response.text
            for _ in range(100):
                run = client.get(f"{api}/run").json()["runs"]["analyze"]
                if run and not run["active"]:
                    break
                time.sleep(0.05)
            assert run and not run["active"] and run["error"] is None, run
        analyzed = client.get(f"{api}/session", params={"id": run["session"]}).json()["session"]
        assert analyzed["board"]["lines"][0]["translation"] == "Bonjour.", analyzed
        assert analyzed["readiness"]["voiced"] == 1, analyzed
        assert sessions.load(runtime, analyzed["id"]).data[pipeline.SEPARATE_LATER], analyzed
        refused = client.post(f"{api}/dub", json={"session": analyzed["id"]})
        assert refused.status_code == 400 and "Studio" in refused.json()["error"], refused.text

        redirect = client.get("/comfyui", follow_redirects=False)
        assert redirect.status_code == 307, redirect.status_code

        for comfy_route in ("/comfyui/", "/comfyui/system_stats"):
            response = client.get(comfy_route)
            assert response.status_code == 503, (comfy_route, response.status_code)
            assert response.text == CPU_ONLY_MESSAGE

        try:
            with client.websocket_connect("/comfyui/ws"):
                raise AssertionError("Expected CPU-only /comfyui/ws to close immediately")
        except WebSocketDisconnect:
            pass
    finally:
        demo.close()
        from h3_app.jobs import JOBS
        JOBS.close()

print("CPU_STUDIO_BOOT_OK")
"""


class CpuStudioTests(unittest.TestCase):
    def test_is_cpu_only_flag_values(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(h3_gpu.is_cpu_only())
        for value in ("1", "true", "TRUE", "yes", "on", " 1 "):
            with patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: value}, clear=True):
                self.assertTrue(h3_gpu.is_cpu_only(), value)
        for value in ("", "0", "false", "no", "off"):
            with patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: value}, clear=True):
                self.assertFalse(h3_gpu.is_cpu_only(), value)

    def test_full_studio_ui_boots_without_gpu_packages(self):
        completed = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_BOOT_SCRIPT],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            completed.returncode,
            0,
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr[-2000:]}",
        )
        self.assertIn("CPU_STUDIO_BOOT_OK", completed.stdout)

    def test_backend_status_reports_cpu_preview_without_http_requests(self):
        from h3_ui import application as app

        with patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: "1"}), \
                patch.object(app.HTTP, "get", side_effect=AssertionError("unexpected ComfyUI HTTP GET")):
            detail = app.backend_status()
            compact = app.compact_backend_status(detail)
        self.assertTrue(detail.startswith("CPU Workshop"))
        self.assertIn("CPU Workshop", compact)
        self.assertIn("No GPU backend", compact)
        self.assertIn("h3-system-status", compact)
        self.assertNotIn("Backend needs attention", compact)

    def test_gpu_only_actions_fail_fast_under_cpu_only(self):
        import h3_prompt_rewriter
        from h3_app import audio_tools, model_service, unlimited_svg
        from h3_app.drama3.serving import generate as drama3_generate, native_server
        from h3_app.dubbing import cohere_transcribe, diarization, moss, nemotron, tools as dub_tools
        from h3_app.imaging import kandinsky_imagesr
        from h3_app.serve.client import resolve_h3_serve_python
        from h3_app.generation import h3 as h3_generation
        from h3_app.generation.requests import H3Request
        from h3_app.model_types import ModelConfig
        from h3_app.workers import env as worker_env
        from h3_ui import application as app

        expected = h3_gpu.CPU_ONLY_MESSAGE
        with TemporaryDirectory() as directory, \
                patch.dict(os.environ, {h3_gpu.CPU_ONLY_ENV: "1"}), \
                patch.object(app.HTTP, "get", side_effect=AssertionError("unexpected GET")), \
                patch.object(app.HTTP, "post", side_effect=AssertionError("unexpected POST")):
            root = Path(directory)
            runtime = RuntimeConfig.from_environment(ROOT, {
                "COMFY_DIR": str(root / "ComfyUI"),
                "GRADIO_OUTPUT_DIR": str(root / "output"),
                "COMFY_URL": "http://127.0.0.1:1",
            })
            dummy_models = ModelConfig(
                profiles={},
                default_profile="singularity",
                text_encoder="text.safetensors",
                video_vae="video.safetensors",
                audio_vae="audio.safetensors",
            )
            no_free = Mock(side_effect=AssertionError("unexpected free_gpu"))
            clip_wav = root / "clip.wav"
            clip_wav.write_bytes(b"RIFF")

            # Without ComfyUI attached (`H3_CPU_ONLY=1` or Local Studio), `free_comfy_vram` is a no-op without HTTP calls.
            self.assertIsNone(app.free_comfy_vram(timeout=1.0))

            for fn in (
                lambda: app.wait_for_comfy(timeout=1.0),
                lambda: app.submit_prompt({}, "client"),
                lambda: app.object_info(),
                lambda: model_service.ensure_models(("text_encoder",), runtime=runtime),
                lambda: model_service.ensure_ltx25_models(runtime=runtime),
                lambda: model_service.ensure_trt_video_vae_engine(dummy_models, runtime=runtime, release_backend=no_free),
                lambda: worker_env.prepare_venv(
                    root / "venv", root / "setup.log",
                    name="Test", label="Test", fingerprint="fp", ready_marker=".ready",
                    install_commands=lambda *_args: [], timeout=10,
                ),
                lambda: resolve_h3_serve_python(root, root),
                lambda: audio_tools.run("voice_design", {}, runtime, free_gpu=no_free),
                lambda: audio_tools.preload("voice_design", runtime, free_gpu=no_free),
                lambda: dub_tools.run("separate", {}, runtime, free_gpu=no_free),
                lambda: native_server.resolve_drama3_native_python(root, root),
                lambda: list(drama3_generate._ready_native_server(None, None, "Drama 3 (h3-serve)", no_free, None)),
                lambda: moss.transcribe(runtime, root / "clip.wav", duration=1.0, free_gpu=no_free),
                lambda: cohere_transcribe.transcribe(runtime, clip_wav, free_gpu=no_free),
                lambda: diarization.run("diarize", {"audio": str(clip_wav)}, runtime, free_gpu=no_free),
                lambda: kandinsky_imagesr.upscale_images([("a", clip_wav)], runtime=runtime),
                lambda: unlimited_svg.run(input_path=clip_wav, output_path=root / "o.svg", runtime=runtime, free_gpu=no_free),
                lambda: nemotron.prepare(root / "nemotron-venv"),
                lambda: nemotron.transcribe(runtime, root / "clip.wav", duration=1.0, free_gpu=no_free),
            ):
                with self.assertRaises(H3Error) as raised:
                    fn()
                self.assertEqual(str(raised.exception), expected)

            message, status = app.unload_all_models()
            self.assertEqual(message, expected)
            self.assertTrue(status.startswith("CPU Workshop"))

            h3_request = H3Request.from_values(app.storyboard_request_defaults())
            h3_updates = list(h3_generation.generate(
                h3_request, None, runtime, run_context={},
            ))
            self.assertEqual(len(h3_updates), 1)
            self.assertEqual(h3_updates[0].status, f"Error: {expected}")

            ltx_updates = list(app.MODELS.prepare_ltx25_official_workflow("Text / image to video — single stage"))
            self.assertEqual(len(ltx_updates), 1)
            self.assertEqual(ltx_updates[0][0], expected)

            with self.assertRaises(RuntimeError) as raised_rewriter:
                h3_prompt_rewriter.rewrite_prompt(
                    prompt="A fox runs.", task="t2av", resolution="16:9", duration=5,
                )
            self.assertEqual(str(raised_rewriter.exception), expected)


if __name__ == "__main__":
    unittest.main()
