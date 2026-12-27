"""Tests for local Workshop GPU assist policy, VRAM eviction, and Kandinsky ImageSR Flash worker."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h3_gpu
from h3_app import audio_tools, gpu_runtime
from h3_app.dubbing import cohere_transcribe, diarization, tools as dub_tools
from h3_app.errors import H3Error
from h3_app.imaging import kandinsky_imagesr, kandinsky_imagesr_worker
from h3_app.workers import env as worker_env
from h3_app.workers.managed import SingleBundleWorker, SingleBundleWorkerSpec


class LocalWorkshopGpuPolicyTests(unittest.TestCase):
    def tearDown(self) -> None:
        h3_gpu.reset_local_gpu_cache()

    def test_modal_cpu_workshop_stays_strictly_cpu_only(self) -> None:
        env = {"H3_CPU_ONLY": "1"}
        self.assertTrue(h3_gpu.is_cpu_only(env))
        self.assertFalse(h3_gpu.has_local_gpu(env))
        for cap in h3_gpu.LOCAL_GPU_CAPABILITIES:
            self.assertFalse(h3_gpu.supports_local_gpu(cap, env))

        env_zero = {"H3_CPU_ONLY": "1", "H3_LOCAL_GPU": "0"}
        self.assertFalse(h3_gpu.has_local_gpu(env_zero))
        self.assertFalse(h3_gpu.supports_local_gpu("voice_design", env_zero))

    def test_forced_local_gpu_enables_only_small_capabilities(self) -> None:
        env = {"H3_CPU_ONLY": "1", "H3_LOCAL_GPU": "1"}
        self.assertTrue(h3_gpu.is_cpu_only(env))
        self.assertTrue(h3_gpu.has_local_gpu(env))
        for cap in h3_gpu.LOCAL_GPU_CAPABILITIES:
            self.assertTrue(h3_gpu.supports_local_gpu(cap, env))
        self.assertFalse(h3_gpu.supports_local_gpu("minimax_h3", env))
        self.assertFalse(h3_gpu.supports_local_gpu("haru_122b", env))

    def test_auto_mode_follows_detect_local_gpu(self) -> None:
        env = {"H3_CPU_ONLY": "1", "H3_LOCAL_GPU": "auto"}
        with patch.object(h3_gpu, "detect_local_gpu", return_value=("NVIDIA GeForce RTX 3080 Ti", 12288)):
            self.assertTrue(h3_gpu.has_local_gpu(env))
            self.assertTrue(h3_gpu.supports_local_gpu("kandinsky_imagesr_flash", env))
            summary = h3_gpu.local_gpu_summary(env)
            self.assertTrue(summary["enabled"])
            self.assertTrue(summary["workshop_assist"])
            self.assertEqual(summary["gpu_name"], "NVIDIA GeForce RTX 3080 Ti")
            self.assertEqual(summary["vram_mib"], 12288)
        with patch.object(h3_gpu, "detect_local_gpu", return_value=None):
            self.assertFalse(h3_gpu.has_local_gpu(env))
            self.assertFalse(h3_gpu.supports_local_gpu("voice_design", env))

    def test_full_studio_always_supports_all_capabilities(self) -> None:
        env: dict[str, str] = {}
        self.assertFalse(h3_gpu.is_cpu_only(env))
        self.assertTrue(h3_gpu.has_local_gpu(env))
        self.assertTrue(h3_gpu.supports_local_gpu("minimax_h3", env))
        self.assertTrue(h3_gpu.supports_local_gpu("kandinsky_imagesr_flash", env))


class LocalGpuVramEvictionTests(unittest.TestCase):
    def test_release_local_gpu_workers_keeps_active_worker(self) -> None:
        stopped: list[str] = []
        gpu_runtime.register_local_gpu_worker("test_worker_a", lambda: stopped.append("a"))
        gpu_runtime.register_local_gpu_worker("test_worker_b", lambda: stopped.append("b"))
        try:
            gpu_runtime.release_local_gpu_workers(keep="test_worker_a")
            self.assertEqual(stopped, ["b"])
        finally:
            with gpu_runtime._RELEASERS_LOCK:
                gpu_runtime._LOCAL_WORKERS.pop("test_worker_a", None)
                gpu_runtime._LOCAL_WORKERS.pop("test_worker_b", None)

    def test_make_vram_room_evicts_peer_workers_before_comfy_free(self) -> None:
        events: list[str] = []
        gpu_runtime.register_local_gpu_worker("test_peer", lambda: events.append("evict_peer"))
        try:
            # First probe short (2000 MiB < 7000 MiB), after peer eviction plenty (10000 MiB).
            with patch.object(gpu_runtime, "gpu_memory", side_effect=[(2000.0, 12288.0, ""), (10000.0, 12288.0, "")]):
                ok = gpu_runtime.make_vram_room(7000.0, lambda: events.append("free_comfy"), keep_worker="test_self")
            self.assertTrue(ok)
            self.assertEqual(events, ["evict_peer"])
        finally:
            with gpu_runtime._RELEASERS_LOCK:
                gpu_runtime._LOCAL_WORKERS.pop("test_peer", None)


class WorkerGateTests(unittest.TestCase):
    def test_cpu_only_without_local_gpu_blocks_all_workers(self) -> None:
        with patch.dict(os.environ, {"H3_CPU_ONLY": "1", "H3_LOCAL_GPU": "0"}, clear=False):
            with self.assertRaises(H3Error):
                audio_tools.run("voice_design", {}, Mock(), free_gpu=lambda: None)
            with self.assertRaises(H3Error):
                dub_tools.run("transcribe", {}, Mock(), free_gpu=lambda: None)
            with self.assertRaises(H3Error):
                diarization.run("diarize", {}, Mock(), free_gpu=lambda: None)
            with self.assertRaises(H3Error):
                kandinsky_imagesr.upscale_images([("a", "x.png")], runtime=Mock())
            with self.assertRaises(H3Error):
                worker_env.prepare_venv(
                    Path("x"), Path("x.log"), name="n", label="l",
                    fingerprint="f", ready_marker="m", install_commands=lambda *_: [], timeout=10,
                )

    def test_heavy_single_bundle_worker_stays_blocked_even_with_local_gpu(self) -> None:
        spec = SingleBundleWorkerSpec(
            family="heavy_model",
            name="Heavy",
            label="Heavy",
            worker_script=Path("dummy.py"),
            venv_env_var="DUMMY_VENV",
            default_venv_dirname="dummy-venv",
            log_env_var="DUMMY_LOG",
            default_log_dirname="dummy",
            load_headroom_mib=40000,
            ready_marker="ready.txt",
            fingerprint=lambda: "fp",
            install_commands=lambda *_: [],
            weights_ready=lambda _: True,
            local_gpu_capability=None,
        )
        mgr = SingleBundleWorker(spec)
        with patch.dict(os.environ, {"H3_CPU_ONLY": "1", "H3_LOCAL_GPU": "1"}, clear=False):
            with self.assertRaises(H3Error):
                mgr.run_request({}, runtime=Mock(), free_gpu=None, release_hook=lambda _: None)

    def test_cohere_transcribe_has_local_gpu_capability(self) -> None:
        self.assertEqual(cohere_transcribe._MANAGER.spec.local_gpu_capability, "cohere_transcribe")


class KandinskyImageSRFlashWorkerTests(unittest.TestCase):
    def test_compute_sigma_matches_comfyui_scheduler(self) -> None:
        self.assertAlmostEqual(kandinsky_imagesr_worker.compute_sigma(1.0, 0.0), 0.005, places=6)
        self.assertAlmostEqual(kandinsky_imagesr_worker.compute_sigma(1.0, 4.0), 0.05, places=6)
        self.assertAlmostEqual(kandinsky_imagesr_worker.compute_sigma(2.0, 4.0), 0.15, places=6)
        self.assertAlmostEqual(kandinsky_imagesr_worker.compute_sigma(4.0, 4.0), 0.244, places=6)
        self.assertAlmostEqual(kandinsky_imagesr_worker.compute_sigma(4.0, 8.0), 0.38, places=6)

    def test_weights_ready_requires_both_dit_and_vae(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(kandinsky_imagesr_worker.weights_ready(root))
            dit = kandinsky_imagesr_worker.dit_path(root)
            vae = kandinsky_imagesr_worker.vae_path(root)
            dit.parent.mkdir(parents=True, exist_ok=True)
            vae.parent.mkdir(parents=True, exist_ok=True)
            dit.write_bytes(b"0" * 1_100_000)
            self.assertFalse(kandinsky_imagesr_worker.weights_ready(root))
            vae.write_bytes(b"0" * 1_100_000)
            self.assertTrue(kandinsky_imagesr_worker.weights_ready(root))

    def test_explicit_precision_selection_no_silent_fallback(self) -> None:
        from h3_app.virtual_hosts import creator

        models = creator.avatar_upscale_models(gpu_available=False, local_flash_available=True)
        by_id = {m["id"]: m for m in models}
        self.assertFalse(by_id["Kandinsky ImageSR 2x"]["available"])
        self.assertTrue(by_id["Kandinsky ImageSR Flash 2x"]["available"])
        self.assertTrue(by_id["Kandinsky ImageSR Flash 2x BF16"]["available"])
        self.assertTrue(by_id["Kandinsky ImageSR Flash 4x"]["available"])
        self.assertTrue(by_id["Kandinsky ImageSR Flash 4x BF16"]["available"])

        with patch.dict(os.environ, {"H3_CPU_ONLY": "1", "H3_LOCAL_GPU": "1"}, clear=False):
            with self.assertRaises(H3Error):
                kandinsky_imagesr._worker_for(Mock(), precision="w4a8", free_gpu=None)
            with TemporaryDirectory() as tmp:
                rt = Mock(output_dir=Path(tmp), comfy_dir=Path(tmp), script_dir=Path(tmp))
                with patch.object(kandinsky_imagesr.audio_tools, "prepare", return_value=Path("python")), \
                        patch.object(kandinsky_imagesr, "_has_comfy_kitchen", return_value=False):
                    with self.assertRaises(H3Error):
                        kandinsky_imagesr._worker_for(rt, precision="int8", free_gpu=None)

    def test_worker_protocol_echoes_request_id(self) -> None:
        import io
        import json

        fake_stdin = io.StringIO(json.dumps({"id": 7, "op": "unload"}) + "\n")
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()
        with patch("sys.stdin", fake_stdin), patch("sys.stdout", fake_stdout), patch("sys.stderr", fake_stderr):
            kandinsky_imagesr_worker.serve("models")
        lines = [json.loads(line) for line in fake_stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0]["ready"])
        self.assertEqual(lines[1]["id"], 7)
        self.assertTrue(lines[1]["ok"])

    def test_media_kandinsky_flash_local_gpu_uses_runtime_config(self) -> None:
        import json
        from types import SimpleNamespace
        from PIL import Image
        from h3_app.catalog import KANDINSKY_IMAGESR_2X
        from h3_ui.media_controller import MediaController, MediaServices

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "still.png"
            out = root / "still_2x.png"
            Image.new("RGB", (64, 48)).save(src)
            Image.new("RGB", (128, 96)).save(out)

            rt = SimpleNamespace(output_dir=root, input_dir=root, attention_backend="sdpa")
            noop = lambda *_a, **_kw: None
            services = MediaServices(
                _runtime_config=lambda: rt,
                catalog_inventory=noop,
                load_model_config=noop,
                ensure_ltx25_upscale_models=noop,
                ensure_seedvr2_upscale_models=noop,
                ensure_cq_image_enhance_models=noop,
                ensure_model_keys=noop,
                ensure_h3_regenerate_models=noop,
                build_seedvr2_image_upscale_graph=noop,
                build_cq_image_enhance_graph=noop,
                build_upscale_graph=noop,
                object_info=noop,
                submit_prompt=noop,
                poll_comfy_progress=noop,
                stream_comfy_progress=noop,
                wait_for_history=noop,
                resolve_output=noop,
                resolve_seedvr2_input_upscale_outputs=noop,
                unload_comfy_models=noop,
                stage_file=noop,
                input_image_upscale_dimensions=noop,
                upscale_target_dimensions=noop,
                postprocess_video=noop,
                probe_video_metadata=noop,
                write_snapshot=Mock(),
            )
            controller = MediaController(services)
            controller.managed_gallery_image_path = Mock(return_value=src)
            controller.gallery_media_progress_result = Mock(side_effect=lambda msg: ("progress", msg))
            controller.gallery_media_processed_result = Mock(return_value=("done",))

            payload = json.dumps({"creativity": 4, "model": "Flash 2B INT8 ConvRot"})
            with patch("h3_gpu.is_cpu_only", return_value=True), \
                    patch("h3_gpu.supports_local_gpu", return_value=True), \
                    patch.object(kandinsky_imagesr, "upscale_images", return_value={"gallery": out}) as up_mock:
                events = list(controller.postprocess_selected_gallery_media(
                    "Image", str(src), KANDINSKY_IMAGESR_2X, -1, "unused", "unused", payload, False, "unused", None,
                ))

            self.assertEqual(events[-1], ("done",))
            up_mock.assert_called_once()
            self.assertIs(up_mock.call_args.kwargs["runtime"], rt)
            self.assertEqual(up_mock.call_args.kwargs["precision"], "int8")
            self.assertEqual(up_mock.call_args.kwargs["scale"], 2.0)


class WorkshopHeaderPresentationTests(unittest.TestCase):
    def test_backend_status_html_renders_compact_pill_not_warning(self) -> None:
        from h3_ui.presentation import backend_status_html
        from h3_ui.system.page import parse_backend_status

        detail = (
            "Workshop + Local GPU · NVIDIA GeForce RTX 3080 Ti (12288 MiB) — "
            "VoiceDesign, Stable Audio, Dub/ASR tools and Kandinsky ImageSR Flash are enabled locally."
        )
        html = backend_status_html(detail)
        self.assertNotIn("Backend needs attention", html)
        self.assertNotIn("h3-system-warning", html)
        self.assertIn("h3-system-status", html)
        parsed = parse_backend_status(detail, cpu_only=True)
        self.assertEqual(parsed["mode"], "workshop")
        self.assertEqual(parsed["status_label"], "Workshop · Local GPU")
        self.assertTrue(parsed["can_unload_vram"])

    def test_local_studio_header_and_system_status_parsing(self) -> None:
        from h3_ui.presentation import backend_status_html
        from h3_ui.system.page import parse_backend_status

        detail = (
            "Local Studio · NVIDIA GeForce RTX 3080 Ti · 10.4/12.0 GiB VRAM free — "
            "Local GPU workers enabled (cohere_transcribe, diarization, dub_tools); "
            "ComfyUI is not attached."
        )
        html = backend_status_html(detail)
        self.assertIn("h3-system-ready", html)
        self.assertIn("Local Studio", html)
        parsed = parse_backend_status(detail, cpu_only=False)
        self.assertEqual(parsed["mode"], "local_studio")
        self.assertEqual(parsed["status_label"], "Local Studio")
        self.assertIn("3080", str(parsed["gpu"]))
        self.assertFalse(parsed["can_open_comfyui"])
        self.assertTrue(parsed["can_unload_vram"])
        self.assertEqual(parsed["vram"]["free_gib"], 10.4)
        self.assertEqual(parsed["vram"]["total_gib"], 12.0)


class LocalStudioCapabilitiesTests(unittest.TestCase):
    def tearDown(self) -> None:
        h3_gpu.reset_local_gpu_cache()

    def test_local_studio_12gb_windows_no_comfy_capabilities(self) -> None:
        env = {"H3_LOCAL_STUDIO": "1", "H3_LOCAL_GPU": "auto", "H3_COMFY_ENABLED": "0"}
        with patch.object(h3_gpu, "detect_local_gpu", return_value=("NVIDIA GeForce RTX 3080 Ti", 12288)):
            caps = h3_gpu.runtime_capabilities(env, platform="win32")
        self.assertEqual(caps["mode"], "local_studio")
        self.assertFalse(caps["comfy"])
        self.assertTrue(caps["local_gpu"])
        feats = caps["features"]
        for cap in ("diarization", "dub_tools", "voice_design", "cohere_transcribe",
                    "moss_asr", "kandinsky_imagesr_flash", "stable_audio", "unlimited_svg"):
            self.assertTrue(feats[cap], f"expected {cap} enabled on 12 GB Local Studio")
        for heavy in ("video_gen", "image_local", "music_gen", "lip_sync", "zonos3_small",
                      "nemotron_asr", "podcast_local", "basalt_local"):
            self.assertFalse(feats[heavy], f"expected {heavy} disabled without ComfyUI / Linux")

    def test_local_studio_scales_up_with_24gb_and_comfy(self) -> None:
        env = {"H3_LOCAL_STUDIO": "1", "H3_LOCAL_GPU": "auto", "H3_COMFY_ENABLED": "1"}
        with patch.object(h3_gpu, "detect_local_gpu", return_value=("NVIDIA GeForce RTX 4090", 24576)):
            win_caps = h3_gpu.runtime_capabilities(env, platform="win32")
            linux_caps = h3_gpu.runtime_capabilities(env, platform="linux")
        self.assertTrue(win_caps["comfy"])
        self.assertFalse(win_caps["features"]["zonos3_small"])
        self.assertTrue(win_caps["features"]["image_local"])
        self.assertTrue(win_caps["features"]["video_gen"])
        self.assertTrue(win_caps["features"]["lip_sync"])
        self.assertFalse(win_caps["features"]["podcast_local"])
        self.assertTrue(linux_caps["features"]["podcast_local"])
        self.assertTrue(linux_caps["features"]["moss_asr"])
        self.assertTrue(linux_caps["features"]["nemotron_asr"])

    def test_dubbing_boot_exposes_local_asr_and_tools_on_local_gpu(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from h3_app.dubbing import pipeline as dub_pipeline
        from h3_app.jobs import JOBS
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
        from h3_ui.dubbing.handlers import DubbingHandlers, DubbingServices
        from h3_ui.dubbing.page import install_dubbing_page

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkspaceStore(root / "h3-workspace")
            prev_store = JOBS.store
            JOBS.store = store
            try:
                rt = Mock(
                    output_dir=root,
                    outputs_dir=root,
                    input_dir=root,
                    comfy_dir=root,
                    script_dir=root,
                )
                handlers = DubbingHandlers(DubbingServices(
                    runtime_config=lambda: rt,
                    free_gpu=None,
                    list_media=lambda _mode: [],
                    gpu=False,
                    generation_services=None,
                ))
                app = FastAPI()
                install_owner_cookie(app, store)
                install_dubbing_page(app, handlers, gpu=False)
                client = TestClient(app)

                with patch.dict(os.environ, {"H3_LOCAL_STUDIO": "1", "H3_LOCAL_GPU": "auto", "H3_COMFY_ENABLED": "0"}, clear=False), \
                        patch.object(h3_gpu, "detect_local_gpu", return_value=("NVIDIA GeForce RTX 3080 Ti", 12288)):
                    resp = client.get("/dubbing/api/boot")
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertFalse(data["gpu"])
                self.assertTrue(data["local_tools"])
                self.assertTrue(data["diarization"])
                self.assertTrue(data["cohere"])
                self.assertTrue(data["moss"])
                self.assertTrue(data["align"])
                pipe_keys = {p["key"] for p in data["pipelines"]}
                self.assertIn(dub_pipeline.PIPELINE_LOCAL, pipe_keys)
                self.assertIn(dub_pipeline.PIPELINE_COHERE, pipe_keys)
                self.assertIn(dub_pipeline.PIPELINE_MOSS, pipe_keys)
            finally:
                JOBS.store = prev_store

    def test_moss_transcribe_runs_on_local_studio_and_evicts_peer_workers(self) -> None:
        from h3_app.dubbing import moss, moss_python

        with patch.dict(os.environ, {"H3_LOCAL_STUDIO": "1", "H3_LOCAL_GPU": "auto", "H3_COMFY_ENABLED": "0"}, clear=False), \
                patch.object(h3_gpu, "detect_local_gpu", return_value=("NVIDIA GeForce RTX 3080 Ti", 12288)), \
                patch.object(moss, "supported", return_value=False), \
                patch.object(moss_python, "transcribe", return_value="[0.0][S01]Hello local studio.[1.2]") as run_py:
            lines = moss.transcribe(Mock(), Path("clip.wav"), duration=1.2, free_gpu=None)
        run_py.assert_called_once()
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["speaker"], "S01")
        self.assertEqual(lines[0]["text"], "Hello local studio.")

        events: list[str] = []
        gpu_runtime.register_local_gpu_worker("test_moss_peer", lambda: events.append("evict_peer"))
        try:
            with patch.object(moss_python.server, "gpu_memory", side_effect=[(2000.0, 12288.0, ""), (2000.0, 12288.0, ""), (10000.0, 12288.0, "")]), \
                    patch.object(moss, "release_all", side_effect=lambda: events.append("moss_release")), \
                    patch.object(moss_python.tools, "stop", side_effect=lambda: events.append("tools_stop")):
                moss_python._make_room(5.0, None)
            self.assertEqual(events, ["moss_release", "evict_peer"])
        finally:
            with gpu_runtime._RELEASERS_LOCK:
                gpu_runtime._LOCAL_WORKERS.pop("test_moss_peer", None)


if __name__ == "__main__":
    unittest.main()
