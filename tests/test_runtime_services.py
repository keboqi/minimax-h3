"""Behavioral regressions for resource selection, maintenance, and execution."""

import h3_app.model_types
import inspect
import json
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from h3_app.config import RuntimeConfig
from h3_app.catalog import H3_ENCODE_AV_TAIL_NODE, SINGLE_FRAME_IMAGE_VAE, STORYBOARD_NODES
from h3_app.generation import h3 as h3_generation
from h3_app.generation.construct_graph import StoryboardGraph, construct_graph
from h3_app.generation.preparation import prepare_h3
from h3_app.generation.requests import H3Request
from h3_app.execution import Submission, ExecutionRunner
from h3_app.errors import H3Error
from h3_app.jobs import JobCoordinator, CURRENT_JOB, JobCancelled
from h3_app.processes import run_process
from h3_app.resources import resolve_decoders
from h3_app.settings import GenerationRequest, OutputSettings, resolve_settings
from h3_app.workflows import h3 as h3_workflows
from tests.workflow_cases import AVAILABLE_NODES, MODELS
import websocket


class DecoderTests(unittest.TestCase):
    def test_storyboard_provisions_the_tail_encoder_before_submission(self):
        from h3_ui import application as app

        tail = StoryboardGraph(continuation_video="storyboard_tails/tail.mp4")
        saved = StoryboardGraph(continuation_source="h3/.storyboard/prev.safetensors")
        for storyboard, encoder in (
            (tail, "Original"), (tail, "LightVAE Lite"), (saved, "LightVAE Lite"),
        ):
            with self.subTest(storyboard=storyboard, encoder=encoder):
                values = {
                    name: app.UI_DEFAULTS.get(name)
                    if parameter.default is inspect.Parameter.empty
                    else parameter.default
                    for name, parameter in inspect.signature(app.generate).parameters.items()
                    if name != "progress"
                }
                values.update(
                    mode="Text to video", model_profile="Speed", prompt="Fixture",
                    generation_mode="Normal", steps=15, seed=123,
                    attention_mode="Kitchen", cache_mode="Off", stage_model_offload=False,
                    sol_step_off=0.0, sol_sink_tokens=0,
                    result_format="Video", latent_upscale=False, postprocess="None",
                    semantic_bridge=False, face_refine=False,
                    use_int8_vae=True, use_trt_vae=False, use_lynnreal_vae=False,
                    use_sol_vae=False, video_encoder=encoder, lightvae_decoder="none",
                )
                ready = {MODELS.video_vae_int8, MODELS.audio_vae}
                model_services = SimpleNamespace(
                    unload_prompt_rewriter=Mock(),
                    load_model_config=Mock(return_value=MODELS),
                    h3_text_encoder_settings=Mock(return_value=("text_encoder", MODELS.text_encoder, False)),
                    ensure_h3_text_encoder=Mock(return_value=(MODELS.text_encoder, False)),
                    ensure_profile_model=Mock(),
                    model_file_is_ready=lambda path: path.name != MODELS.video_vae or path.name in ready,
                    ensure_base_video_vae=Mock(side_effect=lambda _: ready.add(MODELS.video_vae)),
                    ensure_int8_video_vae=Mock(),
                    ensure_lightvae=Mock(),
                )

                def submit(graph, _client_id):
                    for node in graph.values():
                        if node["class_type"] == "VAELoader":
                            self.assertIn(node["inputs"]["vae_name"], ready)
                    return "storyboard-job"

                available = AVAILABLE_NODES | STORYBOARD_NODES | {H3_ENCODE_AV_TAIL_NODE, "LightVAELoader"}
                services = SimpleNamespace(
                    models=model_services,
                    execution=SimpleNamespace(
                        object_info=lambda: dict.fromkeys(available),
                        submit_prompt=Mock(side_effect=submit),
                    ),
                    policy=SimpleNamespace(
                        resolve_request_settings=lambda v: resolve_settings(GenerationRequest.from_values(v)),
                        resolve_sol_policy=app.resolve_sol_policy,
                    ),
                    workflows=h3_workflows,
                )
                with patch.object(h3_generation, "is_cpu_only", return_value=False), closing(
                    h3_generation.generate(
                        H3Request.from_values(values), services, app.RUNTIME,
                        run_context={}, storyboard=storyboard,
                    )
                ) as updates:
                    status = next(
                        update.status for update in updates if update.status.startswith(("Queued", "Error"))
                    )
                self.assertIn("Queued `storyboard-job`", status)
                graph = services.execution.submit_prompt.call_args.args[0]
                (decode,) = (node for node in graph.values() if node["class_type"] == "VAEDecode")
                self.assertEqual(graph[decode["inputs"]["vae"][0]]["inputs"]["vae_name"], MODELS.video_vae_int8)
                if storyboard.continuation_video:
                    model_services.ensure_base_video_vae.assert_called_once_with(MODELS)
                    (encode,) = (node for node in graph.values() if node["class_type"] == H3_ENCODE_AV_TAIL_NODE)
                    loader = graph[encode["inputs"]["vae"][0]]
                    if encoder == "LightVAE Lite":
                        self.assertEqual(loader["class_type"], "LightVAELoader")
                        loader = graph[loader["inputs"]["base_vae"][0]]
                    self.assertEqual(loader["inputs"]["vae_name"], MODELS.video_vae)
                else:
                    model_services.ensure_base_video_vae.assert_not_called()
                if storyboard.continuation_video and encoder == "LightVAE Lite":
                    model_services.ensure_lightvae.assert_called_once_with(encoder, "none")
                else:
                    model_services.ensure_lightvae.assert_not_called()

    def test_conditioning_vae_is_ready_before_audio_or_image_graph_construction(self):
        from h3_ui import application as app

        models = app.ModelConfig(
            {"speed": h3_app.model_types.ModelProfile("Speed", "fl", "ref")},
            "speed", "text", "video", "audio", image_vae_500k="image",
        )
        cases = [
            ("Audio", app.DEFAULT_IMAGE_VAE, mode)
            for mode in ("Text to video", "First / last frame", "Reference media")
        ] + [
            ("Image", image_vae, "Text to video")
            for image_vae in (app.DEFAULT_IMAGE_VAE, SINGLE_FRAME_IMAGE_VAE)
        ]
        for fmt, image_vae, mode in cases:
            for installed in (False, True):
                with self.subTest(fmt=fmt, image_vae=image_vae, mode=mode, installed=installed):
                    values = {
                        name: app.UI_DEFAULTS.get(name)
                        if parameter.default is inspect.Parameter.empty
                        else parameter.default
                        for name, parameter in inspect.signature(app.generate).parameters.items()
                        if name != "progress"
                    }
                    values.update(
                        mode=mode, model_profile="Speed", prompt="Fixture",
                        first_image="first.png" if mode == "First / last frame" else None,
                        ref_audio_1="voice.wav" if mode == "Reference media" else None,
                        generation_mode="Normal", steps=15, seed=123,
                        attention_mode="Kitchen", cache_mode="Off",
                        sol_step_off=0.0, sol_sink_tokens=0,
                        result_format=fmt, image_vae=image_vae, image_frames=1,
                        semantic_bridge=False, latent_upscale=False, postprocess="None",
                        use_trt_vae=fmt == "Audio", use_int8_vae=fmt == "Audio",
                        use_lynnreal_vae=fmt == "Audio",
                    )
                    request = H3Request.from_values(values)
                    ready = {"text", "fl", "ref", "audio", "image"}
                    if installed:
                        ready.add("video")
                    model_services = SimpleNamespace(
                        load_model_config=Mock(return_value=models),
                        h3_text_encoder_settings=Mock(return_value=("text_encoder", "text", False)),
                        ensure_h3_text_encoder=Mock(return_value=("text", False)),
                        ensure_profile_model=Mock(),
                        model_file_is_ready=Mock(side_effect=lambda path: path.name in ready),
                        ensure_base_video_vae=Mock(side_effect=lambda _: ready.add("video")),
                        ensure_audio_vae=Mock(),
                        ensure_single_frame_image_vae=Mock(),
                        ensure_trt_video_vae_engine=Mock(side_effect=AssertionError("unused TRT")),
                        ensure_int8_video_vae=Mock(side_effect=AssertionError("unused INT8")),
                    )
                    available = h3_workflows.required_nodes_for(
                        mode, False, "Off", result_format=fmt, image_vae=image_vae,
                    )
                    services = SimpleNamespace(
                        models=model_services,
                        execution=SimpleNamespace(object_info=lambda: dict.fromkeys(available, {})),
                        policy=SimpleNamespace(
                            resolve_request_settings=lambda v: resolve_settings(GenerationRequest.from_values(v)),
                            resolve_sol_policy=app.resolve_sol_policy,
                        ),
                        workflows=h3_workflows,
                    )
                    preparation = prepare_h3(
                        request, services, app.RUNTIME, values, time.monotonic(),
                        lambda *args, **kwargs: None,
                    )
                    updates = []
                    while True:
                        try:
                            updates.append(next(preparation))
                        except StopIteration as completed:
                            prepared = completed.value
                            break
                    if installed:
                        model_services.ensure_base_video_vae.assert_not_called()
                    else:
                        model_services.ensure_base_video_vae.assert_called_once_with(models)
                        self.assertTrue(any("Downloading video VAE" in update.status for update in updates))
                    model_services.ensure_trt_video_vae_engine.assert_not_called()
                    model_services.ensure_int8_video_vae.assert_not_called()
                    graph = construct_graph(request, prepared, services)
                    for node in graph.values():
                        if node["class_type"] == "VAELoader":
                            self.assertIn(node["inputs"]["vae_name"], ready)
                    if fmt == "Audio":
                        classes = {node["class_type"] for node in graph.values()}
                        self.assertIn("SaveAudioMP3", classes)
                        self.assertNotIn("VAEDecode", classes)
                        self.assertNotIn("CreateVideo", classes)

    def test_output_decoders_are_independent_of_inactive_preferences(self):
        for fmt, image, needs_video in (
            ("Audio", "", False),
            ("Image", "Single-frame 500K", False),
            ("Image", "Official video VAE", True),
            ("Video", "", True),
        ):
            for trt, int8 in ((False, False), (True, False), (False, True)):
                with self.subTest(fmt=fmt, image=image, trt=trt, int8=int8):
                    plan = resolve_settings(
                        GenerationRequest(
                            output=OutputSettings(result_format=fmt, image_vae=image),
                            use_trt_vae=trt,
                            use_int8_vae=int8,
                        )
                    )
                    self.assertEqual(plan.effective.use_trt_vae, trt and needs_video)
                    self.assertEqual(plan.effective.use_int8_vae, int8 and needs_video)
                    self.assertEqual(plan.requested.use_trt_vae, trt)
        self.assertEqual(
            resolve_decoders(
                "Audio", "", use_trt_vae=True, use_int8_vae=True
            ).optional_model_keys,
            (),
        )
        with self.assertRaises(ValueError):
            resolve_decoders("Video", "", use_trt_vae=True, use_int8_vae=True)

    def test_generation_does_not_prepare_unused_video_decoder(self):
        from h3_ui import application as app

        for fmt in ("Audio",):
            kwargs = {
                name: app.UI_DEFAULTS.get(name)
                for name, p in inspect.signature(app.generate).parameters.items()
                if p.default is inspect.Parameter.empty
            }
            kwargs.update(
                prompt="Fixture",
                result_format=fmt,
                image_vae=SINGLE_FRAME_IMAGE_VAE,
                latent_upscale=False,
                use_trt_vae=True,
                image_frames=1,
                sol_step_off=0.0,
                sol_sink_tokens=0,
                progress=lambda *a, **k: None,
            )
            with (
                patch.object(app, "unload_prompt_rewriter"),
                patch.object(app.MODELS, "load_model_config",
                    return_value=app.ModelConfig(
                        {
                            "speed": h3_app.model_types.ModelProfile(
                                "Speed", "fl.safetensors", "ref.safetensors"
                            )
                        },
                        "speed",
                        "text",
                        "video",
                        "audio",
                        image_vae_500k="image",
                    ),
                ),
                patch.object(
                    app,
                    "h3_text_encoder_settings",
                    return_value=("text_encoder", "encoder", False),
                ),
                patch.object(app, "model_file_is_ready", return_value=True),
                patch.object(app.MODELS, "ensure_h3_text_encoder", return_value=("encoder", False)
                ),
                patch.object(app.MODELS, "ensure_single_frame_image_vae"),
                patch.object(app.MODELS, "ensure_trt_video_vae_engine",
                    side_effect=AssertionError("unused TRT"),
                ) as trt,
                patch.object(app.MODELS, "ensure_int8_video_vae",
                    side_effect=AssertionError("unused INT8"),
                ) as int8,
                patch.object(app.MODELS, "ensure_profile_model",
                    side_effect=H3Error("Reached model preparation"),
                ),
            ):
                updates = list(app.generate(**kwargs))
            trt.assert_not_called()
            int8.assert_not_called()
            self.assertNotIn("unused", updates[-1][1])
            self.assertIn("Reached model preparation", updates[-1][1])


class MaintenanceTests(unittest.TestCase):
    def test_independent_jobs_finish_while_gpu_is_held(self):
        from h3_app.dubbing import pipeline

        jobs = JobCoordinator()
        claims = []
        jobs.add_gpu_claim_hook(claims.append)
        analysis = [None] * 21
        analysis[2], analysis[4], analysis[6:9] = False, pipeline.PIPELINE_MAI, ["English", True, "Gemini"]

        def execute(family, values):
            accepted = jobs.accept("session", family, values)
            with jobs.run("session", family, accepted=accepted) as job:
                self.assertFalse(job.has_gpu)
                self.assertFalse(job.requires_gpu)

        with ThreadPoolExecutor(max_workers=1) as pool:
            with jobs.run("session", "h3"):
                for family, values in (
                    ("image", ["gpt_image"]), ("drama3_visuals", ["mix.mp3", "nano_banana"]),
                    ("remake_edit", ["photo", "edit", "gpt_image"]),
                    ("audio_music_duck", []), ("podcast_refine", []), ("drama3_remix", []),
                    ("gallery", ["Video", "video.mp4", "48 fps interpolation"]),
                    ("dubbing_analyze", analysis), ("dubbing_analyze", ["src", None, False, "", True, ""]),
                    ("dubbing_lines", ["session", [], "English", "Gemini"]),
                    ("dubbing_refine", []), ("dubbing_enhance", []), ("dubbing_lip_sync_assemble", []),
                ):
                    with self.subTest(family=family, values=values):
                        future = pool.submit(execute, family, values)
                        future.result(timeout=2)
                self.assertEqual(claims, ["h3"])

    def test_remix_borrows_gpu_for_missing_alignment_without_changing_job(self):
        from h3_app.drama3.serving.alignment import _run_aligner

        jobs = JobCoordinator()
        claims = []
        jobs.add_gpu_claim_hook(claims.append)
        started, invoked = Event(), Event()

        def align(*args):
            self.assertTrue(CURRENT_JOB.get().has_gpu)
            invoked.set()
            return CURRENT_JOB.get().id

        def remix():
            with jobs.run("session", "drama3_remix") as job:
                token = CURRENT_JOB.set(job)
                try:
                    started.set()
                    self.assertEqual(_run_aligner("align_words"), job.id)
                    self.assertFalse(job.has_gpu)
                finally:
                    CURRENT_JOB.reset(token)

        with (patch("h3_app.jobs.JOBS", jobs), patch("h3_app.dubbing.tools.run", side_effect=align),
              patch("h3_app.dubbing.tools.stop") as stop, ThreadPoolExecutor(max_workers=1) as pool):
            with jobs.run("session", "h3"):
                future = pool.submit(remix)
                self.assertTrue(started.wait(2))
                self.assertFalse(invoked.is_set())
            future.result(timeout=3)
            stop.assert_called_once()
        self.assertEqual(claims, ["h3", "drama3_words"])
        self.assertFalse(jobs.gpu.locked())

    def test_hybrid_requests_keep_local_gpu_steps_exclusive(self):
        from h3_app.dubbing import pipeline
        from h3_app.jobs import request_requires_gpu

        values = [None] * 21
        values[2], values[4], values[6:9] = False, pipeline.PIPELINE_GEMINI, ["English", True, "Gemini"]
        for index, value in ((2, True), (4, pipeline.PIPELINE_LOCAL), (8, pipeline.TRANSLATOR_HYMT)):
            changed = values.copy()
            changed[index] = value
            self.assertTrue(request_requires_gpu("dubbing_analyze", changed))
        values[6:9] = [pipeline.SAME_LANGUAGE, False, pipeline.TRANSLATOR_HYMT]
        self.assertFalse(request_requires_gpu("dubbing_analyze", values))
        values[20] = True
        self.assertTrue(request_requires_gpu("dubbing_analyze", values))
        self.assertTrue(request_requires_gpu("dubbing_analyze", []))
        self.assertTrue(request_requires_gpu("dubbing_lines", ["session", [], "English", pipeline.TRANSLATOR_HYMT]))
        self.assertTrue(request_requires_gpu("gallery", ["Video", "video.mp4", "SeedVR2"]))
        self.assertTrue(request_requires_gpu("drama3_visuals", ["mix.mp3", "qwen"]))
        self.assertTrue(request_requires_gpu("unknown", []))

    def test_maintenance_waits_and_nested_generation_does_not_relock(self):
        jobs = JobCoordinator()
        waiting, acquired = Event(), Event()

        def maintenance():
            waiting.set()
            with jobs.maintenance("compile"):
                acquired.set()

        with ThreadPoolExecutor(max_workers=1) as pool:
            with jobs.run("session", "h3") as job:
                token = CURRENT_JOB.set(job)
                try:
                    with jobs.maintenance("automatic"):
                        self.assertIs(CURRENT_JOB.get(), job)
                    future = pool.submit(maintenance)
                    self.assertTrue(waiting.wait(2))
                    self.assertFalse(acquired.is_set())
                finally:
                    CURRENT_JOB.reset(token)
            future.result(timeout=3)
        self.assertTrue(acquired.is_set())
        self.assertFalse(jobs.gpu.locked())


class ProcessTests(unittest.TestCase):
    def test_cancel_reaps_child_cleans_output_and_releases_lease(self):
        jobs = JobCoordinator()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "partial.mp4"

            def worker():
                with jobs.run("session", "gallery") as job:
                    return run_process(
                        [
                            sys.executable,
                            "-c",
                            "import pathlib,sys,time;pathlib.Path(sys.argv[1]).write_text('partial');time.sleep(30)",
                            str(output),
                        ],
                        timeout=10,
                        check_cancelled=job.check,
                        partial_outputs=(output,),
                    )

            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(worker)
                deadline = time.monotonic() + 5
                while not output.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(output.exists())
                jobs.cancel("session", "gallery", Mock(), Mock())
                with self.assertRaises(JobCancelled):
                    future.result(timeout=4)
            self.assertFalse(output.exists())
            self.assertFalse(jobs.gpu.locked())

    def test_timeout_and_bounded_diagnostics(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            run_process(
                [sys.executable, "-c", "import time;time.sleep(30)"],
                timeout=0.2,
                check_cancelled=lambda: None,
            )
        result = run_process(
            [
                sys.executable,
                "-c",
                "import sys;sys.stdout.write('x'*200000);sys.stderr.write('y'*200000)",
            ],
            timeout=5,
            check_cancelled=lambda: None,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(result.stdout), 65536)
        self.assertEqual(len(result.stderr), 65536)


class ExecutionTests(unittest.TestCase):
    def test_cached_progress_reports_only_actual_cached_nodes(self):
        graph = {"1": {"class_type": "CLIPLoader"}, "2": {"class_type": "MiniMaxH3AudioConditioningT8"}}
        for cached, expected_count in (([], 0), (["1"], 1), (["1", "2"], 2)):
            socket = Mock()
            socket.recv.side_effect = [
                json.dumps({"type": "execution_cached", "data": {"prompt_id": "id", "nodes": cached}}),
                json.dumps({"type": "executing", "data": {"prompt_id": "id", "node": "2"}}),
                json.dumps({"type": "execution_success", "data": {"prompt_id": "id"}}),
            ]
            submission = Submission("id", graph, Mock(), 10, 10, 1, socket=socket, clock=lambda: 0)
            updates = list(submission._stream(socket, "id", graph, 0))
            self.assertEqual(len(updates), 2 if cached else 1)
            if cached:
                self.assertEqual(updates[0][0], f"Reusing {expected_count} cached workflow nodes")
                self.assertEqual(updates[0][1], expected_count)
            self.assertEqual(updates[-1][0], "Preparing prompt, keyframe and voice conditioning")

    def test_websocket_fallback_does_not_restart_deadline(self):
        now = [0.0]
        client = Mock(timeout=60)
        client.get.return_value.json.return_value = {}
        socket = Mock()

        def disconnect():
            now[0] = 9.0
            raise websocket.WebSocketException("lost")

        socket.recv.side_effect = disconnect
        submission = Submission(
            "id",
            {},
            client,
            10,
            10,
            1,
            socket=socket,
            clock=lambda: now[0],
            sleeper=lambda dt: now.__setitem__(0, now[0] + dt),
        )
        with self.assertRaisesRegex(H3Error, "timed out"):
            list(submission.progress())
        self.assertEqual(now[0], 10)
        socket.close.assert_called_once()
        calls = client.get.call_count
        with self.assertRaisesRegex(H3Error, "timed out"):
            submission.history()
        self.assertEqual(client.get.call_count, calls)

    def test_failed_submission_closes_socket_and_success_keeps_identity(self):
        config = RuntimeConfig.from_environment(Path("."), {})
        client = Mock(timeout=60)
        client.websocket_url.return_value = "ws://fixture/ws"
        client.post.return_value.json.return_value = {"prompt_id": "prompt"}
        socket = Mock()
        jobs = JobCoordinator()
        runner = ExecutionRunner(
            config, client, jobs, connect=Mock(return_value=socket)
        )
        with jobs.run("session", "h3") as job:
            handle = runner.submit(
                {"1": {"inputs": {"filename_prefix": "h3/output"}}}, "client", job
            )
            self.assertIsInstance(handle, str)
            self.assertEqual(handle, "prompt")
            self.assertIn(
                job.output_token,
                handle.submission.graph["1"]["inputs"]["filename_prefix"],
            )
            self.assertEqual(job.prompt_id, "prompt")
        socket.close.assert_called_once()
        socket.reset_mock()
        client.post.side_effect = RuntimeError("submission failed")
        with self.assertRaises(RuntimeError):
            runner.submit({}, "client")
        socket.close.assert_called_once()

    def test_domain_modules_import_without_gradio(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys;import h3_app.model_service,h3_app.workflows.h3,h3_app.workflows.ltx,h3_app.workflows.music,h3_app.generation.h3,h3_app.generation.ltx,h3_app.generation.music,h3_app.media_tools,h3_app.prompt_writers.h3;assert 'gradio' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
