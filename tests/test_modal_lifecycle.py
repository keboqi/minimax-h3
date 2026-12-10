"""Exercise GPU server lifecycle without allocating a Modal container."""
import ast
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from h3_app.workspace_store import WorkspaceStore


class ModalImageSetupTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "modal_h3.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        image = Mock()
        for method in ("entrypoint", "apt_install", "uv_pip_install", "run_commands", "env",
                       "add_local_file", "add_local_dir", "run_function"):
            getattr(image, method).return_value = image
        namespace = {"__file__": str(path), "modal": SimpleNamespace(
            is_local=lambda: True, Image=SimpleNamespace(from_registry=lambda *a, **k: image))}
        body = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    getattr(target, "id", None) == "volume" for target in node.targets):
                break  # Construct the image recipe without allocating Modal resources.
            if isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names):
                continue
            body.append(node)
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
        self.commands = [command for call in image.run_commands.call_args_list for command in call.args]
        self.packages = [package for call in image.apt_install.call_args_list for package in call.args]
        self.namespace = namespace

    def test_default_timestamp_refinement_has_node_and_npm(self):
        self.assertIn("nodejs", self.packages)
        self.assertTrue(any("setup_22.x" in command for command in self.commands))
        self.assertTrue(any(command.startswith("node ") and "< 22" in command for command in self.commands))
        self.assertIn("npm --version", self.commands)

    def test_prebuilt_workers_publish_current_readiness_markers(self):
        for prefix, fingerprint in (("DRAMA3_SGLANG", "drama3_sglang"), ("AUDIO_TOOLS", "audio_tools"),
                                    ("DUB_TOOLS", "dub_tools"), ("LIP_SYNC", "lip_sync"),
                                    ("NEMOTRON", "nemotron"), ("MOSS_PYTHON", "moss_python"),
                                    ("COHERE_TRANSCRIBE", "cohere_transcribe")):
            ns = self.namespace
            marker = (ns[f"{prefix}_VENV"] / ns[f"{prefix}_READY_MARKER"]).as_posix()
            self.assertIn(f"echo {ns[f'{fingerprint}_fingerprint']()} > {marker}", self.commands)

    def test_modal_gpu_profile_mapping_and_validation(self):
        import os
        from unittest.mock import patch

        path = Path(__file__).resolve().parents[1] / "modal_h3.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        expected = {
            "RTX-PRO-6000": "default",
            "A100-40GB": "a100",
            "A100-80GB": "a100",
            "A100": "a100",
            "H100": "h100",
            "H200": "h200",
            "B200": "b200",
            "B300": "b300",
        }
        self.assertEqual(self.namespace["GPU_PROFILES"], expected)
        for gpu_arg, expected_profile in (
            ("rtx-pro-6000", "default"),
            ("a100-40gb", "a100"),
            ("a100-80gb", "a100"),
            ("a100", "a100"),
            ("h100", "h100"),
            ("h200", "h200"),
            ("b200", "b200"),
            ("b300", "b300"),
        ):
            image = Mock()
            for method in ("entrypoint", "apt_install", "uv_pip_install", "run_commands", "env",
                           "add_local_file", "add_local_dir", "run_function"):
                getattr(image, method).return_value = image
            ns = {"__file__": str(path), "modal": SimpleNamespace(
                is_local=lambda: True, Image=SimpleNamespace(from_registry=lambda *a, **k: image))}
            body = []
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                        getattr(target, "id", None) == "volume" for target in node.targets):
                    break
                if isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names):
                    continue
                body.append(node)
            with patch.dict(os.environ, {"H3_MODAL_GPU": gpu_arg}, clear=False):
                exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
            self.assertEqual(ns["GPU"], gpu_arg.upper())
            env_calls = [call.args[0] for call in image.env.call_args_list if call.args]
            self.assertIn({"H3_MODAL_GPU": gpu_arg.upper(), "H3_GPU_PROFILE": expected_profile}, env_calls)

        with patch.dict(os.environ, {"H3_MODAL_GPU": "T4"}, clear=False):
            ns = {"__file__": str(path), "modal": SimpleNamespace(is_local=lambda: True)}
            header = []
            for node in tree.body:
                if isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names):
                    continue
                header.append(node)
                if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
                    break
            with self.assertRaisesRegex(ValueError, "H3_MODAL_GPU must be one of"):
                exec(compile(ast.Module(body=header, type_ignores=[]), str(path), "exec"), ns)


class ModalLifecycleTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "modal_h3.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = {node.name: node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        service = nodes["H3Service"]
        self.hooks = {
            method.name: ast.literal_eval(method.decorator_list[0].keywords[0].value)
            for method in service.body if isinstance(method, ast.FunctionDef)
            and method.name in {"start", "check_services"}
        }
        self.preloaded_hooks = {
            method.name: method.decorator_list[0].keywords[0].value.value
            for method in nodes["PreloadedService"].body if isinstance(method, ast.FunctionDef)
            and method.name in {"start", "resume"}
        }
        self.assertNotIn("H3StudioUIService", nodes)
        workshop_fn = nodes["workshop"]
        self.workshop_fn_kwargs = {
            kw.arg: kw.value
            for dec in workshop_fn.decorator_list
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "function"
            for kw in dec.keywords
        }
        self.workshop_serve_kwargs = {
            kw.arg: kw.value
            for dec in workshop_fn.decorator_list
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "web_server"
            for kw in dec.keywords
        }
        # Execute the real lifecycle bodies without SDK decoration or image builds.
        body = [nodes[name] for name in (
            "start_comfy", "gradio_env", "cpu_studio_env", "publish_gradio", "wait_for_preload",
            "workshop", "H3Service", "PreloadedService",
        )]
        for node in body:
            node.decorator_list = []
            for method in getattr(node, "body", ()):
                if isinstance(method, ast.FunctionDef):
                    method.decorator_list = []
        self.calls = Mock()
        self.comfy = Mock(name="comfy_process")
        self.gradio = Mock(name="gradio_process")
        self.calls.launch.side_effect = [self.comfy, self.gradio]
        self.calls.sync.return_value = ["workflow.json"]
        self.env = {
            "Path": Path,
            "ROOT": PurePosixPath("/opt/h3"),
            "DATA": PurePosixPath("/data"),
            "COMFY": PurePosixPath("/opt/h3/ComfyUI"),
            "UI": PurePosixPath("/opt/h3/gradio_app.py"),
            "COMFY_PORT": 8188,
            "UI_PORT": 7860,
            "os": SimpleNamespace(getenv=Mock(return_value=None), environ={}),
            "print": Mock(),
            "subprocess": SimpleNamespace(
                Popen=self.calls.launch, PIPE="pipe", TimeoutExpired=subprocess.TimeoutExpired,
            ),
            "prepare_runtime_models": self.calls.prepare,
            "sync_ltx25_workflows": self.calls.sync,
            "service_env": Mock(return_value={}),
            "wait_for_service": self.calls.ready,
            "wait_for_comfy_frontend": self.calls.frontend,
            "volume": SimpleNamespace(commit=self.calls.commit),
            "time": time,
            "SNAPSHOT_READY": PurePosixPath("/tmp/h3-snapshot-preload-ready"),
            "PRELOAD_TIMEOUT": 60,
        }
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), self.env)
        self.service = self.env["H3Service"]()

    def preloaded(self, target="video"):
        self.env["wait_for_preload"] = self.calls.preload
        service = type("Preloaded", (self.env["PreloadedService"],), {"preload": target})()
        return service

    def test_snapshot_captures_comfy_without_workspace_state(self):
        self.assertEqual(self.hooks, {"start": True, "check_services": False})
        self.service.start()
        self.assertEqual([call[0] for call in self.calls.mock_calls], [
            "prepare", "sync", "launch", "ready",
        ])
        checks = self.calls.ready.call_args_list
        self.assertEqual(checks[0].args, ("http://127.0.0.1:8188/system_stats", self.comfy))
        self.assertIs(self.service.comfy_process, self.comfy)
        self.assertFalse(hasattr(self.service, "gradio_process"))

    def test_restore_launches_gradio_and_commits_before_endpoint(self):
        self.service.start()
        self.calls.reset_mock()
        self.service.check_services()
        self.assertIsNone(self.service.serve())
        self.assertEqual([call[0] for call in self.calls.mock_calls], [
            "ready", "launch", "ready", "commit", "frontend",
        ])
        checks = self.calls.ready.call_args_list
        self.assertIs(checks[0].args[1], self.comfy)
        self.assertIs(checks[1].args[1], self.gradio)
        self.assertEqual(self.calls.launch.call_args.args, (["python", "-u", "/opt/h3/gradio_app.py"],))
        self.assertEqual(self.calls.launch.call_args.kwargs["env"]["GRADIO_SERVER_PORT"], "7860")
        self.assertIs(self.service.gradio_process, self.gradio)
        self.calls.prepare.assert_not_called()

    def test_comfy_start_failure_does_not_launch_gradio(self):
        self.calls.ready.side_effect = RuntimeError("ComfyUI exited")
        with self.assertRaisesRegex(RuntimeError, "ComfyUI exited"):
            self.service.start()
        self.calls.launch.assert_called_once()
        self.calls.frontend.assert_not_called()

    def test_restore_health_failure_prevents_successful_enter(self):
        self.service.start()
        self.calls.reset_mock()
        self.calls.ready.side_effect = [None, RuntimeError("Gradio exited")]
        with self.assertRaisesRegex(RuntimeError, "Gradio exited"):
            self.service.check_services()
        self.calls.launch.assert_called_once()
        self.calls.commit.assert_not_called()
        self.calls.frontend.assert_not_called()
        self.calls.prepare.assert_not_called()

    def test_restored_comfy_failure_does_not_launch_gradio(self):
        self.service.start()
        self.calls.reset_mock()
        self.calls.ready.side_effect = RuntimeError("ComfyUI exited")
        with self.assertRaisesRegex(RuntimeError, "ComfyUI exited"):
            self.service.check_services()
        self.calls.launch.assert_not_called()
        self.calls.commit.assert_not_called()

    def test_restore_initializes_missing_workspace_before_media_queries(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "h3-workspace"
            self.service.start()
            self.assertFalse(root.exists())
            stores = []

            def launch_gradio(*args, **kwargs):
                stores.append(WorkspaceStore(root))
                return self.gradio

            self.calls.launch.side_effect = launch_gradio
            self.service.check_services()
            store, = stores
            self.assertTrue(store.database.is_file())
            self.assertEqual(store.catalog_page(kind="Image"), ([], 0))
            path = Path(directory) / "historical.png"
            path.write_bytes(b"historical media")
            store.index_assets([(path, "Image", {"_media": {"registered_ns": 1}})])
            rows, total = store.catalog_page(kind="Image")
            self.assertEqual(total, 1)
            self.assertEqual(rows[0]["path"], str(path))
            self.calls.commit.assert_called_once()

    def test_restore_reads_workspace_created_after_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "h3-workspace"
            self.service.start()
            # Model a workspace committed by a serving container after the
            # ComfyUI snapshot was captured, then mounted on a new container.
            existing = WorkspaceStore(root)
            token = existing.issue_owner()
            path = Path(directory) / "existing.png"
            path.write_bytes(b"existing media")
            existing.index_assets([(path, "Image", {"_media": {"registered_ns": 1}})])
            asset = existing.catalog_page(kind="Image")[0][0]
            existing.annotate(asset["id"], tags=["saved"], favorite=True)
            stores = []

            def launch_gradio(*args, **kwargs):
                stores.append(WorkspaceStore(root))
                return self.gradio

            self.calls.launch.side_effect = launch_gradio
            self.service.check_services()
            store, = stores
            self.assertEqual(store.verify_owner(token), existing.verify_owner(token))
            restored = store.catalog_page(kind="Image", favorite=True)[0][0]
            self.assertEqual(restored["tags"], ["saved"])
            self.assertTrue(restored["favorite"])

    def test_preloaded_snapshot_loads_models_before_capture(self):
        self.assertEqual(self.preloaded_hooks, {"start": True, "resume": False})
        service = self.preloaded("soundstage")
        service.start()
        self.assertEqual([call[0] for call in self.calls.mock_calls], [
            "prepare", "sync", "launch", "ready", "launch", "preload", "commit",
        ])
        launch = self.calls.launch.call_args
        self.assertEqual(launch.args, (["python", "-u", "/opt/h3/gradio_app.py"],))
        self.assertEqual(launch.kwargs["stdin"], "pipe")
        self.assertEqual(launch.kwargs["env"]["H3_SNAPSHOT_PRELOAD"], "soundstage")
        self.assertEqual(launch.kwargs["env"]["H3_SNAPSHOT_READY_FILE"], "/tmp/h3-snapshot-preload-ready")
        self.assertIs(self.calls.preload.call_args.args[0], self.gradio)
        self.gradio.stdin.write.assert_not_called()

    def test_preloaded_restore_starts_ui_without_relaunching(self):
        service = self.preloaded()
        service.start()
        self.calls.reset_mock()
        service.resume()
        self.assertEqual([call[0] for call in self.calls.mock_calls], [
            "ready", "ready", "commit", "frontend",
        ])
        self.gradio.stdin.write.assert_called_once_with(b"serve\n")
        self.assertIs(self.calls.ready.call_args_list[1].args[1], self.gradio)
        self.calls.launch.assert_not_called()
        self.calls.prepare.assert_not_called()

    def test_preloaded_restore_waits_for_comfy_before_ui(self):
        service = self.preloaded()
        service.start()
        self.calls.reset_mock()
        self.calls.ready.side_effect = RuntimeError("ComfyUI exited")
        with self.assertRaisesRegex(RuntimeError, "ComfyUI exited"):
            service.resume()
        self.gradio.stdin.write.assert_not_called()
        self.calls.commit.assert_not_called()

    def test_preload_exit_fails_the_snapshot(self):
        process = Mock(poll=Mock(return_value=3), returncode=3)
        with self.assertRaisesRegex(RuntimeError, "exited before its models loaded: 3"):
            self.env["wait_for_preload"](process, timeout=5, label="video preload")

    def test_workshop_decorator_uses_cpu_image_without_gpu_or_snapshots(self):
        self.assertEqual(self.workshop_fn_kwargs["image"].id, "console_image")
        self.assertEqual(ast.literal_eval(self.workshop_fn_kwargs["max_containers"]), 1)
        for forbidden in ("gpu", "cpu", "memory", "min_containers", "enable_memory_snapshot", "experimental_options"):
            self.assertNotIn(forbidden, self.workshop_fn_kwargs)
        self.assertEqual(ast.literal_eval(self.workshop_serve_kwargs["label"]), "workshop")

    def test_workshop_entrypoint_prepares_models_and_launches_cpu_studio(self):
        import sys
        from unittest.mock import patch

        serve_mock = Mock()
        fake_workshop = SimpleNamespace(serve=serve_mock)
        self.env["service_env"].return_value = {"H3_WORKSPACE_DIR": "/data/h3-workspace"}
        with patch.dict(sys.modules, {"h3_workshop": fake_workshop}):
            self.env["workshop"]()
        self.calls.prepare.assert_called_once_with()
        self.calls.launch.assert_not_called()
        self.assertEqual(self.env["os"].environ["H3_CPU_ONLY"], "1")
        self.assertEqual(self.env["os"].environ["GRADIO_SERVER_NAME"], "0.0.0.0")
        self.assertEqual(self.env["os"].environ["GRADIO_SERVER_PORT"], "7860")
        serve_mock.assert_called_once_with(
            Path(PurePosixPath("/data")),
            self.env["volume"],
            port=7860,
            script_dir=Path(PurePosixPath("/opt/h3")),
        )

    def test_start_comfy_attention_flag_and_log_follow_dense_backend(self):
        for profile, dense, expected_flag, expected_label in (
            ("default", "comfy-kitchen", "--use-ck-attention", "Comfy Kitchen"),
            ("a100", "pytorch", "--use-pytorch-cross-attention", "PyTorch"),
            ("h100", "pytorch", "--use-pytorch-cross-attention", "PyTorch"),
            ("h200", "pytorch", "--use-pytorch-cross-attention", "PyTorch"),
            ("b200", "pytorch", "--use-pytorch-cross-attention", "PyTorch"),
            ("b300", "pytorch", "--use-pytorch-cross-attention", "PyTorch"),
        ):
            self.calls.reset_mock()
            self.calls.launch.side_effect = [self.comfy]
            self.env["print"].reset_mock()
            self.env["service_env"].return_value = {
                "H3_GPU_PROFILE": profile,
                "SERVER_DENSE_ATTENTION_BACKEND": dense,
            }
            self.env["start_comfy"]()
            cmd = self.calls.launch.call_args.args[0]
            self.assertIn(expected_flag, cmd, profile)
            logged = "\n".join(str(call.args[0]) for call in self.env["print"].call_args_list if call.args)
            self.assertIn(f"GPU profile: {profile}; dense/fallback attention: {expected_label}", logged)

    def test_service_env_sets_attention_backends_per_gpu_profile(self):
        import os
        from unittest.mock import patch

        path = Path(__file__).resolve().parents[1] / "modal_h3.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "service_env")
        ns = {
            "os": os,
            "COMFY": PurePosixPath("/opt/h3/ComfyUI"),
            "COMFY_PORT": 8188,
            "CONFIG": PurePosixPath("/data/h3_models.json"),
            "OUTPUT": PurePosixPath("/data/output"),
            "DATA": PurePosixPath("/data"),
            "MODELS": PurePosixPath("/data/models"),
            "VOL": "minimax-h3-data",
            "SGLANG_OMNI_VENV": PurePosixPath("/opt/h3/sglang-omni-venv"),
            "DRAMA3_SGLANG_VENV": PurePosixPath("/opt/h3/sglang-omni-venv"),
            "DRAMA3_SGLANG_DATA": PurePosixPath("/data/drama3-serving"),
            "AUDIO_TOOLS_VENV": PurePosixPath("/opt/h3/audio-tools-venv"),
            "DUB_TOOLS_VENV": PurePosixPath("/opt/h3/dub-tools-venv"),
            "MOSS_PYTHON_VENV": PurePosixPath("/opt/h3/moss-python-venv"),
            "COHERE_TRANSCRIBE_VENV": PurePosixPath("/opt/h3/cohere-transcribe-venv"),
            "DIARIZATION_VENV": PurePosixPath("/opt/h3/diarization-venv"),
            "LIP_SYNC_VENV": PurePosixPath("/opt/h3/lip-sync-venv"),
            "KANDINSKY_IMAGESR_VENV": PurePosixPath("/opt/h3/kandinsky-imagesr-venv"),
            "UNLIMITED_SVG_VENV": PurePosixPath("/opt/h3/unlimited-svg-venv"),
            "VIDU_S3_VENV": PurePosixPath("/opt/h3/vidu-s3-venv"),
            "NEMOTRON_VENV": PurePosixPath("/opt/h3/nemotron-venv"),
            "NEMOTRON_DATA": PurePosixPath("/data/nemotron-serving"),
            "VLLM_OMNI_VENV": PurePosixPath("/opt/h3/vllm-omni-venv"),
            "BREEZE_OMNI_VENV": PurePosixPath("/opt/h3/vllm-omni-venv"),
            "BREEZE_OMNI_DATA": PurePosixPath("/data/breeze-serving"),
            "HARU_SERVING_DATA": PurePosixPath("/data/haru-serving"),
            "BASALT_DIR": PurePosixPath("/opt/h3/basalt"),
            "BASALT_DATA": PurePosixPath("/data/basalt-serving"),
            "GPT_IMAGE_SECRET_ENVS": (),
        }
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
        for profile in ("default", "", "unknown", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=False):
                env = ns["service_env"]()
            if profile in {"default", "", "unknown"}:
                self.assertEqual(env["SERVER_ATTENTION_BACKEND"], "sol", profile)
                self.assertEqual(env["SERVER_DENSE_ATTENTION_BACKEND"], "comfy-kitchen", profile)
            else:
                self.assertEqual(env["SERVER_ATTENTION_BACKEND"], "sla", profile)
                self.assertEqual(env["SERVER_DENSE_ATTENTION_BACKEND"], "pytorch", profile)
            self.assertEqual(env["H3_SGLANG_OMNI_VENV"], "/opt/h3/sglang-omni-venv")
            self.assertEqual(env["H3_DRAMA3_SGLANG_VENV"], "/opt/h3/sglang-omni-venv")
            self.assertEqual(env["H3_VLLM_OMNI_VENV"], "/opt/h3/vllm-omni-venv")
            self.assertEqual(env["H3_BREEZE_OMNI_VENV"], "/opt/h3/vllm-omni-venv")
            self.assertEqual(env["H3_PODCAST_HARU_VENV"], "/opt/h3/vllm-omni-venv")
            self.assertEqual(env["H3_PODCAST_HARU_DATA"], "/data/haru-serving")
            self.assertEqual(env["H3_COHERE_TRANSCRIBE_VENV"], "/opt/h3/cohere-transcribe-venv")
            self.assertEqual(env["H3_DIARIZATION_VENV"], "/opt/h3/diarization-venv")
            self.assertEqual(env["H3_VIDU_S3_VENV"], "/opt/h3/vidu-s3-venv")


if __name__ == "__main__":
    unittest.main()
