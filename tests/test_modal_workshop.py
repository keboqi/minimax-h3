"""Verify the minimal CPU Workshop Modal deploy script without allocating a container."""
import ast
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "modal_workshop.py"


class ModalWorkshopDeployTests(unittest.TestCase):
    def _exec_module(self, *, local: bool = True, env: dict[str, str] | None = None, requirements=None):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        image = Mock()
        for method in ("entrypoint", "apt_install", "env", "uv_pip_install", "run_commands",
                       "add_local_file", "add_local_dir", "run_function"):
            getattr(image, method).return_value = image

        from_registry = Mock(side_effect=AssertionError("minimal workshop must not use from_registry"))
        debian_slim = Mock(return_value=image)
        volume = Mock(name="volume")
        secret_from_name = Mock(side_effect=lambda name: SimpleNamespace(name=name))
        app = Mock(name="app")
        app.function.return_value = lambda fn: fn

        fake_modal = SimpleNamespace(
            is_local=lambda: local,
            Image=SimpleNamespace(debian_slim=debian_slim, from_registry=from_registry),
            Volume=SimpleNamespace(from_name=Mock(return_value=volume)),
            Secret=SimpleNamespace(from_name=secret_from_name),
            App=Mock(return_value=app),
            concurrent=lambda **kwargs: (lambda fn: fn),
            web_server=lambda *args, **kwargs: (lambda fn: fn),
        )

        body = [
            node for node in tree.body
            if not (isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names))
        ]
        namespace = {"__file__": str(SCRIPT), "modal": fake_modal}
        patch_modules = {}
        if requirements is not None:
            patch_modules["h3_workshop_requirements"] = SimpleNamespace(
                WORKSHOP_MINIMAL_REQUIREMENTS=requirements
            )
        elif not local:
            patch_modules["h3_workshop_requirements"] = None

        with (
            patch.dict(os.environ, env or {}, clear=False),
            patch.dict(sys.modules, patch_modules),
            patch.object(sys, "path", list(sys.path)),
        ):
            for key in (
                "H3_MODAL_HF_SECRET",
                "H3_MODAL_WORKSHOP_MIN_CONTAINERS",
                "H3_MODAL_TAILSCALE_PERSISTENT",
                "H3_MODAL_TAILSCALE_SECRET",
                "H3_MODAL_WORKSHOP_TAILSCALE_SECRET",
                "H3_TAILSCALE_WORKSHOP_HOSTNAME",
                "H3_TAILSCALE_WORKSHOP_EXIT_NODE",
            ):
                if not env or key not in env:
                    os.environ.pop(key, None)
            exec(compile(ast.Module(body=body, type_ignores=[]), str(SCRIPT), "exec"), namespace)
        return namespace, fake_modal, image, debian_slim

    def test_minimal_image_installs_ffmpeg_and_tailscale_and_skips_playwright(self):
        ns, fake_modal, image, debian_slim = self._exec_module(
            local=True,
            requirements=("gradio==6.31.0", "requests>=2.32"),
        )
        debian_slim.assert_called_once_with(python_version="3.12")
        self.assertEqual(
            [call.args for call in image.apt_install.call_args_list],
            [("ffmpeg",), ("curl", "ca-certificates")],
        )
        image.uv_pip_install.assert_called_once_with("gradio==6.31.0", "requests>=2.32")
        install, verify = image.run_commands.call_args.args
        self.assertIn("--retry 3", install)
        self.assertIn("https://tailscale.com/install.sh -o /tmp/h3-tailscale.sh && sh", install)
        self.assertEqual(verify, "tailscale version")
        image.run_function.assert_not_called()
        self.assertEqual(ns["APP"], "minimax-h3-workshop")
        self.assertEqual(ns["VOL"], "minimax-h3-data")
        self.assertEqual(ns["LABEL"], "workshop-cpu")
        self.assertEqual(ns["MIN_CONTAINERS"], 1)
        self.assertTrue(ns["PERSISTENT_WORKSHOP"])
        self.assertEqual(ns["TAILSCALE_HOSTNAME"], "persistent")
        self.assertTrue(ns["TAILSCALE_EXIT_NODE"])
        self.assertEqual(ns["HF_SECRET_NAME"], "custom-secret")
        fake_modal.Secret.from_name.assert_called_once_with("custom-secret")
        self.assertEqual(len(ns["secrets"]), 1)
        image_env = image.env.call_args.args[0]
        self.assertEqual(image_env["H3_MODAL_TAILSCALE_PERSISTENT"], "1")
        self.assertEqual(image_env["H3_TAILSCALE_WORKSHOP_HOSTNAME"], "persistent")
        self.assertEqual(image_env["H3_TAILSCALE_WORKSHOP_EXIT_NODE"], "1")

    def test_can_disable_persistent_tailscale_install(self):
        ns, _modal, image, _debian_slim = self._exec_module(
            local=True,
            env={"H3_MODAL_TAILSCALE_PERSISTENT": "0", "H3_MODAL_WORKSHOP_MIN_CONTAINERS": "0"},
            requirements=("gradio==6.31.0",),
        )
        image.apt_install.assert_called_once_with("ffmpeg")
        image.run_commands.assert_not_called()
        self.assertFalse(ns["PERSISTENT_WORKSHOP"])
        self.assertEqual(ns["MIN_CONTAINERS"], 0)

    def test_minimal_requirements_exclude_playwright_and_video_downloaders(self):
        from h3_workshop_requirements import WORKSHOP_MINIMAL_REQUIREMENTS

        joined = " ".join(WORKSHOP_MINIMAL_REQUIREMENTS).lower()
        for excluded in ("playwright", "yt-dlp", "deno"):
            self.assertNotIn(excluded, joined)
        for required in (
            "gradio==",
            "huggingface-hub",
            "requests",
            "json-repair",
            "openai",
            "websocket-client",
            "aiohttp",
            "wsproto==",
        ):
            self.assertIn(required, joined)

    def test_mounts_are_runtime_only_and_deduplicated(self):
        _ns, _modal, image, _debian_slim = self._exec_module(local=True)
        file_mounts = [call for call in image.mock_calls if call[0] == "add_local_file"]
        dir_mounts = [call for call in image.mock_calls if call[0] == "add_local_dir"]
        remote_files = [call.kwargs["remote_path"] for call in file_mounts]
        remote_dirs = [call.kwargs["remote_path"] for call in dir_mounts]
        self.assertEqual(len(remote_files), len(set(remote_files)))
        self.assertEqual(len(remote_dirs), len(set(remote_dirs)))
        self.assertTrue(all(call.kwargs["copy"] is False for call in (*file_mounts, *dir_mounts)))
        self.assertIn("/opt/h3/h3_workshop.py", remote_files)
        self.assertIn("/opt/h3/h3_models.py", remote_files)
        self.assertEqual(set(remote_dirs), {"/opt/h3/h3_app", "/opt/h3/h3_ui", "/opt/h3/prompts"})

    def test_remote_import_does_not_require_workshop_requirements_module(self):
        _ns, _modal, image, _debian_slim = self._exec_module(local=False)
        image.uv_pip_install.assert_not_called()
        image.add_local_file.assert_not_called()
        image.add_local_dir.assert_not_called()

    def test_tailscale_image_preserves_dependency_configuration_at_runtime(self):
        config = {"H3_MODAL_TAILSCALE_SECRET": "prism-tailnet", "H3_MODAL_TAILSCALE_PERSISTENT": "1"}
        local, _modal, image, _debian_slim = self._exec_module(local=True, env=config)
        image_env = image.env.call_args.args[0]
        remote, _modal, _image, _debian_slim = self._exec_module(local=False, env=image_env)
        self.assertEqual([secret.name for secret in local["secrets"]], [secret.name for secret in remote["secrets"]])
        self.assertTrue(remote["PERSISTENT_WORKSHOP"])
        self.assertEqual(remote["TAILSCALE_HOSTNAME"], "persistent")
        self.assertTrue(remote["TAILSCALE_EXIT_NODE"])

        custom_local, _modal, custom_image, _debian_slim = self._exec_module(
            local=True,
            env={
                "H3_TAILSCALE_WORKSHOP_HOSTNAME": "workshop-east",
                "H3_TAILSCALE_WORKSHOP_EXIT_NODE": "0",
            },
        )
        custom_env = custom_image.env.call_args.args[0]
        custom_remote, _modal, _image, _debian_slim = self._exec_module(local=False, env=custom_env)
        self.assertEqual(custom_local["TAILSCALE_HOSTNAME"], "workshop-east")
        self.assertFalse(custom_local["TAILSCALE_EXIT_NODE"])
        self.assertEqual(custom_remote["TAILSCALE_HOSTNAME"], "workshop-east")
        self.assertFalse(custom_remote["TAILSCALE_EXIT_NODE"])

    def test_tailscale_workshop_secret_alias_and_persistent_without_separate_secret(self):
        local, _modal, image, _debian_slim = self._exec_module(
            local=True,
            env={
                "H3_MODAL_WORKSHOP_TAILSCALE_SECRET": "workshop-tailnet",
                "H3_MODAL_TAILSCALE_PERSISTENT": "1",
            },
        )
        self.assertEqual([secret.name for secret in local["secrets"]], ["custom-secret", "workshop-tailnet"])
        image_env = image.env.call_args.args[0]
        remote, _modal, _image, _debian_slim = self._exec_module(local=False, env=image_env)
        self.assertEqual([secret.name for secret in remote["secrets"]], ["custom-secret", "workshop-tailnet"])
        self.assertTrue(remote["PERSISTENT_WORKSHOP"])

        # Setting H3_MODAL_TAILSCALE_PERSISTENT=1 alone still installs Tailscale (e.g. key in custom-secret).
        local_only_persistent, _modal, image_p, _debian_slim = self._exec_module(
            local=True,
            env={"H3_MODAL_TAILSCALE_PERSISTENT": "1"},
        )
        self.assertEqual([secret.name for secret in local_only_persistent["secrets"]], ["custom-secret"])
        image_p.run_commands.assert_called_once()
        remote_p, _modal, _image, _debian_slim = self._exec_module(local=False, env=image_p.env.call_args.args[0])
        self.assertTrue(remote_p["PERSISTENT_WORKSHOP"])

        # Same secret name as HF_SECRET_NAME is not attached twice.
        dedup, _modal, _image, _debian_slim = self._exec_module(
            local=True,
            env={"H3_MODAL_TAILSCALE_SECRET": "custom-secret"},
        )
        self.assertEqual([secret.name for secret in dedup["secrets"]], ["custom-secret"])

    def test_secret_defaults_to_custom_secret_and_supports_override_or_opt_out(self):
        ns, fake_modal, _image, _debian_slim = self._exec_module(local=True)
        fake_modal.Secret.from_name.assert_called_once_with("custom-secret")
        self.assertEqual(len(ns["secrets"]), 1)

        ns, fake_modal, _image, _debian_slim = self._exec_module(
            local=True,
            env={"H3_MODAL_HF_SECRET": "other-secret"},
        )
        fake_modal.Secret.from_name.assert_called_once_with("other-secret")
        self.assertEqual(len(ns["secrets"]), 1)

        for blank in ("", "   "):
            ns, fake_modal, _image, _debian_slim = self._exec_module(
                local=True,
                env={"H3_MODAL_HF_SECRET": blank},
            )
            fake_modal.Secret.from_name.assert_not_called()
            self.assertEqual(ns["secrets"], [])

    def test_workshop_decorator_is_cpu_only_with_min_container_and_no_snapshots(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        workshop_fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "workshop"
        )
        fn_kwargs = {
            kw.arg: kw.value
            for dec in workshop_fn.decorator_list
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "function"
            for kw in dec.keywords
        }
        self.assertEqual(ast.literal_eval(fn_kwargs["max_containers"]), 1)
        self.assertIn("min_containers", fn_kwargs)
        for forbidden in ("gpu", "cpu", "memory", "enable_memory_snapshot", "experimental_options"):
            self.assertNotIn(forbidden, fn_kwargs)
        _ns, fake_modal, _image, _debian_slim = self._exec_module(local=True)
        app_fn_kwargs = fake_modal.App.return_value.function.call_args.kwargs
        self.assertEqual(app_fn_kwargs["min_containers"], 1)
        self.assertEqual(app_fn_kwargs["max_containers"], 1)

    def test_workshop_entrypoint_prepares_models_and_serves_cpu_ui(self):
        ns, _modal, _image, _debian_slim = self._exec_module(local=True)
        serve_mock = Mock()
        prepare_mock = Mock()
        ns["prepare_runtime_models"] = prepare_mock
        with (
            patch.dict(sys.modules, {"h3_workshop": SimpleNamespace(serve=serve_mock)}),
            patch.dict(os.environ, {}, clear=False),
        ):
            ns["workshop"]()
            self.assertEqual(os.environ["H3_CPU_ONLY"], "1")
            self.assertEqual(os.environ["GRADIO_SERVER_NAME"], "0.0.0.0")
            self.assertEqual(os.environ["GRADIO_SERVER_PORT"], "7860")
            self.assertEqual(os.environ["H3_TAILSCALE_WORKSHOP_HOSTNAME"], "persistent")
            self.assertEqual(os.environ["H3_TAILSCALE_WORKSHOP_EXIT_NODE"], "1")
        prepare_mock.assert_called_once_with()
        serve_mock.assert_called_once_with(
            Path(PurePosixPath("/data")),
            ns["volume"],
            port=7860,
            script_dir=Path(PurePosixPath("/opt/h3")),
        )

    def test_local_workshop_uses_container_disk_for_projects(self):
        ns, _modal, _image, _debian_slim = self._exec_module(
            local=True, env={"H3_MODAL_WORKSHOP_LOCAL": "1"},
        )
        serve = Mock()
        ns["prepare_runtime_models"] = Mock()
        with (
            patch.dict(sys.modules, {"h3_workshop": SimpleNamespace(serve=serve)}),
            patch.dict(os.environ, {}, clear=False),
            patch("tempfile.mkdtemp", return_value="/tmp/prism-workshop-test"),
        ):
            ns["workshop"]()
        self.assertEqual(serve.call_args.kwargs["workspace_data"], Path("/tmp/prism-workshop-test"))

    def test_local_workshop_store_and_media_are_isolated(self):
        import h3_workshop

        volume = Mock()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "volume"
            local = root / "local"
            with (
                patch.dict(os.environ, {"H3_MODAL_COMMIT_VOLUME": "test-volume"}),
                patch.object(h3_workshop, "build_ui") as ui,
                patch.object(h3_workshop, "_server") as server,
                patch.object(h3_workshop, "link_studio_media") as link_media,
                patch("threading.Thread"),
            ):
                h3_workshop.serve(data, volume, port=7860, script_dir=root, workspace_data=local)
                runtime, store = ui.call_args.args[1]
                self.assertEqual(store.root, local / "h3-workspace")
                self.assertEqual(runtime.input_dir, local / "input")
                self.assertEqual(runtime.output_dir, local / "output")
                self.assertEqual(runtime.outputs_dir, local / "output")
                link_media.assert_called_once_with(runtime)
                self.assertEqual(os.environ["H3_WORKSPACE_DIR"], str(store.root))
                self.assertNotIn("H3_MODAL_COMMIT_VOLUME", os.environ)
                self.assertFalse(ui.call_args.kwargs["commit_workspace_import"])
                self.assertIsNone(server.call_args.kwargs["volume"])
                store.save_soundstage_project("private", {"title": "Test"})
            self.assertFalse((data / "h3-workspace").exists())


if __name__ == "__main__":
    unittest.main()
