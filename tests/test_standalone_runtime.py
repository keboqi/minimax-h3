"""Standalone hosts must select Python 3.12 before installing GPU dependencies."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

import h3_runtime as runtime
import setup_h3


class Version(NamedTuple):
    major: int
    minor: int


class StandaloneRuntimeTests(unittest.TestCase):
    def test_active_python312_is_reused_without_installing_anything(self):
        with (
            patch.object(runtime.sys, "version_info", Version(3, 12)),
            patch.object(runtime, "externally_managed_python", return_value=False),
            patch.object(runtime, "run") as run,
            TemporaryDirectory() as directory,
        ):
            root = Path(directory) / "h3"
            self.assertEqual(runtime.ensure_python312(root), Path(sys.executable))
            run.assert_not_called()
            self.assertFalse(root.exists())

    def test_python314_provisions_isolated312_and_keeps_host_interpreter(self):
        host_python = sys.executable
        with (
            TemporaryDirectory() as directory,
            patch.object(runtime.sys, "version_info", Version(3, 14)),
            patch.object(runtime.shutil, "which", return_value="uv"),
            patch.object(runtime, "run") as run,
            patch.object(runtime, "python_version", return_value="3.12"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            root = Path(directory) / "h3"
            selected = runtime.ensure_python312(root)
            self.assertTrue(selected.is_relative_to(root / ".venv"))
            run.assert_called_once_with("uv", "venv", "--python", "3.12", "--seed", root / ".venv")
            self.assertEqual(sys.executable, host_python)

    def test_managed312_is_reused_after_restart_without_another_install(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(runtime.sys, "version_info", Version(3, 14)),
            patch.object(runtime, "python_version", return_value="3.12"),
            patch.object(runtime, "run") as run,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            root = Path(directory)
            (root / ".venv").mkdir()
            selected = runtime.ensure_python312(root)
            self.assertTrue(selected.is_relative_to(root / ".venv"))
            run.assert_not_called()

    def test_incompatible_existing_environment_is_preserved(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(runtime.sys, "version_info", Version(3, 14)),
            patch.object(runtime, "python_version", return_value="3.14"),
            patch.object(runtime, "run") as run,
        ):
            root = Path(directory)
            existing = root / ".venv"
            existing.mkdir()
            valuable = existing / "keep.txt"
            valuable.write_text("existing installation")
            with self.assertRaisesRegex(RuntimeError, "has been preserved"):
                runtime.ensure_python312(root)
            self.assertEqual(valuable.read_text(), "existing installation")
            run.assert_not_called()

    def test_system_python312_without_uv_bootstraps_without_pip(self):
        with TemporaryDirectory() as directory:
            stdlib = Path(directory)
            (stdlib / "EXTERNALLY-MANAGED").touch()
            root = stdlib / "h3"
            cached = root / ".bootstrap/uv/uv"

            def install(*args, env=None):
                if args[0] == "sh":
                    self.assertEqual(args[1].read_bytes(), b"fixture installer")
                    self.assertEqual(env["UV_UNMANAGED_INSTALL"], str(cached.parent))
                    cached.parent.mkdir(parents=True)
                    cached.touch()

            with (
                patch.object(runtime.sys, "version_info", Version(3, 12)),
                patch.object(runtime.sys, "prefix", sys.base_prefix),
                patch.object(runtime.sysconfig, "get_path", return_value=str(stdlib)),
                patch.object(runtime, "os", SimpleNamespace(name="posix", environ=os.environ)),
                patch.object(runtime.shutil, "which", return_value=None),
                patch.object(runtime, "python_version", return_value="3.12"),
                patch.object(runtime, "urlopen", return_value=io.BytesIO(b"fixture installer")) as download,
                patch.object(runtime, "run", side_effect=install) as run,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                selected = runtime.ensure_python312(root)
                self.assertEqual(selected, root / ".venv/bin/python3")
                download.assert_called_once()
                request = download.call_args.args[0]
                self.assertIsInstance(request, Request)
                self.assertEqual(request.full_url, "https://astral.sh/uv/install.sh")
                self.assertEqual(request.get_header("User-agent"), "MiniMax-H3-Setup")
                self.assertEqual(download.call_args.kwargs, {"timeout": 60})
                self.assertEqual(run.call_count, 2)
                run.assert_called_with(str(cached), "venv", "--python", "3.12", "--seed", root / ".venv")
                self.assertEqual(runtime.ensure_uv(root), str(cached))
                self.assertEqual(run.call_count, 2)

    def test_failed_python_probe_is_unusable(self):
        for error in (OSError(), subprocess.TimeoutExpired("python", 15)):
            with self.subTest(error=type(error)), patch.object(runtime.subprocess, "run", side_effect=error):
                self.assertIsNone(runtime.python_version(Path("broken-python")))

    def test_direct_setup_rejects314_before_modifying_environment(self):
        with (
            patch.object(setup_h3.sys, "version_info", Version(3, 14)),
            patch.object(setup_h3.sys, "argv", ["setup_h3.py", "--skip-env"]),
            patch.object(setup_h3, "ensure_root_entrypoints") as recover,
            patch.object(setup_h3, "install_environment") as install,
            contextlib.redirect_stderr(io.StringIO()) as error,
            self.assertRaises(SystemExit) as stopped,
        ):
            setup_h3.main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("requires Python 3.12", error.getvalue())
        self.assertIn("bash run_h3.sh", error.getvalue())
        recover.assert_not_called()
        install.assert_not_called()

    def test_load_standalone_dotenv_loads_all_except_tailscale_persistent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "\n".join([
                    "# comment",
                    "gemini_api_key=gem-secret",
                    'OPENAI_API_KEY="oa-secret" # inline comment',
                    "export HF_TOKEN='hf_abc123'",
                    "EMPTY_PLACEHOLDER=",
                    "tailscale_client=tskey-client",
                    "tailscale_persistent=tskey-persistent",
                    "TAILSCALE_PERSISTENT=tskey-persistent-upper",
                    "EXISTING_VAR=from-dotenv",
                ]),
                encoding="utf-8",
            )
            loaded = runtime.load_standalone_dotenv(
                root,
                env={"EXISTING_VAR": "from-shell", "HF_TOKEN": ""},
            )
            self.assertEqual(
                loaded,
                {
                    "GEMINI_API_KEY": "gem-secret",
                    "OPENAI_API_KEY": "oa-secret",
                    "HF_TOKEN": "hf_abc123",
                    "TAILSCALE_CLIENT": "tskey-client",
                },
            )
            self.assertNotIn("EMPTY_PLACEHOLDER", loaded)
            self.assertNotIn("TAILSCALE_PERSISTENT", loaded)
            self.assertNotIn("tailscale_persistent", loaded)

            target_env = {"EXISTING_VAR": "from-shell", "HF_TOKEN": ""}
            applied = runtime.apply_standalone_dotenv(root, env=target_env)
            self.assertEqual(applied["HF_TOKEN"], "hf_abc123")
            self.assertEqual(target_env["HF_TOKEN"], "hf_abc123")
            self.assertEqual(target_env["EXISTING_VAR"], "from-shell")

    def test_run_h3_loads_dotenv_before_gpu_probe(self):
        launcher = (Path(__file__).resolve().parents[1] / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn("--print-dotenv-env", launcher)
        self.assertLess(launcher.index("--print-dotenv-env"), launcher.index("h3_gpu.py"))

    def test_run_h3_ensures_tailscale_before_workshop_and_studio(self):
        launcher = (Path(__file__).resolve().parents[1] / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn("ensure_tailscale()", launcher)
        self.assertIn("https://tailscale.com/install.sh", launcher)
        self.assertLess(launcher.index("ensure_ffmpeg\nensure_tailscale"), launcher.index('[[ "$APP" == "workshop" ]] && run_workshop'))

    def test_run_h3_ensures_python_headers_for_studio_triton_builds(self):
        launcher = (Path(__file__).resolve().parents[1] / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn("ensure_python_headers()", launcher)
        self.assertIn("Python.h", launcher)
        self.assertIn("APT_UPDATED=0", launcher)
        self.assertIn('H3_CACHE_BASE="$INSTALL_DIR/.cache/$H3_GPU_PROFILE"', launcher)
        self.assertIn('export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$H3_CACHE_BASE/triton}"', launcher)
        self.assertIn('export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$H3_CACHE_BASE/torchinductor}"', launcher)
        self.assertIn('export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$H3_CACHE_BASE/cuda}"', launcher)
        self.assertIn('export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-2147483648}"', launcher)
        self.assertIn('export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"', launcher)
        self.assertLess(
            launcher.index('[[ "$APP" == "workshop" ]] && run_workshop'),
            launcher.index("\nensure_python_headers\n"),
        )

    def test_tailscale_find_binary_falls_back_to_sbin(self):
        from h3_app.project_transfer import tailscale

        def fake_which(name: str, path: str | None = None):
            if path is None:
                return None
            if name == "tailscaled" and "/usr/sbin" in path:
                return "/usr/sbin/tailscaled"
            return None

        with patch.object(tailscale.shutil, "which", side_effect=fake_which):
            self.assertEqual(tailscale._find_binary("tailscaled"), "/usr/sbin/tailscaled")
            self.assertIsNone(tailscale._find_binary("tailscale"))

    def test_tailscale_persisted_state_waits_for_running_without_reusing_auth_key(self):
        from h3_app.project_transfer import tailscale

        with TemporaryDirectory() as directory:
            state = Path(directory) / "tailscale-workshop.state"
            state.write_text('{"_current-profile": "1"}', encoding="utf-8")

            proc = Mock()
            proc.poll.return_value = None

            def fake_popen(cmd, **kwargs):
                sock = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--socket=")))
                sock.write_text("", encoding="utf-8")
                return proc

            statuses = [
                {"BackendState": "NoState"},
                {"BackendState": "Starting"},
                {"BackendState": "Running"},
            ]
            with (
                patch.object(tailscale, "_find_binary", side_effect=lambda name: f"/usr/bin/{name}"),
                patch.object(tailscale.subprocess, "Popen", side_effect=fake_popen),
                patch.object(tailscale.Tailscale, "status", side_effect=statuses),
                patch.object(tailscale.Tailscale, "run") as run_mock,
                patch.object(tailscale.time, "sleep"),
            ):
                conn = tailscale.Tailscale("tskey-auth-invalidated-single-use", state=state)
                try:
                    run_mock.assert_not_called()
                finally:
                    conn.close()

    def test_tailscale_persisted_state_resumes_stopped_node_without_auth_key(self):
        from h3_app.project_transfer import tailscale

        with TemporaryDirectory() as directory:
            state = Path(directory) / "tailscale-workshop.state"
            state.write_text('{"_current-profile": "1"}', encoding="utf-8")

            proc = Mock()
            proc.poll.return_value = None

            def fake_popen(cmd, **kwargs):
                sock = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--socket=")))
                sock.write_text("", encoding="utf-8")
                return proc

            statuses = [
                {"BackendState": "Stopped"},
                {"BackendState": "Running"},
            ]
            with (
                patch.object(tailscale, "_find_binary", side_effect=lambda name: f"/usr/bin/{name}"),
                patch.object(tailscale.subprocess, "Popen", side_effect=fake_popen),
                patch.object(tailscale.Tailscale, "status", side_effect=statuses),
                patch.object(tailscale.Tailscale, "run") as run_mock,
                patch.object(tailscale.time, "sleep"),
            ):
                conn = tailscale.Tailscale("tskey-auth-invalidated-single-use", state=state)
                try:
                    run_mock.assert_called_once_with("up", "--accept-dns=false", "--timeout=12s", timeout=15)
                finally:
                    conn.close()

    def test_tailscale_needs_login_enrolls_with_auth_key(self):
        from h3_app.project_transfer import tailscale

        with TemporaryDirectory() as directory:
            state = Path(directory) / "tailscale-workshop.state"
            proc = Mock()
            proc.poll.return_value = None

            def fake_popen(cmd, **kwargs):
                sock = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--socket=")))
                sock.write_text("", encoding="utf-8")
                return proc

            with (
                patch.object(tailscale, "_find_binary", side_effect=lambda name: f"/usr/bin/{name}"),
                patch.object(tailscale.subprocess, "Popen", side_effect=fake_popen),
                patch.object(tailscale.Tailscale, "status", return_value={"BackendState": "NeedsLogin"}),
                patch.object(tailscale.Tailscale, "run") as run_mock,
                patch.object(tailscale.time, "sleep"),
            ):
                conn = tailscale.Tailscale("tskey-auth-fresh", state=state)
                try:
                    run_mock.assert_called_once()
                    args = run_mock.call_args.args
                    self.assertEqual(args[0], "up")
                    self.assertTrue(args[1].startswith("--auth-key=file:"))
                    self.assertIn("--accept-dns=false", args)
                finally:
                    conn.close()

    def test_start_workshop_reconnects_from_saved_state_even_without_env_key(self):
        from h3_app.project_transfer import tailscale

        with TemporaryDirectory() as directory:
            state = Path(directory) / "tailscale-workshop.state"
            state.write_text('{"_current-profile": "1"}', encoding="utf-8")
            fake_conn = Mock()
            fake_server = Mock()
            on_ready = Mock()

            class SyncThread:
                def __init__(self, target, **_kwargs):
                    self._target = target

                def start(self):
                    self._target()

            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(tailscale, "Tailscale", return_value=fake_conn) as ts_cls,
                patch("threading.Thread", SyncThread),
                patch("uvicorn.Server", return_value=fake_server),
            ):
                os.environ.pop("tailscale_persistent", None)
                os.environ.pop("TAILSCALE_PERSISTENT", None)
                os.environ.pop("H3_TAILSCALE_WORKSHOP_HOSTNAME", None)
                os.environ.pop("H3_TAILSCALE_WORKSHOP_EXIT_NODE", None)
                tailscale.start_workshop(object(), state, on_ready=on_ready)

            ts_cls.assert_called_once_with("", state=state)
            fake_conn.serve.assert_called_once()
            on_ready.assert_called_once()
            fake_server.run.assert_called_once()
            fake_conn.close.assert_called_once()

    def test_tailscale_applies_hostname_and_exit_node_on_enroll_and_running_state(self):
        from h3_app.project_transfer import tailscale

        with TemporaryDirectory() as directory:
            # 1. Fresh enrollment passes --hostname and --advertise-exit-node to tailscale up.
            fresh_state = Path(directory) / "fresh.state"
            proc = Mock()
            proc.poll.return_value = None

            def fake_popen(cmd, **kwargs):
                sock = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--socket=")))
                sock.write_text("", encoding="utf-8")
                return proc

            with (
                patch.object(tailscale, "_find_binary", side_effect=lambda name: f"/usr/bin/{name}"),
                patch.object(tailscale.subprocess, "Popen", side_effect=fake_popen),
                patch.object(tailscale.Tailscale, "status", return_value={"BackendState": "NeedsLogin"}),
                patch.object(tailscale.Tailscale, "run") as run_mock,
                patch.object(tailscale.time, "sleep"),
            ):
                conn = tailscale.Tailscale(
                    "tskey-auth-fresh",
                    state=fresh_state,
                    hostname="persistent",
                    advertise_exit_node=True,
                )
                try:
                    run_mock.assert_called_once()
                    args = run_mock.call_args.args
                    self.assertEqual(args[0], "up")
                    self.assertTrue(args[1].startswith("--auth-key=file:"))
                    self.assertIn("--accept-dns=false", args)
                    self.assertIn("--hostname=persistent", args)
                    self.assertIn("--advertise-exit-node", args)
                finally:
                    conn.close()

            # 2. Already-running persisted node updates hostname and exit node via tailscale set.
            saved_state = Path(directory) / "saved.state"
            saved_state.write_text('{"_current-profile": "1"}', encoding="utf-8")
            with (
                patch.object(tailscale, "_find_binary", side_effect=lambda name: f"/usr/bin/{name}"),
                patch.object(tailscale.subprocess, "Popen", side_effect=fake_popen),
                patch.object(tailscale.Tailscale, "status", return_value={"BackendState": "Running"}),
                patch.object(tailscale.Tailscale, "run") as run_mock,
                patch.object(tailscale.time, "sleep"),
            ):
                conn = tailscale.Tailscale(
                    "tskey-auth-old",
                    state=saved_state,
                    hostname="persistent",
                    advertise_exit_node=True,
                )
                try:
                    run_mock.assert_called_once_with(
                        "set", "--hostname=persistent", "--advertise-exit-node", timeout=15,
                    )
                finally:
                    conn.close()

            # 3. Stopped persisted node passes --hostname and --advertise-exit-node to resume up.
            with (
                patch.object(tailscale, "_find_binary", side_effect=lambda name: f"/usr/bin/{name}"),
                patch.object(tailscale.subprocess, "Popen", side_effect=fake_popen),
                patch.object(
                    tailscale.Tailscale,
                    "status",
                    side_effect=[{"BackendState": "Stopped"}, {"BackendState": "Running"}],
                ),
                patch.object(tailscale.Tailscale, "run") as run_mock,
                patch.object(tailscale.time, "sleep"),
            ):
                conn = tailscale.Tailscale(
                    "tskey-auth-old",
                    state=saved_state,
                    hostname="persistent",
                    advertise_exit_node=True,
                )
                try:
                    run_mock.assert_called_once_with(
                        "up", "--accept-dns=false", "--hostname=persistent", "--advertise-exit-node", "--timeout=12s",
                        timeout=15,
                    )
                finally:
                    conn.close()

    def test_start_workshop_forwards_hostname_and_exit_node_from_env(self):
        from h3_app.project_transfer import tailscale

        with TemporaryDirectory() as directory:
            state = Path(directory) / "tailscale-workshop.state"
            state.write_text('{"_current-profile": "1"}', encoding="utf-8")
            fake_conn = Mock()
            fake_server = Mock()

            class SyncThread:
                def __init__(self, target, **_kwargs):
                    self._target = target

                def start(self):
                    self._target()

            with (
                patch.dict(
                    os.environ,
                    {
                        "H3_TAILSCALE_WORKSHOP_HOSTNAME": "persistent",
                        "H3_TAILSCALE_WORKSHOP_EXIT_NODE": "1",
                    },
                    clear=False,
                ),
                patch.object(tailscale, "Tailscale", return_value=fake_conn) as ts_cls,
                patch("threading.Thread", SyncThread),
                patch("uvicorn.Server", return_value=fake_server),
            ):
                os.environ.pop("tailscale_persistent", None)
                os.environ.pop("TAILSCALE_PERSISTENT", None)
                tailscale.start_workshop(object(), state)

            ts_cls.assert_called_once_with(
                "",
                state=state,
                hostname="persistent",
                advertise_exit_node=True,
            )


if __name__ == "__main__":
    unittest.main()
