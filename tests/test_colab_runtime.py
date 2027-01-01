"""Exercise notebook runtime fixes without a Colab GPU or network downloads."""

import ast
import contextlib
import io
import json
import os
import shlex
import signal
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from h3_app import public_url

NOTEBOOK = Path(__file__).resolve().parents[1] / "minimax_h3_colab.ipynb"


def cell_source(marker):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return next("".join(cell["source"]) for cell in notebook["cells"] if marker in "".join(cell["source"]))


def load_function(name, namespace):
    tree = ast.parse(cell_source(f"def {name}("))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<notebook>", "exec"), namespace)
    return namespace[name]


class ColabEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.namespace = dict(Path=Path, subprocess=subprocess, shutil=shutil, sys=sys)
        self.ensure = load_function("ensure_python_environment", self.namespace)

    def make_environment(self, root):
        venv = root / "venv_h3"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python3").touch()
        (venv / "pyvenv.cfg").write_text("version = 3.12")
        marker = venv / "installed-package"
        marker.write_text("preserve")
        return venv, marker

    def test_reruns_preserve_installed_environment_and_skip_uv_venv(self):
        with TemporaryDirectory() as directory:
            venv, marker = self.make_environment(Path(directory))
            with patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="3.12\n")) as run, patch.object(shutil, "which", return_value="/usr/bin/uv"), contextlib.redirect_stdout(io.StringIO()):
                self.ensure(str(venv))
                self.ensure(str(venv))
            self.assertEqual(marker.read_text(), "preserve")
            self.assertEqual(run.call_count, 2)
            self.assertTrue(all(call.args[0][0] == str(venv / "bin" / "python3") for call in run.call_args_list))

    def test_wrong_python_version_is_preserved_and_rejected(self):
        with TemporaryDirectory() as directory:
            venv, marker = self.make_environment(Path(directory))
            with patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="3.11\n")) as run:
                with self.assertRaisesRegex(RuntimeError, "not a working Python 3.12"):
                    self.ensure(str(venv))
            self.assertEqual(marker.read_text(), "preserve")
            self.assertEqual(run.call_count, 1)

    def test_missing_environment_is_created_with_python_312(self):
        with TemporaryDirectory() as directory:
            venv = Path(directory) / "venv_h3"
            with patch.object(subprocess, "run") as run, patch.object(shutil, "which", return_value="/usr/bin/uv"), contextlib.redirect_stdout(io.StringIO()):
                self.ensure(str(venv))
            run.assert_called_once_with(["/usr/bin/uv", "venv", "--python", "3.12", str(venv)], check=True)

    def test_unrecognised_existing_directory_is_not_overwritten(self):
        with TemporaryDirectory() as directory:
            venv = Path(directory) / "venv_h3"
            venv.mkdir()
            marker = venv / "keep"
            marker.write_text("preserve")
            with patch.object(subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "not a usable virtual environment"):
                    self.ensure(str(venv))
            run.assert_not_called()
            self.assertEqual(marker.read_text(), "preserve")


class ColabDriveSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.workspace = self.root / "workspace"
        self.namespace = dict(Path=Path, shutil=shutil, os=os, NOTEBOOK_DIR=self.root)
        self.setup = load_function("setup_google_drive_outputs", self.namespace)
        self.mount = Mock()
        google, colab = ModuleType("google"), ModuleType("google.colab")
        colab.drive = SimpleNamespace(mount=self.mount)
        google.colab = colab
        self.modules = {"google": google, "google.colab": colab}
        self.gradio = self.workspace / "h3" / "gradio_outputs"
        self.gradio.mkdir(parents=True)
        self.clip = self.gradio / "clip.mp4"
        self.clip.write_bytes(b"valuable output")

    def call(self, target):
        with patch.dict(sys.modules, self.modules), patch.object(Path, "symlink_to", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.setup(True, str(target), str(self.workspace))

    def test_source_equal_to_destination_preserves_existing_outputs(self):
        self.call(self.workspace / "h3")
        self.assertEqual(self.clip.read_bytes(), b"valuable output")

    def test_nested_destination_is_rejected_before_mount_or_file_moves(self):
        target = self.gradio / "nested"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.call(target)
        self.mount.assert_not_called()
        self.assertEqual(self.clip.read_bytes(), b"valuable output")
        self.assertFalse(target.exists())

    def test_ancestor_destination_is_rejected_before_any_mutation(self):
        self.namespace["WORKSPACE_DIR"] = str(self.root / "output")
        nested_clip = self.root / "output" / "h3" / "ComfyUI" / "output" / "clip.mp4"
        nested_clip.parent.mkdir(parents=True)
        nested_clip.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "overlap"), patch.dict(sys.modules, self.modules):
            self.setup(True, str(self.root))
        self.mount.assert_not_called()
        self.assertEqual(nested_clip.read_bytes(), b"keep")

    def test_spaces_in_mount_path_are_rejected_before_mount(self):
        self.namespace["NOTEBOOK_DIR"] = self.root / "folder with spaces"
        with self.assertRaisesRegex(ValueError, "cannot contain spaces"):
            self.call(self.root / "drive-output")
        self.mount.assert_not_called()
        self.assertEqual(self.clip.read_bytes(), b"valuable output")

    def test_disabled_drive_does_not_reject_notebook_path_with_spaces(self):
        self.namespace["NOTEBOOK_DIR"] = self.root / "folder with spaces"
        with contextlib.redirect_stdout(io.StringIO()):
            self.setup(False)
        self.mount.assert_not_called()

    def test_file_at_output_path_is_preserved_and_rejected(self):
        comfy = self.workspace / "h3" / "ComfyUI" / "output"
        comfy.parent.mkdir(parents=True)
        comfy.write_bytes(b"keep file")
        with self.assertRaisesRegex(ValueError, "not a directory"):
            self.call(self.root / "drive-output")
        self.mount.assert_not_called()
        self.assertEqual(comfy.read_bytes(), b"keep file")

    def test_new_file_appearing_during_migration_is_not_deleted(self):
        target = self.root / "drive-output"
        original_move = shutil.move
        late_file = self.gradio / "late.mp4"
        def move_and_add_file(*args):
            result = original_move(*args)
            late_file.write_bytes(b"late output")
            return result
        with patch.object(shutil, "move", side_effect=move_and_add_file):
            with self.assertRaises(OSError):
                self.call(target)
        self.assertEqual((target / "gradio_outputs" / "clip.mp4").read_bytes(), b"valuable output")
        self.assertEqual(late_file.read_bytes(), b"late output")


class ColabLauncherTests(unittest.TestCase):
    def test_terminal_launcher_uses_selected_venv_with_spaces(self):
        git = shutil.which("git")
        bash = Path(git).resolve().parent.parent / "bin" / "bash.exe" if os.name == "nt" and git else Path(shutil.which("bash") or "")
        if not bash.is_file():
            self.skipTest("Bash unavailable")
        def shell_path(path):
            value = path.as_posix()
            return "/" + value[0].lower() + value[2:] if os.name == "nt" else value

        with TemporaryDirectory(prefix="launcher spaces ") as directory:
            root = Path(directory).resolve()
            venv = root / "env with spaces"
            (venv / "bin").mkdir(parents=True)
            probe = root / "gpu_probe_fixture.py"
            # Windows subprocess cannot execute an extensionless nvidia-smi shell
            # fixture. Mock that OS boundary while running the real policy CLI.
            probe.write_text(
                "import os, runpy, subprocess, sys\n"
                "subprocess.check_output = lambda command, **kwargs: (\n"
                "    os.environ.get('TEST_DRIVER', '580.126.16') if 'driver_version' in command[1]\n"
                "    else os.environ['TEST_GPU'])\n"
                "sys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name='__main__')\n",
                encoding="utf-8")
            python = venv / "bin" / "python3"
            python.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1-}\" == --version ]]; then printf 'selected-venv\\n'; "
                'elif [[ "${1-}" == *h3_gpu.py ]]; then '
                f"exec {shlex.quote(shell_path(Path(sys.executable)))} {shlex.quote(shell_path(probe))} \"$@\"; "
                f"else exec {shlex.quote(shell_path(Path(sys.executable)))} \"$@\"; fi\n",
                encoding="utf-8", newline="\n")
            python.chmod(0o755)
            shutil.copyfile(NOTEBOOK.parent / "h3_gpu.py", root / "h3_gpu.py")
            run_script = root / "run_h3.sh"
            run_script.write_text(
                'printf "%s\\n" "$VIRTUAL_ENV"\npython3 --version\nprintf "%s\\n" "${PYTHONPATH-unset}"\n'
                "python3 -c 'import os; from h3_gpu import default_drama3_checkpoint; "
                'print(os.environ.get("H3_DRAMA3_SGLANG_CHECKPOINT", default_drama3_checkpoint()))' + "'\n",
                encoding="utf-8", newline="\n")
            tree = ast.parse(cell_source("launcher_source ="))
            assignments = [node for node in tree.body if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in {"command", "launcher_source"} for t in node.targets)]
            namespace = dict(Path=PurePosixPath, shlex=shlex, ram_env="", VENV_DIR=shell_path(venv), workspace=PurePosixPath(shell_path(root)))
            exec(compile(ast.Module(body=assignments, type_ignores=[]), "<launcher>", "exec"), namespace)
            launcher = root / "run_h3_colab.sh"
            launcher.write_text(namespace["launcher_source"], encoding="utf-8", newline="\n")
            env = dict(os.environ, VIRTUAL_ENV="wrong-environment", PYTHONPATH="inherited-conflict", TEST_GPU="NVIDIA RTX PRO 6000, 97887")
            env.pop("H3_APP", None)
            env.pop("H3_GPU_PROFILE", None)
            env.pop("H3_DRAMA3_SGLANG_CHECKPOINT", None)
            result = subprocess.run([str(bash), launcher.as_posix()], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [shell_path(venv), "selected-venv", "unset", "nvfp4"])
            chosen = subprocess.run([str(bash), launcher.as_posix()], env=dict(env, H3_DRAMA3_SGLANG_CHECKPOINT="int4"),
                                    capture_output=True, text=True, check=True)
            self.assertEqual(chosen.stdout.splitlines()[-1], "int4")
            for gpu in ("NVIDIA A100-SXM4-40GB, 40960", "NVIDIA A100-SXM4-80GB, 81920", "NVIDIA A100 80GB PCIe, 81159"):
                fallback = subprocess.run([str(bash), launcher.as_posix()], env=dict(env, TEST_GPU=gpu),
                                          capture_output=True, text=True, check=True)
                self.assertEqual(fallback.stdout.splitlines()[-1], "nvfp4")
                override = subprocess.run([str(bash), launcher.as_posix()],
                                          env=dict(env, TEST_GPU=gpu, H3_DRAMA3_SGLANG_CHECKPOINT="fp8"),
                                          capture_output=True, text=True, check=True)
                self.assertEqual(override.stdout.splitlines()[-1], "fp8")
            for gpu in ("NVIDIA H100 80GB HBM3, 81559", "NVIDIA H200 NVL, 143771", "NVIDIA B200, 183359", "NVIDIA B300, 294912"):
                datacenter = subprocess.run([str(bash), launcher.as_posix()], env=dict(env, TEST_GPU=gpu),
                                            capture_output=True, text=True, check=True)
                self.assertEqual(datacenter.stdout.splitlines()[-1], "nvfp4")
                old_driver = subprocess.run([str(bash), launcher.as_posix()],
                                            env=dict(env, TEST_GPU=gpu, TEST_DRIVER="550.54.15"),
                                            capture_output=True, text=True)
                self.assertNotEqual(old_driver.returncode, 0)
                self.assertIn("driver 580", old_driver.stderr)
                self.assertEqual(old_driver.stdout, "")
            old_driver = subprocess.run([str(bash), launcher.as_posix()],
                                        env=dict(env, TEST_GPU="NVIDIA A100-SXM4-80GB, 81920", TEST_DRIVER="550.54.15"),
                                        capture_output=True, text=True)
            self.assertNotEqual(old_driver.returncode, 0)
            self.assertIn("driver 580", old_driver.stderr)
            self.assertEqual(old_driver.stdout, "")
            for gpu in ("", "NVIDIA T4, 15360",
                        "NVIDIA GH200, 97887", "RTX PRO 6000, 97887\nRTX PRO 6000, 97887"):
                failed = subprocess.run([str(bash), launcher.as_posix()], env=dict(env, TEST_GPU=gpu),
                                        capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("Studio", failed.stderr)
                self.assertEqual(failed.stdout, "")
            workshop = subprocess.run([str(bash), launcher.as_posix()], env=dict(env, TEST_GPU="", H3_APP="workshop"),
                                      capture_output=True, text=True, check=True)
            self.assertEqual(workshop.stdout, result.stdout)
            python.unlink()
            failed = subprocess.run([str(bash), launcher.as_posix()], env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Python environment missing", failed.stderr)


class ColabLaunchUpdateTests(unittest.TestCase):
    def run_launch_cell(self, enabled=None, pull_error=None, app=None, g4=True, missing=None):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("h3_ui/application.py", "h3_models.py"):
                if name == missing:
                    continue
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            tree = ast.parse(cell_source("def run_colab_launcher("))
            # Keep the launch-cell control flow, but replace the long-running service.
            tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
            if enabled is not None:
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "PULL_LATEST_CODE"
                        for target in node.targets
                    ):
                        node.value = ast.Constant(enabled)
            if app is not None:
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "LAUNCH_APP" for target in node.targets
                    ):
                        node.value = ast.Constant(app)
            events = Mock()
            events.pull.side_effect = pull_error
            namespace = dict(
                Path=Path, WORKSPACE_DIR=str(root), COLAB_LAUNCHER="fixture.sh",
                run_colab_launcher=events.launch, COLAB_G4=g4,
            )
            with patch.object(os, "chdir"), patch.object(subprocess, "run", events.pull), contextlib.redirect_stdout(io.StringIO()):
                if pull_error:
                    with self.assertRaises(subprocess.CalledProcessError):
                        exec(compile(ast.fix_missing_locations(tree), "<launch cell>", "exec"), namespace)
                else:
                    exec(compile(ast.fix_missing_locations(tree), "<launch cell>", "exec"), namespace)
            return events, str(root)

    def test_default_skips_pull_and_starts_service(self):
        events, _ = self.run_launch_cell()
        events.pull.assert_not_called()
        events.launch.assert_called_once_with("fixture.sh")

    def test_recovery_restores_only_the_missing_module_without_fetching(self):
        events, workspace = self.run_launch_cell(missing="h3_models.py")
        events.pull.assert_called_once_with(
            ["git", "-C", workspace, "restore", "--worktree", "--", "h3_models.py"], check=True,
        )
        events.launch.assert_called_once_with("fixture.sh")

    def test_enabled_pulls_before_starting_service(self):
        events, workspace = self.run_launch_cell(enabled=True)
        events.pull.assert_called_once_with(
            ["git", "-C", workspace, "pull", "--ff-only", "origin", "HEAD"], check=True,
        )
        self.assertEqual([call[0] for call in events.mock_calls], ["pull", "launch"])

    def test_stale_hardware_snapshot_does_not_block_launch_validation(self):
        events, _ = self.run_launch_cell(g4=False)
        events.launch.assert_called_once_with("fixture.sh")
        events, _ = self.run_launch_cell(app="workshop", g4=False)
        events.launch.assert_called_once_with("fixture.sh")

    def test_failed_pull_prevents_service_start(self):
        events, _ = self.run_launch_cell(
            enabled=True, pull_error=subprocess.CalledProcessError(1, "git pull"),
        )
        events.pull.assert_called_once()
        events.launch.assert_not_called()


class InterruptingOutput:
    closed = False

    def __iter__(self):
        raise KeyboardInterrupt

    def close(self):
        self.closed = True


class ColabLogStreamingTests(unittest.TestCase):
    def setUp(self):
        self.run = load_function("run_colab_launcher", dict(
            os=os, subprocess=subprocess, signal=signal, LAUNCH_APP="workshop",
            ENABLE_CLOUDFLARE_TUNNEL=True, ENABLE_GRADIO_SHARE=False, DRAMA3_CHECKPOINT="fp8",
            HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="uncensored",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=True, PREPARE_HARU=False,
            PREPARE_QWEN4_35B=False,
        ))

    def run_child_fixture(self, script, output):
        original_popen = subprocess.Popen
        def open_fixture(command, **kwargs):
            self.assertEqual(command, ["bash", "fixture.sh"])
            self.assertEqual(kwargs["env"]["PYTHONUNBUFFERED"], "1")
            self.assertEqual(kwargs["env"]["H3_APP"], "workshop")
            self.assertEqual(kwargs["env"]["ENABLE_CLOUDFLARE_TUNNEL"], "true")
            self.assertEqual(kwargs["env"]["GRADIO_SHARE"], "false")
            self.assertEqual(kwargs["env"]["H3_DRAMA3_SGLANG_CHECKPOINT"], "fp8")
            self.assertEqual(kwargs["env"]["H3_PREPARE_MODELS"], "h3,qwen_image")
            return original_popen([sys.executable, "-u", "-c", script], **kwargs)
        with patch.object(subprocess, "Popen", side_effect=open_fixture), contextlib.redirect_stdout(output):
            self.run("fixture.sh")

    def test_stdout_and_stderr_are_visible_before_child_exits(self):
        with TemporaryDirectory() as directory:
            release = Path(directory) / "log-seen"
            class NotebookOutput(io.StringIO):
                def write(self, text):
                    if "server ready" in text:
                        release.touch()
                    return super().write(text)
            output = NotebookOutput()
            script = f"""import sys, time
from pathlib import Path
print('server ready', flush=True)
deadline = time.monotonic() + 5
while not Path({str(release)!r}).exists():
    if time.monotonic() >= deadline:
        sys.exit('Startup output was not relayed while the process was running')
    time.sleep(0.01)
print('Public URL: https://fixture.trycloudflare.com', file=sys.stderr, flush=True)
sys.stdout.buffer.write(b'\\xffinvalid byte\\n')
sys.stdout.buffer.flush()
"""
            self.run_child_fixture(script, output)
            self.assertTrue(release.exists())
            self.assertIn("server ready", output.getvalue())
            self.assertIn("https://fixture.trycloudflare.com", output.getvalue())
            self.assertIn("\ufffdinvalid byte", output.getvalue())
            self.assertIn("This cell stays running", output.getvalue())

    def test_startup_failure_keeps_error_log_and_reports_exit_code(self):
        output = io.StringIO()
        script = "import sys; print('setup failed', file=sys.stderr, flush=True); sys.exit(7)"
        with self.assertRaises(subprocess.CalledProcessError) as raised:
            self.run_child_fixture(script, output)
        self.assertEqual(raised.exception.returncode, 7)
        self.assertIn("setup failed", output.getvalue())

    def test_interrupt_signals_linux_process_group_and_closes_log_pipe(self):
        proc = Mock(pid=12345, stdout=InterruptingOutput())
        proc.poll.return_value = None
        proc.wait.return_value = 0
        with patch.object(subprocess, "Popen", return_value=proc) as popen, patch.object(os, "name", "posix"), patch.object(os, "killpg", create=True) as killpg, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                self.run("fixture.sh")
            killpg.assert_called_once_with(proc.pid, signal.SIGTERM)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
        proc.wait.assert_called_once_with(timeout=10)
        self.assertTrue(proc.stdout.closed)

    def test_unresponsive_process_group_is_force_killed(self):
        proc = Mock(pid=12345, stdout=InterruptingOutput())
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("bash", 10), 0]
        with patch.object(subprocess, "Popen", return_value=proc), patch.object(os, "name", "posix"), patch.object(os, "killpg", create=True) as killpg, patch.object(signal, "SIGKILL", 9, create=True), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                self.run("fixture.sh")
            self.assertEqual(killpg.call_count, 2)
            self.assertEqual(killpg.call_args.args, (proc.pid, signal.SIGKILL))
        self.assertEqual(proc.wait.call_count, 2)
        self.assertTrue(proc.stdout.closed)

    def test_interrupt_uses_process_termination_on_windows(self):
        proc = Mock(stdout=InterruptingOutput())
        proc.poll.return_value = None
        proc.wait.return_value = 0
        with patch.object(subprocess, "Popen", return_value=proc), patch.object(os, "name", "nt"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                self.run("fixture.sh")
        proc.terminate.assert_called_once()
        self.assertTrue(proc.stdout.closed)


class CloudflareTests(unittest.TestCase):
    def setUp(self):
        self.stop = public_url.stop_cloudflare
        self.drain = public_url.drain_cloudflare_logs
        self.launch = public_url.launch_cloudflare

    def test_reader_drains_logs_after_first_url_and_announces_once(self):
        class LogStream(io.StringIO):
            count = 0
            def __next__(self):
                line = super().__next__()
                self.count += 1
                return line
        stream = LogStream("https://fixture.trycloudflare.com\nhttps://fixture.trycloudflare.com\nlater log\n")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.drain(SimpleNamespace(stdout=stream))
        self.assertEqual(stream.count, 3)
        self.assertTrue(stream.closed)
        self.assertEqual(output.getvalue().count("Public Cloudflare URL:"), 1)
        self.assertIn("https://fixture.trycloudflare.com/comfyui/", output.getvalue())

    def test_unresponsive_tunnel_is_killed_and_reaped(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("cloudflared", 5), 0]
        self.stop(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)

    def test_process_group_shutdown_race_still_reaps_tunnel(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.terminate.side_effect = ProcessLookupError
        self.stop(proc)
        proc.wait.assert_called_once_with(timeout=5)

    def test_reader_ignores_reserved_trycloudflare_api_urls(self):
        stream = io.StringIO(
            'ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": context deadline exceeded\n'
            'INF see https://login.trycloudflare.com for details\n'
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            found = self.drain(SimpleNamespace(stdout=stream))
        self.assertIsNone(found)
        self.assertNotIn("Public Cloudflare URL:", output.getvalue())
        self.assertIn("Cloudflare exited without a public URL:", output.getvalue())

    def test_launch_merges_streams_and_starts_drain_thread(self):
        proc = Mock(stdout=io.StringIO("https://fixture.trycloudflare.com\nlater log\n"), returncode=None)
        proc.poll.return_value = None
        output = io.StringIO()
        with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(subprocess, "Popen", return_value=proc) as popen, contextlib.redirect_stdout(output):
            tunnel = self.launch(9876, cache_dir=Path("cache"), attempts=1)
            self.assertIsInstance(tunnel, public_url.CloudflareTunnel)
            self.assertEqual(tunnel.wait_for_url(timeout=5), "https://fixture.trycloudflare.com")
            self.stop(tunnel)
        self.assertEqual(popen.call_args.args[0], ["cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:9876"])
        self.assertEqual(popen.call_args.kwargs["stderr"], subprocess.STDOUT)
        self.assertIn("Public Cloudflare URL: https://fixture.trycloudflare.com", output.getvalue())
        proc.terminate.assert_called_once()

    def test_interruption_while_starting_log_reader_stops_tunnel(self):
        proc = Mock()
        proc.poll.return_value = None
        tunnel = public_url.CloudflareTunnel("cloudflared", 7860, attempts=1)
        with patch.object(subprocess, "Popen", return_value=proc), patch.object(threading, "Thread") as thread:
            thread.return_value.start.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                tunnel._run_attempt()
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=5)

    def test_notebook_launches_one_app_with_gradio_share_and_without_cloudflare(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("h3_ui/application.py", "h3_models.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            namespace = dict(Path=Path, WORKSPACE_DIR=str(root), COLAB_LAUNCHER=str(root / "run_h3_colab.sh"))
            tree = ast.parse(cell_source("def run_colab_launcher("))
            app = Mock(pid=12345, stdout=InterruptingOutput())
            app.poll.return_value = None
            app.wait.return_value = 0
            with patch.object(os, "chdir"), patch.object(subprocess, "Popen", return_value=app) as popen, patch.object(os, "killpg", create=True), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    exec(compile(ast.fix_missing_locations(tree), "<launch cell>", "exec"), namespace)
            self.assertTrue(app.stdout.closed)
            popen.assert_called_once()
            self.assertEqual(popen.call_args.kwargs["env"]["ENABLE_CLOUDFLARE_TUNNEL"], "false")
            self.assertEqual(popen.call_args.kwargs["env"]["GRADIO_SHARE"], "true")
            self.assertNotIn("H3_DRAMA3_BACKEND", popen.call_args.kwargs["env"])
            self.assertNotIn("H3_DRAMA3_NATIVE_CHECKPOINT", popen.call_args.kwargs["env"])
            self.assertNotIn("H3_DRAMA3_SGLANG_CHECKPOINT", popen.call_args.kwargs["env"])
            self.assertEqual(popen.call_args.kwargs["env"]["H3_PREPARE_MODELS"], "h3")
            self.assertEqual(popen.call_args.kwargs["env"]["H3_PODCAST_HARU_MODEL"], "higurashi-ai/Haru-122B-A10B-Preview-NVFP4")
            self.assertEqual(popen.call_args.kwargs["env"]["H3_BASALT_MODEL"], "basalt_qwen4_35b_official")
            self.assertEqual(popen.call_args.kwargs["env"]["H3_APP"], "studio")

    def test_notebook_prepare_drama3_native_and_backend_env(self):
        launch_cell = cell_source("def run_colab_launcher(")
        self.assertIn('DRAMA3_BACKEND = "auto"', launch_cell)
        self.assertIn('"nvfp4"', launch_cell)
        self.assertIn("PREPARE_DRAMA3 = False", launch_cell)
        section6_md = cell_source("### 6. Launch MiniMax H3 Studio or Workshop")
        self.assertIn("drama3-serve", section6_md)
        self.assertIn("dangvansam/drama-3-nvfp4", section6_md)

        def invoke(backend="auto", checkpoint="auto"):
            run = load_function("run_colab_launcher", dict(
                os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
                ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=True,
                DRAMA3_BACKEND=backend, DRAMA3_CHECKPOINT=checkpoint,
                HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="official",
                PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=True, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=False,
                PREPARE_ZONOS3_SMALL=False, PREPARE_QWEN4_35B=False,
            ))
            proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            with (
                patch.dict(os.environ, {"H3_DRAMA3_BACKEND": "stale", "H3_DRAMA3_NATIVE_CHECKPOINT": "stale", "H3_DRAMA3_SGLANG_CHECKPOINT": "stale"}, clear=False),
                patch.object(subprocess, "Popen", return_value=proc) as popen,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run("fixture.sh")
            return popen.call_args.kwargs["env"]

        auto_env = invoke("auto", "auto")
        self.assertEqual(auto_env["H3_PREPARE_MODELS"], "h3,drama3")
        self.assertNotIn("H3_DRAMA3_BACKEND", auto_env)
        self.assertNotIn("H3_DRAMA3_NATIVE_CHECKPOINT", auto_env)
        self.assertNotIn("H3_DRAMA3_SGLANG_CHECKPOINT", auto_env)

        native_nvfp4 = invoke("drama3_serve", "nvfp4")
        self.assertEqual(native_nvfp4["H3_DRAMA3_BACKEND"], "drama3_serve")
        self.assertEqual(native_nvfp4["H3_DRAMA3_NATIVE_CHECKPOINT"], "nvfp4")
        self.assertEqual(native_nvfp4["H3_DRAMA3_SGLANG_CHECKPOINT"], "nvfp4")

        int4_auto = invoke("auto", "int4")
        self.assertEqual(int4_auto["H3_DRAMA3_BACKEND"], "sglang")
        self.assertEqual(int4_auto["H3_DRAMA3_SGLANG_CHECKPOINT"], "int4")
        self.assertNotIn("H3_DRAMA3_NATIVE_CHECKPOINT", int4_auto)

        with self.assertRaisesRegex(ValueError, "DRAMA3_CHECKPOINT='int4'"):
            invoke("drama3_serve", "int4")

    def test_notebook_prepare_haru_and_4b_checkpoint_env(self):
        run = load_function("run_colab_launcher", dict(
            os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
            ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=True, DRAMA3_CHECKPOINT="auto",
            HARU_CHECKPOINT="4b", QWEN4_35B_CHECKPOINT="uncensored",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=True,
            PREPARE_QWEN4_35B=False,
        ))
        proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        with patch.object(subprocess, "Popen", return_value=proc) as popen, contextlib.redirect_stdout(io.StringIO()):
            run("fixture.sh")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_PREPARE_MODELS"], "h3,haru")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_PODCAST_HARU_MODEL"], "higurashi-ai/Haru-4B")

    def test_notebook_prepare_zonos3_small_env(self):
        self.assertIn("PREPARE_ZONOS3_SMALL = False", cell_source("def run_colab_launcher("))
        section6_md = cell_source("### 6. Launch MiniMax H3 Studio or Workshop")
        self.assertIn("h3-serve", section6_md)
        self.assertIn("Zyphra/ZONOS3-Small", section6_md)
        self.assertNotIn("garyswansrs/ZONOS3-Small-NVFP4", section6_md)
        run = load_function("run_colab_launcher", dict(
            os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
            ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=True, DRAMA3_CHECKPOINT="auto",
            HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="official",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=False,
            PREPARE_ZONOS3_SMALL=True, PREPARE_QWEN4_35B=False,
        ))
        proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(subprocess, "Popen", return_value=proc) as popen,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            os.environ.pop("H3_ZONOS3_URL", None)
            os.environ["H3_ZONOS3_PRECISION"] = "q8"
            os.environ.pop("ZYPHRA_API_URL", None)
            run("fixture.sh")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_PREPARE_MODELS"], "h3,zonos3")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_ZONOS3_BACKEND"], "zonos3_serve")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_ZONOS3_PRECISION"], "q8")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_ZONOS3_MODEL_ID"], "Zyphra/ZONOS3-Small")

    def test_notebook_prepare_qwen4_35b_and_uncensored_checkpoint_env(self):
        run = load_function("run_colab_launcher", dict(
            os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
            ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=True, DRAMA3_CHECKPOINT="auto",
            HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="uncensored",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=False,
            PREPARE_QWEN4_35B=True,
        ))
        proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        with patch.object(subprocess, "Popen", return_value=proc) as popen, contextlib.redirect_stdout(io.StringIO()):
            run("fixture.sh")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_PREPARE_MODELS"], "h3,basalt")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_BASALT_MODEL"], "basalt_qwen4_35b_uncensored")

    def test_notebook_prepare_muse_glimmer_15_30b_checkpoint_env(self):
        run = load_function("run_colab_launcher", dict(
            os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
            ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=True, DRAMA3_CHECKPOINT="auto",
            HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="muse-glimmer-1.5-30b",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=False,
            PREPARE_QWEN4_35B=True,
        ))
        proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        with patch.object(subprocess, "Popen", return_value=proc) as popen, contextlib.redirect_stdout(io.StringIO()):
            run("fixture.sh")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_PREPARE_MODELS"], "h3,basalt")
        self.assertEqual(popen.call_args.kwargs["env"]["H3_BASALT_MODEL"], "basalt_muse_glimmer_15_30b")

    def test_notebook_preserves_gradio_share_when_tailscale_client_is_set(self):
        run = load_function("run_colab_launcher", dict(
            os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
            ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=True, DRAMA3_CHECKPOINT="auto",
            HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="uncensored",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=False,
            PREPARE_QWEN4_35B=False,
        ))
        proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"tailscale_client": "tskey-ephemeral"}, clear=False),
            patch.object(shutil, "which", return_value="/usr/bin/tailscale"),
            patch.object(subprocess, "Popen", return_value=proc) as popen,
            contextlib.redirect_stdout(output),
        ):
            run("fixture.sh")
        self.assertEqual(popen.call_args.kwargs["env"]["GRADIO_SHARE"], "true")
        self.assertEqual(popen.call_args.kwargs["env"]["ENABLE_CLOUDFLARE_TUNNEL"], "false")
        self.assertIn("Tailscale is enabled alongside public links", output.getvalue())

    def test_notebook_uses_colab_iframe_when_tailscale_client_set_and_public_links_off(self):
        run = load_function("run_colab_launcher", dict(
            os=os, shutil=shutil, subprocess=subprocess, signal=signal, LAUNCH_APP="studio",
            ENABLE_CLOUDFLARE_TUNNEL=False, ENABLE_GRADIO_SHARE=False, DRAMA3_CHECKPOINT="auto",
            HARU_CHECKPOINT="nvfp4", QWEN4_35B_CHECKPOINT="uncensored",
            PREPARE_MINIMAX_H3=True, PREPARE_DRAMA3=False, PREPARE_QWEN_IMAGE=False, PREPARE_HARU=False,
            PREPARE_QWEN4_35B=False,
        ))
        proc = Mock(pid=12345, stdout=io.StringIO("[h3-run] MiniMax H3 is ready at http://127.0.0.1:7860\n"))
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        colab_output = Mock()
        fake_colab = SimpleNamespace(output=colab_output)
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"tailscale_client": "tskey-ephemeral"}, clear=False),
            patch.dict(sys.modules, {"google": SimpleNamespace(colab=fake_colab), "google.colab": fake_colab}),
            patch.object(shutil, "which", return_value="/usr/bin/tailscale"),
            patch.object(subprocess, "Popen", return_value=proc) as popen,
            contextlib.redirect_stdout(output),
        ):
            run("fixture.sh")
        self.assertEqual(popen.call_args.kwargs["env"]["GRADIO_SHARE"], "false")
        self.assertEqual(popen.call_args.kwargs["env"]["ENABLE_CLOUDFLARE_TUNNEL"], "false")
        colab_output.serve_kernel_port_as_iframe.assert_called_once_with(7860, height=950)

    def test_public_url_defaults_and_overrides(self):
        for environment, expected in (
            ({}, (True, False)),
            ({"GRADIO_SHARE": "true"}, (False, True)),
            ({"ENABLE_CLOUDFLARE_TUNNEL": "false"}, (False, False)),
            ({"ENABLE_CLOUDFLARE_TUNNEL": "true", "GRADIO_SHARE": "true"}, (True, True)),
        ):
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                self.assertEqual(public_url.public_url_settings(), expected)

    def test_failed_download_does_not_publish_partial_binary(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch.object(shutil, "which", return_value=None), patch.object(public_url.platform, "system", return_value="Linux"), patch.object(public_url.platform, "machine", return_value="x86_64"), patch.object(public_url, "urlopen", return_value=io.BytesIO(b"partial")), patch.object(shutil, "copyfileobj", side_effect=OSError("download failed")), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(OSError, "download failed"):
                    public_url.cloudflared_binary(cache)
            self.assertEqual(list(cache.iterdir()), [])

    def test_binary_download_is_cached_and_installed_binary_is_preferred(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch.object(shutil, "which", return_value=None), patch.object(public_url.platform, "system", return_value="Linux"), patch.object(public_url.platform, "machine", return_value="x86_64"), patch.object(public_url, "urlopen", return_value=io.BytesIO(b"binary")) as download, contextlib.redirect_stdout(io.StringIO()):
                binary = public_url.cloudflared_binary(cache)
                self.assertEqual(public_url.cloudflared_binary(cache), binary)
            download.assert_called_once()
            self.assertEqual(Path(binary).read_bytes(), b"binary")
            with patch.object(shutil, "which", return_value="installed-cloudflared"), patch.object(public_url, "urlopen") as download:
                self.assertEqual(public_url.cloudflared_binary(cache), "installed-cloudflared")
            download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
