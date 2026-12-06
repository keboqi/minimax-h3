"""Setup output remains live without losing the persistent log or environment reuse."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from h3_app.workers import env


class WorkerEnvironmentTests(unittest.TestCase):
    def test_worker_scripts_can_serve_from_an_isolated_interpreter(self):
        app = Path(__file__).resolve().parents[1] / "h3_app"
        scripts = ("audio_tools_worker.py", "kandinsky_imagesr_worker.py", "unlimited_svg_worker.py",
                   "dubbing/tools_worker.py", "dubbing/lip_sync_worker.py")
        for script in scripts:
            with self.subTest(script=script), TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, "-I", str(app / script), "serve", directory],
                    cwd=directory, input='{"op":"unknown","id":1}\n', text=True,
                    capture_output=True, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                reply = json.loads(result.stdout)
                self.assertEqual(reply["id"], 1)
                self.assertFalse(reply["ok"])
                self.assertIn("ValueError", reply["error"])

    def test_setup_output_reaches_console_and_ui_before_process_exits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            log, done = root / "setup.log", root / "done"
            updates, observed_live = [], []

            def report(message):
                updates.append(message)
                if "Downloading packages" in message:
                    observed_live.append(not done.exists())

            command = [sys.executable, "-u", "-c",
                "import sys,time; from pathlib import Path; print('Downloading packages', flush=True); "
                "time.sleep(0.8); Path(sys.argv[1]).touch(); print('Installed',flush=True)", str(done)]
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                env.run_process(command, log, timeout=10, label="Tools setup", report=report)
            self.assertEqual(observed_live, [True])
            self.assertIn("Installed", updates[-1])
            self.assertIn("Downloading packages", console.getvalue())
            self.assertIn("Installed", log.read_text())

    def test_unicode_progress_survives_a_legacy_console_encoding(self):
        with TemporaryDirectory() as directory, io.TextIOWrapper(io.BytesIO(), encoding="gbk") as console:
            log = Path(directory) / "worker.log"
            updates = []
            with contextlib.redirect_stdout(console):
                env.run_process([sys.executable, "-c", "print(chr(0x1F680) + ' loaded')"], log,
                                timeout=10, label="MOSS", env={"PYTHONIOENCODING": "utf-8"},
                                report=updates.append)
            self.assertIn("🚀 loaded", updates[-1])
            self.assertIn("🚀 loaded", log.read_text(encoding="utf-8"))

    def test_failed_setup_keeps_diagnostics_and_reports_log_path(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "setup.log"
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(H3Error) as raised:
                env.run_process([sys.executable, "-c", "print('build failed'); raise SystemExit(2)"],
                    log, timeout=10, label="Tools setup", report=lambda text: None)
            self.assertIn(str(log), str(raised.exception))
            self.assertIn("build failed", str(raised.exception))
            self.assertIn("build failed", log.read_text())

    def test_worker_env_strips_blank_hf_token(self):
        with patch.dict(env.os.environ, {"HF_TOKEN": "   "}, clear=False):
            self.assertNotIn("HF_TOKEN", env.worker_env())
        with patch.dict(env.os.environ, {"HF_TOKEN": "hf_abc123"}, clear=False):
            self.assertEqual(env.worker_env()["HF_TOKEN"], "hf_abc123")

    def test_cancelling_live_setup_reaps_the_installer(self):
        with TemporaryDirectory() as directory:
            processes = []
            popen = subprocess.Popen

            def launch(*args, **kwargs):
                process = popen(*args, **kwargs)
                processes.append(process)
                return process

            def cancel(_message):
                raise JobCancelled("stop")

            with patch.object(env.subprocess, "Popen", side_effect=launch), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(JobCancelled):
                env.run_process([sys.executable, "-u", "-c", "import time; print('Ready'); time.sleep(30)"],
                    Path(directory) / "setup.log", timeout=10, label="Tools setup", report=cancel)
            self.assertIsNotNone(processes[0].poll())

    def test_ready_environment_is_reused_without_installing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            python = env.python_path(root / "venv")
            python.parent.mkdir(parents=True)
            python.touch()
            (root / "venv" / "ready").write_text("current")
            updates = []
            with patch.object(env, "run_process") as install, contextlib.redirect_stdout(io.StringIO()):
                result = env.prepare_venv(root / "venv", root / "setup.log", name="Tools", label="Tools",
                    fingerprint="current", ready_marker="ready", install_commands=lambda *a: [],
                    timeout=10, report=updates.append)
            self.assertEqual(result, python)
            install.assert_not_called()
            self.assertIn("Using the prepared", updates[-1])

    def test_setup_reports_install_and_import_steps(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            python = env.python_path(root / "venv")
            python.parent.mkdir(parents=True)
            python.touch()
            updates = []
            with patch.object(env, "uv_command", return_value=["uv"]), \
                    patch.object(env, "run_process") as install, contextlib.redirect_stdout(io.StringIO()):
                env.prepare_venv(root / "venv", root / "setup.log", name="Tools", label="Tools",
                    fingerprint="current", ready_marker="ready", install_commands=lambda *a: [
                        ["uv", "venv"], ["uv", "pip", "install", "packages"], [str(python), "-c", "import packages"]],
                    timeout=10, report=updates.append)
            self.assertEqual(install.call_count, 2)
            self.assertTrue(any("Installing Python packages" in text for text in updates))
            self.assertTrue(any("Checking installed package imports" in text for text in updates))
            self.assertTrue(all(call.kwargs["report"] == updates.append for call in install.call_args_list))
