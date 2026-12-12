"""Setup output remains live without losing the persistent log or environment reuse."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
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
            with patch.object(env, "run_process") as install, patch.object(env, "setup_lock") as lock, \
                    patch.object(env, "uv_command") as uv, contextlib.redirect_stdout(io.StringIO()):
                result = env.prepare_venv(root / "venv", root / "setup.log", name="Tools", label="Tools",
                    fingerprint="current", ready_marker="ready", install_commands=lambda *a: [],
                    timeout=10, report=updates.append)
            self.assertEqual(result, python)
            install.assert_not_called()
            lock.assert_not_called()
            uv.assert_not_called()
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


class ProvisioningTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.venv = Path(directory.name) / "tools"
        self.python = env.python_path(self.venv)
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.marker = self.venv / "ready"
        self.commands = [["uv", "venv"], ["uv", "pip", "install", "tools"]]
        uv = patch.object(env, "uv_command", return_value=["uv"])
        uv.start()
        self.addCleanup(uv.stop)

    def prepare(self, runner, **kwargs):
        return env.ensure_venv(
            self.venv, python=self.python, name="Tools", fingerprint="current", ready_marker="ready",
            install_commands=lambda *_: self.commands, run_steps=runner, **kwargs,
        )

    def test_waiter_rechecks_after_another_installer_finishes(self):
        started, waiting = threading.Event(), threading.Event()
        calls = []

        def run(steps):
            calls.append(steps)
            started.set()
            self.assertTrue(waiting.wait(5))

        def report(message):
            if "Waiting" in message:
                waiting.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.prepare, run)
            self.assertTrue(started.wait(5))
            second = pool.submit(self.prepare, run, report=report)
            self.assertEqual(first.result(), self.python)
            self.assertEqual(second.result(), self.python)
        self.assertEqual(calls, [self.commands[1:]])

    def test_cancel_wait_does_not_modify_environment(self):
        self.marker.write_text("old")
        with env.setup_lock(self.venv.parent / ".tools.lock"), \
                patch.object(env, "check_cancelled", side_effect=[None, JobCancelled("stop")]), \
                self.assertRaises(JobCancelled):
            self.prepare(self.fail)
        self.assertEqual(self.marker.read_text(), "old")

    def test_corrupt_marker_and_failed_upgrade_are_retryable(self):
        def fail_setup(steps):
            self.assertFalse(self.marker.exists())
            raise H3Error("failed")

        self.marker.write_bytes(b"\xff")
        with self.assertRaisesRegex(H3Error, "failed"):
            self.prepare(fail_setup)
        self.assertFalse(self.marker.exists())
        self.prepare(lambda steps: self.assertEqual(steps, self.commands[1:]))
        self.assertEqual(self.marker.read_text(), "current")

    def test_force_preserves_explicit_clear_and_requires_interpreter(self):
        self.marker.write_text("current")
        self.commands[0].append("--clear")

        def run(steps):
            self.assertEqual(steps, self.commands)
            self.python.unlink()

        with self.assertRaisesRegex(H3Error, "without creating"):
            self.prepare(run, force=True)
        self.assertFalse(self.marker.exists())


def _make_cuda_toolkit(root: Path, *, targets_arch: str | None = None, shared_bin_python: bool = False) -> Path:
    (root / "bin").mkdir(parents=True, exist_ok=True)
    nvcc = root / "bin" / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o755)
    if shared_bin_python:
        (root / "bin" / "python3").write_text("", encoding="utf-8")
    inc = (root / "targets" / targets_arch / "include") if targets_arch else (root / "include")
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "cuda_runtime.h").write_text("/* cuda */\n", encoding="utf-8")
    return root


def _make_venv_with_nvcc_stub(venv: Path, *, with_wheel_headers: bool = False) -> Path:
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    nvcc = venv / "bin" / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o755)
    (venv / "bin" / "python").write_text("", encoding="utf-8")
    (venv / "bin" / "ninja").write_text("", encoding="utf-8")
    if with_wheel_headers:
        inc = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "include"
        inc.mkdir(parents=True, exist_ok=True)
        (inc / "cuda_runtime.h").write_text("/* wheel cuda */\n", encoding="utf-8")
    return venv


class CudaToolkitEnvTests(unittest.TestCase):
    def test_native_path_nvcc_wins_over_headerless_venv_nvcc_stub(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cuda = _make_cuda_toolkit(root / "usr_local_cuda")
            venv = _make_venv_with_nvcc_stub(root / "vllm-omni-venv")
            base_env = {"PATH": env.os.pathsep.join((str(venv / "bin"), str(cuda / "bin"), "/usr/bin"))}
            updates = env.cuda_toolkit_env(base_env, venv=venv, search_roots=())
            self.assertEqual(updates["CUDA_HOME"], str(cuda))
            path_parts = updates["PATH"].split(env.os.pathsep)
            self.assertEqual(path_parts[0], str(cuda / "bin"))
            self.assertEqual(path_parts[1], str(venv / "bin"))

    def test_preserves_valid_explicit_cuda_home_over_native_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            custom_cuda = _make_cuda_toolkit(root / "opt_cuda_13_1")
            other_cuda = _make_cuda_toolkit(root / "usr_local_cuda")
            venv = _make_venv_with_nvcc_stub(root / "venv")
            base_env = {
                "CUDA_HOME": str(custom_cuda),
                "PATH": env.os.pathsep.join((str(venv / "bin"), str(other_cuda / "bin"))),
            }
            updates = env.cuda_toolkit_env(base_env, venv=venv, search_roots=(other_cuda,))
            self.assertNotIn("CUDA_HOME", updates)  # already set to custom_cuda
            self.assertEqual(updates["PATH"].split(env.os.pathsep)[0], str(custom_cuda / "bin"))

    def test_shared_bin_toolkit_sets_cuda_home_without_shadowing_venv_python(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            conda_cuda = _make_cuda_toolkit(
                root / "conda_env", targets_arch="x86_64-linux", shared_bin_python=True
            )
            venv = _make_venv_with_nvcc_stub(root / "venv")
            base_env = {"PATH": env.os.pathsep.join((str(venv / "bin"), str(conda_cuda / "bin")))}
            updates = env.cuda_toolkit_env(base_env, venv=venv, search_roots=())
            self.assertEqual(updates["CUDA_HOME"], str(conda_cuda))
            self.assertNotIn("PATH", updates)  # venv/bin stays first when toolkit bin contains python3

    def test_fallback_probes_standard_roots_when_path_and_cuda_home_are_missing_or_broken(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cuda = _make_cuda_toolkit(root / "cuda-13.0")
            venv = _make_venv_with_nvcc_stub(root / "venv")
            base_env = {
                "CUDA_HOME": str(venv),  # broken: headerless venv
                "CUDA_PATH": str(root / "nonexistent"),
                "PATH": str(venv / "bin"),
            }
            updates = env.cuda_toolkit_env(base_env, venv=venv, search_roots=(root / "missing", cuda))
            self.assertEqual(updates["CUDA_HOME"], str(cuda))
            self.assertEqual(updates["CUDA_PATH"], str(cuda))
            self.assertEqual(updates["PATH"].split(env.os.pathsep)[0], str(cuda / "bin"))

    def test_driver_only_server_exposes_venv_wheel_cuda_headers_via_cpath(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            venv = _make_venv_with_nvcc_stub(root / "venv", with_wheel_headers=True)
            base_env = {"PATH": str(venv / "bin")}
            updates = env.cuda_toolkit_env(base_env, venv=venv, search_roots=())
            self.assertNotIn("CUDA_HOME", updates)
            self.assertIn("cuda_runtime.h", str(Path(updates["CPATH"]) / "cuda_runtime.h"))
            self.assertTrue((Path(updates["CPATH"]) / "cuda_runtime.h").is_file())

    def test_cuda_version_key_orders_newest_first(self):
        names = [Path("/usr/local/cuda-12.8"), Path("/usr/local/cuda-13.0"), Path("/usr/local/cuda-12.10"), Path("/usr/local/cuda-13")]
        ordered = sorted(names, key=env._cuda_version_key, reverse=True)
        self.assertEqual([p.name for p in ordered], ["cuda-13.0", "cuda-13", "cuda-12.10", "cuda-12.8"])

    def test_haru_startup_error_excerpt_preserves_tail_of_long_worker_traceback(self):
        from h3_app.config import RuntimeConfig
        from h3_app.podcast.haru_serving import HaruServerConfig, ManagedHaruServer

        with TemporaryDirectory() as directory:
            root = Path(directory)
            log_path = root / "haru.log"
            lines = ["INFO loading weights"]
            lines.append("(Worker pid=123) ERROR [multiproc_executor.py:1223] WorkerProc hit an exception.")
            for i in range(90):
                lines.append(f"(Worker pid=123) ERROR [multiproc_executor.py:1223]   frame {i}")
            lines.append("(Worker pid=123) ERROR [multiproc_executor.py:1223] fatal error: cuda_runtime.h: No such file or directory")
            lines.append("(APIServer pid=100) INFO shutting down")
            log_path.write_text("\n".join(lines), encoding="utf-8")

            runtime = RuntimeConfig(
                script_dir=root,
                comfy_url="http://127.0.0.1:8188",
                comfy_dir=root,
                models_config=root / "models.yaml",
                outputs_dir=root,
            )
            srv = ManagedHaruServer(runtime, HaruServerConfig())
            srv.log_path = log_path
            excerpt = srv.startup_error_excerpt(60)
            self.assertIn("WorkerProc hit an exception", excerpt)
            self.assertIn("... (traceback truncated) ...", excerpt)
            self.assertIn("fatal error: cuda_runtime.h: No such file or directory", excerpt)
            self.assertNotIn("APIServer", excerpt)
