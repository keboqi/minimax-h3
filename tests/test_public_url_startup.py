"""Exercise launcher tunnel selection and cleanup without serving publicly."""

import ast
import argparse
import contextlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from h3_app import public_url
from h3_app.public_url import public_url_settings, start_gradio_share


ROOT = Path(__file__).resolve().parents[1]


class PublicUrlStartupTests(unittest.TestCase):
    def run_launcher(self, environment, *, started=True, launch_error=None, stop_error=None, share_error=None):
        tree = ast.parse((ROOT / "h3_ui/application.py").read_text(encoding="utf-8"))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            demo = Mock()
            demo.queue.return_value = demo
            server = Mock(started=started)
            thread = Mock()
            # The server is alive during readiness/selection, then exits.
            thread.is_alive.side_effect = [True, True, False] if started else [False, False, False]
            launch = Mock(side_effect=launch_error)
            stop = Mock(side_effect=stop_error)
            gradio = Mock()
            gradio.setup_tunnel.side_effect = share_error
            namespace = dict(
                argparse=argparse, os=os, Path=Path,
                INPUT_DIR=root / "input", OUTPUT_DIR=root / "output",
                OUTPUTS_DIR=root / "results", SCRIPT_DIR=root,
                COMFY_URL="http://localhost:8188", COMFY_DIR=root,
                MODELS_CONFIG=root / "models.json",
                SERVER_ATTENTION_BACKEND="sol", SERVER_DENSE_ATTENTION_BACKEND="comfy-kitchen",
                build_ui=Mock(return_value=demo), build_server=Mock(),
                public_url_settings=public_url_settings, start_gradio_share=start_gradio_share,
                threading=SimpleNamespace(Event=Mock(return_value=Mock(is_set=Mock(return_value=False))), Thread=Mock(return_value=thread)),
                signal=Mock(),
                uvicorn=SimpleNamespace(Server=Mock(return_value=server), Config=Mock()),
                UVICORN_WEBSOCKET_OPTIONS={},
                launch_cloudflare=launch, stop_cloudflare=stop, gradio_networking=gradio,
            )
            exec(compile(ast.Module(body=[main], type_ignores=[]), "<launcher>", "exec"), namespace)
            with patch.dict(os.environ, environment, clear=True), patch("sys.argv", ["gradio_app.py"]), contextlib.redirect_stdout(io.StringIO()):
                if stop_error:
                    with self.assertRaises(type(stop_error)):
                        namespace["main"]()
                else:
                    namespace["main"]()
            self.assertTrue(server.should_exit)
            self.assertTrue(server.force_exit)
            demo.close.assert_called_once()
            return launch, stop, gradio

    def test_default_starts_cloudflare_on_selected_port_and_stops_it(self):
        launch, stop, gradio = self.run_launcher({"GRADIO_SERVER_PORT": "9876"})
        self.assertEqual(launch.call_args.args, (9876,))
        self.assertIn("stop", launch.call_args.kwargs)
        stop.assert_called_once_with(launch.return_value)
        gradio.setup_tunnel.assert_not_called()

    def test_gradio_share_requires_opt_in(self):
        launch, stop, gradio = self.run_launcher({"GRADIO_SHARE": "true"})
        launch.assert_not_called()
        gradio.setup_tunnel.assert_called_once()
        stop.assert_called_once_with(None)

    def test_unavailable_gradio_share_falls_back_to_cloudflare(self):
        launch, stop, gradio = self.run_launcher(
            {"GRADIO_SHARE": "true", "ENABLE_CLOUDFLARE_TUNNEL": "false", "GRADIO_SERVER_PORT": "9876"},
            share_error=ValueError("Could not create share URL"),
        )
        gradio.setup_tunnel.assert_called()
        self.assertEqual(launch.call_args.args, (9876,))
        stop.assert_called_once_with(launch.return_value)

    def test_share_retries_until_the_relay_answers(self):
        setup = Mock(side_effect=[ValueError("connection refused"), ValueError("again"), "https://x.gradio.live"])
        stop = Mock(wait=Mock(return_value=False))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(start_gradio_share(setup, stop=stop), "https://x.gradio.live")
        self.assertEqual(setup.call_count, 3)
        self.assertEqual([call.args for call in stop.wait.call_args_list], [(5,), (15,)])
        self.assertIn("Creating Gradio share link (attempt 1 of 3)...", output.getvalue())
        self.assertIn("attempt 2 of 3 failed: again", output.getvalue())

    def test_share_times_out_stalled_tunnel_and_kills_it(self):
        import threading
        from gradio import tunneling as gradio_tunneling

        release = threading.Event()
        stalled_tunnel = Mock()
        stalled_tunnel.kill.side_effect = release.set

        def hung_setup():
            gradio_tunneling.CURRENT_TUNNELS.append(stalled_tunnel)
            release.wait(timeout=5)
            return "https://never.gradio.live"

        before = list(gradio_tunneling.CURRENT_TUNNELS)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(
                    start_gradio_share(
                        hung_setup,
                        stop=Mock(wait=Mock(return_value=False)),
                        attempts=1,
                        attempt_timeout=0.05,
                    )
                )
            stalled_tunnel.kill.assert_called_once()
            self.assertIn("timed out after", output.getvalue())
        finally:
            release.set()
            gradio_tunneling.CURRENT_TUNNELS[:] = before

    def test_share_cancels_promptly_on_stop_during_stalled_attempt(self):
        import threading
        import time
        from gradio import tunneling as gradio_tunneling

        stop = threading.Event()
        started = threading.Event()
        release = threading.Event()
        stalled_tunnel = Mock()
        stalled_tunnel.kill.side_effect = release.set

        def hung_setup():
            gradio_tunneling.CURRENT_TUNNELS.append(stalled_tunnel)
            started.set()
            release.wait(timeout=5)
            return "https://never.gradio.live"

        def trigger_stop():
            started.wait(timeout=2)
            stop.set()

        before = list(gradio_tunneling.CURRENT_TUNNELS)
        try:
            threading.Thread(target=trigger_stop, daemon=True).start()
            t0 = time.monotonic()
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(
                    start_gradio_share(
                        hung_setup,
                        stop=stop,
                        attempts=3,
                        attempt_timeout=10.0,
                    )
                )
            self.assertLess(time.monotonic() - t0, 1.0)
            stalled_tunnel.kill.assert_called_once()
            self.assertNotIn("failed:", output.getvalue())
        finally:
            release.set()
            gradio_tunneling.CURRENT_TUNNELS[:] = before

    def test_share_kills_late_tunnel_after_timeout_without_killing_next_attempt(self):
        import threading
        from gradio import tunneling as gradio_tunneling

        release_first = threading.Event()
        first_cleaned = threading.Event()
        late_tunnel = Mock(url="https://late.gradio.live")
        late_tunnel.kill.side_effect = first_cleaned.set
        active_tunnel = Mock(url="https://good.gradio.live")
        calls = 0

        def flaky_setup():
            nonlocal calls
            calls += 1
            if calls == 1:
                # Simulates stalling in HTTP/download before appending to CURRENT_TUNNELS.
                release_first.wait(timeout=5)
                gradio_tunneling.CURRENT_TUNNELS.append(late_tunnel)
                return late_tunnel.url
            gradio_tunneling.CURRENT_TUNNELS.append(active_tunnel)
            release_first.set()
            return active_tunnel.url

        before = list(gradio_tunneling.CURRENT_TUNNELS)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                url = start_gradio_share(
                    flaky_setup,
                    stop=Mock(wait=Mock(return_value=False)),
                    attempts=2,
                    delays=(0,),
                    attempt_timeout=0.05,
                )
            self.assertEqual(url, "https://good.gradio.live")
            self.assertTrue(first_cleaned.wait(timeout=2))
            late_tunnel.kill.assert_called_once()
            active_tunnel.kill.assert_not_called()
        finally:
            release_first.set()
            gradio_tunneling.CURRENT_TUNNELS[:] = before

    def test_share_gives_up_after_its_attempts_or_on_shutdown(self):
        setup = Mock(side_effect=ValueError("refused\nfrpc log"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(start_gradio_share(setup, stop=Mock(wait=Mock(return_value=False))))
            self.assertEqual(setup.call_count, 3)
            setup.reset_mock()
            self.assertIsNone(start_gradio_share(setup, stop=Mock(wait=Mock(return_value=True))))
            self.assertEqual(setup.call_count, 1)

    def test_cloudflare_retries_when_process_exits_without_public_url(self):
        import subprocess

        first = Mock(
            stdout=io.StringIO('ERR Post "https://api.trycloudflare.com/tunnel": 502 Bad Gateway\n'),
            returncode=1,
        )
        first.poll.return_value = 1
        second = Mock(
            stdout=io.StringIO("INF |  https://retry-works.trycloudflare.com  |\n"),
            returncode=None,
        )
        second.poll.return_value = None
        output = io.StringIO()
        with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(
            subprocess, "Popen", side_effect=[first, second]
        ) as popen, contextlib.redirect_stdout(output):
            tunnel = public_url.launch_cloudflare(
                7860,
                cache_dir=Path("cache"),
                attempts=3,
                delays=(0, 0),
                attempt_timeout=5.0,
            )
            self.assertIsNotNone(tunnel)
            self.assertEqual(tunnel.wait_for_url(timeout=5), "https://retry-works.trycloudflare.com")
            public_url.stop_cloudflare(tunnel)
        self.assertEqual(popen.call_count, 2)
        first.wait.assert_called()
        second.terminate.assert_called_once()
        self.assertIn("Cloudflare attempt 1 of 3 did not return a public URL", output.getvalue())
        self.assertIn("Public Cloudflare URL: https://retry-works.trycloudflare.com", output.getvalue())

    def test_cloudflare_retries_when_process_stalls_without_public_url(self):
        import subprocess
        import threading

        release_stalled = threading.Event()

        class BlockingStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return self

            def __next__(self):
                release_stalled.wait(timeout=5)
                raise StopIteration

        stalled = Mock(stdout=BlockingStream(), returncode=None)
        stalled.poll.return_value = None
        stalled.terminate.side_effect = release_stalled.set
        healthy = Mock(
            stdout=io.StringIO("https://after-timeout.trycloudflare.com\n"),
            returncode=None,
        )
        healthy.poll.return_value = None
        output = io.StringIO()
        try:
            with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(
                subprocess, "Popen", side_effect=[stalled, healthy]
            ) as popen, contextlib.redirect_stdout(output):
                tunnel = public_url.launch_cloudflare(
                    7860,
                    cache_dir=Path("cache"),
                    attempts=2,
                    delays=(0,),
                    attempt_timeout=0.05,
                )
                self.assertEqual(tunnel.wait_for_url(timeout=5), "https://after-timeout.trycloudflare.com")
                public_url.stop_cloudflare(tunnel)
            self.assertEqual(popen.call_count, 2)
            stalled.terminate.assert_called_once()
            healthy.terminate.assert_called_once()
            self.assertIn("timed out after 0.05s", output.getvalue())
            self.assertIn("Public Cloudflare URL: https://after-timeout.trycloudflare.com", output.getvalue())
        finally:
            release_stalled.set()

    def test_cloudflare_stops_promptly_when_cancelled_during_stalled_attempt(self):
        import subprocess
        import threading
        import time

        stop = threading.Event()
        started = threading.Event()
        release = threading.Event()

        class BlockingStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return self

            def __next__(self):
                started.set()
                release.wait(timeout=5)
                raise StopIteration

        stalled = Mock(stdout=BlockingStream(), returncode=None)
        stalled.poll.return_value = None
        stalled.terminate.side_effect = release.set
        output = io.StringIO()
        try:
            with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(
                subprocess, "Popen", return_value=stalled
            ) as popen, contextlib.redirect_stdout(output):
                tunnel = public_url.launch_cloudflare(
                    7860,
                    cache_dir=Path("cache"),
                    stop=stop,
                    attempts=3,
                    delays=(5, 10),
                    attempt_timeout=10.0,
                )
                self.assertTrue(started.wait(timeout=2))
                t0 = time.monotonic()
                stop.set()
                self.assertIsNone(tunnel.wait_for_url(timeout=2))
                public_url.stop_cloudflare(tunnel)
                self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(popen.call_count, 1)
            stalled.terminate.assert_called_once()
            self.assertNotIn("did not return a public URL", output.getvalue())
            self.assertNotIn("exited without a public URL", output.getvalue())
        finally:
            release.set()

    def test_cloudflare_gives_up_after_exhausting_attempts(self):
        import subprocess

        def make_failed(*args, **kwargs):
            proc = Mock(stdout=io.StringIO("ERR failed to request quick Tunnel\n"), returncode=1)
            proc.poll.return_value = 1
            return proc

        output = io.StringIO()
        with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(
            subprocess, "Popen", side_effect=make_failed
        ) as popen, contextlib.redirect_stdout(output):
            tunnel = public_url.launch_cloudflare(
                7860,
                cache_dir=Path("cache"),
                attempts=3,
                delays=(0, 0),
                attempt_timeout=5.0,
            )
            self.assertIsNone(tunnel.wait_for_url(timeout=5))
            self.assertEqual(tunnel.poll(), 1)
            public_url.stop_cloudflare(tunnel)
        self.assertEqual(popen.call_count, 3)
        self.assertIn("Cloudflare exited without a public URL after 3 attempts", output.getvalue())

    def test_cloudflare_retries_on_transient_spawn_error(self):
        import subprocess

        healthy = Mock(
            stdout=io.StringIO("https://after-spawn-error.trycloudflare.com\n"),
            returncode=None,
        )
        healthy.poll.return_value = None
        output = io.StringIO()
        with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(
            subprocess, "Popen", side_effect=[OSError("temporary failure"), healthy]
        ) as popen, contextlib.redirect_stdout(output):
            tunnel = public_url.launch_cloudflare(
                7860,
                cache_dir=Path("cache"),
                attempts=2,
                delays=(0,),
                attempt_timeout=5.0,
            )
            self.assertEqual(tunnel.wait_for_url(timeout=5), "https://after-spawn-error.trycloudflare.com")
            public_url.stop_cloudflare(tunnel)
        self.assertEqual(popen.call_count, 2)
        self.assertIn("temporary failure", output.getvalue())

    def test_cloudflare_stops_promptly_during_retry_backoff(self):
        import subprocess
        import threading
        import time

        first_started = threading.Event()

        def make_failed(*args, **kwargs):
            first_started.set()
            proc = Mock(stdout=io.StringIO("ERR failed\n"), returncode=1)
            proc.poll.return_value = 1
            return proc

        output = io.StringIO()
        with patch.object(public_url, "cloudflared_binary", return_value="cloudflared"), patch.object(
            subprocess, "Popen", side_effect=make_failed
        ) as popen, contextlib.redirect_stdout(output):
            tunnel = public_url.launch_cloudflare(
                7860,
                cache_dir=Path("cache"),
                attempts=3,
                delays=(30, 30),
                attempt_timeout=5.0,
            )
            self.assertTrue(first_started.wait(timeout=2))
            # Give the supervisor a moment to enter the 30s backoff wait.
            time.sleep(0.1)
            t0 = time.monotonic()
            public_url.stop_cloudflare(tunnel)
            self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(popen.call_count, 1)

    def test_local_only_starts_no_tunnel(self):
        launch, _, gradio = self.run_launcher({"ENABLE_CLOUDFLARE_TUNNEL": "false"})
        launch.assert_not_called()
        gradio.setup_tunnel.assert_not_called()

    def test_failed_server_starts_no_tunnel(self):
        launch, _, gradio = self.run_launcher({}, started=False)
        launch.assert_not_called()
        gradio.setup_tunnel.assert_not_called()

    def test_interrupted_tunnel_start_still_closes_the_server(self):
        self.run_launcher({}, launch_error=KeyboardInterrupt())

    def test_tunnel_cleanup_failure_still_closes_the_server(self):
        self.run_launcher({}, stop_error=ProcessLookupError())

    def test_modal_disables_both_public_tunnels(self):
        tree = ast.parse((ROOT / "modal_h3.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "service_env")
        namespace = dict(os=os, ROOT=ROOT, COMFY=ROOT, CONFIG=ROOT, OUTPUT=ROOT, DATA=ROOT, COMFY_PORT=8188,
                         DRAMA3_SGLANG_VENV=ROOT, DRAMA3_SGLANG_DATA=ROOT, AUDIO_TOOLS_VENV=ROOT, DUB_TOOLS_VENV=ROOT,
                         MOSS_PYTHON_VENV=ROOT, COHERE_TRANSCRIBE_VENV=ROOT, DIARIZATION_VENV=ROOT, LIP_SYNC_VENV=ROOT, KANDINSKY_IMAGESR_VENV=ROOT,
                         UNLIMITED_SVG_VENV=ROOT, VIDU_S3_VENV=ROOT, NEMOTRON_VENV=ROOT, NEMOTRON_DATA=ROOT,
                         VLLM_OMNI_VENV=ROOT, BREEZE_OMNI_VENV=ROOT, BREEZE_OMNI_DATA=ROOT, HARU_SERVING_DATA=ROOT,
                         SGLANG_OMNI_VENV=ROOT, BASALT_DIR=ROOT, BASALT_DATA=ROOT, GPT_IMAGE_SECRET_ENVS=(),
                         MODELS=ROOT, VOL="test-volume")
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<modal env>", "exec"), namespace)
        environment = namespace["service_env"]()
        self.assertEqual(environment["ENABLE_CLOUDFLARE_TUNNEL"], "false")
        self.assertEqual(environment["GRADIO_SHARE"], "false")
        self.assertEqual(environment["H3_AUDIO_TOOLS_VENV"], ROOT.as_posix())
        self.assertEqual(environment["H3_DUB_TOOLS_VENV"], ROOT.as_posix())
        self.assertEqual(environment["H3_MOSS_PYTHON_VENV"], ROOT.as_posix())
        self.assertEqual(environment["H3_COHERE_TRANSCRIBE_VENV"], ROOT.as_posix())
        self.assertEqual(environment["H3_DIARIZATION_VENV"], ROOT.as_posix())

    def test_run_h3_enables_both_cloudflare_and_gradio_share_by_default(self):
        launcher = (ROOT / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn('ENABLE_CLOUDFLARE_TUNNEL="${ENABLE_CLOUDFLARE_TUNNEL:-true}"', launcher)
        self.assertIn('GRADIO_SHARE="${GRADIO_SHARE:-true}"', launcher)
        self.assertIn(
            "export COMFY_DIR GRADIO_OUTPUT_DIR GRADIO_SERVER_NAME GRADIO_SERVER_PORT ENABLE_CLOUDFLARE_TUNNEL GRADIO_SHARE",
            launcher,
        )
        self.assertIn('export ENABLE_CLOUDFLARE_TUNNEL="$ENABLE_CLOUDFLARE_TUNNEL"', launcher)
        self.assertIn('export GRADIO_SHARE="$GRADIO_SHARE"', launcher)
