"""Host RAM/process accounting and base managed HTTP server lifecycle tests."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from h3_app.drama3.serving import checkpoint as cp, server
from h3_app.errors import H3Error

GIB = 2**30


class HostTests(unittest.TestCase):
    def test_proc_parser_handles_spaces_parentheses_and_excludes_other_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for pid, group, session, state in (
                (10, 10, 10, "S"),
                (11, 10, 10, "S"),
                (12, 20, 20, "S"),
                (13, 10, 10, "Z"),
            ):
                directory = root / str(pid)
                directory.mkdir()
                fields = [state, "1", str(group), str(session)] + ["0"] * 15 + ["123"]
                (directory / "stat").write_text(f"{pid} (worker (test)) " + " ".join(fields))
            self.assertEqual(set(cp.group_processes(10, root)), {10, 11})
            self.assertEqual(cp.process_info(11, root).started, 123)

    def test_ram_is_bounded_by_parent_cgroup_and_current_usage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            proc, cgroup = root / "proc", root / "cgroup"
            (proc / "self").mkdir(parents=True)
            (cgroup / "child").mkdir(parents=True)
            (proc / "meminfo").write_text("MemAvailable: 104857600 kB\n")
            (proc / "self/cgroup").write_text("0::/child\n")
            (cgroup / "memory.max").write_text(str(40 * GIB))
            (cgroup / "memory.current").write_text(str(20 * GIB))
            (cgroup / "child/memory.max").write_text("max")
            self.assertEqual(cp.available_ram(proc, cgroup), 20 * GIB)

            # Reclaimable clean file page cache in cgroup v2 memory.stat counts as available,
            # while shmem/tmpfs and dirty pages remain excluded.
            (cgroup / "memory.max").write_text(str(180 * GIB))
            (cgroup / "memory.current").write_text(str(119 * GIB))
            (cgroup / "memory.stat").write_text(
                f"anon {5 * GIB}\n"
                f"file {114 * GIB}\n"
                f"inactive_file {74 * GIB}\n"
                f"active_file {30 * GIB}\n"
                f"shmem {10 * GIB}\n"
                f"file_dirty {2 * GIB}\n"
                f"file_writeback 0\n"
                f"slab_reclaimable {1 * GIB}\n"
            )
            (proc / "meminfo").write_text(f"MemAvailable: {170 * 1024 * 1024} kB\n")
            # effective_used = 119 - ((74 + 30 - 2) + 1) = 16 GiB -> 180 - 16 = 164 GiB
            self.assertEqual(cp.available_ram(proc, cgroup), 164 * GIB)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        settings = SimpleNamespace(
            venv=root / "venv",
            data_dir=root / "data",
            runtime_dir=root / "data",
            media_dir=root / "data" / "media",
            model_root=root / "models",
            port=8097,
            checkpoint="nvfp4",
            start_timeout=30.0,
            request_timeout=30.0,
            image_room_gib=48.0,
            sleep_mode="auto",
            footprint_mib=lambda _total=None: 24 * 1024.0,
        )
        self.server = server.SglangOmniServer(settings)
        self.server.command = lambda: ["python", "-m", "h3_app.serve"]
        self.server.process = MagicMock(pid=10)
        self.server.process.poll.return_value = None
        self.server.healthy = MagicMock(return_value=True)
        mock = patch.object(server, "gpu_memory", return_value=None)
        mock.start()
        self.addCleanup(mock.stop)

    def test_preload_never_stops_the_audio_tools_worker_to_make_room(self):
        self.server.process = None
        with patch.object(server, "gpu_memory", return_value=(1024, 100000, "audio tools")), \
                patch.object(server, "reclaim_audio_tools", return_value=None) as reclaim:
            with self.assertRaisesRegex(H3Error, "needs about"):
                self.server.ensure_ready(lambda: None, evict=False)
            reclaim.assert_not_called()
            with self.assertRaisesRegex(H3Error, "needs about"):
                self.server.ensure_ready(lambda: None)
            reclaim.assert_called_once()

    def test_active_speech_prevents_release_without_serializing_requests(self):
        def speech(*args, **kwargs):
            self.assertEqual(self.server._active_requests, 1)
            with self.assertRaisesRegex(H3Error, "still active"):
                self.server.release()
            return MagicMock(ok=True, content=b"wav")

        with patch.object(self.server.http(), "post", side_effect=speech):
            self.assertEqual(self.server.speech({}), b"wav")
        self.assertEqual(self.server._active_requests, 0)

    def test_timeout_marks_uncertain_and_explicit_unload_stops_all(self):
        with patch.object(self.server.http(), "post", side_effect=requests.Timeout):
            with self.assertRaises(requests.Timeout):
                self.server.speech({})
        self.assertTrue(self.server._uncertain_request)
        with patch.object(server, "stop_all") as stop, patch.object(server, "release_all") as release:
            server.release_for_job("unload")
            stop.assert_called_once()
            release.assert_not_called()

    def test_launch_failure_marks_sleep_disabled_without_retrying(self):
        self.server.process = None
        with patch.object(self.server, "_start") as start, \
                patch.object(self.server, "_wait_healthy", side_effect=H3Error("bad launch")), \
                patch.object(self.server, "stop") as stop:
            with self.assertRaisesRegex(H3Error, "bad launch"):
                self.server.ensure_ready(lambda: None)
        start.assert_called_once()
        stop.assert_called_once()
        self.assertTrue(self.server._sleep_disabled)


if __name__ == "__main__":
    unittest.main()
