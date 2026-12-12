"""Offline tests for the Modal builder's pinned source downloads."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import h3_modal_sources as sources


class SourceTests(unittest.TestCase):
    @patch("h3_modal_sources.time.sleep")
    @patch("h3_modal_sources.subprocess.run")
    def test_retry_only_fetch_and_keep_pin(self, run, sleep):
        run.side_effect = [None, None, subprocess.TimeoutExpired("git", 300), None, None]
        sources.checkout("repo", "abc", Path("node"))
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[2], commands[3])
        self.assertEqual(commands[2][-2:], ["origin", "abc"])
        self.assertEqual(commands[-1][-3:], ["checkout", "--detach", "abc"])
        sleep.assert_called_once_with(1)

    @patch("h3_modal_sources.time.sleep")
    @patch("h3_modal_sources.subprocess.run")
    def test_fetch_failure_stops_build_with_source_context(self, run, sleep):
        run.side_effect = [None, None] + [subprocess.CalledProcessError(1, "git")] * 3
        with TemporaryDirectory() as directory, self.assertRaisesRegex(RuntimeError, "repo at abc"):
            sources.install_nodes(Path(directory), {"node": ("repo", "abc")}, subtree_only=set())
        self.assertEqual(run.call_count, 5)
        self.assertEqual(sleep.call_count, 2)

    def test_parallel_checkouts_and_subtree_layout(self):
        started = Barrier(2, timeout=5)

        def checkout(url, ref, destination):
            started.wait()
            (destination / "comfyui").mkdir(parents=True)
            (destination / "comfyui" / "node.py").touch()
            (destination / "extra").touch()

        with TemporaryDirectory() as directory, patch.object(sources, "checkout", checkout):
            root = Path(directory)
            sources.install_nodes(root, {"full": ("a", "1"), "partial": ("b", "2")},
                                  subtree_only={"partial"})
            self.assertEqual(set(root.iterdir()), {root / "full", root / "partial"})
            self.assertTrue((root / "full" / "extra").is_file())
            self.assertEqual(list((root / "partial").iterdir()), [root / "partial" / "node.py"])
