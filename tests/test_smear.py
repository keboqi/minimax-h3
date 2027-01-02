"""Routing and failure recovery for the optional Smear executables."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from h3_app import media_tools, smear
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from h3_app.storyboard import clip


def result(stdout="", code=0):
    return subprocess.CompletedProcess([], code, stdout, "diagnostic")


class SmearTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, H3_SMEAR="1"))
        self.which = self.enterContext(
            patch.object(smear.shutil, "which", side_effect=lambda name: name)
        )
        self.run = self.enterContext(patch.object(media_tools, "run_media_process"))
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_probe_native_then_disabled_or_missing(self):
        self.run.return_value = result('{"format":{"duration":"3.5"}}')
        for mode, available in (("1", True), ("off", True), ("1", False)):
            os.environ["H3_SMEAR"] = mode
            if not available:
                self.which.side_effect = lambda name: None
            self.assertEqual(media_tools.probe_audio_seconds(self.root / "a.mp3"), 3.5)
        self.assertEqual(
            [c.args[0][0] for c in self.run.call_args_list],
            ["smear-probe", "ffprobe", "ffprobe"],
        )

    def test_unusable_native_metadata_retries_original_query(self):
        good = result(
            '{"format":{"duration":"2"},"streams":[{"codec_type":"video","width":320,'
            '"height":240,"pix_fmt":"yuv420p","avg_frame_rate":"24/1"}]}'
        )
        for failure in (
            result("broken"),
            result("{}"),
            result('{"format":{"duration":"NaN"}}'),
            result(code=1),
            FileNotFoundError(),
            subprocess.TimeoutExpired("smear-probe", 1),
        ):
            with self.subTest(failure=failure):
                self.run.reset_mock()
                self.run.side_effect = [failure, good]
                self.assertEqual(
                    media_tools.probe_video_metadata(self.root / "a.mp4").frame_count,
                    48,
                )
                first, retry = [c.args[0] for c in self.run.call_args_list]
                self.assertEqual(first, ["smear-probe", *retry[1:]])
                self.assertEqual(retry[0], "ffprobe")

    def test_corrupt_copy_is_removed_before_ffmpeg_and_existing_destination_survives_failure(
        self,
    ):
        target = self.root / "track.m4a"
        target.write_bytes(b"previous")

        def invoke(cmd, **kwargs):
            partial = Path(cmd[-1])
            self.assertFalse(partial.exists())
            self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")
            partial.write_bytes(b"truncated")
            return result(code=int(cmd[0] == "ffmpeg"))

        self.run.side_effect = invoke
        with self.assertRaises(H3Error):
            media_tools.extract_lossless_audio("video.mp4", target)
        self.assertEqual(
            [c.args[0][0] for c in self.run.call_args_list], ["smear", "ffmpeg"]
        )
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_cancellation_does_not_retry(self):
        self.run.side_effect = JobCancelled()
        with self.assertRaises(JobCancelled):
            media_tools.extract_lossless_audio("video.mp4", self.root / "track.m4a")
        self.run.assert_called_once()

    def test_storyboard_requires_faststart_for_native_copy(self):
        movie = (24).to_bytes(4, "big") + b"moov" + bytes(16)
        media = (12).to_bytes(4, "big") + b"mdat" + bytes(4)
        target = self.root / "out.mp4"

        def invoke(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(content if cmd[0] == "smear" else b"retry")
            return result()

        with patch.object(clip, "run_media_process", side_effect=invoke) as runner:
            for content in (movie + media, media + movie):
                clip._ffmpeg(
                    ["-i", "a.mp4", "-c", "copy", "-movflags", "+faststart"],
                    target,
                    "failed",
                    timeout=10,
                    copy=True,
                )
                self.assertEqual(
                    target.read_bytes(),
                    content if content.startswith(movie) else b"retry",
                )
            self.assertEqual(
                [c.args[0][0] for c in runner.call_args_list],
                ["smear", "smear", "ffmpeg"],
            )

    def test_storyboard_retries_failed_copy_and_skips_smear_for_encoding(self):
        def invoke(cmd, **kwargs):
            if cmd[0] == "smear":
                raise subprocess.TimeoutExpired(cmd, 1)
            Path(cmd[-1]).write_bytes(b"ffmpeg output")
            return result()

        with patch.object(clip, "run_media_process", side_effect=invoke) as runner:
            for copy in (True, False):
                out = clip._ffmpeg(
                    ["-i", "a.mp4", "-c", "copy" if copy else "libx264"],
                    self.root / "out.mp4",
                    "failed",
                    timeout=10,
                    copy=copy,
                )
                self.assertEqual(out.read_bytes(), b"ffmpeg output")
            self.assertEqual(
                [c.args[0][0] for c in runner.call_args_list],
                ["smear", "ffmpeg", "ffmpeg"],
            )
