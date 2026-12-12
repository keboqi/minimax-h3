"""Storyboard scenes from Media: model rules, preparing the clip with ffmpeg, continuing it, the graph and page."""

from dataclasses import replace
from functools import partial
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from h3_app import storyboard as sb
from h3_app.catalog import (
    DEFAULT_GEMINI_PROMPT_MODEL, H3_CONTINUATION_PREFIX_NODE, H3_ENCODE_AV_TAIL_NODE, H3_LOAD_AV_LATENT_NODE,
    H3_TAIL_FRAMES,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.prompt_writers import h3 as h3_writer
from h3_app.workflows import h3
from h3_app.workspace_store import WorkspaceStore
from h3_ui.storyboard import handlers as handlers_module
from h3_ui.storyboard import page as page_module
from h3_ui.storyboard.handlers import StoryboardHandlers, StoryboardServices
from h3_ui.storyboard.payload import board_payload
from tests.test_storyboard import PROFILE_VALUES, profile, write_latent
from tests.test_storyboard_graph import STORYBOARD, nodes
from tests.workflow_cases import H3_DEFAULTS


def probe(path, entries, stream="v:0"):
    return subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", stream, "-show_entries", entries,
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True,
    ).stdout.strip()


def make_video(path: Path, *, width=640, height=360, seconds=4.0, audio=True, rate=30):
    """A test pattern, at a frame rate other than 24 so conforming has work to do."""
    command = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
               f"testsrc=size={width}x{height}:rate={rate}:duration={seconds}"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}:sample_rate=44100"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", *(["-c:a", "aac"] if audio else []), "-shortest", str(path)]
    subprocess.run(command, check=True)
    return path


def media_board(*links, size=(320, 192)):
    """A scene from Media first, then generated scenes with ``links``."""
    document = sb.model.new_storyboard("Test", {**profile(), "width": size[0], "height": size[1]},
                                       [sb.new_media_scene(), *[sb.new_scene(f"S{i + 2}", f"prompt {i + 2}", link=link)
                                                                for i, link in enumerate(links)]])
    return document


class TakeMetadataTests(unittest.TestCase):
    def test_probe_is_shared_with_captions_and_invalidated_on_change(self):
        result = SimpleNamespace(returncode=0, stdout='{"streams":[{"nb_read_packets":"120","width":640}]}')
        with TemporaryDirectory() as directory, patch.object(sb.clip, "_run_media", return_value=result) as probe:
            path = Path(directory) / "take.mp4"
            path.write_bytes(b"one")
            self.assertEqual(sb.clip.video_frame_total(path), 120)
            self.assertEqual(sb.clip.take_metadata(str(path))[1]["width"], 640)
            self.assertEqual(probe.call_count, 1)
            path.write_bytes(b"new take")
            result.stdout = '{"streams":[]}'
            with self.assertRaises(H3Error):
                sb.clip.take_metadata(path)
            result.stdout = '{"streams":[{"nb_read_packets":"240"}]}'
            self.assertEqual(sb.clip.video_frame_total(path), 240)
            self.assertEqual(probe.call_count, 3)


class MediaSceneModelTests(unittest.TestCase):
    def test_a_media_scene_never_continues_but_the_next_scene_can(self):
        document = media_board("flow")
        document["scenes"].insert(0, sb.new_scene("Opening", "prompt"))
        document["scenes"][1]["link"] = sb.FLOW
        self.assertFalse(sb.flows_from_previous(document, 1))
        self.assertTrue(sb.flows_from_previous(document, 2))
        self.assertEqual(sb.affected_by(document, 0), [])
        self.assertEqual(sb.affected_by(document, 1), [2])
        self.assertEqual(sb.runs_as(document, 1), sb.VIDEO_FROM_MEDIA)

    def test_issues_ask_for_a_video_and_enough_of_it_for_a_continuing_scene(self):
        document = media_board("flow")
        self.assertEqual(sb.scene_issues(document, 0), ["Choose a video from Media or upload one"])
        self.assertEqual(sb.scene_issues(document, 1), ["Prepare scene 1 first: this scene continues its video"])
        self.assertEqual(sb.own_issues(document, 1), [])
        scene = document["scenes"][0]
        scene.update(video="clip.mp4", video_info={"width": 640, "height": 360, "seconds": 2.5, "audio": True})
        self.assertRegex(sb.scene_issues(document, 0)[0], "at least 3.0 s")
        document["scenes"][1]["link"] = sb.CUT
        self.assertEqual(sb.scene_issues(document, 0), [])

    def test_inputs_follow_range_fit_and_canvas_and_length_is_the_range(self):
        document = media_board()
        scene = document["scenes"][0]
        scene.update(video="/m/clip.mp4", video_info={"width": 640, "height": 360, "seconds": 10.0, "audio": False},
                     video_in=2.0, video_out=7.5)
        inputs = sb.scene_inputs(document, 0)
        self.assertEqual(inputs, {"kind": sb.MEDIA, "video": "clip.mp4", "in": 2.0, "out": 7.5, "fit": "resize",
                                  "size": [320, 192], "flow": False, "source_take": None})
        self.assertEqual(sb.new_seconds(document, 0), 5.5)
        scene["video_out"] = None
        self.assertEqual(sb.video_range(scene), (2.0, 10.0))
        self.assertEqual(sb.canvas({"width": 830, "height": 470}), (832, 480))
        with self.assertRaisesRegex(ValueError, "isn't generated"):
            sb.scene_request_values(document, 0, PROFILE_VALUES, 1)
        scene["fit"] = "stretch"
        with self.assertRaisesRegex(ValueError, "resize or crop"):
            sb.model.validate_scene(scene)

    def test_reshaping_keeps_about_the_pixel_count(self):
        self.assertEqual(sb.model.shaped_like({"width": 832, "height": 480}, 1080, 1920), (480, 832))
        width, height = sb.model.shaped_like({"width": 832, "height": 480}, 1000, 1000)
        self.assertEqual((width, height), (640, 640))

    def test_tail_matches_the_encode_node(self):
        self.assertEqual(sb.TAIL_FRAMES, H3_TAIL_FRAMES)
        self.assertEqual((sb.TAIL_FRAMES - 5) % 17, 0)
        self.assertGreaterEqual(sb.TAIL_FRAMES, max(sb.OVERLAP_FRAMES))


class MediaSceneServiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.store = WorkspaceStore(self.root / "state")
        self.runtime = RuntimeConfig(script_dir=self.root, comfy_url="http://comfy", comfy_dir=self.root / "comfy",
                                     models_config=self.root / "models.json", outputs_dir=self.root / "outputs")
        self.service = sb.StoryboardService(self.store, lambda: self.runtime)
        self.graphs = []
        self.handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=self.fake_take,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
        ))
        patcher = patch.object(handlers_module, "require_owner", lambda request: "a")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.storyboard_id = self.service.create("a", "Extend", {**profile(), "width": 320, "height": 192},
                                                 scenes=[sb.new_scene("Next", "what happens next")])
        _, self.media_id = self.service.add_media_scene("a", self.storyboard_id)
        self.service.move_scene("a", self.storyboard_id, self.media_id, -1)

    def tearDown(self):
        self.directory.cleanup()

    def test_failed_prepare_save_removes_only_the_unpublished_take_files(self):
        source = make_video(self.root / "intro.mp4", width=320, height=192)
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, source)
        board = self.service.prepare_media_scene("a", self.storyboard_id, self.media_id)
        original = sb.active_take(board, board["scenes"][0])
        directory = Path(original["video"]).parent
        before = set(directory.iterdir())
        with patch.object(self.service, "save", side_effect=OSError("save failed")):
            with self.assertRaisesRegex(OSError, "save failed"):
                self.service.prepare_media_scene("a", self.storyboard_id, self.media_id)
        self.assertEqual(set(directory.iterdir()), before)
        self.assertEqual(self.service.load("a", self.storyboard_id)["takes"], board["takes"])

    def test_continuation_rewrite_sends_trimmed_media_in_the_writers_supported_format(self):
        source = self.root / "three-colors.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=160x96:r=24:d=1",
             "-f", "lavfi", "-i", "color=lime:s=160x96:r=24:d=1",
             "-f", "lavfi", "-i", "color=blue:s=160x96:r=24:d=2", "-filter_complex", "concat=n=3:v=1:a=0",
             "-c:v", "libx264", str(source)], check=True,
        )
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, source)
        board = self.service.update_scene("a", self.storyboard_id, self.media_id, video_out=2.0)
        scene_id = board["scenes"][1]["id"]
        self.assertTrue(sb.flows_from_previous(board, 1))
        system_prompt = self.root / "prompt.txt"
        system_prompt.write_text("Write an H3 prompt.", encoding="utf-8")
        self.handlers.services = replace(
            self.handlers.services, enhance_prompt=partial(
                h3_writer.enhance_h3_prompt, runtime=SimpleNamespace(prompt_system_path=system_prompt),
            ),
        )

        def assert_green_frame(path):
            with Image.open(path) as image:
                red, green, blue = image.getpixel((0, 0))
            self.assertGreater(green, 200)
            self.assertLess(max(red, blue), 30)

        with patch.object(h3_writer.gemini, "Session") as session:
            client = session.return_value.__enter__.return_value
            client.file_part.side_effect = lambda path: {"frames": probe(path, "stream=nb_read_frames")}
            client.generate.return_value = {"candidates": [{"content": {"parts": [{"text": "Gemini rewrite"}]}}]}
            self.handlers.enhance("a", self.storyboard_id, scene_id, {
                "gemini_api_key": "test-key", "gemini_prompt_model": DEFAULT_GEMINI_PROMPT_MODEL,
            })
            parts = client.generate.call_args.args[1]
            self.assertIn("continues directly", parts[0]["text"])
            self.assertIn("preceding storyboard scene's video", parts[1]["text"])
            self.assertEqual(parts[2], {"frames": "48"})

        encode_image = h3_writer.openai_compatible.image_part

        def image_part(path):
            assert_green_frame(path)
            return encode_image(path)

        with (
            patch.object(h3_writer.openai_compatible, "complete", return_value="OpenAI rewrite") as complete,
            patch.object(h3_writer.openai_compatible, "image_part", side_effect=image_part) as image,
        ):
            self.handlers.enhance("a", self.storyboard_id, scene_id, {
                "prompt_writer_backend": "OpenAI-compatible", "openai_api_key": "test-key",
            })
            parts = complete.call_args.args[3]
            self.assertIn("continues directly", parts[0]["text"])
            self.assertIn("final frame of the preceding storyboard scene", parts[1]["text"])
            self.assertEqual(parts[2]["type"], "image_url")
            self.assertFalse(image.call_args.args[0].exists())

        def rewrite_local(**kwargs):
            assert_green_frame(kwargs["first_frame"])
            self.assertEqual(kwargs["task"], "i2av")
            self.assertIn("continues directly", kwargs["prompt"])
            return (
                "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
                "integrated_multimodal_description: [Shot 1] Local rewrite",
                "Enhanced",
            )

        with patch.object(h3_writer, "rewrite_local_h3_prompt", side_effect=rewrite_local):
            self.handlers.enhance("a", self.storyboard_id, scene_id, {"prompt_writer_backend": "Local MiniMax-H3 8B"})
        board = self.service.load("a", self.storyboard_id)
        self.assertIsNone(board["scenes"][0]["in_use"])
        self.assertEqual(board["scenes"][1]["prompt"], "integrated_multimodal_description: [Shot 1] Local rewrite")

        end_frame = self.root / "ending.png"
        Image.new("RGB", (64, 64), "navy").save(end_frame)
        self.service.set_mode("a", self.storyboard_id, scene_id, sb.FRAMES)
        self.service.set_scene_media("a", self.storyboard_id, scene_id, "last_image", str(end_frame))

        def rewrite_local_last_frame(**kwargs):
            assert_green_frame(kwargs["first_frame"])
            self.assertEqual(kwargs["task"], "fl2av")
            self.assertIsNotNone(kwargs["last_frame"])
            return (
                "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                "0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 3.00-second mark of the target video.\n\n"
                "integrated_multimodal_description: [Shot 1] Moves toward Picture 2.",
                "Enhanced",
            )

        with patch.object(h3_writer, "rewrite_local_h3_prompt", side_effect=rewrite_local_last_frame):
            self.handlers.enhance("a", self.storyboard_id, scene_id, {"prompt_writer_backend": "Local MiniMax-H3 8B"})
        rewritten_last = self.service.load("a", self.storyboard_id)["scenes"][1]["prompt"]
        self.assertNotIn("Picture 2", rewritten_last)
        self.assertIn("<Picture 1> (from [Shot 2]) aligns with the 3.00-second mark", rewritten_last)
        self.assertIn("Moves toward <Picture 1>.", rewritten_last)

    def fake_take(self, values, graph, outputs):
        self.graphs.append(graph)
        video = self.runtime.output_dir / f"{graph.output_prefix}_00001_.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        make_video(video, width=320, height=192, seconds=3, rate=24)
        latent = f"{graph.latent_output_prefix}_00001_.safetensors"
        write_latent(self.runtime.output_dir / latent, 39)
        outputs["latent"] = latent
        yield GenerationUpdate(str(video), "Completed")

    def board(self):
        return self.service.load("a", self.storyboard_id)

    def test_continuing_a_take_at_a_different_size_uses_its_video_tail(self):
        defaults = {**profile(), "width": 320, "height": 192, "latent_upscale": False}
        scenes = [sb.new_scene("Opening", "First shot"), sb.new_scene("Continue", "More action")]
        storyboard_id = self.service.create("a", "Size test", defaults, scenes=scenes)

        def render_take(values, graph, outputs):
            self.graphs.append(graph)
            video = self.runtime.output_dir / f"{graph.output_prefix}_00001_.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            make_video(video, width=values["width"], height=values["height"], seconds=4, rate=24)
            latent = f"{graph.latent_output_prefix}_00001_.safetensors"
            write_latent(self.runtime.output_dir / latent, 39 if graph.continuation_video else 0)
            outputs["latent"] = latent
            yield GenerationUpdate(str(video), "Completed")

        self.handlers.services = replace(self.handlers.services, generate_take=render_take)
        list(self.handlers.generate_scene(storyboard_id, scenes[0]["id"], profile={**defaults, "width": 384}))
        list(self.handlers.generate_scene(storyboard_id, scenes[1]["id"]))

        continued = self.graphs[1]
        self.assertIsNone(continued.continuation_source)
        staged = self.runtime.input_dir / continued.continuation_video
        self.assertEqual(probe(staged, "stream=width,height,nb_read_frames"), f"384,192,{sb.TAIL_FRAMES}")
        document = self.service.load("a", storyboard_id)
        self.assertEqual(sb.scene_states(document), [sb.DONE, sb.DONE])
        self.assertEqual([item["blend"] for item in self.service.clips(document)], [False, True])
        joined = self.service.render(document, self.root / "mixed-size.mp4")
        self.assertEqual(probe(joined, "stream=width,height,nb_read_frames"), "320,192,153")

        document = self.service.apply_profile("a", storyboard_id, {**defaults, "width": 384})
        joined = self.service.render(document, self.root / "outdated-size.mp4", include_outdated=True)
        self.assertEqual(probe(joined, "stream=width,height,nb_read_frames"), "384,192,153")

    def test_preparing_fits_the_range_to_the_canvas_and_cuts_its_tail(self):
        source = make_video(self.root / "wide.mp4", seconds=5, audio=False)
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(source))
        self.service.update_scene("a", self.storyboard_id, self.media_id, video_in=1.0, video_out=4.5, fit=sb.CROP)
        document = self.board()
        scene = document["scenes"][0]
        self.assertEqual(scene["video_info"], {"width": 640, "height": 360, "seconds": 5.0, "audio": False})
        self.assertTrue(Path(scene["video"]).is_relative_to(self.service.media_dir(self.storyboard_id)))
        self.assertEqual(sb.scene_states(document), [sb.DRAFT, sb.DRAFT])

        self.service.prepare_media_scene("a", self.storyboard_id, self.media_id)
        document = self.board()
        take = document["takes"][document["scenes"][0]["in_use"]]
        self.assertEqual(probe(take["video"], "stream=width,height,nb_read_frames"), "320,192,84")
        self.assertEqual(probe(take["video"], "stream=codec_type", "a:0"), "audio")
        self.assertEqual(probe(take["tail"], "stream=width,height,nb_read_frames"), f"320,192,{sb.TAIL_FRAMES}")
        self.assertEqual(sb.scene_states(document)[0], sb.DONE)

        # Fit makes it out of date; preparing again keeps only the new clip.
        self.service.update_scene("a", self.storyboard_id, self.media_id, fit=sb.RESIZE)
        self.assertEqual(sb.scene_states(self.board())[0], sb.OUTDATED)
        self.service.prepare_media_scene("a", self.storyboard_id, self.media_id)
        document = self.board()
        self.assertEqual(len(document["scenes"][0]["takes"]), 1)
        self.assertNotIn(take["id"], document["takes"])
        self.assertFalse(Path(take["video"]).exists() or Path(take["tail"]).exists())

    def test_generate_remaining_prepares_the_video_then_continues_its_tail(self):
        source = make_video(self.root / "clip.mp4", seconds=4)
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(source))
        staged = []

        def stage(path, category, reuse=False, *, runtime):
            staged.append((Path(path).name, category))
            return f"h3_gradio/{category}/tail.mp4"

        with patch.object(handlers_module, "stage_file", stage):
            statuses = [status for status, _ in self.handlers.generate_remaining(self.storyboard_id, SimpleNamespace())]
        document = self.board()
        self.assertEqual(sb.scene_states(document), [sb.DONE, sb.DONE])
        self.assertIn("Scene 1 prepared · 1 left.", statuses)
        media_take = document["takes"][document["scenes"][0]["in_use"]]
        self.assertEqual(staged, [(Path(media_take["tail"]).name, handlers_module.TAIL_CATEGORY)])
        (graph,) = self.graphs
        self.assertEqual(graph.continuation_video, "h3_gradio/storyboard_tails/tail.mp4")
        self.assertIsNone(graph.continuation_source)
        self.assertIsNone(graph.continuation_stage_source)
        next_take = document["takes"][document["scenes"][1]["in_use"]]
        self.assertEqual(next_take["inputs"]["source_take"], media_take["id"])

        # Joined at the canvas: all of the video, then the new footage after the shared frames.
        joined = self.service.render(document, self.root / "joined.mp4")
        self.assertEqual(probe(joined, "stream=width,height,nb_read_frames"), f"320,192,{96 + 72 - 39}")

    def test_render_validates_combined_opening_and_handoff_overlap_on_blended_middle_scene(self):
        source = make_video(self.root / "s1.mp4", seconds=4)
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(source))
        self.service.prepare_media_scene("a", self.storyboard_id, self.media_id)
        board, third_id = self.service.add_scene("a", self.storyboard_id)
        self.service.update_scene("a", self.storyboard_id, third_id, prompt="Final beat", link=sb.FLOW)
        middle_id = board["scenes"][1]["id"]

        # 75 frames >= TAIL_FRAMES (73), so it produces a continuation tail,
        # but 75 - 39 = 36 < 39 frames left for Scene 3's blend handoff.
        short_mid = self.root / "mid_75.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=#445566:s=320x192:r=24:d=4",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-frames:v", "75", "-t", f"{75 / 24:.6f}",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(short_mid)],
            check=True,
        )
        _, short_take = self.service.add_manual_take("a", self.storyboard_id, middle_id, short_mid)
        self.service.set_take_overlap("a", self.storyboard_id, middle_id, short_take, True)
        with patch.object(handlers_module, "stage_file", return_value="h3_gradio/storyboard_tails/tail.mp4"):
            list(self.handlers.generate_scene(self.storyboard_id, third_id))
        with self.assertRaisesRegex(H3Error, "shorter than the overlap the next scene continues"):
            self.service.render(self.board(), self.root / "bad_join.mp4")

        # Exact 78 frames (39 opening overlap + 39 handoff overlap, 0 unblended body frames) renders cleanly.
        exact_mid = self.root / "mid_78.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=#445566:s=320x192:r=24:d=4",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-frames:v", "78", "-t", f"{78 / 24:.6f}",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(exact_mid)],
            check=True,
        )
        _, exact_take = self.service.add_manual_take("a", self.storyboard_id, middle_id, exact_mid)
        self.service.use_take("a", self.storyboard_id, middle_id, exact_take)
        self.service.set_take_overlap("a", self.storyboard_id, middle_id, exact_take, True)
        rendered = self.service.render(self.board(), self.root / "exact_join.mp4")
        self.assertEqual(probe(rendered, "stream=width,height,nb_read_frames"), f"320,192,{96 + 39 + (72 - 39)}")

    def test_render_trims_aac_padding_and_crossfades_audio_across_media_continuation(self):
        import av
        import numpy as np

        # Scene 1: 4.0 s uploaded clip (48 kHz continuous 440 Hz tone) -> conformed 96 frames.
        source = self.root / "tone_s1.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "color=c=#336699:s=320x192:r=30:d=4",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", str(source)],
            check=True,
        )
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(source))

        # Scene 2: 3.0 s continuing H3-style clip (32 kHz AAC, 72 frames, 39-frame overlap) at higher gain
        # so we can verify both zero silence dropout and a smooth 250 ms crossfade at t = 3.75..4.00 s.
        def tone_take(_values, graph, outputs):
            video = self.runtime.output_dir / f"{graph.output_prefix}_00001_.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i", "color=c=#336699:s=320x192:r=24:d=3",
                 "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=3,volume=3.0",
                 "-frames:v", "72", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", str(video)],
                check=True,
            )
            latent = f"{graph.latent_output_prefix}_00001_.safetensors"
            write_latent(self.runtime.output_dir / latent, 39)
            outputs["latent"] = latent
            yield GenerationUpdate(str(video), "Completed")

        handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=tone_take,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
        ))
        with patch.object(handlers_module, "stage_file", return_value="h3_gradio/storyboard_tails/tail.mp4"):
            list(handlers.generate_remaining(self.storyboard_id, SimpleNamespace()))

        joined = self.service.render(self.board(), self.root / "joined_audio.mp4")
        wav_path = self.root / "joined_audio.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(joined), "-c:a", "pcm_f32le", str(wav_path)], check=True)
        with av.open(str(wav_path)) as container:
            stream = container.streams.audio[0]
            sr = stream.rate
            samples = np.concatenate([frame.to_ndarray() for frame in container.decode(stream)], axis=-1).reshape(-1, 2).T

        expected_seconds = (96 + 72 - 39) / 24.0
        self.assertAlmostEqual(samples.shape[1] / sr, expected_seconds, delta=0.025)

        def rms(start_s, end_s):
            seg = samples[0, int(start_s * sr):int(end_s * sr)]
            return float(np.sqrt(np.mean(seg ** 2)))

        # No AAC trailing-silence dropout anywhere across the join (t = 3.70..4.10 s).
        for ms in range(3700, 4100, 5):
            self.assertGreater(rms(ms / 1000.0, (ms + 5) / 1000.0), 0.04, f"silence dropout near {ms} ms")

        # Level ramps smoothly inside the 250 ms crossfade [3.75, 4.00) instead of hard-stepping at 4.00 s.
        before = rms(3.40, 3.65)
        mid = rms(3.84, 3.92)
        after = rms(4.10, 4.35)
        self.assertGreater(after, before * 2.0)
        self.assertGreater(mid, before * 1.25)
        self.assertLess(mid, after * 0.98)

    def test_probe_prefers_video_stream_duration_when_audio_track_runs_longer(self):
        source = self.root / "longer_audio.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc=size=320x192:rate=24:duration=4.0",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4.8",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)],
            check=True,
        )
        info = sb.clip.probe(source)
        self.assertEqual((info["width"], info["height"], info["seconds"], info["audio"]), (320, 192, 4.0, True))

        # A video stream delayed after audio start_time reports its timeline end (1.0 + 4.0 = 5.0 s),
        # keeping all 96 video frames through conform and cut_tail.
        delayed = self.root / "delayed_video.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-itsoffset", "1.0", "-f", "lavfi", "-i", "testsrc=size=320x192:rate=24:duration=4.0",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5.0",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(delayed)],
            check=True,
        )
        delayed_info = sb.clip.probe(delayed)
        self.assertEqual((delayed_info["width"], delayed_info["height"], delayed_info["seconds"], delayed_info["audio"]),
                         (320, 192, 5.0, True))
        conformed = sb.clip.conform(
            delayed, self.root / "delayed_conformed.mp4", start=0.0, end=delayed_info["seconds"],
            fit=sb.RESIZE, width=320, height=192, has_audio=True,
        )
        conformed_frames = sb.clip.video_frame_total(conformed)
        self.assertEqual(conformed_frames, 96)
        tail = sb.clip.cut_tail(conformed, self.root / "delayed_tail.mp4", frames=conformed_frames)
        self.assertEqual(sb.clip.video_frame_total(tail), sb.TAIL_FRAMES)

    def test_conform_clamps_short_stream_overhang_without_apad_silence_but_keeps_long_silent_endings(self):
        import av
        import numpy as np

        # 30 fps clip (4.037 s audio, 4.067 s video): rounding to 98 frames (4.083 s) used to append
        # 46 ms of apad digital silence onto the tail; clamping to 96 frames keeps real audio to the end.
        non_24 = self.root / "non_24fps_4037.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc2=size=320x192:rate=30:duration=4.037",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4.037",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(non_24)],
            check=True,
        )
        info = sb.clip.probe(non_24)
        conformed = sb.clip.conform(
            non_24, self.root / "non_24fps_conformed.mp4", start=0.0, end=info["seconds"],
            fit=sb.RESIZE, width=320, height=192, has_audio=True,
        )
        total = sb.clip.video_frame_total(conformed)
        self.assertEqual(total, 96)
        tail = sb.clip.cut_tail(conformed, self.root / "non_24fps_tail.mp4", frames=total)
        with av.open(str(tail)) as container:
            resampler = av.audio.resampler.AudioResampler(format="fltp")
            chunks = [
                rf.to_ndarray()
                for packet in container.demux(audio=0)
                for frame in packet.decode()
                for rf in resampler.resample(frame)
            ]
            audio = np.concatenate(chunks, axis=1)
        # Final 5 ms (240 samples @ 48 kHz) still carries the continuous tone rather than apad zeros.
        self.assertGreater(float(np.abs(audio[:, -240:]).max()), 0.05)

        # A genuinely shorter soundtrack (3.0 s audio on a 5.0 s video) is NOT truncated.
        silent_ending = self.root / "silent_ending.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc=size=320x192:rate=24:duration=5.0",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.0",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(silent_ending)],
            check=True,
        )
        silent_info = sb.clip.probe(silent_ending)
        silent_conformed = sb.clip.conform(
            silent_ending, self.root / "silent_ending_conformed.mp4", start=0.0, end=silent_info["seconds"],
            fit=sb.RESIZE, width=320, height=192, has_audio=True,
        )
        self.assertEqual(sb.clip.video_frame_total(silent_conformed), 120)

    def test_probe_stream_ends_accounts_for_negative_stream_start_without_shrinking_probe(self):
        import json

        payload = json.dumps({
            "format": {"start_time": "0.000000", "duration": "4.000000"},
            "streams": [
                {"codec_type": "video", "width": 320, "height": 192, "start_time": "-0.025000", "duration": "4.000000"},
                {"codec_type": "audio", "start_time": "-0.025000", "duration": "4.000000"},
            ],
        })
        fake_proc = SimpleNamespace(returncode=0, stdout=payload, stderr="")
        with patch.object(sb.clip, "_run_media", return_value=fake_proc):
            video_end, audio_end = sb.clip._probe_stream_ends("fake.mp4")
            info = sb.clip.probe("fake.mp4")
        self.assertAlmostEqual(video_end, 3.975, places=6)
        self.assertAlmostEqual(audio_end, 3.975, places=6)
        self.assertEqual(info["seconds"], 4.0)

    def test_payload_carries_the_clip_canvas_fit_and_preview_frames(self):
        source = make_video(self.root / "clip.mp4", seconds=4)
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(source))
        data = board_payload(self.storyboard_id, self.board())
        scene = data["scenes"][0]
        self.assertEqual((scene["kind"], scene["runs_as"], scene["seconds"]), (sb.MEDIA, sb.VIDEO_FROM_MEDIA, 4.0))
        video = scene["video"]
        self.assertEqual((video["fit"], video["canvas"], video["continued"]), ("resize", [320, 192], True))
        self.assertEqual((video["clip"]["width"], video["clip"]["height"], video["clip"]["audio"]), (640, 360, True))
        self.assertIn("which=last", video["stills"]["last"])
        self.assertIn("end=4.000", video["stills"]["last"])
        self.assertEqual(data["scenes"][1]["kind"], "generated")
        self.assertIsNone(data["scenes"][1]["video"])

    def test_matching_the_video_shape_only_before_anything_is_generated(self):
        source = make_video(self.root / "tall.mp4", width=360, height=640, seconds=4)
        self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(source))
        self.service.match_video_shape("a", self.storyboard_id, self.media_id)
        self.assertEqual(sb.canvas(self.board()["profile"]), (192, 320))
        with patch.object(handlers_module, "stage_file", lambda *args, **kwargs: "h3_gradio/tail.mp4"):
            list(self.handlers.generate_remaining(self.storyboard_id, SimpleNamespace()))
        self.assertFalse(board_payload(self.storyboard_id, self.board())["scenes"][0]["video"]["can_reshape"])
        with self.assertRaisesRegex(H3Error, "already generated"):
            self.service.match_video_shape("a", self.storyboard_id, self.media_id)

    def test_only_a_media_scene_takes_a_video_or_a_range(self):
        board = self.board()
        generated = board["scenes"][1]["id"]
        with self.assertRaisesRegex(H3Error, "Only a scene from Media"):
            self.service.update_scene("a", self.storyboard_id, generated, fit=sb.CROP)
        with self.assertRaisesRegex(H3Error, "isn't a video"):
            broken = self.root / "broken.mp4"
            broken.write_bytes(b"not a video")
            self.service.set_scene_video("a", self.storyboard_id, self.media_id, str(broken))


class ManualTakeServiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.store = WorkspaceStore(self.root / "state")
        self.runtime = RuntimeConfig(script_dir=self.root, comfy_url="http://comfy", comfy_dir=self.root / "comfy",
                                     models_config=self.root / "models.json", outputs_dir=self.root / "outputs")
        self.service = sb.StoryboardService(self.store, lambda: self.runtime)
        self.graphs = []
        self.handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=self.fake_take,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
        ))
        patcher = patch.object(handlers_module, "require_owner", lambda request: "a")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.storyboard_id = self.service.create(
            "a", "Manual", {**profile(), "width": 320, "height": 192},
            scenes=[
                sb.new_scene("First", "scene one <d>Hello there.</d>", link=sb.CUT),
                sb.new_scene("Second", "scene two", link=sb.FLOW),
            ],
        )

    def tearDown(self):
        self.directory.cleanup()

    def fake_take(self, values, graph, outputs):
        self.graphs.append(graph)
        video = self.runtime.output_dir / f"{graph.output_prefix}_00001_.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        make_video(video, width=320, height=192, seconds=3, rate=24)
        latent = f"{graph.latent_output_prefix}_00001_.safetensors"
        write_latent(self.runtime.output_dir / latent, 39 if (graph.continuation_source or graph.continuation_video) else 0)
        outputs["latent"] = latent
        yield GenerationUpdate(str(video), "Completed")

    def board(self):
        return self.service.load("a", self.storyboard_id)

    def test_manual_take_conforms_activates_continues_and_renders(self):
        first_id = self.board()["scenes"][0]["id"]
        # Silent, off-size, 30 fps clip gets conformed to 320x192, 24 fps, stereo audio + 73-frame tail.
        edited = make_video(self.root / "edited.mp4", width=640, height=360, seconds=4, audio=False, rate=30)
        board, take_id = self.service.add_manual_take(
            "a", self.storyboard_id, first_id, str(edited), source_kind="upload", source_name="edited.mp4",
        )
        take = board["takes"][take_id]
        self.assertEqual(board["scenes"][0]["in_use"], take_id)
        self.assertEqual((take["source"], take["source_name"], take["seed"]), ("upload", "edited.mp4", None))
        self.assertEqual((take["frames"], take["duration"], take["prefix_frames"]), (96, 4.0, 0))
        self.assertEqual(probe(take["video"], "stream=width,height,nb_read_frames"), "320,192,96")
        self.assertEqual(probe(take["video"], "stream=codec_type", "a:0"), "audio")
        self.assertEqual(probe(take["tail"], "stream=width,height,nb_read_frames"), f"320,192,{sb.TAIL_FRAMES}")
        self.assertEqual(sb.scene_states(board), [sb.DONE, sb.DRAFT])
        self.assertAlmostEqual(sb.new_seconds(board, 0), 4.0)
        lines = sb.subtitles.take_lines(take)
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(lines[0]["end"], 4.0)

        # Adding a second manual take while the scene already has a current take keeps the existing in_use.
        other = make_video(self.root / "library.mp4", width=640, height=360, seconds=4, audio=True, rate=24)
        board2, take2_id = self.service.add_manual_take(
            "a", self.storyboard_id, first_id, str(other), source_kind="library", source_name="library.mp4",
        )
        self.assertEqual(board2["scenes"][0]["in_use"], take_id)
        self.assertEqual(board2["scenes"][0]["takes"], [take_id, take2_id])

        # Continuing scene encodes the manual take's tail and blends seamlessly in render().
        with patch.object(handlers_module, "stage_file", return_value="h3_gradio/storyboard_tails/tail.mp4"):
            list(self.handlers.generate_remaining(self.storyboard_id, SimpleNamespace()))
        document = self.board()
        self.assertEqual(sb.scene_states(document), [sb.DONE, sb.DONE])
        self.assertEqual(self.graphs[0].continuation_video, "h3_gradio/storyboard_tails/tail.mp4")
        self.assertIsNone(self.graphs[0].continuation_source)
        self.assertEqual([item["blend"] for item in self.service.clips(document)], [False, True])
        joined = self.service.render(document, self.root / "joined.mp4")
        self.assertEqual(probe(joined, "stream=width,height,nb_read_frames"), f"320,192,{96 + 72 - 39}")

        # Deleting the unused take cleans up its video and tail.
        t2 = document["takes"][take2_id]
        self.service.delete_take("a", self.storyboard_id, first_id, take2_id)
        self.assertFalse(Path(t2["video"]).exists() or Path(t2["tail"]).exists())

    def test_continuing_existing_hd_video_into_sd_storyboard_preserves_rec709_colors(self):
        import numpy as np
        from PIL import Image
        from h3_app.remake.media import extract_frame

        pattern = np.zeros((720, 1280, 3), dtype=np.uint8)
        pattern[:, :640] = [220, 40, 30]
        pattern[:, 640:] = [40, 210, 60]
        still = self.root / "sb_color.png"
        Image.fromarray(pattern).save(still)

        hd_untagged = self.root / "hd_untagged.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "4", "-r", "24", "-i", str(still),
             "-vf", "scale=1280:720:flags=accurate_rnd+full_chroma_int:in_range=pc:out_color_matrix=bt709:out_range=tv,"
                    "format=yuv420p,setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown:range=unknown",
             "-c:v", "libx264", "-qp", "0", str(hd_untagged)],
            check=True,
        )
        # Verify both manual take import and Video from Media scene preparation normalize to Rec.709 TV.
        first_id = self.board()["scenes"][0]["id"]
        board_manual, manual_take_id = self.service.add_manual_take(
            "a", self.storyboard_id, first_id, str(hd_untagged), source_kind="upload", source_name="hd.mp4",
        )
        manual_take = board_manual["takes"][manual_take_id]
        self.assertEqual(probe(manual_take["video"], "stream=color_space,color_range"), "tv,bt709")
        self.assertEqual(probe(manual_take["tail"], "stream=color_space,color_range"), "tv,bt709")

        media_sb = self.service.create("a", "MediaColor", {**profile(), "width": 320, "height": 192},
                                       scenes=[sb.new_scene("Next", "continue", link=sb.FLOW)])
        _, media_id = self.service.add_media_scene("a", media_sb)
        self.service.move_scene("a", media_sb, media_id, -1)
        self.service.set_scene_video("a", media_sb, media_id, str(hd_untagged))
        self.service.prepare_media_scene("a", media_sb, media_id)
        prepared = self.service.load("a", media_sb)["takes"][self.service.load("a", media_sb)["scenes"][0]["in_use"]]
        self.assertEqual(probe(prepared["video"], "stream=color_space,color_range"), "tv,bt709")
        self.assertEqual(probe(prepared["tail"], "stream=color_space,color_range"), "tv,bt709")

        def rec709_take(_values, graph, outputs):
            video = self.runtime.output_dir / f"{graph.output_prefix}_00001_.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "3.5", "-r", "24", "-i", str(still),
                 "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                 "-vf", "scale=320:192:flags=accurate_rnd+full_chroma_int:in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p",
                 "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                 "-c:v", "libx264", "-qp", "0", "-c:a", "aac", "-shortest", str(video)],
                check=True,
            )
            latent = f"{graph.latent_output_prefix}_00001_.safetensors"
            write_latent(self.runtime.output_dir / latent, 39)
            outputs["latent"] = latent
            yield GenerationUpdate(str(video), "Completed")

        handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=rec709_take,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
        ))
        with patch.object(handlers_module, "stage_file", return_value="h3_gradio/storyboard_tails/tail.mp4"):
            list(handlers.generate_remaining(self.storyboard_id, SimpleNamespace()))

        exported = self.service.render(self.board(), self.root / "sb_rec709.mp4")
        self.assertEqual(probe(exported, "stream=color_space,color_range"), "tv,bt709")
        # Check Scene 1, inside the 39-frame overlap blend, and Scene 2 after the join.
        readings = []
        for sec in (0.5, 3.0, 5.0):
            frame_png = extract_frame(exported, sec, self.root / f"sb_chk_{sec}.png")
            with Image.open(frame_png) as img:
                rgb = np.asarray(img.convert("RGB"))
            np.testing.assert_allclose(rgb[50, 50], [220, 40, 30], atol=4)
            np.testing.assert_allclose(rgb[50, 240], [40, 210, 60], atol=4)
            readings.append((rgb[50, 50].astype(int), rgb[50, 240].astype(int)))
        np.testing.assert_allclose(readings[0][0], readings[1][0], atol=3)
        np.testing.assert_allclose(readings[1][0], readings[2][0], atol=3)

        # Fit preview JPEG stills also match Rec.709 colors without a BT.601 matrix shift.
        preview_jpg = sb.clip.still(exported, 0.5, self.root / "sb_preview.jpg")
        with Image.open(preview_jpg) as img:
            jpg_rgb = np.asarray(img.convert("RGB"))
        np.testing.assert_allclose(jpg_rgb[50, 50], [220, 40, 30], atol=6)
        np.testing.assert_allclose(jpg_rgb[50, 240], [40, 210, 60], atol=6)

    def test_hdr_pq_and_hlg_clips_convert_transfer_and_primaries_to_rec709(self):
        import numpy as np
        from PIL import Image
        from h3_app.media_tools import probe_video_color, probe_video_metadata
        from h3_app.remake.media import extract_frame

        outputs = {}
        for label, cs, cp, ct in (
            ("bt709", "bt709", "bt709", "bt709"),
            ("pq", "bt2020nc", "bt2020", "smpte2084"),
            ("hlg", "bt2020nc", "bt2020", "arib-std-b67"),
        ):
            src = self.root / f"neutral_{label}.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "color=c=0x808080:s=160x120:r=24:d=1.0",
                 "-vf", f"format=yuv420p10le,setparams=colorspace={cs}:color_primaries={cp}:color_trc={ct}:range=tv",
                 "-colorspace", cs, "-color_primaries", cp, "-color_trc", ct, "-color_range", "tv",
                 "-c:v", "libx264", "-crf", "10", str(src)],
                check=True,
            )
            probed = probe_video_color(src)
            self.assertEqual((probed["color_transfer"], probed["color_primaries"]), (ct, cp))
            meta = probe_video_metadata(src)
            self.assertEqual((meta.color_transfer, meta.color_primaries), (ct, cp))

            conformed = sb.clip.conform(
                src, self.root / f"conformed_{label}.mp4",
                start=0.0, end=0.5, fit=sb.RESIZE, width=128, height=96, has_audio=False,
            )
            conformed_meta = probe_video_metadata(conformed)
            self.assertEqual(
                (conformed_meta.color_space, conformed_meta.color_transfer,
                 conformed_meta.color_primaries, conformed_meta.color_range),
                ("bt709", "bt709", "bt709", "tv"),
            )
            png = extract_frame(conformed, 0.1, self.root / f"conformed_{label}.png")
            with Image.open(png) as img:
                rgb = np.asarray(img.convert("RGB"))
            outputs[label] = float(rgb[48, 64].mean())

        # PQ, HLG and BT.709 neutral mid-codeword patches must convert to distinct SDR luma rather than pass through.
        self.assertGreater(outputs["pq"] - outputs["bt709"], 10.0)
        self.assertNotAlmostEqual(outputs["pq"], outputs["hlg"], delta=10.0)
        self.assertGreater(abs(outputs["hlg"] - outputs["bt709"]), 1.0)

    def test_manual_take_on_continuing_scene_inherits_and_toggles_overlap(self):
        list(self.handlers.generate_remaining(self.storyboard_id, SimpleNamespace()))
        second_id = self.board()["scenes"][1]["id"]
        generated_take_id = self.board()["scenes"][1]["in_use"]
        with self.assertRaisesRegex(H3Error, "Only imported takes"):
            self.service.set_take_overlap("a", self.storyboard_id, second_id, generated_take_id, False)
        # Outdate scene 2's prompt or replace directly: first test inheriting prefix_frames when replacing outdated.
        self.service.update_scene("a", self.storyboard_id, second_id, prompt="scene two revised")
        edited = make_video(self.root / "edited_s2.mp4", width=320, height=192, seconds=3, audio=True, rate=24)
        board, take_id = self.service.add_manual_take(
            "a", self.storyboard_id, second_id, str(edited), source_kind="upload", source_name="edited_s2.mp4",
        )
        self.assertEqual(board["scenes"][1]["in_use"], take_id)
        self.assertEqual(board["takes"][take_id]["prefix_frames"], 39)
        self.assertAlmostEqual(sb.new_seconds(board, 1), (72 - 39) / 24.0, places=3)
        payload = board_payload(self.storyboard_id, board)
        self.assertEqual(payload["scenes"][1]["takes"][-1]["prefix_frames"], 39)
        self.assertIn("skips", payload["scenes"][1]["added"])

        board = self.service.set_take_overlap("a", self.storyboard_id, second_id, take_id, False)
        self.assertEqual(board["takes"][take_id]["prefix_frames"], 0)
        self.assertAlmostEqual(sb.new_seconds(board, 1), 3.0, places=3)
        joined_full = self.service.render(board, self.root / "joined_full.mp4")
        self.assertEqual(probe(joined_full, "stream=nb_read_frames"), str(72 + 72))

        board = self.service.set_take_overlap("a", self.storyboard_id, second_id, take_id, True)
        self.assertEqual(board["takes"][take_id]["prefix_frames"], 39)
        joined_trimmed = self.service.render(board, self.root / "joined_trimmed.mp4")
        self.assertEqual(probe(joined_trimmed, "stream=nb_read_frames"), str(72 + 72 - 39))

        # A cut scene cannot enable opening overlap trim on an imported take.
        first_id = board["scenes"][0]["id"]
        _, cut_take_id = self.service.add_manual_take(
            "a", self.storyboard_id, first_id, str(edited), source_kind="upload", source_name="cut.mp4",
        )
        with self.assertRaisesRegex(H3Error, "Only a continuing scene"):
            self.service.set_take_overlap("a", self.storyboard_id, first_id, cut_take_id, True)

    def test_short_manual_take_cannot_continue_and_media_scene_refuses_manual_take(self):
        first_id = self.board()["scenes"][0]["id"]
        short = make_video(self.root / "short.mp4", width=320, height=192, seconds=2.0, audio=True, rate=24)
        board, take_id = self.service.add_manual_take(
            "a", self.storyboard_id, first_id, str(short), source_kind="upload", source_name="short.mp4",
        )
        self.assertIsNone(board["takes"][take_id]["tail"])
        issues = sb.scene_issues(board, 1)
        self.assertTrue(issues and "too short to continue" in issues[0])
        with self.assertRaisesRegex(ValueError, "too short to continue"):
            sb.check_scene(board, 1)

        _, media_id = self.service.add_media_scene("a", self.storyboard_id)
        with self.assertRaisesRegex(H3Error, "Video input"):
            self.service.add_manual_take("a", self.storyboard_id, media_id, str(short))

        broken = self.root / "broken.mp4"
        broken.write_bytes(b"not a video")
        with self.assertRaisesRegex(H3Error, "isn't a video"):
            self.service.add_manual_take("a", self.storyboard_id, first_id, str(broken))


class MediaScenePageTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.store = WorkspaceStore(self.root / "state")
        self.runtime = RuntimeConfig(script_dir=self.root, comfy_url="http://comfy", comfy_dir=self.root / "comfy",
                                     models_config=self.root / "models.json", outputs_dir=self.root / "outputs")
        self.service = sb.StoryboardService(self.store, lambda: self.runtime)
        self.handlers = StoryboardHandlers(StoryboardServices(
            service=lambda: self.service, generate_take=None,
            request_defaults=lambda: dict(PROFILE_VALUES), publish=lambda path, metadata: None,
        ))
        app = FastAPI()
        patcher = patch.object(page_module, "owner_of", lambda request: "a")
        patcher.start()
        self.addCleanup(patcher.stop)
        page_module.install_storyboard_page(app, self.handlers, gpu=False)
        self.client = TestClient(app)
        self.storyboard_id = self.service.create("a", "Extend", {**profile(), "width": 320, "height": 192})

    def tearDown(self):
        self.client.close()
        self.directory.cleanup()

    def wait(self):
        for _ in range(200):
            run = self.client.get(f"/storyboard/api/boards/{self.storyboard_id}/run").json()["run"]
            if not run["active"]:
                return run
            import time
            time.sleep(0.05)
        self.fail("The run never finished.")

    def test_add_upload_preview_and_prepare_without_a_gpu(self):
        api = f"/storyboard/api/boards/{self.storyboard_id}"
        data = self.client.post(f"{api}/scenes", json={"kind": sb.MEDIA}).json()
        scene_id = data["scene_id"]
        self.assertEqual(data["scenes"][-1]["kind"], sb.MEDIA)
        source = make_video(self.root / "clip.mp4", seconds=4)
        with source.open("rb") as handle:
            data = self.client.post(f"{api}/scenes/{scene_id}/video", files={"file": ("clip.mp4", handle, "video/mp4")}).json()
        video = data["scenes"][-1]["video"]
        self.assertEqual(video["clip"]["seconds"], 4.0)
        still = self.client.get(video["stills"]["last"])
        self.assertEqual((still.status_code, still.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(self.client.get(video["stills"]["last"].replace("which=last", "which=middle")).status_code, 404)
        data = self.client.patch(f"{api}/scenes/{scene_id}", json={"fit": "crop", "video_in": 0.5}).json()
        self.assertEqual((data["scenes"][-1]["video"]["fit"], data["scenes"][-1]["video"]["in"]), ("crop", 0.5))
        self.assertIn("start=0.500", data["scenes"][-1]["video"]["stills"]["first"])
        clip_url = data["scenes"][-1]["video"]["clip"]["url"]
        self.assertEqual(self.client.get(clip_url).status_code, 200)

        started = self.client.post(f"{api}/scenes/{scene_id}/prepare").json()["run"]
        self.assertEqual(started["kind"], "prepare")
        run = self.wait()
        self.assertIsNone(run["error"])
        board = self.service.load("a", self.storyboard_id)
        self.assertEqual(sb.scene_states(board)[-1], sb.DONE)
        # A generated scene isn't prepared.
        first = board["scenes"][0]["id"]
        self.assertIn("Only a scene from Media", self.client.post(f"{api}/scenes/{first}/prepare").json()["error"])


class MediaSceneGraphTests(unittest.TestCase):
    def options(self, **extra):
        return {**H3_DEFAULTS, **STORYBOARD, "available_nodes": {*H3_DEFAULTS["available_nodes"], H3_ENCODE_AV_TAIL_NODE},
                "continuation_video": "h3_gradio/storyboard_tails/tail.mp4", **extra}

    def test_single_stage_encodes_the_clip_tail_at_the_canvas_and_continues_it(self):
        graph = h3.build_fl2va_graph(**self.options())
        self.assertEqual(nodes(graph, H3_LOAD_AV_LATENT_NODE), [])
        (load_id, load), = nodes(graph, "LoadVideo")
        self.assertEqual(load["file"], "h3_gradio/storyboard_tails/tail.mp4")
        (components_id, _), = [(node_id, inputs) for node_id, inputs in nodes(graph, "GetVideoComponents")
                               if inputs["video"] == [load_id, 0]]
        (encode_id, encode), = nodes(graph, H3_ENCODE_AV_TAIL_NODE)
        self.assertEqual((encode["width"], encode["height"], encode["frames"]), (864, 480, H3_TAIL_FRAMES))
        self.assertEqual((encode["images"], encode["audio"]), ([components_id, 0], [components_id, 1]))
        self.assertEqual(graph[encode["vae"][0]]["class_type"], "VAELoader")
        (_, prefix), = nodes(graph, H3_CONTINUATION_PREFIX_NODE)
        self.assertEqual(prefix["source"], [encode_id, 0])

    def test_latent_upscale_encodes_the_tail_at_both_stages(self):
        graph = h3.build_fl2va_graph(**self.options(latent_upscale_model_name="upscale.pth"))
        sizes = sorted((inputs["width"], inputs["height"]) for _, inputs in nodes(graph, H3_ENCODE_AV_TAIL_NODE))
        self.assertEqual(len(sizes), 2)
        self.assertEqual((sizes[0][0] * 2, sizes[0][1] * 2), sizes[1])
        self.assertEqual(len(nodes(graph, H3_CONTINUATION_PREFIX_NODE)), 2)

    def test_needs_the_node_and_only_one_kind_of_source(self):
        with self.assertRaisesRegex(H3Error, H3_ENCODE_AV_TAIL_NODE):
            h3.build_fl2va_graph(**self.options(available_nodes=H3_DEFAULTS["available_nodes"]))
        with self.assertRaisesRegex(H3Error, "not both"):
            h3.build_fl2va_graph(**self.options(continuation_source="h3/.storyboard/sb/prev.safetensors"))


if __name__ == "__main__":
    unittest.main()
