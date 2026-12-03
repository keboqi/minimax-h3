"""Remake: run rules, graph shape, source trimming, frame alignment and the tab's handlers."""

import importlib
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import uuid
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageChops

from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import CURRENT_JOB
from h3_app.media_tools import probe_video_metadata
from h3_app.remake import (
    AUTO_SHORT_EDGE, EDIT, KEYFRAME_UNTIL, MAX_FRAMES, MIN_FRAMES, REMAKE_NODES, SECTIONS, SIGMAS, SWAP, RemakeGraph, canvas_size,
    check_pins, frames_for_seconds, missing_sections, output_size, render_size, request_overrides,
)
from h3_app.remake.model import REQUEST_STEPS
from h3_app.remake.align import align_image, comparison, load_image, measure_drift
from h3_app.remake.media import detect_cuts, extract_frame, has_untouched_source, join_windows, splice_into_source, trim_source
from h3_app.remake.project import window_inputs
from h3_app.provenance import read_snapshot, snapshot_path
from h3_app.remake.runner import CONTINUE_REQUEST, Selection
from h3_app.remake.windows import LENGTHS, carried_frame, needs_windows, plan_windows
from h3_app.staging import file_content_sha256
from h3_app.workflows import h3
from h3_models import MODEL_SPECS
from h3_ui.engines.feature import EngineDeps
from h3_ui.engines.remake import (
    READY, RemakeHandlers, media_targets, next_run_details, readiness_message, selection_text,
)
from h3_ui.h3.handlers import default_request
from tests.workflow_cases import H3_DEFAULTS

SIX_SECTIONS = "\n".join(f"{name}:\ntext" for name in SECTIONS)
ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {field.name: H3_DEFAULTS[field.name] for field in fields(h3.H3GraphOptions) if field.name in H3_DEFAULTS}


class NestedTensor:
    def __init__(self, tensors):
        self.tensors = tuple(tensors)

    def unbind(self):
        return self.tensors


def nodes(graph, kind):
    return [(node_id, node["inputs"]) for node_id, node in graph.items() if node["class_type"] == kind]


def remake_graph(*, pins=(12, 184), **options):
    return h3.build_remake_graph(
        prompt=SIX_SECTIONS, source_video="h3_gradio/remake_sources/a.mp4",
        pictures=["h3_gradio/remake_pictures/1.png", "h3_gradio/remake_pictures/2.png"], pins=pins, frames=226,
        lora_name="viggle_remake_swap_comfyui.safetensors", sigmas=SIGMAS[SWAP], keyframe_until=KEYFRAME_UNTIL,
        **{**OPTIONS, "width": 832, "height": 480, "steps": 6, "turbo_lora_name": None, **options},
    )


class RulesTests(unittest.TestCase):
    def test_lengths_are_the_longest_17n_plus_5_that_fit(self):
        self.assertEqual(frames_for_seconds(226 / 24), 226)
        self.assertEqual(frames_for_seconds(8), 192)
        self.assertEqual(frames_for_seconds(8.7), 192)
        self.assertEqual(frames_for_seconds(8.71), 209)
        self.assertEqual(frames_for_seconds(90 / 24), MIN_FRAMES)
        self.assertEqual(frames_for_seconds(60), MAX_FRAMES)
        for seconds in (4, 7.3, 11, 14):
            self.assertEqual((frames_for_seconds(seconds) - 5) % 17, 0)
        with self.assertRaises(H3Error):
            frames_for_seconds(3.7)

    def test_canvas_matches_viggles_sizes_in_either_orientation(self):
        self.assertEqual(canvas_size(480, 1920, 1080), (832, 480))
        self.assertEqual(canvas_size(736, 1920, 1080), (1280, 736))
        self.assertEqual(canvas_size(480, 1080, 1920), (480, 832))
        with self.assertRaises(H3Error):
            canvas_size(500, 1920, 1080)
        self.assertEqual(output_size(832, 480, True), (1664, 960))

    def test_the_canvas_keeps_the_sources_shape(self):
        self.assertEqual(canvas_size(480, 1440, 1080), (640, 480))
        self.assertEqual(canvas_size(480, 1080, 1080), (480, 480))
        self.assertEqual(canvas_size(480, 1080, 1440), (480, 640))
        # An ultrawide source stops at what Viggle's largest canvas holds.
        self.assertEqual(canvas_size(736, 2560, 1080), (1280, 736))

    def test_auto_reaches_the_source_without_the_h3_setting(self):
        for source, sampled, upscale, final in (
            ((854, 480), (832, 480), False, (832, 480)),
            ((1280, 720), (1280, 736), False, (1280, 736)),
            ((1920, 1080), (960, 544), True, (1920, 1088)),
            ((1080, 1920), (544, 960), True, (1088, 1920)),
            ((1440, 1080), (704, 544), True, (1408, 1088)),
            ((3840, 2160), (960, 544), True, (1920, 1088)),
            ((320, 240), (640, 480), False, (640, 480)),
        ):
            with self.subTest(source=source):
                size = render_size(AUTO_SHORT_EDGE, *source)
                self.assertEqual((size.width, size.height), sampled)
                for h3_setting in (False, True):
                    self.assertIs(size.upscale(h3_setting), upscale)
                self.assertEqual(output_size(size.width, size.height, upscale), final)

    def test_a_chosen_short_edge_leaves_latent_upscale_to_h3(self):
        size = render_size(480, 1920, 1080)
        self.assertEqual((size.width, size.height), (832, 480))
        self.assertIs(size.upscale(True), True)
        self.assertIs(size.upscale(False), False)

    def test_pins_are_all_or_none_and_inside_the_clip(self):
        check_pins((), 3, 226)
        check_pins((0, 225), 2, 226)
        with self.assertRaises(H3Error):
            check_pins((12,), 2, 226)
        with self.assertRaises(H3Error):
            check_pins((226,), 1, 226)

    def test_sections_must_appear_in_order(self):
        self.assertEqual(missing_sections(SIX_SECTIONS), [])
        self.assertEqual(missing_sections("summary:\nx"), [name for name in SECTIONS if name != "summary"])
        self.assertEqual(missing_sections(""), list(SECTIONS))

    def test_overrides_survive_the_h3_settings_resolver(self):
        from h3_app.settings import ResolutionContext, resolve_settings
        from h3_app.settings import GenerationRequest

        for preset in ("Singularity", "Quality", "Balanced", "Fast"):
            for upscale in (False, True):
                with self.subTest(preset=preset, upscale=upscale):
                    values = default_request("")
                    values.update(preset=preset, latent_upscale=upscale, generation_mode="Turbo")
                    values.update(request_overrides(prompt=SIX_SECTIONS, first_picture="a.png", width=832, height=480,
                                                    frames=226, latent_upscale=upscale))
                    plan = resolve_settings(GenerationRequest.from_values(values),
                                            ResolutionContext(None, "unknown"))
                    self.assertEqual(plan.issues, ())
                    effective = plan.effective
                    self.assertEqual((effective.output.width, effective.output.height),
                                     (1664, 960) if upscale else (832, 480))
                    self.assertEqual(effective.sampling.steps, REQUEST_STEPS)
                    self.assertFalse(effective.semantic_bridge)

    def test_loras_are_pinned_lazily(self):
        from h3_models import LAZY_OPTIONAL_MODEL_KEYS

        for mode in (SWAP, EDIT):
            spec = MODEL_SPECS[RemakeGraph(mode, "", (), (), 226).lora_key]
            self.assertEqual(spec.revision, "21665fa7a1e038e0a5312fb15f37b18d0f06f117")
            self.assertEqual(len(spec.expected_sha256), 64)
        self.assertIn("remake_swap_lora", LAZY_OPTIONAL_MODEL_KEYS)
        self.assertIn("remake_edit_lora", LAZY_OPTIONAL_MODEL_KEYS)


class GraphTests(unittest.TestCase):
    def test_one_pass_matches_viggles_workflow(self):
        graph = remake_graph()
        (_, lora), = nodes(graph, "LoraLoaderBypassModelOnly")
        self.assertEqual((lora["lora_name"], lora["strength_model"]), ("viggle_remake_swap_comfyui.safetensors", 1.0))
        (_, sigmas), = nodes(graph, "ManualSigmas")
        self.assertEqual(sigmas["sigmas"], SIGMAS[SWAP])
        (_, sampler), = nodes(graph, "KSamplerSelect")
        self.assertEqual(sampler["sampler_name"], "euler")
        (_, keyframes), = nodes(graph, "RemakeKeyframeUntil")
        self.assertEqual(keyframes["keyframe_until"], 0.9)
        (condition_id, condition), = nodes(graph, "RemakeConditioning")
        self.assertEqual((condition["pins"], condition["frames"], condition["short_edge"]), ("12, 184", 226, 480))
        self.assertIn("ref_2", condition)
        self.assertNotIn("ref_3", condition)
        (noise_id, noise), = nodes(graph, "RemakeNoise")
        self.assertEqual(noise["positive"], [condition_id, 0])
        (_, run), = nodes(graph, "SamplerCustomAdvanced")
        self.assertEqual(run["noise"], [noise_id, 0])
        self.assertEqual(run["latent_image"], [condition_id, 1])
        self.assertEqual(nodes(graph, "RandomNoise"), [])
        self.assertEqual(nodes(graph, "RemakeHoldAudio"), [])
        video_filename = next(inputs for _, inputs in nodes(graph, "H3SaveVideoNVENC"))["filename_prefix"]
        self.assertTrue(video_filename.startswith("h3/remake_"))

    def test_no_turbo_adapter_can_join_the_stack(self):
        classes = {node["class_type"] for node in remake_graph().values()}
        self.assertNotIn("H3LightX2VBypassLoRA", classes)
        self.assertNotIn("MiniMaxH3SigmaShift", classes)

    def test_graph_only_uses_declared_or_regular_h3_nodes(self):
        classes = {node["class_type"] for node in remake_graph(
            width=1664, height=960, latent_upscale_model_name="upscaler.safetensors"
        ).values()}
        self.assertLessEqual({name for name in classes if name.startswith("Remake")}, REMAKE_NODES)

    def test_latent_upscale_refines_with_the_canvas_sized_reference(self):
        graph = remake_graph(width=1664, height=960, latent_upscale_model_name="upscaler.safetensors",
                             latent_upscale_refine_steps=2)
        (condition_id, condition), = nodes(graph, "RemakeConditioning")
        self.assertEqual(condition["short_edge"], 480)
        self.assertEqual(nodes(graph, "ImageScale"), [])
        guiders = [inputs["conditioning"] for _, inputs in nodes(graph, "BasicGuider")]
        self.assertEqual(guiders, [[condition_id, 0], [condition_id, 0]])
        (hold_id, _), = nodes(graph, "RemakeHoldAudio")
        (first, second) = [inputs for _, inputs in nodes(graph, "SamplerCustomAdvanced")]
        self.assertEqual(first["latent_image"], [condition_id, 1])
        self.assertEqual(second["latent_image"], [hold_id, 0])
        self.assertEqual(first["noise"], second["noise"])
        (_, split), = nodes(graph, "SplitSigmas")
        self.assertEqual(split["step"], 4)

    def test_held_frames_start_every_pass(self):
        graph = remake_graph(width=1664, height=960, latent_upscale_model_name="upscaler.safetensors",
                             latent_upscale_refine_steps=2, held_frames="remake_sources/held.mp4")
        (condition_id, condition), = nodes(graph, "RemakeConditioning")
        (hold_audio_id, _), = nodes(graph, "RemakeHoldAudio")
        (first_hold_id, first_hold), (second_hold_id, second_hold) = nodes(graph, "RemakeHoldFrames")
        self.assertEqual(first_hold["latent"], [condition_id, 1])
        self.assertEqual(second_hold["latent"], [hold_audio_id, 0])
        self.assertEqual(first_hold["frames"], second_hold["frames"])
        self.assertEqual(first_hold["vae"], condition["vae"])
        (first, second) = [inputs for _, inputs in nodes(graph, "SamplerCustomAdvanced")]
        self.assertEqual(first["latent_image"], [first_hold_id, 0])
        self.assertEqual(second["latent_image"], [second_hold_id, 0])

    def test_held_frames_in_a_single_pass(self):
        graph = remake_graph(held_frames="remake_sources/held.mp4")
        (hold_id, _), = nodes(graph, "RemakeHoldFrames")
        (_, run), = nodes(graph, "SamplerCustomAdvanced")
        self.assertEqual(run["latent_image"], [hold_id, 0])

    def test_refinement_stays_a_tail_of_the_schedule(self):
        graph = remake_graph(width=1664, height=960, latent_upscale_model_name="upscaler.safetensors",
                             latent_upscale_refine_steps=6)
        (_, split), = nodes(graph, "SplitSigmas")
        # Refinement stays below the keyframe hold: the last two of six steps.
        self.assertEqual(split["step"], 4)

    def test_a_mixed_pin_list_leaves_unpinned_pictures_marked(self):
        graph = remake_graph(pins=(None, 11))
        self.assertEqual(nodes(graph, "RemakeConditioning")[0][1]["pins"], "-, 11")
        self.assertEqual(nodes(remake_graph(pins=(None, None)), "RemakeConditioning")[0][1]["pins"], "")

    def test_an_output_prefix_names_the_take(self):
        graph = remake_graph(output_prefix="h3/.remake/a/w01")
        self.assertEqual(next(inputs for _, inputs in nodes(graph, "H3SaveVideoNVENC"))["filename_prefix"],
                         "h3/.remake/a/w01")

    def test_changed_inputs_change_the_conditioning_key(self):
        def key(**changes):
            graph = h3.build_remake_graph(**{
                "prompt": "p", "source_video": "a.mp4", "pictures": ["1.png"], "pins": (), "frames": 226,
                "lora_name": "x", "sigmas": SIGMAS[EDIT], "keyframe_until": 0.9,
                **OPTIONS, "width": 832, "height": 480, "turbo_lora_name": None, **changes,
            })
            return nodes(graph, "H3ConditioningCache")[0][1]["cache_key"]

        self.assertNotEqual(key(), key(pictures=["2.png"]))
        self.assertNotEqual(key(), key(frames=243))


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.video = cls.root / "source.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x480:rate=30:duration=6",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-shortest", str(cls.video)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_trim_writes_exact_frames_on_the_canvas_with_audio(self):
        output = trim_source(self.video, self.root / "clip.mp4", start=0.5, frames=107, width=832, height=480)
        metadata = probe_video_metadata(output)
        self.assertEqual((metadata.width, metadata.height, metadata.frame_count), (832, 480, 107))
        self.assertTrue(metadata.has_audio)
        self.assertAlmostEqual(metadata.fps, 24, places=2)

    def test_trim_past_the_end_says_how_many_frames_exist(self):
        with self.assertRaisesRegex(H3Error, "only has 48 frames"):
            trim_source(self.video, self.root / "short.mp4", start=4, frames=107, width=832, height=480)

    def test_trim_holds_the_last_frame_when_a_few_are_missing(self):
        output = trim_source(self.video, self.root / "held.mp4", start=4, frames=50, width=832, height=480)
        self.assertEqual(probe_video_metadata(output).frame_count, 50)

    def test_extract_writes_the_requested_frame(self):
        output = extract_frame(self.video, 1.0, self.root / "frame.png")
        with Image.open(output) as image:
            self.assertEqual(image.size, (640, 480))

    def test_has_untouched_source_boundaries(self):
        self.assertEqual(has_untouched_source(6.0, 0.0, 144), (False, False))
        self.assertEqual(has_untouched_source(6.0, 0.0, 90), (False, True))
        self.assertEqual(has_untouched_source(6.0, 1.0, 120), (True, False))
        self.assertEqual(has_untouched_source(6.0, 1.0, 90), (True, True))

    def test_splice_into_source_reuses_before_and_after_with_matching_canvas_and_audio(self):
        # Blue source (6s, 24fps, 640x480) + green remade middle (90 frames = 3.75s, 832x480)
        src_blue = self.root / "blue_src.mp4"
        remade_green = self.root / "green_remade.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=640x480:r=24:d=6",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-shortest", str(src_blue)], check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=832x480:r=24:d=3.75",
             str(remade_green)], check=True,
        )
        middle = splice_into_source(src_blue, remade_green, start=1.0, frames=90,
                                    output=self.root / "spliced_mid.mp4", has_audio=True)
        meta = probe_video_metadata(middle)
        self.assertEqual((meta.width, meta.height, meta.frame_count), (832, 480, 144))
        self.assertTrue(meta.has_audio)
        for sec, expected_channel in ((0.2, 2), (2.0, 1), (5.5, 2)):
            frame_path = extract_frame(middle, sec, self.root / f"check_{sec}.png")
            with Image.open(frame_path) as img:
                pixel = img.convert("RGB").getpixel((416, 240))
            self.assertGreater(pixel[expected_channel], 110, f"at {sec}s got {pixel}")
            self.assertLess(pixel[1 if expected_channel == 2 else 2], 60)

        # Start-only and end-only windows, silent source
        src_silent = self.root / "blue_silent.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=640x480:r=24:d=6",
             str(src_silent)], check=True,
        )
        start_only = splice_into_source(src_silent, remade_green, start=0.0, frames=90,
                                        output=self.root / "spliced_start.mp4", has_audio=False)
        meta_start = probe_video_metadata(start_only)
        self.assertEqual((meta_start.width, meta_start.height, meta_start.frame_count), (832, 480, 144))
        self.assertFalse(meta_start.has_audio)

        end_only = splice_into_source(src_silent, remade_green, start=2.25, frames=90,
                                      output=self.root / "spliced_end.mp4", has_audio=False)
        meta_end = probe_video_metadata(end_only)
        self.assertEqual((meta_end.width, meta_end.height, meta_end.frame_count), (832, 480, 144))

    def test_splice_into_source_and_join_windows_keep_consistent_rec709_colors_across_boundaries(self):
        pattern = np.zeros((720, 1280, 3), dtype=np.uint8)
        pattern[:, :640] = [220, 40, 30]
        pattern[:, 640:] = [40, 210, 60]
        still = self.root / "color_ref.png"
        Image.fromarray(pattern).save(still)

        src_bt709 = self.root / "src_bt709.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "5", "-r", "24", "-i", str(still),
             "-vf", "scale=1280:720:flags=accurate_rnd+full_chroma_int:in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
             "-c:v", "libx264", "-qp", "0", str(src_bt709)],
            check=True,
        )
        src_untagged_hd = self.root / "src_untagged_hd.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src_bt709),
             "-vf", "setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown:range=unknown",
             "-c:v", "libx264", "-qp", "0", str(src_untagged_hd)],
            check=True,
        )
        src_bt601 = self.root / "src_bt601.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "5", "-r", "24", "-i", str(still),
             "-vf", "scale=1280:720:flags=accurate_rnd+full_chroma_int:in_range=pc:out_color_matrix=bt601:out_range=tv,format=yuv420p",
             "-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m", "-color_range", "tv",
             "-c:v", "libx264", "-qp", "0", str(src_bt601)],
            check=True,
        )
        remade_bt709 = self.root / "remade_bt709.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "2", "-r", "24", "-i", str(still),
             "-vf", "scale=1280:720:flags=accurate_rnd+full_chroma_int:in_range=pc:out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
             "-c:v", "libx264", "-qp", "0", str(remade_bt709)],
            check=True,
        )

        # Extracting a frame from an untagged HD source must match browser Rec.709 colors, not BT.601.
        extracted = extract_frame(src_untagged_hd, 0.2, self.root / "untagged_hd_frame.png")
        with Image.open(extracted) as img:
            arr = np.asarray(img.convert("RGB"))
        np.testing.assert_allclose(arr[100, 100], [220, 40, 30], atol=4)
        np.testing.assert_allclose(arr[100, 900], [40, 210, 60], atol=4)

        for label, source in (("bt709", src_bt709), ("untagged_hd", src_untagged_hd), ("bt601", src_bt601)):
            with self.subTest(source=label):
                spliced = splice_into_source(
                    source, remade_bt709, start=1.0, frames=48,
                    output=self.root / f"spliced_{label}.mp4", has_audio=False,
                )
                meta = probe_video_metadata(spliced)
                self.assertEqual((meta.color_space, meta.color_range), ("bt709", "tv"))
                samples = []
                for sec in (0.4, 2.0, 4.2):
                    frame_png = extract_frame(spliced, sec, self.root / f"sp_{label}_{sec}.png")
                    with Image.open(frame_png) as img:
                        rgb = np.asarray(img.convert("RGB"))
                    np.testing.assert_allclose(rgb[100, 100], [220, 40, 30], atol=4)
                    np.testing.assert_allclose(rgb[100, 900], [40, 210, 60], atol=4)
                    samples.append((rgb[100, 100].astype(int), rgb[100, 900].astype(int)))
                # Before -> remade -> after must have no seam color jump (< 3 LSB).
                np.testing.assert_allclose(samples[0][0], samples[1][0], atol=3)
                np.testing.assert_allclose(samples[1][0], samples[2][0], atol=3)
                np.testing.assert_allclose(samples[0][1], samples[1][1], atol=3)
                np.testing.assert_allclose(samples[1][1], samples[2][1], atol=3)

        joined = join_windows(
            [{"path": str(remade_bt709), "first": 0, "frames": 24, "continues": False},
             {"path": str(remade_bt709), "first": 0, "frames": 24, "continues": True}],
            src_bt709, start=0.0, frames=48, mix=0, output=self.root / "joined_win.mp4", has_audio=False,
        )
        self.assertEqual(probe_video_metadata(joined).color_space, "bt709")


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(3)
        noise = np.kron(random.integers(0, 255, (45, 80, 3), dtype=np.uint8), np.ones((8, 8, 1), dtype=np.uint8))
        self.source = Image.fromarray(noise)

    def test_finds_and_undoes_a_global_shift(self):
        edited = Image.fromarray(np.roll(np.asarray(self.source), (6, -14), axis=(0, 1)))
        drift = measure_drift(self.source, edited)
        self.assertLessEqual(abs(drift.dx - 14), 3)
        self.assertLessEqual(abs(drift.dy + 6), 3)
        self.assertEqual(drift.zoom, 1.0)
        self.assertTrue(drift.visible)
        aligned = np.asarray(align_image(self.source, edited, drift), dtype=np.float32)
        before = np.abs(np.asarray(edited, dtype=np.float32) - np.asarray(self.source, dtype=np.float32)).mean()
        self.assertLess(np.abs(aligned - np.asarray(self.source, dtype=np.float32)).mean(), before / 2)

    def test_an_unrelated_image_does_not_report_a_shift(self):
        other = Image.fromarray(np.random.default_rng(9).integers(0, 255, (360, 640, 3), dtype=np.uint8))
        self.assertFalse(measure_drift(self.source, other).plausible(*self.source.size))

    def test_an_unchanged_frame_reads_as_lined_up(self):
        self.assertFalse(measure_drift(self.source, self.source.copy()).visible)

    def test_finds_a_small_zoom(self):
        width, height = self.source.size
        enlarged = self.source.resize((round(width * 1.04), round(height * 1.04)))
        left, top = (enlarged.width - width) // 2, (enlarged.height - height) // 2
        drift = measure_drift(self.source, enlarged.crop((left, top, left + width, top + height)))
        self.assertLessEqual(abs(drift.zoom - 0.96), 0.011)

    def test_comparison_matches_the_source_size(self):
        small = self.source.resize((320, 180))
        self.assertEqual(comparison(self.source, small).size, self.source.size)
        self.assertEqual(comparison(self.source, small, difference=True).size, self.source.size)


class HandlerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.video = self.root / "source.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24:duration=5",
             str(self.video)], check=True,
        )
        self.picture = self.root / "edited.png"
        Image.new("RGB", (64, 64), "red").save(self.picture)
        self.stored = {}
        self.takes = []

        def stage(path, category, **_options):
            target = f"{category}/{Path(path).name}"
            self.stored[target] = Path(path).read_bytes()
            return target

        def take(values, remake, progress):
            self.takes.append((values, remake))
            yield GenerationUpdate("result.mp4", "done")

        runtime = SimpleNamespace(output_dir=self.root / "output", prompt_systems={"Viggle Remake": Path("x")})
        self.handlers = RemakeHandlers(EngineDeps(
            runtime_config=lambda: runtime, generation_services=lambda: None, stage_file=stage, interrupt=lambda: None,
            h3_take=take, h3_defaults=lambda: {**default_request(""), "model_profile": "Default"},
        ))

    def generate(self, *, pin_frames=True, pin_1=12, picture_2=None, pin_2=None, end=4.6):
        return list(self.handlers.generate_remake(
            SWAP, str(self.video), 0, end, 480, SIX_SECTIONS, pin_frames,
            str(self.picture), picture_2, None, None, pin_1, pin_2, None, None,
        ))

    def test_generate_uses_the_captured_h3_settings_with_remakes_overrides(self):
        self.handlers.settings["me"] = {"model_profile": "Speed", "attention_mode": "Sage 2", "seed": 77,
                                        "latent_upscale": False,
                                        "steps": 30, "scheduler": "beta"}
        token = CURRENT_JOB.set(SimpleNamespace(owner="me", check=lambda: None))
        self.addCleanup(CURRENT_JOB.reset, token)
        updates = self.generate()
        self.assertEqual(updates[-1], ("result.mp4", "done"))
        (values, remake), = self.takes
        self.assertEqual((values["model_profile"], values["attention_mode"], values["seed"]), ("Speed", "Sage 2", 77))
        self.assertEqual((values["steps"], values["scheduler"], values["width"], values["height"]),
                         (REQUEST_STEPS, "simple", 832, 480))
        self.assertEqual(values["duration"], 107 / 24)
        self.assertEqual((remake.mode, remake.frames, remake.pins), (SWAP, 107, (12,)))
        self.assertEqual(remake.pictures, (f"remake_pictures/{self.picture.name}",))
        self.assertIn(remake.source_video, self.stored)

    def test_auto_size_overrules_h3s_upscale_and_finishing(self):
        CURRENT = SimpleNamespace(owner="local", check=lambda: None)
        self.handlers.settings["local"] = {"latent_upscale": True, "postprocess": "SeedVR2", "model_profile": "Default"}
        token = CURRENT_JOB.set(CURRENT)
        try:
            list(self.handlers.generate_remake(
                SWAP, str(self.video), 0, 4.6, AUTO_SHORT_EDGE, SIX_SECTIONS, True, str(self.picture),
                None, None, None, 12, None, None, None,
            ))
        finally:
            CURRENT_JOB.reset(token)
        values, _graph = self.takes[-1]
        self.assertEqual((values["width"], values["height"]), (1280, 736))
        self.assertIs(values["latent_upscale"], False)
        self.assertEqual(values["postprocess"], "None")

    def test_no_job_falls_back_to_the_defaults(self):
        self.generate()
        self.assertEqual(self.takes[0][0]["model_profile"], "Default")

    def test_latent_upscale_doubles_the_requested_size(self):
        self.handlers.settings["me"] = {"latent_upscale": True}
        token = CURRENT_JOB.set(SimpleNamespace(owner="me", check=lambda: None))
        self.addCleanup(CURRENT_JOB.reset, token)
        self.generate()
        self.assertEqual((self.takes[0][0]["width"], self.takes[0][0]["height"]), (1664, 960))

    def test_unpinned_runs_send_no_pins(self):
        self.generate(pin_frames=False, pin_1=None)
        self.assertEqual(self.takes[0][1].pins, ())

    def test_partly_pinned_pictures_are_refused(self):
        with self.assertRaisesRegex(H3Error, "frame number"):
            self.generate(picture_2=str(self.picture), pin_2=None)

    def test_extract_records_the_raw_frame(self):
        result = self.handlers.extract("local", str(self.video), 0, 24)
        self.assertTrue(result["path"].endswith(".png"))
        self.assertEqual(result["pin"], 24)
        # A slot still holding that exact frame needs an edit before generating.
        message = readiness_message(str(self.video), 0, 4.6, SIX_SECTIONS, True, {"2": result["original"]},
                                    [str(self.picture), result["path"], None, None], [12, 24, None, None])
        self.assertEqual(message, "Edit Picture 2, or remove it.")

    def test_readiness_walks_through_the_steps(self):
        pictures, pins = [str(self.picture), None, None, None], [12, None, None, None]

        def message(video=str(self.video), end=4.6, prompt=SIX_SECTIONS, pin_frames=True, shown=pictures, frames=pins):
            return readiness_message(video, 0, end, prompt, pin_frames, {}, shown, frames)

        self.assertEqual(message(video=None), "Add a source video to start.")
        self.assertIn("at least 3.75", message(end=3))
        self.assertIn("Extract a frame", message(shown=[None] * 4))
        self.assertIn("frame number", message(frames=[None] * 4))
        self.assertIn("Pins must be", message(frames=[900, None, None, None]))
        self.assertIn("Rewrite your request", message(prompt=" "))
        self.assertTrue(message(prompt="free text").startswith(READY))
        self.assertIn("six-section", message(prompt="free text"))
        self.assertEqual(message(), READY)

    def test_selection_text_reports_the_snapped_length(self):
        self.assertIn("107 frames", selection_text(0, 4.6))
        self.assertIn("recommends", selection_text(0, 14))
        self.assertIn("at least", selection_text(0, 1))

    def test_next_run_warns_on_undocumented_settings(self):
        details = next_run_details({"model_profile": "Singularity", "latent_upscale": True}, EDIT, str(self.video), 0,
                                   4.6, 480, 1, True)
        self.assertEqual(details["context"][0], "Remake Edit LoRA")
        self.assertIn("1664 × 960", details["output"])
        self.assertIn("Untested pairing: Singularity", details["notes"][0])
        documented = next_run_details({"model_profile": "Original"}, SWAP, str(self.video), 0, 4.6, 480, 0, False)
        self.assertEqual(documented["notes"], [])

    def test_a_cleared_start_counts_as_zero(self):
        self.assertEqual(list(self.handlers.generate_remake(
            SWAP, str(self.video), None, 4.6, 480, SIX_SECTIONS, True, str(self.picture),
            None, None, None, 12, None, None, None,
        ))[-1], ("result.mp4", "done"))
        self.assertTrue(self.handlers.extract("local", str(self.video), None, 0)["path"].endswith(".png"))

    def test_single_window_keep_rest_splices_into_full_source_and_cleans_scratch(self):
        # 10s source, remaking 1.0s..4.8s (90 frames = 3.75s) with keep_rest=True
        long_src = self.root / "ten.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24:duration=10",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=10", "-shortest", str(long_src)], check=True,
        )

        def staged_take(values, remake, progress):
            self.takes.append((values, remake))
            out = self.handlers.deps.runtime_config().output_dir / f"{remake.output_prefix}.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=832x480:r=24:d=3.75",
                 str(out)], check=True,
            )
            snapshot_path(out).write_text('{"settings": {"seed": 7}}', "utf-8")
            yield GenerationUpdate(str(out), "done")

        self.handlers.deps = replace(self.handlers.deps, h3_take=staged_take)
        updates = list(self.handlers.generate_remake(
            SWAP, str(long_src), 1.0, 4.8, 480, SIX_SECTIONS, True, str(self.picture),
            None, None, None, 12, None, None, None, keep_rest=True,
        ))
        final, status = updates[-1]
        self.assertIn("reused untouched source", status)
        final_path = Path(final)
        self.assertEqual(final_path.parent, self.root / "output" / "h3")
        meta = probe_video_metadata(final_path)
        self.assertEqual(meta.frame_count, 240)
        self.assertTrue(meta.has_audio)
        snap = read_snapshot(final_path)
        self.assertTrue(snap["remake"]["reused_rest"])
        self.assertEqual(snap["remake"]["window_frames"], 90)
        self.assertTrue(self.handlers.is_spliced_output(final_path))
        splice_dir = self.root / "output" / "h3" / ".remake" / "_splice"
        self.assertEqual(list(splice_dir.glob("*")) if splice_dir.exists() else [], [])

    def test_single_window_keep_rest_on_full_source_skips_splicing(self):
        exact_src = self.root / "exact.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24",
             "-frames:v", "107", str(exact_src)], check=True,
        )
        updates = list(self.handlers.generate_remake(
            SWAP, str(exact_src), 0, 107 / 24, 480, SIX_SECTIONS, True, str(self.picture),
            None, None, None, 12, None, None, None, keep_rest=True,
        ))
        self.assertEqual(updates[-1], ("result.mp4", "done"))
        self.assertIsNone(self.takes[0][1].output_prefix)

    def test_alignment_measures_the_picture_when_applied(self):
        extract_frame(self.video, 0.5, self.root / "frame.png")
        with Image.open(self.root / "frame.png") as frame:
            shifted = Image.fromarray(np.roll(np.asarray(frame.convert("RGB")), (6, -14), axis=(0, 1)))
        shifted.save(self.root / "shifted.png")
        path = self.handlers.apply_alignment("local", str(self.video), 0, str(self.root / "shifted.png"), 12)
        with Image.open(path) as aligned:
            remaining = measure_drift(load_image(self.root / "frame.png"), aligned)
        self.assertFalse(remaining.visible)

    def test_media_set_as_reaches_the_page_inbox_even_when_sent_again(self):
        targets = media_targets(self.handlers)
        self.assertEqual(list(targets), [f"Remake · Picture {slot}" for slot in range(1, 5)])
        for _attempt in range(2):
            self.assertIn("Picture 2", targets["Remake · Picture 2"]("local", str(self.picture)))
            arrived = self.handlers.inbox.pop("local")
            self.assertEqual(list(arrived), [2])
            self.assertEqual(Path(arrived[2]).read_bytes(), self.picture.read_bytes())

    def test_a_failed_rewrite_suggests_nothing(self):
        self.handlers.deps = EngineDeps(
            runtime_config=lambda: SimpleNamespace(prompt_systems={"Viggle Remake": Path("x")}),
            generation_services=lambda: None, stage_file=lambda *a, **k: "", interrupt=lambda: None,
        )
        with patch("h3_app.prompt_writers.common.write_prompt",
                   return_value=("robot", "Prompt enhancement failed: no key")):
            self.assertEqual(self.handlers.rewrite_prompt(
                "local", Selection(None, 0, 4.6, 480, 0, 226), 0, "robot", SWAP, str(self.video), True,
                [str(self.picture), None, None, None], [12, None, None, None],
                {"model": "gemini-model", "backend": "Gemini", "openai_model": "model"},
            ), ("", "Prompt enhancement failed: no key"))

    def test_rewrite_gives_gemini_the_clip_and_keeps_tags_in_order(self):
        calls = {}

        def write(**options):
            calls.update(options)
            calls["clip_existed"] = Path(options["media_values"][0][1]).is_file()
            return SIX_SECTIONS, "Enhanced."

        self.handlers.deps = EngineDeps(
            runtime_config=lambda: SimpleNamespace(prompt_systems={"Viggle Remake": Path("x")}),
            generation_services=lambda: None, stage_file=lambda *a, **k: "", interrupt=lambda: None,
        )
        with patch("h3_app.prompt_writers.common.write_prompt", write):
            prompt, status = self.handlers.rewrite_prompt(
                "local", Selection(None, 0, 4.6, 480, 0, 226), 0, "robot", SWAP, str(self.video), True,
                [str(self.picture), None, None, None], [12, None, None, None],
                {"model": "gemini-model", "backend": "Gemini", "openai_model": "model"},
            )
        self.assertEqual((prompt, status), (SIX_SECTIONS, "Enhanced."))
        self.assertTrue(calls["clip_existed"])
        self.assertEqual([label for label, _ in calls["media_values"]],
                         ["<Video 1>, the source video", "<Picture 1>, a painted frame"])
        self.assertIn("4.458 seconds (107 frames", calls["context"])
        self.assertIn("<Picture 1> is pinned at 0.500 seconds (frame 12).", calls["context"])

    def test_openai_writer_gets_frames_only_and_a_missing_section_is_flagged(self):
        from h3_app.prompt_writers.remake import enhance_remake_prompt

        with patch("h3_app.prompt_writers.common.write_prompt",
                   return_value=("summary:\nx", "Enhanced.")) as write:
            _, status = enhance_remake_prompt(
                "robot", SWAP, "clip.mp4", ["p.png"], (), 107, 832, 480, "m", "", backend="OpenAI-compatible",
                runtime=SimpleNamespace(prompt_systems={"Viggle Remake": Path("x")}),
            )
        self.assertEqual([label for label, _ in write.call_args.kwargs["media_values"]],
                         ["<Picture 1>, a painted frame"])
        self.assertIn("can't read video", status)
        self.assertIn("missing subject_definitions", status)


class HoldFramesNodeTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        package = types.ModuleType("h3remake_under_test")
        package.__path__ = [str(ROOT / "custom_nodes/H3Remake")]
        nested = types.ModuleType("comfy.nested_tensor")
        nested.NestedTensor = NestedTensor
        comfy = types.ModuleType("comfy")
        comfy.nested_tensor = nested
        nodes_module = types.ModuleType("h3remake_under_test.nodes")
        self.resized = []

        def lanczos(image, width, height):
            self.resized.append((width, height))
            return self.torch.zeros(image.shape[0], height, width, image.shape[3])

        nodes_module.lanczos = lanczos
        with patch.dict(sys.modules, {
            "comfy": comfy, "comfy.nested_tensor": nested, "h3remake_under_test": package,
            "h3remake_under_test.nodes": nodes_module,
        }):
            self.node = importlib.import_module("h3remake_under_test.hold_frames").RemakeHoldFrames()
            sys.modules.pop("h3remake_under_test.hold_frames")
        self.encoded = []

    def encode(self, pixels):
        self.encoded.append(pixels)
        return self.torch.full((1, 24, 7, 30, 52), 3.0, dtype=self.torch.float64)

    def run_node(self, frames):
        video, audio = self.torch.zeros(1, 24, 37, 30, 52), self.torch.ones(1, 32, 2, 400)
        latent = {"samples": NestedTensor((video, audio)),
                  "noise_mask": NestedTensor((self.torch.ones_like(video), self.torch.zeros_like(audio)))}
        return self.node.run(latent, SimpleNamespace(encode=self.encode), frames)[0]

    def test_seventeen_frames_become_five_held_latents_and_leave_the_audio_alone(self):
        out = self.run_node(self.torch.ones(17, 480, 832, 3))
        video, audio = out["samples"].unbind()
        video_mask, audio_mask = out["noise_mask"].unbind()
        self.assertEqual(self.encoded[0].shape[0], 22)
        self.assertTrue((video[:, :, :5] == 3).all())
        self.assertTrue((video[:, :, 5:] == 0).all())
        self.assertTrue((video_mask[:, :, :5] == 0).all())
        self.assertTrue((video_mask[:, :, 5:] == 1).all())
        self.assertTrue((audio == 1).all())
        self.assertTrue((audio_mask == 0).all())
        self.assertEqual(self.resized, [])

    def test_a_render_at_another_size_is_scaled_to_the_target(self):
        self.run_node(self.torch.ones(17, 960, 1664, 3))
        self.assertEqual(self.resized, [(832, 480)])

    def test_only_whole_chunks_can_be_held(self):
        with self.assertRaises(AssertionError):
            self.run_node(self.torch.ones(12, 480, 832, 3))


class PlanTests(unittest.TestCase):
    def check_tiled(self, windows, total):
        self.assertEqual(windows[0]["own"][0], 0)
        self.assertEqual(windows[-1]["own"][1], total)
        for window in windows:
            self.assertIn(window["render"][1] - window["render"][0], LENGTHS)
            self.assertLessEqual(window["render"][0], window["own"][0])
            self.assertGreaterEqual(window["render"][1], window["own"][1])
        for before, after in zip(windows, windows[1:]):
            self.assertEqual(after["own"][0], before["own"][1])
            self.assertLess(before["own"][0], before["own"][1])
            if after["continues"]:
                # The held frames are the last the previous window keeps, and exist in its render.
                self.assertEqual(after["own"][0] - after["render"][0], after["hold"])
                self.assertGreaterEqual(after["render"][0], before["render"][0])
                self.assertLessEqual(after["own"][0], before["render"][1])

    def test_a_long_take_chains_on_held_frames(self):
        windows = plan_windows(600, [], max_frames=226)
        self.check_tiled(windows, 600)
        self.assertEqual([window["continues"] for window in windows], [False, True, True])
        self.assertEqual([window["hold"] for window in windows], [0, 17, 17])

    def test_windows_end_on_cuts_and_start_new_shots_without_held_frames(self):
        windows = plan_windows(600, [200, 410], max_frames=226)
        self.check_tiled(windows, 600)
        self.assertEqual([window["hold"] for window in windows], [0, 0, 0])
        self.assertEqual([window["own"][1] for window in windows], [200, 410, 600])
        self.assertEqual([window["continues"] for window in windows], [False, False, False])

    def test_any_length_tiles(self):
        for total in range(245, 1400, 37):
            for cuts in ([], [300, 311, 700], list(range(40, total, 45))):
                for max_frames in (124, 226, 345):
                    if total >= max_frames + 17:
                        self.check_tiled(plan_windows(total, cuts, max_frames=max_frames), total)

    def test_the_last_window_takes_what_it_needs_from_the_one_before(self):
        windows = plan_windows(226 + 18, [], max_frames=226)
        self.check_tiled(windows, 244)
        self.assertEqual(windows[-1]["render"], [154, 244])
        self.assertEqual(windows[0]["own"], [0, 171])

    def test_windows_only_appear_past_one_window(self):
        self.assertFalse(needs_windows(0, 226 / 24, 226))
        self.assertFalse(needs_windows(0, 240 / 24, 226))
        self.assertTrue(needs_windows(0, 243 / 24, 226))

    def test_the_carried_frame_is_the_last_kept_one_and_is_never_pinned(self):
        continuing, following = plan_windows(600, [], max_frames=226)[:2]
        self.assertEqual(carried_frame(continuing, following), (225, None))
        first, after_cut = plan_windows(600, [200, 410], max_frames=226)[:2]
        self.assertEqual(carried_frame(first, after_cut), (199, None))

    def test_a_project_from_before_held_frames_keeps_its_pin(self):
        previous = {"render": [0, 226], "own": [0, 226], "continues": False}
        window = {"render": [214, 440], "own": [214, 440], "continues": True}
        self.assertEqual(carried_frame(previous, window), (225, 11))


class JoinTests(unittest.TestCase):
    def test_a_crossfade_and_a_cut_join_to_the_exact_length_under_the_source_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, color in (("a", "red"), ("b", "blue"), ("c", "green")):
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                                f"color=c={color}:s=320x180:r=24:d=4", "-pix_fmt", "yuv420p", str(root / f"{name}.mp4")],
                               check=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                            str(root / "audio.m4a")], check=True)
            output = root / "joined.mp4"
            join_windows([
                {"path": root / "a.mp4", "first": 0, "frames": 90, "continues": False},
                {"path": root / "b.mp4", "first": 4, "frames": 90, "continues": True},
                {"path": root / "c.mp4", "first": 0, "frames": 60, "continues": False},
            ], root / "audio.m4a", start=1, frames=228, mix=12, output=output, has_audio=True)
            metadata = probe_video_metadata(output)
            self.assertEqual(metadata.frame_count, 228)
            self.assertTrue(metadata.has_audio)
            frame = extract_frame(output, 84 / 24, root / "middle.png")
            with Image.open(frame) as image:
                red, _green, blue = image.convert("RGB").getpixel((160, 90))
            self.assertGreater(red, 40)
            self.assertGreater(blue, 40)


class WindowRunTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.video = self.root / "source.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24:duration=22",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=22", "-shortest", str(self.video)], check=True,
        )
        self.picture = self.root / "edited.png"
        Image.new("RGB", (832, 480), "red").save(self.picture)
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self.input_dir.mkdir()
        self.takes = []

        def stage(path, category, **_options):
            target = self.input_dir / category / f"{uuid.uuid4().hex}{Path(path).suffix}"
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(path, target)
            return str(target.relative_to(self.input_dir))

        def take(values, remake, progress):
            self.takes.append((values, remake))
            target = self.output_dir / f"{remake.output_prefix or 'single'}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.input_dir / remake.source_video, target)
            yield GenerationUpdate(str(target), "done")

        self.runtime = SimpleNamespace(output_dir=self.output_dir,
                                       prompt_systems={"Viggle Remake": Path("x")})
        self.handlers = RemakeHandlers(EngineDeps(
            runtime_config=lambda: self.runtime, generation_services=lambda: None, stage_file=stage,
            interrupt=lambda: None, h3_take=take, h3_defaults=lambda: default_request(""),
        ))
        self.writer = patch("h3_app.remake.runner.enhance_remake_prompt", self.write)
        self.writer.start()
        self.addCleanup(self.writer.stop)
        self.written = []
        self.requests = []

    def write(self, request, mode, clip, pictures, pins, frames, width, height, *args, previous_prompt="", **_options):
        self.written.append((list(pictures), list(pins), previous_prompt))
        self.requests.append(request)
        return SIX_SECTIONS + f"\n# {len(self.written)}", "Enhanced."

    def run_windows(self, *, index=0, prompt="", picture=None, pin=12, smart=True, end=20):
        return list(self.handlers.generate_remake(
            SWAP, str(self.video), 0, end, 480, prompt, True, picture, None, None, None, pin, None, None, None,
            226, "make a robot", smart, 0, index, True,
        ))

    def project(self):
        return self.handlers.runner.saved("local", self.selection())

    def selection(self):
        return Selection(file_content_sha256(self.video), 0, 20, 480, 0, 226)

    def test_a_long_selection_renders_every_window_and_joins_them(self):
        self.handlers.settings["local"] = {"postprocess": "SeedVR2", "face_refine": True}
        updates = self.run_windows(picture=str(self.picture))
        final, status = updates[-1]
        metadata = probe_video_metadata(Path(final))
        self.assertEqual((metadata.frame_count, metadata.has_audio), (480, True))
        self.assertIn("Combined", status)
        self.assertEqual(Path(final).parent, self.output_dir / "h3")
        project = self.project()
        self.assertGreater(len(project["windows"]), 1)
        self.assertTrue(all(window["state"] == "done" for window in project["windows"]))
        self.assertTrue(all(values["postprocess"] == "None" and values["face_refine"] is True
                            for values, _ in self.takes))
        first, second = self.takes[0][1], self.takes[1][1]
        self.assertEqual(first.pins, (12,))
        # Window 2: the frame carried from window 1 and window 1's picture set the look; held frames fix the start.
        self.assertEqual(len(second.pictures), 2)
        self.assertEqual(second.pins, ())
        self.assertIsNone(first.held_frames)
        held = probe_video_metadata(self.input_dir / second.held_frames)
        self.assertEqual(held.frame_count, 17)
        self.assertEqual((held.width, held.height), (832, 480))
        self.assertEqual(self.written[1][2], self.written[0][2] or SIX_SECTIONS + "\n# 1")

    def reuse_first_prompt(self, **options):
        return list(self.handlers.generate_remake(
            SWAP, str(self.video), 0, 20, 480, SIX_SECTIONS, True, str(self.picture), None, None, None, 12, None, None,
            None, 226, "make a robot", True, 0, 0, True, auto_prompts=False, **options,
        ))

    def test_with_auto_prompts_off_every_window_reuses_the_first_prompt(self):
        self.assertIn("Combined", self.reuse_first_prompt()[-1][1])
        self.assertEqual(self.written, [])
        self.assertEqual({window["prompt"] for window in self.project()["windows"]}, {SIX_SECTIONS})
        self.assertFalse(self.project()["auto_prompts"])
        self.assertEqual({values["prompt"] for values, _remake in self.takes}, {SIX_SECTIONS})

    def test_with_auto_prompts_off_a_typed_prompt_stays_and_written_ones_are_replaced(self):
        self.run_windows(picture=str(self.picture), prompt=SIX_SECTIONS)
        typed = SIX_SECTIONS + "\n# typed"

        def edit(current):
            current["windows"][1].update(prompt=typed, prompt_auto=False, state="changed")
            current["windows"][2].update(state="changed")

        self.handlers.runner.projects.edit(self.project(), edit)
        self.reuse_first_prompt()
        windows = self.project()["windows"]
        self.assertEqual(windows[1]["prompt"], typed)
        self.assertEqual(windows[2]["prompt"], SIX_SECTIONS)

    def test_with_auto_prompts_off_an_empty_first_window_is_still_written(self):
        updates = list(self.handlers.generate_remake(
            SWAP, str(self.video), 0, 20, 480, "", True, str(self.picture), None, None, None, 12, None, None,
            None, 226, "make a robot", True, 0, 0, True, auto_prompts=False,
        ))
        self.assertIn("Combined", updates[-1][1])
        self.assertEqual(len(self.written), 1)
        windows = self.project()["windows"]
        self.assertEqual({window["prompt"] for window in windows}, {windows[0]["prompt"]})

    def test_readiness_says_a_later_window_reuses_the_first_prompt(self):
        message = readiness_message(str(self.video), 0, 20, "", True, {}, (None,) * 4, (None,) * 4, long=True, window=1,
                                    window_frames=226, auto_prompts=False)
        self.assertEqual(message, f"{READY} This window reuses window 1's prompt.")

    def test_held_frames_are_the_end_of_what_the_previous_window_keeps(self):
        self.run_windows(picture=str(self.picture))
        windows = self.project()["windows"]
        offset = windows[1]["render"][0] - windows[0]["render"][0]
        with tempfile.TemporaryDirectory() as folder:
            held, take = Path(folder) / "held.png", Path(folder) / "take.png"
            extract_frame(self.input_dir / self.takes[1][1].held_frames, 0, held)
            extract_frame(windows[0]["take"], offset / 24, take)
            difference = ImageChops.difference(Image.open(held).convert("RGB"), Image.open(take).convert("RGB"))
            self.assertLess(max(high for _low, high in difference.getextrema()), 16)

    def test_a_held_window_waits_for_the_window_before_it(self):
        self.run_windows(picture=str(self.picture))
        project = self.project()
        self.handlers.runner.projects.edit(project, lambda current: current["windows"][0].update(
            take=None, state="pending", pictures=[],
        ))
        updates = self.run_windows(index=1, prompt=project["windows"][1]["prompt"], pin=None)
        self.assertTrue(any("needs a frame" in status for _output, status in updates))
        self.handlers.runner.projects.edit(self.project(), lambda current: current["windows"][1].update(
            state="changed",
        ))
        updates = self.run_windows(index=1, prompt=project["windows"][1]["prompt"], pin=None)
        self.assertTrue(any("continues window 1" in status for _output, status in updates))
        self.assertIn("still need", updates[-1][1])

    def test_a_project_from_before_held_frames_still_crossfades(self):
        self.run_windows(picture=str(self.picture))
        count = len(self.takes)

        def from_before(current):
            current["mix"] = 12
            for window in current["windows"]:
                window.pop("hold", None)
            current["windows"][1]["state"] = "changed"

        project = self.project()
        self.handlers.runner.projects.edit(project, from_before)
        self.run_windows(index=1, prompt=project["windows"][1]["prompt"], pin=None)
        self.assertEqual(len(self.takes), count + 1)
        self.assertIsNone(self.takes[-1][1].held_frames)

    def test_regenerating_only_renders_what_changed_and_flags_what_follows(self):
        self.run_windows(picture=str(self.picture))
        count = len(self.takes)
        project = self.project()
        kept = project["windows"][2]["take"] if len(project["windows"]) > 2 else None
        self.handlers.runner.projects.edit(project, lambda current: current["windows"][1].update(state="changed"))
        self.run_windows(index=1, prompt=project["windows"][1]["prompt"], pin=None)
        self.assertEqual(len(self.takes), count + 1)
        windows = self.project()["windows"]
        self.assertEqual(windows[1]["state"], "done")
        if kept:
            self.assertEqual(windows[2]["state"], "outdated")
            self.assertEqual(windows[2]["take"], kept)

    def test_without_smart_a_window_with_no_frames_is_left_for_you(self):
        updates = self.run_windows(picture=str(self.picture), smart=False)
        self.assertIn("need a frame", updates[-1][1])
        self.assertEqual(len(self.takes), 1)

    def test_a_short_selection_stays_a_single_run(self):
        updates = self.run_windows(picture=str(self.picture), end=9)
        self.assertEqual(len(self.takes), 1)
        self.assertEqual(self.takes[0][1].output_prefix, None)
        self.assertEqual(updates[-1][1], "done")

    def test_a_failed_window_stops_the_run_and_keeps_finished_ones(self):
        calls = []

        def fail_second(values, remake, progress):
            calls.append(remake)
            if len(calls) == 2:
                yield GenerationUpdate(None, "Error: out of memory\n\ntimings")
                return
            target = self.output_dir / f"{remake.output_prefix}.mp4"
            shutil.copy2(self.input_dir / remake.source_video, target)
            yield GenerationUpdate(str(target), "done")

        self.handlers.deps = replace(self.handlers.deps, h3_take=fail_second)
        with self.assertRaisesRegex(H3Error, "Window 2 of .*out of memory"):
            self.run_windows(picture=str(self.picture))
        states = [window["state"] for window in self.project()["windows"]]
        self.assertEqual(states[:2], ["done", "failed"])

    def test_leaving_a_window_saves_it(self):
        self.run_windows(picture=str(self.picture))
        self.handlers.save_window("local", self.selection(), 0, "new prompt", True,
                                  [str(self.picture), None, None, None], [12, None, None, None])
        window = self.project()["windows"][0]
        self.assertEqual((window["prompt"], window["state"]), ("new prompt", "changed"))

    def test_resuming_a_selection_returns_its_windows(self):
        self.run_windows(picture=str(self.picture))
        count = len(self.takes)
        state = self.handlers.selection_state("local", self.selection())
        saved = self.project()["windows"][0]
        opened = state["project"]["windows"][0]
        self.assertTrue(state["long"])
        self.assertEqual(opened["pictures"], saved["pictures"])
        self.assertEqual(opened["pins"], [12])
        self.assertEqual(opened["prompt"], saved["prompt"])
        self.run_windows(prompt=opened["prompt"], picture=opened["pictures"][0], pin=opened["pins"][0])
        self.assertEqual(len(self.takes), count)

    def test_an_unsaved_selection_has_no_windows(self):
        state = self.handlers.selection_state("local", Selection("unsaved", 0, 20, 480, 0, 226))
        self.assertTrue(state["long"])
        self.assertIsNone(state["project"])

    def test_smart_continues_from_window_ones_prompt_without_an_edit_request(self):
        updates = list(self.handlers.generate_remake(
            SWAP, str(self.video), 0, 20, 480, SIX_SECTIONS, True, str(self.picture), None, None, None, 12, None, None,
            None, 226, "", True, 0, 0, True,
        ))
        self.assertIn("Combined", updates[-1][1])
        self.assertEqual(self.requests[0], CONTINUE_REQUEST)
        self.assertEqual(self.written[0][2], SIX_SECTIONS)

    def test_a_first_window_with_no_prompt_or_request_still_says_so(self):
        with self.assertRaisesRegex(H3Error, "needs a prompt, or an edit request"):
            list(self.handlers.generate_remake(
                SWAP, str(self.video), 0, 20, 480, "", True, str(self.picture), None, None, None, 12, None, None,
                None, 226, "", True, 0, 0, True,
            ))

    def test_projects_list_newest_first_and_load_without_an_upload(self):
        self.run_windows(picture=str(self.picture))
        rows = self.handlers.project_rows("local")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "source")
        self.assertTrue(rows[0]["meta"].startswith("20.0 s"))
        loaded = self.handlers.load_project("local", rows[0]["key"])
        project = self.project()
        self.assertEqual(loaded["source"], project["source"])
        self.assertEqual(loaded["source_info"]["sha"], file_content_sha256(self.video))
        self.assertEqual(loaded["selection"]["max_window"], 226)
        self.assertEqual((loaded["mode"], loaded["request"], loaded["smart"], loaded["pinned"], loaded["auto_prompts"]),
                         (SWAP, "make a robot", True, True, True))
        self.assertEqual(loaded["windows"][0]["pictures"], project["windows"][0]["pictures"])

    def test_a_project_from_before_selections_were_saved_still_loads(self):
        self.run_windows(picture=str(self.picture))
        project = self.project()

        def forget(current):
            del current["selection"], current["name"]

        self.handlers.runner.projects.edit(project, forget)
        loaded = self.handlers.load_project("local", project["key"])
        chosen = Selection(**loaded["selection"])
        resumed = self.handlers.runner.saved("local", chosen)
        self.assertEqual(resumed["key"], project["key"])
        self.assertEqual(self.handlers.runner.plan("local", str(self.video), chosen)["key"], project["key"])

    def test_renaming_and_deleting_a_project(self):
        self.run_windows(picture=str(self.picture))
        key = self.project()["key"]
        self.handlers.rename_project("local", key, "Robot dance")
        self.assertEqual(self.handlers.project_rows("local")[0]["name"], "Robot dance")
        with patch("h3_ui.engines.remake.family_busy", return_value=True), self.assertRaises(H3Error):
            self.handlers.delete_project("local", key)
        with patch("h3_ui.engines.remake.family_busy", return_value=False):
            self.handlers.delete_project("local", key)
        self.assertEqual(self.handlers.project_rows("local"), [])
        self.assertIsNone(self.project())

    def test_another_owner_can_see_and_load_a_saved_project(self):
        self.run_windows(picture=str(self.picture))
        key = self.project()["key"]
        rows = self.handlers.project_rows("someone-else")
        self.assertEqual([row["key"] for row in rows], [key])
        loaded = self.handlers.load_project("someone-else", key)
        self.assertEqual(loaded["key"], key)
        self.assertTrue(self.handlers.may_read("someone-else", loaded["source"]))
        self.assertTrue(self.handlers.may_read("someone-else", loaded["windows"][0]["pictures"][0]))

    def test_generating_with_an_empty_editor_keeps_an_auto_prompt(self):
        self.run_windows(picture=str(self.picture))
        count = len(self.takes)
        self.run_windows(picture=str(self.picture))
        self.assertEqual(len(self.takes), count)
        self.assertEqual(self.project()["windows"][0]["state"], "done")

    def test_an_auto_prompt_is_rewritten_when_its_pictures_change(self):
        self.run_windows(picture=str(self.picture))
        written = len(self.written)
        project = self.project()
        self.handlers.runner.projects.edit(project, lambda current: current["windows"][1].update(
            state="changed", use_carried=False,
        ))
        self.run_windows(index=1, pin=None)
        self.assertEqual(len(self.written), written + 1)
        self.handlers.runner.projects.edit(self.project(), lambda current: current["windows"][1].update(
            state="changed", prompt_pictures=99,
        ))
        self.run_windows(index=1, pin=None)
        self.assertEqual(len(self.written), written + 2)

    def test_a_window_drops_intermediate_extras_and_keeps_take_history_until_cleared(self):
        def take(values, remake, progress):
            # Like face refine: the raw clip stays beside the refined take.
            raw = self.output_dir / f"{remake.output_prefix}_00001_.mp4"
            refined = self.output_dir / f"{remake.output_prefix}_face_00001_.mp4"
            raw.parent.mkdir(parents=True, exist_ok=True)
            for path in (raw, refined):
                shutil.copy2(self.input_dir / remake.source_video, path)
                snapshot_path(path).write_text("{}")
            yield GenerationUpdate(str(refined), "done")

        self.handlers.deps = replace(self.handlers.deps, h3_take=take)
        self.run_windows(picture=str(self.picture))
        project = self.project()
        folder = Path(project["folder"])
        takes = {Path(window["take"]).name for window in project["windows"]}
        expected = takes | {snapshot_path(name).name for name in takes}
        self.assertEqual({path.name for path in folder.glob("w*")}, expected)
        first = project["windows"][0]["take"]
        self.handlers.runner.projects.edit(project, lambda current: current["windows"][0].update(state="changed"))
        self.run_windows(picture=str(self.picture))
        updated = self.project()
        second = updated["windows"][0]["take"]
        self.assertNotEqual(first, second)
        self.assertTrue(Path(first).exists())
        self.assertEqual(updated["windows"][0]["takes"], [first, second])
        # Clearing history takes removes superseded takes and prunes window.takes.
        stats = self.handlers.runner.projects.clear_history_takes(updated)
        self.assertEqual(stats["removed_takes"], 1)
        self.assertFalse(Path(first).exists())
        self.assertFalse(snapshot_path(first).exists())
        self.assertTrue(Path(second).exists())
        self.assertEqual(self.project()["windows"][0]["takes"], [second])

    def test_rewrite_on_a_later_window_uses_the_pictures_and_prompt_a_run_would(self):
        self.run_windows(picture=str(self.picture))
        project = self.project()
        window = project["windows"][1]
        with patch("h3_ui.engines.remake.enhance_remake_prompt", return_value=("text", "Enhanced.")) as write,                 patch("h3_ui.engines.remake.trim_source"):
            suggestion, _status = self.handlers.rewrite_prompt(
                "local", self.selection(), 1, "", SWAP, str(self.video), True, [None] * 4, [None] * 4,
                {"model": "gemini-model", "backend": "Gemini", "openai_model": "model"},
                smart=True, use_carried=True,
            )
        self.assertEqual(suggestion, "text")
        expected = window_inputs(project, 1, pinned=True, smart=True)
        self.assertEqual((list(write.call_args.args[3]), list(write.call_args.args[4])), expected)
        self.assertEqual(write.call_args.args[0], CONTINUE_REQUEST)
        self.assertEqual(write.call_args.kwargs["previous_prompt"], project["windows"][0]["prompt"])
        self.assertEqual(write.call_args.kwargs["carried_picture"], expected[0].index(window["carried"]) + 1)

    def test_marking_a_window_uses_changed_not_failed(self):
        self.run_windows(picture=str(self.picture))
        self.handlers.mark_window("local", self.selection(), 1, "", True, [None] * 4, [None] * 4)
        self.assertEqual(self.project()["windows"][1]["state"], "changed")

    def test_rewrite_uses_the_open_windows_span(self):
        self.run_windows(picture=str(self.picture))
        project = self.project()
        first, last = project["windows"][1]["render"]
        with patch("h3_ui.engines.remake.enhance_remake_prompt", return_value=("text", "Enhanced.")) as write, \
                patch("h3_ui.engines.remake.trim_source") as trim:
            self.handlers.rewrite_prompt(
                "local", self.selection(), 1, "robot", SWAP, str(self.video), True,
                [str(self.picture), None, None, None], [12, None, None, None],
                {"model": "gemini-model", "backend": "Gemini", "openai_model": "model"},
            )
        self.assertEqual(trim.call_args.kwargs["start"], first / 24)
        self.assertEqual(trim.call_args.kwargs["frames"], last - first)
        self.assertEqual(write.call_args.args[5], last - first)

    def test_windowed_combine_splices_untouched_source_and_toggles_without_invalidating_windows(self):
        updates = list(self.handlers.generate_remake(
            SWAP, str(self.video), 2.0, 14.0, 480, SIX_SECTIONS, True, str(self.picture),
            None, None, None, 12, None, None, None, 226, "make a robot", True, 0, 0, True,
            keep_rest=True,
        ))
        final, status = updates[-1]
        self.assertIn("untouched source", status)
        meta = probe_video_metadata(Path(final))
        # 22s source -> 528 frames total
        self.assertEqual(meta.frame_count, 528)
        self.assertTrue(meta.has_audio)
        sel = Selection(file_content_sha256(self.video), 2.0, 14.0, 480, 0, 226)
        project = self.handlers.runner.saved("local", sel)
        self.assertTrue(project["keep_rest"])
        self.assertTrue(project["combined"]["spliced"])
        # Toggling keep_rest off does not invalidate rendered windows and allows direct re-combine
        saved = self.handlers.save_project("local", sel, str(self.video), 0, SIX_SECTIONS, True,
                                           [str(self.picture), None, None, None], [12, None, None, None],
                                           {"mode": SWAP, "request": "make a robot", "keep_rest": False})
        self.assertTrue(all(w["state"] == "done" for w in saved["windows"]))
        self.assertIsNone(saved["output"])
        recombined = self.handlers.combine("local", sel, keep_rest=False)
        self.assertFalse(recombined["spliced"])
        self.assertEqual(probe_video_metadata(Path(recombined["output"])).frame_count, 288)


class CutTests(unittest.TestCase):
    def test_cuts_are_found_and_counted_from_the_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, color in (("a", "red"), ("b", "blue")):
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                                f"testsrc=size=320x180:rate=24:d=2", "-vf", f"drawbox=c={color}:t=fill",
                                "-pix_fmt", "yuv420p", str(root / f"{name}.mp4")], check=True)
            (root / "list.txt").write_text("file a.mp4\nfile b.mp4\n", "utf-8")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-i", str(root / "list.txt"),
                            "-c", "copy", str(root / "joined.mp4")], check=True)
            self.assertEqual(detect_cuts(root / "joined.mp4", 1, 3), [24])


class NodeFileTests(unittest.TestCase):
    def test_vendored_nodes_are_upstream_with_only_the_documented_change(self):
        source = (Path(__file__).resolve().parents[1] / "custom_nodes" / "H3Remake" / "nodes.py").read_text("utf-8")
        for name in ("RemakeConditioning", "RemakeKeyframeUntil", "RemakeNoise"):
            self.assertIn(f'"{name}": {name}', source)
        self.assertIn('"short_edge": ("INT", {"default": 480, "min": 480, "max": 736, "step": 32,', source)
        self.assertIn('None if p == "-" else int(p)', source)

    def test_modal_mounts_every_node_file(self):
        # The package imports all of them, so one left out loses every node.
        root = Path(__file__).resolve().parents[1]
        modal = (root / "modal_h3.py").read_text("utf-8")
        mounted = modal[modal.index('"H3Remake" / filename)'):].split("\n", 2)[1]
        for path in (root / "custom_nodes" / "H3Remake").glob("*.py"):
            self.assertIn(f'"{path.name}"', mounted)


if __name__ == "__main__":
    unittest.main()
