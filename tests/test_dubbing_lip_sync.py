"""Frozen dialogue and graph wiring for a prepared H3 lip-sync shot."""

import contextlib
import io
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from h3_app.catalog import DEFAULT_TURBO
from h3_app.dubbing.alignment import FITTED_AUDIO_RATE as RATE
from h3_app.dubbing.lip_sync import (
    LipSyncWindow,
    PLAN_FILE,
    REPORT_FILE,
    _extract_window_slice,
    _is_no_face_error,
    _prepare_h3_lip_sync_models,
    assemble_lip_sync_video,
    build_lip_sync_plan_payload,
    detect_lip_sync_plan,
    filter_lip_sync_windows,
    fitted_dialogue,
    load_lip_sync_plan,
    plan_lip_sync_windows,
    render_dub_lip_sync,
    render_lip_sync_preview,
    resolve_lip_sync_crop_size,
    revise_lip_sync_plan,
    validate_face_size_range,
    validate_lip_sync_engine,
    window_cache_key,
)
from h3_app.dubbing.lip_sync_match import FaceTrack, Shot, ShotSpeakerAssignment, SourceScan, TrackObservation
from h3_app.dubbing import lip_sync_worker
from h3_app.dubbing.results import player_folder
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from h3_app.media_tools import probe_video_metadata
from h3_app.model_types import ModelConfig, ModelProfile
from h3_app.workflows.lip_sync import build_auto_lip_sync_graph, build_lip_sync_graph, snap_h3_frames
from h3_models import MODEL_SPECS
from tests.test_face_refine import by_class, link_id, models


class LipSyncWorkerRenderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.worker = lip_sync_worker.Worker(self.root)
        self.frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(3)]
        self.box = (1, 1, 7, 7)
        self.request = {"video_path": "input.mp4", "audio_path": "audio.wav", "output_path": "out.mp4", "fps": 25}

    def test_musetalk_renders_with_a_multiframe_whisper_tensor_and_one_composite(self):
        self.frames.extend(np.full_like(self.frames[0], value) for value in (3, 4))
        audio_processor = Mock()
        audio_processor.get_audio_feature.return_value = (object(), 1920)
        # NumPy rejects boolean conversion of this batch just as Torch does.
        audio_processor.get_whisper_chunk.return_value = np.zeros((5, 50, 384))
        vae = Mock()
        vae.decode_latents.return_value = [np.full_like(frame, 200) for frame in self.frames[:3]]
        bundle = dict(device="cpu", dtype="float32", vae=vae, unet=Mock(), pe=Mock(), whisper=Mock(),
                      audio_processor=audio_processor, face_parser=Mock(), base=self.root)

        def add_weighted(original, a, rendered, b, offset):
            return np.rint(original * a + rendered * b + offset).astype(np.uint8)

        cv2 = SimpleNamespace(
            resize=lambda frame, *_args, **_kw: frame[:6, :6], INTER_LANCZOS4=1,
            addWeighted=add_weighted,
        )
        torch = Mock()
        torch.inference_mode.side_effect = contextlib.nullcontext
        parsed = self.frames[1].copy()
        parsed[2, 2] = 201
        blending = SimpleNamespace(get_image_prepare_material=Mock(side_effect=[(object(), object()), (None, None), (None, None)]),
                                   get_image_blending=Mock(return_value=parsed))
        fallback_mask = np.zeros((8, 8, 1), dtype=np.float32)
        fallback_mask[3, 3] = 1.0
        with patch.dict(sys.modules, {"cv2": cv2, "torch": torch, "musetalk.utils.blending": blending}), \
                patch.object(self.worker, "_load_musetalk", return_value=bundle), \
                patch.object(lip_sync_worker, "_read_video_frames", return_value=(self.frames, 25)), \
                patch.object(lip_sync_worker, "_detect_faces_per_frame", return_value=[[self.box]] * 5), \
                patch.object(lip_sync_worker, "_feathered_lower_face_mask", return_value=fallback_mask) as fallback, \
                patch.object(lip_sync_worker, "_write_cfr_mp4") as write:
            result = self.worker.handle({"op": "render_musetalk", **self.request,
                                         "active_start_frame": 1, "active_end_frame": 4, "bbox_shift": 1})
        self.assertEqual(result["frames"], 5)
        self.assertEqual(len(torch.stack.call_args.args[0]), 3)
        blending.get_image_blending.assert_called_once()
        self.assertEqual(len(fallback.call_args_list), 2)
        self.assertTrue(all(call.args == (8, 8, (1, 2, 7, 8), 6) for call in fallback.call_args_list))
        write.assert_called_once()
        frames = write.call_args.args[0]
        np.testing.assert_array_equal(frames[0], self.frames[0])
        expected_parsed = self.frames[1].copy()
        expected_parsed[2, 2] = 101
        np.testing.assert_array_equal(frames[1], expected_parsed)
        expected_fallback = self.frames[2].copy()
        expected_fallback[3, 3] = 200
        np.testing.assert_array_equal(frames[2], expected_fallback)
        expected_fallback = self.frames[3].copy()
        expected_fallback[3, 3] = 101
        np.testing.assert_array_equal(frames[3], expected_fallback)
        np.testing.assert_array_equal(frames[4], self.frames[4])

    def test_latentsync_recovers_later_frames_and_leaves_failed_frames_original(self):
        class Processor:
            resolution = 512

            def __init__(self):
                self.face_detector = Mock(side_effect=[
                    (None, None), ((1, 1, 7, 7), np.full((106, 2), 2)), (None, None),
                ])
                self.restorer = SimpleNamespace(
                    align_warp_face=Mock(return_value=(np.zeros((8, 8, 3), dtype=np.uint8), "matrix2")),
                )

            def affine_transform(self, frame):
                box, landmarks = self.face_detector(frame)
                if box is None:
                    raise RuntimeError("Face not detected")
                self.native_box, self.native_landmarks = box, landmarks
                return "face1", "box1", "matrix1"

        class Pipeline:
            device = "cpu"
            image_processor = Processor()

            def affine_transform_video(self, _frames):
                raise AssertionError("Expected the tolerant alignment adapter")

            def __call__(self, **_kwargs):
                self.alignment = self.affine_transform_video(self.frames)

        self.frames = [np.full((12, 12, 3), i, dtype=np.uint8) for i in range(3)]
        self.box = (3, 3, 9, 9)
        pipeline = Pipeline()
        pipeline.frames = self.frames
        original = pipeline.affine_transform_video
        config = SimpleNamespace(data=SimpleNamespace(num_frames=16, resolution=512))
        bundle = dict(pipeline=pipeline, config=config, dtype="float32", latentsync_dir=self.root)
        synced = [np.full_like(frame, 255) for frame in self.frames]
        torch = Mock()
        torch.inference_mode.side_effect = contextlib.nullcontext
        torch.stack.side_effect = tuple
        torch.from_numpy.return_value.permute.return_value = "face2"
        landmarks = [SimpleNamespace(x=0.5, y=0.55) for _ in range(468)]
        for indices, x in (((63, 66, 70, 105, 107), 0.25), ((293, 296, 300, 334, 336), 0.75)):
            for index in indices:
                landmarks[index] = SimpleNamespace(x=x, y=0.25)
        mesh = SimpleNamespace(process=Mock(side_effect=[
            SimpleNamespace(multi_face_landmarks=None),
            SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=landmarks)]),
        ]))
        mediapipe = SimpleNamespace(solutions=SimpleNamespace(
            face_mesh=SimpleNamespace(FaceMesh=lambda **_kwargs: contextlib.nullcontext(mesh))))
        cv2 = SimpleNamespace(resize=lambda frame, *_args, **_kw: frame, INTER_LANCZOS4=1)
        with patch.dict(sys.modules, {"cv2": cv2, "torch": torch, "mediapipe": mediapipe}), \
                patch.object(self.worker, "_load_latentsync", return_value=bundle), \
                patch.object(lip_sync_worker, "_read_video_frames", side_effect=[(self.frames, 25), (synced, 25)]), \
                patch.object(lip_sync_worker, "_detect_faces_per_frame", return_value=[[self.box]] * 3), \
                patch.object(lip_sync_worker, "_feathered_lower_face_mask"), \
                patch.object(lip_sync_worker, "_blend_frame", side_effect=lambda _orig, canvas, *_: canvas), \
                patch.object(lip_sync_worker, "_write_cfr_mp4") as write:
            result = self.worker.handle({"op": "render_latentsync", **self.request})
        rendered = write.call_args.args[0]
        self.assertEqual(result["frames"], 3)
        self.assertEqual(pipeline.alignment[0], ("face1", "face1", "face2"))
        processor = pipeline.image_processor
        self.assertEqual(processor.face_detector.call_count, 3)
        self.assertTrue(all(call.args[0].shape == (8, 8, 3) for call in processor.face_detector.call_args_list))
        self.assertEqual(processor.native_box, (3, 3, 9, 9))
        np.testing.assert_array_equal(processor.native_landmarks, np.full((106, 2), 4))
        anchors = processor.restorer.align_warp_face.call_args.args[1]
        np.testing.assert_allclose(anchors, [[4, 4], [8, 4], [6, 6.4]])
        self.assertEqual(pipeline.affine_transform_video, original)
        self.assertIs(rendered[0], self.frames[0])
        np.testing.assert_array_equal(rendered[1:], synced[1:])
        self.assertTrue(_is_no_face_error(RuntimeError("Face not detected")))

    def test_tbdub_landmarks_follow_target_even_when_bystander_scores_higher(self):
        def detection(x, confidence):
            rel = SimpleNamespace(xmin=x, ymin=0.25, width=0.25, height=0.25)
            return SimpleNamespace(location_data=SimpleNamespace(relative_bounding_box=rel), score=[confidence])

        target = (130, 128, 256, 256)
        other = detection(0.75, 0.99)
        both = [other, detection(0.25, 0.6)]
        choose = lip_sync_worker._tbdub_landmark_box
        self.assertEqual(choose(both, target), (128, 128, 256, 256))
        self.assertEqual(choose([other], target), target)
        self.assertEqual(choose(both, None), (384, 128, 512, 256))

    def test_tbdub_rgb_transport_preserves_channels_and_rejects_truncation(self):
        size = lip_sync_worker.TBDUB_CROP_SIZE
        crops = np.empty((2, size, size, 3), dtype=np.uint8)
        crops[0] = (1, 99, 254)
        crops[1] = (125, 42, 32)
        stream = io.BytesIO(memoryview(crops).cast("B"))
        np.testing.assert_array_equal(list(lip_sync_worker._read_tbdub_rgb(stream, 2)), crops)
        with self.assertRaisesRegex(RuntimeError, "Incomplete TBDub crop"):
            list(lip_sync_worker._read_tbdub_rgb(io.BytesIO(b"short"), 1))

    def test_tbdub_rejects_short_slice_and_padding_only_faces_before_loading(self):
        frames = [self.frames[0]] * 24
        with patch.object(lip_sync_worker, "_read_video_frames", return_value=(frames, 24)), \
                patch.object(lip_sync_worker, "_detect_faces_per_frame", return_value=[[self.box]] + [[]] * 23) as detect, \
                patch.object(self.worker, "_load_tbdub") as load:
            with self.assertRaisesRegex(RuntimeError, "expected 25"):
                self.worker._render_tbdub(dict(self.request, fps=24, source_frames=25))
            with self.assertRaisesRegex(RuntimeError, "No face detected"):
                self.worker._render_tbdub(dict(self.request, fps=24, active_start_frame=3))
            self.assertEqual(len(detect.call_args.args[0]), 24)
            load.assert_not_called()

    def test_tbdub_crop_other_faces_audio_and_render_pipeline(self):
        from PIL import Image
        import soundfile as sf

        # Pure helper checks (hukikae-style bystander detection, crop smoothing, and audio prep).
        others = lip_sync_worker.tbdub_other_face_boxes(
            [(10, 10, 50, 50), (12, 12, 48, 48), (120, 20, 170, 70)],
            target_box=(10, 10, 50, 50),
            width=200,
            height=100,
        )
        self.assertEqual(others, [(116, 16, 174, 74)])

        track = lip_sync_worker.tbdub_crop_track([None, (40, 20, 80, 60), (44, 22, 84, 62)])
        self.assertEqual(len(track), 3)
        self.assertTrue(all(side >= 96.0 for _, _, side in track))
        proj = lip_sync_worker.tbdub_project_box_to_crop((40, 20, 80, 60), track[1])
        self.assertTrue(0 <= proj[0] < proj[2] <= 512 and 0 <= proj[1] < proj[3] <= 512)

        # _prepare_tbdub_audio: audible clip peak-normalized to 0.9 at 16kHz exact length; silence stays zero.
        audible_in = self.root / "audible.wav"
        silent_in = self.root / "silent.wav"
        sf.write(str(audible_in), np.full(4410, 0.2, dtype=np.float32), 44100)
        sf.write(str(silent_in), np.zeros(4410, dtype=np.float32), 44100)
        out_audible = lip_sync_worker._prepare_tbdub_audio(audible_in, 5, self.root / "a16.wav")
        out_silent = lip_sync_worker._prepare_tbdub_audio(silent_in, 5, self.root / "s16.wav")
        samples_a, sr_a = sf.read(str(out_audible), dtype="float32")
        samples_s, sr_s = sf.read(str(out_silent), dtype="float32")
        self.assertEqual((sr_a, len(samples_a)), (16000, 5 * 640))
        self.assertAlmostEqual(float(np.abs(samples_a).max()), 0.9, delta=0.02)
        self.assertEqual((sr_s, len(samples_s)), (16000, 5 * 640))
        self.assertEqual(float(np.abs(samples_s).max()), 0.0)

        # End-to-end mocked _render_tbdub verifying Student 2-step & bystander exclusion & temporal opacity.
        frames = [np.full((64, 128, 3), 20, dtype=np.uint8) for _ in range(4)]
        for frame in frames:
            frame[10:34, 86:110] = 77  # bystander face region
        target_box = (16, 16, 40, 40)
        bystander_box = (86, 10, 110, 34)

        pipeline_calls = []

        class FakeTensor:
            def __init__(self, shape=(1, 48, 20, 32, 32)):
                self.shape = shape

            def __getitem__(self, item):
                if isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], slice):
                    start, stop, _ = item[2].indices(self.shape[2])
                    return FakeTensor((self.shape[0], self.shape[1], max(0, stop - start), *self.shape[3:]))
                return self

            def clone(self):
                return self

        decoded_latent_lengths = []

        class FakeVAE:
            def decode(self, latents, **_kw):
                decoded_latent_lengths.append(latents.shape[2])
                return latents

        class FakePipeline:
            device = "cuda:0"
            vae = FakeVAE()

            def __call__(self, **kwargs):
                pipeline_calls.append(kwargs)
                return None, {"latents": FakeTensor(), "hubert_feat": "cached-hubert"}

            def load_models_to_device(self, _names):
                pass

            def vae_output_to_video(self, _decoded):
                # Return enough frames for preroll + real_length, filled with bright RGB=220.
                return [Image.fromarray(np.full((512, 512, 3), 220, dtype=np.uint8)) for _ in range(12)]

        fake_torch = SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            cat=lambda segs, dim=0: FakeTensor((1, 48, sum(s.shape[2] for s in segs), 32, 32)),
        )
        fake_bundle = {
            "mode": "student",
            "base": self.root,
            "tbdub_dir": self.root,
            "pipeline": FakePipeline(),
            "prompt_embedding": "null-emb",
            "cpu_offload": True,
            "args": SimpleNamespace(
                num_student_steps=2,
                num_inference_steps=30,
                sigma_shift=1.0,
                motion_from_latents=True,
                ref_cfg_scale=2.0,
                audio_cfg_scale=6.0,
            ),
        }
        raw_arr = np.full((4, 512, 512, 3), 20, dtype=np.uint8)

        import cv2  # Keep cv2 in sys.modules across patch.dict(sys.modules, ...).
        _ = cv2
        with patch.dict(sys.modules, {"torch": fake_torch}), \
                patch.object(self.worker, "_load_tbdub", return_value=fake_bundle), \
                patch.object(lip_sync_worker, "_read_video_frames", return_value=([f.copy() for f in frames], 25.0)), \
                patch.object(
                    lip_sync_worker, "_detect_faces_per_frame",
                    return_value=[[target_box, bystander_box]] * 4,
                ), \
                patch.object(
                    lip_sync_worker, "_preprocess_tbdub_crop",
                    return_value=(raw_arr, raw_arr, [[0, 0, 512, 512]] * 4, 0),
                ), \
                patch.object(lip_sync_worker, "_tbdub_color_correct_lab_np", side_effect=lambda gen, _ref, **_kw: gen), \
                patch.object(lip_sync_worker, "_write_cfr_mp4") as write:
            res = self.worker.handle({
                "op": "render_tbdub",
                "video_path": "input.mp4",
                "audio_path": str(audible_in),
                "output_path": str(self.root / "out.mp4"),
                "fps": 25,
                "active_start_frame": 1,
                "active_end_frame": 3,
                "face_target": [28, 28, 1],
                "feather": 6,
                "seed": 42,
                "tbdub_mode": "student",
            })

        self.assertEqual(res["frames"], 4)
        self.assertEqual(len(pipeline_calls), 1)
        self.assertEqual(pipeline_calls[0]["num_inference_steps"], 2)
        self.assertEqual(pipeline_calls[0]["sigma_shift"], 1.0)
        self.assertFalse(pipeline_calls[0]["cfg_merge"])
        self.assertFalse(pipeline_calls[0]["decode_output"])
        self.assertEqual(pipeline_calls[0]["start_idx"], -5)
        # Causal latent slicing trims unused tail padding: 4 + 5 = 9 frames -> 3 latent frames (not 20).
        self.assertEqual(decoded_latent_lengths, [3])
        write.assert_called_once()
        rendered = write.call_args.args[0]
        # Inactive padding frames 0 and 3 remain completely untouched.
        np.testing.assert_array_equal(rendered[0], frames[0])
        np.testing.assert_array_equal(rendered[3], frames[3])
        # Active frame 1 modifies the target face center while keeping bystander face pixels exact.
        self.assertGreater(int(rendered[1][28, 28, 0]), 100)
        np.testing.assert_array_equal(rendered[1][10:34, 86:110], frames[1][10:34, 86:110])

        # The second Student clip starts 72 frames later and reuses HuBERT and motion.
        pipeline_calls.clear()
        decoded_latent_lengths.clear()
        seq_rgb = np.stack([np.full((16, 16, 3), i, dtype=np.uint8) for i in range(149)], axis=0)
        fake_bundle["pipeline"].vae_output_to_video = lambda _: [Image.fromarray(f) for f in seq_rgb]
        fake_bundle["pipeline"].load_models_to_device = Mock()
        import cv2  # Keep cv2 in sys.modules across patch.dict(sys.modules, ...).
        _ = cv2
        with patch.dict(sys.modules, {"torch": fake_torch}), \
                patch.object(lip_sync_worker, "_tbdub_color_correct_lab_np", side_effect=lambda gen, _ref, **_kw: gen), \
                patch.object(lip_sync_worker, "_tbdub_blend_and_paste_bgr", side_effect=lambda gen, *_a, **_kw: [int(f[0, 0, 0]) for f in gen]):
            def infer(count):
                arr = np.zeros((count, 16, 16, 3), dtype=np.uint8)
                return self.worker._infer_tbdub(fake_bundle, None, arr, arr, [[0, 0, 16, 16]] * count, 42)

            self.assertEqual(infer(73), list(range(5, 78)))
            self.assertEqual([c["start_idx"] for c in pipeline_calls], [-5, 67])
            self.assertEqual(pipeline_calls[1]["hubert_feat"], "cached-hubert")
            self.assertIsNotNone(pipeline_calls[1]["motion_latents"])
            # 73 + 5 = 78 frames -> 1 + ceil(77/4) = 21 latent frames (sliced from 38).
            self.assertEqual(decoded_latent_lengths, [21])
            pipeline_calls.clear()
            fake_bundle["mode"] = "teacher"
            fake_bundle["args"].motion_from_latents = False
            self.assertEqual(infer(77), list(range(77)))
            self.assertEqual(len(pipeline_calls), 1)
            self.assertEqual(pipeline_calls[0]["num_inference_steps"], 30)
            self.assertEqual(pipeline_calls[0]["start_idx"], 0)
            fake_bundle["pipeline"].vae_output_to_video = lambda _: []
            with self.assertRaisesRegex(RuntimeError, "decoded 0 frames"):
                infer(77)
            fake_bundle["pipeline"].vae.decode = Mock(side_effect=RuntimeError("decode failed"))
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                infer(77)
            fake_bundle["pipeline"].load_models_to_device.assert_called_with([])

    def test_tbdub_optimizations_oom_recovery_lab_and_fallback_boxes(self):
        from PIL import Image
        from h3_app.dubbing import lip_sync_runtime

        # 24 GB GPUs must not be rejected by LOAD_HEADROOM_MIB before CPU offload can run.
        self.assertLessEqual(lip_sync_runtime.LOAD_HEADROOM_MIB["render_tbdub"], 18 * 1024)

        # Fallback square boxes are synthesized and clamped when FaceLandmarker misses all frames.
        synth = lip_sync_worker._tbdub_fallback_bboxes_from_boxes([None, (100, 100, 200, 200), (10, 10, 50, 50)])
        self.assertEqual(len(synth), 3)
        for x1, y1, x2, y2 in synth:
            self.assertTrue(0.0 <= x1 < x2 <= 512.0 and 0.0 <= y1 < y2 <= 512.0)
            self.assertAlmostEqual(x2 - x1, y2 - y1, places=3)
        self.assertIsNone(lip_sync_worker._tbdub_fallback_bboxes_from_boxes([None, None]))

        # Fast OpenCV CIE Lab color correction shifts generated luminance toward reference.
        gen = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        ref = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        gen[:, :, :16] = 60
        gen[:, :, 16:] = 100
        ref[:, :, :16] = 160
        ref[:, :, 16:] = 220
        corrected = lip_sync_worker._tbdub_color_correct_lab_np(gen, ref)
        self.assertEqual(corrected.shape, gen.shape)
        self.assertGreater(float(corrected.mean()), 150.0)

        # Cached-mask blend & paste converts RGB->BGR and preserves outer raw pixels.
        raw = np.full((2, 128, 128, 3), (10, 20, 30), dtype=np.uint8)
        pasted = lip_sync_worker._tbdub_blend_and_paste_bgr(
            np.full((2, 128, 128, 3), (200, 100, 50), dtype=np.uint8),
            raw,
            raw,
            [[16, 16, 112, 112], [16, 16, 112, 112]],
        )
        self.assertEqual(len(pasted), 2)
        # Outer corner stays raw converted to BGR (30, 20, 10).
        np.testing.assert_array_equal(pasted[0][0, 0], np.array([30, 20, 10], dtype=np.uint8))
        # Center of pasted face reflects generated RGB=(200,100,50) -> BGR=(50,100,200).
        self.assertGreater(int(pasted[0][64, 64, 2]), 150)

        # VAE decode OOM automatically retries with tiled=True.
        tiled_flags = []

        class OomOnceVAE:
            def decode(self, latents, *, tiled=False, **_kw):
                tiled_flags.append(tiled)
                if not tiled:
                    raise RuntimeError("CUDA out of memory")
                return latents

        class FakeTensor:
            shape = (1, 48, 20, 32, 32)
            def __getitem__(self, _): return self
            def clone(self): return self

        class FakePipe:
            device = "cuda:0"
            vae = OomOnceVAE()
            def __call__(self, **_kw):
                return None, {"latents": FakeTensor(), "hubert_feat": "h"}
            def load_models_to_device(self, _names): pass
            def vae_output_to_video(self, _dec):
                return [Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)) for _ in range(10)]

        fake_torch = SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        )
        bundle = {
            "mode": "student",
            "base": self.root,
            "tbdub_dir": self.root,
            "pipeline": FakePipe(),
            "prompt_embedding": "null",
            "cpu_offload": False,
            "args": SimpleNamespace(
                num_student_steps=2, num_inference_steps=30, sigma_shift=1.0,
                motion_from_latents=True, ref_cfg_scale=2.0, audio_cfg_scale=6.0,
            ),
        }
        arr = np.full((4, 16, 16, 3), 120, dtype=np.uint8)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            out = self.worker._infer_tbdub(bundle, None, arr, arr, [[0, 0, 16, 16]] * 4, 0)
        self.assertEqual(len(out), 4)
        self.assertEqual(tiled_flags, [False, True])

        # _render_tbdub automatically reloads with force_cpu_offload=True when non-offload inference OOMs.
        load_calls = []
        infer_attempts = []

        def fake_load(mode, *, force_cpu_offload=None):
            load_calls.append((mode, force_cpu_offload))
            return {**bundle, "cpu_offload": bool(force_cpu_offload)}

        def fake_infer(b, *_a, **_kw):
            infer_attempts.append(b["cpu_offload"])
            if not b["cpu_offload"]:
                raise RuntimeError("CUDA out of memory")
            return [np.full((512, 512, 3), 120, dtype=np.uint8) for _ in range(4)]

        import soundfile as sf
        wav = self.root / "oom_test.wav"
        sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000)
        frames = [np.full((64, 64, 3), 20, dtype=np.uint8) for _ in range(4)]
        with patch.object(self.worker, "_load_tbdub", side_effect=fake_load), \
                patch.object(self.worker, "_infer_tbdub", side_effect=fake_infer), \
                patch.object(lip_sync_worker, "_read_video_frames", return_value=(frames, 25.0)), \
                patch.object(lip_sync_worker, "_detect_faces_per_frame", return_value=[[(16, 16, 48, 48)]] * 4), \
                patch.object(lip_sync_worker, "_preprocess_tbdub_crop", return_value=(arr, arr, [[0, 0, 16, 16]] * 4, 0)), \
                patch.object(lip_sync_worker, "_write_cfr_mp4"):
            res = self.worker.handle({
                "op": "render_tbdub",
                "video_path": "in.mp4",
                "audio_path": str(wav),
                "output_path": str(self.root / "oom_out.mp4"),
                "fps": 25,
                "active_start_frame": 0,
                "active_end_frame": 4,
                "face_target": [32, 32, 0],
                "tbdub_mode": "student",
            })
        self.assertEqual(res["frames"], 4)
        self.assertEqual(load_calls, [("student", None), ("student", True)])
        self.assertEqual(infer_attempts, [False, True])


class LipSyncTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dub = Path(temporary.name) / "finished.mp4"
        self.dub.touch()
        folder = player_folder(self.dub)
        folder.mkdir(parents=True)
        (folder / "alignment.json").write_text(json.dumps({
            "lines": [{"speaker": "A"}, {"speaker": "B"}, {"speaker": "A"}],
            "spoken": {"0": [0.125, 0.25], "1": [0.0, 0.25], "2": [0.375, 0.5]},
        }), encoding="utf-8")
        samples = lambda start, end: round(end * RATE) - round(start * RATE)
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.full(samples(0.125, 0.25), 0.25, dtype=np.float32),
            "1": np.full(samples(0.0, 0.25), 0.75, dtype=np.float32),
            "2": np.full(samples(0.375, 0.5), 0.5, dtype=np.float32),
        })
        self.models = models()
        self.models.turbo_lora_for = lambda _mode, _variant: "pika.safetensors"
        self.model_services = SimpleNamespace(
            load_model_config=lambda: self.models, ensure_base_video_vae=Mock(), ensure_audio_vae=Mock(),
            ensure_lightvae=Mock(), ensure_int8_video_vae=Mock(), ensure_model_keys=Mock(),
            ensure_profile_model=Mock(), ensure_turbo_lora=Mock(), ensure_h3_text_encoder=Mock(),
            ensure_h3_semantic_bridge=Mock(), ensure_h3_veda_predictor=Mock(),
        )

    def test_dialogue_starts_at_the_fitted_time_and_excludes_other_speakers(self):
        dialogue = fitted_dialogue(self.dub, "A", first_frame=4, frames=8)
        self.assertEqual(len(dialogue), round(RATE / 2) - round(4 * RATE / 24))
        first_interval = round(0.25 * RATE) - round(4 * RATE / 24)
        next_interval = round(0.375 * RATE) - round(4 * RATE / 24)
        np.testing.assert_array_equal(dialogue[:first_interval], 0.25)
        np.testing.assert_array_equal(dialogue[first_interval:next_interval], 0)
        np.testing.assert_array_equal(dialogue[next_interval:], 0.5)
        with self.assertRaisesRegex(H3Error, "no audible fitted dialogue"):
            fitted_dialogue(self.dub, "A", first_frame=24, frames=5)

    def test_graph_keeps_dialogue_locked_and_composites_with_the_original_mask(self):
        graph = build_lip_sync_graph(crop="crop.mp4", mask="mask.mp4", dialogue="dialogue.wav",
                                    width=640, height=640, frames=124, models=self.models,
                                    refinement={}, output_prefix="preview")
        held = by_class(graph, "H3SourceAudioLatent")
        mask = by_class(graph, "H3LipSyncMask")
        self.assertEqual(held["audio"], [link_id(graph, "LoadAudio"), 0])
        self.assertEqual(mask["latent"], [link_id(graph, "H3SourceAudioLatent"), 0])
        sample = by_class(graph, "SamplerCustomAdvanced")
        self.assertEqual(sample["latent_image"], [link_id(graph, "H3LipSyncMask"), 0])
        composite = by_class(graph, "ImageCompositeMasked")
        self.assertEqual(composite["mask"], [link_id(graph, "H3LipSyncMask"), 1])
        self.assertEqual(composite["destination"], mask["source_frames"])
        self.assertEqual(by_class(graph, "KSamplerSelect")["sampler_name"], "euler")

    def test_prepared_crop_can_submit_with_fitted_audio(self):
        def stage(path, category):
            self.assertEqual(category, "lip_sync")
            if path.endswith(".wav"):
                with wave.open(path, "rb") as audio:
                    self.assertEqual((audio.getframerate(), audio.getnchannels()), (RATE, 1))
                    self.assertEqual(audio.getnframes(), round(22 * RATE / 24))
            return Path(path).name

        def submit(graph, client_id):
            self.assertTrue(by_class(graph, "SaveVideo")["filename_prefix"].endswith(client_id))
            self.model_services.ensure_profile_model.assert_called_once_with(
                "speed", self.models.profile("speed"), "Text to video",
            )
            self.model_services.ensure_turbo_lora.assert_called_once_with(
                self.models, DEFAULT_TURBO, "Text to video",
            )
            self.model_services.ensure_base_video_vae.assert_called_once_with(self.models)
            return client_id

        services = SimpleNamespace(
            models=self.model_services,
            media=SimpleNamespace(probe_video_metadata=Mock(return_value=SimpleNamespace(
                fps=24, width=640, height=640, frame_count=22)), stage_file=stage,
                resolve_output=lambda history, _: Path(f"{history}_00001_.mp4")),
            execution=SimpleNamespace(submit_prompt=Mock(side_effect=submit), wait_for_history=lambda prompt_id: prompt_id,
                                      poll_comfy_progress=lambda *_: []),
        )
        options = dict(dub=self.dub, speaker="A", first_frame=0, crop=Path("crop.mp4"), mask=Path("mask.mp4"),
                       services=services)
        result = list(render_lip_sync_preview(**options))
        self.assertIsInstance(result[-1], Path)

        services.execution.submit_prompt.reset_mock()
        preview = render_lip_sync_preview(**options)
        self.assertEqual(next(preview), "Checking the lip-sync window")
        self.assertEqual(next(preview), "Preparing H3 lip-sync models")
        self.assertEqual(next(preview), "Rendering the H3 mouth patch")
        with patch("h3_app.dubbing.lip_sync.check_cancelled", side_effect=JobCancelled("Stopped")):
            with self.assertRaises(JobCancelled):
                next(preview)
        services.execution.submit_prompt.assert_not_called()

    def test_prepare_h3_lip_sync_models_provisions_full_stack(self):
        cfg = ModelConfig(
            {"speed": ModelProfile("Test", "base.safetensors", "ref.safetensors")},
            "speed",
            MODEL_SPECS["text_encoder_int8"].local_name,
            "video.safetensors",
            "audio.safetensors",
            turbo_lora="turbo.safetensors",
        )
        _prepare_h3_lip_sync_models(self.model_services, cfg, {})
        self.model_services.ensure_profile_model.assert_called_once_with(
            "speed", cfg.profile("speed"), "Text to video",
        )
        self.model_services.ensure_turbo_lora.assert_called_once_with(
            cfg, DEFAULT_TURBO, "Text to video",
        )
        self.model_services.ensure_h3_text_encoder.assert_called_once_with(cfg, "INT8 ConvRot")
        self.model_services.ensure_base_video_vae.assert_called_once_with(cfg)
        self.model_services.ensure_audio_vae.assert_called_once_with(cfg)
        self.model_services.ensure_h3_semantic_bridge.assert_called_once_with()
        self.model_services.ensure_h3_veda_predictor.assert_not_called()

        model_services_veda = SimpleNamespace(
            ensure_profile_model=Mock(), ensure_turbo_lora=Mock(), ensure_h3_text_encoder=Mock(),
            ensure_base_video_vae=Mock(), ensure_audio_vae=Mock(), ensure_lightvae=Mock(),
            ensure_int8_video_vae=Mock(), ensure_h3_semantic_bridge=Mock(),
            ensure_h3_veda_predictor=Mock(),
        )
        _prepare_h3_lip_sync_models(
            model_services_veda,
            cfg,
            {"attention_mode": "Veda", "semantic_bridge": False, "text_encoder": "BF16"},
        )
        model_services_veda.ensure_h3_text_encoder.assert_called_once_with(cfg, "BF16")
        model_services_veda.ensure_h3_semantic_bridge.assert_not_called()
        model_services_veda.ensure_h3_veda_predictor.assert_called_once_with("Text to video")

    def test_invalid_crop_is_rejected_before_staging(self):
        media = SimpleNamespace(probe_video_metadata=Mock(return_value=SimpleNamespace(
            fps=24, width=641, height=640, frame_count=22)), stage_file=Mock())
        with self.assertRaisesRegex(H3Error, "multiples of 32"):
            list(render_lip_sync_preview(dub=self.dub, speaker="A", first_frame=0, crop=Path("crop.mp4"),
                                         mask=Path("mask.mp4"), services=SimpleNamespace(media=media)))
        media.stage_file.assert_not_called()

    def test_snap_h3_frames_rounds_up_to_17k_plus_5(self):
        self.assertEqual(snap_h3_frames(1), 5)
        self.assertEqual(snap_h3_frames(5), 5)
        self.assertEqual(snap_h3_frames(6), 22)
        self.assertEqual(snap_h3_frames(22), 22)
        self.assertEqual(snap_h3_frames(23), 39)
        self.assertEqual(snap_h3_frames(362), 362)
        with self.assertRaises(H3Error):
            snap_h3_frames(0)
        with self.assertRaises(H3Error):
            snap_h3_frames(363)

    def test_plan_windows_splits_cuts_skips_overlaps_and_uses_visual_hints(self):
        folder = player_folder(self.dub)
        samples = lambda start, end: round(end * RATE) - round(start * RATE)
        (folder / "alignment.json").write_text(json.dumps({
            "lines": [
                {"speaker": "A", "visual_speaker": {"time": 0.5, "visibility": "on_screen", "face_center": [0.25, 0.5]}},
                {"speaker": "A"},
                {"speaker": "B"},  # overlaps with line 1 from 2.2..2.6
                {"speaker": "A", "visual_speaker": {"time": 4.2, "visibility": "off_screen"}},
                {"speaker": "B", "visual_speaker": {"time": 5.5, "visibility": "on_screen", "face_center": [0.75, 0.4]}},
            ],
            "spoken": {
                "0": [0.2, 1.0],
                "1": [1.3, 2.6],
                "2": [2.2, 3.0],
                "3": [4.0, 4.6],
                "4": [5.0, 6.5],  # extends past 6.0s video_duration
            },
        }), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.full(samples(0.2, 1.0), 0.2, dtype=np.float32),
            "1": np.full(samples(1.3, 2.6), 0.2, dtype=np.float32),
            "2": np.full(samples(2.2, 3.0), 0.3, dtype=np.float32),
            "3": np.full(samples(4.0, 4.6), 0.2, dtype=np.float32),
            "4": np.full(samples(5.0, 6.5), 0.3, dtype=np.float32),
        })
        # Shot cut at 1.5s splits A's second line; overlap 2.2..2.6 is dropped; off_screen line 3 is skipped;
        # line 4 is clamped to 6.0s.
        windows = plan_lip_sync_windows(
            self.dub, video_duration=6.0, video_size=(1280, 720), shot_cuts=[1.5],
        )
        # Expect: A [0.2..1.5] (merged line 0 + pre-cut part of line 1), A [1.5..2.2], B [2.6..3.0], B [5.0..6.0]
        self.assertEqual([w.speaker for w in windows], ["A", "A", "B", "B"])
        # No window crosses the 1.5s cut.
        self.assertLessEqual(windows[0].end, 1.5 + 1e-6)
        self.assertGreaterEqual(windows[1].start, 1.5 - 1e-6)
        # Overlap 2.2..2.6 is excluded from active intervals.
        self.assertLessEqual(windows[1].active_end, 2.2 + 1e-6)
        self.assertGreaterEqual(windows[2].active_start, 2.6 - 1e-6)
        # Last window is clamped to video_duration=6.0.
        self.assertLessEqual(windows[-1].end, 6.0 + 1e-6)
        # Visual hints mapped to pixel coordinates.
        self.assertIsNotNone(windows[0].face_target)
        self.assertEqual(windows[0].face_target[:2], (320, 360))
        self.assertIsNotNone(windows[-1].face_target)
        self.assertEqual(windows[-1].face_target[:2], (960, 288))
        # All windows satisfy H3's 17k+5 render grid and never overlap each other.
        for prev, curr in zip(windows, windows[1:]):
            self.assertLessEqual(prev.end, curr.start + 1e-6)
        for w in windows:
            self.assertEqual((w.render_frames - 5) % 17, 0)
            self.assertGreaterEqual(w.render_frames, w.source_frames)

    def test_contained_overlap_stays_out_of_active_windows(self):
        data = {"lines": [{"speaker": "A"}, {"speaker": "B"}], "spoken": {"0": [0, 3], "1": [1, 1.5]}}
        (player_folder(self.dub) / "alignment.json").write_text(json.dumps(data), encoding="utf-8")
        for speaker in (None, "A"):
            windows = plan_lip_sync_windows(self.dub, 4, speaker=speaker)
            self.assertEqual([(w.active_start, w.active_end) for w in windows], [(0, 1), (1.5, 3)])

    def test_fitted_speech_across_cut_is_reviewable(self):
        from h3_app.dubbing.lip_sync_match import assign_speakers_to_shots

        lines = [{"speaker": "A", "start": 0.5, "end": 1}]
        spoken = {"0": [0.75, 1.5]}
        (player_folder(self.dub) / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}))
        face = FaceTrack(3, 1, 1.25, 1.25, (TrackObservation(1.25, (0.3, 0.25, 0.2, 0.2)),))
        scan = SourceScan("test", 2, 640, 480, 24, (1,), (Shot(0, 0, 1), Shot(1, 1, 2, (face,))))
        assignments = assign_speakers_to_shots(scan, lines, spoken=spoken)
        self.assertEqual(assignments[(1, "A")].status, "uncertain")
        windows = plan_lip_sync_windows(self.dub, 2, shot_cuts=[1], assignments=assignments, require_assignment=True)
        self.assertEqual([w.shot_index for w in windows], [0])
        plan = build_lip_sync_plan_payload(dub=self.dub, scan=scan, lines=lines, spoken=spoken,
                                           assignments=assignments, windows=windows)
        revise_lip_sync_plan(self.dub, plan, {(1, "A"): 3}, reset=set())
        revised = load_lip_sync_plan(self.dub)
        self.assertEqual([w["shot_index"] for w in revised["windows"]], [0, 1])

    def test_manual_transcript_visual_speakers_flow_to_matching_and_windows(self):
        from h3_app.dubbing.lip_sync_match import Shot, SourceScan, assign_speakers_to_shots

        folder = player_folder(self.dub)
        samples = lambda start, end: round(end * RATE) - round(start * RATE)
        visual_speakers = [
            {"speaker": "A", "time": 0.5, "visibility": "on_screen", "face_center": [0.25, 0.5]},
            {"speaker": "B", "time": 2.5, "visibility": "off_screen"},
        ]
        lines = [
            {"speaker": "A", "start": 0.2, "end": 1.2},
            {"speaker": "B", "start": 2.0, "end": 3.0},
        ]
        (folder / "alignment.json").write_text(json.dumps({
            "lines": lines,
            "spoken": {"0": [0.2, 1.2], "1": [2.0, 3.0]},
            "visual_speakers": visual_speakers,
        }), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.full(samples(0.2, 1.2), 0.2, dtype=np.float32),
            "1": np.full(samples(2.0, 3.0), 0.3, dtype=np.float32),
        })
        scan = SourceScan(
            fingerprint="fp", duration=4.0, fps=24.0, width=1280, height=720, cuts=(), backend="none",
            shots=(Shot(index=0, start=0.0, end=4.0, tracks=()),),
        )
        assignments = assign_speakers_to_shots(scan, lines, visual_speakers=visual_speakers)
        self.assertEqual(assignments[(0, "A")].source, "gemini")
        self.assertEqual(assignments[(0, "A")].face_center, (0.25, 0.5))
        self.assertEqual(assignments[(0, "B")].status, "off_screen")
        windows = plan_lip_sync_windows(
            self.dub, video_duration=4.0, video_size=(1280, 720), assignments=assignments,
        )
        self.assertEqual([w.speaker for w in windows], ["A"])
        self.assertEqual(windows[0].face_target[:2], (320, 360))

    def test_single_gemini_hint_covers_later_windows_in_same_shot_without_tracks(self):
        from h3_app.dubbing.lip_sync_match import Shot, SourceScan, assign_speakers_to_shots

        folder = player_folder(self.dub)
        visual_speakers = [
            {"speaker": "A", "time": 0.5, "visibility": "on_screen", "face_center": [0.25, 0.5]},
        ]
        lines = [
            {"speaker": "A", "start": 0.2, "end": 1.2},
            {"speaker": "A", "start": 3.0, "end": 4.0},
        ]
        (folder / "alignment.json").write_text(json.dumps({
            "lines": lines,
            "spoken": {"0": [0.2, 1.2], "1": [3.0, 4.0]},
            "visual_speakers": visual_speakers,
        }), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{"0": np.ones(1, dtype=np.float32), "1": np.ones(1, dtype=np.float32)})
        scan = SourceScan(
            fingerprint="fp", duration=5.0, fps=24.0, width=1280, height=720, cuts=(), backend="none",
            shots=(Shot(index=0, start=0.0, end=5.0, tracks=()),),
        )
        assignments = assign_speakers_to_shots(scan, lines, visual_speakers=visual_speakers)
        windows = plan_lip_sync_windows(
            self.dub, video_duration=5.0, video_size=(1280, 720), assignments=assignments, require_assignment=True,
        )
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[1].face_target[:2], (320, 360))
        self.assertEqual(windows[1].face_target[2], (windows[1].active_start_frame + windows[1].active_end_frame) // 2)

    def test_review_edit_overrides_off_screen_hint_and_preserves_other_decisions(self):
        folder = player_folder(self.dub)
        lines = [
            {"speaker": "A", "start": 0.3, "end": 1.0, "visual_speaker": {"visibility": "off_screen"}},
            {"speaker": "B", "start": 1.3, "end": 1.9},
        ]
        spoken = {"0": [0.3, 1.0], "1": [1.3, 1.9]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez(folder / "alignment.npz", **{key: np.ones(1) for key in spoken})
        face = FaceTrack(7, 0, 0.5, 1.6, (TrackObservation(0.5, (0.1, 0.1, 0.3, 0.3)),
                                          TrackObservation(1.6, (0.5, 0.1, 0.3, 0.3))))
        scan = SourceScan("fp", 2.0, 640, 480, 24.0, (), (Shot(0, 0.0, 2.0, (face,)),), "yolo-mediapipe")
        auto_decision = ShotSpeakerAssignment(0, "B", "matched", 7, (0.25, 0.25), 1.6, "gemini-decision", 0.9)
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "off_screen", None, None, 0.6, "gemini", 0.9),
            (0, "B"): auto_decision,
        }
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=[],
        )
        revise_lip_sync_plan(self.dub, plan, {(0, "A"): 7}, reset=set())
        reviewed = load_lip_sync_plan(self.dub)
        self.assertNotEqual(reviewed["revision"], plan["revision"])
        self.assertEqual(reviewed["assignments"][0]["status"], "manual")
        self.assertEqual(reviewed["assignments"][1], auto_decision.to_dict())
        self.assertEqual([window["speaker"] for window in reviewed["windows"]], ["A", "B"])

        second = reviewed["windows"][1]
        self.assertEqual(second["face_target"], [416, 120, round(1.6 * 24) - second["first_frame"]])
        revise_lip_sync_plan(self.dub, reviewed, {}, reset={(0, "A")})
        self.assertEqual(load_lip_sync_plan(self.dub)["assignments"][0], assignments[(0, "A")].to_dict())

        # An empty reviewed selection must stay empty even if auto detection could now find a match.
        with patch("h3_app.dubbing.lip_sync.get_or_scan_source") as scanner:
            with self.assertRaisesRegex(H3Error, "No confident on-screen"):
                list(render_dub_lip_sync(dub=self.dub, services=None, reviewed_plan=plan))
            scanner.assert_not_called()

    def test_auto_graph_wires_face_track_lower_mask_audio_lock_and_stitch(self):
        graph = build_auto_lip_sync_graph(
            video="slice.mp4", dialogue="dialogue.wav", frames=73, models=self.models,
            refinement={}, output_prefix="auto", crop_size=640, active_start=4, active_end=60,
            face_target=(320, 240, 12),
        )
        track = by_class(graph, "H3FaceTrackCrop")
        self.assertEqual(track["select"], "closest_to_xy")
        self.assertEqual((track["X"], track["Y"], track["frame_index"]), (320, 240, 12))
        self.assertEqual(track["cut_detection"], "none")
        self.assertEqual(track["absent_shots"], "off")
        self.assertEqual(track["crop_factor"], 1.65)
        self.assertEqual((track["smooth_window"], track["size_smooth_window"]), (11, 31))
        lower = by_class(graph, "H3LowerFaceMask")
        self.assertEqual(lower["crops"], [link_id(graph, "H3FaceTrackCrop"), 0])
        self.assertEqual(lower["transform"], [link_id(graph, "H3FaceTrackCrop"), 1])
        self.assertEqual((lower["active_start"], lower["active_end"]), (4, 60))
        self.assertTrue(lower["separate_opacity"])
        self.assertEqual(lower["stitch_feather"], 6)
        self.assertEqual(lower["edge_ramp"], 3)
        prep = by_class(graph, "H3LipSyncPrepareCrop")
        self.assertEqual(prep["crops"], [link_id(graph, "H3FaceTrackCrop"), 0])
        self.assertEqual(prep["denoise_mask"], [link_id(graph, "H3LowerFaceMask"), 0])
        inject = by_class(graph, "H3InjectVideoLatent")
        self.assertEqual(inject["images"], [link_id(graph, "H3LipSyncPrepareCrop"), 0])
        mask = by_class(graph, "H3LipSyncMask")
        self.assertEqual(mask["mouth_mask"], [link_id(graph, "H3LowerFaceMask"), 0])
        fl2va = by_class(graph, "MiniMaxH3ImageToVideo")
        self.assertIn("first_frame", fl2va)
        self.assertIn("last_frame", fl2va)
        blend = by_class(graph, "H3LipSyncBlend")
        self.assertEqual(blend["source_crops"], [link_id(graph, "H3FaceTrackCrop"), 0])
        self.assertEqual(blend["generated_crops"], [link_id(graph, "VAEDecode"), 0])
        self.assertEqual(blend["composite_mask"], [link_id(graph, "H3LowerFaceMask"), 2])
        self.assertTrue(blend["match_only"])
        self.assertEqual(blend["temporal_smooth"], 5)
        stitch = by_class(graph, "H3FaceStitch")
        self.assertEqual(stitch["masks"], [link_id(graph, "H3LowerFaceMask"), 1])
        self.assertEqual(stitch["refined_crops"], [link_id(graph, "H3LipSyncBlend"), 0])
        self.assertEqual(stitch["feather"], 0)
        self.assertTrue(stitch["feather_scales_with_crop"])
        self.assertEqual(stitch["undetected_frames"], "skip")
        self.assertEqual(stitch["colour_match"], 0.0)
        self.assertEqual(stitch["base_images"], [link_id(graph, "GetVideoComponents"), 0])

        default_graph = build_auto_lip_sync_graph(
            video="slice.mp4", dialogue="dialogue.wav", frames=73, models=self.models,
            refinement={}, output_prefix="auto",
        )
        self.assertEqual(by_class(default_graph, "H3FaceTrackCrop")["select"], "largest_face")
        default_fl2va = by_class(default_graph, "MiniMaxH3ImageToVideo")
        self.assertNotIn("first_frame", default_fl2va)
        self.assertNotIn("last_frame", default_fl2va)

        ref_graph = build_auto_lip_sync_graph(
            video="slice.mp4", dialogue="dialogue.wav", frames=73, models=self.models,
            refinement={"mode": "Reference media"}, output_prefix="auto", active_start=4, active_end=60,
        )
        refs = by_class(ref_graph, "H3LipSyncSelectRefFrames")
        self.assertEqual(refs["crops"], [link_id(ref_graph, "H3FaceTrackCrop"), 0])
        ref2v = by_class(ref_graph, "MiniMaxH3ReferenceToVideo")
        self.assertEqual(ref2v["ref_images.ref_image_0"], [link_id(ref_graph, "H3LipSyncSelectRefFrames"), 0])
        self.assertEqual(ref2v["ref_images.ref_image_1"], [link_id(ref_graph, "H3LipSyncSelectRefFrames"), 1])
        self.assertEqual(ref2v["ref_image_size"], "match")

    def test_auto_graph_uses_ui_default_quality_profile_when_available(self):
        from h3_app.model_types import ModelConfig, ModelProfile

        prod_models = ModelConfig(
            {
                "speed": ModelProfile("Speed", "minimax_h3_fl2va_pruned_nvfp4.safetensors", "speed_ref.safetensors"),
                "quality": ModelProfile(
                    "Quality",
                    "minimax_h3_fl2va_int8_convrot.safetensors",
                    "minimax_h3_ref2va_int8_convrot.safetensors",
                ),
            },
            "speed", "text.safetensors", "video.safetensors", "audio.safetensors",
            turbo_lora="turbo.safetensors",
        )
        prod_models.turbo_lora_for = lambda _mode, _variant: "fusion8.safetensors"
        graph = build_auto_lip_sync_graph(
            video="slice.mp4", dialogue="dialogue.wav", frames=73, models=prod_models,
            refinement={"_source_duration": 73 / 24}, output_prefix="auto",
        )
        self.assertEqual(
            by_class(graph, "UNETLoader")["unet_name"],
            "minimax_h3_fl2va_int8_convrot.safetensors",
        )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_assembly_keeps_fractional_rate_frame_count_across_many_windows(self):
        root = self.dub.parent
        dub = root / "fractional.mp4"
        patch_video = root / "patch.mp4"
        for path, rate, frames in ((dub, "30000/1001", "300"), (patch_video, "24", "22")):
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=s=160x120:r={rate}",
                "-frames:v", frames, "-c:v", "libx264", str(path),
            ], check=True)
        windows = [
            (LipSyncWindow("A", index / 2, (index + 1) / 2, index / 2, (index + 1) / 2,
                           index * 12, 12, 22, 0, 12), patch_video)
            for index in range(20)
        ]
        # Include a source-only interval so the final timeline contains both kinds of segment.
        windows.pop(10)
        with patch("h3_app.dubbing.lip_sync.has_encoder", return_value=False):
            out = assemble_lip_sync_video(dub, windows, root / "assembled.mp4")
        self.assertEqual(probe_video_metadata(out).frame_count, 300)
        self.assertAlmostEqual(probe_video_metadata(out).fps, 30000 / 1001)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_assembly_rotates_source_and_rejects_an_unreadable_patch(self):
        root = self.dub.parent
        source, dub, output = (root / name for name in ("source.mp4", "rotated.mp4", "assembled.mp4"))
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=24:d=1",
            "-c:v", "libx264", str(source),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(source),
            "-c", "copy", str(dub),
        ], check=True)
        window = LipSyncWindow("A", 0.25, 0.75, 0.25, 0.75, 6, 12, 22, 0, 12)
        with patch("h3_app.dubbing.lip_sync.has_encoder", return_value=False):
            assemble_lip_sync_video(dub, [(window, source)], output)
            meta = probe_video_metadata(output)
            self.assertEqual((meta.width, meta.height, meta.frame_count, meta.rotation), (120, 160, 24, 0))
            invalid = root / "broken-window.mp4"
            invalid.write_bytes(b"not a video")
            before = output.read_bytes()
            with self.assertRaisesRegex(H3Error, "Could not decode.*broken-window"):
                assemble_lip_sync_video(dub, [(window, invalid)], output)
            self.assertEqual(output.read_bytes(), before)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_render_dub_lip_sync_end_to_end_preserves_audio_and_subtitles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "subs.srt"
            srt.write_text("1\n00:00:00,200 --> 00:00:01,500\nHello world\n", encoding="utf-8")
            dub = root / "dubbed.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=navy:s=320x240:r=24:d=2.5",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5",
                "-i", str(srt),
                "-map", "0:v:0", "-map", "1:a:0", "-map", "1:a:0", "-map", "2:s:0",
                "-metadata:s:a:1", "language=eng",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-c:s", "mov_text",
                str(dub),
            ], check=True)
            folder = player_folder(dub)
            folder.mkdir(parents=True)
            samples = round(1.2 * RATE) - round(0.4 * RATE)
            (folder / "alignment.json").write_text(json.dumps({
                "lines": [{"speaker": "A", "start": 0.4, "end": 1.2}],
                "spoken": {"0": [0.4, 1.2]},
            }), encoding="utf-8")
            np.savez_compressed(folder / "alignment.npz", **{"0": np.full(samples, 0.25, dtype=np.float32)})

            staged_videos: dict[str, Path] = {}
            out_dir = root / "comfy_out"
            out_dir.mkdir()

            def stage(path, category):
                self.assertEqual(category, "lip_sync")
                src = Path(path)
                if src.suffix == ".mp4":
                    copied = out_dir / f"staged_{len(staged_videos)}.mp4"
                    shutil.copy2(src, copied)
                    staged_videos[copied.name] = copied
                    return copied.name
                return src.name

            rendered_map: dict[str, Path] = {}

            def submit(graph, client_id):
                video_name = by_class(graph, "LoadVideo")["file"]
                expected_frames = by_class(graph, "MiniMaxH3ImageToVideo")["length"]
                self.model_services.ensure_profile_model.assert_called_once_with(
                    "speed", self.models.profile("speed"), "Text to video",
                )
                self.model_services.ensure_turbo_lora.assert_called_once_with(
                    self.models, DEFAULT_TURBO, "Text to video",
                )
                self.model_services.ensure_base_video_vae.assert_called_once_with(self.models)
                self.model_services.ensure_audio_vae.assert_called_once_with(self.models)
                self.model_services.ensure_lightvae.assert_called_once_with("LightVAE Lite", "none")
                self.model_services.ensure_model_keys.assert_called_once_with(("face_yolov8m",))
                self.assertEqual(by_class(graph, "VAELoader")["vae_name"], self.models.video_vae)
                self.assertEqual(by_class(graph, "LightVAELoader")["encoder"],
                                 "lightvae-lite-h3-encoder.safetensors")
                slice_meta = probe_video_metadata(staged_videos[video_name])
                self.assertEqual(slice_meta.frame_count, expected_frames)
                self.assertEqual((slice_meta.frame_count - 5) % 17, 0)
                # Stub ComfyUI: return the sliced 24fps video as the rendered window output.
                rendered = out_dir / f"{client_id}_00001_.mp4"
                shutil.copy2(staged_videos[video_name], rendered)
                rendered_map[client_id] = rendered
                return client_id

            services = SimpleNamespace(
                models=self.model_services,
                media=SimpleNamespace(
                    probe_video_metadata=probe_video_metadata,
                    stage_file=stage,
                    resolve_output=lambda history, _: rendered_map[history],
                ),
                execution=SimpleNamespace(
                    submit_prompt=Mock(side_effect=submit),
                    wait_for_history=lambda prompt_id: prompt_id,
                    poll_comfy_progress=lambda *_: [],
                ),
            )
            def scanner(_video, cuts):
                return SourceScan("test", 2.5, 320, 240, 24.0, tuple(cuts), (Shot(0, 0.0, 2.5),))

            plan = list(detect_lip_sync_plan(dub=dub, scanner=scanner))[-1]
            self.assertEqual(plan["windows_count"], 1)
            with patch("h3_app.dubbing.lip_sync.get_or_scan_source") as rescan:
                updates = list(render_dub_lip_sync(
                    dub=dub, services=services, crop_size=320, reviewed_plan=load_lip_sync_plan(dub),
                    engine="h3",
                    refinement={"video_encoder": "LightVAE Lite", "lightvae_decoder": "none",
                                "use_sol_vae": False, "use_int8_vae": False, "use_lynnreal_vae": False},
                ))
                rescan.assert_not_called()
            assembled = updates[-1]
            self.assertIsInstance(assembled, Path)
            self.assertTrue(assembled.is_file())
            self.assertEqual(assembled.name, "dubbed.lipsync.mp4")

            # Verify output video dimensions, duration, audio stream, and subtitle stream are preserved.
            out_meta = probe_video_metadata(assembled)
            self.assertEqual((out_meta.width, out_meta.height), (320, 240))
            self.assertAlmostEqual(out_meta.duration, 2.5, delta=0.15)
            self.assertTrue(out_meta.has_audio)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:stream_tags=language:stream_disposition=default", "-of", "json", str(assembled)],
                capture_output=True, text=True, check=True,
            )
            stream_types = [s["codec_type"] for s in json.loads(probe.stdout)["streams"]]
            self.assertIn("video", stream_types)
            audio = [s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "audio"]
            self.assertEqual(len(audio), 2)
            self.assertEqual(audio[0]["disposition"]["default"], 1)
            self.assertEqual(audio[1]["tags"]["language"], "eng")
            self.assertIn("subtitle", stream_types)

    def test_face_size_calculation_filtering_and_manual_override_exemption(self):
        folder = player_folder(self.dub)
        lines = [
            {"speaker": "A", "start": 0.1, "end": 0.6},
            {"speaker": "B", "start": 1.2, "end": 1.8},
        ]
        spoken = {"0": [0.1, 0.6], "1": [1.2, 1.8]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.ones(round(0.5 * RATE), dtype=np.float32),
            "1": np.ones(round(0.6 * RATE), dtype=np.float32),
        })
        small_track = FaceTrack(0, 0, 0.1, 0.9, (
            TrackObservation(0.15, (0.1, 0.1, 0.04, 0.04)),
            TrackObservation(0.35, (0.1, 0.1, 0.06, 0.06)),
            TrackObservation(0.55, (0.1, 0.1, 0.20, 0.20)),
            TrackObservation(0.90, (0.1, 0.1, 0.20, 0.20)),
        ))
        large_track = FaceTrack(1, 1, 1.2, 1.8, (
            TrackObservation(1.3, (0.3, 0.2, 0.25, 0.30)),
            TrackObservation(1.6, (0.3, 0.2, 0.25, 0.34)),
        ))
        scan = SourceScan("fp", 2.0, 1280, 720, 24.0, (1.0,), (
            Shot(0, 0.0, 1.0, (small_track,)),
            Shot(1, 1.0, 2.0, (large_track,)),
        ), "yolo-mediapipe")
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 0, (0.13, 0.13), 0.35, "yolo-mediapipe", 0.9),
            (1, "B"): ShotSpeakerAssignment(1, "B", "matched", 1, (0.425, 0.36), 1.5, "yolo-mediapipe", 0.9),
        }
        tracks = {(0, 0): small_track, (1, 1): large_track}
        windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(1280, 720), shot_cuts=[1.0],
            assignments=assignments, tracks=tracks, require_assignment=True,
        )
        self.assertEqual([w.face_size for w in windows], [0.06, 0.34])
        self.assertEqual([w.manual for w in windows], [False, False])

        # Range filter excludes the small auto face and keeps the larger one.
        filtered = filter_lip_sync_windows(windows, min_face_size=0.10, max_face_size=0.80)
        self.assertEqual([w.speaker for w in filtered], ["B"])

        # Unmeasured face_size (None) is never dropped.
        unmeasured = LipSyncWindow("C", 0.0, 0.5, 0.0, 0.5, 0, 12, 22, 0, 12, None, 0, None, False)
        self.assertEqual(filter_lip_sync_windows([unmeasured], min_face_size=0.2, max_face_size=0.4), [unmeasured])

        # Manual override on shot 0 keeps the small face exempt from size filtering, and reset restores auto.
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=windows,
        )
        self.assertEqual(plan["window_version"], 5)
        legacy_windows = [
            {key: value for key, value in window.items() if key not in {"face_size", "manual"}}
            for window in plan["windows"]
        ]
        (folder / PLAN_FILE).write_text(
            json.dumps({**plan, "window_version": 2, "windows": legacy_windows}), encoding="utf-8",
        )
        upgraded = load_lip_sync_plan(self.dub)
        self.assertEqual(upgraded["window_version"], 5)
        self.assertEqual(upgraded["revision"], plan["revision"])
        self.assertEqual([w["face_size"] for w in upgraded["windows"]], [0.06, 0.34])
        (folder / PLAN_FILE).write_text(
            json.dumps({**plan, "window_version": 3}), encoding="utf-8",
        )
        upgraded_v3 = load_lip_sync_plan(self.dub)
        self.assertEqual(upgraded_v3["window_version"], 5)
        (folder / PLAN_FILE).write_text(
            json.dumps({**plan, "window_version": 4, "windows": []}), encoding="utf-8",
        )
        upgraded_v4 = load_lip_sync_plan(self.dub)
        self.assertEqual(upgraded_v4["window_version"], 5)
        self.assertEqual(len(upgraded_v4["windows"]), 2)
        revise_lip_sync_plan(self.dub, plan, {(0, "A"): 0}, reset=set())
        revised = load_lip_sync_plan(self.dub)
        self.assertTrue(revised["windows"][0]["manual"])
        self.assertFalse(revised["windows"][1]["manual"])
        revised_windows = [LipSyncWindow(**w) for w in revised["windows"]]
        self.assertEqual(
            [w.speaker for w in filter_lip_sync_windows(revised_windows, min_face_size=0.10, max_face_size=0.25)],
            ["A"],
        )
        revise_lip_sync_plan(self.dub, revised, {}, reset={(0, "A")})
        restored = load_lip_sync_plan(self.dub)
        self.assertFalse(restored["windows"][0]["manual"])

        for bad_min, bad_max in ((0.6, 0.4), (-0.1, 0.5), (0.0, 1.1), (True, 1.0), (float("nan"), 1.0)):
            with self.assertRaises(H3Error):
                validate_face_size_range(bad_min, bad_max)

    def test_render_dub_lip_sync_filters_by_face_size_and_keeps_manual_override(self):
        folder = player_folder(self.dub)
        lines = [
            {"speaker": "A", "start": 0.1, "end": 0.6},
            {"speaker": "B", "start": 1.2, "end": 1.8},
        ]
        spoken = {"0": [0.1, 0.6], "1": [1.2, 1.8]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.ones(round(0.5 * RATE), dtype=np.float32),
            "1": np.ones(round(0.6 * RATE), dtype=np.float32),
        })
        small_track = FaceTrack(0, 0, 0.1, 0.6, (TrackObservation(0.35, (0.1, 0.1, 0.05, 0.05)),))
        large_track = FaceTrack(1, 1, 1.2, 1.8, (TrackObservation(1.5, (0.3, 0.2, 0.25, 0.30)),))
        scan = SourceScan("fp", 2.0, 1280, 720, 24.0, (1.0,), (
            Shot(0, 0.0, 1.0, (small_track,)),
            Shot(1, 1.0, 2.0, (large_track,)),
        ), "yolo-mediapipe")
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 0, (0.125, 0.125), 0.35, "yolo-mediapipe", 0.9),
            (1, "B"): ShotSpeakerAssignment(1, "B", "matched", 1, (0.425, 0.35), 1.5, "yolo-mediapipe", 0.9),
        }
        windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(1280, 720), shot_cuts=[1.0],
            assignments=assignments, tracks={(0, 0): small_track, (1, 1): large_track}, require_assignment=True,
        )
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=windows,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rendered_files: dict[str, Path] = {}
            submitted_shots: list[tuple[int, int, int] | None] = []

            def submit(graph, client_id):
                track = by_class(graph, "H3FaceTrackCrop")
                submitted_shots.append((track["X"], track["Y"], track["frame_index"]))
                out = out_dir / f"{client_id}_00001_.mp4"
                out.write_bytes(b"rendered")
                rendered_files[client_id] = out
                return client_id

            def fake_slice(_source, _window, destination, **_kw):
                destination.write_bytes(b"slice")
                return destination

            def fake_assemble(_dub, rendered, destination, **_kw):
                destination.write_bytes(b"assembled")
                return destination

            services = SimpleNamespace(
                models=self.model_services,
                media=SimpleNamespace(
                    stage_file=lambda p, _cat: Path(p).name,
                    resolve_output=lambda h, _: rendered_files[h],
                ),
                execution=SimpleNamespace(
                    submit_prompt=Mock(side_effect=submit),
                    wait_for_history=lambda prompt_id: prompt_id,
                    poll_comfy_progress=lambda *_: [],
                ),
            )
            with patch("h3_app.dubbing.lip_sync._extract_window_slice", side_effect=fake_slice), \
                    patch("h3_app.dubbing.lip_sync.assemble_lip_sync_video", side_effect=fake_assemble):
                # Filter out the 5% auto face, rendering only the 30% face.
                result = list(render_dub_lip_sync(
                    dub=self.dub, services=services, reviewed_plan=plan, use_cache=False, engine="h3",
                    min_face_size=0.10, max_face_size=0.80,
                ))
                self.assertEqual(len(submitted_shots), 1)
                self.assertEqual(submitted_shots[0][:2], (544, 252))
                self.assertEqual(result[-1], self.dub.with_name("finished.lipsync.mp4"))
                report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
                self.assertEqual(report["total_windows"], 1)
                self.assertEqual(report["filtered_windows"], 1)
                self.assertEqual(report["face_size_range"], [0.1, 0.8])

                # Reject when every window is filtered out.
                with self.assertRaisesRegex(H3Error, "face size range"):
                    list(render_dub_lip_sync(
                        dub=self.dub, services=services, reviewed_plan=plan, use_cache=False, engine="h3",
                        min_face_size=0.50, max_face_size=0.90,
                    ))

                # Manual selection on shot 0 (5%) survives even when range excludes both 5% and 30%.
                submitted_shots.clear()
                revise_lip_sync_plan(self.dub, plan, {(0, "A"): 0}, reset=set())
                reviewed = load_lip_sync_plan(self.dub)
                list(render_dub_lip_sync(
                    dub=self.dub, services=services, reviewed_plan=reviewed, use_cache=False, engine="h3",
                    min_face_size=0.10, max_face_size=0.20,
                ))
                self.assertEqual(len(submitted_shots), 1)
                self.assertEqual(submitted_shots[0][:2], (160, 90))
                report2 = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
                self.assertEqual(report2["total_windows"], 1)
                self.assertEqual(report2["filtered_windows"], 1)

    def test_validate_engine_and_cache_key_isolation(self):
        self.assertEqual(validate_lip_sync_engine(None), "tbdub")
        self.assertEqual(validate_lip_sync_engine("h3"), "h3")
        self.assertEqual(validate_lip_sync_engine(" MuseTalk "), "musetalk")
        self.assertEqual(validate_lip_sync_engine("LATENTSYNC"), "latentsync")
        self.assertEqual(validate_lip_sync_engine(" TBDub "), "tbdub")
        with self.assertRaisesRegex(H3Error, "Unsupported lip-sync engine"):
            validate_lip_sync_engine("ltx25")

        win = LipSyncWindow("A", 0.0, 0.5, 0.0, 0.5, 0, 12, 22, 0, 12, (320, 240, 6), 0, 0.25, False)
        audio = np.ones(12000, dtype=np.float32)
        common = dict(crop_size=640, strength=0.7, seed=0, refinement={"_feather": 6})
        k_h3 = window_cache_key(self.dub, win, audio, engine="h3", **common)
        k_mt_0 = window_cache_key(self.dub, win, audio, engine="musetalk", engine_options={"bbox_shift": 0}, **common)
        k_mt_5 = window_cache_key(self.dub, win, audio, engine="musetalk", engine_options={"bbox_shift": 5}, **common)
        k_ls_20 = window_cache_key(
            self.dub, win, audio, engine="latentsync", engine_options={"inference_steps": 20, "guidance_scale": 1.5}, **common
        )
        k_ls_30 = window_cache_key(
            self.dub, win, audio, engine="latentsync", engine_options={"inference_steps": 30, "guidance_scale": 1.5}, **common
        )
        k_tb_student = window_cache_key(
            self.dub, win, audio, engine="tbdub", engine_options={"feather": 6, "tbdub_mode": "student"}, **common
        )
        k_tb_teacher = window_cache_key(
            self.dub, win, audio, engine="tbdub", engine_options={"feather": 6, "tbdub_mode": "teacher"}, **common
        )
        self.assertEqual(len({k_h3, k_mt_0, k_mt_5, k_ls_20, k_ls_30, k_tb_student, k_tb_teacher}), 7)

    def test_tbdub_requirements_and_src_dirs(self):
        from h3_requirements import (
            LIP_SYNC_REQUIREMENTS,
            TBDUB_REF,
            TBDUB_REPO,
            lip_sync_fingerprint,
            lip_sync_install_commands,
            lip_sync_src_dirs,
        )

        self.assertEqual(len(lip_sync_fingerprint()), 64)
        self.assertIn("scikit-image==0.25.2", LIP_SYNC_REQUIREMENTS)
        src_root, musetalk_dir, latentsync_dir, tbdub_dir = lip_sync_src_dirs(Path("/opt/h3/lip-sync-venv"))
        self.assertEqual(tbdub_dir, src_root / "tbdub")
        self.assertEqual(musetalk_dir, src_root / "musetalk")
        self.assertEqual(latentsync_dir, src_root / "latentsync")
        cmds = lip_sync_install_commands(Path("/opt/h3/lip-sync-venv"))
        self.assertTrue(any("git" in cmd and TBDUB_REPO in cmd for cmd in cmds))
        self.assertTrue(any("git" in cmd and TBDUB_REF in cmd for cmd in cmds))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_extract_window_slice_pad_false_keeps_exact_source_frames(self):
        root = self.dub.parent
        src = root / "src.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=24:d=2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
        ], check=True)
        win = LipSyncWindow("A", 0.0, 0.5, 0.0, 0.5, 0, 12, 22, 0, 12)
        unpadded = _extract_window_slice(src, win, root / "unpadded.mp4", pad=False)
        padded = _extract_window_slice(src, win, root / "padded.mp4", pad=True)
        self.assertEqual(probe_video_metadata(unpadded).frame_count, 12)
        self.assertEqual(probe_video_metadata(padded).frame_count, 22)

    def test_render_dub_lip_sync_dispatches_musetalk_and_latentsync_with_cache(self):
        folder = player_folder(self.dub)
        lines = [{"speaker": "A", "start": 0.1, "end": 0.6}]
        spoken = {"0": [0.1, 0.6]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{"0": np.ones(round(0.5 * RATE), dtype=np.float32)})
        track = FaceTrack(0, 0, 0.1, 0.6, (TrackObservation(0.35, (0.2, 0.2, 0.3, 0.3)),))
        scan = SourceScan("fp", 1.5, 640, 480, 24.0, (), (Shot(0, 0.0, 1.5, (track,)),), "yolo-mediapipe")
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 0, (0.35, 0.35), 0.35, "yolo-mediapipe", 0.9),
        }
        windows = plan_lip_sync_windows(
            self.dub, 1.5, video_size=(640, 480), assignments=assignments, tracks={(0, 0): track}, require_assignment=True,
        )
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=windows,
        )
        runtime = SimpleNamespace(output_dir=self.dub.parent, comfy_dir=self.dub.parent, script_dir=self.dub.parent)
        free_gpu = Mock()
        calls: list[tuple[str, dict]] = []
        pad_flags: list[bool] = []
        progress_seen = Event()

        def fake_slice(_source, _window, destination, *, pad=True, **_kw):
            pad_flags.append(pad)
            destination.write_bytes(b"slice")
            return destination

        def fake_worker_run(op, payload, rt, *, free_gpu, hf_token, report):
            calls.append((op, payload))
            self.assertIs(rt, runtime)
            self.assertIsNotNone(free_gpu)
            self.assertEqual(hf_token, "hf-secret")
            if op == "render_musetalk":
                report("Downloading MuseTalk weights")
                self.assertTrue(progress_seen.wait(5), "worker progress was never yielded")
            out = Path(payload["output_path"])
            out.write_bytes(f"{op}-rendered".encode("utf-8"))
            return {"output_path": str(out), "frames": payload["source_frames"]}

        def fake_assemble(_dub, rendered, destination, **_kw):
            destination.write_bytes(b"assembled")
            return destination

        with patch("h3_app.dubbing.lip_sync._extract_window_slice", side_effect=fake_slice), \
                patch("h3_app.dubbing.lip_sync.assemble_lip_sync_video", side_effect=fake_assemble), \
                patch("h3_app.drama3.serving.generate.HEARTBEAT_SECONDS", 0.01), \
                patch("h3_app.dubbing.lip_sync.lip_sync_runtime.run", side_effect=fake_worker_run):
            with self.assertRaisesRegex(H3Error, "runtime is not configured"):
                list(render_dub_lip_sync(dub=self.dub, services=None, reviewed_plan=plan, engine="musetalk"))

            for update in render_dub_lip_sync(
                dub=self.dub, services=None, reviewed_plan=plan, engine="musetalk",
                bbox_shift=4, feather=8, runtime=runtime, free_gpu=free_gpu, hf_token="hf-secret",
            ):
                if isinstance(update, str) and update.startswith("Downloading MuseTalk weights"):
                    progress_seen.set()
            self.assertEqual(pad_flags, [False])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "render_musetalk")
            self.assertEqual(calls[0][1]["bbox_shift"], 4)
            self.assertEqual(calls[0][1]["feather"], 8)
            self.assertEqual(calls[0][1]["source_frames"], windows[0].source_frames)
            self.assertEqual(calls[0][1]["face_target"], list(windows[0].face_target))
            report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
            self.assertEqual(report["engine"], "musetalk")

            # Second MuseTalk run with identical settings reuses cache without invoking worker.
            list(render_dub_lip_sync(
                dub=self.dub, services=None, reviewed_plan=plan, engine="musetalk",
                bbox_shift=4, feather=8, runtime=runtime, free_gpu=free_gpu, hf_token="hf-secret",
            ))
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))["cached_windows"], 1)

            # Switching to LatentSync misses MuseTalk cache and passes diffusion parameters.
            list(render_dub_lip_sync(
                dub=self.dub, services=None, reviewed_plan=plan, engine="latentsync",
                inference_steps=30, guidance_scale=2.0, feather=10, runtime=runtime, free_gpu=free_gpu, hf_token="hf-secret",
            ))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1][0], "render_latentsync")
            self.assertEqual(calls[1][1]["inference_steps"], 30)
            self.assertEqual(calls[1][1]["guidance_scale"], 2.0)
            self.assertEqual(calls[1][1]["feather"], 10)
            self.assertEqual(json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))["engine"], "latentsync")

            # Switching to TBDub misses prior cache and forwards tbdub_mode cleanly.
            list(render_dub_lip_sync(
                dub=self.dub, services=None, reviewed_plan=plan, engine="tbdub",
                tbdub_mode="student", feather=7, runtime=runtime, free_gpu=free_gpu, hf_token="hf-secret",
            ))
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[2][0], "render_tbdub")
            self.assertEqual(calls[2][1]["tbdub_mode"], "student")
            self.assertEqual(calls[2][1]["feather"], 7)
            self.assertEqual(json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))["engine"], "tbdub")

            # Switching TBDub from Student to Teacher misses Student cache.
            list(render_dub_lip_sync(
                dub=self.dub, services=None, reviewed_plan=plan, engine="tbdub",
                tbdub_mode="teacher", feather=7, runtime=runtime, free_gpu=free_gpu, hf_token="hf-secret",
            ))
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[3][0], "render_tbdub")
            self.assertEqual(calls[3][1]["tbdub_mode"], "teacher")

            # No-face error skips gracefully and fails when zero windows render.
            with patch("h3_app.dubbing.lip_sync.lip_sync_runtime.run", side_effect=RuntimeError("No detected face")):
                with self.assertRaisesRegex(H3Error, "No faces were detected"):
                    list(render_dub_lip_sync(
                        dub=self.dub, services=None, reviewed_plan=plan, engine="musetalk",
                        use_cache=False, runtime=runtime, free_gpu=free_gpu,
                    ))

    def test_lip_sync_worker_pure_helpers_and_serve_protocol(self):
        # select_target_face anchors on face_target and tracks across frames even with another face.
        detections = [
            [(10, 10, 110, 110), (400, 100, 500, 200)],
            [(12, 12, 112, 112), (404, 102, 504, 202)],
            [],  # brief occlusion
            [(408, 104, 508, 204), (14, 14, 114, 114)],
        ]
        tracked = lip_sync_worker.select_target_face(detections, (452, 152, 1))
        self.assertEqual(tracked[0], (400, 100, 500, 200))
        self.assertEqual(tracked[1], (404, 102, 504, 202))
        self.assertIsNone(tracked[2])
        self.assertEqual(tracked[3], (408, 104, 508, 204))
        self.assertEqual(lip_sync_worker.select_target_face([[], []], (100, 100, 0)), [None, None])

        # Largest face chosen when face_target is None.
        largest = lip_sync_worker.select_target_face(
            [[(0, 0, 40, 40), (200, 200, 360, 360)], [(0, 0, 42, 42), (204, 204, 364, 364)]], None
        )
        self.assertEqual(largest, [(200, 200, 360, 360), (204, 204, 364, 364)])

        # temporal_opacity_weights ramps at padded boundaries and keeps full-span active frames at 1.0.
        padded_weights = lip_sync_worker.temporal_opacity_weights(12, 3, 9, ramp_frames=3)
        self.assertEqual(padded_weights[:3], [0.0, 0.0, 0.0])
        self.assertEqual(padded_weights[9:], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(padded_weights[3], 1 / 3, places=4)
        self.assertAlmostEqual(padded_weights[4], 2 / 3, places=4)
        self.assertEqual(padded_weights[5:7], [1.0, 1.0])
        self.assertAlmostEqual(padded_weights[7], 2 / 3, places=4)
        self.assertAlmostEqual(padded_weights[8], 1 / 3, places=4)
        self.assertEqual(lip_sync_worker.temporal_opacity_weights(5, 0, -1, ramp_frames=3), [1.0] * 5)

        # resample_frame_indices maps endpoints and preserves monotonicity.
        idx_up = lip_sync_worker.resample_frame_indices(24, 25)
        self.assertEqual((len(idx_up), idx_up[0], idx_up[-1]), (25, 0, 23))
        self.assertEqual(idx_up, sorted(idx_up))
        self.assertEqual(lip_sync_worker.resample_frame_indices(10, 10), list(range(10)))

        # serve() JSON-line loop handles progress, ok replies, and errors.
        requests = [
            json.dumps({"id": 1, "op": "render_musetalk", "progress": True}) + "\n",
            json.dumps({"id": 2, "op": "unload"}) + "\n",
            json.dumps({"id": 3, "op": "bogus"}) + "\n",
        ]
        replies = io.StringIO()

        def render(worker_self, req):
            worker_self.progress("Synthesizing")
            worker_self._models["musetalk_v15"] = object()
            return {"output_path": "out.mp4", "frames": 12}

        with patch.object(lip_sync_worker.Worker, "_render_musetalk", render):
            lip_sync_worker.serve(str(self.dub.parent), requests=requests, replies=replies)
        lines = [json.loads(line) for line in replies.getvalue().splitlines()]
        self.assertEqual(lines[0], {"id": 1, "event": "progress", "status": "Synthesizing"})
        self.assertTrue(lines[1]["ok"])
        self.assertEqual(lines[1]["loaded"], ["musetalk_v15"])
        self.assertTrue(lines[2]["ok"])
        self.assertEqual(lines[2]["loaded"], [])
        self.assertFalse(lines[3]["ok"])
        self.assertIn("ValueError: Unknown lip-sync worker operation", lines[3]["error"])

    def test_chunked_long_turn_uses_per_window_visual_hints_without_tracks(self):
        from h3_app.dubbing.lip_sync_match import Shot, SourceScan, assign_speakers_to_shots

        folder = player_folder(self.dub)
        visual_speakers = [
            {"speaker": "A", "time": 0.5, "visibility": "on_screen", "face_center": [0.25, 0.5]},
            {"speaker": "A", "time": 5.5, "visibility": "on_screen", "face_center": [0.75, 0.4]},
        ]
        lines = [
            {"speaker": "A", "start": 0.0, "end": 7.0},
        ]
        (folder / "alignment.json").write_text(json.dumps({
            "lines": lines,
            "spoken": {"0": [0.0, 7.0]},
            "visual_speakers": visual_speakers,
        }), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{"0": np.ones(1, dtype=np.float32)})
        scan = SourceScan(
            fingerprint="fp", duration=8.0, fps=24.0, width=1000, height=500, cuts=(), backend="none",
            shots=(Shot(index=0, start=0.0, end=8.0, tracks=()),),
        )
        assignments = assign_speakers_to_shots(scan, lines, visual_speakers=visual_speakers)
        windows = plan_lip_sync_windows(
            self.dub, video_duration=8.0, video_size=(1000, 500), assignments=assignments,
            require_assignment=True, max_window_seconds=4.0,
        )
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].face_target[:2], (250, 250))
        self.assertEqual(windows[1].face_target[:2], (750, 200))
        self.assertEqual(windows[1].face_target[2], round(5.5 * 24) - windows[1].first_frame)

    def test_detect_faces_per_frame_fills_mediapipe_gaps_with_insightface(self):
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(3)]

        def mp_det(xmin, ymin, w, h):
            return SimpleNamespace(
                location_data=SimpleNamespace(
                    relative_bounding_box=SimpleNamespace(xmin=xmin, ymin=ymin, width=w, height=h)
                )
            )

        mp_results = [
            SimpleNamespace(detections=[mp_det(0.1, 0.1, 0.2, 0.2)]),
            SimpleNamespace(detections=[]),  # missed by MediaPipe
            SimpleNamespace(detections=[mp_det(0.12, 0.1, 0.2, 0.2)]),
        ]

        class FakeFaceDetection:
            def __init__(self, **_kwargs):
                self._idx = 0

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def process(self, _rgb):
                res = mp_results[self._idx]
                self._idx += 1
                return res

        mediapipe = SimpleNamespace(solutions=SimpleNamespace(face_detection=SimpleNamespace(
            FaceDetection=FakeFaceDetection,
        )))
        cv2 = SimpleNamespace(cvtColor=lambda f, _code: f, COLOR_BGR2RGB=0)
        analyzer = Mock()
        analyzer.get.return_value = [SimpleNamespace(bbox=[50, 50, 80, 80])]

        with patch.dict(sys.modules, {"cv2": cv2, "mediapipe": mediapipe}):
            detections = lip_sync_worker._detect_faces_per_frame(frames, get_analyzer=lambda: analyzer)
        self.assertEqual(detections[0], [(10, 10, 30, 30)])
        self.assertEqual(detections[1], [(50, 50, 80, 80)])
        self.assertEqual(detections[2], [(12, 10, 32, 30)])
        # InsightFace only ran on the single frame MediaPipe missed.
        self.assertEqual(analyzer.get.call_count, 1)

        # When InsightFace fails on the gap, partial MediaPipe detections are still preserved.
        with patch.dict(sys.modules, {"cv2": cv2, "mediapipe": mediapipe}):
            partial = lip_sync_worker._detect_faces_per_frame(
                frames, get_analyzer=Mock(side_effect=RuntimeError("no insightface")),
            )
        self.assertEqual(partial, [[(10, 10, 30, 30)], [], [(12, 10, 32, 30)]])

    def test_plan_windows_covers_silent_original_speech_tails_without_clobbering_other_speakers(self):
        folder = player_folder(self.dub)
        samples = lambda s, e: round(e * RATE) - round(s * RATE)
        (folder / "alignment.json").write_text(json.dumps({
            "lines": [
                {"speaker": "A", "start": 0.2, "end": 2.2},
                {"speaker": "B", "start": 1.6, "end": 2.5},
            ],
            "spoken": {"0": [0.4, 1.2], "1": [1.5, 2.5]},
        }), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.full(samples(0.4, 1.2), 0.25, dtype=np.float32),
            "1": np.full(samples(1.5, 2.5), 0.35, dtype=np.float32),
        })
        windows = plan_lip_sync_windows(self.dub, video_duration=3.0, context_seconds=0.0)
        self.assertEqual([(w.speaker, round(w.active_start, 2), round(w.active_end, 2)) for w in windows], [
            ("A", 0.2, 1.5),
            ("B", 1.5, 2.5),
        ])

    def test_resolve_lip_sync_crop_size_scales_closeups_and_respects_custom_override(self):
        small = LipSyncWindow("A", 0.0, 1.0, 0.0, 1.0, 0, 24, 39, 0, 24, None, 0, 0.30, False)
        medium = LipSyncWindow("A", 0.0, 1.0, 0.0, 1.0, 0, 24, 39, 0, 24, None, 0, 0.40, False)
        closeup = LipSyncWindow("A", 0.0, 1.0, 0.0, 1.0, 0, 24, 39, 0, 24, None, 0, 0.30, False)
        unmeasured = LipSyncWindow("A", 0.0, 1.0, 0.0, 1.0, 0, 24, 39, 0, 24, None, 0, None, False)

        self.assertEqual(resolve_lip_sync_crop_size(small, (1920, 1080)), 640)
        self.assertEqual(resolve_lip_sync_crop_size(medium, (1920, 1080)), 768)
        self.assertEqual(resolve_lip_sync_crop_size(closeup, (3840, 2160)), 960)
        self.assertEqual(resolve_lip_sync_crop_size(unmeasured, (3840, 2160)), 640)
        self.assertEqual(resolve_lip_sync_crop_size(medium, (1920, 1080), base_crop_size=320), 320)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_load_lip_sync_plan_survives_mtime_shifts_and_rescues_legacy_plans(self):
        folder = player_folder(self.dub)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=24:d=1.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.dub),
        ], check=True)
        lines = [{"speaker": "A", "start": 0.1, "end": 0.8, "source": "Hi", "translation": "Salut"}]
        spoken = {"0": [0.1, 0.8]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        track = FaceTrack(0, 0, 0.1, 0.8, (TrackObservation(0.4, (0.2, 0.2, 0.3, 0.4), 0.9),))
        scan = SourceScan("fp", 1.0, 160, 120, 24.0, (), (Shot(0, 0.0, 1.0, (track,)),), "yolo-mediapipe")
        assignments = {(0, "A"): ShotSpeakerAssignment(0, "A", "matched", 0, (0.35, 0.4), 0.4, "yolo-mediapipe", 0.9)}
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=[],
        )
        self.assertIn("video_fingerprint", plan)
        self.assertIn("video_size", plan)
        (folder / PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")

        stat = self.dub.stat()
        os.utime(self.dub, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        self.assertIsNotNone(load_lip_sync_plan(self.dub))

        # Legacy plans without fingerprint/size are rescued when video geometry and alignment turns still match.
        legacy = {k: v for k, v in plan.items() if k not in ("video_fingerprint", "video_size")}
        legacy["video_mtime_ns"] = stat.st_mtime_ns
        (folder / PLAN_FILE).write_text(json.dumps(legacy), encoding="utf-8")
        self.assertIsNotNone(load_lip_sync_plan(self.dub))

        # Changed video dimensions or alignment turns still invalidate legacy plans.
        (folder / PLAN_FILE).write_text(json.dumps({**legacy, "width": 320}), encoding="utf-8")
        self.assertIsNone(load_lip_sync_plan(self.dub))
        (folder / PLAN_FILE).write_text(json.dumps({**legacy, "turns": [{"start": 0.0, "end": 0.2, "speaker": "A", "text": "x"}]}), encoding="utf-8")
        self.assertIsNone(load_lip_sync_plan(self.dub))

        # Re-dubbed output bytes invalidate fingerprinted plans.
        (folder / PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
        self.dub.write_bytes(b"replaced-redub-bytes")
        self.assertIsNone(load_lip_sync_plan(self.dub))
        (folder / PLAN_FILE).write_text(json.dumps(legacy), encoding="utf-8")
        self.assertIsNone(load_lip_sync_plan(self.dub))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_extract_window_slice_guarantees_exact_grid_frames_at_fractional_fps_end(self):
        root = self.dub.parent
        src = root / "v30.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=30000/1001:d=5.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
        ], check=True)
        # Window at the very end where source_frames == render_frames == 22 (pad_frames == 0).
        win = LipSyncWindow("A", 99 / 24, 5.0, 99 / 24, 5.0, 99, 22, 22, 0, 22)
        padded = _extract_window_slice(src, win, root / "end_padded.mp4", pad=True)
        unpadded = _extract_window_slice(src, win, root / "end_unpadded.mp4", pad=False)
        self.assertEqual(probe_video_metadata(padded).frame_count, 22)
        self.assertEqual(probe_video_metadata(unpadded).frame_count, 22)

    def test_render_dub_lip_sync_keeps_original_on_window_failure_and_reports_location(self):
        folder = player_folder(self.dub)
        lines = [
            {"speaker": "A", "start": 0.1, "end": 0.6},
            {"speaker": "B", "start": 1.2, "end": 1.8},
        ]
        spoken = {"0": [0.1, 0.6], "1": [1.2, 1.8]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.ones(round(0.5 * RATE), dtype=np.float32),
            "1": np.ones(round(0.6 * RATE), dtype=np.float32),
        })
        track_a = FaceTrack(0, 0, 0.1, 0.6, (TrackObservation(0.35, (0.1, 0.1, 0.3, 0.3)),))
        track_b = FaceTrack(1, 1, 1.2, 1.8, (TrackObservation(1.5, (0.3, 0.2, 0.3, 0.3)),))
        scan = SourceScan("fp", 2.0, 1280, 720, 24.0, (1.0,), (
            Shot(0, 0.0, 1.0, (track_a,)),
            Shot(1, 1.0, 2.0, (track_b,)),
        ), "yolo-mediapipe")
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 0, (0.25, 0.25), 0.35, "yolo-mediapipe", 0.9),
            (1, "B"): ShotSpeakerAssignment(1, "B", "matched", 1, (0.45, 0.35), 1.5, "yolo-mediapipe", 0.9),
        }
        windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(1280, 720), shot_cuts=[1.0],
            assignments=assignments, tracks={(0, 0): track_a, (1, 1): track_b}, require_assignment=True,
        )
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=windows,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rendered_files: dict[str, Path] = {}
            call_count = 0

            def submit_partial(_graph, client_id):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise RuntimeError("Lip sync requires a matching crop and per-frame mask")
                out = out_dir / f"{client_id}_00001_.mp4"
                out.write_bytes(b"rendered")
                rendered_files[client_id] = out
                return client_id

            def fake_slice(_source, _window, destination, **_kw):
                destination.write_bytes(b"slice")
                return destination

            def fake_assemble(_dub, rendered, destination, **_kw):
                self.assertEqual(len(rendered), 1)
                self.assertEqual(rendered[0][0].speaker, "B")
                destination.write_bytes(b"assembled")
                return destination

            services = SimpleNamespace(
                models=self.model_services,
                media=SimpleNamespace(
                    stage_file=lambda p, _cat: Path(p).name,
                    resolve_output=lambda h, _: rendered_files[h],
                ),
                execution=SimpleNamespace(
                    submit_prompt=Mock(side_effect=submit_partial),
                    wait_for_history=lambda prompt_id: prompt_id,
                    poll_comfy_progress=lambda *_: [],
                ),
            )
            with patch("h3_app.dubbing.lip_sync._extract_window_slice", side_effect=fake_slice), \
                    patch("h3_app.dubbing.lip_sync.assemble_lip_sync_video", side_effect=fake_assemble):
                updates = list(render_dub_lip_sync(
                    dub=self.dub, services=services, reviewed_plan=plan, use_cache=False, engine="h3",
                ))
            self.assertEqual(updates[-1], self.dub.with_name("finished.lipsync.mp4"))
            report = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
            self.assertEqual((report["total_windows"], report["rendered_windows"]), (2, 1))
            self.assertEqual(len(report["failed_windows"]), 1)
            failed = report["failed_windows"][0]
            self.assertEqual((failed["window_index"], failed["shot_index"], failed["speaker"]), (1, 0, "A"))
            self.assertIn("matching crop", failed["error"])

            # When every window fails, the error pinpoints the exact shot, timestamp, speaker, and reason.
            services.execution.submit_prompt = Mock(side_effect=RuntimeError("boom on grid"))
            with patch("h3_app.dubbing.lip_sync._extract_window_slice", side_effect=fake_slice):
                with self.assertRaisesRegex(H3Error, r"Shot 1 .*A.*\+1 more.*boom on grid"):
                    list(render_dub_lip_sync(
                        dub=self.dub, services=services, reviewed_plan=plan, use_cache=False, engine="h3",
                    ))

    def test_shot_takes_selective_render_preview_select_delete_and_incremental_assemble(self):
        from h3_app.dubbing.lip_sync import (
            TAKE_ORIGINAL,
            assemble_lip_sync_from_takes,
            delete_lip_sync_shot_take,
            lip_sync_take_preview_path,
            load_lip_sync_takes,
            render_lip_sync_shots,
            select_lip_sync_shot_take,
        )

        folder = player_folder(self.dub)
        lines = [
            {"speaker": "A", "start": 0.1, "end": 0.6},
            {"speaker": "B", "start": 1.2, "end": 1.8},
        ]
        spoken = {"0": [0.1, 0.6], "1": [1.2, 1.8]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.ones(round(0.5 * RATE), dtype=np.float32),
            "1": np.ones(round(0.6 * RATE), dtype=np.float32),
        })
        track_a = FaceTrack(0, 0, 0.1, 0.6, (TrackObservation(0.35, (0.1, 0.1, 0.3, 0.3)),))
        track_b = FaceTrack(1, 1, 1.2, 1.8, (TrackObservation(1.5, (0.3, 0.2, 0.3, 0.3)),))
        scan = SourceScan("fp", 2.0, 640, 480, 24.0, (1.0,), (
            Shot(0, 0.0, 1.0, (track_a,)),
            Shot(1, 1.0, 2.0, (track_b,)),
        ), "yolo-mediapipe")
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 0, (0.25, 0.25), 0.35, "yolo-mediapipe", 0.9),
            (1, "B"): ShotSpeakerAssignment(1, "B", "matched", 1, (0.45, 0.35), 1.5, "yolo-mediapipe", 0.9),
        }
        windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(640, 480), shot_cuts=[1.0],
            assignments=assignments, tracks={(0, 0): track_a, (1, 1): track_b}, require_assignment=True,
        )
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=windows,
        )
        (folder / PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")

        runtime = SimpleNamespace(output_dir=self.dub.parent, comfy_dir=self.dub.parent, script_dir=self.dub.parent)
        worker_calls: list[dict] = []
        assembled_calls: list[list[tuple[int, str, str]]] = []

        def fake_slice(_source, _window, destination, **_kw):
            destination.write_bytes(b"slice")
            return destination

        def fake_worker_run(_op, payload, _rt, **_kw):
            worker_calls.append(payload)
            out = Path(payload["output_path"])
            out.write_bytes(f"render-{len(worker_calls)}".encode("utf-8"))
            return {"output_path": str(out), "frames": payload["source_frames"]}

        def fake_preview(_dub, _wins, destination, **_kw):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"preview-mp4")
            return destination

        def fake_assemble(_dub, rendered, destination, **_kw):
            assembled_calls.append([(w.shot_index, w.speaker, p.name) for w, p in rendered])
            destination.write_bytes(b"assembled-mp4")
            return destination

        with patch("h3_app.dubbing.lip_sync._extract_window_slice", side_effect=fake_slice), \
                patch("h3_app.dubbing.lip_sync.lip_sync_runtime.run", side_effect=fake_worker_run), \
                patch("h3_app.dubbing.lip_sync.build_shot_preview_clip", side_effect=fake_preview), \
                patch("h3_app.dubbing.lip_sync.assemble_lip_sync_video", side_effect=fake_assemble):
            # 1. Initial full render records t1 for both shots and marks them assembled.
            list(render_dub_lip_sync(
                dub=self.dub, services=None, reviewed_plan=plan, engine="musetalk", runtime=runtime,
            ))
            self.assertEqual(len(worker_calls), 2)
            self.assertEqual(len(assembled_calls), 1)
            reg = load_lip_sync_takes(self.dub)
            self.assertEqual(reg["shots"]["0:A"]["active_take_id"], "t1")
            self.assertEqual(reg["shots"]["1:B"]["active_take_id"], "t1")
            self.assertEqual(reg["assembled"]["shot_takes"], {"0:A": "t1", "1:B": "t1"})

            # 2. Selective render of ONLY Shot 0 creates t2 + preview clip, does NOT touch Shot 1 or assemble.
            shot_updates = render_lip_sync_shots(
                dub=self.dub, shot_keys=["0:A"], services=None, reviewed_plan=plan,
                fresh=True, engine="latentsync", runtime=runtime,
            )
            self.assertEqual(next(shot_updates), {"shot_key": "0:A", "state": "rendering"})
            self.assertEqual(next(update for update in shot_updates if isinstance(update, dict)),
                             {"shot_key": "0:A", "state": "rendered"})
            self.assertEqual(load_lip_sync_takes(self.dub)["shots"]["0:A"]["active_take_id"], "t2")
            summary = next(shot_updates)
            self.assertEqual(len(worker_calls), 3)
            self.assertEqual(len(assembled_calls), 1)
            self.assertEqual(len(summary["rendered_shots"]), 1)
            self.assertEqual(summary["rendered_shots"][0]["take"]["id"], "t2")
            preview = lip_sync_take_preview_path(self.dub, "0:A", "t2")
            self.assertIsNotNone(preview)
            self.assertTrue(preview.is_file())

            reg2 = load_lip_sync_takes(self.dub)
            self.assertEqual([t["id"] for t in reg2["shots"]["0:A"]["takes"]], ["t1", "t2"])
            self.assertEqual(reg2["shots"]["0:A"]["active_take_id"], "t2")
            self.assertEqual(reg2["shots"]["1:B"]["active_take_id"], "t1")

            # 3. Switching active take to original / t1 / t2 and deleting t1 works cleanly.
            select_lip_sync_shot_take(self.dub, "0:A", TAKE_ORIGINAL)
            self.assertEqual(load_lip_sync_takes(self.dub)["shots"]["0:A"]["active_take_id"], TAKE_ORIGINAL)
            select_lip_sync_shot_take(self.dub, "0:A", "t2")
            delete_lip_sync_shot_take(self.dub, "0:A", "t1")
            self.assertEqual([t["id"] for t in load_lip_sync_takes(self.dub)["shots"]["0:A"]["takes"]], ["t2"])

            # 4. Incremental assembly splices Shot 0 (t2) + reused Shot 1 (t1) with ZERO extra worker calls.
            asm_updates = list(assemble_lip_sync_from_takes(dub=self.dub))
            self.assertEqual(len(worker_calls), 3)
            self.assertEqual(len(assembled_calls), 2)
            self.assertEqual(asm_updates[-1], self.dub.with_name("finished.lipsync.mp4"))
            self.assertEqual(
                load_lip_sync_takes(self.dub)["assembled"]["shot_takes"],
                {"0:A": "t2", "1:B": "t1"},
            )

    def test_manual_face_selection_keeps_window_when_track_observations_are_outside_short_chunk(self):
        from h3_app.dubbing.lip_sync import render_lip_sync_shots

        folder = player_folder(self.dub)
        # Shot 0 (0.0-2.0): Speaker A speaks early (0.0-1.6), Speaker B speaks briefly at the end (1.7-2.0).
        # Face track #1 only has observations during 0.2-0.8 (earlier in the same shot, >0.5s away from B's chunk).
        lines = [
            {"speaker": "A", "start": 0.0, "end": 1.6},
            {"speaker": "B", "start": 1.7, "end": 2.0},
        ]
        spoken = {"0": [0.0, 1.6], "1": [1.7, 2.0]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        np.savez_compressed(folder / "alignment.npz", **{
            "0": np.ones(round(1.6 * RATE), dtype=np.float32),
            "1": np.ones(round(0.3 * RATE), dtype=np.float32),
        })
        track = FaceTrack(1, 0, 0.2, 0.8, (
            TrackObservation(0.2, (0.2, 0.2, 0.2, 0.15)),
            TrackObservation(0.8, (0.3, 0.2, 0.2, 0.15)),
        ))
        tracks = {(0, 1): track}

        # Auto match >0.5s away from track observations conservatively skips Speaker B's window.
        auto_assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 1, (0.4, 0.275), 0.8, "yolo-mediapipe", 0.9),
            (0, "B"): ShotSpeakerAssignment(0, "B", "matched", 1, (0.4, 0.275), 1.85, "yolo-mediapipe", 0.9),
        }
        auto_windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(640, 480), assignments=auto_assignments,
            tracks=tracks, require_assignment=True, context_seconds=0.0,
        )
        self.assertEqual([w.speaker for w in auto_windows], ["A"])

        # Manual override for Speaker B MUST still produce a render window using the nearest observation in the shot.
        manual_assignments = {
            **auto_assignments,
            (0, "B"): ShotSpeakerAssignment(0, "B", "manual", 1, (0.4, 0.275), 1.85, "manual", 1.0),
        }
        manual_windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(640, 480), assignments=manual_assignments,
            tracks=tracks, require_assignment=True, context_seconds=0.0,
        )
        self.assertEqual([w.speaker for w in manual_windows], ["A", "B"])
        self.assertTrue(manual_windows[1].manual)
        self.assertEqual(manual_windows[1].face_size, 0.15)
        self.assertEqual(manual_windows[1].face_target[:2], (round(0.4 * 640), round(0.275 * 480)))

        # Auto match with a brief sampling gap (<= 0.5s, e.g. 5-fps stride miss) also keeps the window.
        near_track = FaceTrack(1, 0, 0.2, 1.5, (
            TrackObservation(0.2, (0.2, 0.2, 0.2, 0.15)),
            TrackObservation(1.5, (0.3, 0.2, 0.2, 0.15)),
        ))
        near_windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(640, 480), assignments=auto_assignments,
            tracks={(0, 1): near_track}, require_assignment=True, context_seconds=0.0,
        )
        self.assertEqual([w.speaker for w in near_windows], ["A", "B"])

        # When a manually-assigned shot genuinely has zero non-overlapping dubbed speaking frames,
        # render_lip_sync_shots reports that clearly instead of saying "Assign a visible face first."
        overlap_spoken = {"0": [0.0, 2.0], "1": [1.7, 2.0]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": overlap_spoken}), encoding="utf-8")
        scan = SourceScan("fp", 2.0, 640, 480, 24.0, (), (Shot(0, 0.0, 2.0, (track,)),), "yolo-mediapipe")
        overlap_windows = plan_lip_sync_windows(
            self.dub, 2.0, video_size=(640, 480), assignments=manual_assignments,
            tracks=tracks, require_assignment=True, context_seconds=0.0,
        )
        plan = build_lip_sync_plan_payload(
            dub=self.dub, scan=scan, lines=lines, spoken=overlap_spoken,
            assignments=manual_assignments, windows=overlap_windows,
        )
        with self.assertRaisesRegex(H3Error, "no non-overlapping dubbed speaking frames"):
            list(render_lip_sync_shots(
                dub=self.dub, shot_keys=["0:B"], services=None, reviewed_plan=plan, engine="musetalk",
            ))
