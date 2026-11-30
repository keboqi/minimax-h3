"""ReCaVSR, Kandinsky 6.0 Video SR, and Kandinsky ImageSR 2.0 integration contracts."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from h3_app import kandinsky_imagesr_worker as imagesr_worker
from h3_app.catalog import (
    DEFAULT_INPUT_IMAGE_UPSCALE_MODEL,
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_OPTIONS,
    KANDINSKY_IMAGESR_PRUNED_OPTIONS,
    KANDINSKY_VSR_OPTIONS,
    KANDINSKY_VSR_SCALES,
    POSTPROCESS_OPTIONS,
    RECAVSR_OPTIONS,
    UI_DEFAULTS,
)
from h3_app.errors import H3Error
from h3_app.generation.finish_video import finish_video
from h3_app.kandinsky_imagesr import check_kandinsky_imagesr_size
from h3_app.workflows.kandinsky_vsr import (
    build_kandinsky_vsr_graph,
    check_kandinsky_vsr_size,
    kandinsky_vsr_model_keys,
    required_kandinsky_vsr_nodes,
)
from h3_app.workflows.recavsr import (
    build_recavsr_graph,
    check_recavsr_size,
    recavsr_model_keys,
    required_recavsr_nodes,
)
from h3_app.workflows.upscale import build_upscale_graph, required_upscale_nodes
from h3_models import KANDINSKY_VSR_MODEL_KEYS, MODEL_SPECS, RECAVSR_MODEL_KEYS
from h3_ui.media.page import IMAGE_METHODS, method_fields
from h3_ui.media_controller import MediaController, MediaServices


def node(graph: dict, class_type: str):
    matches = [(node_id, spec["inputs"]) for node_id, spec in graph.items() if spec["class_type"] == class_type]
    assert len(matches) == 1, f"Expected one {class_type} node, found {len(matches)}"
    return matches[0]


def make_services(**overrides) -> MediaServices:
    base = dict(
        _runtime_config=lambda: SimpleNamespace(output_dir=Path("."), attention_backend="sdpa"),
        catalog_inventory=Mock(return_value=([], "0")),
        load_model_config=Mock(side_effect=AssertionError("Standalone SR needs no H3 configuration")),
        ensure_ltx25_upscale_models=Mock(),
        ensure_seedvr2_upscale_models=Mock(),
        ensure_cq_image_enhance_models=Mock(),
        ensure_model_keys=Mock(return_value=False),
        ensure_h3_regenerate_models=Mock(),
        build_seedvr2_image_upscale_graph=Mock(),
        build_cq_image_enhance_graph=Mock(),
        build_upscale_graph=build_upscale_graph,
        object_info=Mock(return_value={}),
        submit_prompt=Mock(return_value="prompt-1"),
        poll_comfy_progress=Mock(return_value=iter(())),
        stream_comfy_progress=Mock(return_value=iter(())),
        wait_for_history=Mock(return_value={}),
        resolve_output=Mock(return_value=Path("upscaled.mp4")),
        resolve_seedvr2_input_upscale_outputs=Mock(),
        unload_comfy_models=Mock(),
        stage_file=Mock(return_value="staged.mp4"),
        input_image_upscale_dimensions=Mock(),
        upscale_target_dimensions=Mock(side_effect=AssertionError("Fixed-scale SR must not resize to a preset")),
        postprocess_video=Mock(),
        probe_video_metadata=Mock(return_value=SimpleNamespace(width=640, height=360, fps=24.0, duration=4.0)),
        write_snapshot=Mock(),
        run_kandinsky_imagesr=Mock(),
    )
    base.update(overrides)
    return MediaServices(**base)


class ReCaVSRTests(unittest.TestCase):
    def test_h3_default_finishing_uses_recavsr_at_four_times_the_source_size(self):
        services = make_services()
        finishing = SimpleNamespace(
            face_refine=False, postprocess=UI_DEFAULTS["postprocess"], upscale_resolution="unused",
            upscale_force_offload=False, seedvr2_model="unused", ltx25_model="unused",
        )
        run = finish_video(
            SimpleNamespace(finishing=finishing, media=SimpleNamespace(prompt="Scene")),
            SimpleNamespace(models=None, actual_seed=11, resolved_width=640, resolved_height=360),
            SimpleNamespace(media=services, models=services, workflows=services, execution=services),
            Path("source.mp4"), "client", 0.0, Mock(), Mock(),
        )
        updates = list(run)
        services.ensure_model_keys.assert_called_once_with(RECAVSR_MODEL_KEYS)
        services.ensure_ltx25_upscale_models.assert_not_called()
        graph = services.submit_prompt.call_args.args[0]
        self.assertEqual(node(graph, "ReCaVSRUpscale")[1]["scale"], 4.0)
        self.assertTrue(any("2560×1440" in update.status for update in updates))

    def test_large_h3_resolutions_adjust_recavsr_4x_to_2x_and_reject_oversized_before_sampling(self):
        from h3_app.catalog import RECAVSR_2X, RECAVSR_4X
        from h3_app.generation.preparation import prepare_h3
        from h3_app.generation.requests import H3MediaInputs, H3Request
        from h3_app.settings import FinishingSettings, GenerationRequest, OutputSettings, resolve_settings
        from tests.workflow_cases import MODELS

        adjusted = resolve_settings(GenerationRequest(
            output=OutputSettings(width=2560, height=1440),
            finishing=FinishingSettings(postprocess=RECAVSR_4X),
        ))
        self.assertEqual(adjusted.effective.finishing.postprocess, RECAVSR_2X)
        self.assertEqual(adjusted.issues, ())
        self.assertTrue(any(item.field == "postprocess" and item.effective == RECAVSR_2X for item in adjusted.adjustments))

        oversized = resolve_settings(GenerationRequest(
            output=OutputSettings(width=4160, height=2304),
            finishing=FinishingSettings(postprocess=RECAVSR_2X),
        ))
        self.assertTrue(any("8192-pixel limit" in issue for issue in oversized.issues))

        values = {
            **{key: None for key in H3MediaInputs.__dataclass_fields__},
            **UI_DEFAULTS,
            "prompt": "Scene",
            "width": 2560,
            "height": 1440,
            "postprocess": RECAVSR_4X,
            "sol_step_off": 0.0,
            "sol_sink_tokens": 0,
            "batch_count": 1,
            "auto_megapixels": "1 MP",
            "image_edit_size": "Match first image size",
            "upscale_resolution": "1920 × 1920",
            "ltx25_model": "unused",
        }
        raw = GenerationRequest.from_values(values)
        forced_unadjusted = SimpleNamespace(effective=raw, adjustments=(), inactive=frozenset(), issues=())
        model_services = SimpleNamespace(
            load_model_config=Mock(return_value=MODELS),
            h3_text_encoder_settings=Mock(return_value=("text_encoder", MODELS.text_encoder, False)),
            ensure_h3_text_encoder=Mock(return_value=(MODELS.text_encoder, False)),
            ensure_int8_video_vae=Mock(),
            ensure_lightvae=Mock(),
            ensure_profile_model=Mock(),
        )
        prep_services = SimpleNamespace(
            policy=SimpleNamespace(resolve_request_settings=lambda _v: forced_unadjusted),
            models=model_services,
        )
        with self.assertRaisesRegex(H3Error, "8192-pixel limit"):
            list(prepare_h3(
                H3Request.from_values(values),
                prep_services,
                SimpleNamespace(memory_profile="dynamic"),
                values,
                0.0,
                Mock(),
            ))
        model_services.ensure_profile_model.assert_not_called()

    def test_video_graph_uses_int8_convrot_and_flashdecoder(self):
        for option, scale in RECAVSR_OPTIONS.items():
            with self.subTest(option=option):
                self.assertIn(option, POSTPROCESS_OPTIONS)
                graph, steps = build_upscale_graph(
                    option=option,
                    source_video="clip.mp4",
                    seed=7,
                    models=None,
                    fps=24.0,
                    output_stamp="1",
                    output_nonce="a",
                )
                self.assertEqual(steps, 1)
                self.assertEqual({n["class_type"] for n in graph.values()}, required_recavsr_nodes())
                self.assertEqual(required_upscale_nodes(option, None), required_recavsr_nodes())
                loaded_id, _ = node(graph, "LoadVideo")
                loader_id, loader_inputs = node(graph, "ReCaVSRLoader")
                upscale_id, upscale_inputs = node(graph, "ReCaVSRUpscale")
                _, save_inputs = node(graph, "SaveVideo")
                self.assertEqual(loader_inputs["transformer"], MODEL_SPECS["recavsr_dit"].local_name)
                self.assertEqual(upscale_inputs["model"], [loader_id, 0])
                self.assertEqual(upscale_inputs["video"], [loaded_id, 0])
                self.assertEqual(upscale_inputs["scale"], float(scale))
                self.assertEqual(upscale_inputs["decoder"], "flashdecoder")
                self.assertEqual(upscale_inputs["kernels"], "fast")
                self.assertEqual(save_inputs["video"], [upscale_id, 0])

    def test_size_limit_refuses_outputs_over_8192(self):
        check_recavsr_size("ReCaVSR 4x", 2048, 1080)
        check_recavsr_size("ReCaVSR 2x", 4096, 2160)
        with self.assertRaises(H3Error):
            check_recavsr_size("ReCaVSR 4x", 3840, 2160)

    def test_media_video_routing_downloads_recavsr_keys(self):
        for option, scale in RECAVSR_OPTIONS.items():
            with self.subTest(option=option):
                services = make_services(
                    object_info=Mock(return_value=dict.fromkeys(required_recavsr_nodes())),
                )
                controller = MediaController(services)
                controller.managed_video_path = Mock(return_value=Path("clip.mp4"))
                controller.gallery_media_progress_result = Mock(side_effect=lambda msg: ("progress", msg))
                controller.gallery_media_processed_result = Mock(return_value=("done",))

                list(controller._postprocess_selected_video(
                    "clip.mp4", option, 42, "unused", "unused", "", False, "unused preset", None,
                ))
                services.ensure_model_keys.assert_called_once_with(RECAVSR_MODEL_KEYS)
                self.assertEqual(recavsr_model_keys(option), RECAVSR_MODEL_KEYS)
                snapshot = services.write_snapshot.call_args.args[1]["settings"]
                self.assertEqual(snapshot["target_resolution"], f"{640 * scale}×{360 * scale}")


class KandinskyVSRTests(unittest.TestCase):
    def test_video_graph_wires_diffusers_bundle_and_scale(self):
        for option, scale_str in KANDINSKY_VSR_OPTIONS.items():
            with self.subTest(option=option):
                self.assertIn(option, POSTPROCESS_OPTIONS)
                graph, steps = build_upscale_graph(
                    option=option,
                    source_video="clip.mp4",
                    seed=11,
                    models=None,
                    fps=24.0,
                    output_stamp="1",
                    output_nonce="b",
                )
                self.assertEqual(steps, 2)
                self.assertEqual({n["class_type"] for n in graph.values()}, required_kandinsky_vsr_nodes())
                self.assertEqual(required_upscale_nodes(option, None), required_kandinsky_vsr_nodes())
                _, unet_inputs = node(graph, "UNETLoader")
                _, vae_inputs = node(graph, "Kandinsky6SRVAELoader")
                _, lu_inputs = node(graph, "Kandinsky6LatentUpscalerLoader")
                _, upscale_inputs = node(graph, "Kandinsky6VSRUpscale")
                self.assertEqual(unet_inputs["unet_name"], MODEL_SPECS["kandinsky_vsr_dit"].local_name)
                self.assertEqual(vae_inputs["kvae_checkpoint"], MODEL_SPECS["kandinsky_vsr_vae"].local_name)
                self.assertEqual(
                    lu_inputs["latent_upscaler_checkpoint"],
                    MODEL_SPECS["kandinsky_vsr_latent_upscaler"].local_name,
                )
                self.assertEqual(lu_inputs["target_scale"], "4x" if scale_str == "4x" else "2x")
                self.assertEqual(upscale_inputs["scale"], scale_str)
                self.assertEqual(upscale_inputs["steps"], 2)

    def test_size_limit_refuses_outputs_over_8192(self):
        check_kandinsky_vsr_size("Kandinsky VSR 4x", 2048, 1080)
        check_kandinsky_vsr_size("Kandinsky VSR 2.25x", 1920, 1080)
        with self.assertRaises(H3Error):
            check_kandinsky_vsr_size("Kandinsky VSR 4x", 3840, 2160)

    def test_media_video_routing_downloads_bundle_keys(self):
        for option, scale in KANDINSKY_VSR_SCALES.items():
            with self.subTest(option=option):
                services = make_services(
                    object_info=Mock(return_value=dict.fromkeys(required_kandinsky_vsr_nodes())),
                )
                controller = MediaController(services)
                controller.managed_video_path = Mock(return_value=Path("clip.mp4"))
                controller.gallery_media_progress_result = Mock(side_effect=lambda msg: ("progress", msg))
                controller.gallery_media_processed_result = Mock(return_value=("done",))

                list(controller._postprocess_selected_video(
                    "clip.mp4", option, 42, "unused", "unused", "", False, "unused preset", None,
                ))
                services.ensure_model_keys.assert_called_once_with(KANDINSKY_VSR_MODEL_KEYS)
                self.assertEqual(kandinsky_vsr_model_keys(option), KANDINSKY_VSR_MODEL_KEYS)
                snapshot = services.write_snapshot.call_args.args[1]["settings"]
                self.assertEqual(snapshot["target_resolution"], f"{round(640 * scale)}×{round(360 * scale)}")


class KandinskyImageSRTests(unittest.TestCase):
    def test_pruned_download_reuses_the_original_vae_and_keeps_checkpoints_separate(self):
        def fake_snapshot(repo_id, *, revision, allow_patterns, local_dir):
            for name in allow_patterns:
                path = Path(local_dir) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

        hub = SimpleNamespace(snapshot_download=Mock(side_effect=fake_snapshot))
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", huggingface_hub=hub):
            root = Path(directory)
            imagesr_worker.download(directory)
            self.assertTrue(imagesr_worker.weights_ready(root))
            self.assertFalse(imagesr_worker.weights_ready(root, pruned=False))
            vae, pruned = hub.snapshot_download.call_args_list
            self.assertEqual(vae.args[0], imagesr_worker.KANDINSKY_IMAGESR_ID)
            self.assertEqual(vae.kwargs["allow_patterns"], list(imagesr_worker.VAE_FILES))
            self.assertEqual(pruned.args[0], imagesr_worker.PRUNED_ID)
            self.assertEqual(pruned.kwargs["revision"], imagesr_worker.PRUNED_REVISION)
            self.assertIn(imagesr_worker.PRUNED_TRANSFORMER, pruned.kwargs["allow_patterns"])
            self.assertNotEqual(vae.kwargs["local_dir"], pruned.kwargs["local_dir"])

            imagesr_worker.download(directory, pruned=False)
            self.assertTrue(imagesr_worker.weights_ready(root, pruned=False))
            imagesr_worker.download(directory)
            self.assertEqual(hub.snapshot_download.call_count, 3)

    def test_h3_input_upscale_replaces_selected_slots_with_fixed_scale_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            Image.new("RGB", (32, 24)).save(source)

            def upscale(*, input_path, output_path, upscale_factor, **kwargs):
                with Image.open(input_path) as image:
                    image.resize((image.width * upscale_factor, image.height * upscale_factor)).save(output_path)

            services = make_services(
                _runtime_config=lambda: SimpleNamespace(output_dir=root),
                run_kandinsky_imagesr=Mock(side_effect=upscale),
            )
            updates = MediaController(services).upscale_selected_input_images(
                ["First frame", "Picture 1"], DEFAULT_INPUT_IMAGE_UPSCALE_MODEL, -1, True, 80, 80,
                str(source), None, str(source), *([None] * 8), progress=Mock(),
            )
            self.assertEqual(updates[-2], [updates[0]["value"], updates[2]["value"]])
            self.assertEqual(updates[1], {"__type__": "update"})
            for output in updates[-2]:
                with Image.open(output) as image:
                    self.assertEqual(image.size, (128, 96))
            self.assertEqual(
                [call.kwargs["force_offload"] for call in services.run_kandinsky_imagesr.call_args_list],
                [True, False],
            )
            self.assertTrue(all(call.kwargs["pruned"] for call in services.run_kandinsky_imagesr.call_args_list))
            services.input_image_upscale_dimensions.assert_not_called()

    def test_image_methods_and_fields(self):
        for option in KANDINSKY_IMAGESR_OPTIONS:
            with self.subTest(option=option):
                self.assertIn(option, IMAGE_METHODS)
                fields = method_fields(option)
                self.assertTrue(fields["creativity"])
                self.assertFalse(fields["resolution"])
                self.assertFalse(fields["prompt"])
                self.assertFalse(fields["seedvr2"])
                self.assertFalse(fields["ltx_model"])
                self.assertTrue(fields["seed"])

    def test_size_limit_refuses_outputs_over_8192(self):
        check_kandinsky_imagesr_size("Kandinsky ImageSR 1x", 4096, 4096)
        check_kandinsky_imagesr_size("Kandinsky ImageSR 4x", 2048, 2048)
        with self.assertRaises(H3Error):
            check_kandinsky_imagesr_size("Kandinsky ImageSR 4x", 3000, 2000)

    def test_media_image_routing_calls_isolated_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "still.png"
            Image.new("RGB", (64, 48), (12, 34, 56)).save(source)

            for option, factor in KANDINSKY_IMAGESR_OPTIONS.items():
                with self.subTest(option=option):
                    def fake_run(*, input_path, output_path, upscale_factor, creativity, force_offload, pruned):
                        self.assertEqual(input_path, source)
                        self.assertEqual(upscale_factor, factor)
                        self.assertEqual(creativity, 6)
                        self.assertFalse(force_offload)
                        self.assertEqual(pruned, option in KANDINSKY_IMAGESR_PRUNED_OPTIONS)
                        Image.new("RGB", (64 * factor, 48 * factor)).save(output_path)
                        return {"output": str(output_path), "width": 64 * factor, "height": 48 * factor}

                    services = make_services(
                        _runtime_config=lambda: SimpleNamespace(output_dir=root, attention_backend="sdpa"),
                        run_kandinsky_imagesr=Mock(side_effect=fake_run),
                    )
                    controller = MediaController(services)
                    controller.managed_gallery_image_path = Mock(return_value=source)
                    controller.gallery_media_progress_result = Mock(side_effect=lambda msg: ("progress", msg))
                    controller.gallery_media_processed_result = Mock(return_value=("done",))

                    list(controller.postprocess_selected_gallery_media(
                        "Image", str(source), option, -1, "unused", "unused", "6", False, "unused preset", None,
                    ))
                    services.run_kandinsky_imagesr.assert_called_once()
                    snapshot = services.write_snapshot.call_args.args[1]["settings"]
                    self.assertEqual(snapshot["creativity"], 6)
                    self.assertEqual(snapshot["target_resolution"], f"{64 * factor}×{48 * factor}")


if __name__ == "__main__":
    unittest.main()
