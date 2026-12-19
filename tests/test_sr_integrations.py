"""ReCaVSR, Kandinsky 6.0 Video SR, and Kandinsky ImageSR 2.0 integration contracts."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

from h3_app.catalog import (
    DEFAULT_INPUT_IMAGE_UPSCALE_MODEL,
    KANDINSKY_IMAGESR_4X,
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_FLASH_4X,
    KANDINSKY_IMAGESR_OPTIONS,
    KANDINSKY_VSR_OPTIONS,
    KANDINSKY_VSR_SCALES,
    POSTPROCESS_OPTIONS,
    RECAVSR_BF16_OPTIONS,
    RECAVSR_OPTIONS,
    UI_DEFAULTS,
)
from h3_app.errors import H3Error
from h3_app.generation.finish_video import finish_video
from h3_app.workflows.kandinsky_imagesr import (
    build_kandinsky_imagesr_graph,
    check_kandinsky_imagesr_size,
    kandinsky_imagesr_model_keys,
    required_kandinsky_imagesr_nodes,
)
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
from h3_models import (
    DEFAULT_KANDINSKY_IMAGESR_MODEL,
    KANDINSKY_IMAGESR_FLASH_DIT_KEYS,
    KANDINSKY_IMAGESR_MODEL_CHOICES,
    KANDINSKY_IMAGESR_MODEL_KEYS,
    KANDINSKY_VSR_MODEL_KEYS,
    MODEL_SPECS,
    RECAVSR_BF16_MODEL_KEYS,
    RECAVSR_MODEL_KEYS,
)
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
    )
    base.update(overrides)
    return MediaServices(**base)


class ReCaVSRTests(unittest.TestCase):
    def test_h3_default_postprocess_is_none(self):
        self.assertEqual(UI_DEFAULTS["postprocess"], "None")

    def test_h3_recavsr_finishing_uses_four_times_the_source_size(self):
        import h3_ui.application as app
        from h3_app.catalog import RECAVSR_4X

        services = make_services(build_upscale_graph=app.build_upscale_graph)
        finishing = SimpleNamespace(
            face_refine=False, postprocess=RECAVSR_4X, upscale_resolution="unused",
            upscale_force_offload=False, seedvr2_model="unused", ltx25_model="unused",
        )
        run = finish_video(
            SimpleNamespace(finishing=finishing, media=SimpleNamespace(prompt="Scene")),
            SimpleNamespace(models=None, actual_seed=11, resolved_width=640, resolved_height=360),
            SimpleNamespace(media=services, models=services, workflows=services, execution=services),
            Path("source.mp4"), "client-nonce", 0.0, Mock(), Mock(),
        )
        updates = list(run)
        services.ensure_model_keys.assert_called_once_with(RECAVSR_MODEL_KEYS)
        services.ensure_ltx25_upscale_models.assert_not_called()
        graph = services.submit_prompt.call_args.args[0]
        self.assertEqual(node(graph, "ReCaVSRUpscale")[1]["scale"], 4.0)
        self.assertIn("client-nonce", node(graph, "SaveVideo")[1]["filename_prefix"])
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
                expected_dit = "recavsr_dit_bf16" if option in RECAVSR_BF16_OPTIONS else "recavsr_dit"
                self.assertEqual(loader_inputs["transformer"], MODEL_SPECS[expected_dit].local_name)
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
                expected_keys = RECAVSR_BF16_MODEL_KEYS if option in RECAVSR_BF16_OPTIONS else RECAVSR_MODEL_KEYS
                services.ensure_model_keys.assert_called_once_with(expected_keys)
                self.assertEqual(recavsr_model_keys(option), expected_keys)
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
    def test_native_graph_wires_comfyui_kandinsky_imagesr_nodes(self):
        graph = build_kandinsky_imagesr_graph(
            option=KANDINSKY_IMAGESR_4X,
            source_images=[("gallery", "staged.png")],
            creativity=6,
            output_token="tok123",
        )
        self.assertEqual(
            {spec["class_type"] for spec in graph.values()},
            required_kandinsky_imagesr_nodes(),
        )
        _, unet_in = node(graph, "UNETLoader")
        self.assertEqual(
            unet_in["unet_name"],
            MODEL_SPECS[KANDINSKY_IMAGESR_MODEL_CHOICES[DEFAULT_KANDINSKY_IMAGESR_MODEL]].local_name,
        )
        _, vae_in = node(graph, "VAELoader")
        self.assertEqual(vae_in["vae_name"], MODEL_SPECS["kandinsky_imagesr_vae"].local_name)
        _, sched_in = node(graph, "KandinskyImageSRScheduler")
        self.assertEqual(sched_in["scale"], 4.0)
        self.assertEqual(sched_in["creativity"], 6.0)
        _, sampler_in = node(graph, "KSamplerSelect")
        self.assertEqual(sampler_in["sampler_name"], "euler")
        _, scale_in = node(graph, "ImageScaleBy")
        self.assertEqual(scale_in["upscale_method"], "bicubic")
        self.assertEqual(scale_in["scale_by"], 4.0)
        _, color_in = node(graph, "ColorTransfer")
        self.assertEqual(color_in["method"], "wavelet")
        self.assertEqual(color_in["source_stats"], "per_frame")
        self.assertEqual(color_in["strength"], 1.0)
        _, save_in = node(graph, "SaveImage")
        self.assertEqual(save_in["filename_prefix"], "h3/input_upscale/tok123_gallery")

    def test_h3_input_upscale_replaces_selected_slots_with_native_comfy_graph(self):
        self.assertEqual(DEFAULT_INPUT_IMAGE_UPSCALE_MODEL, KANDINSKY_IMAGESR_4X)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            Image.new("RGB", (32, 24)).save(source)

            def resolve_outputs(history, queued_at, output_token, slot_keys):
                out = {}
                for slot_key in slot_keys:
                    path = root / f"{output_token}_{slot_key}_00001_.png"
                    Image.new("RGB", (128, 96)).save(path)
                    out[slot_key] = path
                return out

            services = make_services(
                _runtime_config=lambda: SimpleNamespace(output_dir=root),
                object_info=Mock(return_value={name: {} for name in required_kandinsky_imagesr_nodes()}),
                stage_file=Mock(side_effect=lambda p, *_a, **_kw: Path(p).name),
                resolve_seedvr2_input_upscale_outputs=Mock(side_effect=resolve_outputs),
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
            services.ensure_model_keys.assert_called_once_with(KANDINSKY_IMAGESR_MODEL_KEYS)
            services.unload_comfy_models.assert_called_once()
            services.submit_prompt.assert_called_once()
            submitted_graph = services.submit_prompt.call_args.args[0]
            save_nodes = [spec for spec in submitted_graph.values() if spec["class_type"] == "SaveImage"]
            self.assertEqual(len(save_nodes), 2)
            services.input_image_upscale_dimensions.assert_not_called()

    def test_image_methods_and_fields(self):
        for option in KANDINSKY_IMAGESR_OPTIONS:
            with self.subTest(option=option):
                self.assertIn(option, IMAGE_METHODS)
                fields = method_fields(option)
                self.assertTrue(fields["kandinsky_model"])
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

    def test_media_image_routing_runs_native_comfy_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "still.png"
            Image.new("RGB", (64, 48), (12, 34, 56)).save(source)

            for option, factor in KANDINSKY_IMAGESR_OPTIONS.items():
                with self.subTest(option=option):
                    out_path = root / f"out_{factor}x.png"
                    Image.new("RGB", (64 * factor, 48 * factor)).save(out_path)
                    services = make_services(
                        _runtime_config=lambda: SimpleNamespace(output_dir=root, attention_backend="sdpa"),
                        object_info=Mock(return_value={name: {} for name in required_kandinsky_imagesr_nodes()}),
                        stage_file=Mock(return_value="staged.png"),
                        resolve_seedvr2_input_upscale_outputs=Mock(return_value={"gallery": out_path}),
                    )
                    controller = MediaController(services)
                    controller.managed_gallery_image_path = Mock(return_value=source)
                    controller.gallery_media_progress_result = Mock(side_effect=lambda msg: ("progress", msg))
                    controller.gallery_media_processed_result = Mock(return_value=("done",))

                    list(controller.postprocess_selected_gallery_media(
                        "Image", str(source), option, -1, "unused", "unused", "6", False, "unused preset", None,
                    ))
                    services.ensure_model_keys.assert_called_once_with(KANDINSKY_IMAGESR_MODEL_KEYS)
                    self.assertEqual(kandinsky_imagesr_model_keys(option), KANDINSKY_IMAGESR_MODEL_KEYS)
                    services.submit_prompt.assert_called_once()
                    submitted_graph = services.submit_prompt.call_args.args[0]
                    _, sched_in = node(submitted_graph, "KandinskyImageSRScheduler")
                    self.assertEqual(sched_in["scale"], float(factor))
                    self.assertEqual(sched_in["creativity"], 6.0)
                    snapshot = services.write_snapshot.call_args.args[1]["settings"]
                    self.assertEqual(snapshot["creativity"], 6)
                    self.assertEqual(snapshot["target_resolution"], f"{64 * factor}×{48 * factor}")

    def test_all_six_kandinsky_imagesr_variants_and_flash_input_upscale(self):
        import json

        for label, dit_key in KANDINSKY_IMAGESR_MODEL_CHOICES.items():
            with self.subTest(model=label):
                expected_keys = (dit_key, "kandinsky_imagesr_vae")
                self.assertEqual(kandinsky_imagesr_model_keys(KANDINSKY_IMAGESR_4X, label), expected_keys)
                graph = build_kandinsky_imagesr_graph(
                    option=KANDINSKY_IMAGESR_4X,
                    source_images=[("gallery", "staged.png")],
                    creativity=5,
                    model_choice=label,
                    output_token="tokv",
                )
                self.assertEqual(
                    {spec["class_type"] for spec in graph.values()},
                    required_kandinsky_imagesr_nodes(label),
                )
                _, unet_in = node(graph, "UNETLoader")
                self.assertEqual(unet_in["unet_name"], MODEL_SPECS[dit_key].local_name)
                if dit_key in KANDINSKY_IMAGESR_FLASH_DIT_KEYS:
                    self.assertIn("VAEEncodeTiled", {s["class_type"] for s in graph.values()})
                    self.assertIn("VAEDecodeTiled", {s["class_type"] for s in graph.values()})
                    self.assertNotIn("SplitImageToTileList", {s["class_type"] for s in graph.values()})
                else:
                    self.assertIn("SplitImageToTileList", {s["class_type"] for s in graph.values()})
                    self.assertIn("ImageMergeTileList", {s["class_type"] for s in graph.values()})

        # Media Enhance JSON payload selects Flash 2B INT8 ConvRot + creativity.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "still.png"
            out_path = root / "out_flash.png"
            Image.new("RGB", (64, 48)).save(source)
            Image.new("RGB", (256, 192)).save(out_path)
            flash_label = "Flash 2B INT8 ConvRot"
            services = make_services(
                _runtime_config=lambda: SimpleNamespace(output_dir=root, attention_backend="sdpa"),
                object_info=Mock(return_value={name: {} for name in required_kandinsky_imagesr_nodes(flash_label)}),
                stage_file=Mock(return_value="staged.png"),
                resolve_seedvr2_input_upscale_outputs=Mock(return_value={"gallery": out_path}),
            )
            controller = MediaController(services)
            controller.managed_gallery_image_path = Mock(return_value=source)
            controller.gallery_media_progress_result = Mock(side_effect=lambda msg: ("progress", msg))
            controller.gallery_media_processed_result = Mock(return_value=("done",))
            payload = json.dumps({"creativity": 3, "model": flash_label})
            list(controller.postprocess_selected_gallery_media(
                "Image", str(source), KANDINSKY_IMAGESR_4X, -1, "unused", "unused", payload, False, "unused", None,
            ))
            services.ensure_model_keys.assert_called_once_with(
                ("kandinsky_imagesr_flash_int8", "kandinsky_imagesr_vae")
            )
            snapshot = services.write_snapshot.call_args.args[1]["settings"]
            self.assertEqual(snapshot["creativity"], 3)
            self.assertEqual(snapshot["model"], f"Kandinsky ImageSR 2.0 ({flash_label})")

        # H3 input upscale Flash 4x shortcut uses Flash 2B INT8 ConvRot.
        flash_graph = build_kandinsky_imagesr_graph(
            option=KANDINSKY_IMAGESR_FLASH_4X,
            source_images=[("first", "in.png")],
        )
        _, unet_in = node(flash_graph, "UNETLoader")
        self.assertEqual(unet_in["unet_name"], MODEL_SPECS["kandinsky_imagesr_flash_int8"].local_name)
        self.assertIn("VAEEncodeTiled", {s["class_type"] for s in flash_graph.values()})

    def test_kandinsky_imagesr_flash_comfy_patch_and_neighborhood_sdpa(self):
        import torch
        from h3_node_patches import (
            _KANDINSKY_FLASH_DETECTION_OLD,
            _KANDINSKY_FLASH_MODEL_REPLACEMENTS,
            _patch_comfy_kandinsky_imagesr_flash_sources,
        )

        det_orig = _KANDINSKY_FLASH_DETECTION_OLD
        mod_orig = "\n\n".join(old for old, _ in _KANDINSKY_FLASH_MODEL_REPLACEMENTS)
        det_new, mod_new, changed = _patch_comfy_kandinsky_imagesr_flash_sources(det_orig, mod_orig)
        self.assertTrue(changed)
        self.assertIn('dit_config["flash_layout"]', det_new)
        self.assertIn("def _flash_neighborhood_sdpa(", mod_new)
        self.assertIn("self.bridge_bias = nn.Parameter(", mod_new)
        self.assertIn("if self.flash_layout is not None and i == 35:", mod_new)

        # Idempotent second pass.
        det_again, mod_again, changed_again = _patch_comfy_kandinsky_imagesr_flash_sources(det_new, mod_new)
        self.assertFalse(changed_again)
        self.assertEqual(det_again, det_new)
        self.assertEqual(mod_again, mod_new)

        # Fail closed on unexpected upstream source.
        with self.assertRaises(RuntimeError):
            _patch_comfy_kandinsky_imagesr_flash_sources("unexpected", "unexpected")

        # Smoke-test extracted _flash_neighborhood_sdpa for both <31 and >=31 grids.
        start = mod_new.index("def _flash_neighborhood_sdpa(")
        end = mod_new.index("def _flash_neighborhood_attention(")
        ns = {"torch": torch}
        exec(mod_new[start:end], ns)
        sdpa = ns["_flash_neighborhood_sdpa"]
        for h, w, win in ((18, 20, 17), (35, 33, 31)):
            q = torch.randn(1, h, w, 2, 16)
            k = torch.randn(1, h, w, 2, 16)
            v = torch.randn(1, h, w, 2, 16)
            out = sdpa(q, k, v, win)
            self.assertEqual(out.shape, q.shape)
            self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
