from __future__ import annotations

import h3_app.prompt_writers.h3
import h3_ui.h3.layout
import h3_ui.h3.view
import html
import json
import httpx as _httpx
import h3_app.model_service as _model_service
import h3_app.catalog as _catalog
import asyncio
from copy import deepcopy
import inspect
import os
from pathlib import Path
import re
import unittest
from unittest import mock

from h3_ui import application as gradio_app
from h3_ui.settings_controller import MEDIA_NAMES, SETTING_NAMES
from h3_ui.presentation import (
    backend_status_html,
    generation_readiness,
    mode_presentation,
    result_format_presentation,
)
from h3_ui.styles import H3_SETUP_CSS, H3_WORKSPACE_CSS
from h3_app.contracts import GENERATION_FIELDS


class UiContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.event_loops = []
        event_loop_policy = asyncio.get_event_loop_policy()
        new_event_loop = event_loop_policy.new_event_loop

        def tracked_event_loop():
            loop = new_event_loop()
            cls.event_loops.append(loop)
            return loop

        with (
            mock.patch.object(
                gradio_app, "backend_status", return_value="Connected UI test"
            ),
            mock.patch.object(
                event_loop_policy,
                "new_event_loop",
                side_effect=tracked_event_loop,
            ),
        ):
            cls.demo = gradio_app.build_ui()
        cls.config = cls.demo.get_config_file()
        cls.components = {
            component["id"]: component for component in cls.config["components"]
        }
        cls.restore = next(
            fn
            for fn in cls.demo.fns.values()
            if getattr(fn.fn, "__name__", "") == "restore" and len(fn.inputs) > 70
        )
        closure = dict(
            zip(
                cls.restore.fn.__code__.co_freevars,
                (cell.cell_contents for cell in cls.restore.fn.__closure__),
            )
        )
        cls.controller = closure["controller"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.demo.close()
        for loop in cls.event_loops:
            if not loop.is_closed() and not loop.is_running():
                loop.close()

    @classmethod
    def find_layout_node(cls, component_id: int):
        def visit(node):
            if node.get("id") == component_id:
                return node
            for child in node.get("children", []):
                result = visit(child)
                if result is not None:
                    return result
            return None

        return visit(cls.config["layout"])

    def qwen_controls(self):
        """Label lookup scoped to the Qwen endpoint; other engines reuse labels such as Steps."""
        qwen_inputs = set(next(
            d for d in self.config["dependencies"] if d.get("api_name") == "generate_qwen_image21"
        )["inputs"])
        qwen_helpers = {
            cid
            for d in self.config["dependencies"]
            if d.get("outputs") and set(d["outputs"]) <= qwen_inputs
            for cid in d.get("inputs", ())
        }
        controls = {}
        for c in self.config["components"]:
            controls.setdefault(c.get("props", {}).get("label"), c)
        controls.update({
            c.get("props", {}).get("label"): c
            for c in self.config["components"] if c["id"] in (qwen_inputs | qwen_helpers)
        })
        return controls

    def test_qwen_preset_is_wired_to_generation_controls(self):
        controls = self.qwen_controls()
        preset = controls["Qwen preset"]
        self.assertEqual(preset["props"]["value"], "Fast")
        self.assertEqual(
            [choice[0] for choice in preset["props"]["choices"]],
            ["Fast", "Normal", "Quality"],
        )
        event = next(
            d
            for d in self.config["dependencies"]
            if d["inputs"] == [preset["id"]]
            and d["outputs"]
            == [
                controls["Diffusion model"]["id"],
                controls["Turbo mode"]["id"],
                controls["Steps"]["id"],
                controls["Diffusion accelerator"]["id"],
            ]
        )
        self.assertIs(event["queue"], False)

        from h3_models import QWEN_IMAGE21_LIGHTNING, QWEN_IMAGE21_OFFICIAL_TURBO
        from h3_ui.persistence import restore_preferences

        turbo = controls["Turbo mode"]
        self.assertIn(QWEN_IMAGE21_OFFICIAL_TURBO,
                      [choice[1] for choice in turbo["props"]["choices"]])
        self.assertEqual(turbo["props"]["value"], QWEN_IMAGE21_OFFICIAL_TURBO)
        self.assertEqual(controls["Diffusion model"]["props"]["value"],
                         "INT8 ConvRot (lower VRAM)")
        for label, expected in (("Steps", 8), ("CFG", 1.0), ("Sampler", "euler"),
                                ("Diffusion accelerator", "Off")):
            self.assertEqual(controls[label]["props"]["value"], expected)
        self.assertEqual(self.demo.fns[event["id"]].fn("Fast"),
                         ("INT8 ConvRot (lower VRAM)", QWEN_IMAGE21_OFFICIAL_TURBO, 8, "Off"))
        restored, _ = restore_preferences(
            {"values": {"qwen_image21.turbo_variant": QWEN_IMAGE21_OFFICIAL_TURBO}},
            {"qwen_image21.turbo_variant": self.demo.blocks[turbo["id"]]},
        )
        self.assertEqual(restored["qwen_image21.turbo_variant"], QWEN_IMAGE21_OFFICIAL_TURBO)
        turbo_event = next(
            dependency for dependency in self.config["dependencies"]
            if dependency["inputs"] == [turbo["id"], preset["id"]]
        )
        callback = self.demo.fns[turbo_event["id"]].fn
        self.assertEqual(callback(QWEN_IMAGE21_OFFICIAL_TURBO, "Quality"),
                         (8, 1.0, "euler", "Off"))
        self.assertIn(QWEN_IMAGE21_LIGHTNING,
                      [choice[1] for choice in turbo["props"]["choices"]])
        self.assertEqual(callback(QWEN_IMAGE21_LIGHTNING, "Quality"), (4, 1., "euler", "Off"))
        restored, _ = restore_preferences(
            {"values": {"qwen_image21.turbo_variant": QWEN_IMAGE21_LIGHTNING}},
            {"qwen_image21.turbo_variant": self.demo.blocks[turbo["id"]]},
        )
        self.assertEqual(restored["qwen_image21.turbo_variant"], QWEN_IMAGE21_LIGHTNING)

    def test_common_image_mode_owns_qwen_edit_cache_controls(self):
        layout = next(fn for fn in self.demo.fns.values()
                      if getattr(fn.fn, "__module__", "") == "h3_ui.image_bindings"
                      and getattr(fn.fn, "__name__", "") == "layout")
        self.assertEqual([component.label for component in layout.outputs[-2:]],
                         ["Edit KV cache device", "Edit KV cache precision"])
        self.assertTrue(all(update["interactive"] for update in layout.fn("qwen", "Image edit")[-2:]))
        self.assertFalse(any(update["interactive"] for update in layout.fn("qwen", "Text to image")[-2:]))
        self.assertEqual(len(layout.fn("ltx", "Text to image")), len(layout.outputs))
        moss = layout.fn("moss_image", "Image edit")
        self.assertFalse(moss[0]["visible"])  # References
        self.assertEqual(moss[1]["label"], "Image prompt")
        edit_actions = next(fn.fn for fn in self.demo.fns.values()
                            if getattr(fn.fn, "__module__", "") == "h3_ui.image_bindings"
                            and getattr(fn.fn, "__name__", "") == "edit_actions")
        self.assertTrue(all(not update["visible"] for update in edit_actions("moss_image")))
        self.assertTrue(all(update["visible"] for update in edit_actions("qwen")))

    def test_media_enhancement_captures_only_supported_settings(self):
        method = next(c for c in self.config["components"] if c.get("props", {}).get("label") == "Method")
        choices = [c[1] for c in method["props"]["choices"]]
        self.assertFalse(any("DLSS" in choice for choice in choices))
        admission = next(d for d in self.config["dependencies"]
                         if method["id"] in d["inputs"]
                         and any(self.components[i].get("props", {}).get("label") == "Target resolution" for i in d["inputs"])
                         and any(self.components[i].get("props", {}).get("label") == "Seed (-1 random)" for i in d["inputs"]))
        from h3_app.refinement import H3_REFINEMENT_INPUTS
        self.assertIn(_catalog.H3_REFINEMENT, choices)
        for rank in _catalog.H3_REGENERATE_MODELS:
            self.assertNotIn(rank, choices)
        self.assertEqual(len(admission["inputs"]), 10 + len(H3_REFINEMENT_INPUTS))
        labels = [self.components[i].get("props", {}).get("label") for i in admission["inputs"]]
        self.assertIn("High-resolution refinement method", labels)
        self.assertIn("High-resolution refinement LoRA", labels)
        self.assertIn("Latent upscaler model", labels)
        self.assertIn("Text encoder", labels)
        from h3_app.refinement import H3_REFINEMENT_FIELDS
        # Source media/timing and Media's target resolution do not leak back to H3's controls.
        self.assertNotIn("width", H3_REFINEMENT_FIELDS)
        self.assertNotIn("height", H3_REFINEMENT_FIELDS)
        for name in ("use_sol_vae", "video_encoder", "lightvae_decoder", "attention_mode",
                     "stage_model_offload", "semantic_bridge", "encoder_small_input", "upscale_force_offload"):
            self.assertIn(name, H3_REFINEMENT_FIELDS)
        encoder_index = 9 + H3_REFINEMENT_INPUTS.index("text_encoder")
        self.assertEqual(self.components[admission["inputs"][encoder_index]]["props"]["label"], "Text encoder")

    def test_all_generator_image_inputs_have_library_selection(self):
        image_inputs = [
            c for c in self.config["components"]
            if (c["type"] == "image" and c["props"].get("interactive") is not False)
            or (c["type"] == "file" and c["props"].get("file_types") == ["image"])
        ]
        self.assertEqual(len(image_inputs), 27)
        pickers = [
            c for c in self.config["components"]
            if c["type"] == "gallery" and c["props"].get("label") == "Library images"
        ]
        self.assertEqual(len(pickers), len(image_inputs))
        for component in image_inputs:
            with self.subTest(label=component["props"].get("label")):
                self.assertTrue(any(
                    d["outputs"] == [component["id"]]
                    and any(
                        target[0] in {p["id"] for p in pickers} and target[1] == "select"
                        for target in d["targets"]
                    )
                    and d["api_visibility"] == "private"
                    for d in self.config["dependencies"]
                ))

    def test_media_set_as_offers_all_image_destinations(self):
        dropdown = next(
            c for c in self.config["components"]
            if c["type"] == "dropdown" and c["props"].get("label") == "Set as"
        )
        choices = [choice[0] for choice in dropdown["props"]["choices"]]
        self.assertEqual(len(choices), 9)
        for slot in range(1, 5):
            self.assertIn(f"Remake · Picture {slot}", choices)
        # The Image page's inputs are on its page, which has its own Media library picker.
        self.assertFalse(any(choice.startswith("Image ·") for choice in choices))
        self.assertFalse(any(choice.startswith("MOSS-Image") for choice in choices))
        # MiniMax H3's inputs are on its page, which has its own Media library picker.
        self.assertFalse(any(choice.startswith("H3 ·") for choice in choices))
        self.assertIn("LTX · End keyframe", choices)
        # Song's pictures are on its page; Media hands them over there.
        self.assertNotIn("Music · Reference images", choices)
        self.assertIn("Song · Visual inspiration", choices)
        self.assertFalse(dropdown["props"]["interactive"])

    def test_workspace_preserves_published_api_parameters_and_returns(self):
        import json

        fixture = json.loads(
            (Path(__file__).parent / "fixtures/published_api.json").read_text(
                encoding="utf-8"
            )
        )
        actual = self.demo.get_api_info()["named_endpoints"]
        for name, expected in fixture["endpoints"].items():
            with self.subTest(endpoint=name):
                for key, rows in expected.items():
                    rows = [
                        {**row, "type": fixture["types"][row["type"]]} for row in rows
                    ]
                    fields = tuple(rows[0]) if rows else ()
                    self.assertEqual(
                        rows,
                        [
                            {field: item.get(field) for field in fields}
                            for item in actual[name][key]
                        ],
                    )

    def test_pika_ui_keeps_upscale_and_uses_fixed_sampling(self):
        from h3_app.catalog import PIKA_FLEX, LIGHTX2V_4STEP_TURBO

        controller = self.controller
        values = {name: deepcopy(getattr(controller.components[name], "value", None)) for name in controller.names}
        values.update(turbo_variant=PIKA_FLEX, generation_mode="Turbo", latent_upscale=True)
        media = [deepcopy(getattr(controller.components[name], "value", None)) for name in MEDIA_NAMES]
        result = controller._update(None, *(values[name] for name in controller.names), *media, action="turbo_variant")
        self.assertFalse(result[controller.names.index("steps")]["interactive"])
        self.assertEqual(result[controller.names.index("steps")]["value"], 6)
        self.assertFalse(result[controller.names.index("scheduler")]["interactive"])
        memory = result[len(controller.names)]
        self.assertTrue(memory["values"]["latent_upscale"])
        values.update(turbo_variant=LIGHTX2V_4STEP_TURBO, steps=6)
        result = controller._update(memory, *(values[name] for name in controller.names), *media, action="turbo_variant")
        self.assertTrue(result[controller.names.index("steps")]["interactive"])
        self.assertTrue(result[controller.names.index("scheduler")]["interactive"])

    def test_media_selection_skips_library_scans_and_rejects_unmanaged_or_missing_files(
        self,
    ):
        from dataclasses import replace
        from tempfile import TemporaryDirectory
        from h3_app.config import RuntimeConfig
        from h3_app.jobs import JOBS
        from h3_app.workspace_store import WorkspaceStore
        import gradio as gr

        synchronize = next(
            event.fn
            for event in self.demo.fns.values()
            if event.fn
            and event.fn.__name__ == "synchronize"
            and event.fn.__module__ == "h3_ui.library_tools"
        )
        compare = next(
            event.fn
            for event in self.demo.fns.values()
            if event.fn and event.fn.__name__ == "compare_assets"
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                RuntimeConfig.from_environment(root, {}),
                outputs_dir=root / "media",
                output_root=root / "comfy",
            )
            config.outputs_dir.mkdir()
            image = config.outputs_dir / "image.png"
            outside = root / "outside.png"
            image.write_bytes(b"fixture")
            outside.write_bytes(b"fixture")
            store = WorkspaceStore(root / "state")
            identity = store.index_asset(image, "Image")
            outside_id = store.index_asset(outside, "Image")
            with (
                mock.patch.object(JOBS, "store", store),
                mock.patch.object(gradio_app, "_runtime_config", return_value=config),
                mock.patch.object(gradio_app.MEDIA, "gallery_image_paths",
                    side_effect=AssertionError("rescan"),
                ),
                mock.patch.object(gradio_app.MEDIA, "gallery_video_paths",
                    side_effect=AssertionError("rescan"),
                ),
            ):
                result = synchronize(
                    "Image", [str(image)], str(image), {"a": None, "b": None}
                )
                self.assertEqual(result[2]["asset_id"], identity)
                self.assertIn("h3-lineage", result[3])
                self.assertTrue(result[5]["interactive"])
                with self.assertRaises(gr.Error):
                    compare({"a": identity, "b": outside_id})
                video = config.outputs_dir / "video.mp4"
                video.write_bytes(b"fixture")
                video_id = store.index_asset(video, "Video")
                with self.assertRaises(gr.Error):
                    compare({"a": identity, "b": video_id})
                with self.assertRaises(gr.Error):
                    compare({"a": identity, "b": None})
                image.unlink()
                result = synchronize(
                    "Image", [str(image)], str(image), {"a": identity, "b": None}
                )
                self.assertIsNone(result[2])
                self.assertFalse(result[5]["interactive"])
                self.assertEqual(result[7], {"a": None, "b": None})
                with self.assertRaises(gr.Error):
                    compare({"a": identity, "b": identity})

    def test_fl2va_voice_inputs_live_under_frames_and_have_separate_api_fields(self):
        controls = {
            c.get("props", {}).get("label"): c for c in self.config["components"]
        }
        first_id = controls["First frame (auto resolution)"]["id"]
        voice_ids = [
            controls[f"FL2VA voice {i} · <Audio {i}>"]["id"] for i in range(1, 4)
        ]
        ref_ids = [controls[f"Audio {i}"]["id"] for i in range(1, 4)]

        def descendants(node):
            return {node["id"]} | set().union(
                *(descendants(c) for c in node.get("children", []))
            )

        groups = [
            self.find_layout_node(c["id"])
            for c in self.config["components"]
            if c["type"] == "group"
        ]
        frame_group = min(
            (descendants(g) for g in groups if g and first_id in descendants(g)),
            key=len,
        )
        self.assertTrue(set(voice_ids) <= frame_group)
        self.assertFalse(set(ref_ids) & frame_group)
        advanced = next(
            d
            for d in self.config["dependencies"]
            if d.get("api_name") == "generate_video_advanced"
        )
        voice_start = 1 + GENERATION_FIELDS.index("fl2va_audio_1")
        self.assertEqual(advanced["inputs"][voice_start:voice_start + 3], voice_ids)
        self.assertTrue(set(ref_ids) <= set(advanced["inputs"]))
        parameters = self.demo.get_api_info()["named_endpoints"][
            "/generate_video_advanced"
        ]["parameters"]
        for parameter in parameters:
            if parameter["parameter_name"] not in {"fl2va_audio_1", "fl2va_audio_2", "fl2va_audio_3"}:
                continue
            self.assertTrue(parameter["parameter_has_default"])
            self.assertIsNone(parameter["parameter_default"])

    def test_encoder_attention_toggle_is_default_off_and_bound_to_api(self):
        toggle = next(
            c
            for c in self.config["components"]
            if c.get("props", {}).get("label") == "Qwen small input attention"
        )
        self.assertFalse(toggle["props"]["value"])
        advanced = next(
            d
            for d in self.config["dependencies"]
            if d.get("api_name") == "generate_video_advanced"
        )
        index = 1 + GENERATION_FIELDS.index("encoder_small_input")
        self.assertEqual(advanced["inputs"][index], toggle["id"])
        parameter = next(p for p in self.demo.get_api_info()["named_endpoints"][
            "/generate_video_advanced"
        ]["parameters"] if p["parameter_name"] == "encoder_small_input")
        self.assertTrue(parameter["parameter_has_default"])
        self.assertFalse(parameter["parameter_default"])

    def test_lynnreal_vae_remains_optional_in_advanced_api(self):
        toggle = next(
            c
            for c in self.config["components"]
            if c.get("props", {}).get("label") == "LynnReal Light INT8 video VAE"
        )
        self.assertFalse(toggle["props"]["value"])
        advanced = next(
            d
            for d in self.config["dependencies"]
            if d.get("api_name") == "generate_video_advanced"
        )
        index = 1 + GENERATION_FIELDS.index("use_lynnreal_vae")
        self.assertEqual(advanced["inputs"][index], toggle["id"])
        parameter = next(p for p in self.demo.get_api_info()["named_endpoints"][
            "/generate_video_advanced"
        ]["parameters"] if p["parameter_name"] == "use_lynnreal_vae")
        self.assertTrue(parameter["parameter_has_default"])
        self.assertFalse(parameter["parameter_default"])

    def test_only_supported_model_and_turbo_options_are_selectable(self):
        from h3_app.catalog import (
            BUILTIN_TURBO,
            DMAD_4STEP_LORA,
            LIGHTX2V_FUSION_TURBO_SETTINGS,
            PDMD_4STEP_LORA,
            PIKA_FLEX,
        )

        controls = {
            c.get("props", {}).get("label"): c for c in self.config["components"]
        }
        choices = [c[0] for c in controls["Turbo implementation"]["props"]["choices"]]
        self.assertNotIn("PDMD / 2-step", choices)
        self.assertNotIn("TaoMate-H3 / 3-step", choices)
        self.assertIn(PDMD_4STEP_LORA, choices)
        self.assertIn(DMAD_4STEP_LORA, choices)
        self.assertIn(PIKA_FLEX, choices)
        self.assertIn(BUILTIN_TURBO, choices)
        for variant in LIGHTX2V_FUSION_TURBO_SETTINGS:
            self.assertIn(variant, choices)
        profiles = [c[0] for c in controls["Base model"]["props"]["choices"]]
        self.assertNotIn("FastH3 8-Step V2", profiles)
        self.assertIn("10Eros v1.0", profiles)
        refinements = [
            c[0]
            for c in controls["High-resolution refinement LoRA"]["props"]["choices"]
        ]
        self.assertNotIn("PDMD / 2-step", refinements)
        self.assertNotIn("TaoMate-H3 / 3-step", refinements)
        self.assertNotIn(BUILTIN_TURBO, refinements)
        self.assertIn(DMAD_4STEP_LORA, refinements)
        self.assertIn(PIKA_FLEX, refinements)
        for variant in LIGHTX2V_FUSION_TURBO_SETTINGS:
            self.assertIn(variant, refinements)
        from h3_app.contracts import GENERATION_FIELDS

        advanced = next(
            d
            for d in self.config["dependencies"]
            if d.get("api_name") == "generate_video_advanced"
        )
        steps = self.components[
            advanced["inputs"][GENERATION_FIELDS.index("steps") + 1]
        ]
        self.assertEqual(steps["props"]["minimum"], 4)

    def test_refinement_lora_defaults_to_same_and_is_appended_to_api(self):
        from h3_app.catalog import REFINEMENT_LORA_CHOICES, SAME_REFINEMENT_LORA

        control = next(
            c
            for c in self.config["components"]
            if c.get("props", {}).get("label") == "High-resolution refinement LoRA"
        )
        self.assertEqual(control["props"]["value"], SAME_REFINEMENT_LORA)
        self.assertEqual(
            [c[0] for c in control["props"]["choices"]], list(REFINEMENT_LORA_CHOICES)
        )
        advanced = next(
            d
            for d in self.config["dependencies"]
            if d.get("api_name") == "generate_video_advanced"
        )
        index = 1 + GENERATION_FIELDS.index("latent_upscale_refine_lora")
        self.assertEqual(advanced["inputs"][index], control["id"])
        parameter = next(p for p in self.demo.get_api_info()["named_endpoints"][
            "/generate_video_advanced"
        ]["parameters"] if p["parameter_name"] == "latent_upscale_refine_lora")
        self.assertTrue(parameter["parameter_has_default"])
        self.assertEqual(parameter["parameter_default"], SAME_REFINEMENT_LORA)

    def test_gallery_restoration_controls(self) -> None:
        method = next(
            c
            for c in self.config["components"]
            if c.get("props", {}).get("label") == "Method"
        )
        choices = [choice[0] for choice in method["props"]["choices"]]
        change = next(
            d
            for d in self.config["dependencies"]
            if any(t[0] == method["id"] and t[1] == "change" for t in d["targets"])
        )
        def callback(option):
            return self.demo.fns[change["id"]].fn(option)
        for option in _catalog.RELAYVSR_OPTIONS:
            self.assertIn(option, choices)
            self.assertEqual(
                [u["visible"] for u in callback(option)],
                [True, False, False, False, False],
            )
        for option in (
            _catalog.LTX25_DECOMPRESSION,
            _catalog.LTX25_DEBLUR,
            _catalog.LTX25_CQ_ENHANCER,
            _catalog.LTX25_CQ_VIDEO_RANK128,
        ):
            self.assertIn(option, choices)
            updates = callback(option)
            self.assertEqual(
                [u["visible"] for u in updates],
                [
                    True,
                    False,
                    option not in _catalog.LTX25_CQ_VIDEO_ENHANCERS,
                    False,
                    True,
                ],
            )
            if option not in _catalog.LTX25_CQ_VIDEO_ENHANCERS:
                self.assertIn("Preserves source resolution", updates[2]["info"])
        self.assertEqual(
            [u["visible"] for u in callback(_catalog.LTX25_UPSCALE)],
            [True, False, True, True, True],
        )
        self.assertIn(_catalog.LTX25_TILED_UPSCALE, choices)
        tiled_updates = callback(_catalog.LTX25_TILED_UPSCALE)
        self.assertEqual(
            [u["visible"] for u in tiled_updates],
            [True, False, True, True, True],
        )
        self.assertIn("texture", tiled_updates[2]["info"])
        for option in _catalog.H3_REGENERATE_MODELS:
            self.assertNotIn(option, choices)
        self.assertEqual(
            [u["visible"] for u in callback(_catalog.H3_REFINEMENT)],
            [False, False, False, True, False],
        )
        self.assertFalse([
            c for c in self.config["components"]
            if "split source" in c.get("props", {}).get("label", "").lower()
        ])
        self.assertEqual(
            [u["visible"] for u in callback(_catalog.SEEDVR2_UPSCALE)],
            [True, True, False, True, False],
        )
        self.assertNotIn(_catalog.LTX25_CQ_IMAGE_ENHANCER, choices)
        self.assertEqual(
            [u["visible"] for u in callback(_catalog.LTX25_CQ_IMAGE_ENHANCER)],
            [True, False, False, True, False],
        )
        self.assertIn(_catalog.LTX25_SDR_TO_HDR, choices)
        self.assertEqual(
            [u["visible"] for u in callback(_catalog.LTX25_SDR_TO_HDR)],
            [True, False, False, False, True],
        )

    def test_gallery_defaults_to_video_and_can_switch_to_images(self) -> None:
        controls = {
            component.get("props", {}).get("label"): component
            for component in self.config["components"]
        }
        mode = controls["Media type"]
        self.assertEqual(mode["props"]["value"], "Video")
        self.assertEqual(controls["Method"]["props"]["value"], _catalog.RECAVSR_4X)
        self.assertEqual(
            [choice[1] for choice in mode["props"]["choices"]],
            ["Video", "Image", "Audio"],
        )
        self.assertTrue(controls["Selected video"]["props"]["visible"])
        self.assertFalse(controls["Selected image"]["props"]["visible"])
        self.assertFalse(controls["Selected audio"]["props"]["visible"])
        for label in ("Selected video", "Selected image", "Selected audio"):
            self.assertFalse(controls[label]["props"]["interactive"])

        dependency = next(
            item
            for item in self.config["dependencies"]
            if (mode["id"], "change") in item.get("targets", [])
            and controls["Selected image"]["id"] in item.get("outputs", [])
        )
        filters = {"query": "", "favorite": False}
        mode_event = gradio_app.gr.EventData(self.demo.blocks[mode["id"]], {})
        updates = self.demo.fns[dependency["id"]].fn("Image", filters, 48, None, mode_event)
        self.assertFalse(updates[0]["visible"])
        self.assertTrue(updates[1]["visible"])
        self.assertFalse(updates[2]["visible"])
        self.assertTrue(updates[5]["visible"])
        self.assertEqual(updates[7]["value"], _catalog.KANDINSKY_IMAGESR_4X)
        self.assertEqual(updates[7]["choices"], [
            _catalog.SEEDVR2_UPSCALE,
            *_catalog.RELAYVSR_OPTIONS,
            *_catalog.KANDINSKY_IMAGESR_OPTIONS,
            _catalog.LTX25_CQ_IMAGE_ENHANCER,
            _catalog.UNLIMITED_SVG,
        ])
        self.assertTrue(updates[9]["visible"])
        updates = self.demo.fns[dependency["id"]].fn("Video", filters.copy(), 48, None, mode_event)
        self.assertEqual(updates[7]["value"], _catalog.RECAVSR_4X)

        tab_open = next(
            item
            for item in self.config["dependencies"]
            if (mode["id"] in item.get("inputs", []))
            and item.get("outputs", [])[:3]
            == [
                controls["Selected video"]["id"],
                controls["Selected image"]["id"],
                controls["Selected audio"]["id"],
            ]
            and any(target[1] == "select" for target in item.get("targets", []))
        )
        tab_target = next(target[0] for target in tab_open["targets"] if target[1] == "select")
        opened = self.demo.fns[tab_open["id"]].fn(
            "Image", filters, 48, None,
            gradio_app.gr.EventData(self.demo.blocks[tab_target], {}),
        )
        self.assertEqual([item["visible"] for item in opened[:3]], [False, True, False])
        self.assertIsNone(opened[3])
        self.assertEqual(opened[7], gradio_app.gr.skip())

        audio_updates = self.demo.fns[dependency["id"]].fn("Audio", filters, 48, None, mode_event)
        self.assertFalse(audio_updates[0]["visible"])
        self.assertFalse(audio_updates[1]["visible"])
        self.assertTrue(audio_updates[2]["visible"])
        self.assertTrue(audio_updates[5]["visible"])
        self.assertFalse(audio_updates[9]["visible"])

    def test_jobs_poll_restarts_after_every_job_acceptance(self) -> None:
        # Jobs polls only while needed; every accepted job restarts it in the browser.
        timer = next(c["id"] for c in self.config["components"] if c["type"] == "timer")
        accepts = {
            fn_id for fn_id, block_fn in self.demo.fns.items()
            if getattr(block_fn.fn, "__module__", "") in {"h3_ui.job_admission", "h3_ui.jobs_view"}
            and getattr(block_fn.fn, "__name__", "") in {"accept", "accept_retry", "accept_finishing"}
        }
        restarted = {
            dependency["trigger_after"] for dependency in self.config["dependencies"]
            if dependency["trigger_only_on_success"] and dependency["backend_fn"] is False
            and dependency["outputs"] == [timer] and '"active": true' in (dependency["js"] or "")
        }
        self.assertTrue(accepts)
        self.assertEqual(accepts - restarted, set())

    def test_jobs_refresh_and_filter_share_the_poll_event(self) -> None:
        refreshes = [
            event for event in self.demo.fns.values()
            if getattr(event.fn, "__module__", "") == "h3_ui.jobs_view"
            and event.fn.__name__ == "refresh_jobs"
        ]
        self.assertEqual(len(refreshes), 1)
        refresh = refreshes[0]
        self.assertCountEqual([event for _, event in refresh.targets], ["tick", "click", "input"])
        self.assertEqual(refresh.trigger_mode, "always_last")
        self.assertFalse(refresh.queue)

    def test_storyboard_tab_is_a_frame_with_only_its_scripted_api(self) -> None:
        frame = next(c for c in self.config["components"]
                     if c["type"] == "html" and "h3-storyboard-frame" in str(c["props"].get("value")))
        self.assertIn('src="/storyboard/"', frame["props"]["value"])
        names = {dep.api_name for dep in self.demo.fns.values()}
        self.assertTrue({"storyboard_import", "storyboard_update", "storyboard_list", "storyboard_details"} <= names)
        self.assertTrue(isinstance(self.demo.h3_routes, tuple) and self.demo.h3_routes)
        # The MiniMax H3 and Image pages hand their settings over; nothing is captured from Gradio.
        self.assertFalse([dep for dep in self.demo.fns.values() if getattr(dep.fn, "__name__", "") == "capture"])

    def test_image_tab_is_a_frame_and_its_page_is_installed(self) -> None:
        from h3_ui.image.page import install_image_page

        frame = next(c for c in self.config["components"]
                     if c["type"] == "html" and 'src="/image/"' in str(c["props"].get("value")))
        self.assertIn("h3-video-frame", frame["props"]["value"])
        self.assertTrue(any(getattr(install, "func", None) is install_image_page for install in self.demo.h3_routes))

    def test_real_tabs_own_each_view(self) -> None:
        tabs = next(
            component
            for component in self.config["components"]
            if component["type"] == "tabs"
            and component.get("props", {}).get("elem_id") == "h3-main-tabs"
        )
        layout = self.find_layout_node(tabs["id"])
        self.assertIsNotNone(layout)
        tab_nodes = layout["children"]
        self.assertEqual(
            [self.components[node["id"]]["props"]["label"] for node in tab_nodes],
            ["Create", "Media", "System"],
        )
        engine_tabs = next(
            c
            for c in self.config["components"]
            if c.get("props", {}).get("elem_id") == "h3-engine-tabs"
        )
        children = self.find_layout_node(engine_tabs["id"])["children"]
        self.assertEqual(
            [self.components[n["id"]]["props"]["label"] for n in children],
            ["MiniMax H3", "Image workspace", "LTX 2.5", "Qwen Image 2.1", "Audio", "MiniMax Music 3", "YuE2",
             "FLUX 3 Image Klein", "MOSS-Image", "Fibo 2.0", "Ming-Image 0.2 Design", "Nemotron-Labs-Image 30B",
             "Ideogram 4.6 Dev", "Remake", "Avatar", "Storyboard", "Soundstage", "Podcast", "Dubbing"],
        )
        task = next(
            c for c in self.config["components"]
            if c["type"] == "radio" and c["props"].get("label") == "Task"
        )
        self.assertEqual(
            [choice[0] for choice in task["props"]["choices"]],
            ["Video", "Image", "Audio", "Remake", "Avatar", "Storyboard", "Soundstage", "Podcast", "Dubbing"],
        )

    def test_engine_switcher_lives_in_header_without_help_and_hides_single_engine_tasks(self) -> None:
        from h3_app.capabilities import TASKS, engines_for_task
        from h3_ui.layout import show_engine_picker

        def contains(root_node, target_id: int) -> bool:
            return root_node.get("id") == target_id or any(
                contains(child, target_id) for child in root_node.get("children", [])
            )

        header = next(
            c for c in self.config["components"]
            if "h3-workspace-header" in c.get("props", {}).get("elem_classes", [])
        )
        engine_bar = next(
            c for c in self.config["components"]
            if "h3-engine-bar" in c.get("props", {}).get("elem_classes", [])
        )
        engine = next(
            c for c in self.config["components"]
            if c["type"] == "radio" and c["props"].get("label") == "Engine"
        )
        main_tabs = next(
            c for c in self.config["components"]
            if c["type"] == "tabs" and c.get("props", {}).get("elem_id") == "h3-main-tabs"
        )
        create_tab = self.find_layout_node(main_tabs["id"])["children"][0]

        engine_tabs = next(
            c for c in self.config["components"]
            if c.get("props", {}).get("elem_id") == "h3-engine-tabs"
        )

        self.assertIs(engine["props"]["show_label"], False)
        self.assertEqual(engine_tabs["props"].get("overflow_behavior"), "wrap")
        self.assertEqual(self.demo.blocks[engine["id"]].preprocess("ltx"), "ltx")
        self.assertFalse(any(
            [engine["id"], "change"] in dep.get("targets", [])
            for dep in self.config["dependencies"]
        ))
        self.assertTrue(contains(self.find_layout_node(header["id"]), engine_bar["id"]))
        self.assertTrue(contains(self.find_layout_node(engine_bar["id"]), engine["id"]))
        self.assertFalse(contains(create_tab, engine["id"]))
        self.assertEqual([child["id"] for child in create_tab["children"]], [engine_tabs["id"]])
        self.assertFalse(any(
            "h3-engine-help" in c.get("props", {}).get("elem_classes", [])
            for c in self.config["components"]
        ))
        self.assertFalse(any(
            contains(self.find_layout_node(header["id"]), c["id"])
            and c["type"] == "markdown"
            for c in self.config["components"]
        ))

        for task_name in TASKS:
            self.assertEqual(show_engine_picker(task_name, engines_for_task(task_name)), task_name == "Video")

        select_task = next(
            fn for fn in self.demo.fns.values()
            if getattr(fn.fn, "__name__", "") == "select_task"
        )
        self.assertEqual([c._id for c in select_task.outputs[:2]], [engine["id"], engine_bar["id"]])
        session = self.restored_session()
        for task_name, expected in (("Image", False), ("Video", True), ("Audio / Music", False),
                                    ("Remake", False), ("Storyboard", False), ("TTS", False),
                                    ("Podcast", False), ("Dub", False)):
            args = [deepcopy(component.value) for component in select_task.inputs]
            args[0] = task_name
            args[2] = False
            args[-1] = session
            result = select_task.fn(*args)
            self.assertIs(result[0]["visible"], expected, task_name)
            self.assertIs(result[1]["visible"], expected, task_name)
            self.assertEqual(result[4], {"__type__": "update"}, task_name)
            saved = next(v for v in result if isinstance(v, dict) and "values" in v)
            self.assertEqual(saved["values"]["workspace.task"], task_name, task_name)

        output_ids = [component._id for component in self.restore.outputs]
        engine_idx = output_ids.index(engine["id"])
        bar_idx = output_ids.index(engine_bar["id"])
        for task_name, expected in (("Remake", False), ("Video", True), ("Image", False)):
            args = [deepcopy(component.value) for component in self.restore.inputs]
            args[0] = {"schema_version": 12, "values": {"workspace.task": task_name, "workspace.engine": engines_for_task(task_name)[0].id}}
            restore_session = type(args[-1])()
            args[-1] = restore_session
            restored = self.restore.fn(*args)
            self.assertIs(restored[engine_idx]["visible"], expected, task_name)
            self.assertIs(restored[bar_idx]["visible"], expected, task_name)
            self.assertIsNotNone(restore_session.memory, task_name)

        depth = 0
        for line in H3_WORKSPACE_CSS.splitlines():
            for ch in line:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    self.assertGreaterEqual(depth, 0)
        self.assertEqual(depth, 0)

    def test_generated_media_outputs_are_display_only(self) -> None:
        labels = {
            "Generated image",
            "Generated images",
            "Generated LTX-2.5 video",
            "Generated song",
            "Generated speech",
        }
        outputs = [
            component
            for component in self.config["components"]
            if component.get("props", {}).get("label") in labels
        ]
        self.assertEqual(len(outputs), 12)  # Includes the single H3 image preview.
        for output in outputs:
            self.assertFalse(output["props"]["interactive"], output["props"]["label"])

        props = [component.get("props", {}) for component in self.config["components"]]
        self.assertFalse(any(p.get("label") in {"Generated image frames", "Frames to save", "Saved image files"} for p in props))
        self.assertFalse(any(p.get("value") == "Save selected frames" for p in props))
        self.assertNotIn("/save_h3_image_frames", self.demo.get_api_info()["named_endpoints"])

    def test_fibo_endpoint_and_default_on_moss_acceleration_are_bound(self):
        fibo = next(d for d in self.config["dependencies"] if d.get("api_name") == "generate_fibo2")
        labels = [self.components[i].get("props", {}).get("label") for i in fibo["inputs"]]
        self.assertEqual(labels, ["Image prompt / edit instruction / VGL JSON", "Fibo model", "Precision",
            "Reference images (optional for Dev, up to 4)", "Width", "Height", "Edit output size",
            "Seed (-1 random)", "Steps", "CFG"])
        moss = next(d for d in self.config["dependencies"] if d.get("api_name") == "generate_moss_image")
        accelerate = self.components[moss["inputs"][-1]]
        self.assertEqual(accelerate["props"]["label"], "Accelerate with Spectrum")
        self.assertIs(accelerate["props"]["value"], True)
        moss_api = self.demo.get_api_info()["named_endpoints"]["/generate_moss_image"]
        names = [parameter["parameter_name"] for parameter in moss_api["parameters"]]
        self.assertNotIn("reference_images", names)
        self.assertNotIn("edit_size", names)

    def test_all_gemini_prompt_writers_default_to_flash_lite_3_5(self) -> None:
        models = [
            component
            for component in self.config["components"]
            if component.get("props", {}).get("label") == "Gemini model"
        ]
        # Soundstage's writer settings are on its page, outside Gradio.
        self.assertEqual(len(models), 9)
        for model in models:
            self.assertEqual(model["props"]["value"], "gemini-3.5-flash-lite")

    def test_all_prompt_writers_default_to_gemini_and_bind_credentials(self) -> None:
        writers = [
            component
            for component in self.config["components"]
            if component.get("props", {}).get("label") in ("Prompt writer", "Writer service")
            and component["type"] == "radio"  # H3's Fine-tune tab shares the name
        ]
        self.assertEqual(len(writers), 8)
        for writer in writers:
            self.assertEqual(writer["props"]["value"], "Gemini")

        def hidden_by_ancestor(component_id: int) -> bool:
            def visit(node, hidden):
                hidden = hidden or (
                    self.components.get(node.get("id"), {}).get("props", {}).get("visible")
                    is False
                )
                if node.get("id") == component_id:
                    return hidden
                for child in node.get("children", []):
                    result = visit(child, hidden)
                    if result is not None:
                        return result
                return None

            return bool(visit(self.config["layout"], False))

        # The OpenAI-compatible fields must start hidden while Gemini is the default writer.
        for label in ("Temporary OpenAI API key", "Temporary OpenAI endpoint", "Temporary Gemini API key"):
            keys = [
                c["id"]
                for c in self.config["components"]
                if c.get("props", {}).get("label") == label
            ]
            self.assertEqual(len(keys), 8, label)  # Soundstage's are on its page.
            # MiniMax H3's, Image's, Song's and LTX's writers are on their pages; their Gradio views stay built, unseen.
            hidden = [hidden_by_ancestor(key) for key in keys]
            self.assertEqual(sum(hidden), 8 if label.startswith("Temporary OpenAI") else 5, label)

        endpoints = {
            dependency.get("api_name"): dependency
            for dependency in self.config["dependencies"]
        }
        song_brief = ["Who sings", "Lyric language", "Made for",
                      "Your lyrics when you press Write", "What should change? (optional)"]
        for endpoint, appended in (
            ("enhance_ltx25_prompt", []),
            ("enhance_music3_prompt", ["Maximum seconds", *song_brief]),
            ("enhance_yue2_prompt", song_brief),
        ):
            inputs = endpoints[endpoint]["inputs"]
            end = len(inputs) - len(appended) - 1
            self.assertEqual(
                [self.components[id]["props"]["label"] for id in inputs[end - 3:]],
                ["Prompt writer", "Temporary OpenAI API key", "OpenAI-compatible model",
                 *appended, "Temporary OpenAI endpoint"],
            )
            parameters = self.demo.get_api_info()["named_endpoints"][f"/{endpoint}"][
                "parameters"
            ]
            self.assertEqual(parameters[end - 3]["parameter_default"], "Gemini")
            # Appended with defaults so existing API clients keep working.
            self.assertEqual(parameters[end - 1]["parameter_default"], "gpt-6-luna")
            self.assertIsNone(parameters[-1]["parameter_default"])
            self.assertTrue(all(row["parameter_has_default"] for row in parameters[end:]))

        qwen_endpoint = "enhance_qwen_image21_prompt"
        qwen_inputs = endpoints[qwen_endpoint]["inputs"]
        self.assertEqual(
            [self.components[id]["props"]["label"] for id in qwen_inputs[-5:]],
            ["Prompt writer", "Temporary OpenAI API key", "Edit output size", "OpenAI-compatible model",
             "Temporary OpenAI endpoint"],
        )
        qwen_parameters = self.demo.get_api_info()["named_endpoints"][
            f"/{qwen_endpoint}"
        ]["parameters"]
        self.assertEqual(qwen_parameters[-5]["parameter_default"], "Gemini")
        self.assertEqual(qwen_parameters[-2]["parameter_default"], "gpt-6-luna")
        self.assertIsNone(qwen_parameters[-1]["parameter_default"])

        openai_models = [
            component for component in self.config["components"]
            if component.get("props", {}).get("label") == "OpenAI-compatible model"
        ]
        self.assertEqual(len(openai_models), len(writers))
        for dropdown in openai_models:
            self.assertEqual(dropdown["props"]["value"], "gpt-6-luna")
            self.assertEqual([choice[1] for choice in dropdown["props"]["choices"]],
                             ["gpt-6-luna"])

    def test_optional_engine_writers_voices_and_transcription_are_bound(self) -> None:
        api = self.demo.get_api_info()["named_endpoints"]
        drama = [row["parameter_name"] for row in api["/generate_soundstage"]["parameters"]]
        slots = [f"speaker_{n}_{field}" for n in range(16) for field in ("voice", "audio", "transcript")]
        sound_slots = [f"sound_{n}_{field}" for n in range(16) for field in ("preset", "audio", "name", "description", "duration")]
        self.assertEqual(drama, ["text", *slots, "temperature", "top_p", "top_k", "max_frames",
                                 "parallel", "retries", "script_mode", *sound_slots, "title",
                                 *[f"speaker_{n}_name" for n in range(16)], "word_timing"])
        enhance = [row["parameter_name"] for row in api["/enhance_soundstage_text"]["parameters"]]
        self.assertEqual(enhance[:8], ["text", "speaker_mode", "model", "temporary_api_key",
                                       "backend", "openai_api_key", "openai_model", "openai_base_url"])
        metadata = [f"speaker_{n}_{field}" for n in range(16)
                    for field in ("name", "description", "preview_text")]
        # The shown slot count is a hidden Number so browser-side handlers can read it.
        # The Writer workflow comes last, so existing positional callers keep working.
        self.assertEqual(enhance[8:], [*slots, *metadata, "shown_slots", "script_mode", "speaker_group",
                                       "writer_workflow", "max_batch_lines", "strict_source", "smart_budget_profile"])
        voice = api["/generate_soundstage_voice"]
        self.assertEqual([row["parameter_name"] for row in voice["parameters"]],
                         ["description", "preview_text", "language", "engine",
                          "temperature", "top_p", "top_k", "max_frames"])
        transcribe = api["/transcribe_soundstage_voice"]
        self.assertEqual([row["parameter_name"] for row in transcribe["parameters"]], ["audio", "model_choice"])
        for name in ("/regenerate_soundstage_line", "/remix_soundstage", "/generate_soundstage_sound", "/preload_soundstage_models"):
            self.assertIn(name, api)
        flux = [row["parameter_name"] for row in api["/enhance_flux3_prompt"]["parameters"]]
        self.assertEqual(flux, ["prompt", "reference_images", "width", "height", "model",
                                "temporary_api_key", "backend", "openai_api_key", "openai_model",
                                "openai_base_url"])

        labels = {c["id"]: c.get("props", {}).get("label") for c in self.config["components"]}
        endpoints = {d.get("api_name"): d for d in self.config["dependencies"]}
        self.assertIn("Expand the prompt locally",
                      [labels[i] for i in endpoints["enhance_flux3_prompt"]["outputs"]])

    def test_new_engine_model_options_are_bound_and_persisted(self):
        endpoints = {d.get("api_name"): d for d in self.config["dependencies"]}
        def labels(endpoint):
            return {self.components[i].get("props", {}).get("label"): i for i in endpoints[endpoint]["inputs"]}
        qwen = labels("generate_qwen_image21")
        self.assertIn("Native prompt enhancer", qwen)
        self.assertEqual(self.components[qwen["Native prompt enhancer"]]["props"]["value"], "Off")
        flux = labels("generate_flux3")
        self.assertIn("Prompt upsampler", flux)
        moss = labels("generate_moss_image")
        self.assertEqual(self.components[moss["MOSS-Image preset"]]["props"]["value"], "Fast")
        self.assertEqual(self.components[moss["Turbo LoRA"]]["props"]["value"], "Lodestones DMD (8-step)")
        self.assertIn("Rewrite as", labels("enhance_moss_image_prompt"))
        drama = labels("generate_soundstage")
        self.assertNotIn("drama_model", drama)
        self.assertNotIn("backend", drama)
        self.assertIn("model_choice", labels("transcribe_soundstage_voice"))
        from h3_ui.persistence import EXTRA_FIELDS
        self.assertIn("prompt_enhancer", EXTRA_FIELDS["qwen_image21"])
        self.assertIn("upsampler", EXTRA_FIELDS["flux3"])
        self.assertIn("turbo_variant", EXTRA_FIELDS["moss_image"])
        self.assertIn("rewrite_mode", EXTRA_FIELDS["moss_image"])
        self.assertEqual(EXTRA_FIELDS["drama3"], ())  # The page keeps them with each project.

    def test_flux_references_keep_local_edit_upsampling_available(self):
        endpoint = next(d for d in self.config["dependencies"] if d.get("api_name") == "generate_flux3")
        refs = next(i for i in endpoint["inputs"]
                    if self.components[i].get("props", {}).get("label") == "Reference images (optional, up to 10)")
        expand = next(i for i in endpoint["inputs"]
                      if self.components[i].get("props", {}).get("label") == "Expand the prompt locally")
        event = next(d for d in self.config["dependencies"]
                     if d["inputs"] == [refs] and expand in d["outputs"])
        callback = self.demo.fns[event["id"]].fn
        expansion, size = callback(["portrait.png", "landscape.png"])
        self.assertEqual((expansion["value"], expansion["interactive"], size["visible"]), (True, True, True))
        self.assertTrue(callback([])[0]["value"])

    def test_qwen_edit_size_is_one_radio_input(self) -> None:
        controls = self.qwen_controls()
        edit_size = controls["Edit output size"]
        self.assertEqual(edit_size["type"], "radio")
        self.assertEqual(
            [choice[1] for choice in edit_size["props"]["choices"]],
            [
                "Match first image size",
                "Max resolution (up to 4 MP)",
                "Use width and height above",
            ],
        )
        self.assertEqual(edit_size["props"]["value"], "Match first image size")
        self.assertNotIn("Match first image size when editing", controls)
        self.assertNotIn("Max resolution when editing", controls)
        endpoints = {
            dependency.get("api_name"): dependency
            for dependency in self.config["dependencies"]
        }
        self.assertIn(edit_size["id"], endpoints["generate_qwen_image21"]["inputs"])
        separate_inputs = controls["Edit each uploaded image separately"]
        self.assertEqual(separate_inputs["type"], "checkbox")
        self.assertFalse(separate_inputs["props"]["value"])
        self.assertIn(
            separate_inputs["id"], endpoints["generate_qwen_image21"]["inputs"]
        )
        self.assertIn(
            edit_size["id"], endpoints["enhance_qwen_image21_prompt"]["inputs"]
        )

    def test_qwen_and_yue2_prompt_writer_endpoints_are_bound(self) -> None:
        endpoints = {
            dependency.get("api_name"): dependency
            for dependency in self.config["dependencies"]
        }
        self.assertIn("enhance_qwen_image21_prompt", endpoints)
        self.assertIn("enhance_yue2_prompt", endpoints)
        self.assertEqual(len(endpoints["enhance_qwen_image21_prompt"]["outputs"]), 2)
        self.assertEqual(len(endpoints["enhance_yue2_prompt"]["outputs"]), 3)

    def test_custom_server_mount_receives_ui_styles(self) -> None:
        with (
            mock.patch.object(_httpx, "AsyncClient"),
            mock.patch.object(
                gradio_app.gr,
                "mount_gradio_app",
                return_value=mock.sentinel.mounted_app,
            ) as mount,
        ):
            result = gradio_app.build_server(mock.Mock(), [])
        self.assertIs(result, mock.sentinel.mounted_app)
        mounted_css = mount.call_args.kwargs["css"]
        self.assertEqual(mounted_css, H3_SETUP_CSS)
        self.assertEqual(mount.call_args.kwargs["footer_links"], [])
        self.assertIn(str(gradio_app.OUTPUTS_DIR / ".h3-workspace"), mount.call_args.kwargs["blocked_paths"])
        self.assertNotIn(".gradio-container", mounted_css)

    def test_mounted_server_initializes_theme_before_gradio_and_disables_footer_links(self) -> None:
        from fastapi.testclient import TestClient

        with gradio_app.gr.Blocks() as demo:
            gradio_app.gr.Markdown()
        self.addCleanup(demo.close)
        app = gradio_app.build_server(demo, [])
        with TestClient(app) as client:
            html = client.get("/").text
            self.assertLess(html.index("<script data-studio>"), html.index("window.gradio_config"))
            response = client.get("/config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["footer_links"], [])

    def restored_session(self):
        """Run the page-load restoration and return its authoritative session."""
        values = [deepcopy(component.value) for component in self.restore.inputs]
        values[-1] = type(values[-1])()
        self.restore.fn(*values)
        return values[-1]

    def test_reset_settings_button_clears_browser_storage_client_side(self) -> None:
        button = next(
            component
            for component in self.config["components"]
            if component.get("props", {}).get("elem_id") == "h3-reset-browser-settings"
        )
        reset = next(
            dependency
            for dependency in self.config["dependencies"]
            if [button["id"], "click"] in [list(t) for t in dependency["targets"]]
        )
        # No server round trip: all stored H3 browser keys are removed and the page reloads.
        self.assertIsNone(reset.get("backend_fn") or None)
        self.assertIn('"minimax-h3:"', reset["js"])
        self.assertIn("sessionStorage", reset["js"])
        self.assertIn("location.reload()", reset["js"])

    def test_generation_settings_use_native_browser_state(self) -> None:
        state = next(
            component
            for component in self.config["components"]
            if component["type"] == "browserstate"
            and component.get("props", {}).get("storage_key")
            == "minimax-h3:settings:v3"
        )
        controls = {
            component.get("props", {}).get("label"): component
            for component in self.config["components"]
        }
        base_model = controls["Base model"]
        sampling_preset = controls["Recipe"]

        restore = next(
            dependency
            for dependency in self.config["dependencies"]
            if state["id"] in dependency["inputs"]
            and base_model["id"] in dependency["outputs"]
        )
        self.assertIn(sampling_preset["id"], restore["outputs"])
        # Restoration, its settings refresh and navigation share one response.
        self.assertFalse(
            any(
                d.get("trigger_after") == restore["id"]
                for d in self.config["dependencies"]
            )
        )

        transition = next(
            d
            for d in self.config["dependencies"]
            if (sampling_preset["id"], "input") in d["targets"]
        )
        # The completed transition carries its own save: no follow-up request.
        self.assertIn(state["id"], transition["outputs"])
        self.assertFalse(transition["queue"])
        memory_id = next(
            i for i in transition["outputs"] if self.components[i]["type"] == "state"
        )
        self.assertFalse(
            any(
                (memory_id, "change") in d["targets"]
                for d in self.config["dependencies"]
            )
        )
        session = self.restored_session()
        values = [deepcopy(component.value) for component in self.demo.fns[transition["id"]].inputs]
        values[-1] = session
        values[1] = "Quality"
        result = self.demo.fns[transition["id"]].fn(*values)
        saved = result[transition["outputs"].index(state["id"])]
        self.assertEqual(saved["values"]["h3.preset"], "Quality")
        self.assertEqual(saved["mode_memory"]["active"], "Turbo")
        self.assertNotIn("h3.prompt", saved["values"])
        # An unchanged follow-up transition sends no second save.
        repeat = self.demo.fns[transition["id"]].fn(*values)
        self.assertEqual(repeat[transition["outputs"].index(state["id"])], {"__type__": "update"})

    def test_lightvae_selectors_commit_independently_and_persist(self):
        from h3_app.decoder_intent import VideoDecoder
        controls = {c.get("props", {}).get("label"): c for c in self.config["components"]}
        encoder = controls["Video encoder"]
        decoder = controls["Video decoder"]
        self.assertEqual(encoder["props"]["value"], "LightVAE Lite")
        self.assertEqual([c[1] for c in encoder["props"]["choices"]], ["Original", "LightVAE Lite"])
        self.assertEqual([c[1] for c in decoder["props"]["choices"]], [d.value for d in VideoDecoder])
        session = self.restored_session()
        for component, value in ((encoder, "LightVAE Lite"), (decoder, VideoDecoder.LIGHTVAE_INT8.value)):
            event = next(d for d in self.config["dependencies"] if (component["id"], "input") in d["targets"])
            fn = self.demo.fns[event["id"]]
            args = [deepcopy(c.value) for c in fn.inputs]
            args[-1] = session
            args[0 if component is decoder else 1] = value
            fn.fn(*args)
        selected = session.memory["values"]
        self.assertEqual(selected["video_encoder"], "LightVAE Lite")
        self.assertEqual(selected["lightvae_decoder"], "int8")
        self.assertFalse(any(selected[k] for k in ("use_int8_vae", "use_lynnreal_vae", "use_trt_vae", "use_crisp_vae")))
        self.assertEqual(session.preferences["values"]["h3.video_encoder"], "LightVAE Lite")
        self.assertEqual(session.preferences["values"]["h3.lightvae_decoder"], "int8")
        # Selecting an existing decoder must leave the encoder preference alone.
        event = next(d for d in self.config["dependencies"] if (decoder["id"], "input") in d["targets"])
        fn = self.demo.fns[event["id"]]
        args = [deepcopy(c.value) for c in fn.inputs]
        args[0], args[-1] = VideoDecoder.TENSORRT.value, session
        fn.fn(*args)
        self.assertEqual(session.memory["values"]["video_encoder"], "LightVAE Lite")
        self.assertEqual(session.memory["values"]["lightvae_decoder"], "none")
        self.assertTrue(session.memory["values"]["use_trt_vae"])

    def test_fast_and_singularity_apply_sol_decode_and_lightvae_encode(self) -> None:
        controls = {
            c.get("props", {}).get("label"): c for c in self.config["components"]
        }
        self.assertFalse(controls["INT8 ConvRot video VAE"]["props"]["value"])
        self.assertTrue(controls["CrispVAE INT8 video decoder"]["props"]["value"])
        self.assertFalse(controls["LynnReal Light INT8 video VAE"]["props"]["value"])
        self.assertEqual(controls["Video encoder"]["props"]["value"], "LightVAE Lite")
        self.assertEqual(controls["Video decoder"]["props"]["value"], "CrispVAE INT8")
        summary = next(c for c in self.config["components"] if "h3-settings-summary" in c.get("props", {}).get("elem_classes", []))
        self.assertIn("CrispVAE INT8", summary["props"]["value"])
        self.assertNotIn("Original FP16", summary["props"]["value"])
        preset = controls["Recipe"]
        int8 = controls["INT8 ConvRot video VAE"]
        lynnreal = controls["LynnReal Light INT8 video VAE"]
        trt = controls["Experimental TensorRT video VAE"]
        transition = next(
            d
            for d in self.config["dependencies"]
            if (preset["id"], "input") in d.get("targets", [])
        )
        self.assertIn(int8["id"], transition["outputs"])
        self.assertIn(lynnreal["id"], transition["outputs"])
        self.assertIn(trt["id"], transition["outputs"])
        fn = self.demo.fns[transition["id"]]
        session = self.restored_session()
        for recipe, expected_sol, expected_profile in (
            ("Fast", True, "Speed"),
            ("Singularity", True, "Singularity"),
            ("10Eros", True, "10Eros v1.0"),
            ("Balanced", False, "Quality"),
            ("Quality", False, "Original"),
            ("Fast", True, "Speed"),
        ):
            args = [deepcopy(c.value) for c in fn.inputs]
            args[1], args[-1] = recipe, session
            fn.fn(*args)
            selected = session.memory["values"]
            self.assertEqual(selected["model_profile"], expected_profile)
            self.assertEqual(selected["lightvae_decoder"], "none")
            self.assertEqual(selected["use_sol_vae"], expected_sol)
            self.assertEqual(selected["use_crisp_vae"], recipe == "Balanced")
            self.assertEqual(
                selected["video_encoder"],
                "LightVAE Lite" if recipe in {"Balanced", "Fast", "Singularity"} else "Original",
            )
            self.assertFalse(selected["use_lynnreal_vae"])

    def test_settings_transition_owns_summary_and_bypasses_gpu_queue(self) -> None:
        controls = {
            c.get("props", {}).get("label"): c for c in self.config["components"]
        }
        summary = next(
            c
            for c in self.config["components"]
            if "h3-settings-summary" in c.get("props", {}).get("elem_classes", [])
        )
        dependency = next(
            d
            for d in self.config["dependencies"]
            if (controls["Base model"]["id"], "input") in d["targets"]
        )
        self.assertIn(summary["id"], dependency["outputs"])
        self.assertNotIn((controls["Recipe"]["id"], "change"), dependency["targets"])
        fn = self.demo.fns[dependency["id"]]
        self.assertNotEqual(fn.concurrency_id, "h3-gpu")
        self.assertIsNone(fn.concurrency_limit)
        self.assertLessEqual(len(fn.inputs), 24)

    def test_numeric_edits_preserve_newer_session_settings_and_isolate_browsers(self):
        composer_id = next(
            c["id"]
            for c in self.config["components"]
            if c["props"].get("elem_id") == "h3-composer"
        )

        def ids(node):
            return {node["id"]} | set().union(
                *(ids(child) for child in node.get("children", []))
            )

        # Seed sits in Fine-tune; other engines reuse both labels.
        fine_tune_id = next(
            c["id"]
            for c in self.config["components"]
            if c["props"].get("elem_id") == "h3-fine-tune"
        )
        composer_ids = ids(self.find_layout_node(composer_id)) | ids(
            self.find_layout_node(fine_tune_id)
        )

        def handler(label):
            control_ids = {
                c["id"]
                for c in self.config["components"]
                if c["id"] in composer_ids and c["props"].get("label") == label
            }
            dependency = next(
                d
                for d in self.config["dependencies"]
                if any(i in control_ids for i, _ in d["targets"])
                and len(d["outputs"]) == 5
            )
            self.assertTrue(
                all(kind != "change" for _, kind in dependency["targets"]),
                "Programmatic numeric updates must not echo stale settings edits",
            )
            fn = self.demo.fns[dependency["id"]]
            values = [deepcopy(component.value) for component in fn.inputs]
            values[-1] = type(values[-1])()
            return fn, values

        duration, duration_values = handler("Seconds")
        seed, seed_values = handler("Seed")
        restored_session = self.restored_session
        controller = self.controller

        duration.fn(*duration_values)
        self.assertIsNone(duration_values[-1].memory)
        readiness = next(
            fn
            for fn in self.demo.fns.values()
            if getattr(fn.fn, "__name__", "") == "prompt_readiness"
        )
        pending = [deepcopy(component.value) for component in readiness.inputs]
        pending[-1] = type(pending[-1])()
        pending[1] = "Prompt entered during restoration"
        self.assertFalse(readiness.fn(*pending)[1]["interactive"])
        duration_values[-1] = restored_session()
        duration_values[1] = 9
        updated = duration.fn(*duration_values)
        self.assertEqual(updated[0]["values"]["duration"], 9)
        # Deliberately pass the outgoing state from before the preceding edit.
        seed_values[1] = 123
        seed_values[-1] = duration_values[-1]
        updated = seed.fn(*seed_values)
        self.assertEqual(updated[0]["values"]["duration"], 9)
        self.assertEqual(updated[0]["values"]["seed"], 123)
        # Resolution refreshes may observe a newer frontend draft before its
        # input event runs. They must not write unrelated stored values back.
        refreshed = [deepcopy(component.value) for component in controller.inputs]
        refreshed[-1] = duration_values[-1]
        controller_names = (*SETTING_NAMES, *MEDIA_NAMES)
        refreshed[controller_names.index("steps")] = 10
        result = controller.refresh(duration_values[0], *refreshed)
        self.assertNotIn("value", result[SETTING_NAMES.index("steps")])
        _, separate_values = handler("Seed")
        separate_values[1] = 42
        separate_values[-1] = restored_session()
        separate = seed.fn(*separate_values)
        self.assertEqual(separate[0]["values"]["duration"], 5)
        self.assertEqual(separate[0]["values"]["seed"], 42)

    def test_resolution_presets_apply_latent_alignment_atomically(self) -> None:
        self.assertEqual(
            h3_ui.h3.layout.resolution_choice_updates(
                "16:9 · 1920×1088", "fast", True, "Video"
            )[:2],
            (1920, 1088),
        )
        self.assertEqual(
            h3_ui.h3.layout.resolution_choice_updates(
                "16:9 · 1920×1088", "fast", False, "Video"
            )[:2],
            (1920, 1088),
        )

        controls = {
            component.get("props", {}).get("label"): component
            for component in self.config["components"]
        }
        preset = controls["1080p"]
        dependencies = [
            dependency
            for dependency in self.config["dependencies"]
            if preset["id"] in dependency["inputs"]
            and {"Width", "Height"}.issubset(
                {
                    self.components[output_id].get("props", {}).get("label")
                    for output_id in dependency["outputs"]
                }
            )
        ]
        self.assertEqual(len(dependencies), 1)

    def test_registered_resolution_callbacks_apply_each_preset(self) -> None:
        controller = self.controller
        width_component = controller.components["width"]
        height_component = controller.components["height"]
        callbacks = [
            fn
            for name in ("draft_resolution", "fast_resolution", "large_resolution")
            for fn in self.demo.fns.values()
            if fn.inputs and fn.inputs[0] is controller.components[name]
        ]
        self.assertEqual(len(callbacks), 3)
        for callback in callbacks:
            outputs = list(callback.outputs)
            for choice in callback.inputs[0].choices:
                name = choice[1] if isinstance(choice, (tuple, list)) else choice
                for latent_upscale in (False, True):
                    with self.subTest(name=name, latent_upscale=latent_upscale):
                        values = [deepcopy(c.value) for c in callback.inputs]
                        values[:3] = [name, latent_upscale, "Video"]
                        values[-1] = self.restored_session()
                        result = callback.fn(*values)
                        width = result[outputs.index(width_component)]["value"]
                        height = result[outputs.index(height_component)]["value"]
                        alignment = 64 if latent_upscale else 32
                        self.assertGreater(width, 0)
                        self.assertGreater(height, 0)
                        self.assertEqual(width % alignment, 0)
                        self.assertEqual(height % alignment, 0)
                        self.assertTrue(result[-1])
                        # The same response settles the next run's settings.
                        stored = result[outputs.index(controller.memory)]["values"]
                        self.assertEqual((stored["width"], stored["height"]), (width, height))

    def test_resolution_quick_presets_share_single_rows(self) -> None:
        controls = self.qwen_controls()  # FLUX 3 reuses the preset labels

        def assert_same_row(labels):
            ids = {controls[label]["id"] for label in labels}

            def descendants(node):
                return {node["id"]} | set().union(
                    *(descendants(child) for child in node.get("children", []))
                )

            rows = (
                self.find_layout_node(component["id"])
                for component in self.config["components"]
                if component["type"] == "row"
            )
            self.assertTrue(any(row and ids <= descendants(row) for row in rows))

        assert_same_row(("Aspect ratio", "Size"))
        assert_same_row(("1K resolution preset", "2K resolution preset"))

        for label, expected in (
            ("1K resolution preset", (1024, 1024, None)),
            ("2K resolution preset", (2048, 2048, None)),
        ):
            preset = controls[label]
            dependency = next(
                item
                for item in self.config["dependencies"]
                if (preset["id"], "input") in item.get("targets", [])
            )
            callback = self.demo.fns[dependency["id"]]
            choice = preset["props"]["choices"][0][1]
            self.assertEqual(callback.fn(choice), expected)

        self.assertEqual(len(controls["1K resolution preset"]["props"]["choices"]), 7)
        self.assertEqual(len(controls["2K resolution preset"]["props"]["choices"]), 7)

    def test_first_frame_and_auto_megapixels_resolution_bindings(self) -> None:
        controls = {
            component.get("props", {}).get("label"): component
            for component in self.config["components"]
        }
        first_frame = controls["First frame (auto resolution)"]
        auto_cap = controls["Start-frame auto cap"]
        summary = next(
            c
            for c in self.config["components"]
            if "h3-settings-summary" in c.get("props", {}).get("elem_classes", [])
        )

        # One committed-value path handles upload, clear, and replacements.
        # A generic first-frame input handler must not race it with stale size.
        first_deps = [
            d
            for d in self.config["dependencies"]
            if any(target[0] == first_frame["id"] for target in d.get("targets", []))
            and len(d.get("targets", [])) == 1
        ]
        self.assertEqual([d["targets"][0][1] for d in first_deps], ["change"])
        first_change_dep = first_deps[0]
        self.assertFalse(first_change_dep.get("js"))
        h3_width_id = next(
            cid for cid in first_change_dep["outputs"]
            if self.components[cid].get("props", {}).get("label") == "Width"
        )
        h3_height_id = next(
            cid for cid in first_change_dep["outputs"]
            if self.components[cid].get("props", {}).get("label") == "Height"
        )
        self.assertEqual(
            self.components[h3_width_id].get("props", {}).get("label"), "Width"
        )
        self.assertEqual(
            self.components[h3_height_id].get("props", {}).get("label"), "Height"
        )

        self.assertIn(summary["id"], first_change_dep["outputs"])
        self.assertTrue(any(
            self.components[cid].get("props", {}).get("elem_classes") == ["h3-primary-action"]
            for cid in first_change_dep["outputs"]
        ))
        # Exact dimensions live in Fine-tune's size tab, out of the composer.
        size_tab = next(
            c for c in self.config["components"]
            if c["type"] == "tabitem" and c.get("props", {}).get("label") == "Size, seed & canvas"
        )

        def ids_under(node):
            return {node["id"]} | set().union(*(ids_under(n) for n in node.get("children", [])))

        self.assertIn(h3_width_id, ids_under(self.find_layout_node(size_tab["id"])))

        # 3. Start-frame auto cap triggers on .change (so preset changes trigger
        # auto resolution) and refreshes the summary in the same response.
        auto_cap_change_dep = next(
            d
            for d in self.config["dependencies"]
            if (auto_cap["id"], "change") in d.get("targets", [])
            and h3_width_id in d.get("outputs", [])
        )
        self.assertIn(summary["id"], auto_cap_change_dep["outputs"])
        self.assertNotIn(auto_cap["id"], auto_cap_change_dep["outputs"])

    def test_programmatic_change_and_chained_callbacks_have_no_feedback_cycles(self):
        dependencies = self.config["dependencies"]
        edges = {
            event["id"]: [
                other["id"]
                for other in dependencies
                if other.get("trigger_after") == event["id"]
                or any(
                    kind == "change" and component in event["outputs"]
                    for component, kind in other["targets"]
                )
            ]
            for event in dependencies
        }
        visited = set()

        def visit(event_id, active):
            self.assertNotIn(
                event_id, active, f"Callback feedback cycle: {active + [event_id]}"
            )
            if event_id in visited:
                return
            for downstream in edges[event_id]:
                visit(downstream, active + [event_id])
            visited.add(event_id)

        for event_id in edges:
            visit(event_id, [])

    def test_auto_resolution_pipeline_updates_next_run_and_preset_change_applies_cap(
        self,
    ) -> None:
        import tempfile
        from PIL import Image

        temp_img = os.path.join(tempfile.gettempdir(), "test_ui_contract_768_1152.png")
        im = Image.new("RGB", (768, 1152), color=(255, 0, 0))
        im.save(temp_img)

        # 1. auto_resolution_from_start_frame calculates 768x1152
        w, h, info = h3_ui.h3.layout.auto_resolution_from_start_frame(
            temp_img, 1408, 768, "Video", False, "1 MP"
        )
        self.assertEqual((w, h), (768, 1152))

        controller = self.controller

        memory = {
            "active": "Turbo",
            "modes": {},
            "values": {
                name: getattr(controller.components[name], "value", None)
                for name in controller.names
            },
        }
        memory["values"]["width"] = 1408
        memory["values"]["height"] = 768

        # Stale inputs produce 1408x768
        input_values_stale = [
            (
                1408
                if controller.ids.get(getattr(comp, "_id", None)) == "width"
                else (
                    768
                    if controller.ids.get(getattr(comp, "_id", None)) == "height"
                    else getattr(comp, "value", None)
                )
            )
            for comp in controller.inputs
        ]
        out_stale = controller.refresh(memory, *input_values_stale)
        summary_stale = out_stale[-3]
        self.assertIn("1408×768", summary_stale)
        self.assertNotIn("768×1152", summary_stale)

        # Updated inputs (from upload/change pipeline) produce 768x1152
        input_values_new = [
            (
                w
                if controller.ids.get(getattr(comp, "_id", None)) == "width"
                else (
                    h
                    if controller.ids.get(getattr(comp, "_id", None)) == "height"
                    else (
                        temp_img
                        if controller.ids.get(getattr(comp, "_id", None)) == "first"
                        else getattr(comp, "value", None)
                    )
                )
            )
            for comp in controller.inputs
        ]
        out_new = controller.refresh(memory, *input_values_new)
        summary_new = out_new[-3]
        self.assertIn("768×1152", summary_new)
        self.assertNotIn("1408×768", summary_new)

        # A committed image must size the next run even if browser dimensions
        # still contain the preceding frame's values.
        first_component = controller.components["first"]
        first_fn = next(
            fn for fn in self.demo.fns.values()
            if (first_component._id, "change") in fn.targets
            and len(fn.targets) == 1
        )
        atomic_values = [deepcopy(component.value) for component in first_fn.inputs]
        for index, component in enumerate(first_fn.inputs):
            if component is controller.components["first"]:
                atomic_values[index] = temp_img
            elif component is controller.components["width"]:
                atomic_values[index] = 1408
            elif component is controller.components["height"]:
                atomic_values[index] = 768
            elif component is controller.components["prompt"]:
                atomic_values[index] = "Camera moves slowly."
        atomic_memory = deepcopy(memory)
        atomic_memory["values"]["mode"] = "First / last frame"
        # A fresh authoritative session holds the conditioning mode.
        atomic_values[-1] = type(atomic_values[-1])()
        atomic_values[-1].memory = atomic_memory
        atomic = first_fn.fn(*atomic_values)
        self.assertEqual(atomic[controller.outputs.index(controller.components["width"])]["value"], w)
        self.assertEqual(atomic[controller.outputs.index(controller.components["height"])]["value"], h)
        self.assertIn("768×1152", atomic[-4])
        self.assertTrue(atomic[-2]["interactive"])

        # 2. When preset changes auto_megapixels cap (e.g. from 1 MP to 2 MP on a large image),
        # auto_resolution_from_start_frame applies the new cap
        large_img = os.path.join(tempfile.gettempdir(), "test_ui_contract_large.png")
        im_large = Image.new("RGB", (3000, 2000), color=(0, 255, 0))
        im_large.save(large_img)

        w_1mp, h_1mp, _ = h3_ui.h3.layout.auto_resolution_from_start_frame(
            large_img, 1408, 768, "Video", False, "1 MP"
        )
        w_2mp, h_2mp, _ = h3_ui.h3.layout.auto_resolution_from_start_frame(
            large_img, w_1mp, h_1mp, "Video", False, "2 MP"
        )
        self.assertLess(w_1mp * h_1mp, 1_000_000)
        self.assertGreater(w_2mp * h_2mp, w_1mp * h_1mp)
        self.assertLess(w_2mp * h_2mp, 2_000_000)

    def test_tensorrt_vae_defaults_off_and_compiles_only_when_needed(self) -> None:
        trt_vae = next(
            component
            for component in self.config["components"]
            if component.get("props", {}).get("label")
            == "Experimental TensorRT video VAE"
        )
        self.assertFalse(trt_vae["props"]["value"])

        models = mock.sentinel.models
        progress = mock.sentinel.progress
        with (
            mock.patch.object(
                gradio_app.model_service, "ensure_trt_video_vae"
            ) as provision,
            mock.patch.object(
                gradio_app.model_service,
                "trt_vae_engine_is_current",
                return_value=False,
            ),
            mock.patch.object(
                gradio_app.model_service, "_build_trt_video_vae_engine"
            ) as build,
        ):
            self.assertTrue(
                gradio_app.MODELS.ensure_trt_video_vae_engine(models, progress=progress)
            )
        provision.assert_has_calls(
            [
                mock.call(
                    models, require_engine=False, runtime=gradio_app._runtime_config()
                ),
                mock.call(models, runtime=gradio_app._runtime_config()),
            ]
        )
        build.assert_called_once_with(
            models,
            progress,
            runtime=gradio_app._runtime_config(),
            release_backend=gradio_app.MODELS.services.unload_comfy_models,
        )

        with (
            mock.patch.object(
                gradio_app.model_service, "ensure_trt_video_vae"
            ) as provision,
            mock.patch.object(
                gradio_app.model_service, "trt_vae_engine_is_current", return_value=True
            ),
            mock.patch.object(
                gradio_app.model_service, "_build_trt_video_vae_engine"
            ) as build,
        ):
            self.assertFalse(
                gradio_app.MODELS.ensure_trt_video_vae_engine(models, progress=progress)
            )
            self.assertTrue(
                gradio_app.MODELS.ensure_trt_video_vae_engine(
                    models, force=True, progress=progress
                )
            )
        provision.assert_has_calls(
            [
                mock.call(
                    models, require_engine=False, runtime=gradio_app._runtime_config()
                ),
                mock.call(
                    models, require_engine=False, runtime=gradio_app._runtime_config()
                ),
                mock.call(models, runtime=gradio_app._runtime_config()),
            ]
        )
        build.assert_called_once_with(
            models,
            progress,
            runtime=gradio_app._runtime_config(),
            release_backend=gradio_app.MODELS.services.unload_comfy_models,
        )

        with (
            mock.patch.object(gradio_app.MODELS, "load_model_config", return_value=models),
            mock.patch.object(gradio_app.MODELS, "ensure_trt_video_vae_engine", return_value=True
            ) as ensure_engine,
        ):
            status = gradio_app.MODELS.compile_trt_video_vae(progress=progress)
            self.assertIn("compiled and ready to use", status)
            ensure_engine.assert_called_once_with(models, force=True, progress=progress)

    def test_tensorrt_vae_currency_checks_fingerprint_and_loadability(self) -> None:
        models = mock.sentinel.models
        with (
            mock.patch.object(
                gradio_app.model_service,
                "trt_vae_decoder_paths",
                return_value=(
                    Path("/fake/decoder.onnx"),
                    Path("/fake/decoder.engine"),
                    Path("/fake/marker"),
                ),
            ),
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(
                gradio_app.model_service,
                "trt_vae_runtime_fingerprint",
                return_value="v4:trt_10.9:sm_89",
            ),
        ):
            # Mismatched marker (e.g. from an older TRT version 243)
            with mock.patch.object(Path, "read_text", return_value="v4:trt_10.8:sm_89"):
                self.assertFalse(_model_service.trt_vae_engine_is_current(models, runtime=gradio_app._runtime_config()))

            # Matching marker but deserialization fails (returns None)
            with (
                mock.patch.object(Path, "read_text", return_value="v4:trt_10.9:sm_89"),
                mock.patch.object(
                    gradio_app.model_service,
                    "is_trt_engine_loadable",
                    return_value=False,
                ),
            ):
                self.assertFalse(_model_service.trt_vae_engine_is_current(models, runtime=gradio_app._runtime_config()))

            # Matching marker and loadable engine
            with (
                mock.patch.object(Path, "read_text", return_value="v4:trt_10.9:sm_89"),
                mock.patch.object(
                    gradio_app.model_service,
                    "is_trt_engine_loadable",
                    return_value=True,
                ),
            ):
                self.assertTrue(_model_service.trt_vae_engine_is_current(models, runtime=gradio_app._runtime_config()))

    def test_gpu_actions_share_the_application_queue(self):
        expected = {
            "compile_trt_video_vae",
            "generate_for_ui",
            "generate_ltx25",
            "generate_music3",
            "generate_qwen_image21",
            "generate_yue2",
            "unload_all_models",
        }
        found = set()
        for event in self.demo.fns.values():
            name = getattr(event.fn, "__name__", "")
            if name in expected:
                found.add(name)
                self.assertEqual(event.concurrency_id, "h3-gpu", name)
                self.assertEqual(event.concurrency_limit, 1, name)
        self.assertEqual(found, expected)

    def test_prompt_writers_use_a_queue_separate_from_model_downloads(self):
        expected = {
            "enhance_h3_prompt",
            "enhance_ltx25_prompt",
            "enhance_music3_prompt",
            "enhance_qwen_image21_prompt",
            "enhance_yue2_prompt",
        }
        found = set()
        for event in self.demo.fns.values():
            name = getattr(event.fn, "__name__", "")
            if name in expected:
                found.add(name)
                self.assertEqual(event.concurrency_id, "h3-prompt", name)
                self.assertEqual(event.concurrency_limit, 4, name)
        self.assertEqual(found, expected)

    def test_only_local_h3_writer_uses_the_gpu_lease(self):
        signature = inspect.signature(gradio_app.PROMPTS.enhance_h3_prompt)
        arguments = [
            None if parameter.default is inspect.Parameter.empty else parameter.default
            for parameter in signature.parameters.values()
        ]
        with (
            mock.patch.object(gradio_app.JOBS, "maintenance") as maintenance,
            mock.patch.object(
                h3_app.prompt_writers.h3,
                "enhance_h3_prompt",
                return_value=("rewritten", "ok"),
            ),
            mock.patch.object(
                gradio_app, "_runtime_config", return_value=mock.sentinel.runtime
            ),
        ):
            for backend in ("OpenAI-compatible", "Gemini"):
                arguments[1] = backend
                self.assertEqual(
                    gradio_app.PROMPTS.enhance_h3_prompt(*arguments), ("rewritten", "ok")
                )
            maintenance.assert_not_called()
            arguments[1] = "Local MiniMax-H3 8B"
            self.assertEqual(
                gradio_app.PROMPTS.enhance_h3_prompt(*arguments), ("rewritten", "ok")
            )
            maintenance.assert_called_once_with("prompt-enhance")

    def test_non_gpu_media_actions_bypass_the_application_queue(self):
        expected = {
            "select_gallery_media",
            "import_gallery_media",
            "confirm",
        }
        found = set()
        for event in self.demo.fns.values():
            name = getattr(event.fn, "__name__", "")
            if name in expected:
                found.add(name)
                self.assertFalse(event.queue, name)
                self.assertNotEqual(event.concurrency_id, "h3-gpu", name)
        self.assertEqual(found, expected)

    def test_catalog_media_refreshes_return_directly_without_queue_streams(self):
        names = {"browse_library", "sync_more"}
        found = set()
        for event in self.demo.fns.values():
            name = getattr(event.fn, "__name__", "")
            if name in names:
                found.add(name)
                self.assertFalse(event.queue, name)
                self.assertFalse(inspect.isgeneratorfunction(event.fn), name)
                self.assertIsNone(event.concurrency_limit, name)
                self.assertNotEqual(event.concurrency_id, "h3-gpu", name)
        self.assertEqual(found, names)

    def test_media_type_change_and_open_return_the_gallery_in_the_first_response(self):
        controls = {
            c.get("props", {}).get("elem_id"): c
            for c in self.config["components"]
            if c.get("props", {}).get("elem_id")
        }
        mode = controls["h3-library-kind"]["id"]
        gallery = controls["generated-video-gallery"]["id"]
        event = next(
            event for event in self.demo.fns.values()
            if getattr(event.fn, "__name__", "") == "browse_library"
        )
        dependency = self.config["dependencies"][event._id]
        self.assertIn(gallery, dependency["outputs"])
        self.assertIsNone(dependency["trigger_after"])
        self.assertEqual(dependency["trigger_mode"], "always_last")
        self.assertIn((mode, "change"), dependency["targets"])
        self.assertEqual(len(dependency["targets"]), 10)
        self.assertTrue(any(trigger == "select" for _, trigger in dependency["targets"]))
        browse_events = [
            d for d in self.config["dependencies"]
            if gallery in d["outputs"] and d["targets"]
            and any(trigger in {"change", "submit", "input", "select"} for _, trigger in d["targets"])
        ]
        self.assertEqual(browse_events, [dependency])

    def test_empty_media_switch_resets_selection_and_returns_its_catalog_page(self):
        from h3_app.gallery_store import AssetInventory

        event = next(
            event for event in self.demo.fns.values()
            if getattr(event.fn, "__name__", "") == "browse_library"
        )
        callback = event.fn
        refresh = inspect.getclosurevars(callback).nonlocals["refresh_page"]
        index = inspect.getclosurevars(refresh).nonlocals["index"]
        with mock.patch.object(index, "inventory", return_value=AssetInventory("Audio", (), (), 0)) as inventory:
            values = callback(
                "Audio", {"query": "missing", "favorite": True}, 48, None,
                gradio_app.gr.EventData(event.inputs[0], {}), "missing", True,
            )
        inventory.assert_called_once_with("Audio", "missing", True, limit=48, engine="", sort="newest")
        self.assertEqual(len(values), 15)
        self.assertEqual(values[0], {"__type__": "update", "visible": False, "value": None})
        self.assertEqual(values[2], {"__type__": "update", "visible": True, "value": None})
        self.assertIsNone(values[3])
        self.assertEqual(values[10:12], ([], []))
        self.assertIn("0 matching assets", values[12])
        self.assertIn("audio files", values[12])
        self.assertEqual(values[13], 0)
        self.assertFalse(values[14]["interactive"])

    def test_shared_media_browse_routes_filter_commits_and_pagination(self):
        from h3_app.gallery_store import AssetInventory

        event = next(
            event for event in self.demo.fns.values()
            if getattr(event.fn, "__name__", "") == "browse_library"
        )
        refresh = inspect.getclosurevars(event.fn).nonlocals["refresh_page"]
        index = inspect.getclosurevars(refresh).nonlocals["index"]
        dependency = self.config["dependencies"][event._id]
        more = next(
            self.demo.blocks[target] for target, _ in dependency["targets"]
            if getattr(self.demo.blocks[target], "value", None) == "Show more"
        )
        filters = {"query": "old", "favorite": False}
        with mock.patch.object(index, "inventory", return_value=AssetInventory("Image", (), (), 100)) as inventory:
            searched = event.fn(
                "Image", filters, 48, None,
                gradio_app.gr.EventData(event.inputs[3], {}), "  cats  ", True,
            )
            inventory.assert_called_once_with("Image", "cats", True, limit=48, engine="", sort="newest")
            self.assertEqual(filters, {"query": "cats", "favorite": True, "engine": "", "sort": "newest", "_mode": "Image"})
            self.assertEqual(searched[:10], (gradio_app.gr.skip(),) * 10)
            self.assertEqual(searched[13], 48)
            self.assertTrue(searched[14]["interactive"])
            inventory.reset_mock()
            expanded = event.fn(
                "Image", filters, 48, None,
                gradio_app.gr.EventData(more, {}), "cats", True,
            )
            inventory.assert_called_once_with("Image", "cats", True, limit=96, engine="", sort="newest")
            self.assertEqual(expanded[13], 96)
            self.assertTrue(expanded[14]["interactive"])

    def test_deferred_media_browse_uses_latest_type_and_filters_despite_old_target(self):
        from h3_app.gallery_store import AssetInventory

        event = next(
            event for event in self.demo.fns.values()
            if getattr(event.fn, "__name__", "") == "browse_library"
        )
        refresh = inspect.getclosurevars(event.fn).nonlocals["refresh_page"]
        index = inspect.getclosurevars(refresh).nonlocals["index"]
        dependency = self.config["dependencies"][event._id]
        more = next(
            self.demo.blocks[target] for target, _ in dependency["targets"]
            if getattr(self.demo.blocks[target], "value", None) == "Show more"
        )
        filters = {"query": "old", "favorite": False, "_mode": "Video"}
        with mock.patch.object(index, "inventory", return_value=AssetInventory("Image", (), (), 100)) as inventory:
            switched = event.fn(
                "Image", filters, 96, None,
                gradio_app.gr.EventData(more, {}), "old", False,
            )
            inventory.assert_called_once_with("Image", "old", False, limit=48, engine="", sort="newest")
            self.assertEqual([update["visible"] for update in switched[:3]], [False, True, False])
            self.assertEqual(switched[7]["choices"], [
                _catalog.SEEDVR2_UPSCALE,
                *_catalog.RELAYVSR_OPTIONS,
                *_catalog.KANDINSKY_IMAGESR_OPTIONS,
                _catalog.LTX25_CQ_IMAGE_ENHANCER,
                _catalog.UNLIMITED_SVG,
            ])
            inventory.reset_mock()
            filtered = event.fn(
                "Image", filters, 96, None,
                gradio_app.gr.EventData(more, {}), "new query", True,
            )
            inventory.assert_called_once_with("Image", "new query", True, limit=48, engine="", sort="newest")
            self.assertEqual(filtered[13], 48)
            inventory.reset_mock()
            replayed = event.fn(
                "Image", filters, 48, None,
                gradio_app.gr.EventData(event.inputs[0], {}), "latest query", False,
            )
            inventory.assert_called_once_with("Image", "latest query", False, limit=48, engine="", sort="newest")
            self.assertEqual(replayed[:10], (gradio_app.gr.skip(),) * 10)

    def test_media_engine_and_sort_filter_and_reset_engine_on_type_switch(self):
        from h3_app.gallery_store import AssetInventory

        event = next(
            event for event in self.demo.fns.values()
            if getattr(event.fn, "__name__", "") == "browse_library"
        )
        refresh = inspect.getclosurevars(event.fn).nonlocals["refresh_page"]
        index = inspect.getclosurevars(refresh).nonlocals["index"]
        filters = {"query": "", "favorite": False, "_mode": "Video"}
        empty = lambda mode, *args, **kwargs: AssetInventory(mode, (), (), 0)
        with mock.patch.object(index, "inventory", side_effect=empty) as inventory:
            event.fn(
                "Video", filters, 48, None,
                gradio_app.gr.EventData(event.inputs[5], {}), "", False, "MiniMax H3", "name",
            )
            inventory.assert_called_once_with("Video", "", False, limit=48, engine="MiniMax H3", sort="name")
            inventory.reset_mock()
            event.fn(
                "Image", filters, 48, None,
                gradio_app.gr.EventData(event.inputs[0], {}), "", False, "MiniMax H3", "name",
            )
            inventory.assert_called_once_with("Image", "", False, limit=48, engine="", sort="name")
            self.assertEqual(filters["engine"], "")

    def test_h3_progressive_section_order(self) -> None:
        by_id = {
            c.get("props", {}).get("elem_id"): c for c in self.config["components"]
        }
        composer = self.find_layout_node(by_id["h3-composer"]["id"])
        preview = self.find_layout_node(by_id["h3-preview"]["id"])
        advanced = self.find_layout_node(by_id["h3-fine-tune"]["id"])

        def descendants(node):
            return {node["id"]} | set().union(
                *(descendants(n) for n in node.get("children", []))
            )

        labels = {
            self.components[i].get("props", {}).get("label")
            for i in descendants(composer)
        }
        self.assertIn("Prompt", labels)
        self.assertIn("Recipe", labels)
        self.assertNotIn("Base model", labels)
        self.assertIn("Seconds", labels)
        self.assertNotIn("Generation progress", labels)
        preview_labels = {
            self.components[i].get("props", {}).get("label")
            for i in descendants(preview)
        }
        self.assertIn("Generation progress", preview_labels)
        composer_children = [
            self.components[node["id"]] for node in composer["children"]
        ]
        enhancer_index = next(
            i
            for i, c in enumerate(composer_children)
            if c.get("props", {}).get("label") == "Prompt writer / enhancer"
        )
        self.assertEqual(
            composer_children[enhancer_index + 1]["props"]["elem_id"],
            "h3-output-settings",
        )
        preview_children = [self.components[node["id"]] for node in preview["children"]]
        summary_index = next(
            i
            for i, component in enumerate(preview_children)
            if "h3-settings-summary"
            in component.get("props", {}).get("elem_classes", [])
        )
        # Actions sit directly under the result so they never cover it.
        self.assertEqual(
            preview_children[summary_index - 1]["props"]["elem_id"],
            "h3-generate-actions",
        )
        action = self.find_layout_node(by_id["h3-generate-actions"]["id"])
        self.assertTrue(
            any(
                self.components[i].get("props", {}).get("label")
                == "Generation progress"
                for i in descendants(action)
            )
        )
        self.assertTrue(descendants(composer).isdisjoint(descendants(advanced)))
        self.assertTrue(descendants(composer).isdisjoint(descendants(preview)))
        self.assertEqual(by_id["h3-output-settings"]["type"], "column")
        self.assertIn(
            "Base model",
            {
                self.components[i].get("props", {}).get("label")
                for i in descendants(advanced)
            },
        )
        tab_labels = [
            self.components[node["id"]]["props"]["label"]
            for node in self.find_layout_node(by_id["h3-settings-tabs"]["id"])["children"]
        ]
        self.assertEqual(tab_labels, [
            "Model & sampling", "Size, seed & canvas", "Prompt writer", "Speed & attention",
            "Memory & decoding", "Upscale & finish", "Input upscaling",
        ])
        # Compose keeps the basics; tuning controls live only in Fine-tune.
        for label in ("Steps", "Seed", "Width", "Attention", "Text encoder", "Prompt writer"):
            self.assertNotIn(label, labels)

    def test_presentation_state_is_pure_and_semantic(self) -> None:
        self.assertTrue(mode_presentation("First / last frame").show_frames)
        self.assertTrue(mode_presentation("Reference media").show_references)
        audio = result_format_presentation("audio")
        self.assertTrue(audio.is_audio)
        self.assertEqual(audio.action_label, "Generate audio")
        blocked = generation_readiness("Text to video", "", None, None)
        self.assertFalse(blocked.ready)
        self.assertIn('role="alert"', blocked.html)
        self.assertIn("write a prompt", blocked.html)
        backend = backend_status_html("<offline>")
        self.assertIn("&lt;offline&gt;", backend)
        self.assertNotIn("<offline>", backend)
        self.assertIn('role="alert"', backend)

        frames = generation_readiness("First / last frame", "A tracking shot", "first.png", None)
        self.assertTrue(frames.ready)
        self.assertIn("Ready to generate", frames.html)
        references = generation_readiness("Reference media", "Match the subject", None, None)
        self.assertFalse(references.ready)
        self.assertIn("add at least one reference", references.html)

    def test_ready_status_never_echoes_private_prompt_text(self) -> None:
        ready = generation_readiness("Text to video", "<script>prompt</script>", None, None)
        self.assertTrue(ready.ready)
        self.assertIn('role="status"', ready.html)
        self.assertNotIn("<script>", ready.html)
        self.assertNotIn("&lt;script&gt;", ready.html)
        self.assertNotIn("prompt</script>", ready.html)

    def test_layout_callbacks_preserve_inactive_control_preferences(self) -> None:
        frames = h3_ui.h3.layout.image_vae_frame_updates(_catalog.SINGLE_FRAME_IMAGE_VAE)
        self.assertFalse(frames["interactive"])
        self.assertNotIn("value", frames)

    def test_refinement_method_has_no_split_controls(self) -> None:
        labels = {
            component.get("props", {}).get("label")
            for component in self.config["components"]
        }
        self.assertIn("High-resolution refinement method", labels)
        for label in (
            "Tile width (pixels)",
            "Tile height (pixels)",
            "Spatial overlap",
            "Overlap fade",
            "Temporal chunk length (frames)",
            "Temporal overlap (frames)",
            "Seam denoise cap",
            "Seam polish",
        ):
            self.assertNotIn(label, labels)
        method = next(
            component
            for component in self.config["components"]
            if component.get("props", {}).get("label")
            == "High-resolution refinement method"
        )
        self.assertEqual(
            [choice[0] for choice in method["props"]["choices"]],
            [_catalog.H3_LATENT_UPSCALE_STANDARD, *_catalog.H3_REGENERATE_MODELS],
        )
        advanced = next(
            dependency
            for dependency in self.config["dependencies"]
            if dependency.get("api_name") == "generate_video_advanced"
        )
        self.assertEqual(
            len(advanced["inputs"]),
            len(inspect.signature(gradio_app.generate).parameters),
        )

    def test_settings_summary_is_compact_disclosure_with_escaped_values(self) -> None:
        summary = gradio_app.H3.compact_settings_summary(
            "Text to video",
            "Original <unsafe>",
            "BF16",
            True,
            True,
            False,
            "Turbo",
            _catalog.LIGHTX2V_8STEP_TURBO,
            5,
            1344,
            768,
            8,
            "simple",
            "SLA",
            "Quality",
            "Spectrum",
            True,
            "Quality (FP32)",
            2,
            "None",
            "unused",
            "unused",
            False,
        )
        self.assertIn('<details class="h3-setup-disclosure">', summary)
        self.assertNotIn("<details open", summary)
        self.assertIn("Execution details", summary)
        self.assertIn('class="h3-setup-metrics"', summary)
        self.assertIn('class="h3-setup-context"', summary)
        self.assertIn("Next run", summary)
        self.assertNotIn("Ready to generate", summary)
        self.assertIn("Acceleration: Off", summary)
        self.assertIn("LightX2V v1.2 / 8-step 768p", summary)
        self.assertIn("Original &lt;unsafe&gt;", summary)
        self.assertNotIn("Original <unsafe>", summary)
        # Fine-tune's tab badges count each recipe change under the tab that holds it.
        changed_tabs = json.loads(
            html.unescape(re.search(r'data-changed-tabs="([^"]*)"', summary).group(1))
        )
        self.assertEqual(changed_tabs.get("Memory & decoding"), 1)
        self.assertLessEqual(
            set(changed_tabs), {label for label, _ in h3_ui.h3.view.SETTINGS_TABS}
        )
        self.assertIn("NVFP4 / AWQ → BF16 · Memory &amp; decoding", summary)

    def test_scoped_setup_css_contract(self) -> None:
        for rule in (
            "@container (max-width: 520px)",
            ".h3-settings-summary",
            ".h3-setup-disclosure",
            ".h3-setup-detail-grid",
            ".h3-setup-metrics",
            ".h3-setup-context",
            "grid-template-columns: repeat(3, minmax(0, 1fr))",
        ):
            self.assertIn(rule, H3_SETUP_CSS)
        self.assertNotIn(".gradio-container", H3_SETUP_CSS)


if __name__ == "__main__":
    unittest.main()
