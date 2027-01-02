"""Ideogram 4.6 Dev request, native ComfyUI graph, queue, and registration contracts."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from h3_app.capabilities import engines_for_task
from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL, QWEN_EDIT_SIZE_MATCH
from h3_app.drama3.serving.server import IMAGE_FAMILIES
from h3_app.errors import H3Error
from h3_app.gallery_store import generated_image_family
from h3_app.generation.ideogram46 import (
    generate_ideogram46,
    resolve_ideogram46_dimensions,
    validate_ideogram46,
)
from h3_app.generation.requests import Ideogram46Request
from h3_app.workflows.ideogram46 import (
    IDEOGRAM46_1M_RESOLUTION_PRESETS,
    IDEOGRAM46_2M_RESOLUTION_PRESETS,
    IDEOGRAM46_4M_RESOLUTION_PRESETS,
    IDEOGRAM46_MAX_PIXELS,
    IDEOGRAM46_MAX_REFERENCES,
    build_ideogram46_graph,
    ideogram46_model_keys,
    validate_ideogram46_inputs,
)
from h3_models import (
    DEFAULT_IDEOGRAM46_MODEL,
    DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    IDEOGRAM46_DMD2_REPO,
    IDEOGRAM46_DMD2_REVISION,
    IDEOGRAM46_MODEL_BF16,
    IDEOGRAM46_MODEL_CHOICES,
    IDEOGRAM46_MODEL_INT8,
    IDEOGRAM46_MODEL_KEYS,
    IDEOGRAM46_REPO,
    IDEOGRAM46_REVISION,
    IDEOGRAM46_TEXT_ENCODER_BF16,
    IDEOGRAM46_TEXT_ENCODER_CHOICES,
    IDEOGRAM46_TEXT_ENCODER_INT8,
    LAZY_OPTIONAL_MODEL_KEYS,
    MODEL_SPECS,
)
from h3_ui.engines.controls import resolution_preset_values
from h3_ui.image_controller import IMAGE_MODELS, reference_limit, reference_tag
from h3_ui.persistence import EXTRA_FIELDS
from h3_ui.system.page import model_family
from h3_workshop import catalog_groups, model_presets


def inputs(graph, kind):
    return [node["inputs"] for node in graph.values() if node["class_type"] == kind]


def source(graph, link):
    return graph[link[0]]


class Ideogram46RequestTests(unittest.TestCase):
    def test_invalid_requests_fail_before_queue_or_downloads(self):
        request = Ideogram46Request("A neon sign reading 'OPEN'")
        for changes, message in (
            ({"prompt": "   "}, "prompt"),
            ({"model_choice": "unknown"}, "model precision"),
            ({"text_encoder_choice": "unknown"}, "text encoder"),
            ({"reference_images": ("a.png",) * (IDEOGRAM46_MAX_REFERENCES + 1)}, "10"),
            ({"steps": 0}, "Steps"),
            ({"steps": 51}, "Steps"),
            ({"steps": True}, "Steps"),
            ({"width": 1000}, "Width"),
            ({"height": 1000}, "Height"),
            ({"edit_size": "Huge"}, "edit output size"),
            ({"magic_prompt": "yes"}, "boolean"),
            ({"snapback": 1}, "boolean"),
            ({"turbo_2step": "yes"}, "boolean"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(H3Error, message):
                validate_ideogram46(replace(request, **changes))
        validate_ideogram46(request)
        validate_ideogram46(replace(request, reference_images=("a.png", "b.png"), magic_prompt=False, snapback=False))
        with self.assertRaisesRegex(ValueError, "Steps|between 1 and 50"):
            validate_ideogram46_inputs(IDEOGRAM46_MODEL_INT8, IDEOGRAM46_TEXT_ENCODER_INT8, "ok", steps=99)

    def test_model_keys_switch_precision_encoder_and_magic_prompt_lora(self):
        self.assertEqual(
            ideogram46_model_keys(IDEOGRAM46_MODEL_INT8, IDEOGRAM46_TEXT_ENCODER_INT8, magic_prompt=True),
            ("ideogram46_int8", "qwen_image21_text_int8", "flux3_vae", "ideogram46_magic_prompt_lora"),
        )
        self.assertEqual(
            ideogram46_model_keys(IDEOGRAM46_MODEL_BF16, IDEOGRAM46_TEXT_ENCODER_BF16, magic_prompt=False),
            ("ideogram46_bf16", "qwen_image21_text_bf16", "flux3_vae"),
        )
        self.assertEqual(
            ideogram46_model_keys(IDEOGRAM46_MODEL_INT8, IDEOGRAM46_TEXT_ENCODER_INT8, magic_prompt=True, turbo_2step=True),
            ("ideogram46_int8", "qwen_image21_text_int8", "flux3_vae", "ideogram46_magic_prompt_lora", "ideogram46_dmd2_2step_lora"),
        )
        self.assertEqual(
            ideogram46_model_keys(IDEOGRAM46_MODEL_INT8, IDEOGRAM46_TEXT_ENCODER_INT8, magic_prompt=False, turbo_2step=True),
            ("ideogram46_int8", "qwen_image21_text_int8", "flux3_vae", "ideogram46_dmd2_2step_lora"),
        )


class Ideogram46GraphTests(unittest.TestCase):
    def test_text_to_image_with_magic_prompt_keeps_encode_on_unlora_clip(self):
        graph = build_ideogram46_graph(
            prompt="poster with exact text 'OPEN'",
            model_choice=IDEOGRAM46_MODEL_BF16,
            text_encoder_choice=IDEOGRAM46_TEXT_ENCODER_INT8,
            width=1440,
            height=1440,
            seed=42,
            steps=12,
            magic_prompt=True,
            snapback=True,
            output_stamp="123",
            output_nonce="abcd",
        )
        classes = {node["class_type"] for node in graph.values()}
        self.assertNotIn("ReferenceMultiLatent", classes)
        self.assertNotIn("Ideogram46Snapback", classes)

        self.assertEqual(inputs(graph, "UNETLoader")[0]["unet_name"], "ideogram_4.6_bf16.safetensors")
        clip_loader, = inputs(graph, "CLIPLoader")
        self.assertEqual((clip_loader["type"], clip_loader["clip_name"]), ("ideogram4", "qwen3vl_8b_int8_convrot.safetensors"))
        self.assertEqual(inputs(graph, "VAELoader")[0]["vae_name"], MODEL_SPECS["flux3_vae"].local_name)

        lora, = inputs(graph, "LoraLoader")
        self.assertEqual(lora["lora_name"], MODEL_SPECS["ideogram46_magic_prompt_lora"].local_name)
        self.assertEqual((lora["strength_model"], lora["strength_clip"]), (0.0, 1.0))

        magic, = inputs(graph, "Ideogram46MagicPrompt")
        self.assertEqual(source(graph, magic["clip"])["class_type"], "LoraLoader")
        self.assertEqual(magic["clip"][1], 1)
        self.assertEqual((magic["width"], magic["height"], magic["seed"], magic["max_length"]), (1440, 1440, 42, 8192))
        self.assertFalse([k for k in magic if k.startswith("images.")])

        encode, = inputs(graph, "CLIPTextEncode")
        self.assertEqual(source(graph, encode["clip"])["class_type"], "CLIPLoader")
        self.assertEqual(source(graph, encode["text"])["class_type"], "Ideogram46MagicPrompt")

        self.assertEqual(inputs(graph, "EmptyFlux2LatentImage")[0], {"width": 1440, "height": 1440, "batch_size": 1})
        self.assertEqual(
            inputs(graph, "Ideogram4Scheduler")[0],
            {"steps": 12, "width": 1440, "height": 1440, "mu": 1.25, "std": 2.25, "alpha": 0.25},
        )
        self.assertEqual(inputs(graph, "KSamplerSelect")[0]["sampler_name"], "euler")
        self.assertEqual(inputs(graph, "SaveImage")[0]["filename_prefix"], "h3/image_staging/ideogram46_123_abcd")

    def test_text_to_image_without_magic_prompt_skips_lora_and_encodes_raw_prompt(self):
        graph = build_ideogram46_graph(
            prompt="exact 'HELLO' sign",
            magic_prompt=False,
            width=1024,
            height=1024,
        )
        classes = {node["class_type"] for node in graph.values()}
        self.assertNotIn("LoraLoader", classes)
        self.assertNotIn("LoraLoaderModelOnly", classes)
        self.assertNotIn("Ideogram46MagicPrompt", classes)
        encode, = inputs(graph, "CLIPTextEncode")
        self.assertEqual(encode["text"], "exact 'HELLO' sign")
        self.assertEqual(source(graph, encode["clip"])["class_type"], "CLIPLoader")

    def test_turbo_2step_applies_dmd2_model_only_lora_and_feeds_guider(self):
        graph = build_ideogram46_graph(
            prompt="owl family in the forest",
            steps=2,
            magic_prompt=True,
            turbo_2step=True,
            width=1024,
            height=1024,
        )
        model_lora, = inputs(graph, "LoraLoaderModelOnly")
        self.assertEqual(model_lora["lora_name"], MODEL_SPECS["ideogram46_dmd2_2step_lora"].local_name)
        self.assertEqual(model_lora["strength_model"], 1.0)
        self.assertEqual(source(graph, model_lora["model"])["class_type"], "UNETLoader")
        guider, = inputs(graph, "BasicGuider")
        self.assertEqual(source(graph, guider["model"])["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(inputs(graph, "Ideogram4Scheduler")[0]["steps"], 2)
        encode, = inputs(graph, "CLIPTextEncode")
        self.assertEqual(source(graph, encode["clip"])["class_type"], "CLIPLoader")

    def test_edit_uses_1indexed_magic_prompt_0indexed_refs_and_snapback(self):
        graph = build_ideogram46_graph(
            prompt="put hat from image 2 on person in image 1",
            reference_images=("a.png", "b.png"),
            width=992,
            height=736,
            magic_prompt=True,
            snapback=True,
        )
        magic, = inputs(graph, "Ideogram46MagicPrompt")
        self.assertEqual(
            [source(graph, magic[f"images.image{i}"])["class_type"] for i in (1, 2)],
            ["LoadImage", "LoadImage"],
        )
        self.assertEqual(
            [source(graph, magic[f"images.image{i}"])["inputs"]["image"] for i in (1, 2)],
            ["a.png", "b.png"],
        )
        self.assertNotIn("images.image0", magic)

        resizes = inputs(graph, "ResizeImageMaskNode")
        self.assertEqual(len(resizes), 2)
        for resize in resizes:
            self.assertEqual(resize["resize_type"], "stretch to multiple")
            self.assertEqual(resize["resize_type.multiple"], 32)
            self.assertEqual(resize["scale_method"], "lanczos")

        refs, = inputs(graph, "ReferenceMultiLatent")
        self.assertEqual(refs["resolution"], "keep resolution")
        self.assertEqual(
            [source(graph, refs[f"images.image{i}"])["class_type"] for i in (0, 1)],
            ["ResizeImageMaskNode", "ResizeImageMaskNode"],
        )
        self.assertNotIn("images.image2", refs)

        snapback, = inputs(graph, "Ideogram46Snapback")
        self.assertEqual(source(graph, snapback["image"])["class_type"], "VAEDecode")
        self.assertEqual(source(graph, snapback["reference"])["inputs"]["image"], "a.png")
        self.assertTrue(snapback["shade_match"])
        self.assertEqual(source(graph, inputs(graph, "SaveImage")[0]["images"])["class_type"], "Ideogram46Snapback")

        no_snap = build_ideogram46_graph(
            prompt="restyle image 1",
            reference_images=("a.png",),
            magic_prompt=False,
            snapback=False,
        )
        self.assertNotIn("Ideogram46Snapback", {node["class_type"] for node in no_snap.values()})
        self.assertEqual(source(no_snap, inputs(no_snap, "SaveImage")[0]["images"])["class_type"], "VAEDecode")


class Ideogram46SizeTests(unittest.TestCase):
    def resolve(self, edit_size, source=(1000, 750), refs=("a.png",), width=1440, height=1440):
        request = Ideogram46Request("edit", reference_images=refs, width=width, height=height, edit_size=edit_size)
        with patch("h3_app.generation.ideogram46.first_reference_dimensions", return_value=source):
            return resolve_ideogram46_dimensions(request)

    def test_edit_dimensions_floor_to_32px_grid_for_snapback(self):
        self.assertEqual(self.resolve(QWEN_EDIT_SIZE_MATCH, refs=()), (1440, 1440))
        self.assertEqual(self.resolve(QWEN_EDIT_SIZE_MATCH, source=(1000, 750)), (992, 736))
        self.assertEqual(self.resolve(QWEN_EDIT_SIZE_MATCH, source=(1440, 1440)), (1440, 1440))
        self.assertEqual(self.resolve(QWEN_EDIT_SIZE_MANUAL, source=(1000, 750), width=1248, height=832), (1248, 832))
        clamped = self.resolve(QWEN_EDIT_SIZE_MATCH, source=(5000, 3000))
        self.assertEqual((clamped[0] % 32, clamped[1] % 32), (0, 0))
        self.assertLessEqual(max(clamped), 4096)
        self.assertLessEqual(clamped[0] * clamped[1], IDEOGRAM46_MAX_PIXELS)

    def test_resolution_presets_are_on_32px_grid_and_valid(self):
        for group in (IDEOGRAM46_1M_RESOLUTION_PRESETS, IDEOGRAM46_2M_RESOLUTION_PRESETS, IDEOGRAM46_4M_RESOLUTION_PRESETS):
            for name in group:
                width, height = resolution_preset_values(name)
                self.assertEqual((width % 32, height % 32), (0, 0), name)
                self.assertLessEqual(max(width, height), 4096, name)
                validate_ideogram46(Ideogram46Request("sign", width=width, height=height))


class Ideogram46QueueAndRegistrationTests(unittest.TestCase):
    def services(self, info):
        execution = SimpleNamespace(
            object_info=lambda: info,
            submit_prompt=Mock(return_value="job"),
            poll_comfy_progress=lambda *args: iter(()),
            wait_for_history=lambda *args: {},
        )
        return SimpleNamespace(
            models=Mock(),
            execution=execution,
            media=SimpleNamespace(resolve_image_outputs=lambda *args: [Path("ideogram46_result.png")]),
        )

    def full_info(self):
        info = {
            name: {}
            for name in (
                "UNETLoader",
                "VAELoader",
                "LoadImage",
                "LoraLoader",
                "LoraLoaderModelOnly",
                "Ideogram46MagicPrompt",
                "CLIPTextEncode",
                "EmptyFlux2LatentImage",
                "ResizeImageMaskNode",
                "ReferenceMultiLatent",
                "Ideogram4Scheduler",
                "ManualSigmas",
                "RandomNoise",
                "BasicGuider",
                "KSamplerSelect",
                "SamplerCustomAdvanced",
                "VAEDecode",
                "Ideogram46Snapback",
                "SaveImage",
            )
        }
        info["CLIPLoader"] = {"input": {"required": {"type": [["flux3", "fibo2", "ideogram4"]]}}}
        return info

    def test_queue_downloads_weights_and_records_snapshot(self):
        request = Ideogram46Request(
            "change logo",
            model_choice=IDEOGRAM46_MODEL_INT8,
            text_encoder_choice=IDEOGRAM46_TEXT_ENCODER_INT8,
            reference_images=("base.png",),
            seed=9,
            steps=12,
            magic_prompt=True,
            snapback=True,
        )
        services = self.services(self.full_info())
        with (
            patch("h3_app.generation.ideogram46.first_reference_dimensions", return_value=(1000, 750)),
            patch("h3_app.generation.image_jobs.write_snapshot") as snapshot,
        ):
            updates = list(generate_ideogram46(request, services, SimpleNamespace(input_dir=None)))
        self.assertIn("Ideogram 4.6 Dev complete", updates[-1].status)
        self.assertTrue(any("992×736" in update.status for update in updates))
        services.models.ensure_model_keys.assert_called_once_with(
            ("ideogram46_int8", "qwen_image21_text_int8", "flux3_vae", "ideogram46_magic_prompt_lora")
        )
        settings = snapshot.call_args.args[1]["settings"]
        self.assertEqual(
            (settings["seed"], settings["reference_count"], settings["magic_prompt"], settings["snapback"], settings["turbo_2step"]),
            (9, 1, True, True, False),
        )
        self.assertEqual(settings["text_encoder"], "qwen3vl_8b_int8_convrot.safetensors")

    def test_queue_downloads_dmd2_lora_when_turbo_2step_enabled(self):
        request = Ideogram46Request("owl poster", steps=2, magic_prompt=False, turbo_2step=True)
        services = self.services(self.full_info())
        with patch("h3_app.generation.image_jobs.write_snapshot") as snapshot:
            updates = list(generate_ideogram46(request, services, SimpleNamespace(input_dir=None)))
        self.assertIn("Ideogram 4.6 Dev complete", updates[-1].status)
        services.models.ensure_model_keys.assert_called_once_with(
            (
                IDEOGRAM46_MODEL_CHOICES[DEFAULT_IDEOGRAM46_MODEL],
                IDEOGRAM46_TEXT_ENCODER_CHOICES[DEFAULT_IDEOGRAM46_TEXT_ENCODER],
                "flux3_vae",
                "ideogram46_dmd2_2step_lora",
            )
        )
        self.assertTrue(snapshot.call_args.args[1]["settings"]["turbo_2step"])

    def test_three_step_schedule_and_lazy_adapter(self):
        graph = build_ideogram46_graph(prompt="owl", turbo_3step=True, magic_prompt=True)
        adapter, = inputs(graph, "LoraLoaderModelOnly")
        self.assertEqual(adapter["lora_name"], MODEL_SPECS["ideogram46_edmd_3step_lora"].local_name)
        self.assertEqual(adapter["strength_model"], 1.0)
        self.assertEqual(inputs(graph, "ManualSigmas")[0]["sigmas"], "0.9999, 0.9376, 0.5, 0.0")
        self.assertEqual(inputs(graph, "Ideogram4Scheduler"), [])
        with self.assertRaisesRegex(ValueError, "only one"):
            build_ideogram46_graph(prompt="owl", turbo_2step=True, turbo_3step=True)
        services = self.services(self.full_info())
        request = Ideogram46Request("owl", turbo_3step=True, magic_prompt=False)
        with patch("h3_app.generation.image_jobs.write_snapshot") as snapshot:
            list(generate_ideogram46(request, services, SimpleNamespace(input_dir=None)))
        keys = services.models.ensure_model_keys.call_args.args[0]
        self.assertIn("ideogram46_edmd_3step_lora", keys)
        self.assertNotIn("ideogram46_dmd2_2step_lora", keys)
        self.assertEqual(snapshot.call_args.args[1]["settings"]["steps"], 3)

    def test_backend_without_native_ideogram46_is_refused(self):
        request = Ideogram46Request("a poster")
        info = self.full_info()
        info.pop("Ideogram4Scheduler")
        services = self.services(info)
        updates = list(generate_ideogram46(request, services, SimpleNamespace(input_dir=None)))
        self.assertIn("Ideogram4Scheduler", updates[-1].status)
        services.execution.submit_prompt.assert_not_called()
        services.models.ensure_model_keys.assert_not_called()

        info = self.full_info()
        info["CLIPLoader"] = {"input": {"required": {"type": [["flux3", "fibo2"]]}}}
        services = self.services(info)
        updates = list(generate_ideogram46(request, services, SimpleNamespace(input_dir=None)))
        self.assertIn("Ideogram 4.6 text encoder", updates[-1].status)
        services.execution.submit_prompt.assert_not_called()

    def test_catalog_capabilities_workshop_and_system_registrations(self):
        for key in IDEOGRAM46_MODEL_KEYS:
            self.assertIn(key, LAZY_OPTIONAL_MODEL_KEYS)
        for key in ("ideogram46_bf16", "ideogram46_int8", "ideogram46_magic_prompt_lora"):
            spec = MODEL_SPECS[key]
            self.assertEqual((spec.repo_id, spec.revision), (IDEOGRAM46_REPO, IDEOGRAM46_REVISION))
        dmd2 = MODEL_SPECS["ideogram46_dmd2_2step_lora"]
        self.assertEqual((dmd2.repo_id, dmd2.revision), (IDEOGRAM46_DMD2_REPO, IDEOGRAM46_DMD2_REVISION))
        self.assertEqual(dmd2.expected_sha256, "da3ca8f565a96e2c4d94346a4f7185c41089b8da043174caef8583385201f721")
        self.assertIn("ideogram46", IMAGE_MODELS)
        self.assertEqual(reference_limit("ideogram46"), 10)
        self.assertEqual(reference_tag("ideogram46", 1, 2), "image 1")
        self.assertIn("ideogram46", {engine.id for engine in engines_for_task("Image")})
        self.assertIn("ideogram46", IMAGE_FAMILIES)
        runtime = SimpleNamespace(output_dir=Path("/tmp/h3-out"), outputs_dir=Path("/tmp/h3-outputs"))
        self.assertEqual(
            generated_image_family(Path("/tmp/h3-out/h3/image_staging/ideogram46_1_abc_00001_.png"), runtime=runtime),
            "Ideogram 4.6 Dev",
        )
        self.assertEqual(model_family("ideogram46_int8"), "Ideogram 4.6 Dev")
        self.assertIn("ideogram46", EXTRA_FIELDS)
        self.assertIn("Ideogram 4.6 Dev", catalog_groups())
        self.assertIn("Ideogram 4.6 Dev defaults", model_presets())
        self.assertEqual(
            model_presets()["Ideogram 4.6 Dev defaults"],
            (
                IDEOGRAM46_MODEL_CHOICES[DEFAULT_IDEOGRAM46_MODEL],
                IDEOGRAM46_TEXT_ENCODER_CHOICES[DEFAULT_IDEOGRAM46_TEXT_ENCODER],
                "flux3_vae",
                "ideogram46_magic_prompt_lora",
            ),
        )


if __name__ == "__main__":
    unittest.main()
