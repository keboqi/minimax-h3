"""Ming-Image 0.2 Design and Nemotron-Labs-Image-30B-A3B workflow, queue, and UI contracts."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from h3_app.errors import H3Error
from h3_app.generation.ming_image import generate_ming_image, validate_ming_image
from h3_app.generation.nemotron_image import generate_nemotron_image, validate_nemotron_image
from h3_app.generation.requests import MingImageRequest, NemotronImageRequest
from h3_app.workflows.ming_image import (
    MING_IMAGE_1K_RESOLUTION_PRESETS,
    MING_IMAGE_2K_RESOLUTION_PRESETS,
    build_ming_image_graph,
    ming_image_model_keys,
)
from h3_app.workflows.nemotron_image import (
    NEMOTRON_IMAGE_RECOMMENDED_PRESETS,
    build_nemotron_image_graph,
    nemotron_image_model_keys,
)
from h3_models import (
    LAZY_OPTIONAL_MODEL_KEYS,
    MING_IMAGE_MODEL_INT8,
    MING_IMAGE_MODEL_KEYS,
    MING_IMAGE_REPO,
    MODEL_SPECS,
    NEMOTRON_IMAGE_MODEL_KEYS,
    NEMOTRON_IMAGE_MODEL_W4A8,
    NEMOTRON_IMAGE_REPO,
)
from h3_ui.engines.controls import resolution_preset_values
from h3_ui.image_controller import GENERATE_ONLY_IMAGE_MODELS, IMAGE_MODELS, draft_issue, image_mode, reference_limit


def inputs(graph, kind):
    return [node["inputs"] for node in graph.values() if node["class_type"] == kind]


def source(graph, link):
    return graph[link[0]]


class MingImageTests(unittest.TestCase):
    def test_invalid_requests_fail_before_queue_or_downloads(self):
        request = MingImageRequest("Minimalist SaaS hero landing page")
        for changes, message in (
            ({"prompt": " "}, "prompt"),
            ({"model_choice": "FP4"}, "precision"),
            ({"text_encoder_choice": "BF16"}, "text encoder"),
            ({"width": 1000}, "Width"),
            ({"height": 2400}, "Height"),
            ({"steps": 0}, "Steps"),
            ({"steps": 60}, "Steps"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(H3Error, message):
                validate_ming_image(replace(request, **changes))
        validate_ming_image(request)

    def test_graph_uses_native_comfy_nodes_and_expected_weights(self):
        graph = build_ming_image_graph(
            prompt="Swiss editorial poster",
            model_choice=MING_IMAGE_MODEL_INT8,
            text_encoder_choice="W4A8 (lower VRAM)",
            width=2048,
            height=1536,
            seed=42,
            steps=12,
            output_stamp="100",
            output_nonce="ming",
        )
        self.assertEqual(inputs(graph, "UNETLoader")[0]["unet_name"], "ming_image_0.2_design_int8_convrot.safetensors")
        clip, = inputs(graph, "CLIPLoader")
        self.assertEqual((clip["type"], clip["clip_name"]),
                         ("qwen_image", "ming_image_0.2_ling_mini_2.0_w4a8.safetensors"))
        self.assertEqual(inputs(graph, "VAELoader")[0]["vae_name"], "ming_image_vae_bf16.safetensors")
        sampling, = inputs(graph, "ModelSamplingFlux")
        self.assertEqual((sampling["max_shift"], sampling["base_shift"], sampling["width"], sampling["height"]),
                         (1.15, 0.5, 2048, 1536))
        sched, = inputs(graph, "BasicScheduler")
        self.assertEqual((sched["scheduler"], sched["steps"], sched["denoise"]), ("simple", 12, 1.0))
        self.assertEqual(inputs(graph, "KSamplerSelect")[0]["sampler_name"], "euler")
        self.assertEqual(inputs(graph, "RandomNoise")[0]["noise_seed"], 42)
        self.assertEqual(inputs(graph, "SaveImage")[0]["filename_prefix"], "h3/image_staging/ming_image_100_ming")

    def test_model_keys_and_presets_are_valid(self):
        self.assertEqual(
            ming_image_model_keys(),
            ("ming_image_02_bf16", "ming_image_02_text_int8", "ming_image_vae"),
        )
        for key in MING_IMAGE_MODEL_KEYS:
            self.assertIn(key, LAZY_OPTIONAL_MODEL_KEYS)
            self.assertEqual(MODEL_SPECS[key].repo_id, MING_IMAGE_REPO)
            self.assertEqual(len(MODEL_SPECS[key].expected_sha256), 64)
        for name in (*MING_IMAGE_1K_RESOLUTION_PRESETS, *MING_IMAGE_2K_RESOLUTION_PRESETS):
            width, height = resolution_preset_values(name)
            self.assertEqual((width % 16, height % 16), (0, 0), name)
            validate_ming_image(MingImageRequest("poster", width=width, height=height))

    def test_queue_ensures_weights_and_checks_qwen_image_clip(self):
        info = {name: {} for name in (
            "UNETLoader", "ModelSamplingFlux", "VAELoader", "CLIPTextEncode", "EmptyLatentImage",
            "RandomNoise", "BasicGuider", "KSamplerSelect", "BasicScheduler", "SamplerCustomAdvanced",
            "VAEDecode", "SaveImage",
        )}
        info["CLIPLoader"] = {"input": {"required": {"type": [["qwen_image"]]}}}
        execution = SimpleNamespace(
            object_info=lambda: info, submit_prompt=Mock(return_value="job-ming"),
            poll_comfy_progress=lambda *args: iter(()), wait_for_history=lambda *args: {},
        )
        services = SimpleNamespace(models=Mock(), execution=execution, media=SimpleNamespace(
            resolve_image_outputs=lambda *args: [Path("ming_image_out.png")]))
        with patch("h3_app.generation.image_jobs.write_snapshot") as snapshot:
            updates = list(generate_ming_image(MingImageRequest("poster", seed=7), services, SimpleNamespace()))
        services.models.ensure_model_keys.assert_called_once_with(
            ("ming_image_02_bf16", "ming_image_02_text_int8", "ming_image_vae"),
        )
        self.assertEqual(updates[-1][0], ["ming_image_out.png"])
        snapshot.assert_called_once()


class NemotronImageTests(unittest.TestCase):
    def test_invalid_requests_fail_before_queue_or_downloads(self):
        request = NemotronImageRequest("Glass perfume bottle on wet black slate")
        for changes, message in (
            ({"prompt": " "}, "prompt"),
            ({"model_choice": "NVFP4"}, "checkpoint"),
            ({"width": 1000}, "Width"),
            ({"height": 2400}, "Height"),
            ({"temperature": 2.5}, "temperature"),
            ({"temperature": float("nan")}, "temperature"),
            ({"top_p": 1.2}, "top-p"),
            ({"top_p": float("nan")}, "top-p"),
            ({"top_k": -1}, "Top-K"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(H3Error, message):
                validate_nemotron_image(replace(request, **changes))
        validate_nemotron_image(request)

    def test_graph_wires_nemotron_nodes_and_stock_vae_decode(self):
        graph = build_nemotron_image_graph(
            prompt="Astronaut in a wheat field",
            model_choice=NEMOTRON_IMAGE_MODEL_W4A8,
            width=1248,
            height=832,
            seed=99,
            temperature=0.85,
            top_p=0.95,
            top_k=50,
            output_stamp="200",
            output_nonce="nemo",
        )
        loader, = inputs(graph, "NemotronImageLoader")
        self.assertEqual(
            (loader["model_name"], loader["experts"], loader["engine"]),
            ("nemotron_labs_image_30b_a3b_w4a8_int8dense.safetensors", "auto", "auto"),
        )
        decoder, = inputs(graph, "NemotronImageDecoderLoader")
        self.assertEqual(decoder["vae_name"], "nemotron_labs_image_tokenizer_bf16.safetensors")
        gen, = inputs(graph, "NemotronImageGenerate")
        self.assertEqual(
            (gen["width"], gen["height"], gen["seed"], gen["batch_size"], gen["temperature"], gen["top_p"], gen["top_k"]),
            (1248, 832, 99, 1, 0.85, 0.95, 50),
        )
        self.assertEqual(source(graph, gen["model"])["class_type"], "NemotronImageLoader")
        self.assertEqual(source(graph, gen["vae"])["class_type"], "NemotronImageDecoderLoader")
        decode, = inputs(graph, "VAEDecode")
        self.assertEqual(source(graph, decode["samples"])["class_type"], "NemotronImageGenerate")
        self.assertEqual(source(graph, decode["vae"])["class_type"], "NemotronImageDecoderLoader")
        self.assertEqual(inputs(graph, "SaveImage")[0]["filename_prefix"], "h3/image_staging/nemotron_image_200_nemo")

    def test_model_keys_and_presets_are_valid(self):
        self.assertEqual(nemotron_image_model_keys(), ("nemotron_image_int8", "nemotron_image_vae"))
        for key in NEMOTRON_IMAGE_MODEL_KEYS:
            self.assertIn(key, LAZY_OPTIONAL_MODEL_KEYS)
            self.assertEqual(MODEL_SPECS[key].repo_id, NEMOTRON_IMAGE_REPO)
            self.assertEqual(len(MODEL_SPECS[key].expected_sha256), 64)
        for name in NEMOTRON_IMAGE_RECOMMENDED_PRESETS:
            width, height = resolution_preset_values(name)
            self.assertEqual((width % 16, height % 16), (0, 0), name)
            validate_nemotron_image(NemotronImageRequest("scene", width=width, height=height))

    def test_queue_skips_cliploader_check_and_downloads_weights(self):
        info = {name: {} for name in (
            "NemotronImageLoader", "NemotronImageDecoderLoader", "NemotronImageGenerate", "VAEDecode", "SaveImage",
        )}
        execution = SimpleNamespace(
            object_info=lambda: info, submit_prompt=Mock(return_value="job-nemo"),
            poll_comfy_progress=lambda *args: iter(()), wait_for_history=lambda *args: {},
        )
        services = SimpleNamespace(models=Mock(), execution=execution, media=SimpleNamespace(
            resolve_image_outputs=lambda *args: [Path("nemotron_image_out.png")]))
        with patch("h3_app.generation.image_jobs.write_snapshot") as snapshot:
            updates = list(generate_nemotron_image(NemotronImageRequest("scene", seed=11), services, SimpleNamespace()))
        services.models.ensure_model_keys.assert_called_once_with(("nemotron_image_int8", "nemotron_image_vae"))
        self.assertEqual(updates[-1][0], ["nemotron_image_out.png"])
        snapshot.assert_called_once()


class SharedImageControllerTests(unittest.TestCase):
    def test_both_engines_are_registered_as_generate_only_image_models(self):
        for engine in ("ming_image", "nemotron_image"):
            self.assertIn(engine, IMAGE_MODELS)
            self.assertIn(engine, GENERATE_ONLY_IMAGE_MODELS)
            self.assertEqual(image_mode(engine, "Image edit"), "Text to image")
            self.assertEqual(reference_limit(engine), 0)
            self.assertIn("generation only", draft_issue(engine, "Image edit", "a scene", ["a.png"]))
            self.assertEqual(draft_issue(engine, "Text to image", "a scene", []), "")


if __name__ == "__main__":
    unittest.main()
