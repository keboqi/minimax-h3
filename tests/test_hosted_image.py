import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from h3_app.errors import H3Error
from h3_app.gpt_image import GptImageEndpoint
from h3_app.hosted_image import GEMINI_NANO_BANANA_3, MAI_IMAGE, NANO_BANANA, hosted_image_dimensions
from h3_app.generation.hosted_image import _gemini_image, _mai_image, generate_hosted_image


class HostedImageTests(unittest.TestCase):
    def test_gemini_reads_final_image_and_requests_native_tier(self):
        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        response = MagicMock(status_code=200, ok=True)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"thought": True, "inlineData": {"data": base64.b64encode(b"preview").decode()}},
            {"inlineData": {"data": base64.b64encode(b"final").decode()}},
        ]}}]}
        with patch("h3_app.generation.hosted_image.requests.post", return_value=response) as post:
            data = _gemini_image(endpoint, "gemini-nano-banana-2.1", "edit", "4K",
                                 [("reference.png", b"reference", "image/png")], aspect_ratio="9:16")
        self.assertEqual(data, b"final")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["generationConfig"]["imageConfig"]["imageSize"], "4K")
        self.assertEqual(body["generationConfig"]["imageConfig"]["aspectRatio"], "9:16")
        self.assertEqual(body["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png")
        self.assertEqual(post.call_args.kwargs["headers"]["x-goog-api-key"], "key")

    def test_mai_gateway_uses_openai_image_operations_and_disables_sdk_retries(self):
        endpoint = GptImageEndpoint("primary", "https://gateway.example/v1", "key")
        result = SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(b"image").decode())])
        references = [("first.png", b"a", "image/png"), ("second.png", b"b", "image/png")]
        with patch("openai.OpenAI") as client_type:
            images = client_type.return_value.__enter__.return_value.images
            images.generate.return_value = images.edit.return_value = result
            model = "MAI-Image-2.7-Flash"
            self.assertEqual(_mai_image(endpoint, model, "create", "1K", []), b"image")
            self.assertEqual(_mai_image(endpoint, model, "edit", "2K", references, aspect_ratio="16:9"), b"image")
        images.generate.assert_called_once_with(model=model, prompt="create", size="1024x1024", n=1)
        images.edit.assert_called_once_with(model=model, prompt="edit", size="2720x1536", n=1, image=references)
        self.assertEqual(client_type.call_args.kwargs, {"base_url": endpoint.url, "api_key": "key",
                                                        "timeout": 600, "max_retries": 0})

    def test_mai_foundry_uses_dimensions_for_generation_and_framing_for_edits(self):
        endpoint = GptImageEndpoint("primary", "https://gateway.example/mai/v1", "key")
        model = "MAI-Image-2.7"
        response = MagicMock()
        response.json.return_value = {"data": [{"b64_json": base64.b64encode(b"image").decode()}]}
        references = [("reference.png", b"reference", "image/png")]
        with patch("h3_app.generation.hosted_image.requests.post", return_value=response) as post:
            _mai_image(endpoint, model, "create", "1K", [], aspect_ratio="3:4")
            self.assertEqual(post.call_args.kwargs["json"], {
                "model": model, "prompt": "create", "width": 864, "height": 1152,
            })
            _mai_image(endpoint, model, "edit", "2K", references, aspect_ratio="9:16")
            fields = post.call_args.kwargs["data"]
            self.assertEqual(set(fields), {"model", "prompt"})
            self.assertIn("9:16", fields["prompt"])
            self.assertEqual(post.call_args.kwargs["files"], [("image", references[0])])

    def test_image_job_uses_provider_quota_and_keeps_provider_output_dimensions(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buffer, format="PNG")
        endpoint = GptImageEndpoint("test", "https://image.example", "key")
        cases = ((NANO_BANANA, "gemini-3.1-flash-lite-image", "_gemini_image", "1K"),
                 (NANO_BANANA, "gemini-nano-banana-2.1", "_gemini_image", "4K"),
                 (MAI_IMAGE, "MAI-Image-2.7-Flash", "_mai_image", "2K"),
                 (MAI_IMAGE, "MAI-Image-2.7", "_mai_image", "2K"))
        with TemporaryDirectory() as directory, patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint):
            root = Path(directory)
            with patch("h3_app.generation.hosted_image.RATE_LIMITERS") as limiters:
                limiter = limiters.__getitem__.return_value
                for engine, model, method, requested in cases:
                    with self.subTest(engine=engine, model=model):
                        with patch(f"h3_app.generation.hosted_image.{method}", return_value=buffer.getvalue()) as call:
                            updates = list(generate_hosted_image(engine, model, requested, 1, "test", [],
                                                                 SimpleNamespace(output_dir=root)))
                        call.assert_called_once_with(endpoint, model, "test", requested, [], aspect_ratio="1:1")
                        self.assertEqual(limiter.acquire.call_args.args, (endpoint.url, engine))
                        self.assertEqual(limiter.acquire.call_args.kwargs["api_key"], endpoint.api_key)
                        with Image.open(updates[-1][0][0]) as image:
                            self.assertEqual(image.size, (64, 48))

    def test_unsupported_sizes_are_rejected_before_an_api_call(self):
        for engine, model, tier in (
            (NANO_BANANA, "gemini-3.1-flash-lite-image", "2K"),
            (MAI_IMAGE, "MAI-Image-2.7-Flash", "4K"),
            (MAI_IMAGE, "MAI-Image-2.7", "4K"),
        ):
            with self.subTest(model=model), self.assertRaisesRegex(H3Error, "native output sizes"):
                list(generate_hosted_image(engine, model, tier, 1, "test", [], None))

    def test_foundry_error_surfaces_api_message(self):
        endpoint = GptImageEndpoint("primary", "https://gateway.example/mai/v1", "key")
        response = MagicMock(status_code=400, ok=False)
        response.json.return_value = {"error": {"message": "unsupported edit size"}}
        with patch("h3_app.generation.hosted_image.requests.post", return_value=response):
            with self.assertRaisesRegex(H3Error, "unsupported edit size"):
                _mai_image(endpoint, "MAI-Image-2.7", "create", "1K", [])

    def test_mai_endpoint_maps_azure_foundry_openai_path_to_mai(self):
        from h3_app.hosted_image import hosted_image_endpoint

        env = {"GPT_IMAGE_API_URL": "https://demo.services.ai.azure.com/openai/v1", "GPT_IMAGE_API_KEY": "k"}
        with patch.dict("os.environ", env, clear=False):
            self.assertEqual(hosted_image_endpoint(MAI_IMAGE).url, "https://demo.services.ai.azure.com/mai/v1")
        env["GPT_IMAGE_API_URL"] = "https://gateway.example/openai/v1"
        with patch.dict("os.environ", env, clear=False):
            self.assertEqual(hosted_image_endpoint(MAI_IMAGE).url, "https://gateway.example/openai/v1")

    def test_failed_batch_request_reports_failure_and_exhausted_429_is_formatted(self):
        import requests as req

        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        response = MagicMock(status_code=429, ok=False, headers={"retry-after": "1"})
        response.json.return_value = {"error": {"message": "quota exceeded"}}
        response.raise_for_status.side_effect = req.HTTPError("429 Too Many Requests", response=response)
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS") as limiters, \
                patch("h3_app.generation.hosted_image.requests.post", return_value=response):
            updates = list(generate_hosted_image(
                NANO_BANANA, "gemini-nano-banana-2.1", "1K", 1, "test", [], SimpleNamespace(output_dir=Path(directory)),
            ))
            self.assertEqual(limiters.__getitem__.return_value.defer.call_count, 3)
        messages = [update.status for update in updates]
        self.assertFalse(any("Completed" in message for message in messages), messages)
        self.assertTrue(any("failed:" in message and "quota exceeded" in message for message in messages), messages)
        self.assertIn("quota exceeded", messages[-1])

    def test_cancelled_hosted_image_job_records_failure(self):
        from h3_app.jobs import JobCancelled

        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS"), \
                patch("h3_app.generation.hosted_image._gemini_image", side_effect=JobCancelled("stopped")), \
                patch("h3_app.generation.hosted_image.record_failure") as record:
            with self.assertRaises(JobCancelled):
                list(generate_hosted_image(
                    NANO_BANANA, "gemini-nano-banana-2.1", "1K", 1, "test", [],
                    SimpleNamespace(output_dir=Path(directory)),
                ))
        record.assert_called_once()

    def test_nano_banana_3_transparency_thinking_grounding_and_8k(self):
        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        rgba_buf = io.BytesIO()
        Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(rgba_buf, format="PNG")
        response = MagicMock(status_code=200, ok=True)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(rgba_buf.getvalue()).decode()}},
        ]}}]}
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS"), \
                patch("h3_app.generation.hosted_image.requests.post", return_value=response) as post:
            updates = list(generate_hosted_image(
                NANO_BANANA, GEMINI_NANO_BANANA_3, "8K", 1, "glass compass icon", [],
                SimpleNamespace(output_dir=Path(directory)),
                aspect_ratio="16:9", background="transparent", thinking_level="high", grounding="web_image",
            ))
            output_path = updates[-1][0][0]
            with Image.open(output_path) as saved:
                self.assertEqual(saved.mode, "RGBA")
                self.assertEqual(saved.getpixel((0, 0)), (255, 0, 0, 128))
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["generationConfig"]["responseModalities"], ["TEXT", "IMAGE"])
        self.assertEqual(body["generationConfig"]["imageConfig"], {
            "aspectRatio": "16:9", "imageSize": "8K", "background": "TRANSPARENT",
        })
        self.assertEqual(body["generationConfig"]["thinkingConfig"], {"thinkingLevel": "HIGH"})
        self.assertEqual(body["tools"], [{"googleSearch": {"searchTypes": {"webSearch": {}, "imageSearch": {}}}}])
        self.assertEqual(hosted_image_dimensions(NANO_BANANA, "8K", "16:9", model=GEMINI_NANO_BANANA_3), (10880, 6120))

    def test_nano_banana_3_direct_upscale_omits_prompt_aspect_tools_and_saves_all(self):
        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        out_a, out_b = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (64, 48), "red").save(out_a, format="PNG")
        Image.new("RGB", (48, 64), "blue").save(out_b, format="PNG")
        response = MagicMock(status_code=200, ok=True)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(out_a.getvalue()).decode()}},
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(out_b.getvalue()).decode()}},
        ]}}]}
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS"), \
                patch("h3_app.generation.hosted_image.requests.post", return_value=response) as post:
            root = Path(directory)
            ref1, ref2 = root / "in1.png", root / "in2.png"
            Image.new("RGB", (16, 12), "red").save(ref1)
            Image.new("RGB", (12, 16), "blue").save(ref2)
            with self.assertRaisesRegex(H3Error, "Direct upscale supports"):
                list(generate_hosted_image(
                    NANO_BANANA, GEMINI_NANO_BANANA_3, "1K", 1, "", [str(ref1)],
                    SimpleNamespace(output_dir=root), task="upscale",
                ))
            with self.assertRaisesRegex(H3Error, "1 to 14 reference"):
                list(generate_hosted_image(
                    NANO_BANANA, GEMINI_NANO_BANANA_3, "4K", 1, "", [],
                    SimpleNamespace(output_dir=root), task="upscale",
                ))
            updates = list(generate_hosted_image(
                NANO_BANANA, GEMINI_NANO_BANANA_3, "4K", 1, "ignored prompt", [str(ref1), str(ref2)],
                SimpleNamespace(output_dir=root), aspect_ratio="16:9",
                task="upscale", background="transparent", thinking_level="high", grounding="web",
            ))
            paths = updates[-1][0]
            self.assertEqual(len(paths), 2)
            with Image.open(paths[0]) as first, Image.open(paths[1]) as second:
                self.assertEqual((first.size, second.size), ((64, 48), (48, 64)))
        body = post.call_args.kwargs["json"]
        self.assertNotIn("tools", body)
        self.assertNotIn("thinkingConfig", body["generationConfig"])
        self.assertEqual(body["generationConfig"]["imageConfig"], {"task": "UPSCALE", "imageSize": "4K"})
        self.assertTrue(all("inlineData" in part and "text" not in part for part in body["contents"][0]["parts"]))

    def test_nano_banana_3_svg_layering_saves_png_preview_and_svg(self):
        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        png_buf = io.BytesIO()
        Image.new("RGB", (32, 48), "navy").save(png_buf, format="PNG")
        svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg"><text>PARIS JAZZ</text></svg>'
        response = MagicMock(status_code=200, ok=True)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "image/svg+xml", "data": base64.b64encode(svg_bytes).decode()}},
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png_buf.getvalue()).decode()}},
        ]}}]}
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS"), \
                patch("h3_app.generation.hosted_image.requests.post", return_value=response) as post:
            updates = list(generate_hosted_image(
                NANO_BANANA, GEMINI_NANO_BANANA_3, "2K", 1, "Jazz poster", [],
                SimpleNamespace(output_dir=Path(directory)), aspect_ratio="3:4",
                task="svg_layering", thinking_level="medium", grounding="web_image",
            ))
            paths = updates[-1][0]
            self.assertEqual(len(paths), 2)
            self.assertTrue(paths[0].endswith(".png"))
            self.assertTrue(paths[1].endswith(".svg"))
            self.assertEqual(Path(paths[1]).read_bytes(), svg_bytes)
        body = post.call_args.kwargs["json"]
        self.assertNotIn("tools", body)
        self.assertEqual(body["generationConfig"]["responseModalities"], ["TEXT", "IMAGE"])
        self.assertEqual(body["generationConfig"]["imageConfig"]["task"], "SVG_LAYERING")

    def test_nano_banana_3_hard_mask_validates_and_tags_metadata(self):
        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        out_buf = io.BytesIO()
        Image.new("RGB", (64, 64), "green").save(out_buf, format="PNG")
        response = MagicMock(status_code=200, ok=True)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(out_buf.getvalue()).decode()}},
        ]}}]}
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS"), \
                patch("h3_app.generation.hosted_image.requests.post", return_value=response) as post:
            root = Path(directory)
            base_img = root / "base.png"
            mask_jpg = root / "mask.jpg"
            mask_wrong_size = root / "mask_small.png"
            mask_black = root / "mask_black.png"
            mask_ok = root / "mask_ok.png"
            Image.new("RGB", (64, 64), "blue").save(base_img)
            Image.new("RGB", (64, 64), "white").save(mask_jpg, format="JPEG")
            Image.new("L", (32, 32), 255).save(mask_wrong_size)
            Image.new("L", (64, 64), 0).save(mask_black)
            mask = Image.new("L", (64, 64), 0)
            mask.putpixel((10, 10), 255)
            mask.save(mask_ok)

            with self.assertRaisesRegex(H3Error, "lossless PNG mask"):
                list(generate_hosted_image(NANO_BANANA, GEMINI_NANO_BANANA_3, "2K", 1, "edit",
                                           [str(base_img), str(mask_jpg)], SimpleNamespace(output_dir=root), task="hard_mask"))
            with self.assertRaisesRegex(H3Error, "match Image 1"):
                list(generate_hosted_image(NANO_BANANA, GEMINI_NANO_BANANA_3, "2K", 1, "edit",
                                           [str(base_img), str(mask_wrong_size)], SimpleNamespace(output_dir=root), task="hard_mask"))
            with self.assertRaisesRegex(H3Error, "white pixel"):
                list(generate_hosted_image(NANO_BANANA, GEMINI_NANO_BANANA_3, "2K", 1, "edit",
                                           [str(base_img), str(mask_black)], SimpleNamespace(output_dir=root), task="hard_mask"))
            updates = list(generate_hosted_image(
                NANO_BANANA, GEMINI_NANO_BANANA_3, "2K", 1, "replace mug",
                [str(base_img), str(mask_ok)], SimpleNamespace(output_dir=root), task="hard_mask",
            ))
        parts = post.call_args.kwargs["json"]["contents"][0]["parts"]
        self.assertEqual(parts[0]["imageMetadata"], {"referenceType": "BASE_IMAGE"})
        self.assertEqual(parts[1]["imageMetadata"], {"referenceType": "MASK"})
        self.assertEqual(parts[2], {"text": "replace mug"})
        self.assertEqual(len(updates[-1][0]), 1)

    def test_nano_banana_3_layer_decomposition_saves_all_layers_in_order(self):
        endpoint = GptImageEndpoint("Gemini", "https://gemini.example", "key")
        layer_bytes = []
        for color in ("black", "red", "green", "blue"):
            buf = io.BytesIO()
            Image.new("RGBA", (16, 16), color).save(buf, format="PNG")
            layer_bytes.append(buf.getvalue())
        response = MagicMock(status_code=200, ok=True)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(blob).decode()}}
            for blob in layer_bytes
        ]}}]}
        with TemporaryDirectory() as directory, \
                patch("h3_app.hosted_image.hosted_image_endpoint", return_value=endpoint), \
                patch("h3_app.generation.hosted_image.RATE_LIMITERS"), \
                patch("h3_app.generation.hosted_image.requests.post", return_value=response):
            updates = list(generate_hosted_image(
                NANO_BANANA, GEMINI_NANO_BANANA_3, "2K", 1, "Decompose into 4 layers", [],
                SimpleNamespace(output_dir=Path(directory)), thinking_level="high",
            ))
        paths = updates[-1][0]
        self.assertEqual(len(paths), 4)
        self.assertEqual([Path(p).stem.rsplit("_", 1)[-1] for p in paths], ["part01", "part02", "part03", "part04"])
