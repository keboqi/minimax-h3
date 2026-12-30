"""CPU unit tests for Kandinsky ImageSR 2.0 (4B) and SAM 3.1 Multiplex in `h3-serve`."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from h3_app.imaging import kandinsky_imagesr as k_client
from h3_app.serve.registry import (
    MODEL_KINDS,
    default_estimated_footprint_mib,
    infer_model_kind,
)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


def _png_bytes(w: int, h: int, color: tuple[int, int, int] = (120, 160, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


class TestRegistryAndClient(unittest.TestCase):
    def test_kandinsky_4b_registry_and_variants(self) -> None:
        self.assertIn("kandinsky_imagesr", MODEL_KINDS)
        self.assertEqual(
            infer_model_kind("kandinskylab/Kandinsky-ImageSR-2.0", Path("/tmp/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors")),
            "kandinsky_imagesr",
        )
        self.assertEqual(
            default_estimated_footprint_mib("kandinsky_imagesr", Path("/tmp/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors")),
            5.5 * 1024.0,
        )
        self.assertEqual(
            default_estimated_footprint_mib("kandinsky_imagesr", Path("/tmp/Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors")),
            3.8 * 1024.0,
        )
        self.assertEqual(
            default_estimated_footprint_mib("kandinsky_imagesr", Path("/tmp/kandinsky_imagesr_2.0_bf16.safetensors")),
            9.5 * 1024.0,
        )
        self.assertTrue(k_client.is_4b_variant("4b_int8"))
        self.assertTrue(k_client.is_4b_variant("4b_w4a8"))
        self.assertTrue(k_client.is_4b_variant("4b_bf16"))
        self.assertFalse(k_client.is_4b_variant("int8"))
        self.assertEqual(k_client.DIT_KEY_TO_PRECISION["kandinsky_imagesr_int8"], "4b_int8")
        self.assertEqual(k_client.DIT_KEY_TO_PRECISION["kandinsky_imagesr_w4a8"], "4b_w4a8")
        self.assertEqual(k_client.DIT_KEY_TO_PRECISION["kandinsky_imagesr_dit"], "4b_bf16")

    def test_sam31_registry_detection(self) -> None:
        self.assertIn("sam31", MODEL_KINDS)
        self.assertEqual(
            infer_model_kind("Comfy-Org/sam3.1", Path("/tmp/sam3.1_multiplex_fp16.safetensors")),
            "sam31",
        )
        self.assertEqual(
            default_estimated_footprint_mib("sam31", Path("/tmp/sam3.1_multiplex_fp16.safetensors")),
            1.8 * 1024.0,
        )


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestKandinsky4BRunner(unittest.TestCase):
    def test_4b_dit_forward_and_layout_inference(self) -> None:
        from h3_app.serve.models.kandinsky_imagesr import build_kandinsky_models, infer_4b_layout

        _, _, KandinskyImageSR4BModel, _ = build_kandinsky_models()
        model = KandinskyImageSR4BModel(num_visual_blocks=2, model_dim=256, ff_dim=512, time_dim=64)
        model.eval()
        sd = model.state_dict()
        n_blocks, m_dim, ff_dim = infer_4b_layout(sd)
        self.assertEqual((n_blocks, m_dim, ff_dim), (2, 256, 512))

        x = torch.randn(1, 16, 4, 4)
        t = torch.tensor([100.0])
        with torch.inference_mode():
            out = model(x, t)
        self.assertEqual(tuple(out.shape), (1, 16, 4, 4))

    def test_4b_tiled_upscale_and_sleep_wake(self) -> None:
        from h3_app.serve.models.kandinsky_imagesr import KandinskyImageSRRunner

        class _StubVAE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = nn.Parameter(torch.ones(1))
                self.tile_calls = 0

            def encode_tile(self, x: torch.Tensor) -> torch.Tensor:
                self.tile_calls += 1
                b, _c, h, w = x.shape
                return torch.zeros(b, 16, h // 8, w // 8, device=x.device, dtype=x.dtype)

            def decode_tile(self, z: torch.Tensor) -> torch.Tensor:
                b, _c, lh, lw = z.shape
                return torch.zeros(b, 3, lh * 8, lw * 8, device=z.device, dtype=z.dtype)

            def encode_tiled(self, x: torch.Tensor) -> torch.Tensor:
                return self.encode_tile(x)

            def decode_tiled(self, z: torch.Tensor) -> torch.Tensor:
                return self.decode_tile(z)

        class _StubDiT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor, _t: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(x)

        vae = _StubVAE()
        dit = _StubDiT()
        runner = KandinskyImageSRRunner(
            dit, vae, precision="4b_bf16", is_4b=True, device="cpu", dtype=torch.float32,
        )
        try:
            # 600x600 * 2x = 1200x1200 > 1024 -> triggers 4B overlapping 2x2 tile split + merge!
            res = runner.upscale_images_http(image_sources=[_png_bytes(600, 600)], scale=2.0, creativity=4.0)
            self.assertEqual(len(res["images"]), 1)
            self.assertEqual(res["images"][0]["width"], 1200)
            self.assertEqual(res["images"][0]["height"], 1200)
            self.assertGreaterEqual(vae.tile_calls, 2)
            self.assertEqual(runner.stats()["variant"], "4b")

            runner.sleep()
            self.assertTrue(runner.is_sleeping)
            runner.wake_up()
            self.assertFalse(runner.is_sleeping)
        finally:
            runner.stop()


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestSAM31RunnerAndRoute(unittest.TestCase):
    def test_prompt_parser_and_state_dict_remapping(self) -> None:
        from h3_app.serve.models.sam31 import (
            SimpleCLIPTokenizer,
            parse_sam3_prompts,
            remap_sam31_state_dict,
        )

        self.assertEqual(parse_sam3_prompts("cat:2, (red car), dog:3.0"), [("cat", 2), ("red car", 1), ("dog", 3)])

        tok = SimpleCLIPTokenizer(merges=["c a", "ca t</w>"])
        ids, mask = tok.encode("cat")
        self.assertEqual(len(ids), 32)
        self.assertEqual(len(mask), 32)
        self.assertEqual(ids[0], SimpleCLIPTokenizer.START_TOKEN)
        self.assertEqual(sum(mask), 3)  # START, cat</w>, END

        raw_sd = {
            "detector.backbone.language_backbone.encoder.transformer.resblocks.0.attn.in_proj_weight": torch.zeros(12, 4),
            "detector.backbone.language_backbone.encoder.ln_final.weight": torch.ones(4),
            "detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight": torch.zeros(2, 2, 1, 1),
            "detector.backbone.vision_backbone.trunk.blocks.0.attn.freqs_cis": torch.zeros(1),
            "detector.transformer.encoder.layers.0.self_attn.in_proj_bias": torch.arange(12, dtype=torch.float32),
            "tracker.model.interactivity_no_mem_embed": torch.zeros(1, 1, 4),
            "tracker.model.interactive_sam_mask_decoder.transformer.layers.0.mlp.lin1.weight": torch.zeros(4, 4),
            "tracker.model.interactive_sam_mask_decoder.transformer.norm_final_attn.weight": torch.ones(4),
            "tracker.model.maskmem_backbone.weight": torch.zeros(2),
        }
        mapped = remap_sam31_state_dict(raw_sd)
        self.assertIn("text_encoder.transformer.resblocks.0.attn.q_proj.weight", mapped)
        self.assertIn("text_encoder.transformer.resblocks.0.attn.v_proj.weight", mapped)
        self.assertIn("text_encoder.ln_final.weight", mapped)
        self.assertNotIn("detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight", mapped)
        self.assertNotIn("detector.backbone.vision_backbone.trunk.blocks.0.attn.freqs_cis", mapped)
        self.assertNotIn("tracker.maskmem_backbone.weight", mapped)
        self.assertIn("detector.transformer.encoder.layers.0.self_attn.k_proj.bias", mapped)
        self.assertIn("tracker.interactivity_no_mem_embed", mapped)
        self.assertIn("tracker.interactive_sam_mask_decoder.transformer.layers.0.mlp.0.weight", mapped)
        self.assertIn("tracker.interactive_sam_mask_decoder.transformer.norm_final.weight", mapped)

    @unittest.skipUnless(HAS_FASTAPI, "FastAPI required")
    def test_vision_segment_route_shares_trunk_across_queries(self) -> None:
        from h3_app.serve.app import build_h3_serve_app
        from h3_app.serve.memory import ModelSupervisor
        from h3_app.serve.models.sam31 import SAM31Runner, SimpleCLIPTokenizer

        class _StubVisionBackbone(nn.Module):
            def detector_fpn(self, trunk_out: torch.Tensor):
                return [trunk_out], [trunk_out]

        class _StubSAM31Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk_calls = 0
                self.text_calls = 0
                self.p = nn.Parameter(torch.zeros(1))
                self.detector = nn.Module()
                self.detector.backbone = nn.ModuleDict({"vision_backbone": _StubVisionBackbone()})

            def encode_trunk(self, img: torch.Tensor) -> torch.Tensor:
                self.trunk_calls += 1
                return torch.zeros(1, 4, 4, 4, device=img.device, dtype=img.dtype)

            def encode_text(self, ids: torch.Tensor, _mask: torch.Tensor) -> torch.Tensor:
                self.text_calls += 1
                return torch.zeros(ids.shape[0], ids.shape[1], 4, device=ids.device, dtype=torch.float32)

            def detect_from_fpn(self, _f, _p, *, orig_size, resize_masks, **_kw):
                assert not resize_masks
                mask = torch.full((1, 3, 2, 2), -5.0)
                mask[0, 1, :, 0] = 5.0
                return {
                    "boxes": torch.tensor([[[0., 0., 80., 60.], [10., 10., 50., 50.], [1., 1., 5., 5.]]]),
                    "scores": torch.tensor([[2.0, 4.0, 0.0]]),
                    "masks": mask,
                }

            def prepare_interactive_features(self, trunk_out: torch.Tensor):
                return trunk_out, [trunk_out]

            def segment_from_interactive(self, _feat, _hr, **_kw):
                return torch.full((1, 1, 64, 64), 5.0)

        stub = _StubSAM31Model()
        tok = SimpleCLIPTokenizer(merges=[])
        runner = SAM31Runner(stub, tok, device="cpu", dtype=torch.float32)

        sup = ModelSupervisor(device="cpu")
        sup.register_factory("Comfy-Org/sam3.1", lambda: runner, estimated_footprint_mib=1800.0)
        app = build_h3_serve_app(sup, model_kinds={"Comfy-Org/sam3.1": "sam31"})
        client = TestClient(app)

        img_b64 = base64.b64encode(_png_bytes(128, 96)).decode("ascii")
        resp = client.post(
            "/v1/vision/segment",
            json={
                "model": "Comfy-Org/sam3.1",
                "image": img_b64,
                "queries": [
                    {"text": "person", "threshold": 0.5, "refine_iterations": 0, "individual_masks": True},
                    {"positive_coords": [{"x": 30, "y": 30}], "refine_iterations": 1, "individual_masks": True},
                ],
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(len(body["results"]), 2)
        self.assertEqual(len(body["results"][0]["masks_png_base64"]), 1)
        self.assertEqual(len(body["results"][1]["masks_png_base64"]), 1)
        # Shared ViTDet trunk called ONLY ONCE for both queries!
        self.assertEqual(stub.trunk_calls, 1)
        first = body["results"][0]
        self.assertEqual(first["bboxes"][0]["x"], 10.0)
        with Image.open(io.BytesIO(base64.b64decode(first["masks_png_base64"][0]))) as mask:
            self.assertEqual(mask.size, (128, 96))
            self.assertEqual(mask.getpixel((63, 48)), 255)
            self.assertEqual(mask.getpixel((64, 48)), 0)

        def repeat_prompt():
            return runner.segment_http(
                image_source=_png_bytes(80, 60),
                queries=[{"text": "person:3", "threshold": 0.5, "refine_iterations": 1}],
            )["results"][0]

        self.assertEqual(len(repeat_prompt()["masks_png_base64"]), 2)
        self.assertEqual(stub.trunk_calls, 3)  # Two stills and just one partial crop.
        self.assertEqual(stub.text_calls, 1)

        runner.sleep()
        self.assertTrue(runner.is_sleeping)
        runner.wake_up()
        self.assertFalse(runner.is_sleeping)
        repeat_prompt()
        self.assertEqual(stub.text_calls, 2)


class TestSoundstageParallelGeometryAndSAM(unittest.TestCase):
    def test_ensure_sidecar_stills_runs_batches_in_parallel(self) -> None:
        import threading
        from unittest.mock import MagicMock

        from h3_app.soundstage.geometry.sidecars import ensure_sidecar_stills

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = []
            for i in range(4):
                p = root / f"shot_{i}.png"
                p.write_bytes(_png_bytes(64, 64))
                names.append(p.name)

            barrier = threading.Barrier(2, timeout=3.0)

            def _batch_fn(batch: list[Path]) -> list[dict]:
                barrier.wait()
                return [{"png": p.name} for p in batch]

            done = ensure_sidecar_stills(
                root,
                names,
                batch_size=2,
                label="test",
                skip_label="test",
                prepare_fn=lambda: None,
                estimate_one_fn=lambda p: {"png": p.name},
                estimate_batch_fn=_batch_fn,
                services=MagicMock(),
                force_batch=True,
                parallel_batches=2,
            )
            self.assertEqual(done, 4)

    def test_depth_and_normal_run_concurrently_under_h3_serve(self) -> None:
        import threading
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from h3_app.soundstage.geometry import depth as effect_depth
        from h3_app.soundstage.geometry import normal as effect_normal
        from h3_models import DEFAULT_SOUNDSTAGE_DEPTH_MODEL, SOUNDSTAGE_MOGE3_MODEL

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "shot_0.png"
            img.write_bytes(_png_bytes(64, 64))
            barrier = threading.Barrier(2, timeout=3.0)

            def _fake_depth(*_a, **_kw):
                barrier.wait()
                return 1

            def _fake_normal(*_a, **_kw):
                barrier.wait()
                return 1

            with (
                patch.object(effect_depth, "_h3_serve_depth_ready", return_value=True),
                patch.object(effect_depth, "ensure_stills_depth", side_effect=_fake_depth),
                patch.object(effect_normal, "ensure_stills_normal", side_effect=_fake_normal),
            ):
                d_cnt, n_cnt = effect_depth.ensure_stills_depth_and_normal(
                    root,
                    [img.name],
                    [img.name],
                    DEFAULT_SOUNDSTAGE_DEPTH_MODEL,
                    SOUNDSTAGE_MOGE3_MODEL,
                    MagicMock(),
                    SimpleNamespace(comfy_dir=root, script_dir=root, output_dir=root),
                )
            self.assertEqual((d_cnt, n_cnt), (1, 1))

    def test_sam31_h3_serve_dispatches_multiple_stills_concurrently(self) -> None:
        import threading
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from h3_app.soundstage.geometry import regions as effect_regions

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "s1.png"
            p2 = root / "s2.png"
            p1.write_bytes(_png_bytes(64, 64))
            p2.write_bytes(_png_bytes(64, 64))
            out_dir = root / "out"

            graph_nodes = {
                "1": {"class_type": "LoadImage", "inputs": {"image": "s1.png"}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "person"}},
                "3": {"class_type": "SAM3_Detect", "inputs": {"image": ["1", 0], "conditioning": ["2", 0], "threshold": 0.5, "refine_iterations": 1, "individual_masks": True}},
                "4": {"class_type": effect_regions.MASK_OUTPUT_NODE, "inputs": {"masks": ["3", 0]}},
                "5": {"class_type": "LoadImage", "inputs": {"image": "s2.png"}},
                "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "car"}},
                "7": {"class_type": "SAM3_Detect", "inputs": {"image": ["5", 0], "conditioning": ["6", 0], "threshold": 0.5, "refine_iterations": 1, "individual_masks": True}},
                "8": {"class_type": effect_regions.MASK_OUTPUT_NODE, "inputs": {"masks": ["7", 0]}},
            }

            barrier = threading.Barrier(2, timeout=3.0)
            mask_b64 = base64.b64encode(_png_bytes(64, 64, (255, 255, 255))).decode("ascii")

            fake_mgr = MagicMock()

            def _fake_post(_path, _payload, **_kw):
                barrier.wait()
                resp = MagicMock()
                resp.status_code = 200
                resp.json.return_value = {"results": [{"masks_png_base64": [mask_b64]}]}
                return resp

            fake_mgr.post_json.side_effect = _fake_post

            with (
                patch.object(effect_regions, "_h3_serve_sam31_available", return_value=root / "sam3.1.safetensors"),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
            ):
                handled, outputs = effect_regions._try_execute_mask_graph_h3_serve(
                    graph_nodes,
                    out_dir,
                    MagicMock(),
                    SimpleNamespace(comfy_dir=root, script_dir=root, input_dir=root, generation_timeout=60),
                    lambda h: h,
                    staged_paths={"s1.png": p1, "s2.png": p2},
                )
            self.assertTrue(handled)
            self.assertEqual(len(outputs["4"]["images"]), 1)
            self.assertEqual(len(outputs["8"]["images"]), 1)

    def test_start_grounding_prefetch_feeds_segment_stills(self) -> None:
        from unittest.mock import MagicMock, patch

        from h3_app.soundstage.geometry import regions as effect_regions

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "s1.png"
            p2 = root / "s2.png"
            p1.write_bytes(_png_bytes(64, 64))
            p2.write_bytes(_png_bytes(64, 64))

            ground_calls: list[Path] = []

            def _fake_ground(path, labels, *_a, **_kw):
                ground_calls.append(Path(path))
                return effect_regions.GroundedStill(Path(path), tuple(labels), [{"label": "hero", "prompt": "hero"}])

            with (
                patch.object(effect_regions, "_ground_still", side_effect=_fake_ground),
                patch.object(effect_regions, "_segment_batch", side_effect=lambda jobs, *_a, **_kw: [[{"id": j.path.name}] for j in jobs]),
            ):
                reqs = [(p1, ("hero",), {}, {}), (p2, ("hero",), {}, {})]
                prefetched = effect_regions.start_grounding_prefetch(reqs, writer=None, runtime=None)
                res = list(
                    effect_regions.segment_stills(
                        [],
                        MagicMock(),
                        None,
                        writer=None,
                        api_key="",
                        verify_masks=False,
                        refine_roles=False,
                        prefetched_grounding=prefetched,
                    )
                )
            self.assertEqual(len(ground_calls), 2)
            self.assertEqual(res, [[{"id": "s1.png"}], [{"id": "s2.png"}]])


if __name__ == "__main__":
    unittest.main()
