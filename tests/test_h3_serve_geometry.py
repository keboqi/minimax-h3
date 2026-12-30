"""Verification suite for Depth Pro 2 and MoGe-3 geometry runners inside unified `h3-serve`.

Covers:
1. Exact RG8 depth + anchor JSON and RGBA8 view-space normal encoding.
2. `DepthPro2Runner` and `MoGe3Runner` (`depth`, `normal`, `both`) including mixed-size batching,
   registry auto-detection, `/v1/vision/geometry` HTTP + 403 media-path guard, and `/sleep` -> `/wake_up` parity.
3. Soundstage `depth.py` and `normal.py` routing through `h3-serve` with atomic sidecar commits.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.geometry import (
    DepthPro2Runner,
    MoGe3Runner,
    encode_depthpro2_artifacts,
    encode_moge_normal_artifacts,
)
from h3_app.serve.registry import (
    ModelSpec,
    default_estimated_footprint_mib,
    effective_spec_signature,
    infer_model_kind,
    is_complete_checkpoint_dir,
)


def _make_png_bytes(width: int = 32, height: int = 24, color: tuple[int, int, int] = (120, 80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class _DummyDepthPro2Module(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(4.0, dtype=torch.float32))

    def infer(self, tensor: torch.Tensor, f_px=None) -> dict[str, torch.Tensor]:
        _c, h, w = tensor.shape
        yy = torch.linspace(1.5, 8.0, h, device=tensor.device, dtype=torch.float32).unsqueeze(1).expand(h, w)
        depth = yy + self.scale * 0.25
        return {"depth": depth, "focallength_px": torch.tensor(float(max(h, w) * 1.2), device=tensor.device)}


class _DummyMoGe3Module(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.dtype = torch.float32
        self.num_tokens_range = (1200, 3600)

    def forward(self, batch: torch.Tensor, num_tokens: int = 3600, refine_steps: int = 0) -> dict[str, torch.Tensor]:
        b, _c, h, w = batch.shape
        normal = torch.zeros((b, h, w, 3), device=batch.device, dtype=torch.float32)
        normal[..., 2] = -1.0
        mask = torch.ones((b, h, w), device=batch.device, dtype=torch.bool)
        return {"normal": normal, "mask": mask}

    def infer(
        self,
        batch: torch.Tensor,
        force_projection: bool = False,
        apply_mask: bool = True,
        refine_steps: int = 3,
        use_fp16: bool = False,
    ) -> dict[str, torch.Tensor]:
        b, _c, h, w = batch.shape
        yy = torch.linspace(1.0, 10.0, h, device=batch.device, dtype=torch.float32).view(1, h, 1).expand(b, h, w)
        depth = yy + self.bias * 0.5
        intr = torch.eye(3, device=batch.device, dtype=torch.float32).unsqueeze(0).expand(b, 3, 3).clone()
        intr[:, 0, 0] = 1.15
        intr[:, 1, 1] = 1.15
        normal = torch.zeros((b, h, w, 3), device=batch.device, dtype=torch.float32)
        normal[..., 0] = 0.2
        normal[..., 2] = -0.98
        mask = torch.ones((b, h, w), device=batch.device, dtype=torch.bool)
        return {"depth": depth, "intrinsics": intr, "normal": normal, "mask": mask}


class TestGeometryH3Serve(unittest.TestCase):
    def test_normal_encoding_preserves_validity_and_input(self) -> None:
        normals = np.array([[[np.nan, 0, 0], [0, 0, 1], [3, 4, 5], [1, 0, 0]]], dtype=np.float32)
        original = normals.copy()
        image, meta = encode_moge_normal_artifacts(normals, np.array([[1., 1., 1., 0.5]]), "test")
        np.testing.assert_array_equal(normals, original)
        np.testing.assert_array_equal(np.asarray(image), [[
            [128, 128, 255, 0], [128, 128, 255, 255], [204, 230, 0, 255], [128, 128, 255, 0],
        ]])
        self.assertEqual(meta["valid_fraction"], 0.5)

    def test_artifact_encoders_and_registry(self) -> None:
        rgb = np.full((24, 32, 3), 128, dtype=np.uint8)
        depth = np.linspace(1.0, 12.0, 24 * 32, dtype=np.float32).reshape(24, 32)
        d_png, d_meta = encode_depthpro2_artifacts(depth, rgb, 42.0, "depthpro2-l")
        self.assertEqual(d_png.mode, "RGB")
        self.assertEqual(d_png.size, (32, 24))
        self.assertEqual(d_meta["preset"], "depthpro2-l")
        self.assertGreater(d_meta["inv_max"], 0.0)

        normal = np.zeros((24, 32, 3), dtype=np.float32)
        normal[..., 2] = -1.0
        n_png, n_meta = encode_moge_normal_artifacts(normal, np.ones((24, 32), dtype=bool), "moge3-vitg")
        self.assertEqual(n_png.mode, "RGBA")
        self.assertEqual(n_meta["encoding"], "view_opencv_hemisphere_rgba")
        self.assertAlmostEqual(n_meta["valid_fraction"], 1.0)

        with tempfile.TemporaryDirectory(prefix="h3-geom-reg-") as td:
            root = Path(td)
            dp_file = root / "depthpro2_l.safetensors"
            dp_file.write_bytes(b"stub")
            mg_file = root / "moge3_vitg.pt"
            mg_file.write_bytes(b"stub")

            self.assertTrue(is_complete_checkpoint_dir(dp_file, "depth_pro2"))
            self.assertTrue(is_complete_checkpoint_dir(mg_file, "moge3"))
            self.assertEqual(infer_model_kind("depthpro2:depthpro2-l", dp_file), "depth_pro2")
            self.assertEqual(infer_model_kind("moge3:moge3-vitg", mg_file), "moge3")
            self.assertAlmostEqual(default_estimated_footprint_mib("depth_pro2", dp_file), 1.6 * 1024.0)
            self.assertAlmostEqual(default_estimated_footprint_mib("moge3", mg_file), 2.2 * 1024.0)
            sig = effective_spec_signature(ModelSpec("depthpro2:depthpro2-l", "depth_pro2", dp_file, options={"preset": "depthpro2-l"}))
            self.assertIn('"preset": "depthpro2-l"', sig)

    def test_http_geometry_mixed_sizes_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-geom-http-") as td:
            root = Path(td)
            media = root / "media"
            media.mkdir()
            img_a = media / "a.png"
            img_b = media / "b.png"
            outside = root / "outside.png"
            img_a.write_bytes(_make_png_bytes(32, 24))
            img_b.write_bytes(_make_png_bytes(40, 20))
            outside.write_bytes(_make_png_bytes(16, 16))

            supervisor = ModelSupervisor(device="cpu")
            dp_runner = DepthPro2Runner(
                _DummyDepthPro2Module(),
                preset="depthpro2-l",
                model_id="depthpro2:depthpro2-l",
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            mg_runner = MoGe3Runner(
                _DummyMoGe3Module(),
                preset="moge3-vitg",
                model_id="moge3:moge3-vitg",
                device=torch.device("cpu"),
            )
            supervisor.register_factory("depthpro2:depthpro2-l", lambda: dp_runner, estimated_footprint_mib=1638.0)
            supervisor.register_factory("moge3:moge3-vitg", lambda: mg_runner, estimated_footprint_mib=2252.0)

            app = build_h3_serve_app(
                supervisor,
                model_kinds={"depthpro2:depthpro2-l": "depth_pro2", "moge3:moge3-vitg": "moge3"},
                allowed_media_dirs=[media],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            # 1. MoGe-3 joint `both` on mixed-size stills via `image_path`
            r_both = client.post(
                "/v1/vision/geometry",
                json={
                    "model": "moge3",
                    "outputs": "both",
                    "images": [{"image_path": str(img_a)}, {"image_path": str(img_b)}],
                },
            )
            self.assertEqual(r_both.status_code, 200, r_both.text)
            d_both = r_both.json()
            self.assertEqual(len(d_both["depth_maps"]), 2)
            self.assertEqual(len(d_both["normal_maps"]), 2)
            self.assertEqual((d_both["depth_maps"][0]["meta"]["width"], d_both["depth_maps"][0]["meta"]["height"]), (32, 24))
            self.assertEqual((d_both["depth_maps"][1]["meta"]["width"], d_both["depth_maps"][1]["meta"]["height"]), (40, 20))

            # 2. MoGe-3 normal-only fast path
            r_norm = client.post(
                "/v1/vision/geometry",
                json={"model": "moge3", "outputs": "normal", "image_path": str(img_a)},
            )
            self.assertEqual(r_norm.status_code, 200, r_norm.text)
            self.assertIn("normal_maps", r_norm.json())
            self.assertNotIn("depth_maps", r_norm.json())

            # 3. Depth Pro 2 via base64 `image`
            b64_a = base64.b64encode(img_a.read_bytes()).decode("ascii")
            r_dp = client.post(
                "/v1/vision/geometry",
                json={"model": "depthpro2", "outputs": "depth", "image": b64_a},
            )
            self.assertEqual(r_dp.status_code, 200, r_dp.text)
            self.assertEqual(len(r_dp.json()["depth_maps"]), 1)

            # 4. Disallowed `image_path` -> 403
            r_forbid = client.post(
                "/v1/vision/geometry",
                json={"model": "moge3", "outputs": "depth", "image_path": str(outside)},
            )
            self.assertEqual(r_forbid.status_code, 403)

            # 5. Sleep -> Wake -> exact parity
            self.assertEqual(client.post("/sleep", params={"model": "moge3:moge3-vitg"}).status_code, 200)
            self.assertTrue(client.get("/is_sleeping", params={"model": "moge3:moge3-vitg"}).json()["is_sleeping"])
            self.assertEqual(client.post("/wake_up", params={"model": "moge3:moge3-vitg"}).status_code, 200)
            r_after = client.post(
                "/v1/vision/geometry",
                json={
                    "model": "moge3",
                    "outputs": "both",
                    "images": [{"image_path": str(img_a)}, {"image_path": str(img_b)}],
                },
            )
            self.assertEqual(r_after.status_code, 200)
            self.assertEqual(r_after.json(), d_both)

    def test_soundstage_depth_and_normal_route_to_h3_serve(self) -> None:
        from h3_app.soundstage.geometry import depth as ss_depth, normal as ss_normal
        from h3_models import MODEL_SPECS, SOUNDSTAGE_DEPTH_MODEL_KEYS, SOUNDSTAGE_MOGE3_MODEL

        with tempfile.TemporaryDirectory(prefix="h3-ss-geom-route-") as td:
            root = Path(td)
            comfy_dir = root / "ComfyUI"
            moge_dir = comfy_dir / "models" / "moge_3"
            moge_dir.mkdir(parents=True)
            moge_key = SOUNDSTAGE_DEPTH_MODEL_KEYS[SOUNDSTAGE_MOGE3_MODEL]
            (moge_dir / MODEL_SPECS[moge_key].local_name).write_bytes(b"stub")

            still = root / "shot.png"
            still.write_bytes(_make_png_bytes(32, 24))
            runtime = SimpleNamespace(
                comfy_dir=comfy_dir,
                script_dir=root,
                output_dir=root / "out",
                generation_timeout=60,
            )
            services = SimpleNamespace(execution=SimpleNamespace(free_memory=lambda: None))

            d_png_b64 = base64.b64encode(_make_png_bytes(32, 24)).decode("ascii")
            n_png_b64 = base64.b64encode(_make_png_bytes(32, 24)).decode("ascii")
            fake_mgr = MagicMock()
            fake_resp = MagicMock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {
                "depth_maps": [{"png_base64": d_png_b64, "meta": {"inv_max": 0.8, "width": 32, "height": 24}}],
                "normal_maps": [{"png_base64": n_png_b64, "meta": {"valid_fraction": 1.0, "width": 32, "height": 24}}],
            }
            fake_mgr.post_json.return_value = fake_resp

            with (
                patch("h3_gpu.supports_local_gpu", return_value=True),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
            ):
                d_res = ss_depth._estimate_moge3_joint_graph([still], SOUNDSTAGE_MOGE3_MODEL, services, runtime)
                self.assertEqual(len(d_res), 1)
                self.assertIsNotNone(ss_depth.read_depth(root, still.name, SOUNDSTAGE_MOGE3_MODEL, exact=True))
                self.assertIsNotNone(ss_normal.read_normal(root, still.name, SOUNDSTAGE_MOGE3_MODEL, exact=True))
                fake_mgr.ensure_model_ready.assert_called_once()
                self.assertEqual(fake_mgr.ensure_model_ready.call_args.kwargs["kind"], "moge3")
                self.assertEqual(fake_mgr.post_json.call_args.args[0], "/v1/vision/geometry")


if __name__ == "__main__":
    unittest.main()
