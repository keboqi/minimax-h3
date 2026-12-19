"""Unit tests for server-side Moebius background plates, staleness tracking, and arch."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from h3_app.soundstage.effect_regions import MASK_FOLDER
from h3_app.soundstage.geometry import background
from h3_app.soundstage.geometry.depth import DEPTH_FOLDER
from h3_app.soundstage.geometry.normal import NORMAL_FOLDER


def _make_depth_png(arr_inv: np.ndarray, sky: np.ndarray | None = None) -> Image.Image:
    q = np.clip(np.rint(arr_inv * 65535.0), 0, 65535).astype(np.uint16)
    rgb = np.zeros((*arr_inv.shape, 3), dtype=np.uint8)
    rgb[..., 0] = (q >> 8).astype(np.uint8)
    rgb[..., 1] = (q & 0xFF).astype(np.uint8)
    if sky is not None:
        rgb[..., 2] = np.where(sky, 255, 0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _make_normal_png(h: int, w: int) -> Image.Image:
    rgb = np.zeros((h, w, 4), dtype=np.uint8)
    rgb[..., 0] = 128
    rgb[..., 1] = 128
    rgb[..., 2] = 255
    rgb[..., 3] = 255
    return Image.fromarray(rgb, mode="RGBA")


def _make_mask_png(bool_mask: np.ndarray) -> Image.Image:
    rgba = np.zeros((*bool_mask.shape, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = np.where(bool_mask, 255, 0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _dummy_inpaint(crops: list[Image.Image], masks: list[Image.Image]) -> list[Image.Image]:
    # Fill masked area with a distinct clean blue-green background color.
    out = []
    for img, msk in zip(crops, masks, strict=True):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
        m = np.asarray(msk.convert("L"), dtype=np.uint8) >= 128
        arr[m] = (40, 120, 180)
        out.append(Image.fromarray(arr, mode="RGB"))
    return out


class SoundstageEffectBackgroundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        (self.folder / DEPTH_FOLDER).mkdir(parents=True, exist_ok=True)
        (self.folder / NORMAL_FOLDER).mkdir(parents=True, exist_ok=True)
        (self.folder / MASK_FOLDER).mkdir(parents=True, exist_ok=True)

        self.w, self.h = 320, 180
        self.image_name = "shot_1.jpg"
        self.depth_file = f"{self.image_name}.0123456789abcdef.depth.png"
        self.depth_file_v2 = f"{self.image_name}.fedcba9876543210.depth.png"
        self.normal_file = f"{self.image_name}.1111222233334444.normal.png"

        still = np.full((self.h, self.w, 3), (35, 115, 175), dtype=np.uint8)
        still[40:150, 120:190] = (220, 60, 40)  # foreground character
        Image.fromarray(still, mode="RGB").save(self.folder / self.image_name, format="JPEG")

        self.inv = np.full((self.h, self.w), 0.15, dtype=np.float32)
        self.inv[40:150, 120:190] = 0.85
        _make_depth_png(self.inv).save(self.folder / DEPTH_FOLDER / self.depth_file, format="PNG")
        _make_depth_png(self.inv * 0.9).save(self.folder / DEPTH_FOLDER / self.depth_file_v2, format="PNG")
        _make_normal_png(self.h, self.w).save(self.folder / NORMAL_FOLDER / self.normal_file, format="PNG")

        self.char_mask = np.zeros((self.h, self.w), dtype=bool)
        self.char_mask[40:150, 120:190] = True
        self.mask_name = f"{self.image_name}.{'a' * 32}.region_1.png"
        _make_mask_png(self.char_mask).save(self.folder / MASK_FOLDER / self.mask_name, format="PNG")

        self.regions = [{
            "id": "region_1",
            "label": "woman",
            "role": "character",
            "mask": self.mask_name,
            "depth_m": 1.4,
            "depth_band": "foreground",
        }]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_staleness_lifecycle_and_old_plate_cleanup(self) -> None:
        # 1. Missing initially.
        info = background.inspect_plate(self.folder, self.image_name, self.depth_file, normal_file=self.normal_file)
        self.assertEqual(info["status"], "missing")
        self.assertIsNone(info["file"])

        # 2. Generate without SAM segments -> ready (depth+normal fallback).
        ready = background.set_enabled(
            self.folder,
            self.image_name,
            self.depth_file,
            True,
            lambda: False,
            normal_file=self.normal_file,
            inpaint_fn=_dummy_inpaint,
        )
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["mask_source"], "depth+normal")
        self.assertTrue(background.is_valid_plate_file(self.image_name, ready["file"]))
        first_png = self.folder / DEPTH_FOLDER / ready["file"]
        self.assertTrue(first_png.is_file())

        # 3. Adding SAM segments flags outdated (segments_added) but still serves existing plate.
        added = background.inspect_plate(
            self.folder,
            self.image_name,
            self.depth_file,
            normal_file=self.normal_file,
            regions=self.regions,
        )
        self.assertEqual(added["status"], "outdated")
        self.assertEqual(added["reason"], "segments_added")
        self.assertEqual(added["file"], ready["file"])

        # 4. Regenerate with SAM segments -> ready (sam+depth+normal) and cleans up old PNG.
        refreshed = background.set_enabled(
            self.folder,
            self.image_name,
            self.depth_file,
            True,
            lambda: False,
            normal_file=self.normal_file,
            regions=self.regions,
            force=True,
            inpaint_fn=_dummy_inpaint,
        )
        self.assertEqual(refreshed["status"], "ready")
        self.assertEqual(refreshed["mask_source"], "sam+depth+normal")
        self.assertNotEqual(refreshed["file"], ready["file"])
        self.assertFalse(first_png.exists())
        self.assertTrue((self.folder / DEPTH_FOLDER / refreshed["file"]).is_file())

        # 5. Editing a SAM mask file flags outdated (segments_changed).
        edited_mask = self.char_mask.copy()
        edited_mask[35:45, 118:192] = True
        _make_mask_png(edited_mask).save(self.folder / MASK_FOLDER / self.mask_name, format="PNG")
        changed = background.inspect_plate(
            self.folder,
            self.image_name,
            self.depth_file,
            normal_file=self.normal_file,
            regions=self.regions,
        )
        self.assertEqual(changed["status"], "outdated")
        self.assertEqual(changed["reason"], "segments_changed")
        self.assertEqual(changed["file"], refreshed["file"])

        # 6. Switching depth map flags outdated (depth_changed) and refuses to serve stale plate.
        depth_changed = background.inspect_plate(
            self.folder,
            self.image_name,
            self.depth_file_v2,
            normal_file=self.normal_file,
            regions=self.regions,
        )
        self.assertEqual(depth_changed["status"], "outdated")
        self.assertEqual(depth_changed["reason"], "depth_changed")
        self.assertIsNone(depth_changed["file"])

        # 7. Disabling suppresses file cleanly.
        off = background.set_enabled(
            self.folder,
            self.image_name,
            self.depth_file,
            False,
            lambda: False,
            normal_file=self.normal_file,
            regions=self.regions,
        )
        self.assertEqual(off["status"], "disabled")
        self.assertTrue(off["disabled"])
        self.assertIsNone(off["file"])

    def test_build_occluder_mask_sam_filtering_and_flat_rejection(self) -> None:
        # Flat wall mask should NOT be treated as an occluder, foreground character should be.
        wall_mask = np.zeros((self.h, self.w), dtype=bool)
        wall_mask[10:170, 10:100] = True
        wall_name = f"{self.image_name}.{'b' * 32}.region_2.png"
        _make_mask_png(wall_mask).save(self.folder / MASK_FOLDER / wall_name, format="PNG")
        floor_name = f"{self.image_name}.{'c' * 32}.region_3.png"
        floor_mask = np.zeros((self.h, self.w), dtype=bool)
        floor_mask[155:180, :] = True
        _make_mask_png(floor_mask).save(self.folder / MASK_FOLDER / floor_name, format="PNG")

        regions = [
            *self.regions,
            {"id": "region_2", "label": "wall", "role": "object", "mask": wall_name, "depth_m": 8.0, "depth_band": "background"},
            {"id": "region_3", "label": "floor", "role": "surface", "mask": floor_name, "depth_m": 2.0, "depth_band": "foreground"},
        ]
        with Image.open(self.folder / self.image_name) as still, Image.open(self.folder / DEPTH_FOLDER / self.depth_file) as depth:
            raw, dilated, src, used_ids = background.build_occluder_mask(
                still, depth, regions=regions, mask_dir=self.folder / MASK_FOLDER
            )
        self.assertEqual(src, "sam+depth+normal")
        self.assertEqual(used_ids, ["region_1"])
        self.assertTrue(raw[90, 150])
        self.assertFalse(raw[90, 40])
        self.assertFalse(raw[168, 40])
        self.assertGreater(dilated.sum(), raw.sum())

        # Flat depth raises UnsuitableBackground when unsegmented.
        flat_depth = _make_depth_png(np.full((self.h, self.w), 0.5, dtype=np.float32))
        with Image.open(self.folder / self.image_name) as still:
            with self.assertRaises(background.UnsuitableBackground):
                background.build_occluder_mask(still, flat_depth)

    def test_build_occluder_mask_excludes_shelter_and_detects_exposed_and_deep_characters(self) -> None:
        # 1. Shelter region (architecture) must be excluded even if closer than sky.
        shelter_mask = np.zeros((self.h, self.w), dtype=bool)
        shelter_mask[10:170, 5:140] = True
        shelter_name = f"{self.image_name}.{'d' * 32}.region_4.png"
        _make_mask_png(shelter_mask).save(self.folder / MASK_FOLDER / shelter_name, format="PNG")
        depth_arr = np.full((self.h, self.w), 0.10, dtype=np.float32)
        depth_arr[shelter_mask] = 0.25
        # Character standing on a same-depth floor (bottom/sides touch floor at 0.60, top borders sky at 0.10).
        floor_band = np.zeros((self.h, self.w), dtype=bool)
        floor_band[100:, 140:] = True
        depth_arr[floor_band] = 0.60
        char_mask = np.zeros((self.h, self.w), dtype=bool)
        char_mask[60:150, 175:245] = True
        depth_arr[char_mask] = 0.62
        char_name = f"{self.image_name}.{'e' * 32}.region_5.png"
        _make_mask_png(char_mask).save(self.folder / MASK_FOLDER / char_name, format="PNG")

        depth_img = _make_depth_png(depth_arr)
        regions = [
            {"id": "region_4", "label": "ruined hall", "role": "shelter", "mask": shelter_name, "depth_m": 12.0, "depth_band": "midground"},
            {"id": "region_5", "label": "hero", "role": "character", "mask": char_name, "depth_m": 1.6, "depth_band": "midground"},
        ]
        with Image.open(self.folder / self.image_name) as still:
            raw, _dil, _src, used_ids = background.build_occluder_mask(
                still, depth_img, regions=regions, mask_dir=self.folder / MASK_FOLDER
            )
        self.assertIn("region_5", used_ids)
        self.assertNotIn("region_4", used_ids)
        self.assertTrue(raw[100, 210])
        self.assertFalse(raw[50, 50])

        # 2. Deep-scene foreground character (d_in=0.055 vs background d=0.015, ~3.6x ratio).
        deep_arr = np.full((self.h, self.w), 0.015, dtype=np.float32)
        deep_char = np.zeros((self.h, self.w), dtype=bool)
        deep_char[60:130, 120:180] = True
        deep_arr[deep_char] = 0.055
        deep_name = f"{self.image_name}.{'f' * 32}.region_6.png"
        _make_mask_png(deep_char).save(self.folder / MASK_FOLDER / deep_name, format="PNG")
        deep_regions = [
            {"id": "region_6", "label": "distant hero", "role": "character", "mask": deep_name, "depth_m": 5.5, "depth_band": "foreground"},
        ]
        with Image.open(self.folder / self.image_name) as still:
            raw_deep, _dil_deep, _src_deep, used_deep = background.build_occluder_mask(
                still, _make_depth_png(deep_arr), regions=deep_regions, mask_dir=self.folder / MASK_FOLDER
            )
        self.assertEqual(used_deep, ["region_6"])
        self.assertTrue(raw_deep[90, 150])

    def test_generate_batch_modes_and_deduplication(self) -> None:
        items = [
            {"image": self.image_name, "depth_file": self.depth_file, "normal_file": self.normal_file, "regions": []},
            {"image": self.image_name, "depth_file": self.depth_file, "normal_file": self.normal_file, "regions": []},
            {"image": "hf.png", "depth_file": self.depth_file, "mode": "motion"},
        ]
        run = MagicMock(stop_requested=False, status="")
        calls = 0

        def counting_inpaint(crops, masks):
            nonlocal calls
            calls += 1
            return _dummy_inpaint(crops, masks)

        res1 = background.generate_batch(
            self.folder, items, None, None, run, mode="missing_and_outdated", inpaint_fn=counting_inpaint
        )
        self.assertEqual(res1["ready"], 1)
        self.assertEqual(calls, 1)

        # Outdated mode skips up-to-date plate.
        res2 = background.generate_batch(
            self.folder, items, None, None, run, mode="outdated", inpaint_fn=counting_inpaint
        )
        self.assertEqual(res2["total"], 0)
        self.assertEqual(calls, 1)

        # Adding SAM regions causes outdated mode to refresh it.
        items_sam = [
            {"image": self.image_name, "depth_file": self.depth_file, "normal_file": self.normal_file, "regions": self.regions},
        ]
        res3 = background.generate_batch(
            self.folder, items_sam, None, None, run, mode="outdated", inpaint_fn=counting_inpaint
        )
        self.assertEqual(res3["refreshed"], 1)
        self.assertEqual(calls, 2)

        # Disabled plate is skipped by default.
        background.set_enabled(
            self.folder, self.image_name, self.depth_file, False, lambda: False,
            normal_file=self.normal_file, regions=self.regions,
        )
        res4 = background.generate_batch(
            self.folder, items_sam, None, None, run, mode="missing_and_outdated", inpaint_fn=counting_inpaint
        )
        self.assertEqual(res4["total"], 0)

    def test_crop_planner_handles_small_and_large_masks(self) -> None:
        small = np.zeros((360, 640), dtype=bool)
        small[100:180, 200:260] = True
        crops = background.plan_inpaint_crops(small)
        self.assertEqual(len(crops), 1)
        self.assertFalse(crops[0]["padded"])
        x0, y0, x1, y1 = crops[0]["box"]
        self.assertEqual(x1 - x0, y1 - y0)

        huge = np.zeros((360, 640), dtype=bool)
        huge[10:350, 100:500] = True
        crops_huge = background.plan_inpaint_crops(huge)
        self.assertEqual(len(crops_huge), 1)
        self.assertTrue(crops_huge[0]["padded"])

    def test_moebius_arch_instantiates_and_runs_dummy_forward(self) -> None:
        import ast
        import importlib.machinery
        import types

        node_dir = Path(__file__).resolve().parents[1] / "custom_nodes" / "H3Moebius"
        arch_path = node_dir / "arch.py"
        init_path = node_dir / "__init__.py"
        ast.parse(arch_path.read_text(encoding="utf-8"), filename=str(arch_path))
        ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))

        try:
            import torch
            import diffusers  # noqa: F401
        except (ImportError, RuntimeError):
            self.skipTest("torch/diffusers unavailable in local dev environment")

        # Local dev Python may have diffusers + huggingface-hub version skew when importing transformers.
        saved_transformers = sys.modules.get("transformers")
        injected_stub = False
        spec = importlib.util.spec_from_file_location("h3_moebius_arch_test", arch_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            try:
                spec.loader.exec_module(mod)
            except (ImportError, RuntimeError):
                class _DummyTransformers(types.ModuleType):
                    def __getattr__(self, name: str):
                        if name.startswith("__"):
                            raise AttributeError(name)
                        return type(name, (), {})

                stub = _DummyTransformers("transformers")
                stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)
                sys.modules["transformers"] = stub
                injected_stub = True
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)

            model = mod.build_moebius_model()
            model.eval()
            sd = model.state_dict()
            self.assertEqual(
                tuple(sd["diff_model.up_blocks.2.attentions.2.transformer_blocks.0.attn1.pos_conv.weight"].shape),
                (40, 1, 1, 15, 15),
            )
            self.assertEqual(
                tuple(sd["diff_model.up_blocks.2.attentions.2.transformer_blocks.0.attn2.rel_pos_emb"].shape),
                (4096, 10, 40, 1),
            )
            self.assertEqual(
                tuple(sd["diff_model.up_blocks.2.attentions.2.transformer_blocks.0.attn2.to_q.weight"].shape),
                (320, 320, 1, 1),
            )
            self.assertEqual(
                tuple(sd["diff_model.up_blocks.2.attentions.2.transformer_blocks.0.attn2.to_k.weight"].shape),
                (40, 768),
            )
            with torch.inference_mode():
                x = torch.zeros(2, 9, 64, 64)
                t = torch.tensor([500])
                ids = torch.arange(10, dtype=torch.int64).unsqueeze(0).repeat(2, 1)
                out = model(x, t, ids).sample
            self.assertEqual(tuple(out.shape), (2, 4, 64, 64))
            self.assertTrue(torch.isfinite(out).all())
            vae = mod.build_moebius_vae()
            self.assertAlmostEqual(float(vae.config.scaling_factor), 0.13025, places=5)
            scheduler = mod.build_moebius_scheduler()
            scheduler.set_timesteps(4)
            self.assertEqual(len(scheduler.timesteps), 4)
            # Guard against 1-D timestep tensor promoting fp16 latents to fp32 across DDIM steps.
            lat = torch.zeros(1, 4, 64, 64, dtype=torch.float16)
            noise = torch.randn(lat.shape, dtype=torch.float16)
            noisy = scheduler.add_noise(lat, noise, scheduler.timesteps[:1]).to(dtype=torch.float16)
            self.assertEqual(noisy.dtype, torch.float16)
            for t_step in scheduler.timesteps[:2]:
                scaled = scheduler.scale_model_input(noisy, t_step)
                pred = torch.zeros_like(scaled)
                noisy = scheduler.step(pred, t_step, noisy, return_dict=False)[0].to(dtype=torch.float16)
                self.assertEqual(noisy.dtype, torch.float16)
        finally:
            sys.modules.pop(spec.name, None)
            if injected_stub:
                if saved_transformers is None:
                    sys.modules.pop("transformers", None)
                else:
                    sys.modules["transformers"] = saved_transformers

    def test_transfer_portable_signatures_and_v1_compat(self) -> None:
        import json
        import os

        res = background.set_enabled(
            self.folder,
            self.image_name,
            self.depth_file,
            True,
            lambda: False,
            normal_file=self.normal_file,
            regions=self.regions,
            inpaint_fn=_dummy_inpaint,
        )
        self.assertEqual(res["status"], "ready")
        plate_name = res["file"]
        self.assertIsNotNone(plate_name)

        # Touching mtime on still and mask without changing bytes must keep v2 plate ready.
        still_path = self.folder / self.image_name
        mask_path = self.folder / MASK_FOLDER / self.regions[0]["mask"]
        for path in (still_path, mask_path):
            st = path.stat()
            os.utime(path, (st.st_atime + 60, st.st_mtime + 60))
        after_touch = background.inspect_plate(
            self.folder, self.image_name, self.depth_file, normal_file=self.normal_file, regions=self.regions
        )
        self.assertEqual(after_touch["status"], "ready")
        self.assertEqual(after_touch["file"], plate_name)

        # Legacy v1 manifest (generated with mtime_ns) stays ready when invariant fields match.
        manifest_file = background.manifest_path(self.folder, self.image_name)
        meta = json.loads(manifest_file.read_text(encoding="utf-8"))
        meta["version"] = 1
        meta["still_sig"] = "0000000000000000"
        meta["regions_sig"] = "1111111111111111"
        manifest_file.write_text(json.dumps(meta), encoding="utf-8")
        v1_ok = background.inspect_plate(
            self.folder, self.image_name, self.depth_file, normal_file=self.normal_file, regions=self.regions
        )
        self.assertEqual(v1_ok["status"], "ready")
        self.assertEqual(v1_ok["file"], plate_name)

        # Changing regions_count on v1 manifest marks it outdated.
        v1_changed = background.inspect_plate(
            self.folder, self.image_name, self.depth_file, normal_file=self.normal_file, regions=[]
        )
        self.assertEqual(v1_changed["status"], "outdated")
        self.assertEqual(v1_changed["reason"], "segments_changed")

        # Restoring v2 manifest and modifying actual still bytes marks it outdated(still_changed).
        meta["version"] = 2
        cur_sig = background.plate_input_signature(
            self.folder, self.image_name, self.depth_file, normal_file=self.normal_file, regions=self.regions
        )
        meta.update(cur_sig)
        manifest_file.write_text(json.dumps(meta), encoding="utf-8")
        with Image.open(still_path) as im:
            im.convert("RGB").save(still_path, format="JPEG", quality=80)
        byte_changed = background.inspect_plate(
            self.folder, self.image_name, self.depth_file, normal_file=self.normal_file, regions=self.regions
        )
        self.assertEqual(byte_changed["status"], "outdated")
        self.assertEqual(byte_changed["reason"], "still_changed")


if __name__ == "__main__":
    unittest.main()
