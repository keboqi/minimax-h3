"""Unit tests for Depth Pro 2 artifact packing, cache management, and SAM region enrichment."""

import ast
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from h3_app.errors import H3Error
from h3_models import DEFAULT_SOUNDSTAGE_DEPTH_MODEL, SOUNDSTAGE_MOGE3_MODEL
from h3_ui.soundstage import effect_depth, effect_normal, visuals


def _load_encoder():
    source = Path(__file__).resolve().parents[1] / "custom_nodes/H3Acceleration/__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    func = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_encode_depthpro2_artifacts"
    )
    namespace = {"math": math}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_encode_depthpro2_artifacts"]


ENCODE_DEPTH = _load_encoder()


class SoundStageEffectDepthTests(unittest.TestCase):
    def test_encode_depthpro2_artifacts_roundtrip_sky_and_anchors(self):
        height, width = 72, 128
        depth = np.full((height, width), 25.0, dtype=np.float32)
        depth[0:14, :] = np.inf  # top sky band
        depth[18:54, 16:48] = 1.5  # near foreground
        depth[20:52, 48:84] = 4.0  # subject midrange

        rgb = np.full((height, width, 3), 64, dtype=np.uint8)
        # Bright warm flame spot at lower-right (u ~ 0.80, v ~ 0.72, z = 4.0m)
        depth[46:58, 94:112] = 3.2
        rgb[46:58, 94:112] = [255, 175, 30]

        png_img, meta = ENCODE_DEPTH(depth, rgb, 140.0, DEFAULT_SOUNDSTAGE_DEPTH_MODEL)
        self.assertEqual(png_img.mode, "RGB")
        self.assertEqual(png_img.size, (width, height))
        self.assertTrue(meta["is_metric"])
        self.assertEqual(meta["preset"], DEFAULT_SOUNDSTAGE_DEPTH_MODEL)
        self.assertEqual(meta["f_px"], 140.0)
        self.assertGreater(meta["auto_strength"], 0.4)

        arr = np.asarray(png_img, dtype=np.uint16)
        q = (arr[..., 0] << 8) | arr[..., 1]
        inv_min = float(meta["inv_min"])
        inv_max = float(meta["inv_max"])
        inv_rec = inv_min + (q.astype(np.float32) / 65535.0) * (inv_max - inv_min)

        for y, x, expected_z in ((30, 28, 1.5), (30, 64, 4.0), (36, 96, 25.0)):
            z_rec = 1.0 / max(float(inv_rec[y, x]), 1e-4)
            rel_err = abs(z_rec - expected_z) / expected_z
            self.assertLess(rel_err, 0.015, (expected_z, z_rec, rel_err))

        # Infinite depth top row encodes sky mask = 255 in B channel.
        self.assertEqual(int(arr[4, 64, 2]), 255)
        self.assertLess(meta["sky_dir"]["v"], 0.45)
        self.assertGreater(meta["warm_anchor"]["u"], 0.65)
        self.assertGreater(meta["warm_anchor"]["strength"], 0.15)
        self.assertAlmostEqual(meta["rack_start_z"], 1.5, delta=0.8)

    def test_encode_flat_depth_sets_zero_auto_strength(self):
        depth = np.full((36, 64), 5.0, dtype=np.float32)
        rgb = np.full((36, 64, 3), 120, dtype=np.uint8)
        _, meta = ENCODE_DEPTH(depth, rgb, None, "depthpro2-b")
        self.assertEqual(meta["auto_strength"], 0.0)

    def test_encode_squeezes_leading_singleton_depth_dims(self):
        depth = np.full((1, 36, 64), 3.0, dtype=np.float32)
        rgb = np.full((36, 64, 3), 90, dtype=np.uint8)
        png_img, meta = ENCODE_DEPTH(depth, rgb, 110.0, "depthpro2-l")
        self.assertEqual(png_img.size, (64, 36))
        self.assertEqual(meta["width"], 64)
        self.assertEqual(meta["height"], 36)

    def test_cache_lookup_and_style_scaling(self):
        self.assertEqual(effect_depth.normalize_depth_model("unknown"), DEFAULT_SOUNDSTAGE_DEPTH_MODEL)
        self.assertEqual(effect_depth.normalize_depth_model("depthpro2-l"), "depthpro2-l")

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            png_b, json_b = effect_depth.artifact_paths(folder, "shot_01.jpg", "depthpro2-b")
            png_b.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 18), (64, 0, 0)).save(png_b)
            json_b.write_text(json.dumps({"inv_min": 0.0, "inv_max": 0.5, "auto_strength": 0.9}), encoding="utf-8")

            self.assertIsNone(effect_depth.read_depth(folder, "shot_01.jpg", "depthpro2-s", exact=True))
            fallback = effect_depth.read_depth(folder, "shot_01.jpg", "depthpro2-s", exact=False)
            self.assertIsNotNone(fallback)
            self.assertEqual(fallback["png"], png_b.name)

            meta = fallback["meta"]
            self.assertEqual(effect_depth.effective_meta(meta, "Pixel art")["depth_strength"], 0.0)
            self.assertEqual(effect_depth.effective_meta(meta, "Pixel art")["parallax_scale"], 0.0)
            self.assertEqual(effect_depth.effective_meta(meta, "Anime")["parallax_scale"], 0.65)
            self.assertEqual(effect_depth.effective_meta(meta, "Ink wash")["parallax_scale"], 1.0)

    def test_region_depth_stats_and_ensure_stills_depth(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            still_a = folder / "shot_a.jpg"
            still_b = folder / "shot_b.jpg"
            Image.new("RGB", (64, 36), "gray").save(still_a)
            Image.new("RGB", (64, 36), "blue").save(still_b)

            depth = np.full((36, 64), 24.0, dtype=np.float32)
            depth[:, :32] = 1.5
            rgb = np.full((36, 64, 3), 100, dtype=np.uint8)
            png_img, meta = ENCODE_DEPTH(depth, rgb, 90.0, DEFAULT_SOUNDSTAGE_DEPTH_MODEL)

            png_a, json_a = effect_depth.artifact_paths(folder, still_a.name, DEFAULT_SOUNDSTAGE_DEPTH_MODEL)
            png_a.parent.mkdir(parents=True, exist_ok=True)
            png_img.save(png_a)
            json_a.write_text(json.dumps({**meta, "png": png_a.name}), encoding="utf-8")

            mask_dir = folder / ".effect-masks"
            mask_dir.mkdir(parents=True, exist_ok=True)
            fg_mask = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
            ImageDraw.Draw(fg_mask).rectangle((2, 2, 28, 32), fill=(255, 255, 255, 255))
            fg_mask.save(mask_dir / "fg.png")

            bg_mask = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
            ImageDraw.Draw(bg_mask).rectangle((36, 2, 60, 32), fill=(255, 255, 255, 255))
            bg_mask.save(mask_dir / "bg.png")

            depth_entry = effect_depth.read_depth(folder, still_a.name, DEFAULT_SOUNDSTAGE_DEPTH_MODEL, exact=True)
            fg_stats = effect_depth.region_depth_stats(folder, depth_entry, "fg.png")
            bg_stats = effect_depth.region_depth_stats(folder, depth_entry, "bg.png")
            self.assertEqual(fg_stats["depth_band"], "foreground")
            self.assertAlmostEqual(fg_stats["depth_m"], 1.5, delta=0.1)
            self.assertEqual(bg_stats["depth_band"], "background")
            self.assertAlmostEqual(bg_stats["depth_m"], 24.0, delta=0.6)

            seen = []
            with patch.object(effect_depth, "prepare"), patch.object(
                effect_depth, "estimate_still", side_effect=lambda p, m, s, r: seen.append((Path(p).name, m))
            ):
                done = effect_depth.ensure_stills_depth(
                    folder, [still_a.name, still_b.name, still_b.name], DEFAULT_SOUNDSTAGE_DEPTH_MODEL, Mock(), SimpleNamespace(output_dir=folder)
                )
            self.assertEqual(done, 1)
            self.assertEqual(seen, [("shot_b.jpg", DEFAULT_SOUNDSTAGE_DEPTH_MODEL)])

            with patch.object(effect_depth, "prepare", side_effect=H3Error("missing node")):
                self.assertEqual(
                    effect_depth.ensure_stills_depth(
                        folder, [still_b.name], DEFAULT_SOUNDSTAGE_DEPTH_MODEL, Mock(), SimpleNamespace(output_dir=folder)
                    ),
                    0,
                )

    def test_rebind_stills_preserves_depth_sidecars(self):
        from h3_app.soundstage.visuals import Shot

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_mix = root / "mix_a.mp3"
            new_mix = root / "mix_b.mp3"
            src_img = root / "img.png"
            Image.new("RGB", (32, 18), "red").save(src_img)
            shots = [Shot(0, 48, False, "Prompt 1", "Beat 1", id="shot_1")]
            visuals.keep_stills(old_mix, root, shots, [src_img], {"model": "qwen"}, total_frames=48)
            record = visuals.read_stills(old_mix, root)
            image_name = record["shots"][0]["image"]

            old_folder = visuals.stills_dir(old_mix, root)
            png_path, json_path = effect_depth.artifact_paths(old_folder, image_name, "depthpro2-s")
            png_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 18), (40, 0, 0)).save(png_path)
            json_path.write_text(json.dumps({"inv_min": 0.0, "inv_max": 0.5, "png": png_path.name}), encoding="utf-8")

            visuals.rebind_stills(new_mix, root, shots, previous_audio=old_mix)
            new_folder = visuals.stills_dir(new_mix, root)
            loaded = effect_depth.read_depth(new_folder, image_name, "depthpro2-s", exact=True)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["png"], png_path.name)

    def test_effective_meta_separates_rack_start_diopters_and_caches_region_depth_stats(self):
        meta = effect_depth.effective_meta({
            "inv_min": 0.05, "inv_max": 0.8, "z_p10": 3.0, "z_p90": 15.0,
            "subject_z": 3.2, "rack_start_z": 3.1, "auto_strength": 1.0,
        })
        self.assertGreaterEqual(abs((1.0 / meta["subject_z"]) - (1.0 / meta["rack_start_z"])), 0.119)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth_dir = root / effect_depth.DEPTH_FOLDER
            mask_dir = root / ".effect-masks"
            depth_dir.mkdir()
            mask_dir.mkdir()
            Image.new("RGB", (32, 18), (128, 0, 0)).save(depth_dir / "depth.png")
            Image.new("RGBA", (32, 18), (255, 255, 255, 255)).save(mask_dir / "mask.png")
            entry = {"png": "depth.png", "meta": {"inv_min": 0.1, "inv_max": 0.5, "z_p25": 2.5, "z_p75": 6.0}}
            effect_depth._decoded_depth_grid.cache_clear()
            effect_depth._cached_region_depth_stats.cache_clear()
            with patch.object(effect_depth.Image, "open", wraps=Image.open) as spy_open:
                first = effect_depth.region_depth_stats(root, entry, "mask.png")
                second = effect_depth.region_depth_stats(root, entry, "mask.png")
            self.assertIsNotNone(first)
            self.assertEqual(first, second)
            self.assertEqual(spy_open.call_count, 2)

    def test_ensure_stills_depth_batches_same_size_stills_when_image_batch_available(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            names = []
            for idx in range(3):
                p = folder / f"shot_{idx}.jpg"
                Image.new("RGB", (48, 32), (20 * idx, 40, 60)).save(p)
                names.append(p.name)

            submitted_graphs = []

            def submit(graph, client):
                submitted_graphs.append(graph)
                out_dir = folder / "h3" / "soundstage_depth" / client
                out_dir.mkdir(parents=True, exist_ok=True)
                outputs = {}
                for node_id, spec in graph.items():
                    if spec["class_type"] == effect_depth.DEPTH_NODE:
                        maps = []
                        for i in range(3):
                            fn = f"depth_{i}.png"
                            Image.new("RGB", (48, 32), (80 + i * 10, 0, 0)).save(out_dir / fn)
                            maps.append({"filename": fn, "meta": {"inv_min": 0.05, "inv_max": 0.6, "subject_z": 3.0 + i}})
                        outputs[node_id] = {"depth_maps": maps}
                return {"outputs": outputs}

            services = SimpleNamespace(
                models=SimpleNamespace(ensure_model_keys=Mock()),
                media=SimpleNamespace(stage_file=lambda p, *a, **kw: Path(p).name),
                execution=SimpleNamespace(
                    object_info=lambda: {effect_depth.DEPTH_NODE: {}, "ImageBatch": {}},
                    submit_prompt=submit,
                    poll_comfy_progress=Mock(return_value=[]),
                    wait_for_history=lambda h: h,
                ),
            )
            done = effect_depth.ensure_stills_depth(
                folder, names, "depthpro2-s", services, SimpleNamespace(output_dir=folder)
            )
            self.assertEqual(done, 3)
            self.assertEqual(len(submitted_graphs), 1)
            self.assertTrue(any(spec["class_type"] == "ImageBatch" for spec in submitted_graphs[0].values()))
            for idx, name in enumerate(names):
                loaded = effect_depth.read_depth(folder, name, "depthpro2-s", exact=True)
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["meta"]["subject_z"], 3.0 + idx)

    def test_render_depth_preview_maps_near_far_and_sky_and_downscales(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            depth = np.full((90, 160), 30.0, dtype=np.float32)
            depth[0:18, :] = np.inf
            depth[30:75, 10:70] = 1.4
            rgb = np.full((90, 160, 3), 80, dtype=np.uint8)
            png_img, meta = ENCODE_DEPTH(depth, rgb, 120.0, DEFAULT_SOUNDSTAGE_DEPTH_MODEL)

            png_path, json_path = effect_depth.artifact_paths(folder, "shot_vis.jpg", DEFAULT_SOUNDSTAGE_DEPTH_MODEL)
            png_path.parent.mkdir(parents=True, exist_ok=True)
            png_img.save(png_path)
            json_path.write_text(json.dumps({**meta, "png": png_path.name}), encoding="utf-8")

            entry = effect_depth.read_depth(folder, "shot_vis.jpg", DEFAULT_SOUNDSTAGE_DEPTH_MODEL, exact=True)
            out_file = folder / "vis" / "depth_vis.png"
            rendered = effect_depth.render_depth_preview(folder, entry, out_file, max_side=80)
            self.assertEqual(rendered, out_file)
            with Image.open(out_file) as vis:
                self.assertEqual(vis.size, (80, 45))
                near_px = vis.getpixel((20, 26))
                far_px = vis.getpixel((60, 26))
                sky_px = vis.getpixel((40, 2))
                self.assertGreater(near_px[0], 220)
                self.assertGreater(near_px[1], 190)
                self.assertLess(far_px[0], 60)
                self.assertEqual(sky_px, effect_depth._SKY_VIS_RGB)

    def test_static_shot_index_skips_dissolves_and_active_effects(self):
        from h3_ui.soundstage.effects_export import _static_shot_index

        timeline = [
            {"index": 0, "start": 0.0, "end": 2.0, "fade": 0.0, "effects": []},
            {"index": 1, "start": 2.0, "end": 4.0, "fade": 0.5, "effects": []},
            {"index": 2, "start": 4.0, "end": 6.0, "fade": 0.0, "effects": ["rain"]},
            {"index": 3, "start": 6.0, "end": 8.0, "fade": 0.0, "effects": [], "effect_layers": [{"preset": "fog"}]},
            {"index": 4, "start": 8.0, "end": 10.0, "fade": 0.0, "effects": [], "focus_cues": [{"time": 0, "z": 2.0}]},
        ]
        self.assertEqual(_static_shot_index(timeline, 0.5), 0)
        self.assertEqual(_static_shot_index(timeline, 2.2), -1)  # still dissolving
        self.assertEqual(_static_shot_index(timeline, 2.5), 1)   # dissolve complete, static shot
        self.assertEqual(_static_shot_index(timeline, 4.5), -1)  # has effects
        self.assertEqual(_static_shot_index(timeline, 6.5), -1)  # has effect_layers
        self.assertEqual(_static_shot_index(timeline, 8.5), -1)  # has focus_cues

    def test_enrich_regions_depth_batch_persists_disk_cache_and_invalidates_on_change(self):
        import os

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth_dir = root / effect_depth.DEPTH_FOLDER
            mask_dir = root / ".effect-masks"
            depth_dir.mkdir()
            mask_dir.mkdir()
            depth_path = depth_dir / "shot1.depth.png"
            mask_path = mask_dir / "shot1.region_1.png"
            Image.new("RGB", (32, 18), (200, 0, 0)).save(depth_path)
            Image.new("RGBA", (32, 18), (255, 255, 255, 255)).save(mask_path)
            entry = {"png": depth_path.name, "meta": {"inv_min": 0.05, "inv_max": 0.65, "z_p25": 2.5, "z_p75": 8.0}}
            regions = [{"id": "region_1", "label": "person", "mask": mask_path.name}]

            effect_depth._decoded_depth_grid.cache_clear()
            effect_depth._cached_region_depth_stats.cache_clear()
            effect_depth._clear_region_stats_disk_cache()

            with patch.object(effect_depth.Image, "open", wraps=Image.open) as spy_first:
                first = effect_depth.enrich_regions_depth_batch(root, [(entry, regions)])
            self.assertEqual(spy_first.call_count, 2)
            self.assertIn("depth_m", first[0][0])
            self.assertTrue((depth_dir / effect_depth._REGION_STATS_CACHE_FILE).is_file())

            # Simulate a cold container restart: clear all in-memory caches and re-run.
            effect_depth._decoded_depth_grid.cache_clear()
            effect_depth._cached_region_depth_stats.cache_clear()
            effect_depth._clear_region_stats_disk_cache()
            with patch.object(effect_depth.Image, "open", wraps=Image.open) as spy_second:
                second = effect_depth.enrich_regions_depth_batch(root, [(entry, regions)])
            self.assertEqual(spy_second.call_count, 0)
            self.assertEqual(second, first)

            # Mutating the depth PNG invalidates the cached entry and recomputes depth_m.
            Image.new("RGB", (32, 18), (20, 0, 0)).save(depth_path)
            st = depth_path.stat()
            os.utime(depth_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
            with patch.object(effect_depth.Image, "open", wraps=Image.open) as spy_third:
                third = effect_depth.enrich_regions_depth_batch(root, [(entry, regions)])
            self.assertEqual(spy_third.call_count, 2)
            self.assertGreater(third[0][0]["depth_m"], first[0][0]["depth_m"])

    def test_enrich_regions_depth_batch_does_not_cache_transient_oserror(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth_dir = root / effect_depth.DEPTH_FOLDER
            mask_dir = root / ".effect-masks"
            depth_dir.mkdir()
            mask_dir.mkdir()
            depth_path = depth_dir / "shot1.depth.png"
            mask_path = mask_dir / "shot1.region_1.png"
            Image.new("RGB", (32, 18), (180, 0, 0)).save(depth_path)
            Image.new("RGBA", (32, 18), (255, 255, 255, 255)).save(mask_path)
            entry = {"png": depth_path.name, "meta": {"inv_min": 0.05, "inv_max": 0.65, "z_p25": 2.5, "z_p75": 8.0}}
            regions = [{"id": "region_1", "label": "person", "mask": mask_path.name}]

            effect_depth._decoded_depth_grid.cache_clear()
            effect_depth._cached_region_depth_stats.cache_clear()
            effect_depth._clear_region_stats_disk_cache()

            with patch.object(effect_depth, "_cached_region_depth_stats", side_effect=OSError("transient fuse hiccup")):
                failed = effect_depth.enrich_regions_depth_batch(root, [(entry, regions)])
            self.assertNotIn("depth_m", failed[0][0])
            cache_file = depth_dir / effect_depth._REGION_STATS_CACHE_FILE
            if cache_file.is_file():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                self.assertNotIn(f"{depth_path.name}|{mask_path.name}", cached.get("entries", {}))

            effect_depth._clear_region_stats_disk_cache()
            recovered = effect_depth.enrich_regions_depth_batch(root, [(entry, regions)])
            self.assertIn("depth_m", recovered[0][0])

    def test_moge3_joint_depth_and_normal_runs_in_single_pass(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "stills"
            folder.mkdir()
            still_a = folder / "shot_a.jpg"
            still_b = folder / "shot_b.jpg"
            Image.new("RGB", (48, 32), "gray").save(still_a)
            Image.new("RGB", (48, 32), "navy").save(still_b)

            calls = []
            ensured_keys = []

            def submit_prompt(nodes, client):
                moge_node = next(nid for nid, spec in nodes.items() if spec["class_type"] == effect_depth.MOGE3_NODE)
                inputs = nodes[moge_node]["inputs"]
                calls.append((inputs["preset"], inputs["outputs"]))
                out_dir = root / "h3" / "soundstage_moge3" / client
                out_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(2):
                    Image.new("RGB", (48, 32), (120, 0, 0)).save(out_dir / f"moge3_depth_{idx:05d}_.png")
                    Image.new("RGBA", (48, 32), (128, 128, 255, 255)).save(out_dir / f"moge3_normal_{idx:05d}_.png")
                return {"client": client, "node": moge_node}

            def wait_for_history(prompt):
                return {
                    "outputs": {
                        prompt["node"]: {
                            "depth_maps": [
                                {"filename": "moge3_depth_00000_.png", "meta": {"preset": SOUNDSTAGE_MOGE3_MODEL, "inv_min": 0.0, "inv_max": 0.5}},
                                {"filename": "moge3_depth_00001_.png", "meta": {"preset": SOUNDSTAGE_MOGE3_MODEL, "inv_min": 0.0, "inv_max": 0.5}},
                            ],
                            "normal_maps": [
                                {"filename": "moge3_normal_00000_.png", "meta": {"preset": SOUNDSTAGE_MOGE3_MODEL}},
                                {"filename": "moge3_normal_00001_.png", "meta": {"preset": SOUNDSTAGE_MOGE3_MODEL}},
                            ],
                        }
                    }
                }

            services = SimpleNamespace(
                execution=SimpleNamespace(
                    object_info=lambda: {effect_depth.MOGE3_NODE: {}, "ImageBatch": {}},
                    submit_prompt=submit_prompt,
                    poll_comfy_progress=lambda prompt, nodes: iter(()),
                    wait_for_history=wait_for_history,
                ),
                models=SimpleNamespace(ensure_model_keys=lambda keys: ensured_keys.append(tuple(keys))),
                media=SimpleNamespace(stage_file=lambda p, subdir, reuse=True: Path(p).name),
            )
            depth_count, normal_count = effect_depth.ensure_stills_depth_and_normal(
                folder,
                [still_a.name, still_b.name],
                [still_a.name, still_b.name],
                SOUNDSTAGE_MOGE3_MODEL,
                SOUNDSTAGE_MOGE3_MODEL,
                services,
                SimpleNamespace(output_dir=str(root)),
            )
            self.assertEqual((depth_count, normal_count), (2, 2))
            self.assertEqual(calls, [(SOUNDSTAGE_MOGE3_MODEL, "both")])
            self.assertEqual(ensured_keys, [("soundstage_moge3_vitg",)])
            self.assertEqual(effect_depth.missing_stills(folder, [still_a.name, still_b.name], SOUNDSTAGE_MOGE3_MODEL), [])
            self.assertEqual(effect_normal.missing_stills(folder, [still_a.name, still_b.name], SOUNDSTAGE_MOGE3_MODEL), [])


if __name__ == "__main__":
    unittest.main()
