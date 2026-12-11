"""Unit tests for MoGe-3 surface normal artifact encoding, opt-in cache, sidecar migration, and batch estimation."""

import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from h3_app.soundstage import visuals
from h3_models import (
    DEFAULT_SOUNDSTAGE_NORMAL_MODEL,
    SOUNDSTAGE_MOGE3_MODEL,
    SOUNDSTAGE_NORMAL_MODEL_OFF,
)
from h3_ui.soundstage import effect_normal
from h3_ui.soundstage.effects_export import EffectScene


def _load_normal_encoder():
    source = Path(__file__).resolve().parents[1] / "custom_nodes/H3Acceleration/__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    func = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_encode_moge_normal_artifacts"
    )
    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_encode_moge_normal_artifacts"]


ENCODE_NORMAL = _load_normal_encoder()


class SoundStageEffectNormalTests(unittest.TestCase):
    def test_encode_moge_normal_artifacts_hemisphere_grazing_and_rgba_mask(self):
        height, width = 20, 24
        normals = np.zeros((height, width, 3), dtype=np.float32)
        normals[:, :] = [0.0, 0.0, -1.0]  # front-facing in OpenCV camera space
        normals[0:4, 0:8] = [0.6, -0.8, 0.0]  # right + upward-facing
        normals[4:8, 0:8] = [0.0, 0.0, 1.0]  # purely backfacing -> degenerate fallback (0, 0, -1)
        normals[8:12, 0:8] = [np.nan, 0.0, -1.0]  # invalid NaN -> alpha=0 fallback
        normals[16:20, 0:8] = [0.96, 0.0, 0.28]  # wide-angle grazing +X normal (nz > 0) -> must keep +X azimuth!

        mask = np.ones((height, width), dtype=np.float32)
        mask[12:16, 0:8] = 0.2  # float sigmoid mask <= 0.5 -> alpha=0 masked out

        png_img, meta = ENCODE_NORMAL(normals, mask, SOUNDSTAGE_MOGE3_MODEL)
        self.assertEqual(png_img.mode, "RGBA")
        self.assertEqual(png_img.size, (width, height))
        self.assertEqual(meta["preset"], SOUNDSTAGE_MOGE3_MODEL)
        self.assertEqual(meta["encoding"], "view_opencv_hemisphere_rgba")
        self.assertLess(meta["valid_fraction"], 1.0)

        arr = np.asarray(png_img, dtype=np.uint8)
        # Front-facing (0, 0, -1) -> (128, 128, 255, 255)
        self.assertEqual(tuple(int(v) for v in arr[2, 16]), (128, 128, 255, 255))
        # Right + upward (0.6, -0.8, 0.0) -> R ~ 204, G ~ 26, B = 0, A = 255
        self.assertAlmostEqual(int(arr[2, 4, 0]), 204, delta=1)
        self.assertAlmostEqual(int(arr[2, 4, 1]), 26, delta=1)
        self.assertEqual(int(arr[2, 4, 2]), 0)
        self.assertEqual(int(arr[2, 4, 3]), 255)
        # Purely backfacing (0, 0, +1) -> fallback (128, 128, 255, 255)
        self.assertEqual(tuple(int(v) for v in arr[6, 4]), (128, 128, 255, 255))
        # NaN and masked pixels encode alpha = 0 so fsBakeNormalAo blends back to Depth Pro 2 normals
        self.assertEqual(tuple(int(v) for v in arr[10, 4]), (128, 128, 255, 0))
        self.assertEqual(tuple(int(v) for v in arr[14, 4]), (128, 128, 255, 0))
        # Grazing perspective +X normal [0.96, 0.0, +0.28] projects to (+1, 0, 0) instead of flipping 180 deg to (-1, 0, 0)!
        self.assertEqual(tuple(int(v) for v in arr[18, 4]), (255, 128, 0, 255))

    def test_opt_in_default_off_mode_and_cache_lookup(self):
        self.assertEqual(DEFAULT_SOUNDSTAGE_NORMAL_MODEL, SOUNDSTAGE_NORMAL_MODEL_OFF)
        self.assertEqual(effect_normal.normalize_normal_model("unknown"), SOUNDSTAGE_NORMAL_MODEL_OFF)
        self.assertEqual(effect_normal.normalize_normal_model(SOUNDSTAGE_NORMAL_MODEL_OFF), SOUNDSTAGE_NORMAL_MODEL_OFF)
        self.assertEqual(effect_normal.normalize_normal_model(SOUNDSTAGE_MOGE3_MODEL), SOUNDSTAGE_MOGE3_MODEL)
        self.assertEqual(effect_normal.normalize_normal_model("moge2-vitl"), SOUNDSTAGE_MOGE3_MODEL)
        self.assertFalse(effect_normal.is_enabled(DEFAULT_SOUNDSTAGE_NORMAL_MODEL))
        self.assertFalse(effect_normal.is_enabled(SOUNDSTAGE_NORMAL_MODEL_OFF))
        self.assertTrue(effect_normal.is_enabled(SOUNDSTAGE_MOGE3_MODEL))
        self.assertTrue(effect_normal.is_enabled("moge2-vitl"))

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            still = folder / "shot_01.jpg"
            Image.new("RGB", (32, 18), "gray").save(still)

            # When disabled ("off"), no missing stills and no read.
            self.assertEqual(effect_normal.missing_stills(folder, [still.name], SOUNDSTAGE_NORMAL_MODEL_OFF), [])
            self.assertIsNone(effect_normal.read_normal(folder, still.name, SOUNDSTAGE_NORMAL_MODEL_OFF))
            self.assertEqual(
                effect_normal.ensure_stills_normal(folder, [still.name], SOUNDSTAGE_NORMAL_MODEL_OFF, Mock(), SimpleNamespace(output_dir=tmp)),
                0,
            )

            # When enabled ("moge3-vitg") and cached, exact lookup succeeds.
            png_path, json_path = effect_normal.artifact_paths(folder, still.name, SOUNDSTAGE_MOGE3_MODEL)
            png_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 18), (128, 128, 255)).save(png_path)
            json_path.write_text(json.dumps({"png": png_path.name, "preset": SOUNDSTAGE_MOGE3_MODEL}), encoding="utf-8")

            loaded = effect_normal.read_normal(folder, still.name, SOUNDSTAGE_MOGE3_MODEL, exact=True)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["png"], png_path.name)
            self.assertEqual(effect_normal.missing_stills(folder, [still.name], SOUNDSTAGE_MOGE3_MODEL), [])

    def test_rebind_stills_migrates_effect_normals_sidecars(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_mix = root / "mix_v1.wav"
            new_mix = root / "mix_v2.wav"
            old_mix.write_bytes(b"RIFF")
            new_mix.write_bytes(b"RIFF")
            src_img = root / "drawn.png"
            Image.new("RGB", (64, 36), "navy").save(src_img)

            old_shots = [visuals.Shot(0, 48, False, "Night street", "Opening", id="s1")]
            visuals.keep_stills(old_mix, root, old_shots, [src_img], {"model": "qwen"}, total_frames=48)
            record = visuals.read_stills(old_mix, root)
            still_name = record["shots"][0]["image"]
            old_folder = visuals.stills_dir(old_mix, root)

            png_path, json_path = effect_normal.artifact_paths(old_folder, still_name, SOUNDSTAGE_MOGE3_MODEL)
            png_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (64, 36), (128, 128, 255, 255)).save(png_path)
            json_path.write_text(json.dumps({"png": png_path.name, "preset": SOUNDSTAGE_MOGE3_MODEL}), encoding="utf-8")

            new_shots = [visuals.Shot(0, 60, False, "Night street", "Opening", id="s1")]
            visuals.rebind_stills(new_mix, root, new_shots, previous_audio=old_mix, previous_shots=old_shots)
            new_folder = visuals.stills_dir(new_mix, root)
            migrated = effect_normal.read_normal(new_folder, still_name, SOUNDSTAGE_MOGE3_MODEL, exact=True)
            self.assertIsNotNone(migrated)
            self.assertEqual(migrated["png"], png_path.name)

    def test_ensure_stills_normal_gracefully_skips_missing_node_and_commits_batch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "stills"
            folder.mkdir()
            still_a = folder / "shot_a.jpg"
            still_b = folder / "shot_b.jpg"
            Image.new("RGB", (48, 32), "gray").save(still_a)
            Image.new("RGB", (48, 32), "blue").save(still_b)

            # Graceful skip when node is not installed in ComfyUI.
            missing_node_services = SimpleNamespace(
                execution=SimpleNamespace(object_info=lambda: {"LoadImage": {}}),
                models=SimpleNamespace(ensure_model_keys=Mock()),
                media=SimpleNamespace(stage_file=Mock()),
            )
            skipped = effect_normal.ensure_stills_normal(
                folder, [still_a.name], SOUNDSTAGE_MOGE3_MODEL,
                missing_node_services, SimpleNamespace(output_dir=str(root)),
            )
            self.assertEqual(skipped, 0)

            # Full batch commit when node is available.
            seen_outputs_modes = []

            def submit_prompt(nodes, client):
                out_dir = root / "h3" / "soundstage_normal" / client
                out_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(2):
                    Image.new("RGB", (48, 32), (128, 128, 255)).save(out_dir / f"normal_normal_{idx:05d}_.png")
                normal_node = next(nid for nid, spec in nodes.items() if spec["class_type"] == effect_normal.NORMAL_NODE)
                seen_outputs_modes.append(nodes[normal_node]["inputs"]["outputs"])
                return {"client": client, "normal_node": normal_node}

            def wait_for_history(prompt):
                return {
                    "outputs": {
                        prompt["normal_node"]: {
                            "normal_maps": [
                                {"filename": "normal_normal_00000_.png", "meta": {"preset": SOUNDSTAGE_MOGE3_MODEL}},
                                {"filename": "normal_normal_00001_.png", "meta": {"preset": SOUNDSTAGE_MOGE3_MODEL}},
                            ]
                        }
                    }
                }

            services = SimpleNamespace(
                execution=SimpleNamespace(
                    object_info=lambda: {effect_normal.NORMAL_NODE: {}, "ImageBatch": {}},
                    submit_prompt=submit_prompt,
                    poll_comfy_progress=lambda prompt, nodes: iter(()),
                    wait_for_history=wait_for_history,
                ),
                models=SimpleNamespace(ensure_model_keys=Mock()),
                media=SimpleNamespace(stage_file=lambda p, subdir, reuse=True: Path(p).name),
            )
            count = effect_normal.ensure_stills_normal(
                folder, [still_a.name, still_b.name], SOUNDSTAGE_MOGE3_MODEL,
                services, SimpleNamespace(output_dir=str(root)),
            )
            self.assertEqual(count, 2)
            self.assertEqual(seen_outputs_modes, ["normal"])
            self.assertEqual(effect_normal.missing_stills(folder, [still_a.name, still_b.name], SOUNDSTAGE_MOGE3_MODEL), [])

    def test_effect_scene_revision_tracks_normal_file_not_url(self):
        base = {"shot_id": "s1", "effects": ["light_3d"]}
        s_none = EffectScene("rev1", [base], [])
        s_norm_a = EffectScene("rev1", [{**base, "normal_file": "a.normal.png", "normal_url": "/u1"}], [])
        s_norm_a2 = EffectScene("rev1", [{**base, "normal_file": "a.normal.png", "normal_url": "/u2"}], [])
        self.assertNotEqual(s_none.revision, s_norm_a.revision)
        self.assertEqual(s_norm_a.revision, s_norm_a2.revision)


if __name__ == "__main__":
    unittest.main()
