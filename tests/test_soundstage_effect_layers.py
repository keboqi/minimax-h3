"""Tests for deterministic 2.5D depth-layer packing, hero subject_z fix, and export wiring."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from h3_app.soundstage.geometry.depth import DEPTH_FOLDER
from h3_app.soundstage.effect_regions import MASK_FOLDER
from h3_app.soundstage.geometry import layers as depth_layers
from h3_ui.soundstage.effects_export import EffectScene, _build_scene_assets
from h3_ui.soundstage.page_video import _refine_subject_meta


def _write_rg8_depth(path: Path, d_norm: np.ndarray) -> None:
    u16 = np.clip(np.round(d_norm * 65535.0), 0, 65535).astype(np.uint16)
    rg = np.zeros((*d_norm.shape, 3), dtype=np.uint8)
    rg[..., 0] = (u16 >> 8).astype(np.uint8)
    rg[..., 1] = (u16 & 0xFF).astype(np.uint8)
    Image.fromarray(rg, mode="RGB").save(path)


def _write_alpha_mask(path: Path, mask_bool: np.ndarray) -> None:
    rgba = np.zeros((*mask_bool.shape, 4), dtype=np.uint8)
    rgba[..., 3] = np.where(mask_bool, 255, 0).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(path)


def _make_scene_3layer(tmp_path: Path):
    """Create a synthetic 3-plane scene:
    - L0 dark blue opera hall (inv_d=0.05)
    - L1 white-suited character on left half (inv_d=0.45)
    - L2 dark foreground gavel overlapping RIGHT edge of character AND hanging out over dark hall (inv_d=0.75)
    """
    H, W = 240, 320
    rgb = np.full((H, W, 3), [30, 35, 55], dtype=np.uint8)  # dark background
    d = np.full((H, W), 0.05, dtype=np.float32)

    char_m = np.zeros((H, W), dtype=bool)
    char_m[40:210, 80:190] = True
    rgb[char_m] = [225, 220, 210]  # white suit
    d[char_m] = 0.45

    gavel_m = np.zeros((H, W), dtype=bool)
    gavel_m[90:160, 150:250] = True  # half over white suit (150..190), half over dark hall (190..250)
    rgb[gavel_m] = [20, 15, 12]
    d[gavel_m] = 0.75

    image_name = "shot-001.jpg"
    depth_name = f"{image_name}.aaaaaaaaaaaaaaaa.depth.png"
    depth_json_name = f"{image_name}.aaaaaaaaaaaaaaaa.depth.json"
    (tmp_path / DEPTH_FOLDER).mkdir(parents=True, exist_ok=True)
    (tmp_path / MASK_FOLDER).mkdir(parents=True, exist_ok=True)

    Image.fromarray(rgb, mode="RGB").save(tmp_path / image_name, quality=98)
    _write_rg8_depth(tmp_path / DEPTH_FOLDER / depth_name, d)
    (tmp_path / DEPTH_FOLDER / depth_json_name).write_text(
        json.dumps({"inv_min": 0.0, "inv_max": 2.0, "subject_z": 10.0}),
        encoding="utf-8",
    )

    m_char = f"{image_name}.11111111111111111111111111111111.region_1.png"
    m_gavel = f"{image_name}.22222222222222222222222222222222.region_2.png"
    _write_alpha_mask(tmp_path / MASK_FOLDER / m_char, char_m | gavel_m)
    _write_alpha_mask(tmp_path / MASK_FOLDER / m_gavel, gavel_m)

    regions = [
        {"id": "region_1", "label": "Vale", "role": "character", "mask": m_char, "depth_m": 1.11},
        {"id": "region_2", "label": "hammer", "role": "object", "mask": m_gavel, "depth_m": 0.67},
    ]
    return image_name, depth_name, regions, rgb, char_m, gavel_m


def test_3layer_voronoi_scoping_and_signature_invalidation(tmp_path: Path):
    image_name, depth_name, regions, rgb, char_m, gavel_m = _make_scene_3layer(tmp_path)
    assert depth_layers.inspect_layers(tmp_path, image_name, depth_name, regions=regions)["status"] == "missing"

    info = depth_layers.generate_still_layers(tmp_path, image_name, depth_name, regions=regions)
    assert info["status"] == "ready"
    assert info["count"] == 3
    assert info["hero_z"] < 2.0  # fixed from 10.0m background
    assert info["depth_file"].endswith(".webp")
    for entry in info["layers"]:
        assert entry["file"].endswith(".webp")

    depth_dir = tmp_path / DEPTH_FOLDER
    l0 = np.array(Image.open(depth_dir / info["layers"][0]["file"]))
    l1 = np.array(Image.open(depth_dir / info["layers"][1]["file"]))
    l2 = np.array(Image.open(depth_dir / info["layers"][2]["file"]))
    ld = np.array(Image.open(depth_dir / info["depth_file"]))

    # Zero-angle composite closely matches original still (lossy RGB WebP q92/94 + lossless alpha)
    comp = l0.astype(np.float32)
    for fg in (l1, l2):
        a = fg[..., 3:4].astype(np.float32) / 255.0
        comp = fg[..., :3].astype(np.float32) * a + comp * (1.0 - a)
    orig = np.array(Image.open(tmp_path / image_name), dtype=np.float32)
    assert float(np.abs(comp - orig).mean()) < 1.2

    # Critical Voronoi guarantee: right side of gavel over dark hall MUST have L1 alpha == 0 (no white halo!)
    over_hall = gavel_m.copy()
    over_hall[:, :210] = False  # well inside hall side (x >= 210, far from suit edge at x=190)
    assert float((l1[..., 3][over_hall] > 12).mean()) == 0.0

    # Left side of gavel over white suit MUST have L1 extended with bright white suit RGB!
    over_suit = gavel_m.copy()
    over_suit[:, 175:] = False  # x in [150..174], right next to suit edge at x=149
    assert float((l1[..., 3][over_suit] > 200).mean()) > 0.95
    assert float(l1[..., :3][over_suit].mean()) > 190.0

    # Packed depth unpacks cleanly for all 3 channels
    for idx, meta in enumerate(info["layers"]):
        d_min, d_max = meta["d_min"], meta["d_max"]
        unpacked = d_min + (ld[..., idx].astype(np.float32) / 255.0) * (d_max - d_min)
        assert unpacked.min() >= d_min - 1e-3 and unpacked.max() <= d_max + 1e-3

    # Editing mask content invalidates status -> outdated
    _write_alpha_mask(tmp_path / MASK_FOLDER / regions[1]["mask"], gavel_m[:, ::-1])
    stale = depth_layers.inspect_layers(tmp_path, image_name, depth_name, regions=regions)
    assert stale["status"] == "outdated"
    assert stale["reason"] == "segments_changed"


def test_depth_channel_handles_saturated_plane_and_preserves_adjacent_channels():
    packed = np.zeros((3, 5, 3), dtype=np.uint8)
    depth = np.ones((6, 10), dtype=np.float32)
    with np.errstate(all="raise"):
        bounds = depth_layers._pack_depth_channel(packed[..., 1], depth, depth > 0)
    assert bounds == {"d_min": 1.0, "d_max": 1.0, "d_med": 1.0}
    assert not packed.any()

    ramp = np.linspace(0.2, 0.8, 15, dtype=np.float32).reshape(3, 5)
    bounds = depth_layers._pack_depth_channel(packed[..., 1], ramp, ramp > 0)
    decoded = bounds["d_min"] + packed[..., 1] / 255 * (bounds["d_max"] - bounds["d_min"])
    np.testing.assert_allclose(decoded, ramp, atol=0.6 / 510 + 1e-6)
    assert not packed[..., (0, 2)].any()


def test_flat_scene_detected_as_single_layer(tmp_path: Path):
    H, W = 128, 160
    image_name = "flat.jpg"
    depth_name = f"{image_name}.bbbbbbbbbbbbbbbb.depth.png"
    (tmp_path / DEPTH_FOLDER).mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((H, W, 3), 120, dtype=np.uint8), mode="RGB").save(tmp_path / image_name)
    _write_rg8_depth(tmp_path / DEPTH_FOLDER / depth_name, np.full((H, W), 0.30, dtype=np.float32))
    (tmp_path / DEPTH_FOLDER / f"{image_name}.bbbbbbbbbbbbbbbb.depth.json").write_text(
        json.dumps({"inv_min": 0.0, "inv_max": 1.0, "subject_z": 3.33}),
        encoding="utf-8",
    )
    info = depth_layers.generate_still_layers(tmp_path, image_name, depth_name)
    assert info["status"] == "single_layer"
    assert info["count"] == 1


def test_bimodal_thin_prop_depth_repair():
    H, W = 120, 160
    rgb = np.full((H, W, 3), 128, dtype=np.float32) / 255.0
    d = np.full((H, W), 0.12, dtype=np.float32)  # bg z=4.17m
    char_m = np.zeros((H, W), dtype=bool)
    char_m[50:110, 40:100] = True
    d[char_m] = 0.33  # char z=1.52m
    spoon_m = np.zeros((H, W), dtype=bool)
    spoon_m[20:60, 60:68] = True
    d[spoon_m] = 0.12
    d[48:60, 60:68] = 0.36  # bottom 25% touches hand (z=1.39m) -> bimodal!
    repaired, did = depth_layers.repair_thin_object_depth(rgb, d, spoon_m, char_m, 0.0, 2.0)
    assert did is True
    assert float(np.median(repaired[spoon_m])) >= 0.30


def test_refine_subject_meta_fixes_character_and_object_roles():
    meta = {"subject_z": 10.34, "subject_uv": [0.5, 0.5], "sky_fraction": 0.0}
    enhanced = {
        "person_labels": ("person",),
        "regions": [
            {"id": "region_1", "label": "Vale", "role": "character", "depth_m": 1.09, "box": [0.2, 0.1, 0.6, 0.8]},
        ],
    }
    out = _refine_subject_meta(dict(meta), enhanced)
    assert out["subject_z"] == 1.09

    enhanced_obj = {
        "person_labels": ("person",),
        "regions": [
            {"id": "region_1", "label": "pet dragon", "role": "object", "depth_m": 2.27, "box": [0.3, 0.3, 0.7, 0.7]},
        ],
    }
    out_obj = _refine_subject_meta({"subject_z": 15.67, "sky_fraction": 0.0}, enhanced_obj)
    assert out_obj["subject_z"] == 2.27


def test_export_maps_depth_layers_and_tracks_revision(tmp_path: Path):
    image_name, depth_name, regions, *_ = _make_scene_3layer(tmp_path)
    info = depth_layers.generate_still_layers(tmp_path, image_name, depth_name, regions=regions)
    shot = {
        "index": 0,
        "start": 0.0,
        "end": 3.0,
        "depth_file": depth_name,
        "depth_layers": {
            "count": info["count"],
            "depth_file": info["depth_file"],
            "depth_url": depth_layers.layer_url("demo", info["depth_file"]),
            "layers": [
                {**e, "url": depth_layers.layer_url("demo", e["file"])}
                for e in info["layers"]
            ],
        },
    }
    scene_a = EffectScene(stills_revision="r1", shots=[shot], sounds=[])
    shot_b = {**shot, "depth_layers": {**shot["depth_layers"], "depth_file": "changed.png"}}
    scene_b = EffectScene(stills_revision="r1", shots=[shot_b], sounds=[])
    assert scene_a.revision != scene_b.revision

    assets = _build_scene_assets([shot], [str(tmp_path / image_name)], stills_folder=tmp_path)
    dl = assets["timeline"][0]["depth_layers"]
    depths_by_url = assets["depths_by_url"]
    assert dl["depth_url"].startswith("/depth/")
    assert dl["depth_url"] in depths_by_url
    assert len(dl["layers"]) == 3
    for entry in dl["layers"]:
        assert entry["url"].startswith("/depth/")
        assert entry["url"] in depths_by_url
