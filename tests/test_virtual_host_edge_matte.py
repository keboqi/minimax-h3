"""Tests for shared edge_matte primitives and Virtual Host v1/v2 quality upgrades."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from h3_app.imaging import edge_matte
from h3_app.virtual_hosts import nextgen, slicer
from h3_app.virtual_hosts.store import VirtualHostStore


def test_unmix_preserves_ink_and_bleed_eliminates_black_rgb():
    H, W = 32, 32
    rgb = np.zeros((H, W, 3), dtype=np.float32)  # transparent black background
    alpha = np.zeros((H, W), dtype=np.float32)
    # Solid interior with dark ink line (alpha=1.0)
    rgb[8:24, 8:24] = (0.85, 0.35, 0.25)
    alpha[8:24, 8:24] = 1.0
    rgb[12:20, 12:14] = (0.04, 0.03, 0.03)  # dark ink line

    # Semi-transparent green-contaminated border pixel (alpha=0.5)
    rgb[7, 10:22] = (0.42, 0.55, 0.12)
    alpha[7, 10:22] = 0.50
    band = (alpha > 0.05) & (alpha < 0.85)

    unmixed = edge_matte.unmix_foreground(rgb, alpha, band, radius=4, bg_color=(0.0, 177.0 / 255.0, 64.0 / 255.0))
    # Dark ink pixels (alpha >= 0.85) MUST remain 100% bit-exact
    np.testing.assert_array_equal(unmixed[12:20, 12:14], rgb[12:20, 12:14])
    # Semi-transparent green-spilled edge reduces green excess relative to original
    assert unmixed[7, 15, 1] < rgb[7, 15, 1]

    bled = edge_matte.bleed_transparent_rgb(unmixed, alpha, alpha_thresh=0.05)
    # Transparent pixel adjacent to silhouette MUST inherit foreground RGB, NOT black (0,0,0)
    assert float(bled[6, 15].sum()) > 0.2


def test_chroma_key_preserves_interior_green_and_bleeds_edge_rgb():
    H, W = 96, 96
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = (0, 177, 64)  # chroma green background
    # Character body (warm skin) with bright green interior eye/shirt patch
    rgb[20:76, 24:72] = (230, 185, 155)
    rgb[38:56, 38:58] = (40, 190, 90)
    # Dark ink outline around character
    rgb[20:22, 24:72] = (20, 16, 16)

    out_rgb, alpha = slicer._chroma_key_rgba(rgb, mode="balanced")
    # Background corners keyed out cleanly
    assert alpha[2, 2] == 0
    # Interior green patch protected at full opacity and untouched RGB
    assert alpha[45, 48] == 255
    np.testing.assert_array_equal(out_rgb[45, 48], rgb[45, 48])
    # Ink outline pixel preserved bit-exact
    assert alpha[20, 48] >= 220
    # Transparent pixel immediately outside silhouette bled from foreground (not pure chroma green)
    outside_px = out_rgb[18, 48].astype(np.int16)
    assert outside_px[1] - max(outside_px[0], outside_px[2]) < 40


def test_inpaint_skin_region_smooth_gradient_without_hair_bleed():
    H, W = 80, 80
    # Smooth horizontal skin lighting gradient from x=0 (180) to x=79 (230)
    ramp = np.linspace(180, 230, W, dtype=np.float32)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[..., 0] = ramp[None, :].astype(np.uint8)
    rgb[..., 1] = (ramp * 0.80)[None, :].astype(np.uint8)
    rgb[..., 2] = (ramp * 0.68)[None, :].astype(np.uint8)

    # Dark hair strip strictly OUTSIDE skin_mask right above the hole
    skin_mask = np.ones((H, W), dtype=bool)
    skin_mask[:28, :] = False
    rgb[:28, :] = (12, 10, 18)

    hole_mask = np.zeros((H, W), dtype=bool)
    hole_mask[32:44, 30:50] = True
    rgb[hole_mask] = (40, 20, 20)  # old brow/mouth stroke

    out = slicer._inpaint_skin_region(rgb, hole_mask, skin_mask)
    filled_patch = out[34:42, 32:48, 0].astype(np.float32)
    # Must match smooth skin brightness (~205), zero dark-hair bleed (<150)!
    assert float(filled_patch.min()) > 175.0
    assert abs(float(filled_patch.mean()) - 205.0) < 12.0
    # Right side of gradient inside hole should stay brighter than left side
    assert float(filled_patch[:, -3:].mean()) > float(filled_patch[:, :3].mean())


def test_nextgen_pack_emits_webp_and_loads_in_store(tmp_path: Path):
    cw, ch = 160, 200
    rng = np.random.default_rng(7)

    def _sheet(box, base_color):
        arr = np.zeros((ch, cw, 4), dtype=np.uint8)
        x0, y0, x1, y1 = box
        # Add subtle painted texture so WebP vs PNG compression ratio is realistic
        noise = rng.integers(-8, 9, size=(y1 - y0, x1 - x0, 3), dtype=np.int16)
        patch = np.clip(np.asarray(base_color, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
        arr[y0:y1, x0:x1, :3] = patch
        arr[y0:y1, x0:x1, 3] = 255
        return Image.fromarray(arr, mode="RGBA")

    part_sheets = {
        "body_inner": _sheet((30, 100, 130, 195), (60, 90, 140)),
        "face_base": _sheet((45, 35, 115, 110), (235, 195, 170)),
        "hair_bangs": _sheet((40, 20, 120, 75), (85, 50, 130)),
    }
    preview = part_sheets["face_base"]

    webp_bytes, _ = nextgen.pack_nextgen_bcpuppet(
        name="WebP Test", style="anime", canvas_size=(cw, ch), part_sheets=part_sheets, preview_base=preview
    )
    png_bytes, _ = nextgen.pack_nextgen_bcpuppet(
        name="PNG Test", style="anime", canvas_size=(cw, ch), part_sheets=part_sheets, preview_base=preview,
        texture_format="png",
    )
    assert len(webp_bytes) < len(png_bytes)

    with zipfile.ZipFile(io.BytesIO(webp_bytes), "r") as zf:
        model = json.loads(zf.read("model.json").decode("utf-8"))
        assert model["rig_type"] == "mesh_webgl2"
        fb = next(ly for ly in model["layers"] if ly["id"] == "face_base")
        assert fb["texture"].endswith(".webp")
        raw = zf.read(fb["texture"])
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"

    store = VirtualHostStore(tmp_path / "vh_store")
    entry = store.import_custom_bcpuppet("webp_host.bcpuppet", webp_bytes)
    tex_bytes, mime = store.read_texture_bytes(entry["id"], "textures/face_base.webp")
    assert mime == "image/webp" and tex_bytes[:4] == b"RIFF"
    _rev, prev_model, prev_imgs = store.preview_textures(entry["id"], expressions=False)
    assert prev_model["rig_type"] == "mesh_webgl2"
    assert "textures/face_base.webp" in prev_imgs
    # Legacy fallback thumbnail extraction handles v2 .webp seamlessly
    thumb_path, thumb_mime = store.resolve_thumbnail_path(entry["id"])
    assert thumb_path.is_file() and thumb_mime == "image/webp"
