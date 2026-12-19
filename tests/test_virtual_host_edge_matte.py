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


def test_chroma_key_removes_trapped_antialiased_green_hair_slit_and_rim_spill():
    H, W = 180, 180
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = (0, 177, 64)  # #00B140 chroma green backdrop

    # Dark-brown ponytail / torso silhouette
    rgb[20:160, 45:140] = (46, 36, 32)
    # Black ink outline along top & right edge
    rgb[20:22, 45:140] = (20, 16, 16)
    # Thin 2px stray hair strand trapping an anti-aliased shaded green slit (measured from screenshot)
    rgb[65:125, 40:42] = (38, 30, 28)
    rgb[75:93, 42:46] = (48, 107, 59)  # trapped slit (gdom=48)
    # Solid green-spilled dark-hair rim 3px inside silhouette
    rgb[110:128, 47:50] = (45, 92, 50)
    # Interior green eye well away (>25px) from outer silhouette border
    rgb[52:68, 92:108] = (40, 190, 90)
    # Large forest-green dress block (>2% of image area) touching the bottom border, bounded by ink line art
    rgb[140:180, 73:132] = (20, 16, 16)
    rgb[140:180, 75:130] = (28, 118, 62)

    out_rgb, alpha = slicer._chroma_key_rgba(rgb, mode="balanced")

    # 1. Trapped anti-aliased green hair slit MUST be keyed out cleanly
    assert int(alpha[80:88, 43:45].max()) == 0
    # 2. Solid green-spilled dark-hair rim MUST be despilled (gdom <= 2)
    rim = out_rgb[112:126, 47:50].astype(np.int16)
    rim_gdom = rim[..., 1] - np.maximum(rim[..., 0], rim[..., 2])
    assert int(rim_gdom.max()) <= 2
    # 3. No visible green residue (gdom > 15) anywhere on opaque hair pixels
    hair = out_rgb[70:130, 40:60].astype(np.int16)
    hair_a = alpha[70:130, 40:60] > 128
    hair_gdom = hair[..., 1] - np.maximum(hair[..., 0], hair[..., 2])
    assert int((hair_gdom[hair_a] > 15).sum()) == 0
    # 4. Non-green black ink outline stays 100% bit-exact
    np.testing.assert_array_equal(out_rgb[20, 90], rgb[20, 90])
    # 5. Interior green eye and large bottom green dress stay solid & untouched
    assert int(alpha[58:62, 98:102].min()) == 255
    np.testing.assert_array_equal(out_rgb[60, 100], rgb[60, 100])
    assert int(alpha[155:170, 90:115].min()) == 255
    np.testing.assert_array_equal(out_rgb[160, 100], rgb[160, 100])


def test_recover_iris_outline_ring_absorbs_black_ring_without_eating_lashes():
    from scipy import ndimage

    H, W = 120, 160
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = 64, 80

    # Oval eye opening (sclera + iris) where the large chibi iris spans top-to-bottom
    eye_oval = ((xx - cx) / 52.0) ** 2 + ((yy - cy) / 27.0) ** 2 <= 1.0
    # Large chibi iris in center with a 3px #000000 outline ring separating left/right sclera
    dist_c = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ir_raw = (dist_c <= 25.0) & eye_oval
    ring_true = (dist_c > 25.0) & (dist_c <= 28.0) & eye_oval
    scl_m = eye_oval & (dist_c > 28.0)

    # Thick upper eyelash band curving along the exterior top rim of the eye opening
    upper_lash = (
        (((xx - cx) / 56.0) ** 2 + ((yy - (cy - 4)) / 32.0) ** 2 <= 1.0)
        & (~eye_oval)
        & (yy < cy - 6)
    )
    lashes_m = ring_true | upper_lash
    eye_gate = np.ones((H, W), dtype=bool)

    # Sanity: without ring recovery, opening is split into 3 disconnected pieces
    _, n_before = ndimage.label((scl_m | ir_raw) & (~lashes_m))
    assert n_before >= 3

    ring = slicer._recover_iris_outline_ring(scl_m, ir_raw, eye_gate, np.zeros((H, W), dtype=bool))
    ir_m = slicer._fill_holes(ir_raw | ring) & eye_gate
    eye_lashes_pool = lashes_m & (~ring)
    scl_opening = slicer._fill_holes((scl_m | ir_m) & (~eye_lashes_pool)) & eye_gate

    # 1. All interior side-ring pixels between iris and sclera are recovered
    side_ring = ring_true & (np.abs(yy - cy) <= 10)
    assert np.all(ring[side_ring])
    # 2. Resulting sclera opening is a single connected component (zero vertical slits)
    _, n_after = ndimage.label(scl_opening)
    assert n_after == 1
    # 3. Exterior upper eyelash band remains intact and is NOT eaten into ir_m or scl_opening
    assert int((upper_lash & ring).sum()) == 0
    assert int((upper_lash & eye_lashes_pool).sum()) == int(upper_lash.sum())
    assert int((upper_lash & scl_opening).sum()) == 0
    # 4. Sclera erase clears the dark iris outline ring cleanly
    base_rgb = np.full((H, W, 3), (248, 248, 250), dtype=np.uint8)
    base_rgb[ring_true] = (20, 14, 12)
    erase_ir = slicer._dilate_mask(ir_m, size=3) & scl_opening
    eye_rgb = base_rgb.copy()
    eye_rgb[erase_ir] = (248, 248, 250)
    assert int((eye_rgb[side_ring, 0] < 200).sum()) == 0


def test_enclosed_pupil_hole_stays_inside_iris_and_clears_from_sclera():
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = 48, 64

    eye_oval = ((xx - cx) / 42.0) ** 2 + ((yy - cy) / 22.0) ** 2 <= 1.0
    dist_c = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    # Cyan iris with an enclosed #000000 pupil hole labeled as lashes (Duke / Vale pattern)
    pupil_m = dist_c <= 6.0
    ir_seed = (dist_c <= 18.0) & (~pupil_m)
    scl_m = eye_oval & (dist_c > 18.0)
    upper_lash = (
        (((xx - cx) / 45.0) ** 2 + ((yy - (cy - 4)) / 24.0) ** 2 <= 1.0)
        & (~eye_oval)
        & (yy < cy - 5)
    )
    lashes_m = pupil_m | upper_lash
    eye_gate = np.ones((H, W), dtype=bool)

    ir_filled = slicer._fill_holes(ir_seed) & eye_gate
    pupil_holes = ir_filled & (~ir_seed)
    eye_lashes_raw = lashes_m & (~pupil_holes)
    ir_raw = ir_filled & (~eye_lashes_raw)
    iris_ring = slicer._recover_iris_outline_ring(scl_m, ir_raw, eye_gate, np.zeros((H, W), dtype=bool))
    ir_m = slicer._fill_holes(ir_raw | iris_ring) & eye_gate
    eye_lashes_pool = eye_lashes_raw & (~iris_ring)
    scl_opening = slicer._fill_holes((scl_m | ir_m) & (~eye_lashes_pool)) & eye_gate

    # 1. Enclosed pupil stays inside moving iris, NOT in static lashes
    assert np.all(ir_m[pupil_m])
    assert int((eye_lashes_pool & pupil_m).sum()) == 0
    # 2. Exterior upper lash stays untouched in eye_lashes_pool
    assert int((eye_lashes_pool & upper_lash).sum()) == int(upper_lash.sum())
    # 3. Erasing ir_m clears the dark pupil dot cleanly from open sclera
    base_rgb = np.full((H, W, 3), (246, 241, 236), dtype=np.uint8)
    base_rgb[pupil_m] = (10, 10, 12)
    eye_rgb = base_rgb.copy()
    eye_rgb[ir_m & scl_opening] = (246, 241, 236)
    assert int((eye_rgb[pupil_m, 0] < 200).sum()) == 0
