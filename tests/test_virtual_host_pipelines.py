"""Tests for compact multiplexed pipeline, SIFT/RANSAC alignment, and Next-Gen NB3 WebGL2 rig."""

from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest

from h3_app.virtual_hosts import creator, nextgen, prompts, slicer, store as vh_store
from h3_app.virtual_hosts.layers import layer_plan


@pytest.mark.parametrize("preset, count", [("none", 7), ("standard", 9), ("full", 12), ("unknown", 9)])
def test_classic_progress_counts_rendered_edits(preset, count):
    plan = layer_plan("classic", preset)
    assert creator.pipeline_step_count(" CLASSIC ", preset) == len(plan.keys) == count
    assert plan.keys[:3] == ["partmap", "bald", "lids"]
    assert plan.mouths["half"] == "mouth_half"


def test_compact_plan_distinguishes_draft_preset_from_saved_sources(tmp_path: Path):
    for key in ("mux_lids_open", "mux_smile_wide", "mouth_wide", "mouth_round"):
        (tmp_path / f"{key}.png").touch()

    draft = layer_plan("compact", "none")
    assert draft.keys == ["partmap", "bald", "mux_lids_open", "mouth_wide", "mouth_round"]
    assert draft.slice_inputs(tmp_path)["procedural_expressions"] == ()
    saved = layer_plan("compact", "none", saved_dir=tmp_path)
    assert saved.keys == ["partmap", "bald", "mux_lids_open", "mux_smile_wide", "mouth_round"]
    inputs = saved.slice_inputs(tmp_path)
    assert inputs["mouth_paths"]["wide"] == inputs["expression_paths"]["smile"]
    assert inputs["mux_expressions"] == {"smile"}


def test_compact_retry_deduplicates_edits_and_evicts_only_final_failures(tmp_path: Path, monkeypatch):
    plan = layer_plan("compact", "full")
    checkpoint = tmp_path / "pending.json"
    pending = dict.fromkeys(plan.keys, "done")
    checkpoint.write_text(json.dumps(pending), encoding="utf-8")
    attempts = []
    renders = []

    def fail_pack(**kwargs):
        attempts.append(kwargs["auto_regenerate"])
        if len(attempts) == 1:
            raise slicer.LayerQualityError("first", "mouth_wide", "mux_smile_wide")
        raise slicer.LayerQualityError("second", "mouth_round")

    monkeypatch.setattr(creator.vh_decision, "available", lambda: True)
    monkeypatch.setattr(creator.vh_decision, "smart_slice_and_pack", fail_pack)
    with pytest.raises(slicer.LayerQualityError, match="second"):
        creator._pack_rendered_layers(
            plan, tmp_path, name="Host", style="anime", seed=7, auto_regenerate=True,
            render=lambda **kw: renders.append(kw), report=lambda msg: None,
        )
    assert attempts == [True, False]
    assert len(renders) == 1
    assert renders[0]["keys"] == ["mux_smile_wide"]
    assert renders[0]["seed"] == 108
    assert renders[0]["resume"] is False
    del pending["mux_surprised_round"]
    assert json.loads(checkpoint.read_text(encoding="utf-8")) == pending


def _make_portrait_and_partmap(size: tuple[int, int] = (256, 384)):
    """Create a synthetic green-screen portrait and matching 13-color partmap."""
    w, h = size
    base = Image.new("RGB", (w, h), (0, 177, 64))
    pm = Image.new("RGB", (w, h), (0, 177, 64))
    bd = ImageDraw.Draw(base)
    pd = ImageDraw.Draw(pm)

    # Back hair behind neck/shoulders
    bd.rectangle([60, 80, 196, 260], fill=(45, 35, 70))
    pd.rectangle([60, 80, 196, 260], fill=(0, 0, 255))

    # Body/clothing + neck
    bd.rectangle([52, 230, 204, 383], fill=(90, 110, 140))
    pd.rectangle([52, 230, 204, 383], fill=(128, 128, 128))
    # Subtle textured lapel/stripes for SIFT keypoints
    for sx in range(60, 200, 12):
        bd.line([(sx, 240), (sx + 6, 375)], fill=(140, 165, 195), width=2)
    bd.rectangle([108, 195, 148, 245], fill=(242, 206, 184))
    pd.rectangle([108, 195, 148, 245], fill=(255, 128, 0))

    # Face oval
    bd.ellipse([78, 70, 178, 206], fill=(248, 214, 192))
    pd.ellipse([78, 70, 178, 206], fill=(255, 255, 0))

    # Front bangs
    bd.polygon([(74, 70), (182, 70), (176, 108), (140, 96), (112, 110), (80, 104)], fill=(58, 42, 86))
    pd.polygon([(74, 70), (182, 70), (176, 108), (140, 96), (112, 110), (80, 104)], fill=(255, 0, 0))

    # Brows
    bd.rectangle([92, 116, 118, 121], fill=(50, 34, 62))
    bd.rectangle([138, 116, 164, 121], fill=(50, 34, 62))
    pd.rectangle([92, 116, 118, 121], fill=(128, 0, 255))
    pd.rectangle([138, 116, 164, 121], fill=(128, 0, 255))

    # Eyes (sclera + iris + lashes)
    for ex0 in (94, 140):
        bd.ellipse([ex0, 128, ex0 + 22, 146], fill=(250, 250, 252))
        pd.ellipse([ex0, 128, ex0 + 22, 146], fill=(255, 255, 255))
        bd.ellipse([ex0 + 5, 130, ex0 + 17, 144], fill=(42, 110, 196))
        pd.ellipse([ex0 + 5, 130, ex0 + 17, 144], fill=(0, 255, 255))
        bd.line([(ex0, 128), (ex0 + 22, 128)], fill=(22, 18, 28), width=2)
        pd.line([(ex0, 128), (ex0 + 22, 128)], fill=(0, 0, 0), width=2)

    # Closed mouth
    bd.line([(116, 174), (140, 174)], fill=(120, 58, 64), width=2)
    pd.rectangle([116, 172, 140, 177], fill=(128, 0, 0))

    # Bald image (hair removed, shoulders completed)
    bald = base.copy()
    dd = ImageDraw.Draw(bald)
    dd.rectangle([52, 60, 204, 112], fill=(0, 177, 64))
    dd.ellipse([78, 70, 178, 206], fill=(248, 214, 192))

    return base, pm, bald


def test_sift_similarity_registration_recovers_zoom_and_shift():
    base, _, _ = _make_portrait_and_partmap((320, 480))
    # Add rich textured pattern so SIFT has plenty of keypoints
    rng = np.random.default_rng(7)
    arr = np.asarray(base, dtype=np.uint8).copy()
    tex = rng.integers(80, 210, size=(120, 120, 3), dtype=np.uint8)
    arr[280:400, 100:220] = tex
    rgba = np.dstack([arr, np.full((480, 320), 255, dtype=np.uint8)])
    rgba[:40, :, 3] = 0

    # Apply a 1.12x zoom + (11, -9) shift drift
    M_drift = np.array([[1.12, 0.0, 11.0], [0.0, 1.12, -9.0]], dtype=np.float32)
    drifted = slicer._warp_rgba_premultiplied(rgba, M_drift, (320, 480))
    before_err = float(np.abs(drifted[290:390, 110:210, :3].astype(np.float32) - arr[290:390, 110:210].astype(np.float32)).mean())

    registered, info = slicer.register_rgba_similarity(drifted, arr)
    after_err = float(np.abs(registered[290:390, 110:210, :3].astype(np.float32) - arr[290:390, 110:210].astype(np.float32)).mean())

    assert info["fix"] == "sift"
    assert info["inliers"] >= 10
    assert after_err < before_err * 0.25


def test_compact_pipeline_cuts_full_build_to_five_edits_with_mux_and_procedural_expressions(tmp_path: Path, monkeypatch):
    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    base, pm, bald = _make_portrait_and_partmap()
    base_src = tmp_path / "src_base.png"
    base.save(base_src, "PNG")
    draft = creator.import_base_avatar_image(avatar_root=store.root, image_path=base_src, style="anime")

    calls: list[str] = []

    def fake_run_layer_edit(*, prompt: str, width: int, height: int, **_kw) -> Path:
        out = tmp_path / f"gen_{len(calls)}.png"
        if "colour-coded segmentation map" in prompt:
            calls.append("partmap")
            pm.resize((width, height), Image.Resampling.NEAREST).save(out, "PNG")
        elif "remove ALL head hair" in prompt:
            calls.append("bald")
            bald.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        elif "both eyes fully closed" in prompt and "medium-open 'ah'" in prompt:
            calls.append("mux_lids_open")
            im = base.copy()
            d = ImageDraw.Draw(im)
            # Closed eyelids over eye boxes
            for ex0 in (94, 140):
                d.ellipse([ex0 - 2, 126, ex0 + 24, 148], fill=(248, 214, 192))
                d.arc([ex0, 134, ex0 + 22, 144], start=10, end=170, fill=(30, 22, 36), width=3)
            # Open 'ah' mouth
            d.ellipse([116, 168, 140, 188], fill=(130, 42, 58), outline=(55, 22, 30), width=2)
            im.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        elif "warm gentle smile" in prompt and "'ee / eh'" in prompt:
            calls.append("mux_smile_wide")
            im = base.copy()
            d = ImageDraw.Draw(im)
            # Lifted brows + soft happy eye lines
            d.rectangle([92, 112, 118, 118], fill=(50, 34, 62))
            d.rectangle([138, 112, 164, 118], fill=(50, 34, 62))
            for ex0 in (94, 140):
                d.line([(ex0, 144), (ex0 + 22, 142)], fill=(90, 50, 62), width=3)
            # Wide 'ee' mouth
            d.ellipse([110, 170, 146, 181], fill=(240, 236, 238), outline=(60, 26, 32), width=2)
            im.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        elif "raised arched eyebrows" in prompt and "'oh / oo'" in prompt:
            calls.append("mux_surprised_round")
            im = base.copy()
            d = ImageDraw.Draw(im)
            # High brows
            d.rectangle([92, 108, 118, 115], fill=(50, 34, 62))
            d.rectangle([138, 108, 164, 115], fill=(50, 34, 62))
            # Round 'oh' mouth
            d.ellipse([120, 169, 136, 185], fill=(120, 38, 52), outline=(55, 22, 30), width=2)
            im.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        else:
            raise AssertionError(f"Unexpected edit prompt: {prompt[:120]}")
        return out

    monkeypatch.setattr(creator, "_run_layer_edit", fake_run_layer_edit)
    entry = creator.build_puppet_from_draft(
        avatar_store=store,
        draft_id=draft["draft_id"],
        name="Compact Host",
        expression_preset="full",
        edit_model="ideogram46",
        pipeline="compact",
        services=None,
        runtime=type("RT", (), {"output_dir": None})(),
    )

    assert len(calls) == 5
    assert set(calls) == {"partmap", "bald", "mux_lids_open", "mux_smile_wide", "mux_surprised_round"}
    assert entry["pipeline"] == "compact"
    assert entry["rig_type"] == "baocut_v1"

    model = store.read_model_json(entry["id"])
    assert model["rig"]["pipeline"] == "compact"
    assert set(model["rig"]["procedural_expressions"]) == {"shy", "angry", "sad"}
    expr_ids = {e["id"]: e.get("mode", "raster") for e in model["expressions"]}
    assert expr_ids["smile"] == "raster"
    assert expr_ids["surprised"] == "raster"
    assert expr_ids["shy"] == "procedural"
    assert expr_ids["angry"] == "procedural"
    assert expr_ids["sad"] == "procedural"

    mouth_layer = next(l for l in model["layers"] if l.get("role") == "mouth")
    # Half mouth was synthesized automatically alongside closed/open/round/wide
    assert set(mouth_layer["visemes"]) == {"closed", "half", "open", "round", "wide"}

    # Multiplexed expression patches must stay strictly above the mouth zone (no mouth bleed!)
    mouth_top = mouth_layer["y"]
    for elayer in model["layers"]:
        if elayer.get("role") == "expr":
            assert elayer["y"] + elayer["h"] <= mouth_top + 18

    # Sources & rebundling work cleanly on compact hosts
    src_info = creator.list_avatar_source_layers(store, entry["id"])
    assert src_info["pipeline"] == "compact"
    assert any(l["key"] == "mux_lids_open" and l["exists"] for l in src_info["layers"])
    rebundled = creator.rebundle_avatar_from_sources(avatar_store=store, avatar_id=entry["id"])
    assert rebundled["id"] == entry["id"]


def test_nextgen_nb3_multilayer_pipeline_and_unified_store_roundtrip(tmp_path: Path, monkeypatch):
    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    base, _, _ = _make_portrait_and_partmap((256, 384))
    base_src = tmp_path / "ng_base.png"
    base.save(base_src, "PNG")
    draft = creator.import_base_avatar_image(avatar_root=store.root, image_path=base_src, style="anime")

    pass_calls: list[str] = []

    def _rgba(size, draw_fn):
        im = Image.new("RGBA", size, (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(im), size)
        return im

    def fake_nb3(img: Image.Image, *, pass_tag: str, n_layers: int, **_kw):
        pass_calls.append(pass_tag)
        w, h = img.size
        ctx = img.convert("RGBA")
        if pass_tag == "p1_body":
            assert n_layers == 5
            # Deliberately punch a transparent hole inside back_hair behind the face so rear-hair patching is tested!
            def draw_back(d, sz):
                d.rectangle([int(sz[0]*0.20), int(sz[1]*0.15), int(sz[0]*0.80), int(sz[1]*0.72)], fill=(45, 35, 70, 255))
                d.ellipse([int(sz[0]*0.36), int(sz[1]*0.22), int(sz[0]*0.64), int(sz[1]*0.46)], fill=(0, 0, 0, 0))
            return [
                ctx,
                _rgba((w, h), draw_back),
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.22), int(sz[1]*0.45), int(sz[0]*0.78), sz[1]-1], fill=(100, 120, 150, 255))),
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.28), int(sz[1]*0.16), int(sz[0]*0.72), int(sz[1]*0.54)], fill=(248, 214, 192, 255))),
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.30), int(sz[1]*0.10), int(sz[0]*0.70), int(sz[1]*0.18)], fill=(220, 80, 110, 255))),
            ]
        if pass_tag == "p2_face":
            assert n_layers == 5
            return [
                ctx,
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.20), int(sz[1]*0.18), int(sz[0]*0.80), int(sz[1]*0.82)], fill=(248, 214, 192, 255))),
                _rgba((w, h), lambda d, sz: (
                    d.rectangle([int(sz[0]*0.26), int(sz[1]*0.34), int(sz[0]*0.42), int(sz[1]*0.38)], fill=(45, 30, 55, 255)),
                    d.rectangle([int(sz[0]*0.58), int(sz[1]*0.34), int(sz[0]*0.74), int(sz[1]*0.38)], fill=(45, 30, 55, 255)),
                )),
                _rgba((w, h), lambda d, sz: (
                    d.ellipse([int(sz[0]*0.27), int(sz[1]*0.42), int(sz[0]*0.43), int(sz[1]*0.54)], fill=(40, 100, 190, 255)),
                    d.ellipse([int(sz[0]*0.57), int(sz[1]*0.42), int(sz[0]*0.73), int(sz[1]*0.54)], fill=(40, 100, 190, 255)),
                )),
                _rgba((w, h), lambda d, sz: (
                    d.rectangle([int(sz[0]*0.48), int(sz[1]*0.54), int(sz[0]*0.52), int(sz[1]*0.60)], fill=(180, 120, 100, 255)),
                    d.rectangle([int(sz[0]*0.42), int(sz[1]*0.68), int(sz[0]*0.58), int(sz[1]*0.71)], fill=(120, 50, 60, 255)),
                )),
            ]
        if pass_tag == "p3_hair":
            assert n_layers == 5
            return [
                ctx,
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.20), int(sz[1]*0.12), int(sz[0]*0.80), int(sz[1]*0.36)], fill=(60, 44, 90, 255))),
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.14), int(sz[1]*0.22), int(sz[0]*0.28), int(sz[1]*0.88)], fill=(55, 40, 82, 255))),
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.72), int(sz[1]*0.22), int(sz[0]*0.86), int(sz[1]*0.88)], fill=(55, 40, 82, 255))),
                # Opaque matte rear-hair underlay covering the whole face region
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.12), int(sz[1]*0.10), int(sz[0]*0.88), int(sz[1]*0.90)], fill=(38, 28, 58, 255))),
            ]
        if pass_tag == "p4_eyes":
            assert n_layers == 6
            return [
                ctx,
                _rgba((w, h), lambda d, sz: (
                    d.ellipse([int(sz[0]*0.12), int(sz[1]*0.36), int(sz[0]*0.38), int(sz[1]*0.64)], fill=(252, 252, 254, 255)),
                    d.ellipse([int(sz[0]*0.62), int(sz[1]*0.36), int(sz[0]*0.88), int(sz[1]*0.64)], fill=(252, 252, 254, 255)),
                )),
                _rgba((w, h), lambda d, sz: (
                    d.ellipse([int(sz[0]*0.18), int(sz[1]*0.38), int(sz[0]*0.32), int(sz[1]*0.62)], fill=(42, 112, 198, 255)),
                    d.ellipse([int(sz[0]*0.68), int(sz[1]*0.38), int(sz[0]*0.82), int(sz[1]*0.62)], fill=(42, 112, 198, 255)),
                )),
                _rgba((w, h), lambda d, sz: (
                    d.ellipse([int(sz[0]*0.20), int(sz[1]*0.42), int(sz[0]*0.24), int(sz[1]*0.47)], fill=(255, 255, 255, 255)),
                    d.ellipse([int(sz[0]*0.70), int(sz[1]*0.42), int(sz[0]*0.74), int(sz[1]*0.47)], fill=(255, 255, 255, 255)),
                )),
                _rgba((w, h), lambda d, sz: (
                    d.rectangle([int(sz[0]*0.10), int(sz[1]*0.34), int(sz[0]*0.40), int(sz[1]*0.40)], fill=(24, 18, 30, 255)),
                    d.rectangle([int(sz[0]*0.60), int(sz[1]*0.34), int(sz[0]*0.90), int(sz[1]*0.40)], fill=(24, 18, 30, 255)),
                )),
                _rgba((w, h), lambda d, sz: (
                    d.rectangle([int(sz[0]*0.14), int(sz[1]*0.62), int(sz[0]*0.36), int(sz[1]*0.66)], fill=(44, 34, 48, 255)),
                    d.rectangle([int(sz[0]*0.64), int(sz[1]*0.62), int(sz[0]*0.86), int(sz[1]*0.66)], fill=(44, 34, 48, 255)),
                )),
            ]
        if pass_tag == "p5_expr_mouth":
            assert n_layers == 4
            def draw_open_mouth(d, sz):
                # Dark outline, bright teeth on top, warm tongue on bottom
                d.ellipse([int(sz[0]*0.40), int(sz[1]*0.64), int(sz[0]*0.60), int(sz[1]*0.78)], fill=(120, 42, 58, 255), outline=(40, 16, 22, 255), width=6)
                d.rectangle([int(sz[0]*0.44), int(sz[1]*0.66), int(sz[0]*0.56), int(sz[1]*0.69)], fill=(245, 244, 246, 255))
                d.ellipse([int(sz[0]*0.44), int(sz[1]*0.71), int(sz[0]*0.56), int(sz[1]*0.76)], fill=(224, 128, 138, 255))
            return [
                ctx,
                _rgba((w, h), lambda d, sz: (
                    d.rectangle([int(sz[0]*0.26), int(sz[1]*0.48), int(sz[0]*0.44), int(sz[1]*0.52)], fill=(30, 22, 34, 255)),
                    d.rectangle([int(sz[0]*0.56), int(sz[1]*0.48), int(sz[0]*0.74), int(sz[1]*0.52)], fill=(30, 22, 34, 255)),
                )),
                _rgba((w, h), draw_open_mouth),
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.45), int(sz[1]*0.67), int(sz[0]*0.55), int(sz[1]*0.75)], fill=(128, 44, 60, 255), outline=(42, 18, 24, 255), width=4)),
            ]
        raise AssertionError(f"Unexpected pass {pass_tag}")

    monkeypatch.setattr(nextgen, "call_nb3_interactions_layers", fake_nb3)

    entry = creator.build_puppet_from_draft(
        avatar_store=store,
        draft_id=draft["draft_id"],
        name="NextGen Host",
        pipeline="nextgen",
        services=None,
        runtime=type("RT", (), {"output_dir": None})(),
    )

    assert len(pass_calls) == 5
    assert set(pass_calls) == {"p1_body", "p2_face", "p3_hair", "p4_eyes", "p5_expr_mouth"}
    assert entry["rig_type"] == "mesh_webgl2"
    assert entry["pipeline"] == "nextgen"

    # Unified store & preview bundler accept v2 mesh_webgl2 packages seamlessly
    model = store.read_model_json(entry["id"])
    assert model["format"] == "baocut-puppet"
    assert model["version"] == 2
    assert model["rig_type"] == "mesh_webgl2"
    assert model["quality"]["rear_hair"]["missing_before"] > 0
    assert model["quality"]["rear_hair"]["missing_after"] == 0

    layers_by_id = {layer["id"]: layer for layer in model["layers"]}
    for expected in (
        "back_hair", "body_inner", "neck_shadow", "face_base", "nose",
        "eye_R_sclera", "eye_R_iris", "eye_R_highlight_main", "eye_R_lashes_upper", "eye_R_closed",
        "eye_L_sclera", "eye_L_iris", "eye_L_highlight_main", "eye_L_lashes_upper", "eye_L_closed",
        "mouth_cavity", "mouth_teeth", "mouth_tongue", "mouth_lip_open", "mouth_pout", "mouth_closed",
        "brow_R", "brow_L", "hair_side_R", "hair_side_L", "hair_bangs",
    ):
        assert expected in layers_by_id, f"Missing part {expected}"
    assert layers_by_id["eye_L_iris"]["clip_by"] == "eye_L_sclera"
    assert layers_by_id["mouth_teeth"]["clip_by"] == "mouth_cavity"
    assert layers_by_id["neck_shadow"]["clip_by"] == "body_inner"
    assert layers_by_id["body_inner"]["mesh"] == [16, 36]

    rev, prev_model, prev_imgs = store.preview_textures(entry["id"], expressions=False)
    assert rev
    assert prev_model["rig_type"] == "mesh_webgl2"
    assert "textures/face_base.webp" in prev_imgs

    # Rebundling from saved native-RGBA sources works without any API calls
    rebundled = creator.rebundle_avatar_from_sources(avatar_store=store, avatar_id=entry["id"])
    assert rebundled["rig_type"] == "mesh_webgl2"
    catalog = store.list_presets()
    match = next(item for item in catalog if item["id"] == entry["id"])
    assert match["rig_type"] == "mesh_webgl2"


def test_compact_half_mouth_keeps_chin_outline_stationary(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    # Paint a crisp dark chin/jawline outline right at the bottom edge of the face (y=198..202)
    base[198:202, 92:164] = (30, 22, 22)
    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    open_p = tmp_path / "open.png"
    round_p = tmp_path / "round.png"
    wide_p = tmp_path / "wide.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    pm_im.save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    open_m = base.copy()
    open_m[171:184, 115:141] = (175, 58, 72)
    # Simulate slight chin-outline + outer-cheek jitter inside the wide gate that must NOT bloat the mouth cut
    open_m[198:202, 102:154] = (55, 42, 42)
    open_m[182:186, 86:92] = (210, 170, 160)
    Image.fromarray(open_m, mode="RGB").save(open_p)
    round_m = base.copy()
    round_m[171:182, 121:135] = (155, 52, 66)
    Image.fromarray(round_m, mode="RGB").save(round_p)
    wide_m = base.copy()
    wide_m[172:179, 111:145] = (190, 72, 82)
    Image.fromarray(wide_m, mode="RGB").save(wide_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Chibi Chin",
        style="chibi",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": open_p, "round": round_p, "wide": wide_p},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    mouth = next(layer for layer in model["layers"] if layer["id"] == "mouth")
    assert "half" in mouth["visemes"]
    # Mouth crop should stay tight around the mouth, not expand down into the chin contour
    assert mouth["y"] + mouth["h"] <= 200
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        half_rgba = np.array(Image.open(io.BytesIO(zf.read("textures/mouth_half.png"))))
        open_rgba = np.array(Image.open(io.BytesIO(zf.read("textures/mouth_open.png"))))
    # Below the open mouth (between lip bottom y=185 and chin y=198), no dark chin band should be pulled up
    check_y0 = max(0, 186 - mouth["y"])
    check_y1 = min(half_rgba.shape[0], 196 - mouth["y"])
    if check_y1 > check_y0:
        visible = half_rgba[check_y0:check_y1, :, 3] > 16
        assert np.any(visible)
        strip_half = half_rgba[check_y0:check_y1, :, :3][visible]
        strip_open = open_rgba[check_y0:check_y1, :, :3][visible]
        assert int(strip_half.min()) > 140
        assert float(np.abs(strip_half.astype(np.float32) - strip_open.astype(np.float32)).mean()) < 8.0


def test_surprised_expression_covers_both_resting_brows_and_drops_speckles(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Add stray black outline pixels inside the left upper forehead (lashes_m noise) that previously broke left brow detection
    part[102:104, 96:98] = (0, 0, 0)
    # Paint ears on both sides of the face; ear-contour shift in surprised edit must NOT leak into expr_surprised
    part[124:152, 70:82] = (255, 128, 192)
    part[124:152, 174:186] = (255, 128, 192)
    base[124:152, 70:82] = (242, 206, 182)
    base[124:152, 174:186] = (242, 206, 182)
    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    open_p = tmp_path / "open.png"
    wide_p = tmp_path / "wide.png"
    mux_surp = tmp_path / "mux_surprised_round.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    open_m = base.copy()
    open_m[171:184, 115:141] = (175, 58, 72)
    # Simulate slight chin-outline + outer-cheek jitter inside the wide gate that must NOT bloat the mouth cut
    open_m[198:202, 102:154] = (55, 42, 42)
    open_m[182:186, 86:92] = (210, 170, 160)
    Image.fromarray(open_m, mode="RGB").save(open_p)
    wide_m = base.copy()
    wide_m[172:179, 111:145] = (190, 72, 82)
    Image.fromarray(wide_m, mode="RGB").save(wide_p)

    # Surprised edit: erase old brows to skin, draw raised brows 6px higher, plus a tiny 2x2 forehead noise speckle
    surp = base.copy()
    surp[116:122, 92:119] = (248, 214, 192)
    surp[116:122, 138:165] = (248, 214, 192)
    surp[109:114, 92:119] = (50, 34, 62)
    surp[109:114, 138:165] = (50, 34, 62)
    surp[156:158, 126:128] = (120, 90, 90)  # tiny 4-px nose/cheek noise speckle
    surp[128:148, 72:80] = (190, 140, 130)  # ear contour drift that must be excluded from expr_surprised
    surp[128:148, 176:184] = (190, 140, 130)
    surp[171:182, 121:135] = (155, 52, 66)  # multiplexed round mouth
    Image.fromarray(surp, mode="RGB").save(mux_surp)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Surp Host",
        style="anime",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": open_p, "round": mux_surp, "wide": wide_p},
        expression_paths={"surprised": mux_surp},
        mux_expressions={"surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    layers = {layer["id"]: layer for layer in model["layers"]}
    brows = layers["brows"]
    # Both left and right brows must be captured across split_x even with stray lashes noise
    assert brows["x"] < brows["split_x"] < brows["x"] + brows["w"]
    assert brows["w"] > 50

    expr = layers["expr_surprised"]
    assert expr.get("covers_brows") is True
    # Tiny speckle at y=156 and ear contour drift at x=72..80 / 176..184 (y=128..148) must be excluded
    assert expr["y"] + expr["h"] < 140
    assert expr["x"] >= 76
    assert expr["x"] + expr["w"] <= 180

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        expr_rgba = np.array(Image.open(io.BytesIO(zf.read(expr["texture"]))))
    # Resting brow centers on both sides must be solidly opaque skin inside expr_surprised.png
    for bx in (105, 151):
        px = expr_rgba[119 - expr["y"], bx - expr["x"]]
        assert px[3] == 255
        assert px[0] > 200 and px[1] > 180


def test_base_portrait_prompt_enforces_straight_level_front_view():
    t2i = prompts.build_base_portrait_prompt("bob hair", style="chibi", has_reference=False)
    i2i = prompts.build_base_portrait_prompt("", style="chibi", has_reference=True)
    for text in (t2i, i2i):
        assert "ZERO head tilt" in text
        assert "horizontally level" in text
    assert "remove any head tilt" in i2i.lower()


def test_compact_full_defaults_and_nano_banana_3_partmap(tmp_path: Path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_ui.virtual_hosts import routes

    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    app = FastAPI()
    routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: store,
        services=type("S", (), {"runtime": lambda self: None})(),
    )
    cfg = TestClient(app).get("/avatar/api/avatars/create/config").json()
    assert cfg["default_pipeline"] == "fast_sheet"
    assert cfg["default_expression_preset"] == "full"

    # Verify compact+full always routes partmap to Nano Banana 3 while routing other layers to edit_model
    base, pm, bald = _make_portrait_and_partmap()
    base_src = tmp_path / "base.png"
    base.save(base_src, "PNG")
    draft = creator.import_base_avatar_image(avatar_root=store.root, image_path=base_src, style="anime")

    routed: list[tuple[str, str]] = []

    def fake_run_layer_edit(*, prompt: str, edit_model: str, width: int, height: int, **_kw) -> Path:
        out = tmp_path / f"layer_{len(routed)}.png"
        if "colour-coded segmentation map" in prompt:
            routed.append(("partmap", edit_model))
            pm.resize((width, height), Image.Resampling.NEAREST).save(out, "PNG")
        elif "remove ALL head hair" in prompt:
            routed.append(("bald", edit_model))
            bald.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        elif "both eyes fully closed" in prompt:
            routed.append(("mux_lids_open", edit_model))
            im = base.copy()
            d = ImageDraw.Draw(im)
            for ex0 in (94, 140):
                d.ellipse([ex0, 128, ex0 + 22, 146], fill=(248, 214, 192))
                d.line([(ex0 + 2, 138), (ex0 + 20, 138)], fill=(30, 20, 34), width=3)
            d.ellipse([116, 170, 140, 184], fill=(168, 52, 68))
            im.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        elif "warm gentle smile" in prompt:
            routed.append(("mux_smile_wide", edit_model))
            im = base.copy()
            d = ImageDraw.Draw(im)
            d.ellipse([110, 171, 146, 179], fill=(182, 66, 78))
            d.rectangle([92, 113, 118, 118], fill=(50, 34, 62))
            im.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        else:
            routed.append(("mux_surprised_round", edit_model))
            im = base.copy()
            d = ImageDraw.Draw(im)
            d.ellipse([121, 170, 135, 183], fill=(154, 48, 64))
            d.rectangle([92, 111, 118, 116], fill=(50, 34, 62))
            im.resize((width, height), Image.Resampling.LANCZOS).save(out, "PNG")
        return out

    monkeypatch.setattr(creator, "_run_layer_edit", fake_run_layer_edit)
    entry = creator.build_puppet_from_draft(
        avatar_store=store,
        draft_id=draft["draft_id"],
        name="Default Compact Host",
        expression_preset="full",
        edit_model="gpt_image",
        pipeline="compact",
        services=None,
        runtime=None,
    )
    by_key = dict(routed)
    assert len(routed) == 5
    assert by_key["partmap"] == creator.DEFAULT_PARTMAP_MODEL == "nano_banana"
    for key in ("bald", "mux_lids_open", "mux_smile_wide", "mux_surprised_round"):
        assert by_key[key] == "gpt_image"
    model = store.read_model_json(entry["id"])
    assert {e["id"] for e in model["expressions"]} == {"smile", "surprised", "shy", "angry", "sad"}

    # Regenerating partmap (alone or alongside other layers) must also always use Nano Banana 3,
    # even when another edit model is explicitly selected with auto_partmap=False.
    routed.clear()
    creator.regenerate_avatar_layers(
        avatar_store=store,
        avatar_id=entry["id"],
        layer_keys=["partmap", "bald"],
        edit_model="mai_image",
        auto_partmap=False,
        services=None,
        runtime=None,
    )
    regen_by_key = dict(routed)
    assert regen_by_key["partmap"] == creator.DEFAULT_PARTMAP_MODEL == "nano_banana"
    assert regen_by_key["bald"] == "mai_image"


def test_mouth_localization_ignores_ear_hair_dark_red_noise_and_recovers_from_edits(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Remove the tiny closed mouth from partmap and inject a large dark-red (#800000) ear/hair anti-aliasing
    # artifact on the left temple/ear at eye height — replicating chibi partmap edge noise.
    part[170:180, 114:142] = (255, 255, 0)
    part[124:152, 74:86] = (255, 128, 192)  # left ear
    part[126:150, 82:90] = (128, 0, 0)  # stray dark-red blob along ear/hair boundary

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    open_p = tmp_path / "open.png"
    round_p = tmp_path / "round.png"
    wide_p = tmp_path / "wide.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    lids[170:183, 117:139] = (175, 58, 72)  # mux_lids_open
    Image.fromarray(lids, mode="RGB").save(lids_p)
    Image.fromarray(lids, mode="RGB").save(open_p)

    round_m = base.copy()
    round_m[171:182, 121:135] = (155, 52, 66)
    round_m[110:115, 92:118] = (50, 34, 62)
    round_m[110:115, 138:164] = (50, 34, 62)
    Image.fromarray(round_m, mode="RGB").save(round_p)

    wide_m = base.copy()
    wide_m[172:179, 112:144] = (190, 72, 82)
    Image.fromarray(wide_m, mode="RGB").save(wide_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Chibi Ear Noise",
        style="chibi",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": open_p, "round": round_p, "wide": wide_p},
        expression_paths={"surprised": round_p},
        mux_expressions={"surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    assert not any("outside the lower center" in w for w in model["quality"]["warnings"])
    layers = {layer["id"]: layer for layer in model["layers"]}
    mouth = layers["mouth"]
    # Mouth cut must center on the true mouth (~x=128, y=176), NOT the left ear (~x=86, y=138)!
    m_cx = mouth["x"] + mouth["w"] * 0.5
    m_cy = mouth["y"] + mouth["h"] * 0.5
    assert 115 <= m_cx <= 141
    assert 166 <= m_cy <= 186
    assert set(mouth["visemes"]) == {"closed", "half", "open", "round", "wide"}


def test_eyebrows_touching_or_split_by_bangs_stay_uncut(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Extend front hair bangs down so they touch the ENTIRE top edge of both eyebrows (y=117)
    # and hang a narrow hair lock right across the middle of the left brow (x=104..107),
    # splitting it into an outer piece (92..103) and an inner piece (108..118).
    part[95:118, 86:170] = (255, 0, 0)  # front_hair directly bordering top of brows (y=118..123)
    base[95:118, 86:170] = (46, 36, 52)
    part[118:124, 92:119] = (128, 0, 255)
    part[118:124, 138:165] = (128, 0, 255)
    base[118:124, 92:119] = (50, 34, 62)
    base[118:124, 138:165] = (50, 34, 62)
    # Narrow vertical bangs lock splitting the left eyebrow into 2 disconnected components
    part[118:125, 104:108] = (255, 0, 0)
    base[118:125, 104:108] = (46, 36, 52)

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    surp_p = tmp_path / "surp.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    lids[170:183, 117:139] = (175, 58, 72)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    surp = base.copy()
    # Surprised edit: erase resting brow pixels and draw expressive brow pixels right below the bangs,
    # plus widen the right eye ring while leaving its dark pupil center identical to base (pinhole check).
    surp[118:124, 92:104] = (248, 214, 192)
    surp[118:124, 108:119] = (248, 214, 192)
    surp[118:124, 138:165] = (248, 214, 192)
    surp[118:121, 140:162] = (30, 18, 40)  # raised/darkened top edge right against the bangs
    surp[127:148, 139:164] = (255, 255, 255)
    surp[132:143, 146:157] = base[132:143, 146:157]  # unchanged pupil core inside changed eye ring
    surp[171:182, 121:135] = (155, 52, 66)
    Image.fromarray(surp, mode="RGB").save(surp_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Bangs Brow Host",
        style="chibi",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": lids_p, "round": surp_p},
        expression_paths={"surprised": surp_p},
        mux_expressions={"surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    layers = {layer["id"]: layer for layer in model["layers"]}
    brows = layers["brows"]
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        brow_rgba = np.asarray(Image.open(io.BytesIO(zf.read(brows["texture"]))).convert("RGBA"))
        face_rgba = np.asarray(Image.open(io.BytesIO(zf.read(layers["face"]["texture"]))).convert("RGBA"))
        surp_rgba = np.asarray(Image.open(io.BytesIO(zf.read(layers["expr_surprised"]["texture"]))).convert("RGBA"))

    # 1. Both outer (x=96) and inner (x=113) halves of the bangs-split left brow AND top row (y=119)
    #    of the right brow touching bangs must be solidly opaque in brows.png!
    for gx, gy in ((96, 119), (113, 119), (150, 119), (150, 122)):
        lx = gx - brows["x"]
        ly = gy - brows["y"]
        assert 0 <= lx < brows["w"] and 0 <= ly < brows["h"]
        assert int(brow_rgba[ly, lx, 3]) >= 240, f"brow pixel ({gx},{gy}) was cut out!"

    # 2. Top row of the brow touching bangs must also be erased to skin on face.png (no half-brow ghost!).
    fx, fy = layers["face"]["x"], layers["face"]["y"]
    assert int(face_rgba[119 - fy, 150 - fx, 0]) > 200

    # 3. expr_surprised must keep the top brow row right under the bangs (not eroded away by 5px!)
    #    and solidly fill enclosed pupil pinholes inside an altered eye ring!
    ex, ey = layers["expr_surprised"]["x"], layers["expr_surprised"]["y"]
    assert 0 <= (119 - ey) < layers["expr_surprised"]["h"]
    assert int(surp_rgba[119 - ey, 150 - ex, 3]) >= 200
    assert int(surp_rgba[137 - ey, 151 - ex, 3]) >= 240


def test_speaking_mouths_erase_leftover_base_closed_mouth_line(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Paint a wider horizontal closed-mouth line (x=108..148, y=175..177) on base while partmap only tags the center dot.
    base[175:177, 108:148] = (70, 38, 44)
    part[170:182, 108:150] = (255, 255, 0)
    part[175:177, 124:132] = (128, 0, 0)

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    round_p = tmp_path / "round.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    # Open mouth sits slightly higher/taller; round mouth draws a small 'o' in the center (x=122..134)
    # while leaving the base horizontal line untouched on x=108..120 and x=136..148 ('─o─')!
    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    lids[175:177, 108:148] = (248, 214, 192)
    lids[168:175, 118:138] = (175, 58, 72)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    round_m = base.copy()
    round_m[171:181, 123:133] = (155, 52, 66)  # center 'o' only; left/right closed-mouth tips remain!
    Image.fromarray(round_m, mode="RGB").save(round_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Clean Mouth Host",
        style="chibi",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": lids_p, "round": round_p},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    mouth = next(layer for layer in model["layers"] if layer["id"] == "mouth")
    mx, my = mouth["x"], mouth["y"]
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        round_rgba = np.asarray(Image.open(io.BytesIO(zf.read("textures/mouth_round.png"))).convert("RGBA"))
        half_rgba = np.asarray(Image.open(io.BytesIO(zf.read("textures/mouth_half.png"))).convert("RGBA"))

    # Left & right leftover closed-mouth wings (x=112 and x=144, y=175) must be clean skin in BOTH round and half!
    for gx in (112, 144):
        assert int(round_rgba[175 - my, gx - mx, 0]) > 210
        assert int(round_rgba[175 - my, gx - mx, 1]) > 180
        assert int(half_rgba[175 - my, gx - mx, 0]) > 210
        assert int(half_rgba[175 - my, gx - mx, 1]) > 180
    # Center 'o' interior (x=128, y=175) in mouth_round must remain intact!
    assert int(round_rgba[175 - my, 128 - mx, 0]) < 185
    assert int(round_rgba[175 - my, 128 - mx, 1]) < 90


def test_wide_mouth_preserves_full_lower_lip_matching_base_lip_color(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Full glossy pink upper + lower lips (y=170..180, x=112..144) like painterly/semi-realistic portraits.
    base[170:180, 112:144] = (212, 118, 112)
    base[174:176, 112:144] = (145, 62, 66)
    part[170:180, 112:144] = (128, 0, 0)

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    wide_p = tmp_path / "wide.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    lids[172:182, 116:140] = (165, 52, 64)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    # Wide smile shows bright teeth along y=172..176 across x=110..146 while the full glossy lower lip
    # (y=177..180) keeps the EXACT same pink color (212, 118, 112) as base — must NOT be erased to skin!
    wide_m = base.copy()
    wide_m[172:176, 110:146] = (246, 240, 238)  # bright teeth
    wide_m[176:180, 112:144] = (212, 118, 112)  # unchanged glossy pink lower lip
    Image.fromarray(wide_m, mode="RGB").save(wide_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Glossy Lips Host",
        style="painterly",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": lids_p, "wide": wide_p},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    mouth = next(layer for layer in model["layers"] if layer["id"] == "mouth")
    mx, my = mouth["x"], mouth["y"]
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        wide_rgba = np.asarray(Image.open(io.BytesIO(zf.read("textures/mouth_wide.png"))).convert("RGBA"))
    # Glossy pink lower lip center (x=128, y=178) must stay pink (~212, 118, 112), NOT skin (~248, 214, 192)!
    px = wide_rgba[178 - my, 128 - mx]
    assert int(px[1]) < 150 and int(px[2]) < 145


def test_brow_rgb_expansion_captures_short_partmap_tips_without_face_stumps(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Paint full left eyebrow across x=88..122, y=118..123, crossed by a thin 3px hanging hair lock (x=96..99).
    # In the partmap, make the purple brow stop 8px SHORT on the inner tip (x=100..114 only, missing x=115..122)
    # and omit the outer tail left of the thin hair lock (x=88..95) — replicating Classic avatar partmap shortfall!
    base[118:123, 88:123] = (72, 46, 40)
    part[118:123, 88:123] = (255, 255, 0)  # face skin where partmap missed inner & outer tips
    part[118:123, 100:115] = (128, 0, 255)  # shortened purple brow
    part[102:130, 96:99] = (255, 0, 0)  # thin 3px front-hair lock across outer brow tail
    base[102:130, 96:99] = (55, 36, 30)

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    open_p = tmp_path / "open.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    open_m = base.copy()
    open_m[170:183, 117:139] = (175, 58, 72)
    Image.fromarray(open_m, mode="RGB").save(open_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Classic Short Brow Partmap",
        style="chibi",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": open_p},
        pipeline="classic",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    layers = {layer["id"]: layer for layer in model["layers"]}
    brows = layers["brows"]
    face = layers["face"]
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        brow_rgba = np.asarray(Image.open(io.BytesIO(zf.read(brows["texture"]))).convert("RGBA"))
        face_rgba = np.asarray(Image.open(io.BytesIO(zf.read(face["texture"]))).convert("RGBA"))

    # Both the missing inner brow tip (x=119) AND the outer tail past the thin hair lock (x=91)
    # must be captured inside brows.png and cleanly erased to forehead skin on face.png!
    for gx in (91, 119):
        lx, ly = gx - brows["x"], 120 - brows["y"]
        assert 0 <= lx < brows["w"] and 0 <= ly < brows["h"]
        assert int(brow_rgba[ly, lx, 3]) >= 240, f"missing brow tip at x={gx}!"
        assert int(face_rgba[120 - face["y"], gx - face["x"], 0]) > 210, f"floating brow stump left on face.png at x={gx}!"


def test_asymmetric_ear_does_not_slice_inner_brow_tip_at_head_cx(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Add a wide visible left ear (x=54..84) with no right ear, shifting `head_cx` far left (~115)
    # right across the inner tip of the left eyebrow (x=92..120)!
    part[126:162, 54:85] = (255, 128, 192)
    base[126:162, 54:85] = (244, 206, 184)
    part[118:123, 92:121] = (128, 0, 255)
    base[118:123, 92:121] = (68, 42, 36)

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    open_p = tmp_path / "open.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    open_m = base.copy()
    open_m[170:183, 117:139] = (175, 58, 72)
    Image.fromarray(open_m, mode="RGB").save(open_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Asymmetric Ear Host",
        style="chibi",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": open_p},
        pipeline="classic",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    layers = {layer["id"]: layer for layer in model["layers"]}
    brows = layers["brows"]
    face = layers["face"]
    # split_x must sit at the true eye midpoint (~128), NOT shifted left onto the inner brow tip (~115)!
    assert 124 <= brows["split_x"] <= 132
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        brow_rgba = np.asarray(Image.open(io.BytesIO(zf.read(brows["texture"]))).convert("RGBA"))
        face_rgba = np.asarray(Image.open(io.BytesIO(zf.read(face["texture"]))).convert("RGBA"))
    # Inner tip of left eyebrow (x=119) must be fully in brows.png and cleanly erased on face.png!
    assert int(brow_rgba[120 - brows["y"], 119 - brows["x"], 3]) >= 240
    assert int(face_rgba[120 - face["y"], 119 - face["x"], 0]) > 210


def test_eye_closed_cut_does_not_expand_into_nose_or_muzzle_motion(tmp_path: Path):
    base_im, pm_im, bald_im = _make_portrait_and_partmap()
    base = np.array(base_im)
    part = np.array(pm_im)
    # Add cartoon black nose/muzzle line right below the eyes (y=156..164) in base & partmap (`lashes` black)
    # and shift it in `mux_lids_open` — replicating cartoon characters (e.g. monkey muzzle) where blink+open
    # subtly moves nose wrinkles below the eyes.
    base[156:162, 108:148] = (20, 16, 14)
    part[156:162, 108:148] = (0, 0, 0)

    base_p = tmp_path / "base.png"
    pm_p = tmp_path / "partmap.png"
    bald_p = tmp_path / "bald.png"
    lids_p = tmp_path / "lids.png"
    Image.fromarray(base, mode="RGB").save(base_p)
    Image.fromarray(part, mode="RGB").save(pm_p)
    bald_im.save(bald_p)

    lids = base.copy()
    for ex0 in (94, 140):
        lids[128:147, ex0:ex0 + 23] = (248, 214, 192)
        lids[138:141, ex0:ex0 + 23] = (30, 22, 28)
    # Shifted nose/muzzle wrinkle connected to eye diff zone + open mouth
    lids[147:165, 108:148] = (220, 170, 145)
    lids[170:183, 117:139] = (175, 58, 72)
    Image.fromarray(lids, mode="RGB").save(lids_p)

    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Cartoon Muzzle Host",
        style="cartoon",
        base_path=base_p,
        partmap_path=pm_p,
        bald_path=bald_p,
        lids_path=lids_p,
        mouth_paths={"open": lids_p},
        synthesize_half_mouth=True,
        pipeline="compact",
    )
    model = vh_store.validate_bcpuppet_bytes(raw)
    layers = {layer["id"]: layer for layer in model["layers"]}
    for lid_id in ("eye_L_closed", "eye_R_closed"):
        lid = layers[lid_id]
        # Eye ends at y=147; closed lid box must stay tightly around the eye and NOT swallow the nose at y=162!
        assert lid["y"] + lid["h"] <= 161, f"{lid_id} expanded down into nose: {lid}"

