"""Tests for Gemini Decision 2 smart post-processing, CPU slice auto-adjust, 1x auto-regenerate, and flagging."""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

from h3_app.llm import decisions
from h3_app.virtual_hosts import creator, decision as vh_decision, nextgen, slicer, store as vh_store
from tests.test_virtual_host_pipelines import _make_portrait_and_partmap


def _score(val: float) -> dict:
    return {"type": "score", "score": float(val), "legend": {str(i): "" for i in range(5)}}


def _choice(opt: str, prob: float = 0.88) -> dict:
    other = "clean" if opt != "clean" else "other"
    return {
        "type": "choice",
        "choice": opt,
        "confidence": prob,
        "probabilities": {opt: prob, other: round(max(0.0, 1.0 - prob), 4)},
    }


def _clean_slice_answers(extra: dict | None = None) -> dict:
    ans = {
        "cutout_score": _score(3.8),
        "cutout_defect": _choice("clean"),
        "brows_score": _score(3.7),
        "brows_defect": _choice("clean"),
        "blink_score": _score(3.8),
        "blink_defect": _choice("clean"),
        "gaze_score": _score(3.8),
        "gaze_defect": _choice("clean"),
        "mouth_score": _score(3.7),
        "mouth_slice_defect": _choice("clean"),
        "viseme_half": _choice("clean"),
        "viseme_open": _choice("clean"),
        "viseme_round": _choice("clean"),
        "viseme_wide": _choice("clean"),
        "expr_smile_score": _score(3.7),
        "expr_smile_defect": _choice("clean"),
        "expr_surprised_score": _score(3.7),
        "expr_surprised_defect": _choice("clean"),
    }
    if extra:
        ans.update(extra)
    return ans


def _write_compact_fixture(tmp_path: Path):
    base, pm, bald = _make_portrait_and_partmap()
    paths: dict[str, Path] = {}
    for k, im in (("base", base), ("partmap", pm), ("bald", bald)):
        p = tmp_path / f"{k}.png"
        im.save(p, "PNG")
        paths[k] = p

    lids = base.copy()
    d = ImageDraw.Draw(lids)
    for ex0 in (94, 140):
        d.ellipse([ex0 - 2, 126, ex0 + 24, 148], fill=(248, 214, 192))
        d.arc([ex0, 134, ex0 + 22, 144], start=10, end=170, fill=(30, 22, 36), width=3)
    d.ellipse([116, 168, 140, 186], fill=(130, 42, 58), outline=(55, 22, 30), width=2)
    paths["mux_lids_open"] = tmp_path / "mux_lids_open.png"
    lids.save(paths["mux_lids_open"], "PNG")

    smile = base.copy()
    ds = ImageDraw.Draw(smile)
    ds.rectangle([92, 112, 118, 118], fill=(50, 34, 62))
    ds.rectangle([138, 112, 164, 118], fill=(50, 34, 62))
    ds.ellipse([110, 170, 146, 180], fill=(240, 236, 238), outline=(60, 26, 32), width=2)
    paths["mux_smile_wide"] = tmp_path / "mux_smile_wide.png"
    smile.save(paths["mux_smile_wide"], "PNG")

    surp = base.copy()
    du = ImageDraw.Draw(surp)
    du.rectangle([92, 108, 118, 115], fill=(50, 34, 62))
    du.rectangle([138, 108, 164, 115], fill=(50, 34, 62))
    du.ellipse([120, 169, 136, 185], fill=(120, 38, 52), outline=(55, 22, 30), width=2)
    paths["mux_surprised_round"] = tmp_path / "mux_surprised_round.png"
    surp.save(paths["mux_surprised_round"], "PNG")
    return base, pm, bald, paths


def test_slicer_tuning_primitives_align_partmap_bake_brows_and_color_match(tmp_path: Path):
    base, pm, bald, paths = _write_compact_fixture(tmp_path)

    # 1. Nearest-neighbor partmap silhouette alignment recovers an 8px horizontal shift without blurring labels
    pm_arr = np.asarray(pm, dtype=np.uint8)
    shifted_pm = np.full_like(pm_arr, (0, 177, 64))
    shifted_pm[:, 8:] = pm_arr[:, :-8]
    _, base_alpha = slicer._chroma_key_rgba(np.asarray(base, dtype=np.uint8))
    aligned_pm, info = slicer._align_partmap_to_foreground(shifted_pm, base_alpha > 20)
    assert info["applied"] is True
    assert info["iou_after"] > info["iou_before"] + 0.04
    # Palette colors must remain pure exact values (no interpolation)
    uniq_g = set(np.unique(aligned_pm[..., 1]).tolist())
    assert uniq_g.issubset({0, 128, 177, 255})

    # 2. brow_mode="bake_into_face" omits independent brows layer cleanly; mouth_color_match removes tint seam
    tinted_open = np.clip(np.asarray(Image.open(paths["mux_lids_open"]), dtype=np.int16) - 22, 0, 255).astype(np.uint8)
    tinted_path = tmp_path / "tinted_open.png"
    Image.fromarray(tinted_open, mode="RGB").save(tinted_path, "PNG")

    raw_plain, _ = slicer.slice_and_pack_bcpuppet(
        name="Plain", style="anime", base_path=paths["base"], partmap_path=paths["partmap"],
        bald_path=paths["bald"], lids_path=tinted_path,
        mouth_paths={"open": tinted_path, "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        pipeline="compact", synthesize_half_mouth=True,
    )
    tuning = slicer.SlicerTuning(
        brow_mode="bake_into_face",
        mouth_color_match=True,
        lid_pad_scale=1.25,
        iris_erase_dilate=3,
        force_covers_brows=("surprised",),
    )
    raw_tuned, _ = slicer.slice_and_pack_bcpuppet(
        name="Tuned", style="anime", base_path=paths["base"], partmap_path=paths["partmap"],
        bald_path=paths["bald"], lids_path=tinted_path,
        mouth_paths={"open": tinted_path, "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"surprised": paths["mux_surprised_round"]},
        mux_expressions={"surprised"},
        pipeline="compact", synthesize_half_mouth=True, tuning=tuning,
    )
    model_tuned = vh_store.validate_bcpuppet_bytes(raw_tuned)
    ids = {l["id"] for l in model_tuned["layers"]}
    assert "brows" not in ids
    assert model_tuned["quality"]["tuning"]["mouth_color_match"] is True

    # Skin pixel inside mouth_open should be much closer to base skin (248, 214, 192) when mouth_color_match=True
    def _mouth_corner_r(raw: bytes) -> float:
        m = vh_store.validate_bcpuppet_bytes(raw)
        ml = next(l for l in m["layers"] if l["id"] == "mouth")
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            arr = np.asarray(Image.open(io.BytesIO(zf.read("textures/mouth_open.png"))).convert("RGBA"))
        # Top-left skin pixel inside ellipse
        return float(arr[ml["h"] // 2, 4, 0])

    assert abs(_mouth_corner_r(raw_tuned) - 248.0) < abs(_mouth_corner_r(raw_plain) - 248.0)


def test_smart_slice_cpu_auto_adjust_fixes_defects_with_zero_image_regen(tmp_path: Path, monkeypatch):
    _base, _pm, _bald, paths = _write_compact_fixture(tmp_path)

    # Sequence of mocked Decision 2 calls:
    # 1) audit_partmap -> shifted_or_scaled (triggers CPU align_partmap=True)
    # 2) audit_sliced_puppet (initial) -> brow_stumps_on_face + skin_color_seam + double_brows (score low)
    # 3) audit_sliced_puppet (after CPU auto-adjust) -> clean (score high!)
    call_seq = iter([
        {"quality": _score(2.2), "defect": _choice("shifted_or_scaled", 0.85)},
        _clean_slice_answers({
            "brows_score": _score(1.5),
            "brows_defect": _choice("brow_stumps_on_face", 0.82),
            "mouth_score": _score(2.0),
            "mouth_slice_defect": _choice("skin_color_seam", 0.78),
            "expr_surprised_score": _score(1.5),
            "expr_surprised_defect": _choice("double_brows", 0.80),
        }),
        _clean_slice_answers(),
    ])
    monkeypatch.setattr(decisions, "key_or_none", lambda *_a, **_kw: "fake-key")
    monkeypatch.setattr(decisions, "prepare_input_blocks", lambda *_a, **_kw: [decisions.text("x")])
    monkeypatch.setattr(decisions, "decide", lambda *_a, **_kw: next(call_seq))

    regen_calls: list[tuple[str, str]] = []
    puppet_bytes, _thumb, report = vh_decision.smart_slice_and_pack(
        name="AutoAdjust Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["mux_lids_open"],
        mouth_paths={"open": paths["mux_lids_open"], "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"smile": paths["mux_smile_wide"], "surprised": paths["mux_surprised_round"]},
        mux_expressions={"smile", "surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
        auto_regenerate=True,
        regenerate_fn=lambda k, n: regen_calls.append((k, n)) or None,
        source_paths_by_key=paths,
    )

    assert regen_calls == []
    assert report is not None
    assert report["pass"] is True
    assert report["score"] >= 85
    assert report["flagged_layers"] == []
    assert report["tuning"]["align_partmap"] is True
    assert report["tuning"]["brow_mode"] == "expand_snap"
    assert report["tuning"]["mouth_color_match"] is True
    assert "surprised" in report["tuning"]["force_covers_brows"]
    assert len(report["auto_fixes"]) >= 3

    # Verify scorecard persisted cleanly inside .bcpuppet model.json
    model = vh_store.validate_bcpuppet_bytes(puppet_bytes)
    assert model["quality"]["decision"]["pass"] is True
    assert model["quality"]["decision"]["score"] == report["score"]


def test_smart_slice_auto_regenerate_retries_once_and_keeps_improved_layer(tmp_path: Path, monkeypatch):
    _base, _pm, _bald, paths = _write_compact_fixture(tmp_path)

    call_seq = iter([
        {"quality": _score(3.9), "defect": _choice("clean", 0.92)},
        # Initial slice audit: blink has upward_smile_arcs (source-art defect -> mux_lids_open)
        _clean_slice_answers({
            "blink_score": _score(1.0),
            "blink_defect": _choice("upward_smile_arcs", 0.88),
        }),
        # Post-retry slice audit: fixed!
        _clean_slice_answers({"blink_score": _score(3.9), "blink_defect": _choice("clean", 0.94)}),
    ])
    monkeypatch.setattr(decisions, "key_or_none", lambda *_a, **_kw: "fake-key")
    monkeypatch.setattr(decisions, "prepare_input_blocks", lambda *_a, **_kw: [decisions.text("x")])
    monkeypatch.setattr(decisions, "decide", lambda *_a, **_kw: next(call_seq))

    regen_calls: list[tuple[str, str]] = []

    def fake_regen(layer_key: str, note: str) -> Path:
        regen_calls.append((layer_key, note))
        return paths[layer_key]

    puppet_bytes, _thumb, report = vh_decision.smart_slice_and_pack(
        name="AutoRegen Pass",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["mux_lids_open"],
        mouth_paths={"open": paths["mux_lids_open"], "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"smile": paths["mux_smile_wide"], "surprised": paths["mux_surprised_round"]},
        mux_expressions={"smile", "surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
        auto_regenerate=True,
        regenerate_fn=fake_regen,
        source_paths_by_key=paths,
    )

    assert len(regen_calls) == 1
    assert regen_calls[0][0] == "mux_lids_open"
    assert "downward" in regen_calls[0][1].lower()
    assert report is not None
    assert report["pass"] is True
    assert report["retried_layers"] == ["mux_lids_open"]
    assert report["flagged_layers"] == []
    model = vh_store.validate_bcpuppet_bytes(puppet_bytes)
    assert model["quality"]["decision"]["retried_layers"] == ["mux_lids_open"]


def test_smart_slice_monotonic_rollback_and_flag_when_retry_still_fails(tmp_path: Path, monkeypatch):
    _base, _pm, _bald, paths = _write_compact_fixture(tmp_path)
    original_mux_bytes = paths["mux_lids_open"].read_bytes()

    call_seq = iter([
        {"quality": _score(3.8), "defect": _choice("clean", 0.92)},
        # Attempt 1: upward_smile_arcs (blink score 38)
        _clean_slice_answers({
            "blink_score": _score(1.5),
            "blink_defect": _choice("upward_smile_arcs", 0.85),
        }),
        # Retry 1: EVEN WORSE (distorted_lids, blink score 12) -> must rollback original & flag!
        _clean_slice_answers({
            "blink_score": _score(0.5),
            "blink_defect": _choice("distorted_lids", 0.91),
        }),
    ])
    monkeypatch.setattr(decisions, "key_or_none", lambda *_a, **_kw: "fake-key")
    monkeypatch.setattr(decisions, "prepare_input_blocks", lambda *_a, **_kw: [decisions.text("x")])
    monkeypatch.setattr(decisions, "decide", lambda *_a, **_kw: next(call_seq))

    regen_calls: list[str] = []

    def fake_regen_worse(layer_key: str, _note: str) -> Path:
        regen_calls.append(layer_key)
        # Overwrite with a slightly modified valid PNG so we can verify rollback restores original bytes!
        im = Image.open(paths[layer_key]).convert("RGB")
        im.putpixel((0, 0), (1, 176, 65))
        im.save(paths[layer_key], "PNG")
        return paths[layer_key]

    puppet_bytes, _thumb, report = vh_decision.smart_slice_and_pack(
        name="Still Fails Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["mux_lids_open"],
        mouth_paths={"open": paths["mux_lids_open"], "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"smile": paths["mux_smile_wide"], "surprised": paths["mux_surprised_round"]},
        mux_expressions={"smile", "surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
        auto_regenerate=True,
        regenerate_fn=fake_regen_worse,
        source_paths_by_key=paths,
    )

    # Strictly 1 retry, original file restored monotonically, and layer flagged for manual regeneration!
    assert regen_calls == ["mux_lids_open"]
    assert paths["mux_lids_open"].read_bytes() == original_mux_bytes
    assert report is not None
    assert report["pass"] is False
    assert report["retried_layers"] == ["mux_lids_open"]
    assert len(report["flagged_layers"]) == 1
    flag = report["flagged_layers"][0]
    assert flag["source_key"] == "mux_lids_open"
    assert "eye_L_closed" in flag["cut_ids"]
    assert flag["suggested_note"]

    # Warning surfaces in model.json["quality"]["warnings"] AND Layer Workbench listing marks cuts & sources flagged!
    store = vh_store.PodcastAvatarStore(tmp_path / "store")
    entry = store.import_custom_bcpuppet("still_fails.bcpuppet", puppet_bytes, display_name="Still Fails Host")
    sdir = store.sources_dir(entry["id"])
    sdir.mkdir(parents=True, exist_ok=True)
    for k, p in paths.items():
        (sdir / f"{k}.png").write_bytes(p.read_bytes())
    (sdir / "meta.json").write_text(json.dumps({"pipeline": "compact", "expression_preset": "full"}), encoding="utf-8")

    listing = creator.list_avatar_source_layers(store, entry["id"])
    assert listing["flagged_count"] == 1
    flagged_cuts = [c for c in listing["cuts"] if c["flagged"]]
    assert any(c["id"] == "eye_L_closed" and c["suggested_note"] for c in flagged_cuts)
    flagged_sources = [l for l in listing["layers"] if l["flagged"]]
    assert [l["key"] for l in flagged_sources] == ["mux_lids_open"]


def test_auto_regenerate_false_skips_retry_and_flags_immediately(tmp_path: Path, monkeypatch):
    _base, _pm, _bald, paths = _write_compact_fixture(tmp_path)

    call_seq = iter([
        {"quality": _score(3.9), "defect": _choice("clean", 0.92)},
        _clean_slice_answers({
            "mouth_score": _score(1.2),
            "viseme_round": _choice("unchanged_closed", 0.90),
        }),
    ])
    monkeypatch.setattr(decisions, "key_or_none", lambda *_a, **_kw: "fake-key")
    monkeypatch.setattr(decisions, "prepare_input_blocks", lambda *_a, **_kw: [decisions.text("x")])
    monkeypatch.setattr(decisions, "decide", lambda *_a, **_kw: next(call_seq))

    regen_calls: list[str] = []
    _bytes, _thumb, report = vh_decision.smart_slice_and_pack(
        name="NoAutoRegen",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["mux_lids_open"],
        mouth_paths={"open": paths["mux_lids_open"], "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"smile": paths["mux_smile_wide"], "surprised": paths["mux_surprised_round"]},
        mux_expressions={"smile", "surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
        auto_regenerate=False,
        regenerate_fn=lambda k, _n: regen_calls.append(k) or None,
        source_paths_by_key=paths,
    )

    assert regen_calls == []
    assert report is not None
    assert report["pass"] is False
    assert report["auto_regenerate"] is False
    assert report["retried_layers"] == []
    assert any(f["source_key"] == "mux_surprised_round" for f in report["flagged_layers"])


def test_nextgen_smart_postprocessing_slot_remap_retry_tournaments_and_flagging(tmp_path: Path, monkeypatch):
    base, _, _ = _make_portrait_and_partmap((256, 384))
    base_src = tmp_path / "ng_base.png"
    base.save(base_src, "PNG")

    def _rgba(size, draw_fn):
        im = Image.new("RGBA", size, (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(im), size)
        return im

    pass_calls: list[str] = []

    def fake_nb3(img: Image.Image, *, pass_tag: str, n_layers: int, **_kw):
        pass_calls.append(pass_tag)
        w, h = img.size
        ctx = img.convert("RGBA")
        if pass_tag.startswith("p1_body"):
            return [
                ctx,
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.20), int(sz[1]*0.15), int(sz[0]*0.80), int(sz[1]*0.72)], fill=(45, 35, 70, 255))),
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.22), int(sz[1]*0.45), int(sz[0]*0.78), sz[1]-1], fill=(100, 120, 150, 255))),
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.28), int(sz[1]*0.16), int(sz[0]*0.72), int(sz[1]*0.54)], fill=(248, 214, 192, 255))),
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.30), int(sz[1]*0.10), int(sz[0]*0.70), int(sz[1]*0.18)], fill=(220, 80, 110, 255))),
            ]
        if pass_tag.startswith("p2_face"):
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
                    d.rectangle([int(sz[0]*0.48), int(sz[1]*0.54), int(sz[0]*0.52), int(sz[1]*0.59)], fill=(180, 120, 100, 255)),
                    d.rectangle([int(sz[0]*0.42), int(sz[1]*0.68), int(sz[0]*0.58), int(sz[1]*0.71)], fill=(120, 50, 60, 255)),
                )),
            ]
        if pass_tag.startswith("p3_hair"):
            # Deliberately swap slot 2 (right side hair) and slot 3 (left side hair) to verify free slot remap!
            right_lock = _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.72), int(sz[1]*0.22), int(sz[0]*0.86), int(sz[1]*0.88)], fill=(20, 220, 40, 255)))
            left_lock = _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.14), int(sz[1]*0.22), int(sz[0]*0.28), int(sz[1]*0.88)], fill=(220, 20, 40, 255)))
            return [
                ctx,
                _rgba((w, h), lambda d, sz: d.rectangle([int(sz[0]*0.20), int(sz[1]*0.12), int(sz[0]*0.80), int(sz[1]*0.36)], fill=(60, 44, 90, 255))),
                right_lock,  # swapped into slot 2!
                left_lock,   # swapped into slot 3!
                _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.12), int(sz[1]*0.10), int(sz[0]*0.88), int(sz[1]*0.90)], fill=(38, 28, 58, 255))),
            ]
        if pass_tag.startswith("p4_eyes"):
            return [
                ctx,
                _rgba((w, h), lambda d, sz: (d.ellipse([int(sz[0]*0.12), int(sz[1]*0.36), int(sz[0]*0.38), int(sz[1]*0.64)], fill=(252, 252, 254, 255)), d.ellipse([int(sz[0]*0.62), int(sz[1]*0.36), int(sz[0]*0.88), int(sz[1]*0.64)], fill=(252, 252, 254, 255)))),
                _rgba((w, h), lambda d, sz: (d.ellipse([int(sz[0]*0.18), int(sz[1]*0.38), int(sz[0]*0.32), int(sz[1]*0.62)], fill=(42, 112, 198, 255)), d.ellipse([int(sz[0]*0.68), int(sz[1]*0.38), int(sz[0]*0.82), int(sz[1]*0.62)], fill=(42, 112, 198, 255)))),
                _rgba((w, h), lambda d, sz: (d.ellipse([int(sz[0]*0.20), int(sz[1]*0.42), int(sz[0]*0.24), int(sz[1]*0.47)], fill=(255, 255, 255, 255)), d.ellipse([int(sz[0]*0.70), int(sz[1]*0.42), int(sz[0]*0.74), int(sz[1]*0.47)], fill=(255, 255, 255, 255)))),
                _rgba((w, h), lambda d, sz: (d.rectangle([int(sz[0]*0.10), int(sz[1]*0.34), int(sz[0]*0.40), int(sz[1]*0.40)], fill=(24, 18, 30, 255)), d.rectangle([int(sz[0]*0.60), int(sz[1]*0.34), int(sz[0]*0.90), int(sz[1]*0.40)], fill=(24, 18, 30, 255)))),
                _rgba((w, h), lambda d, sz: (d.rectangle([int(sz[0]*0.14), int(sz[1]*0.62), int(sz[0]*0.36), int(sz[1]*0.66)], fill=(44, 34, 48, 255)), d.rectangle([int(sz[0]*0.64), int(sz[1]*0.62), int(sz[0]*0.86), int(sz[1]*0.66)], fill=(44, 34, 48, 255)))),
            ]
        # p5_expr_mouth
        return [
            ctx,
            _rgba((w, h), lambda d, sz: (d.rectangle([int(sz[0]*0.26), int(sz[1]*0.48), int(sz[0]*0.44), int(sz[1]*0.52)], fill=(30, 22, 34, 255)), d.rectangle([int(sz[0]*0.56), int(sz[1]*0.48), int(sz[0]*0.74), int(sz[1]*0.52)], fill=(30, 22, 34, 255)))),
            _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.40), int(sz[1]*0.64), int(sz[0]*0.60), int(sz[1]*0.78)], fill=(120, 42, 58, 255), outline=(40, 16, 22, 255), width=6)),
            _rgba((w, h), lambda d, sz: d.ellipse([int(sz[0]*0.45), int(sz[1]*0.67), int(sz[0]*0.55), int(sz[1]*0.75)], fill=(128, 44, 60, 255), outline=(42, 18, 24, 255), width=4)),
        ]

    monkeypatch.setattr(nextgen, "call_nb3_interactions_layers", fake_nb3)
    monkeypatch.setattr(vh_decision, "available", lambda *_a, **_kw: True)

    p3_audits = {"n": 0}

    def fake_audit_pass(pass_tag: str, _inp, _layers, **_kw):
        if pass_tag == "p3_hair":
            p3_audits["n"] += 1
            if p3_audits["n"] == 1:
                return {"score": 70, "pass": False, "defect": "clean", "slot_remap": [0, 1, 3, 2, 4], "reason": "", "suggested_note": ""}
            return {"score": 92, "pass": True, "defect": "clean", "slot_remap": None, "reason": "", "suggested_note": ""}
        if pass_tag == "p5_expr_mouth":
            # Persistent failure even after 1 retry -> must retry ONCE and flag!
            return {"score": 40, "pass": False, "defect": "bad_blink_or_mouth", "slot_remap": None, "reason": "Blink/mouth misaligned.", "suggested_note": "Fix closed lids."}
        return {"score": 90, "pass": True, "defect": "clean", "slot_remap": None, "reason": "", "suggested_note": ""}

    monkeypatch.setattr(vh_decision, "audit_nextgen_pass", fake_audit_pass)
    monkeypatch.setattr(vh_decision, "verify_nextgen_crop_box", lambda *_a, **_kw: None)
    monkeypatch.setattr(vh_decision, "classify_nextgen_side_hair_tail", lambda *_a, **_kw: "discard")
    monkeypatch.setattr(vh_decision, "pick_nextgen_nose_mouth_split", lambda *_a, **_kw: "gap")
    monkeypatch.setattr(vh_decision, "pick_nextgen_mouth_kit_preset", lambda *_a, **_kw: "warm_shaded")

    sheets, _size, warnings, qa_info = nextgen.run_nextgen_split(
        base_src, cache_dir=tmp_path / "cache", auto_regenerate=True,
    )

    # p3_hair was remapped FOR FREE (only 1 NB3 call, never retried!), and red left_lock ended up in hair_side_R (viewer left)!
    assert pass_calls.count("p3_hair") == 1
    assert "p3_hair_retry1" not in pass_calls
    sr_arr = np.asarray(sheets["hair_side_R"], dtype=np.uint8)
    opaque_sr = sr_arr[sr_arr[..., 3] > 200]
    assert opaque_sr.size > 0 and float(opaque_sr[:, 0].mean()) > 180  # red lock landed on viewer-left (hair_side_R)!

    # p5_expr_mouth retried strictly ONCE and flagged since it still failed!
    assert "p5_expr_mouth_retry1" in pass_calls
    assert pass_calls.count("p5_expr_mouth_retry1") == 1
    dec = qa_info["decision"]
    assert dec["retried_layers"] == ["p5_expr_mouth"]
    assert any(f["source_key"] == "p5_expr_mouth" for f in dec["flagged_layers"])
    assert any("Auto-remapped swapped layers in NB3 p3_hair" in f for f in dec["auto_fixes"])
    assert any("gap" in f for f in dec["auto_fixes"])
    assert any("warm_shaded" in f for f in dec["auto_fixes"])
    assert any("Flagged for regenerate (p5_expr_mouth)" in w for w in warnings)


def test_routes_expose_decision_config_and_forward_auto_regenerate(tmp_path: Path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_ui.virtual_hosts import routes

    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    seen_build_kwargs: list[dict] = []

    def fake_build(**kwargs):
        seen_build_kwargs.append(kwargs)
        return {
            "id": "custom-demo-123456",
            "name": kwargs["name"],
            "decision": {
                "score": 62,
                "label": "Weak rig",
                "pass": False,
                "flagged_layers": [{"source_key": "mux_lids_open", "reason": "Eyes still open."}],
            },
        }

    monkeypatch.setattr(creator, "build_puppet_from_draft", fake_build)
    monkeypatch.setattr(vh_decision, "available", lambda *_a, **_kw: True)
    monkeypatch.setattr(routes, "is_cpu_only", lambda: False)
    monkeypatch.setattr(routes, "owner_of", lambda _req: "test-owner")
    monkeypatch.setattr(routes, "session_of", lambda _req: "test-session")

    app = FastAPI()

    class _Run:
        def __init__(self, work_gen):
            self.id = "r1"
            self.result = None
            for _ in work_gen(self):
                pass

    routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: store,
        services=type("S", (), {"runtime": lambda self: None, "generation_services": lambda self: object()})(),
        launch_job=lambda **kw: _Run(kw["work_gen"]),
        set_run_progress=lambda *_a, **_kw: None,
        public_run=lambda run, _pid: {"id": run.id, "active": False, "result": run.result},
    )
    client = TestClient(app)

    cfg = client.get("/avatar/api/avatars/create/config").json()
    assert cfg["decision_available"] is True
    assert cfg["default_auto_regenerate"] is False

    resp = client.post(
        "/avatar/api/avatars/create/build",
        json={"draft_id": "avd_1", "name": "Demo", "pipeline": "compact", "auto_regenerate": False},
    )
    assert resp.status_code == 200
    assert seen_build_kwargs[0]["auto_regenerate"] is False
    assert "1 layer flagged for regeneration" in resp.json()["run"]["result"]["status"]


def test_is_better_audit_keeps_cpu_slice_fixes_when_source_issue_caps_overall():
    base = {
        "score": 56,
        "scores": {"cutout": 52, "brows": 58, "gaze": 44, "mouth": 55},
        "source_issues": [{"source_key": "partmap", "area": "gaze", "score": 44}],
        "slice_issues": [
            {"source_key": "partmap", "area": "cutout", "score": 52},
            {"source_key": "partmap", "area": "brows", "score": 58},
            {"source_key": "mux_surprised_round", "area": "mouth", "score": 55},
        ],
        "flagged_layers": [{"source_key": "partmap"}, {"source_key": "mux_surprised_round"}],
    }
    improved = {
        "score": 56,  # still capped at 44 + 12 by gaze source_issue
        "scores": {"cutout": 88, "brows": 90, "gaze": 44, "mouth": 86},
        "source_issues": [{"source_key": "partmap", "area": "gaze", "score": 44}],
        "slice_issues": [],
        "flagged_layers": [{"source_key": "partmap"}],
    }
    assert vh_decision._is_better_audit(improved, base) is True


def test_chroma_key_removes_enclosed_shaded_green_hair_pockets():
    # Dark brown hair block enclosing a shaded dark-green pocket near the twin-tail/neck boundary
    rgb = np.full((240, 200, 3), (0, 177, 64), dtype=np.uint8)
    rgb[40:220, 40:160] = (62, 46, 38)  # hair silhouette
    rgb[110:145, 52:60] = (32, 86, 40)  # shaded enclosed green pocket (g=86, green_dom=46)
    _, alpha_bal = slicer._chroma_key_rgba(rgb, mode="balanced")
    assert int(alpha_bal[125, 56]) == 0
    # Hair around the pocket must remain opaque
    assert int(alpha_bal[125, 45]) == 255
    assert int(alpha_bal[125, 100]) == 255


def test_slicer_tuning_eye_mask_pad_clamps_and_describes():
    t = slicer.SlicerTuning().with_patch({"eye_mask_pad": 2})
    assert t.eye_mask_pad == 2
    assert slicer.SlicerTuning().with_patch({"eye_mask_pad": 99}).eye_mask_pad == 6
    msgs = vh_decision._describe_tuning_patch({"eye_mask_pad": 2})
    assert any("eye opening mask" in m.lower() for m in msgs)


def test_clean_outside_mouth_wings_erases_both_dark_and_smudged_wings_beside_o():
    h, w = 120, 140
    skin = np.array([248, 214, 192], dtype=np.uint8)
    base = np.full((h, w, 3), skin, dtype=np.uint8)
    # Wide closed mouth horizontal line from x=40..100 at y=58..61
    base[58:61, 40:100] = (90, 42, 46)
    base_stroke = np.zeros((h, w), dtype=bool)
    base_stroke[58:61, 40:100] = True

    # Round 'o' mouth in the center (x=60..80, y=49..71), PLUS:
    # - left wing: faintly smudged grey ghost of closed mouth (high diff_base vs base!)
    # - right wing: untouched dark closed-mouth tip (low diff_base vs base!)
    m_rgb = np.full((h, w, 3), skin, dtype=np.uint8)
    m_rgb[58:61, 42:55] = (205, 178, 162)  # faint smudge on left wing
    m_rgb[58:61, 85:98] = (90, 42, 46)     # untouched dark wing on right
    yy, xx = np.ogrid[:h, :w]
    o_mask = ((xx - 70) / 10.0) ** 2 + ((yy - 60) / 11.0) ** 2 <= 1.0
    m_rgb[o_mask] = (145, 52, 62)

    diff_base = np.abs(m_rgb.astype(np.float32) - base.astype(np.float32)).mean(axis=2)
    mouth_gate = np.ones((h, w), dtype=bool)
    skin_mask = np.ones((h, w), dtype=bool)
    # Note: changed_mouth spans x=40..100 because erasing/smudging the left wing changed pixels!
    changed_mouth = diff_base > 16.0

    cleaned = slicer._clean_outside_mouth_wings(
        m_rgb, diff_base, changed_mouth, base_stroke, mouth_gate, skin_mask,
        np.broadcast_to(np.arange(w)[None, :], (h, w)), noise=0.0, mode="standard",
    )
    # Both left faint smudge and right dark wing must be restored to clean peach skin
    assert float(np.abs(cleaned[59, 48].astype(np.float32) - skin).mean()) < 8.0
    assert float(np.abs(cleaned[59, 92].astype(np.float32) - skin).mean()) < 8.0
    # Center 'o' mouth must stay intact
    assert float(np.abs(cleaned[60, 70].astype(np.float32) - np.array([145, 52, 62])).mean()) < 5.0



def test_false_positive_partmap_and_subtle_smile_flags_suppressed(tmp_path: Path, monkeypatch):
    _base, _pm, _bald, paths = _write_compact_fixture(tmp_path)
    puppet_bytes, _thumb = slicer.slice_and_pack_bcpuppet(
        name="FalsePosCheck",
        style="chibi",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["mux_lids_open"],
        mouth_paths={"open": paths["mux_lids_open"], "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"smile": paths["mux_smile_wide"], "surprised": paths["mux_surprised_round"]},
        mux_expressions={"smile", "surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
    )

    monkeypatch.setattr(decisions, "key_or_none", lambda *_a, **_kw: "fake-key")
    monkeypatch.setattr(decisions, "prepare_input_blocks", lambda *_a, **_kw: [decisions.text("x")])

    # 1. Finch case: high-scoring partmap (80/100) with non-corruption label should NOT fail source_failed
    monkeypatch.setattr(
        decisions,
        "decide",
        lambda *_a, **_kw: {"quality": _score(3.2), "defect": _choice("missing_eyes_or_brows", 0.72)},
    )
    pm_res = vh_decision.audit_partmap(paths["base"], paths["partmap"])
    assert pm_res is not None
    assert pm_res["score"] == 80
    assert pm_res["source_failed"] is False

    # 2. Vale + Duke case: missing_mouth suppressed when sliced mouth is clean & >= PASS_SCORE,
    #    and subtle smile no_expression_change (score=67, prob=0.65) suppressed.
    monkeypatch.setattr(
        decisions,
        "decide",
        lambda *_a, **_kw: _clean_slice_answers({
            "mouth_score": _score(3.2),
            "mouth_slice_defect": _choice("clean", 0.90),
            "expr_smile_score": _score(2.68),
            "expr_smile_defect": _choice("no_expression_change", 0.65),
        }),
    )
    res_ok = vh_decision.audit_sliced_puppet(
        puppet_bytes,
        pipeline="compact",
        partmap_audit={"score": 69, "defect": "missing_mouth", "source_failed": True, "defect_prob": 0.72},
    )
    assert res_ok is not None
    assert res_ok["defects"]["partmap"] == "clean"
    assert res_ok["source_issues"] == []
    assert res_ok["flagged_layers"] == []

    # 3. Genuine defects MUST still flag (distorted_face or very weak no_expression_change < AREA_FLAG_SCORE)
    monkeypatch.setattr(
        decisions,
        "decide",
        lambda *_a, **_kw: _clean_slice_answers({
            "expr_smile_score": _score(2.0),
            "expr_smile_defect": _choice("no_expression_change", 0.65),
        }),
    )
    res_bad_expr = vh_decision.audit_sliced_puppet(puppet_bytes, pipeline="compact")
    assert res_bad_expr is not None
    assert any(f["source_key"] == "mux_smile_wide" for f in res_bad_expr["flagged_layers"])


def test_mouth_border_antialiased_front_hair_and_neck_do_not_punch_mouth_holes(tmp_path: Path):
    """Anti-aliased dark-red(mouth)+yellow(face) border pixels classify as bright red (front_hair)
    or orange (neck). They must not leak onto front_hair.png or punch transparent holes through
    mouth_*.png / break half-mouth closed-lip erasure."""
    import io
    import zipfile
    import numpy as np

    _base, _pm, _bald, paths = _write_compact_fixture(tmp_path)
    pm_arr = np.asarray(Image.open(paths["partmap"]).convert("RGB"), dtype=np.uint8).copy()
    # Find the mouth pixels in partmap and ring them with anti-aliased red (front_hair) + orange (neck)
    mouth_mask = (pm_arr[..., 0] > 90) & (pm_arr[..., 0] < 190) & (pm_arr[..., 1] < 40) & (pm_arr[..., 2] < 40)
    ys, xs = np.where(mouth_mask)
    assert ys.size > 0
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    # Paint a 2px bright-red (front_hair) and orange (neck) halo along the top/bottom of the closed mouth
    pm_arr[max(0, y0 - 2):y0, x0:x1 + 1] = (205, 45, 10)   # classifies as front_hair
    pm_arr[y1 + 1:y1 + 3, x0:x1 + 1] = (230, 95, 15)       # classifies as neck
    Image.fromarray(pm_arr).save(paths["partmap"])

    puppet_bytes, _thumb = slicer.slice_and_pack_bcpuppet(
        name="AA Mouth Halo Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["mux_lids_open"],
        mouth_paths={"open": paths["mux_lids_open"], "wide": paths["mux_smile_wide"], "round": paths["mux_surprised_round"]},
        expression_paths={"smile": paths["mux_smile_wide"], "surprised": paths["mux_surprised_round"]},
        mux_expressions={"smile", "surprised"},
        synthesize_half_mouth=True,
        pipeline="compact",
    )

    with zipfile.ZipFile(io.BytesIO(puppet_bytes)) as zf:
        model = json.loads(zf.read("model.json"))
        ml = next(l for l in model["layers"] if l["id"] == "mouth")
        # Mouth interior along the original closed-mouth row must stay solidly opaque (no alpha hole)
        for tex in ("textures/mouth_closed.png", "textures/mouth_half.png", "textures/mouth_round.png"):
            arr = np.asarray(Image.open(io.BytesIO(zf.read(tex))).convert("RGBA"))
            cy = int((y0 + y1) // 2) - ml["y"]
            cx0 = max(0, x0 - ml["x"])
            cx1 = min(arr.shape[1], x1 - ml["x"] + 1)
            assert int(arr[cy, cx0:cx1, 3].min()) >= 250, f"{tex} has alpha hole along closed-mouth row"

        # front_hair.png must not contain stray mouth-border pixels overlapping the mouth box
        fh = next((l for l in model["layers"] if l["id"] == "front_hair"), None)
        if fh is not None:
            farr = np.asarray(Image.open(io.BytesIO(zf.read(fh["texture"]))).convert("RGBA"))
            ox0 = max(ml["x"], fh["x"]) - fh["x"]
            oy0 = max(ml["y"], fh["y"]) - fh["y"]
            ox1 = min(ml["x"] + ml["w"], fh["x"] + fh["w"]) - fh["x"]
            oy1 = min(ml["y"] + ml["h"], fh["y"] + fh["h"]) - fh["y"]
            if ox1 > ox0 and oy1 > oy0:
                assert int(np.count_nonzero(farr[oy0:oy1, ox0:ox1, 3] > 10)) == 0
