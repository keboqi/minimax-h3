"""Tests for Soundstage connected-depth L1 rescue and score-and-flag segment auditing."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from h3_app.soundstage.effect_regions import MASK_FOLDER, grounding_report_path
from h3_app.soundstage.geometry import depth as effect_depth, layers, regions as effect_regions_geom, segment_audit


def _save_still(path: Path, size=(320, 200), color=(40, 48, 60)):
    Image.new("RGB", size, color).save(path, format="JPEG", quality=92)


def _save_depth_16(path: Path, d_norm: np.ndarray):
    vals = np.clip(np.round(d_norm * 65535.0), 0, 65535).astype(np.uint16)
    hi = (vals >> 8).astype(np.uint8)
    lo = (vals & 0xFF).astype(np.uint8)
    rgb = np.stack([hi, lo, np.zeros_like(hi)], axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


def _save_mask(path: Path, mask_bool: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((*mask_bool.shape, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = np.where(mask_bool, 255, 0)
    Image.fromarray(rgba, mode="RGBA").save(path, format="PNG")


def test_split_layers_auto_rescues_truncated_character_beyond_24px():
    H, W = 200, 320
    d_rep = np.full((H, W), 0.12, dtype=np.float32)
    # Full character depth silhouette spans x=80..220 (width 140), y=30..190
    d_rep[30:190, 80:220] = 0.50
    # Disconnected foreground bottom ledge
    d_rep[160:200, 0:320] = 0.85

    # Truncated SAM mask misses x=150..220 (70px beyond SAM edge, well past the old 24px clip!)
    sam_mask = np.zeros((H, W), dtype=bool)
    sam_mask[40:155, 80:150] = True
    regions = [{"id": "region_1", "label": "vale", "role": "character", "mask": sam_mask, "d50": 0.50}]

    specs, dbg = layers.split_layers_auto(d_rep, regions, hero_inv_d=0.50)
    assert dbg["case"] == "3layer"
    l1 = specs[0]
    l2 = specs[1]
    # Missing face/eye pixels 60px outside the truncated SAM mask MUST be rescued into L1
    assert l1["visible"][80:130, 195:215].mean() > 0.99
    # Disconnected bottom ledge belongs strictly in L2, not merged into L1
    assert l2["mask"][170:195, 10:300].mean() > 0.99
    assert l1["visible"][170:195, 10:300].mean() == 0.0


def test_split_layers_auto_guards_runaway_depth_bridge():
    H, W = 200, 320
    d_rep = np.full((H, W), 0.10, dtype=np.float32)
    # Giant wall at almost same depth as hero, connected by a thin bridge
    d_rep[10:195, 10:310] = 0.44
    d_rep[60:150, 120:175] = 0.50

    sam_mask = np.zeros((H, W), dtype=bool)
    sam_mask[70:140, 130:170] = True
    regions = [{"id": "region_1", "label": "hero", "role": "character", "mask": sam_mask, "d50": 0.50}]

    specs, _dbg = layers.split_layers_auto(d_rep, regions, hero_inv_d=0.50)
    assert specs
    l1 = specs[0]["visible"]
    # Must NOT swallow the entire 300x185 wall into L1
    assert l1.mean() < 0.70


def test_audit_shot_geometry_flags_truncation_and_spill(tmp_path: Path):
    still = tmp_path / "shot.jpg"
    _save_still(still, size=(320, 200))
    d_norm = np.full((200, 320), 0.10, dtype=np.float32)
    d_norm[30:180, 90:230] = 0.55
    depth_name = "shot.jpg.0123456789abcdef.depth.png"
    _save_depth_16(tmp_path / effect_depth.DEPTH_FOLDER / depth_name, d_norm)

    trunc_mask = np.zeros((200, 320), dtype=bool)
    trunc_mask[35:175, 90:145] = True  # misses right half of character
    m1 = "shot.jpg." + ("a" * 32) + ".region_1.png"
    _save_mask(tmp_path / MASK_FOLDER / m1, trunc_mask)

    spill_mask = np.zeros((200, 320), dtype=bool)
    spill_mask[30:180, 240:315] = True  # covers 60px fg (250:310) + 15px bg? Make 70px fg + 40px bg
    spill_mask[30:180, 210:250] = False
    m2 = "shot.jpg." + ("b" * 32) + ".region_2.png"
    d_norm[30:180, 250:310] = 0.55
    spill_mask = np.zeros((200, 320), dtype=bool)
    spill_mask[30:180, 250:310] = True  # 60px on statue (d=0.55)
    spill_mask[30:180, 220:250] = False
    spill_mask[30:180, 20:50] = True    # 30px spilling onto background (d=0.10) -> leak_ratio = 33%
    _save_mask(tmp_path / MASK_FOLDER / m2, spill_mask)

    regs = [
        {"id": "region_1", "label": "vale", "role": "character", "mask": m1, "box": [0.28, 0.17, 0.45, 0.87]},
        {"id": "region_2", "label": "statue", "role": "object", "mask": m2, "box": [0.06, 0.15, 0.97, 0.90]},
    ]
    _save_depth_16(tmp_path / effect_depth.DEPTH_FOLDER / depth_name, d_norm)
    geom = segment_audit.audit_shot_geometry(tmp_path, "shot.jpg", regs, depth_file=depth_name)
    assert "depth_truncation" in geom["region_1"]["defects"]
    assert "depth_spill" in geom["region_2"]["defects"]


def test_audit_shot_regions_multi_aspect_decision_flags_without_deleting(tmp_path: Path):
    still = tmp_path / "shot.jpg"
    _save_still(still, size=(320, 200))
    d_norm = np.full((200, 320), 0.10, dtype=np.float32)
    d_norm[30:180, 90:230] = 0.55
    depth_name = "shot.jpg.0123456789abcdef.depth.png"
    _save_depth_16(tmp_path / effect_depth.DEPTH_FOLDER / depth_name, d_norm)

    trunc_mask = np.zeros((200, 320), dtype=bool)
    trunc_mask[35:175, 90:145] = True
    m1 = "shot.jpg." + ("c" * 32) + ".region_1.png"
    _save_mask(tmp_path / MASK_FOLDER / m1, trunc_mask)

    regs = [{"id": "region_1", "label": "vale", "role": "character", "mask": m1, "box": [0.28, 0.17, 0.45, 0.87]}]

    fake_answers = {
        "qual_0": {"type": "score", "score": 1.2, "legend": {str(i): f"L{i}" for i in range(5)}},
        "miss_0": {"type": "noul", "noul": 0.91},
        "spill_0": {"type": "noul", "noul": 0.12},
        "wrong_0": {"type": "noul", "noul": 0.04},
        "edge_0": {"type": "noul", "noul": 0.62},
    }
    with (
        patch.object(segment_audit.decisions, "key_or_none", return_value="fake-key"),
        patch.object(segment_audit.decisions, "prepare_input_blocks", return_value=[]),
        patch.object(segment_audit.decisions, "decide", return_value=fake_answers),
    ):
        audited, report = segment_audit.audit_shot_regions(
            tmp_path,
            "shot.jpg",
            regs,
            depth_file=depth_name,
            use_decision=True,
            write_sidecar=True,
        )

    assert len(audited) == 1  # NEVER deleted
    r0 = audited[0]
    assert r0["flagged"] is True
    assert r0["audit_score"] == 30
    assert r0["verify_score"] == 0.3
    assert "missing_parts" in r0["defects"]
    assert "depth_truncation" in r0["defects"]
    assert "edge_roughness" in r0["defects"]
    assert r0["audit"]["recommended_action"] == "depth_complete"
    assert r0["audit"]["severity"] == "high"
    assert report["decision_used"] is True
    assert report["flagged_count"] == 1
    assert segment_audit.audit_report_path(tmp_path, "shot.jpg").is_file()

    # Verify deterministic refinement completes the truncated silhouette
    refined, stats = segment_audit.refine_region_mask_from_depth(tmp_path, "shot.jpg", depth_name, r0, audited)
    assert stats["added_px"] > 5000
    assert refined["mask"] != r0["mask"]


def test_high_decision_score_suppresses_false_positive_depth_truncation(tmp_path: Path):
    still = tmp_path / "shot.jpg"
    _save_still(still, size=(320, 200))
    d_norm = np.full((200, 320), 0.10, dtype=np.float32)
    d_norm[30:180, 90:230] = 0.55
    depth_name = "shot.jpg.0123456789abcdef.depth.png"
    _save_depth_16(tmp_path / effect_depth.DEPTH_FOLDER / depth_name, d_norm)

    mask = np.zeros((200, 320), dtype=bool)
    mask[35:175, 90:145] = True
    m1 = "shot.jpg." + ("d" * 32) + ".region_1.png"
    _save_mask(tmp_path / MASK_FOLDER / m1, mask)
    regs = [{"id": "region_1", "label": "pearl", "role": "character", "mask": m1, "box": [0.28, 0.17, 0.45, 0.87]}]

    # Offline geometry-only mode still flags depth_truncation
    off_regs, _ = segment_audit.audit_shot_regions(tmp_path, "shot.jpg", regs, depth_file=depth_name, use_decision=False, write_sidecar=False)
    assert "depth_truncation" in off_regs[0]["defects"]
    assert off_regs[0]["flagged"] is True

    # High-confidence Decision verdict suppresses false-positive contact depth_truncation while keeping raw telemetry
    good_answers = {
        "qual_0": {"type": "score", "score": 3.4, "legend": {str(i): f"L{i}" for i in range(5)}},
        "miss_0": {"type": "noul", "noul": 0.04},
        "spill_0": {"type": "noul", "noul": 0.03},
        "wrong_0": {"type": "noul", "noul": 0.01},
        "edge_0": {"type": "noul", "noul": 0.05},
    }
    with (
        patch.object(segment_audit.decisions, "key_or_none", return_value="fake-key"),
        patch.object(segment_audit.decisions, "prepare_input_blocks", return_value=[]),
        patch.object(segment_audit.decisions, "decide", return_value=good_answers),
    ):
        dec_regs, _ = segment_audit.audit_shot_regions(tmp_path, "shot.jpg", regs, depth_file=depth_name, use_decision=True, write_sidecar=False)
    assert "depth_truncation" not in dec_regs[0]["defects"]
    assert dec_regs[0]["flagged"] is False
    assert dec_regs[0]["audit_score"] == 85
    assert dec_regs[0]["audit"]["geometry"]["depth_truncation_px"] > 0


def test_segment_grounded_scores_and_flags_instead_of_deleting(tmp_path: Path):
    still = tmp_path / "shot.jpg"
    _save_still(still, size=(200, 150))
    d_norm = np.full((150, 200), 0.10, dtype=np.float32)
    d_norm[25:130, 50:150] = 0.55
    _save_depth_16(tmp_path / effect_depth.DEPTH_FOLDER / "shot.jpg.0123456789abcdef.depth.png", d_norm)

    sam_out = tmp_path / "sam_out"
    sam_out.mkdir()
    raw_mask = np.zeros((150, 200), dtype=np.uint8)
    raw_mask[30:125, 55:100] = 255
    Image.fromarray(raw_mask, mode="L").save(sam_out / "mask_0.png")

    class _FakeServices:
        class media:
            @staticmethod
            def stage_file(path, kind, reuse=True):
                return "shot.jpg"

    class _FakeJob:
        def __init__(self, p):
            self.path = p
            self.labels = ["person"]
            self.proposals = [{"label": "person", "prompt": "person", "role": "character", "box": [0.25, 0.2, 0.5, 0.85]}]

    class _FakeGraph:
        def add(self, node, **kwargs):
            return node

    fake_answers = {
        "qual_0": {"type": "score", "score": 0.8, "legend": {str(i): f"L{i}" for i in range(5)}},
        "miss_0": {"type": "noul", "noul": 0.94},
        "spill_0": {"type": "noul", "noul": 0.05},
        "wrong_0": {"type": "noul", "noul": 0.02},
        "edge_0": {"type": "noul", "noul": 0.40},
    }
    job = _FakeJob(still)
    with (
        patch.object(effect_regions_geom, "_add_hybrid_proposal_nodes", return_value=[(job.proposals[0], ["out_0"], None)]),
        patch.object(segment_audit.decisions, "key_or_none", return_value="fake-key"),
        patch.object(segment_audit.decisions, "prepare_input_blocks", return_value=[]),
        patch.object(segment_audit.decisions, "decide", return_value=fake_answers),
    ):
        builder = effect_regions_geom._add_grounded_still(
            job,
            _FakeServices(),
            _FakeGraph(),
            "ckpt",
            "pref",
            "stem",
            sam_out,
            use_bboxes=False,
            verify_masks=True,
            min_verify_prob=0.80,
            api_key="fake-key",
            max_regions=8,
        )
        regions = builder({"out_0": {"images": [{"filename": "mask_0.png"}]}})

    # Low-scoring mask MUST remain in regions and be flagged (NOT deleted!)
    assert len(regions) == 1
    assert regions[0]["flagged"] is True
    assert regions[0]["verify_score"] == 0.2
    grounding = json.loads(grounding_report_path(tmp_path, "shot.jpg").read_text(encoding="utf-8"))
    assert grounding["matched_count"] == 1
    assert grounding["rejected_verify"] == []
    assert grounding["flagged_verify"] == ["person"]
