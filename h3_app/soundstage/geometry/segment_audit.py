"""Multi-aspect segment reliability auditing, score-and-flag reporting, and depth-guided refinement.

Combines always-on CPU geometric Depth Pro 2 / MoGe-3 cross-checks with optional
batched ``gemini-decision-2`` multi-aspect visual scoring on zoomed 2-panel crops.

CRITICAL CONTRACT: This module **SCORES AND FLAGS** defective regions — it **NEVER**
deletes or drops a region. Every region stays intact with structured ``audit``,
``verify_score``, ``audit_score``, ``flagged``, ``defects``, and ``recommended_action``
metadata so the UI and local refinement agents know exactly what needs fixing and why.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from PIL import Image, ImageDraw

from h3_app.llm import decisions
from h3_app.soundstage.effect_regions import MASK_FOLDER, classify_region_role
from .depth import DEPTH_FOLDER

_LOG = logging.getLogger(__name__)

AUDIT_VERSION = 1
AUDIT_SUFFIX = ".audit.json"
FLAG_SCORE_THRESHOLD = 68
HIGH_SEVERITY_SCORE = 50
DEFECT_PROB_THRESHOLD = 0.52
MAX_DECISION_REGIONS = 16

CRITICAL_DEFECTS = frozenset({
    "missing_parts",
    "bg_spillover",
    "wrong_target",
    "depth_truncation",
    "depth_spill",
    "tiny_fragment",
})

SEGMENT_QUALITY_LEVELS = (
    "Broken mask: wrong target, mostly missing subject, or massive background capture.",
    "Weak mask: cuts off major parts (e.g. face, eye, hair, hand) or spills heavily onto background/neighbors.",
    "Fair mask: main silhouette present with noticeable truncation, mild spill, or rough edges.",
    "Good mask: accurate full silhouette with minimal edge imperfections.",
    "Studio mask: razor-clean, complete silhouette locked precisely to the subject with zero spill.",
)


def audit_report_path(folder: Path | str, image: str) -> Path:
    return Path(folder) / MASK_FOLDER / f"{image}{AUDIT_SUFFIX}"


def read_audit_report(folder: Path | str, image: str, *, dir_names=None) -> dict | None:
    name = f"{image}{AUDIT_SUFFIX}"
    if dir_names is not None and name not in dir_names:
        return None
    path = audit_report_path(folder, image)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def write_audit_report(folder: Path | str, image: str, payload: dict) -> Path:
    target = audit_report_path(folder, image)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _load_depth_norm(folder: Path, depth_file: str | None, size_wh: tuple[int, int]):
    import numpy as np

    if not depth_file:
        return None
    dpath = folder / DEPTH_FOLDER / str(depth_file)
    if not dpath.is_file():
        return None
    W, H = size_wh
    with Image.open(dpath) as im:
        da = np.array(im)
    if da.ndim == 3 and da.shape[2] >= 2:
        d_norm = (da[..., 0].astype(np.float32) * 256.0 + da[..., 1].astype(np.float32)) / 65535.0
    else:
        d_norm = da.astype(np.float32) / 255.0
    if d_norm.shape != (H, W):
        d_norm = np.array(
            Image.fromarray((np.clip(d_norm, 0.0, 1.0) * 65535.0).astype(np.uint16)).resize((W, H), Image.BILINEAR),
            dtype=np.float32,
        ) / 65535.0
    return np.clip(d_norm, 0.0, 1.0).astype(np.float32)


def _load_mask_bool(mask_path: Path, size_wh: tuple[int, int]):
    import numpy as np

    W, H = size_wh
    with Image.open(mask_path) as im:
        arr = np.array(im)
    a = arr[..., 3] if (arr.ndim == 3 and arr.shape[2] == 4) else (arr if arr.ndim == 2 else arr[..., 0])
    if a.shape != (H, W):
        a = np.array(Image.fromarray(a).resize((W, H), Image.BILINEAR))
    return a >= 128


def _dilate_px(mask_bool, radius: int):
    import numpy as np
    from scipy import ndimage

    if radius <= 0 or not mask_bool.any():
        return mask_bool.copy()
    try:
        import cv2
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask_bool.astype(np.uint8), k) > 0
    except Exception:
        y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        return ndimage.binary_dilation(mask_bool, structure=(x * x + y * y) <= radius * radius)


def _find_bottom_ledges(d_norm, hero_ref_d: float, total_px: float, H: int):
    import numpy as np
    from scipy import ndimage

    ledge_thresh = max(hero_ref_d + 0.20, 0.56)
    ultra_near = d_norm > ledge_thresh
    ledges = np.zeros(d_norm.shape, dtype=bool)
    if ultra_near.sum() < total_px * 0.015:
        return ledges
    lbl, n = ndimage.label(ultra_near)
    for idx in range(1, n + 1):
        comp = lbl == idx
        if comp.sum() < total_px * 0.015:
            continue
        ys, _ = np.where(comp)
        if ys.mean() >= H * 0.68:
            ledges |= comp
    return ledges


def audit_shot_geometry(
    folder: Path | str,
    image: str,
    regions: Sequence[Mapping],
    *,
    depth_file: str | None = None,
    mask_dir: Path | str | None = None,
) -> dict[str, dict]:
    """Run zero-cost CPU geometric + Depth Pro 2 cross-checks on every region.

    Returns ``{region_id: {"geometry": {...}, "defects": [...]}}``.
    """
    import numpy as np
    from scipy import ndimage

    root = Path(folder)
    mdir = Path(mask_dir) if mask_dir is not None else (root / MASK_FOLDER)
    still_path = root / image
    if not still_path.is_file() or not regions:
        return {}
    with Image.open(still_path) as im:
        W, H = im.size
    total_px = float(max(1, W * H))
    d_norm = _load_depth_norm(root, depth_file, (W, H))

    loaded = []
    for idx, reg in enumerate(regions):
        rid = str(reg.get("id") or f"region_{idx + 1}")
        label = str(reg.get("label") or rid)
        role = str(reg.get("role") or "").lower() or classify_region_role(label)
        mname = str(reg.get("mask") or "")
        mp = mdir / mname if mname else None
        if mp is None or not mp.is_file():
            loaded.append((rid, label, role, None))
            continue
        mask = _load_mask_bool(mp, (W, H))
        loaded.append((rid, label, role, mask))

    fg_union = np.zeros((H, W), dtype=bool)
    for _, _, role, mask in loaded:
        if mask is not None and role in ("character", "object"):
            fg_union |= mask

    results: dict[str, dict] = {}
    for rid, label, role, mask in loaded:
        if mask is None or not mask.any():
            results[rid] = {
                "geometry": {"coverage": 0.0, "mask_px": 0},
                "defects": ["tiny_fragment"] if role == "character" else [],
            }
            continue
        mask_px = int(mask.sum())
        coverage = mask_px / total_px
        geom: dict = {
            "coverage": round(coverage, 5),
            "mask_px": mask_px,
            "role": role,
        }
        defects: list[str] = []
        if role == "character" and coverage < 0.002:
            defects.append("tiny_fragment")

        if d_norm is not None:
            vals = d_norm[mask]
            d15, d50, d85 = (float(np.percentile(vals, q)) for q in (15, 50, 85))
            geom["d15"] = round(d15, 4)
            geom["d50"] = round(d50, 4)
            geom["d85"] = round(d85, 4)
            geom["depth_iqr"] = round(d85 - d15, 4)

            ring_in = _dilate_px(mask, 12)
            ring_out = _dilate_px(mask, 56)
            ring = ring_out & (~ring_in) & (~fg_union)
            if ring.sum() < 120:
                ring = ring_out & (~ring_in)
            ring_bg = ring & (d_norm < d50 - 0.025)
            if ring_bg.sum() >= 100:
                ring_bg_d = float(np.median(d_norm[ring_bg]))
            elif (~fg_union).sum() >= 200:
                ring_bg_d = float(np.median(d_norm[~fg_union]))
            else:
                ring_bg_d = float(np.percentile(d_norm, 25))
            gap = d50 - ring_bg_d
            geom["ring_bg_d"] = round(ring_bg_d, 4)
            geom["depth_gap"] = round(gap, 4)

            if role in ("character", "object"):
                leak_ratio = 0.0
                if gap >= 0.08:
                    spill_thresh = ring_bg_d + 0.20 * gap
                    leak_ratio = float((vals < spill_thresh).mean())
                geom["depth_leak_ratio"] = round(leak_ratio, 4)
                if gap >= 0.08 and leak_ratio >= 0.18:
                    defects.append("depth_spill")

                trunc_px = 0
                trunc_ratio = 0.0
                if gap >= 0.06:
                    t_fg = ring_bg_d + 0.40 * gap
                    other_fg = fg_union & (~mask)
                    ledges = _find_bottom_ledges(d_norm, d50, total_px, H)
                    fg_cand = ((d_norm > t_fg) & (~other_fg) & (~ledges)) | mask
                    lbl, _ = ndimage.label(fg_cand)
                    keep = set(np.unique(lbl[mask])) - {0}
                    connected = np.isin(lbl, list(keep))
                    # Ignore runaway low-contrast bridges flooding most of the frame
                    if connected.mean() <= 0.85:
                        missing = connected & (~mask) & (~other_fg) & (~ledges)
                        # Cap measured missing mass so single huge bridges don't swamp metrics
                        trunc_px = int(missing.sum())
                        max_bridge_px = max(mask_px * 2.5, total_px * 0.22)
                        if trunc_px > max_bridge_px:
                            # Restrict to a 96px halo around mask to measure actual silhouette truncation
                            halo_miss = missing & _dilate_px(mask, 96)
                            trunc_px = int(halo_miss.sum())
                        trunc_ratio = trunc_px / float(max(1, mask_px))
                geom["depth_truncation_px"] = trunc_px
                geom["depth_truncation_ratio"] = round(trunc_ratio, 4)
                if trunc_ratio >= 0.10 and trunc_px >= int(0.005 * total_px):
                    defects.append("depth_truncation")

        results[rid] = {"geometry": geom, "defects": defects}
    return results


def _make_checker(w: int, h: int, cell: int = 12):
    import numpy as np

    yy = (np.arange(h)[:, None] // cell) & 1
    xx = (np.arange(w)[None, :] // cell) & 1
    dark = (xx ^ yy) == 0
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[dark] = (24, 30, 34)
    rgb[~dark] = (46, 54, 60)
    return rgb


def render_region_audit_card(
    still_rgb: Image.Image,
    mask_bool,
    *,
    region_id: str,
    label: str,
    role: str = "",
    panel_size: tuple[int, int] = (320, 260),
    footer: str = "",
) -> Image.Image:
    """Render zoomed 2-panel diagnostic crop: [ORIG + cyan contour | MASK CUTOUT on checkerboard]."""
    import numpy as np
    from scipy import ndimage

    W, H = still_rgb.size
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        x0, y0, x1, y1 = 0, 0, W, H
    else:
        bx0, bx1 = int(xs.min()), int(xs.max())
        by0, by1 = int(ys.min()), int(ys.max())
        pad_x = max(48, int(round((bx1 - bx0 + 1) * 0.25)))
        pad_y = max(48, int(round((by1 - by0 + 1) * 0.25)))
        x0, y0 = max(0, bx0 - pad_x), max(0, by0 - pad_y)
        x1, y1 = min(W, bx1 + pad_x + 1), min(H, by1 + pad_y + 1)

    orig_arr = np.asarray(still_rgb.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.uint8)
    m_crop = mask_bool[y0:y1, x0:x1]

    # Thin crisp 2px cyan contour strictly on the boundary so faces/eyes stay fully legible
    eroded = ndimage.binary_erosion(m_crop, iterations=2) if m_crop.any() else m_crop
    contour = m_crop & (~eroded)
    left_arr = orig_arr.copy()
    left_arr[contour] = (56, 232, 248)

    # Right panel: full-brightness masked pixels over dark checkerboard
    ch_h, ch_w = orig_arr.shape[:2]
    checker = _make_checker(ch_w, ch_h, cell=max(8, min(18, ch_w // 28)))
    right_arr = np.where(m_crop[..., None], orig_arr, (checker * 0.72 + orig_arr * 0.28).astype(np.uint8))

    pw, ph = panel_size
    bar_h = 24
    foot_h = 20 if footer else 0
    inner_h = max(40, ph - bar_h - foot_h)

    def _fit_panel(arr: np.ndarray, tag: str) -> Image.Image:
        im = Image.fromarray(arr, mode="RGB")
        im.thumbnail((pw, inner_h), Image.Resampling.LANCZOS)
        p = Image.new("RGB", (pw, inner_h), (14, 18, 24))
        ox = (pw - im.width) // 2
        oy = (inner_h - im.height) // 2
        p.paste(im, (ox, oy))
        d = ImageDraw.Draw(p)
        d.rectangle([4, 4, 4 + len(tag) * 6 + 10, 20], fill=(10, 14, 22))
        d.text((9, 6), tag, fill=(215, 235, 248))
        return p

    left_p = _fit_panel(left_arr, "ORIG + CONTOUR")
    right_p = _fit_panel(right_arr, "MASK CUTOUT")

    gap = 4
    total_w = pw * 2 + gap
    card = Image.new("RGB", (total_w, ph), (12, 16, 22))
    card.paste(left_p, (0, bar_h))
    card.paste(right_p, (pw + gap, bar_h))
    draw = ImageDraw.Draw(card)
    header = f"[{region_id}: {label}]" + (f" ({role})" if role else "")
    draw.rectangle([0, 0, total_w - 1, bar_h - 1], fill=(18, 24, 34))
    draw.text((8, 6), header[:72], fill=(241, 245, 249))
    if footer:
        draw.rectangle([0, bar_h + inner_h, total_w - 1, ph - 1], fill=(28, 20, 24))
        draw.text((8, bar_h + inner_h + 4), footer[:88], fill=(252, 165, 165))
    draw.rectangle([0, 0, total_w - 1, ph - 1], outline=(71, 85, 105), width=1)
    return card


def _pack_cards(cards: Sequence[Image.Image], *, cols: int = 2, gap: int = 8) -> Image.Image:
    if not cards:
        return Image.new("RGB", (64, 64), (12, 16, 22))
    cw, ch = cards[0].size
    cols = max(1, min(cols, len(cards)))
    rows = (len(cards) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cw + (cols - 1) * gap, rows * ch + (rows - 1) * gap), (8, 10, 14))
    for i, card in enumerate(cards):
        r, c = divmod(i, cols)
        canvas.paste(card, (c * (cw + gap), r * (ch + gap)))
    return canvas


def render_flagged_contact_sheet(
    flagged_entries: Sequence[dict],
    out_path: Path | str,
    *,
    cols: int = 1,
) -> Path | None:
    """Render zoomed 2-panel cards ONLY for flagged regions into a contact sheet."""
    cards: list[Image.Image] = []
    cache: dict[Path, Image.Image] = {}
    try:
        for entry in flagged_entries:
            still_path = Path(entry["still_path"])
            mask_path = Path(entry["mask_path"])
            if not still_path.is_file() or not mask_path.is_file():
                continue
            if still_path not in cache:
                with Image.open(still_path) as im:
                    cache[still_path] = im.convert("RGB")
            still = cache[still_path]
            mask_bool = _load_mask_bool(mask_path, still.size)
            defects_str = ",".join(entry.get("defects") or ()) or "low_score"
            footer = (
                f"{entry.get('shot_id', '')} | score={entry.get('score', '?')} "
                f"| {entry.get('severity', '')} | {defects_str} -> {entry.get('recommended_action', '')}"
            )
            cards.append(
                render_region_audit_card(
                    still,
                    mask_bool,
                    region_id=str(entry.get("id") or ""),
                    label=str(entry.get("label") or ""),
                    role=str(entry.get("role") or ""),
                    panel_size=(380, 300),
                    footer=footer,
                )
            )
    finally:
        cache.clear()
    if not cards:
        return None
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet = _pack_cards(cards, cols=max(1, cols), gap=10)
    sheet.save(dest, "JPEG", quality=90)
    return dest


def audit_region_masks_decision(
    folder: Path | str,
    image: str,
    regions: Sequence[Mapping],
    *,
    mask_dir: Path | str | None = None,
    api_key: str = "",
    timeout: int = 60,
) -> dict[str, dict]:
    """Batch multi-aspect ``gemini-decision-2`` scoring on zoomed 2-panel crops (1 call/shot).

    Returns ``{region_id: {"score": int, "aspects": {...}, "defects": [...]}}``.
    """
    key = decisions.key_or_none(api_key)
    root = Path(folder)
    mdir = Path(mask_dir) if mask_dir is not None else (root / MASK_FOLDER)
    still_path = root / image
    if key is None or not still_path.is_file() or not regions:
        return {}

    with Image.open(still_path) as im:
        still_rgb = im.convert("RGB")
        W, H = still_rgb.size

    cards: list[Image.Image] = []
    questions: dict[str, dict] = {}
    meta: list[tuple[int, str, str, str]] = []
    for idx, reg in enumerate(list(regions)[:MAX_DECISION_REGIONS]):
        rid = str(reg.get("id") or f"region_{idx + 1}")
        label = str(reg.get("label") or rid)
        role = str(reg.get("role") or "").lower() or classify_region_role(label)
        mname = str(reg.get("mask") or "")
        mp = mdir / mname if mname else None
        if mp is None or not mp.is_file():
            continue
        mask_bool = _load_mask_bool(mp, (W, H))
        cards.append(
            render_region_audit_card(
                still_rgb,
                mask_bool,
                region_id=rid,
                label=label,
                role=role,
                panel_size=(300, 240),
            )
        )
        questions[f"qual_{idx}"] = decisions.score(
            f"For the card labeled '[{rid}: {label}]', rate overall segmentation mask quality "
            f"by comparing the left ORIG+CONTOUR panel against the right MASK CUTOUT panel.",
            SEGMENT_QUALITY_LEVELS,
        )
        questions[f"miss_{idx}"] = decisions.yes_no(
            f"In card '[{rid}: {label}]', does the right MASK CUTOUT cut off or omit a visible part of '{label}' "
            f"(for example part of the face, eye, glasses/monocle, hair, hand, arm, or key silhouette)?",
            yes=f"Visible parts of '{label}' are missing or sliced off in the cutout.",
            no=f"The cutout captures the complete visible '{label}' (ignoring genuine occlusion).",
        )
        questions[f"spill_{idx}"] = decisions.yes_no(
            f"In card '[{rid}: {label}]', does the right MASK CUTOUT spill noticeably into the background, wall, sky, "
            f"or a neighboring object/person that is NOT '{label}'?",
            yes="Noticeable background or neighboring object/person pixels are included in the cutout.",
            no="The cutout stays tightly on the target with negligible spill.",
        )
        questions[f"wrong_{idx}"] = decisions.yes_no(
            f"In card '[{rid}: {label}]', does the mask highlight the wrong person or object instead of '{label}'?",
            yes=f"The masked target is clearly not '{label}'.",
            no=f"The masked target corresponds to '{label}'.",
        )
        questions[f"edge_{idx}"] = decisions.yes_no(
            f"In card '[{rid}: {label}]', are the mask edges visibly jagged, blocky, or bleeding a distracting halo?",
            yes="Edges look rough, blocky, or show obvious background halo.",
            no="Edges look clean and well-aligned to the object contour.",
        )
        meta.append((idx, rid, label, role))

    if not cards or not questions:
        return {}

    grid = _pack_cards(cards, cols=min(2, len(cards)), gap=8)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            grid_path = Path(tmp) / "audit_grid.jpg"
            grid.save(grid_path, "JPEG", quality=90)
            with ExitStack() as stack:
                blocks = decisions.prepare_input_blocks(
                    [
                        decisions.text(
                            "Inspect each numbered 2-panel card independently. "
                            "Left panel shows the original zoomed crop with a thin cyan contour. "
                            "Right panel shows the exact masked cutout on a dark checkerboard (outside pixels dimmed). "
                            "Check strictly for the named target on each card: missing face/eye/hair/limb parts, "
                            "background or neighbor spillover, wrong target, and jagged/haloed edges. "
                            "Do NOT penalize genuine physical occlusion by foreground props or pillars."
                        ),
                        decisions.media_spec(grid_path, resolution="high"),
                    ],
                    key=key,
                    stack=stack,
                    default_resolution="high",
                    question_count=len(questions),
                )
                answers = decisions.decide(questions, blocks, key=key, timeout=timeout)
    except Exception as exc:
        _LOG.warning("Decision segment audit failed for %s: %s", image, exc)
        return {}

    out: dict[str, dict] = {}
    for idx, rid, _label, _role in meta:
        qual = decisions.score_pct(answers.get(f"qual_{idx}"))
        p_miss = decisions.yes_probability(answers.get(f"miss_{idx}"))
        p_spill = decisions.yes_probability(answers.get(f"spill_{idx}"))
        p_wrong = decisions.yes_probability(answers.get(f"wrong_{idx}"))
        p_edge = decisions.yes_probability(answers.get(f"edge_{idx}"))
        aspects: dict[str, float | int] = {}
        if qual is not None:
            aspects["overall_quality"] = qual
        if p_miss is not None:
            aspects["missing_parts"] = round(p_miss, 4)
        if p_spill is not None:
            aspects["bg_spillover"] = round(p_spill, 4)
        if p_wrong is not None:
            aspects["wrong_target"] = round(p_wrong, 4)
        if p_edge is not None:
            aspects["edge_roughness"] = round(p_edge, 4)
        if not aspects:
            continue
        defects: list[str] = []
        if p_miss is not None and p_miss >= DEFECT_PROB_THRESHOLD:
            defects.append("missing_parts")
        if p_spill is not None and p_spill >= DEFECT_PROB_THRESHOLD:
            defects.append("bg_spillover")
        if p_wrong is not None and p_wrong >= DEFECT_PROB_THRESHOLD:
            defects.append("wrong_target")
        if p_edge is not None and p_edge >= DEFECT_PROB_THRESHOLD:
            defects.append("edge_roughness")
        if qual is None:
            # Synthesize 0..100 score from defect probabilities if rubric answer omitted
            penalty = 0.0
            penalty += (p_wrong or 0.0) * 60.0
            penalty += (p_miss or 0.0) * 40.0
            penalty += (p_spill or 0.0) * 35.0
            penalty += (p_edge or 0.0) * 18.0
            qual = int(round(max(0.0, min(100.0, 100.0 - penalty))))
        out[rid] = {"score": int(qual), "aspects": aspects, "defects": defects}
    return out


def _recommended_action(defects: Sequence[str], score: int) -> str:
    dset = set(defects)
    if "wrong_target" in dset:
        return "resegment_or_relabel"
    if "depth_truncation" in dset or "missing_parts" in dset:
        return "depth_complete"
    if "depth_spill" in dset or "bg_spillover" in dset:
        return "depth_trim_spill"
    if "edge_roughness" in dset:
        return "refine_edges"
    if "tiny_fragment" in dset:
        return "resegment_or_relabel"
    if score < FLAG_SCORE_THRESHOLD:
        return "inspect_manually"
    return "none"


def audit_shot_regions(
    folder: Path | str,
    image: str,
    regions: Sequence[Mapping],
    *,
    depth_file: str | None = None,
    mask_dir: Path | str | None = None,
    use_decision: bool = False,
    api_key: str = "",
    write_sidecar: bool = True,
) -> tuple[list[dict], dict]:
    """Score and flag every region on a still. **Never deletes any region.**

    Returns ``(updated_regions, audit_report)``.
    """
    root = Path(folder)
    geom_map = audit_shot_geometry(root, image, regions, depth_file=depth_file, mask_dir=mask_dir)
    decision_map = (
        audit_region_masks_decision(root, image, regions, mask_dir=mask_dir, api_key=api_key)
        if use_decision and regions
        else {}
    )
    decision_used = bool(decision_map)

    updated: list[dict] = []
    report_regions: list[dict] = []
    flagged_count = 0
    for idx, reg in enumerate(regions):
        rid = str(reg.get("id") or f"region_{idx + 1}")
        label = str(reg.get("label") or rid)
        role = str(reg.get("role") or "").lower() or classify_region_role(label)

        ginfo = geom_map.get(rid) or {"geometry": {}, "defects": []}
        dinfo = decision_map.get(rid)
        geom = ginfo["geometry"]
        defects = list(dict.fromkeys([*(ginfo["defects"]), *((dinfo or {}).get("defects") or ())]))
        aspects = dict((dinfo or {}).get("aspects") or {})

        if dinfo is not None:
            score = int(dinfo["score"])
            miss_prob = float(aspects.get("missing_parts", 1.0)) if "missing_parts" in aspects else 1.0
            # When gemini-decision-2 visually confirms the silhouette is complete, adjacent same-depth
            # tables/railings/curtains touching a character are physical contact, not mask truncation.
            if "depth_truncation" in defects and score >= 76 and miss_prob < 0.25:
                defects = [d for d in defects if d != "depth_truncation"]
            # Apply modest geometric tie-breaker penalty when objective depth defects agree
            if "depth_truncation" in defects and "missing_parts" not in defects:
                score = max(0, score - 12)
            if "depth_spill" in defects and "bg_spillover" not in defects:
                score = max(0, score - 10)
            source = "gemini-decision-2+geometry"
        else:
            score = 100
            if "tiny_fragment" in defects:
                score -= 55
            if "depth_truncation" in defects:
                tr = float(geom.get("depth_truncation_ratio") or 0.0)
                score -= int(round(min(50.0, 22.0 + tr * 45.0)))
            if "depth_spill" in defects:
                lr = float(geom.get("depth_leak_ratio") or 0.0)
                score -= int(round(min(45.0, 20.0 + lr * 45.0)))
            score = max(0, min(100, score))
            source = "geometry"

        flagged = bool(score < FLAG_SCORE_THRESHOLD or any(d in CRITICAL_DEFECTS for d in defects))
        if "wrong_target" in defects or ("missing_parts" in defects and "depth_truncation" in defects) or score < HIGH_SEVERITY_SCORE:
            severity = "high"
        elif flagged:
            severity = "medium"
        else:
            severity = "ok"
        action = _recommended_action(defects, score)
        if flagged:
            flagged_count += 1

        audit_entry = {
            "score": score,
            "verify_score": round(score / 100.0, 4),
            "flagged": flagged,
            "severity": severity,
            "defects": sorted(defects),
            "recommended_action": action,
            "source": source,
            "aspects": aspects,
            "geometry": geom,
        }
        reg_copy = {
            **dict(reg),
            "verify_score": audit_entry["verify_score"],
            "audit_score": score,
            "flagged": flagged,
            "defects": audit_entry["defects"],
            "audit": audit_entry,
        }
        updated.append(reg_copy)
        report_regions.append({"id": rid, "label": label, "role": role, "mask": reg.get("mask", ""), **audit_entry})

    report = {
        "version": AUDIT_VERSION,
        "image": image,
        "depth_file": str(depth_file or ""),
        "decision_used": decision_used,
        "total_regions": len(updated),
        "flagged_count": flagged_count,
        "regions": report_regions,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if write_sidecar:
        write_audit_report(root, image, report)
    return updated, report


def _canonical_mask_name(image: str, region_id: str, mask_bytes: bytes) -> str:
    digest = hashlib.sha256(mask_bytes).hexdigest()[:32]
    return f"{image}.{digest}.{region_id}.png"


def refine_region_mask_from_depth(
    folder: Path | str,
    image: str,
    depth_file: str,
    region: Mapping,
    all_regions: Sequence[Mapping] = (),
    *,
    mode: str = "auto",
) -> tuple[dict, dict]:
    """Deterministically refine a flagged region mask using Depth Pro 2 / MoGe-3 depth.

    - ``mode="complete"`` (or ``auto`` for ``depth_truncation``/``missing_parts``): grows the mask
      across connected Depth Pro 2 foreground pixels (excluding other foreground masks and bottom
      ledges, with runaway-bridge guard) and fills interior holes.
    - ``mode="trim_spill"`` (or ``auto`` for ``depth_spill``/``bg_spillover``): trims pixels whose
      depth falls close to the surrounding background ring depth, keeping the largest clean core.

    Saves a canonical RGBA mask PNG under ``.effect-masks/`` and returns ``(new_region, stats)``.
    """
    import io
    import numpy as np
    from scipy import ndimage

    root = Path(folder)
    mdir = root / MASK_FOLDER
    mdir.mkdir(parents=True, exist_ok=True)
    with Image.open(root / image) as im:
        W, H = im.size
    total_px = float(max(1, W * H))
    d_norm = _load_depth_norm(root, depth_file, (W, H))
    if d_norm is None:
        raise ValueError(f"Depth map required to refine {image}/{region.get('id')}.")

    rid = str(region.get("id") or "region_1")
    cur_mask = _load_mask_bool(mdir / str(region["mask"]), (W, H))
    orig_px = int(cur_mask.sum())
    if orig_px == 0:
        return dict(region), {"changed_px": 0, "orig_px": 0, "new_px": 0, "mode": mode}

    other_fg = np.zeros((H, W), dtype=bool)
    for other in all_regions:
        oid = str(other.get("id") or "")
        if oid == rid:
            continue
        orole = str(other.get("role") or "").lower() or classify_region_role(other.get("label"))
        omask = str(other.get("mask") or "")
        if orole in ("character", "object") and omask and (mdir / omask).is_file():
            other_fg |= _load_mask_bool(mdir / omask, (W, H))

    vals = d_norm[cur_mask]
    d50 = float(np.percentile(vals, 50))
    ring = _dilate_px(cur_mask, 56) & (~_dilate_px(cur_mask, 12)) & (~other_fg)
    ring_bg = ring & (d_norm < d50 - 0.025)
    ring_bg_d = float(np.median(d_norm[ring_bg])) if ring_bg.sum() >= 100 else float(np.percentile(d_norm, 25))
    gap = max(0.0, d50 - ring_bg_d)

    defects = set(region.get("defects") or ())
    if mode == "auto":
        if defects & {"depth_truncation", "missing_parts"}:
            mode = "complete"
        elif defects & {"depth_spill", "bg_spillover"}:
            mode = "trim_spill"
        else:
            mode = "complete"

    refined = cur_mask.copy()
    if mode == "complete" and gap >= 0.05:
        ledges = _find_bottom_ledges(d_norm, d50, total_px, H)
        t_fg = ring_bg_d + 0.36 * gap
        cand = ((d_norm > t_fg) & (~other_fg) & (~ledges)) | cur_mask
        lbl, _ = ndimage.label(cand)
        keep = set(np.unique(lbl[cur_mask])) - {0}
        grown = np.isin(lbl, list(keep)) | cur_mask
        max_px = max(orig_px * 2.5, orig_px + total_px * 0.16)
        if grown.mean() > 0.85 or grown.sum() > max_px:
            t_tight = ring_bg_d + 0.50 * gap
            cand2 = ((d_norm > t_tight) & (~other_fg) & (~ledges)) | cur_mask
            lbl2, _ = ndimage.label(cand2)
            keep2 = set(np.unique(lbl2[cur_mask])) - {0}
            grown = np.isin(lbl2, list(keep2)) | cur_mask
            if grown.mean() > 0.85 or grown.sum() > max_px:
                grown = (grown & _dilate_px(cur_mask, 96)) | cur_mask
        refined = ndimage.binary_fill_holes(grown & (~other_fg)) | cur_mask
    elif mode == "trim_spill" and gap >= 0.06:
        t_keep = ring_bg_d + 0.30 * gap
        trimmed = cur_mask & (d_norm >= t_keep)
        lbl, n = ndimage.label(trimmed)
        if n > 0:
            sizes = ndimage.sum(trimmed, lbl, range(1, n + 1))
            max_sz = float(np.max(sizes))
            keep_ids = [i + 1 for i, sz in enumerate(sizes) if sz >= max_sz * 0.08]
            trimmed = np.isin(lbl, keep_ids)
        if trimmed.sum() >= orig_px * 0.25:
            refined = ndimage.binary_fill_holes(trimmed)

    # Save canonical RGBA mask PNG
    alpha = (refined.astype(np.uint8) * 255)
    rgba = Image.new("RGBA", (W, H), (255, 255, 255))
    rgba.putalpha(Image.fromarray(alpha, mode="L"))
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    fname = _canonical_mask_name(image, rid, raw_bytes)
    dest = mdir / fname
    if not dest.is_file():
        tmp = dest.with_name(f".{dest.name}.{uuid4().hex[:8]}.tmp")
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dest)

    ys, xs = np.where(refined)
    if len(xs):
        nbox = [
            round(float(xs.min()) / W, 4),
            round(float(ys.min()) / H, 4),
            round(float(xs.max() + 1) / W, 4),
            round(float(ys.max() + 1) / H, 4),
        ]
    else:
        nbox = list(region.get("box") or [0.0, 0.0, 1.0, 1.0])

    new_reg = {
        "id": rid,
        "label": str(region.get("label") or rid),
        "role": str(region.get("role") or classify_region_role(region.get("label"))),
        "mask": fname,
        "box": nbox,
        "source": "depth_refined",
    }
    stats = {
        "mode": mode,
        "orig_px": orig_px,
        "new_px": int(refined.sum()),
        "added_px": int((refined & (~cur_mask)).sum()),
        "removed_px": int((cur_mask & (~refined)).sum()),
        "changed_px": int((refined ^ cur_mask).sum()),
    }
    return new_reg, stats
