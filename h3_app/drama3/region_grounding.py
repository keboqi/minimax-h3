"""Visual region grounding for SAM 3.1: Vision LLM (Option 2) and Gemini Decision grid (Option 1).

Both grounders produce a unified list of normalized proposal dicts ready for
hybrid text + point SAM 3.1 segmentation::

    {
        "id": "ground_1",
        "label": "desk lantern",
        "prompt": "brass desk lamp",
        "role": "light_source",
        "box": [x0, y0, x1, y1],          # optional normalized 0..1 [x0, y0, x1, y1]
        "include": [[x, y], ...],          # normalized 0..1 interior points
        "exclude": [[x, y], ...],          # optional normalized 0..1 exterior points
        "merge": False,
        "confidence": 0.91,                # optional 0..1 score
        "source": "vlm" | "decision",
    }
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from h3_app.drama3.effect_regions import (
    MAX_REGIONS,
    MERGE_LABELS,
    OBJECTS,
    classify_region_role,
    concepts_with_people,
)
from h3_app.drama3.visual_plan import _reply_json
from h3_app.errors import H3Error
from h3_app.llm import decisions
from h3_app.prompt_writers.common import read_system_prompt, write_prompt

MODE_CONCEPTS = "concepts"
MODE_VLM = "vlm"
MODE_DECISION = "decision"
DETECTION_MODES = (MODE_CONCEPTS, MODE_VLM, MODE_DECISION)

VALID_ROLES = frozenset({"character", "light_source", "opening", "shelter", "surface", "display", "object"})

GRID_COLS = 6
GRID_ROWS = 4
GRID_ROW_LETTERS = "ABCDEFGH"

# Curated cinematic concepts probed in Gemini Decision Step 1 (merged with shot-derived concepts).
DECISION_CORE_CANDIDATES = (
    "person",
    "window",
    "skylight",
    "door",
    "archway",
    "lamp",
    "lantern",
    "candle",
    "fire",
    "fireplace",
    "umbrella",
    "awning",
    "pillar",
    "puddle",
    "screen",
    "mirror",
    "tree",
    "vehicle",
    "sign",
    "table",
    "chair",
)


def normalize_detection_mode(value: Any, *, default: str = MODE_CONCEPTS) -> str:
    cleaned = str(value or "").strip().lower()
    return cleaned if cleaned in DETECTION_MODES else default


def _clamp01(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 4)


def _norm_text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _parse_box(entry: Mapping[str, Any]) -> list[float] | None:
    """Parse either Gemini native `box_2d` ([ymin, xmin, ymax, xmax] in 0..1000) or normalized `box` ([x0, y0, x1, y1] in 0..1)."""
    raw_2d = entry.get("box_2d")
    if isinstance(raw_2d, (list, tuple)) and len(raw_2d) == 4:
        try:
            vals = [float(v) for v in raw_2d]
        except (TypeError, ValueError):
            vals = []
        if len(vals) == 4 and all(isfinite(v) for v in vals):
            scale = 1000.0 if max(vals) > 1.0 else 1.0
            ymin, xmin, ymax, xmax = (v / scale for v in vals)
            x0, x1 = _clamp01(min(xmin, xmax)), _clamp01(max(xmin, xmax))
            y0, y1 = _clamp01(min(ymin, ymax)), _clamp01(max(ymin, ymax))
            if x1 - x0 >= 0.01 and y1 - y0 >= 0.01:
                return [x0, y0, x1, y1]

    raw_box = entry.get("box")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            vals = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            vals = []
        if len(vals) == 4 and all(isfinite(v) for v in vals):
            scale = 1000.0 if max(vals) > 1.0 else 1.0
            x0, y0, x1, y1 = (v / scale for v in vals)
            x0, x1 = _clamp01(min(x0, x1)), _clamp01(max(x0, x1))
            y0, y1 = _clamp01(min(y0, y1)), _clamp01(max(y0, y1))
            if x1 - x0 >= 0.01 and y1 - y0 >= 0.01:
                return [x0, y0, x1, y1]
    return None


def _parse_points(raw: Any, *, max_points: int = 8) -> list[list[float]]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[list[float]] = []
    seen: set[tuple[float, float]] = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError):
            continue
        if not (isfinite(x) and isfinite(y)):
            continue
        if x > 1.0 or y > 1.0:
            x, y = x / 1000.0, y / 1000.0
        pt = (_clamp01(x), _clamp01(y))
        if pt not in seen:
            seen.add(pt)
            out.append([pt[0], pt[1]])
        if len(out) >= max_points:
            break
    return out


def _points_from_box(box: Sequence[float]) -> list[list[float]]:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    if (x1 - x0) >= (y1 - y0):
        return [
            [_clamp01(x0 + (x1 - x0) * 0.35), _clamp01(cy)],
            [_clamp01(x0 + (x1 - x0) * 0.65), _clamp01(cy)],
        ]
    return [
        [_clamp01(cx), _clamp01(y0 + (y1 - y0) * 0.35)],
        [_clamp01(cx), _clamp01(y0 + (y1 - y0) * 0.65)],
    ]


# ---------------------------------------------------------------------------
# Option 2: Vision LLM Grounding (open-vocabulary label + box_2d + points)
# ---------------------------------------------------------------------------

def grounding_prompt_path(runtime=None) -> Path:
    if runtime is not None:
        systems = getattr(runtime, "prompt_systems", {}) or {}
        if "Sound Stage region grounding" in systems:
            return Path(systems["Sound Stage region grounding"])
        script_dir = getattr(runtime, "script_dir", None)
        if script_dir is not None:
            return Path(script_dir) / "prompts" / "prompt_soundstage_region_grounding.txt"
    return Path(__file__).resolve().parents[2] / "prompts" / "prompt_soundstage_region_grounding.txt"


def parse_vlm_grounding_reply(reply: str | Mapping[str, Any], *, max_regions: int = MAX_REGIONS) -> list[dict[str, Any]]:
    """Parse and normalize a Vision LLM grounding JSON reply into SAM 3.1 region proposals."""
    parsed = reply if isinstance(reply, Mapping) else _reply_json(str(reply or ""))
    if isinstance(parsed, list):
        raw_regions = parsed
    elif isinstance(parsed, Mapping) and isinstance(parsed.get("regions"), list):
        raw_regions = parsed["regions"]
    else:
        raise H3Error("Region grounding reply must be a JSON object with a 'regions' list.")

    proposals: list[dict[str, Any]] = []
    for entry in raw_regions:
        if not isinstance(entry, Mapping):
            continue
        label = _norm_text(entry.get("label"), 48)
        prompt = _norm_text(entry.get("prompt"), 64)
        if not prompt and label.isascii():
            prompt = label
        if prompt and not prompt.isascii():
            prompt = ""
        if not label:
            label = prompt
        if not label:
            continue

        box = _parse_box(entry)
        include = _parse_points(entry.get("include") or entry.get("points"), max_points=8)
        exclude = _parse_points(entry.get("exclude"), max_points=8)
        if not include and box is not None:
            include = _points_from_box(box)
        if not prompt and not include:
            continue

        raw_role = str(entry.get("role") or "").strip().lower()
        role = raw_role if raw_role in VALID_ROLES else classify_region_role(prompt or label)
        merge = bool(entry.get("merge", False))

        spec: dict[str, Any] = {
            "id": f"vlm_{len(proposals) + 1}",
            "label": label,
            "prompt": prompt.lower(),
            "role": role,
            "include": include,
            "exclude": exclude,
            "merge": merge,
            "source": MODE_VLM,
        }
        if box is not None:
            spec["box"] = box
        proposals.append(spec)
        if len(proposals) >= max(1, int(max_regions)):
            break
    return proposals


def ground_regions_vlm(
    image_path: str | Path,
    *,
    row: Mapping[str, Any] | None = None,
    subjects: Mapping[str, Mapping[str, Any]] | None = None,
    writer: tuple[Any, ...] | None = None,
    runtime=None,
    max_regions: int = MAX_REGIONS,
) -> list[dict[str, Any]]:
    """Option 2: Use a Vision LLM (e.g. Gemini Flash) to detect & localize visible scene elements."""
    img = Path(image_path)
    if not img.is_file():
        raise H3Error(f"Shot image not found for grounding: {img}")

    row = row or {}
    subjects = subjects or {}
    subject_hints = []
    for key in row.get("subjects", ()):
        subj = subjects.get(key)
        if not subj or subj.get("kind") == "locations":
            continue
        subject_hints.append({
            "key": key,
            "kind": subj.get("kind", ""),
            "anchor": _norm_text(subj.get("anchor", ""), 160),
        })

    request_payload = {
        "max_regions": max(1, int(max_regions)),
        **({"shot_prompt": _norm_text(row.get("prompt", ""), 600)} if row.get("prompt") else {}),
        **({"beat": _norm_text(row.get("beat", ""), 240)} if row.get("beat") else {}),
        **({"subjects": subject_hints} if subject_hints else {}),
    }
    request_str = json.dumps(request_payload, ensure_ascii=False)
    system_path = grounding_prompt_path(runtime)
    system_prompt = read_system_prompt(system_path, "Sound Stage region grounding")

    if writer is not None:
        model, gemini_key, backend, openai_key, openai_model, openai_url = writer
    else:
        model, gemini_key, backend, openai_key, openai_model, openai_url = (
            "", "", "Global", "", "", None,
        )

    reply, status = write_prompt(
        prompt=request_str,
        request_text=request_str,
        model=model,
        temporary_api_key=gemini_key,
        backend=backend,
        openai_api_key=openai_key,
        openai_model=openai_model,
        openai_base_url=openai_url,
        target="Sound Stage region grounding",
        system_path=system_path,
        system_prompt_override=system_prompt,
        media_values=[("<Shot Image>", img)],
        context="",
        temperature=0.2,
        json_output=True,
    )
    if status.startswith("Prompt enhancement failed"):
        raise H3Error(status)
    return parse_vlm_grounding_reply(reply, max_regions=max_regions)


# ---------------------------------------------------------------------------
# Option 1: Gemini Decision Grounding (presence yes/no + labeled grid yes/no)
# ---------------------------------------------------------------------------

def grid_cell_id(col: int, row: int) -> str:
    return f"{GRID_ROW_LETTERS[row]}{col + 1}"


def grid_cell_bounds(col: int, row: int, cols: int = GRID_COLS, rows: int = GRID_ROWS) -> list[float]:
    return [
        _clamp01(col / cols),
        _clamp01(row / rows),
        _clamp01((col + 1) / cols),
        _clamp01((row + 1) / rows),
    ]


def grid_cell_center(col: int, row: int, cols: int = GRID_COLS, rows: int = GRID_ROWS) -> list[float]:
    return [_clamp01((col + 0.5) / cols), _clamp01((row + 0.5) / rows)]


def render_grid_overlay(
    image_path: str | Path,
    out_path: str | Path,
    *,
    cols: int = GRID_COLS,
    rows: int = GRID_ROWS,
    max_side: int = 1024,
) -> Path:
    """Render a crisp, semi-transparent labeled spatial grid (A1..F4) onto a copy of the still."""
    with Image.open(image_path) as base_img:
        rgb = base_img.convert("RGB")
    longest = max(rgb.size)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        rgb = rgb.resize(
            (max(1, round(rgb.size[0] * scale)), max(1, round(rgb.size[1] * scale))),
            Image.Resampling.LANCZOS,
        )
    width, height = rgb.size
    canvas = rgb.convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Subtle cyan/white grid lines with dark halo for readability on both dark and bright scenes.
    for c in range(1, cols):
        x = round(c * width / cols)
        draw.line([(x, 0), (x, height)], fill=(0, 0, 0, 140), width=3)
        draw.line([(x, 0), (x, height)], fill=(240, 250, 255, 190), width=1)
    for r in range(1, rows):
        y = round(r * height / rows)
        draw.line([(0, y), (width, y)], fill=(0, 0, 0, 140), width=3)
        draw.line([(0, y), (width, y)], fill=(240, 250, 255, 190), width=1)

    for r in range(rows):
        for c in range(cols):
            label = grid_cell_id(c, r)
            x0 = round(c * width / cols) + 4
            y0 = round(r * height / rows) + 4
            try:
                tbox = draw.textbbox((0, 0), label)
                tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
            except AttributeError:
                tw, th = len(label) * 6, 11
            draw.rectangle((x0, y0, x0 + tw + 6, y0 + th + 4), fill=(10, 14, 18, 185))
            draw.text((x0 + 3, y0 + 2), label, fill=(255, 245, 180, 245))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(canvas, overlay).convert("RGB").save(dest, format="JPEG", quality=88)
    return dest


def decision_candidate_concepts(
    row: Mapping[str, Any] | None = None,
    subjects: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    extra_candidates: Sequence[str] = (),
    max_candidates: int = 32,
) -> list[str]:
    """Build a deduplicated ASCII English candidate pool for Gemini Decision presence probing."""
    shot_labels, _ = concepts_with_people(row or {}, subjects or {})
    pool = list(dict.fromkeys([
        *shot_labels,
        *(c.strip().lower() for c in extra_candidates if isinstance(c, str) and c.strip() and c.isascii()),
        *DECISION_CORE_CANDIDATES,
        *OBJECTS,
    ]))
    return [item for item in pool if item and item.isascii()][:max(1, int(max_candidates))]


def _proposal_from_grid_probs(
    concept: str,
    cell_probs: Mapping[tuple[int, int], float],
    *,
    cols: int = GRID_COLS,
    rows: int = GRID_ROWS,
    cell_threshold: float = 0.62,
    fallback_threshold: float = 0.42,
    exclude_threshold: float = 0.15,
    presence_prob: float = 1.0,
    index: int = 1,
) -> dict[str, Any] | None:
    """Convert a 2D grid probability map for one concept into box + include/exclude SAM 3.1 points."""
    ranked = sorted(cell_probs.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked:
        return None
    hits = [(coord, prob) for coord, prob in ranked if prob >= cell_threshold]
    if not hits:
        top_coord, top_prob = ranked[0]
        if top_prob < fallback_threshold:
            return None
        hits = [(top_coord, top_prob)]

    hit_coords = [coord for coord, _ in hits]
    hit_set = set(hit_coords)
    min_c = min(c for c, _ in hit_coords)
    max_c = max(c for c, _ in hit_coords)
    min_r = min(r for _, r in hit_coords)
    max_r = max(r for _, r in hit_coords)
    box = [
        _clamp01(min_c / cols),
        _clamp01(min_r / rows),
        _clamp01((max_c + 1) / cols),
        _clamp01((max_r + 1) / rows),
    ]

    # Pick up to 4 highest-confidence cell centers as include points.
    include = [grid_cell_center(c, r, cols, rows) for (c, r), _ in hits[:4]]
    if len(include) == 1:
        # Spread a second interior point inside the same cell so SAM receives 2 distinct interior points.
        c0, r0 = hit_coords[0]
        b = grid_cell_bounds(c0, r0, cols, rows)
        include = _points_from_box(b)

    # Pick up to 4 low-probability immediate neighbor cells as exclude points for cleaner edges.
    neighbor_candidates: list[tuple[float, tuple[int, int]]] = []
    seen_neighbors: set[tuple[int, int]] = set()
    for c, r in hit_coords:
        for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nc, nr = c + dc, r + dr
            if 0 <= nc < cols and 0 <= nr < rows and (nc, nr) not in hit_set and (nc, nr) not in seen_neighbors:
                seen_neighbors.add((nc, nr))
                prob = cell_probs.get((nc, nr), 1.0)
                if prob <= exclude_threshold:
                    neighbor_candidates.append((prob, (nc, nr)))
    neighbor_candidates.sort(key=lambda item: item[0])
    exclude = [grid_cell_center(c, r, cols, rows) for _, (c, r) in neighbor_candidates[:4]]

    return {
        "id": f"dec_{index}",
        "label": concept,
        "prompt": concept.lower(),
        "role": classify_region_role(concept),
        "box": box,
        "include": include,
        "exclude": exclude,
        "merge": concept.lower() in MERGE_LABELS,
        "confidence": round(float(presence_prob), 4),
        "source": MODE_DECISION,
    }


def ground_regions_decision(
    image_path: str | Path,
    *,
    row: Mapping[str, Any] | None = None,
    subjects: Mapping[str, Mapping[str, Any]] | None = None,
    api_key: str = "",
    max_regions: int = MAX_REGIONS,
    extra_candidates: Sequence[str] = (),
    grid_cols: int = GRID_COLS,
    grid_rows: int = GRID_ROWS,
    presence_threshold: float = 0.60,
    cell_threshold: float = 0.62,
    exclude_threshold: float = 0.15,
) -> list[dict[str, Any]]:
    """Option 1: Pure Gemini Decision grounding (presence yes/no batch + labeled grid heatmap)."""
    img = Path(image_path)
    if not img.is_file():
        raise H3Error(f"Shot image not found for Decision grounding: {img}")
    key = decisions.resolve_decision_key(api_key, required=True, action="Decision region grounding")
    assert key is not None

    candidates = decision_candidate_concepts(row, subjects, extra_candidates=extra_candidates)
    if not candidates:
        return []

    shot_hint = _norm_text((row or {}).get("prompt", ""), 400)
    header_parts = ["Inspect this Sound Stage still image and determine which objects are clearly visible."]
    if shot_hint:
        header_parts.append(f"Shot description (for context only — judge strictly by what is visible): {shot_hint}")

    # Step 1: Batched presence check across all candidate concepts in 1 Decision request.
    presence_qs = {
        f"p_{idx}": decisions.yes_no(
            f"Is a '{concept}' clearly visible in this image?",
            yes=f"At least one '{concept}' is visibly drawn in the scene.",
            no=f"No '{concept}' is visible in this image.",
        )
        for idx, concept in enumerate(candidates)
    }
    with ExitStack() as stack:
        blocks = decisions.prepare_input_blocks(
            [decisions.text("\n".join(header_parts)), decisions.media_spec(img, resolution="medium")],
            key=key,
            stack=stack,
            default_resolution="medium",
            question_count=len(presence_qs),
        )
        presence_answers = decisions.decide(presence_qs, blocks, key=key, timeout=45)

    present: list[tuple[str, float]] = []
    for idx, concept in enumerate(candidates):
        prob = decisions.yes_probability(presence_answers.get(f"p_{idx}"))
        if prob is not None and prob >= presence_threshold:
            present.append((concept, prob))
    present.sort(key=lambda item: item[1], reverse=True)
    present = present[:max(1, int(max_regions))]
    if not present:
        return []

    # Step 2: Render labeled spatial grid and localize each present concept in 1 Decision request.
    with TemporaryDirectory() as tmpdir:
        grid_img = render_grid_overlay(
            img,
            Path(tmpdir) / "grid.jpg",
            cols=grid_cols,
            rows=grid_rows,
        )
        grid_qs: dict[str, dict[str, Any]] = {}
        meta_by_q: dict[str, tuple[int, int, int]] = {}
        for c_idx, (concept, _prob) in enumerate(present):
            for r in range(grid_rows):
                for c in range(grid_cols):
                    cid = grid_cell_id(c, r)
                    qk = f"g_{c_idx}_{cid}"
                    grid_qs[qk] = decisions.yes_no(
                        f"Does grid cell {cid} contain part of the '{concept}'?",
                        yes=f"The '{concept}' visibly overlaps grid cell {cid}.",
                        no=f"Grid cell {cid} does not contain the '{concept}'.",
                    )
                    meta_by_q[qk] = (c_idx, c, r)

        with ExitStack() as stack:
            blocks = decisions.prepare_input_blocks(
                [
                    decisions.text(
                        f"This still image has a {grid_cols}x{grid_rows} labeled grid "
                        f"({grid_cell_id(0, 0)} to {grid_cell_id(grid_cols - 1, grid_rows - 1)}). "
                        "For each question, judge whether the named object visibly overlaps that labeled grid cell."
                    ),
                    decisions.media_spec(grid_img, resolution="medium"),
                ],
                key=key,
                stack=stack,
                default_resolution="medium",
                question_count=len(grid_qs),
            )
            grid_answers = decisions.decide(grid_qs, blocks, key=key, timeout=60)

    probs_by_concept: list[dict[tuple[int, int], float]] = [{} for _ in present]
    for qk, (c_idx, c, r) in meta_by_q.items():
        prob = decisions.yes_probability(grid_answers.get(qk))
        if prob is not None:
            probs_by_concept[c_idx][(c, r)] = prob

    proposals: list[dict[str, Any]] = []
    for c_idx, (concept, pres_prob) in enumerate(present):
        prop = _proposal_from_grid_probs(
            concept,
            probs_by_concept[c_idx],
            cols=grid_cols,
            rows=grid_rows,
            cell_threshold=cell_threshold,
            exclude_threshold=exclude_threshold,
            presence_prob=pres_prob,
            index=len(proposals) + 1,
        )
        if prop is not None:
            proposals.append(prop)
    return proposals


# ---------------------------------------------------------------------------
# Optional Post-SAM Mask Verification via Gemini Decision
# ---------------------------------------------------------------------------

def verify_region_masks(
    overlay_image_path: str | Path,
    regions: Sequence[Mapping[str, Any]],
    *,
    api_key: str = "",
) -> dict[str, float]:
    """Use Gemini Decision on a rendered `[id: label]` mask overlay to score each SAM 3.1 mask's accuracy."""
    overlay = Path(overlay_image_path)
    key = decisions.key_or_none(api_key)
    if key is None or not overlay.is_file() or not regions:
        return {}

    questions: dict[str, dict[str, Any]] = {}
    id_by_q: dict[str, str] = {}
    for idx, reg in enumerate(list(regions)[:24]):
        rid = str(reg.get("id") or f"region_{idx + 1}")
        label = str(reg.get("label") or rid)
        qk = f"m_{idx}"
        questions[qk] = decisions.yes_no(
            f"In the segmented overlay, does the highlighted mask labeled '{rid}: {label}' accurately cover the '{label}' without major background spillover?",
            yes=f"The highlighted silhouette for '{rid}: {label}' cleanly matches the '{label}'.",
            no=f"The highlighted mask misses the '{label}', covers the wrong object, or spills heavily into the background.",
        )
        id_by_q[qk] = rid

    try:
        with ExitStack() as stack:
            blocks = decisions.prepare_input_blocks(
                [
                    decisions.text(
                        "Inspect this dimmed still with colored SAM 3.1 segmentation overlays and `[id: label]` badges. "
                        "Evaluate whether each highlighted mask accurately covers its labeled object."
                    ),
                    decisions.media_spec(overlay, resolution="medium"),
                ],
                key=key,
                stack=stack,
                default_resolution="medium",
                question_count=len(questions),
            )
            answers = decisions.decide(questions, blocks, key=key, timeout=45)
        scores: dict[str, float] = {}
        for qk, rid in id_by_q.items():
            prob = decisions.yes_probability(answers.get(qk))
            if prob is not None:
                scores[rid] = round(prob, 4)
        return scores
    except Exception:
        return {}
