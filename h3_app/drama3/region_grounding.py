"""Vision LLM region grounding for SAM 3.1 + optional Gemini Decision mask verification.

``ground_regions_vlm`` asks a Vision LLM to detect visible scene elements in a
finished Sound Stage still and returns normalized proposals for hybrid text +
point SAM 3.1 segmentation::

    {
        "id": "vlm_1",
        "label": "desk lantern",
        "prompt": "brass desk lamp",
        "role": "light_source",
        "box": [x0, y0, x1, y1],          # optional normalized 0..1 [x0, y0, x1, y1]
        "include": [[x, y], ...],          # normalized 0..1 interior points
        "exclude": [[x, y], ...],          # optional normalized 0..1 exterior points
        "merge": False,
        "source": "vlm",
    }
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from math import isfinite
from pathlib import Path
from typing import Any, Mapping, Sequence

from h3_app.drama3.effect_regions import MAX_REGIONS, classify_region_role
from h3_app.drama3.visual_plan import _reply_json
from h3_app.errors import H3Error
from h3_app.llm import decisions
from h3_app.prompt_writers.common import read_system_prompt, write_prompt

VALID_ROLES = frozenset({"character", "light_source", "opening", "shelter", "surface", "display", "object"})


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
            "source": "vlm",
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
    """Use a Vision LLM to detect & localize visible scene elements for SAM 3.1."""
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
