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
import logging
from math import isfinite
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

from h3_app.soundstage.effect_enhancement import VALID_ROLES
from h3_app.soundstage.effect_regions import MAX_REGIONS, classify_region_role
from h3_app.soundstage.visual_plan import _reply_json
from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.llm import decisions
from h3_app.prompt_writers.common import read_system_prompt, write_prompt

_LOG = logging.getLogger(__name__)
_RATE_LIMIT_RE = re.compile(r"\b429\b|rate[\s_-]*limit|resource[\s_-]*exhausted|too many requests|quota", re.IGNORECASE)
_RETRY_AFTER_RE = re.compile(r"(?:retry(?:\s+after|\s+in)?|wait)\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_RATE_LIMIT_BACKOFF_SECONDS = (8.0, 16.0, 30.0, 45.0)
_MAX_RATE_LIMIT_WAIT_SECONDS = 65.0


def _clamp01(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 4)


def _norm_text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _scale_xy(x: float, y: float, image_size: tuple[int, int] | None = None, *, pixel_mode: bool = False) -> tuple[float, float]:
    if x <= 1.0 and y <= 1.0 and not pixel_mode:
        return x, y
    if (pixel_mode or x > 1000.0 or y > 1000.0) and image_size and image_size[0] > 0 and image_size[1] > 0:
        return x / float(image_size[0]), y / float(image_size[1])
    return x / 1000.0, y / 1000.0


def _entry_is_pixel_coords(entry: Mapping[str, Any]) -> bool:
    for key in ("box", "bbox_2d", "box_2d"):
        raw = entry.get(key)
        if isinstance(raw, (list, tuple)):
            for v in raw:
                try:
                    if float(v) > 1000.0:
                        return True
                except (TypeError, ValueError):
                    pass
    for key in ("include", "points", "exclude"):
        raw = entry.get(key)
        if isinstance(raw, (list, tuple)):
            for pt in raw:
                if isinstance(pt, (list, tuple)):
                    for v in pt:
                        try:
                            if float(v) > 1000.0:
                                return True
                        except (TypeError, ValueError):
                            pass
    return False


def _parse_box(entry: Mapping[str, Any], *, image_size: tuple[int, int] | None = None, pixel_mode: bool = False) -> list[float] | None:
    """Parse `box`/`bbox_2d` ([x0, y0, x1, y1]) or Gemini `box_2d` ([ymin, xmin, ymax, xmax]) in 0..1, 0..1000, or pixels."""
    for key in ("box", "bbox_2d"):
        raw_box = entry.get(key)
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            try:
                vals = [float(v) for v in raw_box]
            except (TypeError, ValueError):
                vals = []
            if len(vals) == 4 and all(isfinite(v) for v in vals):
                if max(vals) <= 1.0 and not pixel_mode:
                    x0, y0, x1, y1 = vals
                elif (pixel_mode or max(vals) > 1000.0) and image_size and image_size[0] > 0 and image_size[1] > 0:
                    w, h = float(image_size[0]), float(image_size[1])
                    x0, y0, x1, y1 = vals[0] / w, vals[1] / h, vals[2] / w, vals[3] / h
                else:
                    x0, y0, x1, y1 = (v / 1000.0 for v in vals)
                x0, x1 = _clamp01(min(x0, x1)), _clamp01(max(x0, x1))
                y0, y1 = _clamp01(min(y0, y1)), _clamp01(max(y0, y1))
                if x1 - x0 >= 0.01 and y1 - y0 >= 0.01:
                    return [x0, y0, x1, y1]

    raw_2d = entry.get("box_2d")
    if isinstance(raw_2d, (list, tuple)) and len(raw_2d) == 4:
        try:
            vals = [float(v) for v in raw_2d]
        except (TypeError, ValueError):
            vals = []
        if len(vals) == 4 and all(isfinite(v) for v in vals):
            if max(vals) <= 1.0 and not pixel_mode:
                ymin, xmin, ymax, xmax = vals
            elif (pixel_mode or max(vals) > 1000.0) and image_size and image_size[0] > 0 and image_size[1] > 0:
                w, h = float(image_size[0]), float(image_size[1])
                ymin, xmin, ymax, xmax = vals[0] / h, vals[1] / w, vals[2] / h, vals[3] / w
            else:
                ymin, xmin, ymax, xmax = (v / 1000.0 for v in vals)
            x0, x1 = _clamp01(min(xmin, xmax)), _clamp01(max(xmin, xmax))
            y0, y1 = _clamp01(min(ymin, ymax)), _clamp01(max(ymin, ymax))
            if x1 - x0 >= 0.01 and y1 - y0 >= 0.01:
                return [x0, y0, x1, y1]
    return None


def _parse_points(
    raw: Any,
    *,
    max_points: int = 8,
    image_size: tuple[int, int] | None = None,
    pixel_mode: bool = False,
) -> list[list[float]]:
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
        x, y = _scale_xy(x, y, image_size, pixel_mode=pixel_mode)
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


def parse_vlm_grounding_reply(
    reply: str | Mapping[str, Any],
    *,
    max_regions: int = MAX_REGIONS,
    image_size: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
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

        pixel_mode = _entry_is_pixel_coords(entry)
        box = _parse_box(entry, image_size=image_size, pixel_mode=pixel_mode)
        include = _parse_points(entry.get("include") or entry.get("points"), max_points=8, image_size=image_size, pixel_mode=pixel_mode)
        exclude = _parse_points(entry.get("exclude"), max_points=8, image_size=image_size, pixel_mode=pixel_mode)
        if not include and box is not None:
            include = _points_from_box(box)
        if not prompt and not include:
            continue

        raw_role = str(entry.get("role") or "").strip().lower()
        role = raw_role if raw_role in VALID_ROLES else classify_region_role(prompt or label)
        merge = entry.get("merge") is True and role != "character"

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


def _rate_limit_wait_seconds(message: str, attempt: int) -> float | None:
    """Return wait duration in seconds if `message` indicates an HTTP 429 / rate limit, else None."""
    if not _RATE_LIMIT_RE.search(str(message or "")):
        return None
    fallback = _RATE_LIMIT_BACKOFF_SECONDS[min(attempt, len(_RATE_LIMIT_BACKOFF_SECONDS) - 1)]
    match = _RETRY_AFTER_RE.search(str(message or ""))
    if match:
        try:
            parsed = float(match.group(1))
            if isfinite(parsed) and parsed > 0:
                return min(_MAX_RATE_LIMIT_WAIT_SECONDS, max(2.0, parsed + 1.0))
        except ValueError:
            pass
    return fallback


def _sleep_cancellable(seconds: float, *, should_stop: Callable[[], bool] | None = None) -> None:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        check_cancelled()
        if should_stop is not None and should_stop():
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(1.0, remaining))


def ground_regions_vlm(
    image_path: str | Path,
    *,
    row: Mapping[str, Any] | None = None,
    subjects: Mapping[str, Mapping[str, Any]] | None = None,
    writer: tuple[Any, ...] | None = None,
    runtime=None,
    max_regions: int = MAX_REGIONS,
    max_rate_limit_retries: int = 4,
    on_status: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Use a Vision LLM to detect & localize visible scene elements for SAM 3.1 (auto-retrying 429s)."""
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

    effects = [e for e in (row.get("effects") or ()) if isinstance(e, str)]
    request_payload = {
        **({"planned_effects": effects} if effects else {}),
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

    retries = max(0, int(max_rate_limit_retries))
    reply = ""
    status = ""
    for attempt in range(retries + 1):
        check_cancelled()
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
            inline_still=True,
            context="",
            temperature=0.2,
            json_output=True,
        )
        if not status.startswith("Prompt enhancement failed"):
            break
        wait_s = _rate_limit_wait_seconds(status, attempt)
        if wait_s is None or attempt >= retries:
            _LOG.warning("VLM region grounding failed for %s: %s", img.name, status)
            raise H3Error(status)
        msg = f"Rate limited (429) — waiting {int(round(wait_s))}s before VLM retry {attempt + 1}/{retries}…"
        _LOG.warning("VLM region grounding rate-limited for %s (%s); waiting %.1fs (attempt %d/%d)",
                     img.name, status, wait_s, attempt + 1, retries)
        if on_status is not None:
            on_status(msg)
        _sleep_cancellable(wait_s)
    image_size = None
    try:
        from PIL import Image

        with Image.open(img) as im:
            image_size = im.size
    except Exception:
        image_size = None
    return parse_vlm_grounding_reply(reply, max_regions=max_regions, image_size=image_size)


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
                        "Check the visible silhouette for each badge independently. Allow real occlusion and gaps between panes. Reject swapped people, merged neighbors, wall spill and halos around lamps. Ignore badge pixels."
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
