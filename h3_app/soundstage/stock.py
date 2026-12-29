"""Catalog lookup shared by Workshop CLI and the shot editor."""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Iterable

SKILL_ROOT = Path(__file__).resolve().parents[2] / ".agents" / "skills" / "soundstage-workshop"
STOCK_DIR = SKILL_ROOT / "assets" / "stock-videos"
CATALOG_PATH = STOCK_DIR / "catalog.json"
PROMPTS_DIR = STOCK_DIR / "prompts"
NEUTRAL_PACK_ID = "10_utility_transitions"


@functools.lru_cache(maxsize=4)
def _load_catalog_cached(catalog_path_str: str) -> dict[str, Any]:
    return json.loads(Path(catalog_path_str).read_text(encoding="utf-8"))


def load_catalog(catalog_path: Path = CATALOG_PATH) -> dict[str, Any]:
    return _load_catalog_cached(str(catalog_path.resolve()))


def clip_file_path(
    filename: str,
    stock_dir: Path = STOCK_DIR,
    *,
    pack: str | None = None,
    rel_path: str | None = None,
) -> Path:
    if rel_path:
        p = stock_dir / rel_path
        if p.is_file():
            return p
    if pack:
        p = stock_dir / pack / filename
        if p.is_file():
            return p
    flat = stock_dir / filename
    if flat.is_file():
        return flat
    if stock_dir.is_dir():
        for sub in sorted(stock_dir.iterdir()):
            if sub.is_dir() and sub.name != "prompts":
                cand = sub / filename
                if cand.is_file():
                    return cand
    return (stock_dir / pack / filename) if pack else flat


def is_clip_ready(clip: dict[str, Any], stock_dir: Path = STOCK_DIR) -> bool:
    return clip_file_path(
        str(clip.get("filename") or ""),
        stock_dir,
        pack=str(clip.get("pack") or "") or None,
        rel_path=str(clip.get("rel_path") or "") or None,
    ).is_file()


def match_stock_clips(
    *,
    style: str | None = None,
    slot: str | None = None,
    template: str | None = None,
    brightness: str | None = None,
    pack: str | None = None,
    topics: list[str] | None = None,
    moods: list[str] | None = None,
    query: str | None = None,
    min_duration: int | None = None,
    max_duration: int | None = None,
    exclude: Iterable[str] | None = None,
    include_neutral: bool = False,
    ready_only: bool = False,
    limit: int = 12,
    stock_dir: Path = STOCK_DIR,
) -> list[dict[str, Any]]:
    """Return ranked stock video clips matching the requested Soundstage criteria."""
    catalog = load_catalog(stock_dir / "catalog.json")
    want_topics = {t.strip().lower() for t in (topics or []) if t.strip()}
    want_moods = {m.strip().lower() for m in (moods or []) if m.strip()}
    excluded = {str(x).strip().casefold() for x in (exclude or []) if str(x).strip()}
    q_terms = [w for w in (query or "").lower().replace("_", " ").split() if w]
    style_cf = style.strip().casefold() if style else None
    slot_cf = slot.strip().casefold() if slot else None
    tpl_cf = template.strip().casefold() if template else None
    bright_cf = brightness.strip().casefold() if brightness else None
    pack_cf = pack.strip().casefold() if pack else None

    scored: list[tuple[float, dict[str, Any]]] = []
    for clip in catalog.get("clips", []):
        cid = str(clip.get("id") or "")
        fn = str(clip.get("filename") or "")
        if excluded and (cid.casefold() in excluded or fn.casefold() in excluded):
            continue
        ready = is_clip_ready(clip, stock_dir)
        if ready_only and not ready:
            continue
        dur = int(clip.get("recommended_duration_s") or 0)
        if min_duration is not None and dur < min_duration:
            continue
        if max_duration is not None and dur > max_duration:
            continue
        clip_pack = str(clip.get("pack") or "")
        if pack_cf and clip_pack.casefold() != pack_cf:
            continue
        if slot_cf and slot_cf not in [s.casefold() for s in clip.get("best_slots", [])]:
            continue
        if tpl_cf and tpl_cf not in [t.casefold() for t in clip.get("best_templates", [])]:
            continue
        if bright_cf and str(clip.get("brightness") or "").casefold() != bright_cf:
            continue

        score = 0.0
        clip_styles = [s.casefold() for s in clip.get("styles", [])]
        if style_cf:
            if style_cf in clip_styles:
                score += 5.0
            elif include_neutral and clip_pack == NEUTRAL_PACK_ID:
                score += 1.5
            else:
                continue

        clip_topics = {t.casefold() for t in clip.get("topics", [])}
        clip_moods = {m.casefold() for m in clip.get("moods", [])}
        if want_topics:
            score += len(want_topics & clip_topics) * 3.0
        if want_moods:
            score += len(want_moods & clip_moods) * 2.0

        if q_terms:
            haystack = " ".join([
                cid,
                str(clip.get("title") or ""),
                str(clip.get("description") or ""),
                str(clip.get("reuse_criteria") or ""),
                " ".join(clip.get("topics", [])),
                " ".join(clip.get("moods", [])),
            ]).lower().replace("_", " ")
            hits = sum(1 for w in q_terms if w in haystack)
            if hits == 0 and not want_topics and not want_moods:
                continue
            score += hits * 1.5

        if ready:
            score += 0.5
        scored.append((score, {
            **clip,
            "ready": ready,
            "path": str(clip_file_path(
                fn,
                stock_dir,
                pack=clip_pack or None,
                rel_path=str(clip.get("rel_path") or "") or None,
            )),
        }))

    scored.sort(key=lambda item: (-item[0], item[1]["pack"], item[1]["id"]))
    return [item[1] for item in scored[: max(1, limit)]]
