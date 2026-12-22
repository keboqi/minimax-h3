#!/usr/bin/env python3
"""Query, verify, batch-export, and attach Soundstage Stock Video Library clips.

Usage (from repository root):
  python .agents/skills/soundstage-workshop/scripts/stock_videos.py status
  python .agents/skills/soundstage-workshop/scripts/stock_videos.py verify
  python .agents/skills/soundstage-workshop/scripts/stock_videos.py search --style "Anime" --slot full --brightness dark --ready-only
  python .agents/skills/soundstage-workshop/scripts/stock_videos.py export-batch --pack 01_cinematic_atmospheres --missing-only --out batch.jsonl
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

SKILL_ROOT = Path(__file__).resolve().parent.parent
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


def attach_stock_video(
    shot: dict[str, Any],
    clip_filename: str,
    stills_dir: Path,
    *,
    description: str | None = None,
    preset: str = "full",
    start: float = 0.0,
    end: float | None = None,
    trim_start: float = 0.0,
    match_style: bool = True,
    stock_dir: Path = STOCK_DIR,
) -> dict[str, Any]:
    """Copy a ready stock .mp4 into <stills_dir>/videos/ and bind it on a Soundstage shot.

    Always preserves or requires a bespoke ``description`` (video generation prompt) and defaults
    ``match_style=True`` so the user can regenerate a custom MiniMax H3 clip in one click if the
    stock clip is not a fit in practice.
    """
    existing_video = shot.get("video") if isinstance(shot.get("video"), dict) else {}
    prompt_text = str(description if description is not None else existing_video.get("description") or "").strip()
    if not prompt_text:
        raise ValueError(
            "attach_stock_video requires a non-empty bespoke video `description` prompt "
            "(either passed via description=... or already present on shot['video']['description']) "
            "so the shot can always be regenerated with MiniMax H3 if the stock clip does not fit."
        )
    src = clip_file_path(clip_filename, stock_dir)
    if not src.is_file():
        raise FileNotFoundError(
            f"Stock video clip is not on disk yet: {src}. "
            "Generate it from prompts/ or pick a clip with ready=True."
        )
    videos_dir = Path(stills_dir) / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, videos_dir / src.name)
    shot["video"] = {
        "enabled": True,
        "state": "ready",
        "description": prompt_text,
        "source": "upload",
        "origin": "project",
        "media_file": src.name,
        "match_style": bool(match_style),
        "rect": {"preset": preset},
        "window": {
            "start": float(start),
            "end": float(end) if end is not None else None,
            "trim_start": float(trim_start),
            "muted": True,
        },
    }
    return shot


def _cmd_status(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    packs: dict[str, dict[str, int]] = {}
    total_clips = ready_clips = total_sec = ready_sec = 0
    for clip in catalog.get("clips", []):
        pack = str(clip.get("pack") or "unknown")
        dur = int(clip.get("recommended_duration_s") or 0)
        ready = is_clip_ready(clip)
        bucket = packs.setdefault(pack, {"total": 0, "ready": 0, "total_s": 0, "ready_s": 0})
        bucket["total"] += 1
        bucket["total_s"] += dur
        total_clips += 1
        total_sec += dur
        if ready:
            bucket["ready"] += 1
            bucket["ready_s"] += dur
            ready_clips += 1
            ready_sec += dur

    if args.json:
        print(json.dumps({
            "stock_dir": str(STOCK_DIR),
            "total_clips": total_clips,
            "ready_clips": ready_clips,
            "total_duration_s": total_sec,
            "ready_duration_s": ready_sec,
            "measured_total_duration_s": catalog.get("measured_total_duration_s"),
            "packs": packs,
        }, indent=2))
        return 0

    measured = catalog.get("measured_total_duration_s")
    extra = f" | measured {measured:.1f}s" if isinstance(measured, (int, float)) else ""
    print(f"Soundstage Stock Video Library: {ready_clips}/{total_clips} clips ready ({ready_sec}/{total_sec}s{extra})")
    print(f"Folder: {STOCK_DIR}\n")
    print(f"{'Pack':<30} {'Ready':>9} {'Seconds':>11}")
    print("-" * 54)
    for pack, b in sorted(packs.items()):
        print(f"{pack:<30} {b['ready']:>4}/{b['total']:<4} {b['ready_s']:>4}/{b['total_s']:<4}s")
    return 0


def _cmd_verify(_args: argparse.Namespace) -> int:
    catalog = load_catalog()
    clips = catalog.get("clips", [])
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()

    # Optional Soundstage schema cross-check when run with PYTHONPATH=.
    valid_styles: set[str] | None = None
    valid_slots: set[str] | None = None
    valid_templates: set[str] | None = None
    try:
        from h3_app.soundstage.visual_styles import STYLE_PRESETS
        from h3_app.soundstage.hyperframes import VIDEO_LAYOUT_PRESETS, HYPERFRAME_TEMPLATES
        valid_styles = set(STYLE_PRESETS)
        valid_slots = set(VIDEO_LAYOUT_PRESETS)
        valid_templates = set(HYPERFRAME_TEMPLATES)
    except Exception:
        pass

    ready_count = 0
    for c in clips:
        cid = str(c.get("id") or "")
        fn = str(c.get("filename") or "")
        if not cid or cid in seen_ids:
            errors.append(f"Duplicate or missing clip id: {cid!r}")
        seen_ids.add(cid)
        if not fn or fn in seen_files:
            errors.append(f"Duplicate or missing filename: {fn!r}")
        seen_files.add(fn)
        if not str(c.get("reuse_criteria") or "").strip():
            errors.append(f"{cid}: missing reuse_criteria")
        if not str(c.get("avoid_when") or "").strip():
            errors.append(f"{cid}: missing avoid_when")
        if valid_styles is not None:
            bad = [s for s in c.get("styles", []) if s not in valid_styles]
            if bad:
                errors.append(f"{cid}: unknown styles {bad}")
        if valid_slots is not None:
            bad = [s for s in c.get("best_slots", []) if s not in valid_slots]
            if bad:
                errors.append(f"{cid}: unknown slots {bad}")
        if valid_templates is not None:
            bad = [t for t in c.get("best_templates", []) if t not in valid_templates]
            if bad:
                errors.append(f"{cid}: unknown templates {bad}")
        p = clip_file_path(fn, STOCK_DIR, pack=str(c.get("pack") or "") or None, rel_path=str(c.get("rel_path") or "") or None)
        if p.is_file():
            if p.stat().st_size == 0:
                errors.append(f"{cid}: empty file {p}")
            else:
                ready_count += 1

    if valid_styles is not None:
        covered = {s for c in clips for s in c.get("styles", [])}
        uncovered = sorted(valid_styles - covered)
        if uncovered:
            errors.append(f"Soundstage STYLE_PRESETS with zero stock coverage: {uncovered}")

    if errors:
        print(f"FAILED ({len(errors)} issues):")
        for e in errors[:25]:
            print(f"  - {e}")
        return 1
    schema_note = f" | all {len(valid_styles)} STYLE_PRESETS covered" if valid_styles else ""
    print(f"OK: {len(clips)} catalog entries verified | {ready_count}/{len(clips)} non-empty .mp4 clips on disk{schema_note}.")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    results = match_stock_clips(
        style=args.style,
        slot=args.slot,
        template=args.template,
        brightness=args.brightness,
        pack=args.pack,
        topics=args.topic,
        moods=args.mood,
        query=args.query,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        exclude=args.exclude,
        include_neutral=args.include_neutral,
        ready_only=args.ready_only,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    if not results:
        print("No matching stock clips found.")
        return 0
    for c in results:
        tag = "READY" if c["ready"] else "MISSING"
        slots = ",".join(c.get("best_slots", []))
        dur = c.get("actual_duration_s") or c.get("recommended_duration_s")
        print(f"[{tag}] {c['filename']} ({dur}s | {c['brightness']} | slots: {slots})")
        print(f"  {c['title']} — {c['description']}")
        if c.get("reuse_criteria"):
            print(f"  Use when: {c['reuse_criteria']}")
    return 0


def _parse_prompt_blocks(pack_id: str) -> dict[str, str]:
    """Extract {filename: raw_h3_prompt} from assets/stock-videos/prompts/<pack_id>.md."""
    md_path = PROMPTS_DIR / f"{pack_id}.md"
    if not md_path.is_file():
        return {}
    text = md_path.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    current_file: str | None = None
    in_block = False
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("### ") and "`" in line:
            parts = line.split("`")
            if len(parts) >= 2 and parts[1].endswith(".mp4"):
                current_file = parts[1].strip()
        elif line.strip() == "```text" and current_file:
            in_block = True
            buf = []
        elif line.strip() == "```" and in_block and current_file:
            in_block = False
            out[current_file] = "\n".join(buf).strip()
            current_file = None
        elif in_block:
            buf.append(line)
    return out


def _cmd_export_batch(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    clips = catalog.get("clips", [])
    if args.pack:
        clips = [c for c in clips if c.get("pack") == args.pack]
    if args.missing_only:
        clips = [c for c in clips if not is_clip_ready(c)]

    prompt_cache: dict[str, dict[str, str]] = {}
    rows: list[dict[str, Any]] = []
    for c in clips:
        pack_id = str(c["pack"])
        if pack_id not in prompt_cache:
            prompt_cache[pack_id] = _parse_prompt_blocks(pack_id)
        rows.append({
            "id": c["id"],
            "filename": c["filename"],
            "pack": pack_id,
            "duration_s": c["recommended_duration_s"],
            "aspect_ratio": "16:9",
            "mode": "T2VA",
            "prompt": prompt_cache[pack_id].get(c["filename"], ""),
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    total_s = sum(int(r["duration_s"]) for r in rows)
    print(f"Exported {len(rows)} prompts ({total_s}s) to {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Soundstage Stock Video Library helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Show ready vs planned stock clips and total seconds")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_verify = sub.add_parser("verify", help="Validate catalog schema, Soundstage preset coverage, and on-disk clips")
    p_verify.set_defaults(func=_cmd_verify)

    p_search = sub.add_parser("search", help="Search stock clips by style, slot, topic, mood, or duration")
    p_search.add_argument("--style", help="Soundstage video_style preset (e.g. 'Anime', 'Realistic photo')")
    p_search.add_argument("--slot", choices=["full", "split", "pip", "inset"])
    p_search.add_argument("--template", help="HyperFrame template id")
    p_search.add_argument("--brightness", choices=["dark", "medium_dark", "medium_light", "light"])
    p_search.add_argument("--pack", help="Filter by pack id")
    p_search.add_argument("--topic", action="append", help="Repeatable topic tag")
    p_search.add_argument("--mood", action="append", help="Repeatable mood tag")
    p_search.add_argument("--query", help="Free-text keyword search")
    p_search.add_argument("--min-duration", type=int)
    p_search.add_argument("--max-duration", type=int)
    p_search.add_argument("--exclude", action="append", help="Repeatable clip id or filename to exclude")
    p_search.add_argument("--include-neutral", action="store_true", help="Also allow neutral Pack 10 plates as style fallback")
    p_search.add_argument("--ready-only", action="store_true", help="Only return clips whose .mp4 exists on disk")
    p_search.add_argument("--limit", type=int, default=12)
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_search)

    p_export = sub.add_parser("export-batch", help="Export MiniMax H3 T2VA batch JSONL")
    p_export.add_argument("--pack", help="Optional pack id to export")
    p_export.add_argument("--missing-only", action="store_true", help="Only export clips not yet on disk")
    p_export.add_argument("--out", required=True, help="Output .jsonl path")
    p_export.set_defaults(func=_cmd_export_batch)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
