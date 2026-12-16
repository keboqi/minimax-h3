"""The optional effects pass over the current drawn shot plan."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import RLock
from urllib.parse import quote

from h3_app.soundstage.effect_cache import dir_file_names
from h3_app.soundstage.effect_enhancement import FULL_FRAME, base_stack, layer_all_region_ids, layer_focus_region_ids, layer_region_ids, revision
from h3_app.drama3.serving.planner import spoken_text
from . import depth as effect_depth, normal as effect_normal, regions as effect_regions
from h3_app.soundstage.visuals import stills_dir


DEFAULT_PERSON_LABELS = ("person", "woman", "man")


def region_center(region: dict) -> tuple[float, float] | None:
    box = region.get("box")
    if isinstance(box, list) and len(box) == 4:
        return (round((box[0] + box[2]) * 0.5, 4), round((box[1] + box[3]) * 0.5, 4))
    return None


def describe_shot_regions(
    regions,
    person_labels=None,
    *,
    project: str | None = None,
    include_person_flag: bool = False,
) -> list[dict]:
    person_set = set(person_labels or DEFAULT_PERSON_LABELS)
    out = []
    for region in regions or ():
        is_person = region.get("label") in person_set
        described = effect_regions.describe(region, is_person=is_person)
        if project is not None:
            described["url"] = region_url(project, region["mask"])
        if include_person_flag and is_person:
            described["is_person"] = True
        out.append(described)
    return out


def _stack_regions_valid(stack, region_ids):
    for layer in stack:
        if any(rid not in region_ids for rid in layer_all_region_ids(layer)):
            return False
        if layer.get("mode", FULL_FRAME) == FULL_FRAME:
            continue
        if not layer_region_ids(layer):
            return False
    return True


def _has_mask_file(folder, region, *, known_files=None):
    if not isinstance(region, dict) or not isinstance(region.get("mask"), str):
        return False
    if known_files is not None:
        return region["mask"] in known_files
    return (folder / effect_regions.MASK_FOLDER / region["mask"]).is_file()


_INVENTORY_LRU: OrderedDict[tuple, list[dict]] = OrderedDict()
_INVENTORY_LOCK = RLock()
_INVENTORY_LRU_MAX = 64


def _dir_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def inventory(audio, root, rows, subjects, data, *, speech=(), depth_model=None, normal_model=None,
              read_only=False, include_enrichment=True):
    saved = data.get("video_effect_stacks") or {}
    fixes = data.get("video_effect_regions") or {}
    subjects = {subject["key"]: subject for subject in subjects}
    folder = stills_dir(audio, root)
    drawn_rows = [row for row in rows if row.get("image_file")]
    if not drawn_rows:
        return []

    cache_key = None
    if read_only:
        row_sig = tuple((r.get("shot_id"), r.get("image_file"), r.get("prompt"), r.get("beat")) for r in drawn_rows)
        meta_sig = hashlib.sha1(
            json.dumps(
                {"saved": saved, "fixes": fixes, "speech": list(speech) if speech else []},
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:16]
        cache_key = (
            str(folder),
            str(depth_model or ""),
            str(normal_model or ""),
            bool(include_enrichment),
            _dir_sig(folder / effect_regions.MASK_FOLDER),
            _dir_sig(folder / effect_depth.DEPTH_FOLDER),
            _dir_sig(folder / effect_normal.NORMAL_FOLDER),
            row_sig,
            meta_sig,
        )
        with _INVENTORY_LOCK:
            hit = _INVENTORY_LRU.get(cache_key)
            if hit is not None:
                _INVENTORY_LRU.move_to_end(cache_key)
                return [dict(item) for item in hit]

    mask_names = dir_file_names(folder / effect_regions.MASK_FOLDER)
    depth_names = dir_file_names(folder / effect_depth.DEPTH_FOLDER)
    normal_names = dir_file_names(folder / effect_normal.NORMAL_FOLDER) if effect_normal.is_enabled(normal_model) else frozenset()

    def _load_row_artifacts(row):
        image = row["image_file"]
        labels, person_labels = effect_regions.concepts_with_people(row, subjects)
        regions = effect_regions.read_regions(folder, image, labels, dir_names=mask_names)
        grounding_report = (
            effect_regions.read_grounding_report(folder, image, dir_names=mask_names)
            if include_enrichment
            else None
        )
        repaired = fixes.get(row["shot_id"]) or {}
        if regions is not None and repaired.get("image") == image:
            replacements = repaired.get("regions") or {}
            seen_ids = set()
            merged = []
            for region in regions:
                rid = region["id"]
                seen_ids.add(rid)
                replacement = replacements.get(rid)
                merged.append(replacement if _has_mask_file(folder, replacement, known_files=mask_names) else region)
            for rid, added in replacements.items():
                if rid not in seen_ids and _has_mask_file(folder, added, known_files=mask_names):
                    merged.append(added)
            regions = merged
        depth_entry = effect_depth.read_depth(folder, image, depth_model, dir_names=depth_names)
        normal_entry = effect_normal.read_normal(folder, image, normal_model, dir_names=normal_names)
        return labels, person_labels, regions, depth_entry, normal_entry, grounding_report

    if len(drawn_rows) > 4:
        with ThreadPoolExecutor(max_workers=min(12, len(drawn_rows))) as pool:
            loaded = list(pool.map(_load_row_artifacts, drawn_rows))
    else:
        loaded = [_load_row_artifacts(row) for row in drawn_rows]

    if include_enrichment:
        enriched_regions = effect_depth.enrich_regions_depth_batch(
            folder,
            [(depth_entry, regions) for _, _, regions, depth_entry, _, _ in loaded],
            depth_names=depth_names,
            mask_names=mask_names,
            write_cache=not read_only,
        )
    else:
        enriched_regions = [regions for _, _, regions, _, _, _ in loaded]

    items = []
    for row, (labels, person_labels, _, depth_entry, normal_entry, grounding_report), regions in zip(drawn_rows, loaded, enriched_regions):
        shot_id = row["shot_id"]
        image = row["image_file"]
        entry = saved.get(shot_id) or {}
        if entry.get("image") != image:
            entry = {}
        region_ids = {region["id"] for region in regions or ()}
        stack = entry.get("effects")
        if stack is not None and not _stack_regions_valid(stack, region_ids):
            stack = None
        item = {
            "shot_id": shot_id, "index": row["index"], "image": image,
            "start": row["start"], "end": row["end"], "beat": row["beat"],
            "prompt": row.get("prompt", ""), "transition": row.get("transition", "Cut"),
            "subjects_info": [
                {"key": key, "kind": subjects[key]["kind"], "description": subjects[key]["anchor"]}
                for key in row.get("subjects", ()) if key in subjects
            ],
            "speech": [{"speaker": cue.get("speaker", ""), "text": spoken_text(cue["text"]),
                        "start_s": round(max(0.0, cue["start"] - row["start"]), 2),
                        "end_s": round(min(row["end"] - row["start"], cue["end"] - row["start"]), 2)}
                       for cue in speech if cue["start"] < row["end"] and row["start"] < cue["end"]],
            "labels": labels, "person_labels": person_labels, "regions": regions, "default": base_stack(row["effects"]),
            "applied": stack, "manual": bool(entry.get("manual") and stack is not None),
        }
        if depth_entry is not None:
            item["depth_file"] = depth_entry["png"]
            item["depth_meta"] = depth_entry["meta"]
        if normal_entry is not None:
            item["normal_file"] = normal_entry["png"]
            item["normal_meta"] = normal_entry["meta"]
        if grounding_report is not None:
            item["grounding_report"] = grounding_report
        items.append(item)
    if cache_key is not None:
        with _INVENTORY_LOCK:
            _INVENTORY_LRU[cache_key] = [dict(it) for it in items]
            _INVENTORY_LRU.move_to_end(cache_key)
            while len(_INVENTORY_LRU) > _INVENTORY_LRU_MAX:
                _INVENTORY_LRU.popitem(last=False)
    return items


def _shot_context(item, sounds):
    """Use the same measured geometry and current edit in batch and single-shot planning."""
    shot_sounds = []
    for sound in sounds:
        s_start = sound.get("start")
        if s_start is None:
            continue
        s_end = sound.get("end") if sound.get("end") is not None else s_start
        is_loop = bool(sound.get("loop"))
        overlaps = (s_start < item["end"] and s_end > item["start"]) if is_loop else (item["start"] <= s_start < item["end"])
        if not overlaps:
            continue
        cue_entry = {
            "name": sound["name"],
            "loop": is_loop,
            "onset_s": round(max(0.0, float(s_start) - item["start"]), 2),
        }
        if sound.get("description"):
            cue_entry["description"] = sound["description"]
        shot_sounds.append(cue_entry)

    shot = {
        "shot_id": item["shot_id"],
        "shot_number": item["index"] + 1,
        "duration_s": round(max(0.05, item["end"] - item["start"]), 2),
        "transition": str(item.get("transition") or "Cut").lower(),
        "beat": item["beat"],
        "sounds": shot_sounds,
        "effects": item["applied"] if item["applied"] is not None else item["default"],
        "normal_map": bool(item.get("normal_file")),
        "segmented": item["regions"] is not None,
        "regions": describe_shot_regions(item["regions"], item.get("person_labels")),
    }
    if item.get("depth_meta"):
        meta = item["depth_meta"]
        depth_summary = {
            "subject_m": meta.get("subject_z"),
            "range_m": [meta.get("z_p10"), meta.get("z_p90")],
            "sky_fraction": meta.get("sky_fraction"),
            "auto_strength": meta.get("auto_strength"),
        }
        if meta.get("warm_anchor"):
            depth_summary["warm_anchor"] = meta["warm_anchor"]
        if meta.get("sky_dir"):
            depth_summary["sky_dir"] = meta["sky_dir"]
        shot["depth_summary"] = depth_summary
    return shot


def prompt_input(items, sounds, include_manual=False, *, include_shot_prompt=False):
    shots = []
    for item in items:
        if item["manual"] and not include_manual:
            continue
        shot = _shot_context(item, sounds)
        if include_shot_prompt:
            shot["shot_prompt"] = item.get("prompt", "")
        shots.append(shot)
    return shots, revision([items, sounds, include_manual])


def batch_media_inputs(folder, items, batch_shots, scratch_dir):
    """Build `<Shot Image: shot_id>` and `<Segmented Regions Overlay: shot_id>` pairs for batch VLM enhancement."""
    folder = Path(folder)
    scratch = Path(scratch_dir)
    by_id = {item["shot_id"]: item for item in items}
    media = []
    for shot in batch_shots:
        shot_id = shot["shot_id"]
        item = by_id.get(shot_id)
        if not item:
            continue
        still_path = folder / item["image"]
        if still_path.is_file():
            media.append((f"<Shot Image: {shot_id}>", still_path))
        if item.get("regions"):
            seg_vis = effect_regions.render_regions_preview(
                still_path,
                folder / effect_regions.MASK_FOLDER,
                item["regions"],
                scratch / f"{shot_id}_regions.png",
            )
            if seg_vis is not None:
                media.append((
                    f"<Segmented Regions Overlay: {shot_id}> (colored masks and [region_id: label] badges)",
                    seg_vis,
                ))
    return media


def _neighbor_summary(item):
    return {
        "shot_id": item["shot_id"],
        "beat": item["beat"],
        "transition": str(item.get("transition") or "Cut").lower(),
        "effects": item["applied"] if item["applied"] is not None else item["default"],
    }


def shot_prompt_input(
    items,
    sounds,
    shot_id,
    *,
    style_preset="",
    art_style="",
    orientation="landscape",
    draft_effects=None,
    user_direction="",
):
    pos = next((idx for idx, entry in enumerate(items) if entry["shot_id"] == shot_id), None)
    if pos is None:
        return None, None
    item = items[pos]
    shot = _shot_context(item, sounds)
    shot.update({
        "orientation": orientation,
        **({"style_preset": style_preset} if style_preset else {}),
        **({"art_style": art_style} if art_style else {}),
        "image_prompt": item.get("prompt", ""),
        **({"subjects": item["subjects_info"]} if item.get("subjects_info") else {}),
        "speech": item["speech"],
    })
    if draft_effects is not None:
        shot["effects"] = draft_effects

    neighbors = {}
    if pos > 0:
        neighbors["previous_shot"] = _neighbor_summary(items[pos - 1])
    if pos + 1 < len(items):
        neighbors["next_shot"] = _neighbor_summary(items[pos + 1])
    if neighbors:
        shot["neighbors"] = neighbors

    direction = " ".join(str(user_direction or "").split())[:400]
    return shot, revision([shot, direction])


def shot_media_inputs(folder, item, scratch_dir):
    folder = Path(folder)
    scratch = Path(scratch_dir)
    media = []
    still_path = folder / item["image"]
    if still_path.is_file():
        media.append(("<Shot Image>", still_path))
    if item.get("depth_file"):
        depth_vis = effect_depth.render_depth_preview(
            folder,
            {"png": item["depth_file"], "meta": item.get("depth_meta") or {}},
            scratch / "depth_map.png",
        )
        if depth_vis is not None:
            media.append((
                "<Depth Map> (bright warm yellow/orange = near foreground, crimson/purple = midground, dark indigo = far background/sky)",
                depth_vis,
            ))
    if item.get("regions"):
        seg_vis = effect_regions.render_regions_preview(
            still_path,
            folder / effect_regions.MASK_FOLDER,
            item["regions"],
            scratch / "segmented_regions.png",
        )
        if seg_vis is not None:
            media.append((
                "<Segmented Regions Overlay> (colored masks and [region_id: label] badges for existing segments)",
                seg_vis,
            ))
    return media


def region_url(project, mask):
    return f"/soundstage/api/video/effect-mask?name={quote(project)}&file={quote(mask)}"


def layer_payload(project, item, stack):
    by_id = {region["id"]: region for region in item["regions"] or ()}
    masks = {rid: region["mask"] for rid, region in by_id.items()}
    depths = {rid: region["depth_m"] for rid, region in by_id.items() if region.get("depth_m") is not None}
    person_set = set(item.get("person_labels") or DEFAULT_PERSON_LABELS)
    payload = []
    for layer in stack:
        ids = layer_region_ids(layer)
        focus_ids = layer_focus_region_ids(layer)
        depth_vals = [depths[rid] for rid in ids if rid in depths]
        boxes = [by_id[rid]["box"] for rid in ids if rid in by_id and isinstance(by_id[rid].get("box"), list) and len(by_id[rid]["box"]) == 4]
        extra = {}
        if depth_vals:
            extra["region_depth_m"] = min(depth_vals)
        if ids:
            roles = [
                "character"
                if region.get("label") in person_set
                else (region.get("role") or effect_regions.classify_region_role(region.get("label")))
                for rid in ids
                if (region := by_id.get(rid)) is not None
            ]
            unique_roles = list(dict.fromkeys(roles))
            if unique_roles:
                extra["region_role"] = unique_roles[0] if len(unique_roles) == 1 else "mixed"
        if focus_ids:
            focus_depths = []
            focus_centers = []
            for rid in focus_ids:
                if rid not in depths:
                    continue
                focus_depths.append(depths[rid])
                center = region_center(by_id[rid]) if rid in by_id else None
                focus_centers.append([center[0], center[1]] if center is not None else None)
            if focus_depths:
                extra["focus_depths_m"] = focus_depths
                if any(c is not None for c in focus_centers):
                    extra["focus_centers"] = focus_centers
        raw_light_regions = layer.get("light_regions")
        if isinstance(raw_light_regions, list) and len(raw_light_regions) >= 2:
            track_pts = []
            for rid in raw_light_regions:
                if rid not in by_id:
                    continue
                center = region_center(by_id[rid])
                if center is None:
                    continue
                if rid in depths:
                    track_pts.append([center[0], center[1], round(float(depths[rid]), 3)])
                else:
                    track_pts.append([center[0], center[1]])
            if len(track_pts) >= 2:
                extra["light_track_points"] = track_pts
        if boxes:
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[2] for b in boxes)
            y1 = max(b[3] for b in boxes)
            extra["region_box"] = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
            extra["region_center"] = [round((x0 + x1) * 0.5, 4), round((y0 + y1) * 0.5, 4)]
        if len(ids) > 1:
            payload.append({
                **layer,
                "mask_files": [masks[rid] for rid in ids],
                "mask_urls": [region_url(project, masks[rid]) for rid in ids],
                **extra,
            })
        elif len(ids) == 1:
            payload.append({
                **layer,
                "mask_file": masks[ids[0]],
                "mask_url": region_url(project, masks[ids[0]]),
                **extra,
            })
        elif extra:
            payload.append({**layer, **extra})
        else:
            payload.append(layer)
    return payload


def public_pass(project, items, sounds, data):
    proposal = data.get("video_effect_proposal")
    if proposal:
        _, token = prompt_input(items, sounds, proposal["include_manual"])
        if proposal["revision"] != token:
            proposal = None
        else:
            by_id = {item["shot_id"]: item for item in items}
            proposal = {**proposal, "decisions": [
                {**decision, "layers": layer_payload(project, by_id[decision["shot_id"]], decision["effects"])}
                if decision["action"] == "replace" else decision for decision in proposal["decisions"]
            ]}
    shot_proposals = data.get("video_effect_shot_proposals") or {}

    def format_shot_proposal(item):
        sp = shot_proposals.get(item["shot_id"])
        if not isinstance(sp, dict) or sp.get("image") != item["image"]:
            return None
        action = sp.get("action")
        if action not in ("replace", "keep"):
            return None
        base = {
            "id": sp.get("id", ""),
            "action": action,
            "summary": sp.get("summary", ""),
            "added_regions": sp.get("added_regions") or [],
            "warnings": sp.get("warnings") or [],
        }
        if action == "keep":
            return base
        effects_list = sp.get("effects")
        region_ids = {region["id"] for region in item["regions"] or ()}
        if not isinstance(effects_list, list) or not _stack_regions_valid(effects_list, region_ids):
            return None
        return {
            **base,
            "effects": effects_list,
            "layers": layer_payload(project, item, effects_list),
        }

    return {
        "shots": [{"shot_id": item["shot_id"], "index": item["index"], "image": item["image"],
                   "segmented": item["regions"] is not None, "effects": item["applied"],
                   "manual": item["manual"], "default": item["default"],
                   "proposal": format_shot_proposal(item),
                   **({"grounding_report": item["grounding_report"]} if item.get("grounding_report") else {}),
                   "regions": describe_shot_regions(item["regions"], item.get("person_labels"), project=project)} for item in items],
        "proposal": proposal,
    }
