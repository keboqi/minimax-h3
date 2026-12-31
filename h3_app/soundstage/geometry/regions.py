"""Create and reuse source-sized SAM 3.1 masks for finished Sound Stage stills."""

import base64
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from h3_app.soundstage.effect_regions import (
    MASK_FOLDER,
    MASK_OUTPUT_NODE,
    MAX_REGIONS,
    MERGE_LABELS,
    MODEL,
    OBJECTS,
    classify_region_role,
    concepts,
    concepts_with_people,
    grounding_report_path,
    manifest_path,
    read_grounding_report,
    read_regions,
    refine_regions_with_decision,
    sam_detection_params,
)
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_app.jobs import check_cancelled
from h3_models import MODEL_SPECS


def prepare(services, runtime=None):
    if _h3_serve_sam31_available(runtime) is not None:
        services.models.ensure_model_keys((MODEL,))
        return
    required = {"SAM3_Detect", "CheckpointLoaderSimple", MASK_OUTPUT_NODE}
    if missing := required.difference(services.execution.object_info()):
        raise H3Error(f"Update ComfyUI and the bundled H3 nodes for SAM 3.1. Missing nodes: {', '.join(sorted(missing))}.")
    services.models.ensure_model_keys((MODEL,))


def _graph(image, labels, prefix, clicks=None):
    graph = Graph()
    source = graph.add("LoadImage", image=image)
    checkpoint = graph.add("CheckpointLoaderSimple", ckpt_name=MODEL_SPECS[MODEL].local_name)
    outputs = {}
    for index, label in enumerate(labels):
        inputs = {}
        if clicks is None:
            text = graph.add("CLIPTextEncode", clip=Graph.out(checkpoint, 1), text=label)
            inputs["conditioning"] = Graph.out(text)
            threshold, refine_iters = sam_detection_params(label)
        else:
            inputs["positive_coords"] = json.dumps(clicks["include"])
            inputs["negative_coords"] = json.dumps(clicks["exclude"])
            threshold, refine_iters = 0.48, 3
        mask = graph.add("SAM3_Detect", model=Graph.out(checkpoint), image=Graph.out(source),
                         individual_masks=clicks is None, refine_iterations=refine_iters, threshold=threshold, **inputs)
        output = graph.add(MASK_OUTPUT_NODE, masks=Graph.out(mask), filename_prefix=f"{prefix}/{index}")
        outputs[output] = label
    return graph.nodes, outputs


_BINARY_LUT = [255 if n >= 128 else 0 for n in range(256)]
_CLEAN_ALPHA_LUT = [0 if n < 16 else n for n in range(256)]
_DIM_RGB_LUT = [int(n * 0.55) for n in range(256)] * 3
_FILL_ALPHA_LUT = [92 if n else 0 for n in range(256)]
_EDGE_ALPHA_LUT = [240 if n else 0 for n in range(256)]


def _mask_iou(first, second) -> float:
    overlap = ImageChops.multiply(first, second).histogram()[255]
    union = ImageChops.lighter(first, second).histogram()[255]
    return float(overlap / union) if union else 0.0


def _same_mask(first, second):
    return _mask_iou(first, second) >= 0.8


def _clean_mask(mask: Image.Image) -> Image.Image:
    """Zero out faint SAM decoder background haze (< 16/255) while preserving crisp edges and anti-aliased fringes."""
    return mask.point(_CLEAN_ALPHA_LUT)


def _polish_mask(mask: Image.Image, *, fill_holes: bool = True, keep_multi: bool = False) -> Image.Image:
    """Fill tiny interior pinholes and prune disconnected speck noise while preserving soft edges."""
    try:
        import numpy as np
        from scipy import ndimage
    except ImportError:
        return mask
    arr = np.asarray(mask, dtype=np.uint8)
    binary = arr >= 128
    if not binary.any():
        return mask
    cleaned = ndimage.binary_fill_holes(binary) if fill_holes else binary.copy()
    labeled, count = ndimage.label(cleaned)
    if count > 1:
        sizes = ndimage.sum(cleaned, labeled, range(1, count + 1))
        max_sz = float(np.max(sizes))
        thresh = max_sz * (0.04 if keep_multi else 0.08)
        keep = np.zeros_like(cleaned)
        for idx, sz in enumerate(sizes, 1):
            if sz >= thresh:
                keep |= (labeled == idx)
        cleaned = keep
    out = arr.copy()
    # Preserve original anti-aliased alpha inside kept components, fill newly filled holes to 255, zero pruned specks.
    hole_fill = cleaned & (~binary)
    out[hole_fill] = 255
    pruned = binary & (~cleaned)
    if pruned.any():
        dilated_keep = ndimage.binary_dilation(cleaned, iterations=2)
        out[~dilated_keep] = 0
    return Image.fromarray(out, mode="L")


def _load_norm_inv_depth(folder: Path, image_name: str, size: tuple[int, int]):
    """Load normalized inverse depth [0..1] (1=near, 0=far) from MoGe-3 / Depth Pro sidecar if present."""
    try:
        import numpy as np
        from h3_app.soundstage.geometry import depth as effect_depth
    except ImportError:
        return None
    d_info = effect_depth.read_depth(folder, image_name)
    if not d_info or not isinstance(d_info.get("png"), str):
        return None
    depth_png = folder / effect_depth.DEPTH_FOLDER / d_info["png"]
    if not depth_png.is_file():
        return None
    try:
        with Image.open(depth_png) as im:
            packed = np.asarray(im.convert("RGB"), dtype=np.float32)
    except OSError:
        return None
    inv = (packed[..., 0] * 256.0 + packed[..., 1]) / 65535.0
    if (inv.shape[1], inv.shape[0]) != size:
        inv = np.asarray(Image.fromarray(inv).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    return inv


def _clip_mask_by_depth(mask: Image.Image, inv_depth, req: dict, width: int, height: int) -> Image.Image:
    """Reject mask leakage across sharp MoGe-3 depth cliffs relative to the VLM include points."""
    if inv_depth is None:
        return mask
    include = req.get("include") or []
    if not include:
        return mask
    try:
        import numpy as np
    except ImportError:
        return mask
    arr = np.asarray(mask, dtype=np.uint8)
    binary = arr >= 128
    orig_count = int(binary.sum())
    if orig_count < 64:
        return mask
    samples = []
    for u, v in include:
        px = min(width - 1, max(0, int(round(float(u) * width))))
        py = min(height - 1, max(0, int(round(float(v) * height))))
        patch = inv_depth[max(0, py - 2):min(height, py + 3), max(0, px - 2):min(width, px + 3)]
        if patch.size:
            samples.append(float(np.median(patch)))
    if not samples:
        return mask
    d_seed = float(np.median(samples))
    role = str(req.get("role") or "") or classify_region_role(req.get("prompt") or req.get("label"))
    # Tighter depth band for discrete solid subjects (characters, props, lamps); wider for sloped surfaces/openings.
    tol = 0.28 if role in ("character", "object", "display", "light_source") else 0.38
    consistent = np.abs(inv_depth - d_seed) <= tol
    kept = binary & consistent
    if int(kept.sum()) < max(32, int(orig_count * 0.25)):
        return mask
    out = arr.copy()
    out[~consistent] = 0
    return Image.fromarray(out, mode="L")


def _small_binary(mask: Image.Image) -> Image.Image:
    return mask.resize((96, 96)).point(_BINARY_LUT)


def _combine_masks(masks: list[Image.Image]) -> Image.Image:
    combined = masks[0]
    for extra in masks[1:]:
        combined = ImageChops.lighter(combined, extra)
    return combined


def norm_points_to_pixels(points, width: int, height: int) -> list[dict[str, int]]:
    return [
        {"x": min(width - 1, max(0, int(u * width))), "y": min(height - 1, max(0, int(v * height)))}
        for u, v in points
    ]


def _valid_mask(mask, total_pixels, filter_full_frame):
    binary = mask.point(_BINARY_LUT)
    box = binary.getbbox()
    if not box:
        return None
    fg_pixels = binary.histogram()[255]
    if fg_pixels < total_pixels * 0.0005 or (filter_full_frame and fg_pixels >= total_pixels * 0.96):
        return None
    return box


def _collect_masks(assets, output_folder, total_pixels, *, merge, filter_full_frame, with_boxes=False):
    valid: list[tuple[Image.Image, tuple[int, int, int, int]]] = []
    for asset in assets:
        name = Path(asset["filename"]).name
        with Image.open(output_folder / name) as image:
            mask = _clean_mask(image.convert("L"))
        box = _valid_mask(mask, total_pixels, filter_full_frame)
        if box:
            valid.append((mask, box))
    if merge and len(valid) > 1:
        combined = _combine_masks([mask for mask, _ in valid])
        box = _valid_mask(combined, total_pixels, filter_full_frame)
        if not box:
            return []
        valid = [(combined, box)]
    return valid if with_boxes else [mask for mask, _ in valid]


def _norm_box(pixel_box, width: int, height: int) -> list[float]:
    return [round(n / d, 4) for n, d in zip(pixel_box, (width, height, width, height))]


def _save_rgba_mask(mask: Image.Image, dest: Path) -> None:
    alpha = Image.new("RGBA", mask.size, (255, 255, 255))
    alpha.putalpha(mask)
    alpha.save(dest)


def _read_mask_alpha(path: Path) -> Image.Image | None:
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            return (img.getchannel("A") if "A" in img.getbands() else img.convert("L")).copy()
    except OSError:
        return None


def next_custom_id(used_ids: set[str], start: int = 1) -> tuple[str, int]:
    num = max(1, start)
    while f"custom_{num}" in used_ids:
        num += 1
    return f"custom_{num}", num + 1


def _h3_serve_sam31_available(runtime) -> Path | None:
    """Return local SAM 3.1 checkpoint path (or placeholder for remote endpoint) when `h3-serve` SAM 3.1 is usable."""
    if os.environ.get("H3_SERVE_SAM31", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    if runtime is None or getattr(runtime, "comfy_dir", None) is None or getattr(runtime, "script_dir", None) is None:
        return None
    from h3_app.serve.client import H3ServeSettings
    from h3_gpu import supports_local_gpu

    cfg = H3ServeSettings.from_environment(runtime)
    spec = MODEL_SPECS[MODEL]
    ckpt_path = Path(runtime.comfy_dir) / "models" / spec.folder / spec.local_name
    if cfg.endpoint_url:
        return ckpt_path
    if not supports_local_gpu("soundstage_geometry"):
        return None
    return ckpt_path if ckpt_path.is_file() else None


def _try_execute_mask_graph_h3_serve(
    graph_nodes: dict,
    output_folder: Path,
    services,
    runtime,
    process_outputs,
    *,
    staged_paths: dict[str, Path] | None = None,
):
    """Execute a SAM3_Detect graph directly via unified `h3-serve` (`POST /v1/vision/segment`).

    Returns `(True, result)` when handled by `h3-serve`, or `(False, None)` to fall back to ComfyUI.
    """
    ckpt_path = _h3_serve_sam31_available(runtime)
    if ckpt_path is None:
        return False, None

    # Map output node -> SAM3_Detect node -> LoadImage node
    by_image: dict[str, list[tuple[str, dict]]] = {}
    for out_id, node in graph_nodes.items():
        if node.get("class_type") != MASK_OUTPUT_NODE:
            continue
        masks_ref = (node.get("inputs") or {}).get("masks")
        if not (isinstance(masks_ref, list) and masks_ref):
            continue
        sam_id = str(masks_ref[0])
        sam_node = graph_nodes.get(sam_id)
        if not sam_node or sam_node.get("class_type") != "SAM3_Detect":
            return False, None
        sam_in = sam_node.get("inputs") or {}
        img_ref = sam_in.get("image")
        if not (isinstance(img_ref, list) and img_ref):
            return False, None
        img_id = str(img_ref[0])
        by_image.setdefault(img_id, []).append((str(out_id), sam_in))

    if not by_image:
        return False, None

    from h3_app.serve.client import shared_h3_serve

    free_gpu = getattr(getattr(services, "execution", None), "free_memory", None)
    mgr = shared_h3_serve(runtime)
    sam_opts: dict[str, str] = {}
    if getattr(runtime, "comfy_dir", None):
        for fname in ("merges.txt", "bpe_simple_vocab_16e6.txt.gz"):
            bpe_cand = Path(runtime.comfy_dir) / "comfy" / "sd1_tokenizer" / fname
            if bpe_cand.is_file():
                sam_opts["bpe_path"] = str(bpe_cand)
                break
    mgr.ensure_model_ready(
        model_id="Comfy-Org/sam3.1",
        kind="sam31",
        model_path=ckpt_path,
        estimated_footprint_mib=1.8 * 1024.0,
        free_gpu=free_gpu,
        options=sam_opts or None,
        require_triton=False,
    )

    output_folder.mkdir(parents=True, exist_ok=True)
    history_outputs: dict[str, dict] = {}
    items = list(by_image.items())

    # Resolve all still paths upfront so any missing path falls back cleanly to ComfyUI.
    resolved_jobs: list[tuple[int, Path, list[tuple[str, dict]]]] = []
    for img_idx, (img_id, entries) in enumerate(items):
        load_node = graph_nodes.get(img_id) or {}
        staged_name = str((load_node.get("inputs") or {}).get("image") or "")
        img_path = (staged_paths or {}).get(staged_name)
        if img_path is None or not img_path.is_file():
            cand = Path(runtime.input_dir) / staged_name
            img_path = cand if cand.is_file() else Path(staged_name)
        if not img_path.is_file():
            return False, None
        resolved_jobs.append((img_idx, img_path, entries))

    def _run_one_image(job_item: tuple[int, Path, list[tuple[str, dict]]]) -> dict[str, dict]:
        img_idx, img_path, entries = job_item
        check_cancelled()
        queries: list[dict] = []
        for _out_id, sam_in in entries:
            text_val = ""
            cond_ref = sam_in.get("conditioning")
            if isinstance(cond_ref, list) and cond_ref:
                clip_node = graph_nodes.get(str(cond_ref[0])) or {}
                text_val = str((clip_node.get("inputs") or {}).get("text") or "")
            pos_raw = sam_in.get("positive_coords")
            neg_raw = sam_in.get("negative_coords")
            bboxes_raw = sam_in.get("bboxes")
            if isinstance(bboxes_raw, dict):
                bboxes_val = [bboxes_raw]
            elif isinstance(bboxes_raw, list):
                bboxes_val = bboxes_raw
            else:
                bboxes_val = None
            queries.append({
                "text": text_val,
                "bboxes": bboxes_val,
                "positive_coords": json.loads(pos_raw) if isinstance(pos_raw, str) and pos_raw else pos_raw,
                "negative_coords": json.loads(neg_raw) if isinstance(neg_raw, str) and neg_raw else neg_raw,
                "threshold": float(sam_in.get("threshold", 0.5)),
                "refine_iterations": int(sam_in.get("refine_iterations", 2)),
                "individual_masks": bool(sam_in.get("individual_masks", True)),
            })

        resp = mgr.post_json(
            "/v1/vision/segment",
            {
                "model": "Comfy-Org/sam3.1",
                "image": base64.b64encode(img_path.read_bytes()).decode("ascii"),
                "queries": queries,
            },
            timeout=getattr(runtime, "generation_timeout", 600),
        )
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve SAM 3.1 failed (HTTP {resp.status_code}): {resp.text[:400]}")
        data = resp.json()
        q_results = data.get("results") or []
        if len(q_results) != len(entries):
            raise H3Error(f"h3-serve SAM 3.1 returned {len(q_results)} results for {len(entries)} queries.")
        local_outputs: dict[str, dict] = {}
        for q_idx, ((out_id, _sam_in), q_res) in enumerate(zip(entries, q_results)):
            assets = []
            for m_idx, b64_png in enumerate(q_res.get("masks_png_base64") or []):
                fname = f"sam31_{img_idx}_{q_idx}_{m_idx}.png"
                (output_folder / fname).write_bytes(base64.b64decode(b64_png))
                assets.append({"filename": fname})
            local_outputs[out_id] = {"images": assets}
        return local_outputs

    try:
        if len(resolved_jobs) > 1:
            workers = min(4, len(resolved_jobs))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-sam31-dispatch") as pool:
                futures = [pool.submit(copy_context().run, _run_one_image, item) for item in resolved_jobs]
                pending = set(futures)
                while pending:
                    check_cancelled()
                    _, pending = wait(pending, timeout=0.25)
                for fut in futures:
                    history_outputs.update(fut.result())
        else:
            history_outputs.update(_run_one_image(resolved_jobs[0]))
        return True, process_outputs(history_outputs)
    finally:
        if output_folder.is_dir():
            for asset in output_folder.glob("*.png"):
                asset.unlink(missing_ok=True)
            try:
                output_folder.rmdir()
            except OSError:
                pass


def _execute_mask_graph(
    graph_nodes: dict,
    client: str,
    output_folder: Path,
    services,
    process_outputs,
    *,
    runtime=None,
    staged_paths: dict[str, Path] | None = None,
):
    handled, res = _try_execute_mask_graph_h3_serve(
        graph_nodes, output_folder, services, runtime, process_outputs, staged_paths=staged_paths,
    )
    if handled:
        return res
    try:
        prompt = services.execution.submit_prompt(graph_nodes, client)
        for _ in services.execution.poll_comfy_progress(prompt, graph_nodes):
            check_cancelled()
        history = services.execution.wait_for_history(prompt)
        return process_outputs(history.get("outputs") or {})
    finally:
        if output_folder.is_dir():
            for asset in output_folder.glob("*.png"):
                asset.unlink(missing_ok=True)
            try:
                output_folder.rmdir()
            except OSError:
                pass


def segment(path, labels, services, runtime, *, clicks=None, refine_roles: bool = False, api_key: str = ""):
    """Commit a complete manifest only after all of its masks have been written."""
    folder = path.parent
    manifest = manifest_path(folder, path.name, labels)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / "soundstage_masks" / client
    staged = services.media.stage_file(str(path), "soundstage_masks", reuse=True)
    graph, outputs = _graph(staged, labels, f"h3/soundstage_masks/{client}", clicks)

    def build_regions(history_outputs):
        with Image.open(path) as source:
            width, height = source.size
        regions, seen = [], []
        with TemporaryDirectory(dir=manifest.parent) as temporary:
            scratch = Path(temporary)
            for node, label in outputs.items():
                assets = (history_outputs.get(node) or {}).get("images", [])
                for mask, box in _collect_masks(assets, output_folder, width * height,
                                                merge=clicks is None and label in MERGE_LABELS,
                                                filter_full_frame=clicks is None, with_boxes=True):
                    small = _small_binary(mask)
                    if any(_same_mask(small, other) for other in seen):
                        continue
                    seen.append(small)
                    region_id = f"region_{len(regions) + 1}"
                    filename = f"{path.name}.{client}.{region_id}.png"
                    _save_rgba_mask(mask, scratch / filename)
                    regions.append({"id": region_id, "label": label, "role": classify_region_role(label),
                                    "mask": filename, "box": _norm_box(box, width, height)})
                    if len(regions) >= MAX_REGIONS:
                        break
                if len(regions) >= MAX_REGIONS:
                    break
            check_cancelled()
            for region in regions:
                (scratch / region["mask"]).replace(manifest.parent / region["mask"])
            if clicks is None:
                if refine_roles and regions:
                    regions = refine_regions_with_decision(path, regions, api_key=api_key)
                saved = scratch / "regions.json"
                saved.write_text(json.dumps(regions), encoding="utf-8")
                saved.replace(manifest)
        return regions

    return _execute_mask_graph(
        graph, client, output_folder, services, build_regions,
        runtime=runtime, staged_paths={staged: Path(path)},
    )


def describe(region, depth=None, *, is_person: bool = False):
    x0, y0, x1, y1 = region["box"]
    column = ("left", "center", "right")[min(2, int((x0 + x1) * 1.5))]
    row = ("upper", "middle", "lower")[min(2, int((y0 + y1) * 1.5))]
    role = "character" if is_person else (region.get("role") or classify_region_role(region.get("label")))
    described = {key: region[key] for key in ("id", "label", "box")} | {"position": f"{row} {column}", "role": role}
    for key in ("verify_score", "audit_score", "flagged", "defects"):
        if key in region:
            described[key] = region[key]
    if depth is None:
        for key in ("depth_m", "depth_band"):
            if key in region:
                described[key] = region[key]
    else:
        described.update(depth)
    return described


SEGMENT_PALETTE = (
    (45, 212, 191),
    (251, 191, 36),
    (248, 113, 113),
    (56, 189, 248),
    (167, 139, 250),
    (74, 222, 128),
    (251, 113, 133),
    (34, 211, 238),
    (250, 204, 21),
    (129, 140, 248),
    (251, 146, 60),
    (232, 121, 249),
)


def _box_intersection_area(box_a, box_b) -> float:
    ix0, iy0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix1, iy1 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _box_area(box) -> float:
    return max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))


def _box_iou(box_a, box_b) -> float:
    inter = _box_intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, _box_area(box_a) + _box_area(box_b) - inter)


def _box_containment(mask_box_norm, hint_box) -> float:
    inter = _box_intersection_area(mask_box_norm, hint_box)
    return inter / _box_area(mask_box_norm) if inter > 0.0 else 0.0


def _mask_point_hits(mask, points, width: int, height: int) -> float:
    if not points:
        return 0.0
    hits = 0
    for u, v in points:
        px = min(width - 1, max(0, int(u * width)))
        py = min(height - 1, max(0, int(v * height)))
        if mask.getpixel((px, py)) >= 128:
            hits += 1
    return hits / len(points)


def _select_best_new_mask(
    text_masks,
    point_masks,
    req: dict,
    width: int,
    height: int,
    *,
    return_source: bool = False,
    already_seen: list[Image.Image] | tuple[Image.Image, ...] = (),
):
    total_pixels = width * height
    include = req.get("include") or []
    exclude = req.get("exclude") or []
    hint_box = req.get("box")
    role = str(req.get("role") or "") or classify_region_role(req.get("prompt") or req.get("label"))
    want_merge = bool(req.get("merge")) or (
        req.get("prompt") in MERGE_LABELS and not include and hint_box is None
    )
    if role == "character":
        want_merge = False

    def _pack(mask, nbox, via):
        return (mask, nbox, via) if return_source else (mask, nbox)

    def valid_norm(masks):
        out = []
        for mask in masks:
            pbox = _valid_mask(mask, total_pixels, True)
            if pbox:
                out.append((mask, _norm_box(pbox, width, height)))
        return out

    valid_text = valid_norm(text_masks)
    valid_point = valid_norm(point_masks)

    merged = None
    if want_merge and len(valid_text) > 1:
        matching = [
            mask for mask, nbox in valid_text
            if (hint_box is None or _box_containment(nbox, hint_box) >= 0.55)
            and (hint_box is not None or not include or _mask_point_hits(mask, include, width, height) > 0)
            and not _mask_point_hits(mask, exclude, width, height)
        ]
        # A union is another candidate. A geometry mask may cover more panes
        # or fit the requested extent better than the text detections.
        if len(matching) > 1:
            combined = _combine_masks(matching)
            pbox = _valid_mask(combined, total_pixels, True)
            if pbox:
                merged = (combined, _norm_box(pbox, width, height))

    def score_candidate(mask, nbox, *, source_bonus: float, consensus_bonus: float = 0.0) -> tuple[float, bool]:
        score = source_bonus + consensus_bonus
        matched = not include and hint_box is None
        if include:
            hits = _mask_point_hits(mask, include, width, height)
            score += 2.2 * hits
            if hits > 0.0:
                matched = True
        if exclude:
            score -= 2.4 * _mask_point_hits(mask, exclude, width, height)
        if hint_box is not None:
            iou = _box_iou(nbox, hint_box)
            contain = _box_containment(nbox, hint_box)
            recall = _box_intersection_area(nbox, hint_box) / _box_area(hint_box)
            score += 1.6 * iou + 0.45 * contain + 0.35 * recall
            if iou >= 0.05 or contain >= 0.2:
                matched = True
        return score, matched

    text_small = [_small_binary(mask) for mask, _ in valid_text]
    point_small = [_small_binary(mask) for mask, _ in valid_point]
    has_geom_hint = bool(include or hint_box is not None)
    # When VLM provided explicit box/point grounding, prefer the grounded geometry branch over generic text nouns
    # (prevents generic "person" text detections from overriding a specific character's box+point mask).
    text_bonus = 0.05 if has_geom_hint else 0.25
    point_bonus = 0.25 if has_geom_hint else 0.0
    scored = []
    if merged:
        m_small = _small_binary(merged[0])
        if not any(_same_mask(m_small, prev) for prev in already_seen):
            scored.append((*score_candidate(*merged, source_bonus=0.35), *merged, "merged"))
    for idx, (mask, nbox) in enumerate(valid_text):
        if any(_same_mask(text_small[idx], prev) for prev in already_seen):
            continue
        agree = max((_mask_iou(text_small[idx], ps) for ps in point_small), default=0.0)
        scored.append((*score_candidate(mask, nbox, source_bonus=text_bonus, consensus_bonus=0.40 if agree >= 0.45 else 0.0), mask, nbox, "text"))
    for idx, (mask, nbox) in enumerate(valid_point):
        if any(_same_mask(point_small[idx], prev) for prev in already_seen):
            continue
        agree = max((_mask_iou(point_small[idx], ts) for ts in text_small), default=0.0)
        scored.append((*score_candidate(mask, nbox, source_bonus=point_bonus, consensus_bonus=0.40 if agree >= 0.45 else 0.0), mask, nbox, "point"))
    scored = [entry for entry in scored if entry[1]]
    if not scored:
        return None
    scored.sort(key=lambda entry: entry[0], reverse=True)
    best_score, best_matched, best_mask, best_box, best_via = scored[0]
    if (include or hint_box is not None) and (best_score < -0.5 or not best_matched):
        return None
    return _pack(best_mask, best_box, best_via)


def segment_new_regions(
    path: Path,
    requests: list[dict],
    existing_regions: list[dict] | None,
    services,
    runtime,
    *,
    max_total: int = 24,
) -> tuple[dict[str, dict], dict[str, str], list[str]]:
    """Segment LLM-proposed object regions via hybrid text + point SAM 3.1 in one ComfyUI pass."""
    if not requests:
        return {}, {}, []
    path = Path(path)
    mask_dir = path.parent / MASK_FOLDER
    mask_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as source_img:
        width, height = source_img.size

    existing = list(existing_regions or ())
    existing_small: list[tuple[str, Image.Image]] = []
    for region in existing:
        mask_name = region.get("mask")
        if not isinstance(mask_name, str):
            continue
        alpha = _read_mask_alpha(mask_dir / mask_name)
        if alpha is not None:
            existing_small.append((region["id"], _small_binary(alpha)))

    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / "soundstage_masks" / client
    staged = services.media.stage_file(str(path), "soundstage_masks", reuse=True)
    prefix = f"h3/soundstage_masks/{client}"

    graph = Graph()
    source_node = graph.add("LoadImage", image=staged)
    checkpoint = graph.add("CheckpointLoaderSimple", ckpt_name=MODEL_SPECS[MODEL].local_name)
    node_plan = _add_hybrid_proposal_nodes(
        graph, source_node, checkpoint, prefix, _enrich_proposals_with_cross_excludes(requests),
        width, height, use_bboxes=_sam_supports_bboxes(services),
    )

    def collect_new_regions(outputs):
        created: dict[str, dict] = {}
        id_map: dict[str, str] = {}
        skipped: list[str] = []
        used_ids = {r["id"] for r in existing}
        next_custom = 1
        total_pixels = width * height
        with TemporaryDirectory(dir=mask_dir) as temporary:
            scratch = Path(temporary)
            staged_files: list[tuple[Path, Path]] = []
            file_seq = 1
            for req, text_outs, point_out in node_plan:
                text_assets = [asset for node in text_outs for asset in (outputs.get(node) or {}).get("images", [])]
                point_assets = (outputs.get(point_out) or {}).get("images", []) if point_out else []
                text_masks = _collect_masks(
                    text_assets, output_folder, total_pixels, merge=False, filter_full_frame=True
                )
                point_masks = _collect_masks(
                    point_assets, output_folder, total_pixels, merge=False, filter_full_frame=True
                )
                chosen = _select_best_new_mask(text_masks, point_masks, req, width, height)
                if chosen is None:
                    skipped.append(req["label"])
                    continue
                mask, nbox = chosen
                small = _small_binary(mask)
                duplicate_id = next(
                    (rid for rid, other in existing_small if _same_mask(small, other)),
                    None,
                )
                if duplicate_id is not None:
                    id_map[req["id"]] = duplicate_id
                    continue
                if len(existing) + len(created) >= max_total:
                    skipped.append(req["label"])
                    continue
                custom_id, next_custom = next_custom_id(used_ids, next_custom)
                used_ids.add(custom_id)
                filename = f"{path.name}.{client}.region_{file_seq}.png"
                file_seq += 1
                tmp_file = scratch / filename
                _save_rgba_mask(mask, tmp_file)
                staged_files.append((tmp_file, mask_dir / filename))
                created[custom_id] = {
                    "id": custom_id,
                    "label": req["label"],
                    "role": req.get("role") or classify_region_role(req.get("prompt") or req["label"]),
                    "mask": filename,
                    "box": nbox,
                }
                existing_small.append((custom_id, small))
                id_map[req["id"]] = custom_id

            check_cancelled()
            for tmp_file, dest_file in staged_files:
                tmp_file.replace(dest_file)
        return created, id_map, skipped

    return _execute_mask_graph(
        graph.nodes, client, output_folder, services, collect_new_regions,
        runtime=runtime, staged_paths={staged: Path(path)},
    )


def render_regions_preview(
    still_path: Path | str,
    mask_dir: Path | str,
    regions: list[dict] | None,
    out_path: Path | str,
    *,
    max_side: int = 1024,
) -> Path | None:
    """Render an annotated composite of existing SAM regions (fill + outline + ID/label pill) for VLMs."""
    if not regions:
        return None
    still_path = Path(still_path)
    mask_dir = Path(mask_dir)
    if not still_path.is_file():
        return None
    try:
        with Image.open(still_path) as base_img:
            rgb = base_img.convert("RGB")
    except OSError:
        return None

    longest = max(rgb.size)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        size = (max(1, round(rgb.size[0] * scale)), max(1, round(rgb.size[1] * scale)))
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    else:
        size = rgb.size
    width, height = size
    canvas = rgb.point(_DIM_RGB_LUT).convert("RGBA")
    badges: list[tuple[int, int, str, tuple[int, int, int]]] = []

    for index, region in enumerate(regions):
        mask_name = region.get("mask")
        if not isinstance(mask_name, str):
            continue
        alpha = _read_mask_alpha(mask_dir / mask_name)
        if alpha is None:
            continue
        if alpha.size != size:
            alpha = alpha.resize(size, Image.Resampling.BILINEAR)
        binary = alpha.point(_BINARY_LUT)
        bbox = binary.getbbox()
        if not bbox:
            continue
        color = SEGMENT_PALETTE[index % len(SEGMENT_PALETTE)]

        # Composite fill + dilated edge only over the padded bounding box instead of full-frame RGBA buffers.
        px0 = max(0, bbox[0] - 3)
        py0 = max(0, bbox[1] - 3)
        px1 = min(width, bbox[2] + 3)
        py1 = min(height, bbox[3] + 3)
        crop_box = (px0, py0, px1, py1)
        crop_size = (px1 - px0, py1 - py0)
        bin_crop = binary.crop(crop_box)
        dilated = bin_crop.filter(ImageFilter.MaxFilter(5))
        eroded = bin_crop.filter(ImageFilter.MinFilter(3))
        edge = ImageChops.subtract(dilated, eroded)

        fill_alpha = bin_crop.point(_FILL_ALPHA_LUT)
        edge_alpha = edge.point(_EDGE_ALPHA_LUT)
        combined_alpha = ImageChops.lighter(fill_alpha, edge_alpha)
        patch = Image.new("RGBA", crop_size, (*color, 0))
        patch.putalpha(combined_alpha)
        canvas.alpha_composite(patch, dest=(px0, py0))

        cx = int((bbox[0] + bbox[2]) * 0.5)
        cy = int((bbox[1] + bbox[3]) * 0.5)
        badges.append((cx, cy, f"{region['id']}: {region.get('label', '')}".strip(": "), color))

    if not badges:
        return None

    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    placed_boxes: list[tuple[int, int, int, int]] = []
    for cx, cy, text, color in badges:
        try:
            tbox = draw.textbbox((0, 0), text)
            tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
        except AttributeError:
            tw, th = len(text) * 6, 11
        pad_x, pad_y, dot = 6, 4, 8
        bw = dot + 5 + tw + pad_x * 2
        bh = max(th, dot) + pad_y * 2
        bx = min(max(4, cx - bw // 2), max(4, width - bw - 4))
        by = min(max(4, cy - bh // 2), max(4, height - bh - 4))
        for _ in range(6):
            if not any(
                not (bx + bw + 2 < ox0 or bx > ox1 + 2 or by + bh + 2 < oy0 or by > oy1 + 2)
                for ox0, oy0, ox1, oy1 in placed_boxes
            ):
                break
            by = min(max(4, by + bh + 3), max(4, height - bh - 4))
        placed_boxes.append((bx, by, bx + bw, by + bh))
        draw.rectangle((bx, by, bx + bw, by + bh), fill=(12, 18, 16, 224), outline=(*color, 245), width=1)
        dy = by + (bh - dot) // 2
        draw.rectangle((bx + pad_x, dy, bx + pad_x + dot, dy + dot), fill=(*color, 255))
        draw.text((bx + pad_x + dot + 5, by + pad_y - 1), text, fill=(248, 252, 250, 255))

    final_rgb = Image.alpha_composite(canvas, overlay).convert("RGB")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_rgb.save(dest, format="PNG")
    return dest


_ROLE_LAYER_PRIORITY = {
    "character": 0,
    "light_source": 1,
    "display": 1,
    "shelter": 1,
    "object": 1,
    "opening": 2,
    "surface": 2,
}


def norm_box_to_comfy_bbox(box, width: int, height: int) -> dict[str, int]:
    """Convert normalized `[x0, y0, x1, y1]` (0..1) into ComfyUI `BOUNDING_BOX` `{x, y, width, height}`."""
    x0 = min(width - 1, max(0, int(round(float(box[0]) * width))))
    y0 = min(height - 1, max(0, int(round(float(box[1]) * height))))
    x1 = min(width, max(x0 + 1, int(round(float(box[2]) * width))))
    y1 = min(height, max(y0 + 1, int(round(float(box[3]) * height))))
    return {"x": x0, "y": y0, "width": max(1, x1 - x0), "height": max(1, y1 - y0)}


def _sam_supports_bboxes(services) -> bool:
    """Check whether ComfyUI's SAM3_Detect exposes the native `bboxes` input (default True when unknown)."""
    try:
        info = services.execution.object_info()
    except Exception:
        return True
    if not isinstance(info, dict):
        return True
    sam_info = info.get("SAM3_Detect")
    if not isinstance(sam_info, dict):
        return True
    inputs = sam_info.get("input") or {}
    optional = inputs.get("optional") or {}
    required = inputs.get("required") or {}
    return "bboxes" in optional or "bboxes" in required


def _enrich_proposals_with_cross_excludes(proposals: list[dict]) -> list[dict]:
    """Sanitize stray out-of-box points and inject foreground points as `exclude` for overlapping background items."""
    prepared: list[dict] = []
    for req in proposals:
        copy = dict(req)
        box = copy.get("box")
        inc = [list(pt) for pt in (copy.get("include") or ())]
        if isinstance(box, (list, tuple)) and len(box) == 4 and inc:
            bx0, by0, bx1, by1 = box
            pad = 0.03
            in_box = [
                pt for pt in inc
                if (bx0 - pad) <= pt[0] <= (bx1 + pad) and (by0 - pad) <= pt[1] <= (by1 + pad)
            ]
            inc = in_box
        copy["include"] = inc
        copy["exclude"] = [list(pt) for pt in (copy.get("exclude") or ()) if list(pt) not in inc]
        prepared.append(copy)

    for idx_a, prop_a in enumerate(prepared):
        box_a = prop_a.get("box")
        if not (isinstance(box_a, (list, tuple)) and len(box_a) == 4):
            continue
        role_a = str(prop_a.get("role") or "") or classify_region_role(prop_a.get("prompt") or prop_a.get("label"))
        prio_a = _ROLE_LAYER_PRIORITY.get(role_a, 1)
        area_a = _box_area(box_a)
        existing_ex = {(round(pt[0], 4), round(pt[1], 4)) for pt in prop_a["exclude"]}
        existing_ex.update((round(x, 4), round(y, 4)) for x, y in prop_a["include"])
        for idx_b, prop_b in enumerate(prepared):
            if idx_a == idx_b:
                continue
            box_b = prop_b.get("box")
            if not (isinstance(box_b, (list, tuple)) and len(box_b) == 4):
                continue
            if _box_intersection_area(box_a, box_b) <= 0.0:
                continue
            role_b = str(prop_b.get("role") or "") or classify_region_role(prop_b.get("prompt") or prop_b.get("label"))
            prio_b = _ROLE_LAYER_PRIORITY.get(role_b, 1)
            area_b = _box_area(box_b)
            # Inject B's interior points as negative_coords for A when B is closer/higher-priority
            # or a smaller prop sitting inside/on a larger container object.
            is_foreground_over_a = (prio_b < prio_a) or (
                prio_b == prio_a and role_a == "object" and area_b < area_a * 0.45
            )
            if not is_foreground_over_a:
                continue
            pts_b = prop_b.get("include") or [[(box_b[0] + box_b[2]) * 0.5, (box_b[1] + box_b[3]) * 0.5]]
            for pt in pts_b[:2]:
                if box_a[0] <= pt[0] <= box_a[2] and box_a[1] <= pt[1] <= box_a[3]:
                    key = (round(pt[0], 4), round(pt[1], 4))
                    if key not in existing_ex and len(prop_a["exclude"]) < 8:
                        existing_ex.add(key)
                        prop_a["exclude"].append([key[0], key[1]])
    return prepared


def _subtract_foreground_occluders(
    region_masks: list[tuple[dict, Image.Image]],
    width: int,
    height: int,
) -> list[tuple[dict, Image.Image]]:
    """Subtract closer foreground silhouettes (characters, small props) from overlapped background/container masks."""
    if len(region_masks) < 2:
        return region_masks
    total_pixels = width * height
    areas = [mask.point(_BINARY_LUT).histogram()[255] for _, mask in region_masks]
    updated: list[tuple[dict, Image.Image]] = []
    for idx_a, (entry_a, mask_a) in enumerate(region_masks):
        role_a = str(entry_a.get("role") or "") or classify_region_role(entry_a.get("label"))
        prio_a = _ROLE_LAYER_PRIORITY.get(role_a, 1)
        area_a = areas[idx_a]
        occluders: list[Image.Image] = []
        for idx_b, (entry_b, mask_b) in enumerate(region_masks):
            if idx_a == idx_b:
                continue
            if _box_intersection_area(entry_a["box"], entry_b["box"]) <= 0.0:
                continue
            role_b = str(entry_b.get("role") or "") or classify_region_role(entry_b.get("label"))
            prio_b = _ROLE_LAYER_PRIORITY.get(role_b, 1)
            area_b = areas[idx_b]
            if prio_b < prio_a or (prio_b == prio_a and role_a == "object" and area_b < area_a * 0.45):
                occluders.append(mask_b)
        if not occluders:
            updated.append((entry_a, mask_a))
            continue
        combined_occ = _combine_masks(occluders)
        carved = ImageChops.subtract(mask_a, combined_occ)
        new_pbox = _valid_mask(carved, total_pixels, True)
        if new_pbox is not None:
            updated.append(({**entry_a, "box": _norm_box(new_pbox, width, height)}, carved))
        else:
            updated.append((entry_a, mask_a))
    return updated


def _add_hybrid_proposal_nodes(
    graph: Graph,
    source_node: str,
    checkpoint: str,
    prefix: str,
    proposals: list[dict],
    width: int,
    height: int,
    *,
    use_bboxes: bool = True,
    stem: str = "",
):
    """Attach text (+ glass-pane alias for windows) and native box+point SAM3_Detect branches into one graph."""
    node_plan: list[tuple[dict, list[str], str | None]] = []
    # Text detection sees the whole still. Reuse it for repeated nouns while
    # preserving per-instance box, click and exclusion prompts.
    detections = {}

    def detect_text(text, threshold, refine, suffix):
        key = (text, threshold, refine)
        if key not in detections:
            enc = graph.add("CLIPTextEncode", clip=Graph.out(checkpoint, 1), text=text)
            mask = graph.add(
                "SAM3_Detect", model=Graph.out(checkpoint), image=Graph.out(source_node),
                individual_masks=True, refine_iterations=refine, threshold=threshold,
                conditioning=Graph.out(enc),
            )
            detections[key] = graph.add(MASK_OUTPUT_NODE, masks=Graph.out(mask), filename_prefix=f"{prefix}/{stem}{suffix}")
        return detections[key]

    for index, req in enumerate(proposals):
        text_outs: list[str] = []
        prompt_text = str(req.get("prompt") or "").strip().lower()
        role = str(req.get("role") or "") or classify_region_role(prompt_text or req.get("label"))
        if prompt_text and prompt_text.isascii():
            threshold, refine = sam_detection_params(prompt_text)
            if role == "opening" and (req.get("box") or req.get("include")):
                threshold = min(threshold, 0.28)
            text_outs.append(detect_text(prompt_text, threshold, refine, f"{index}_txt"))
            if role == "opening" and "window" in prompt_text:
                text_outs.append(detect_text("glass pane", 0.28, refine, f"{index}_pane"))

        geom_out = None
        inc = list(req.get("include") or ())
        has_box = isinstance(req.get("box"), (list, tuple)) and len(req["box"]) == 4
        if not inc and has_box:
            bx0, by0, bx1, by1 = req["box"]
            cx, cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
            if (bx1 - bx0) >= (by1 - by0):
                inc = [[bx0 + (bx1 - bx0) * 0.35, cy], [bx0 + (bx1 - bx0) * 0.65, cy]]
            else:
                inc = [[cx, by0 + (by1 - by0) * 0.35], [cx, by0 + (by1 - by0) * 0.65]]
        if inc or (use_bboxes and has_box):
            geom_inputs: dict = {}
            if use_bboxes and has_box:
                geom_inputs["bboxes"] = norm_box_to_comfy_bbox(req["box"], width, height)
            if inc:
                geom_inputs["positive_coords"] = json.dumps(norm_points_to_pixels(inc, width, height))
            neg_pts = req.get("exclude") or ()
            if neg_pts or inc:
                geom_inputs["negative_coords"] = json.dumps(norm_points_to_pixels(neg_pts, width, height))
            pmask = graph.add(
                "SAM3_Detect",
                model=Graph.out(checkpoint),
                image=Graph.out(source_node),
                individual_masks=True,
                refine_iterations=3,
                threshold=0.40,
                **geom_inputs,
            )
            geom_out = graph.add(MASK_OUTPUT_NODE, masks=Graph.out(pmask), filename_prefix=f"{prefix}/{stem}{index}_pt")

        node_plan.append((req, text_outs, geom_out))
    return node_plan


def segment_grounded(
    path: Path | str,
    proposals: list[dict],
    services,
    runtime,
    *,
    cache_labels=None,
    verify_masks: bool = False,
    min_verify_prob: float = 0.50,
    api_key: str = "",
    max_regions: int = MAX_REGIONS,
) -> list[dict]:
    """Segment grounded (label + prompt + box/points) proposals in one SAM 3.1 pass and commit manifest."""
    labels = tuple(cache_labels) if cache_labels is not None else tuple(str(p.get("label") or "") for p in proposals)
    if not proposals:
        manifest = manifest_path(Path(path).parent, Path(path).name, labels)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("[]", encoding="utf-8")
        return []
    job = GroundedStill(Path(path), labels, proposals)
    result, = _segment_batch([job], services, runtime, verify_masks=verify_masks, api_key=api_key,
                             min_verify_prob=min_verify_prob, max_regions=max_regions)
    if isinstance(result, Exception):
        raise result
    return result


@dataclass(frozen=True)
class GroundedStill:
    path: Path
    labels: tuple[str, ...]
    proposals: list[dict]
    fallback_reason: str = ""


def _segment_batch(jobs, services, runtime, *, verify_masks, api_key, min_verify_prob=0.50, max_regions=MAX_REGIONS):
    """One checkpoint and one submission. Keep manifests, verification and failures per still."""
    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / "soundstage_masks" / client
    graph = Graph()
    checkpoint = graph.add("CheckpointLoaderSimple", ckpt_name=MODEL_SPECS[MODEL].local_name)
    use_bboxes = _sam_supports_bboxes(services)
    staged_paths: dict[str, Path] = {}
    callbacks = {}
    results = [None] * len(jobs)
    for index, job in enumerate(jobs):
        check_cancelled()
        prefix = f"h3/soundstage_masks/{client}"
        stem = f"shot_{index}_" if len(jobs) > 1 else ""
        try:
            callbacks[index] = _add_grounded_still(job, services, graph, checkpoint, prefix, stem, output_folder,
                                                   use_bboxes, verify_masks, min_verify_prob, api_key, max_regions,
                                                   staged_paths=staged_paths)
        except (H3Error, OSError) as exc:
            results[index] = exc

    def collect(outputs):
        if len(callbacks) > 1:
            def _run_cb(item):
                idx, cb = item
                check_cancelled()
                try:
                    return idx, cb(outputs)
                except (H3Error, OSError) as exc:
                    return idx, exc

            with ThreadPoolExecutor(max_workers=min(4, len(callbacks)), thread_name_prefix="h3-sam31-post") as pool:
                futures = [pool.submit(copy_context().run, _run_cb, item) for item in callbacks.items()]
                pending = set(futures)
                while pending:
                    check_cancelled()
                    _, pending = wait(pending, timeout=0.25)
                for fut in futures:
                    idx, val = fut.result()
                    results[idx] = val
            return results
        for index, callback in callbacks.items():
            check_cancelled()
            try:
                results[index] = callback(outputs)
            except (H3Error, OSError) as exc:
                results[index] = exc
        return results

    if not callbacks:
        return results
    try:
        return _execute_mask_graph(
            graph.nodes, client, output_folder, services, collect,
            runtime=runtime, staged_paths=staged_paths,
        )
    except (H3Error, OSError) as exc:
        check_cancelled()
        # Retry a rejected combined graph individually, without repeating any VLM requests.
        if len(jobs) == 1:
            return [exc]
        for index in callbacks:
            if results[index] is None:
                results[index], = _segment_batch([jobs[index]], services, runtime, verify_masks=verify_masks,
                                                 api_key=api_key, min_verify_prob=min_verify_prob, max_regions=max_regions)
        return results


def _add_grounded_still(job, services, graph, checkpoint, prefix, stem, output_folder, use_bboxes,
                        verify_masks, min_verify_prob, api_key, max_regions, *, staged_paths=None):
    path, proposals = job.path, job.proposals
    mask_revision = uuid4().hex
    folder = path.parent
    manifest = manifest_path(folder, path.name, job.labels)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as source_img:
        width, height = source_img.size
    enriched_proposals = _enrich_proposals_with_cross_excludes(proposals)
    staged = services.media.stage_file(str(path), "soundstage_masks", reuse=True)
    if staged_paths is not None:
        staged_paths[staged] = Path(path)
    source_node = graph.add("LoadImage", image=staged)
    node_plan = _add_hybrid_proposal_nodes(
        graph, source_node, checkpoint, prefix, enriched_proposals, width, height, use_bboxes=use_bboxes, stem=stem
    )

    def build_regions(outputs):
        region_masks: list[tuple[dict, Image.Image]] = []
        seen: list[Image.Image] = []
        report_items: list[dict] = []
        total_pixels = width * height
        inv_depth = _load_norm_inv_depth(folder, path.name, (width, height))
        with TemporaryDirectory(dir=manifest.parent) as temporary:
            scratch = Path(temporary)
            for req, text_outs, point_out in node_plan:
                label_text = str(req.get("label") or req.get("prompt") or "")
                prompt_text = str(req.get("prompt") or "")
                role_text = str(req.get("role") or "") or classify_region_role(prompt_text or label_text)
                item_entry = {"label": label_text, "prompt": prompt_text, "role": role_text, "status": "missed"}
                if len(region_masks) >= max_regions:
                    item_entry["status"] = "capped"
                    report_items.append(item_entry)
                    continue
                text_assets = [
                    asset
                    for out_node in text_outs
                    for asset in (outputs.get(out_node) or {}).get("images", [])
                ]
                point_assets = (outputs.get(point_out) or {}).get("images", []) if point_out else []
                text_masks = _collect_masks(
                    text_assets, output_folder, total_pixels, merge=False, filter_full_frame=True
                )
                point_masks = _collect_masks(
                    point_assets, output_folder, total_pixels, merge=False, filter_full_frame=True
                )
                chosen = _select_best_new_mask(
                    text_masks, point_masks, req, width, height, return_source=True, already_seen=seen
                )
                if chosen is None:
                    # Check if a candidate existed but was already claimed by an earlier proposal
                    dup_check = _select_best_new_mask(text_masks, point_masks, req, width, height, return_source=True)
                    if dup_check is not None:
                        item_entry["status"] = "duplicate"
                        item_entry["via"] = dup_check[2]
                    report_items.append(item_entry)
                    continue
                mask, nbox, match_via = chosen
                # Clip leakage across sharp MoGe-3 depth cliffs & clean pinholes/specks
                mask = _clip_mask_by_depth(mask, inv_depth, req, width, height)
                mask = _polish_mask(mask, fill_holes=(role_text != "opening"), keep_multi=bool(req.get("merge")))
                reboxed = _valid_mask(mask, total_pixels, True)
                if reboxed is not None:
                    nbox = _norm_box(reboxed, width, height)
                item_entry["via"] = match_via
                small = _small_binary(mask)
                if any(_same_mask(small, other) for other in seen):
                    item_entry["status"] = "duplicate"
                    report_items.append(item_entry)
                    continue
                seen.append(small)
                region_id = f"region_{len(region_masks) + 1}"
                filename = f"{path.name}.{mask_revision}.{region_id}.png"
                entry = {
                    "id": region_id,
                    "label": label_text or region_id,
                    "role": role_text,
                    "mask": filename,
                    "box": nbox,
                }
                if req.get("source"):
                    entry["source"] = str(req["source"])
                region_masks.append((entry, mask))
                item_entry["status"] = "matched"
                item_entry["region_id"] = region_id
                report_items.append(item_entry)

            # Carve out overlapping closer foreground silhouettes (characters, tabletop props) from background masks.
            region_masks = _subtract_foreground_occluders(region_masks, width, height)
            regions: list[dict] = []
            for entry, mask in region_masks:
                _save_rgba_mask(mask, scratch / entry["mask"])
                regions.append(entry)

            check_cancelled()
            audit_report = None
            if verify_masks and regions:
                from h3_app.soundstage.geometry.depth import DEPTH_FOLDER
                from h3_app.soundstage.geometry.segment_audit import audit_shot_regions, write_audit_report

                depth_file = None
                depth_dir = folder / DEPTH_FOLDER
                if depth_dir.is_dir():
                    candidates = sorted(
                        (p for p in depth_dir.iterdir() if p.name.startswith(f"{path.name}.") and p.name.endswith(".depth.png")),
                        key=lambda p: p.stat().st_mtime_ns,
                        reverse=True,
                    )
                    if candidates:
                        depth_file = candidates[0].name
                # Score and flag defective masks instead of deleting them.
                regions, audit_report = audit_shot_regions(
                    folder,
                    path.name,
                    regions,
                    depth_file=depth_file,
                    mask_dir=scratch,
                    use_decision=True,
                    api_key=api_key,
                    write_sidecar=False,
                )
                audit_by_id = {reg["id"]: reg for reg in regions}
                for item_entry in report_items:
                    rid = item_entry.get("region_id")
                    audited_reg = audit_by_id.get(rid)
                    if audited_reg is None:
                        continue
                    item_entry["verify_score"] = audited_reg.get("verify_score")
                    item_entry["audit_score"] = audited_reg.get("audit_score")
                    item_entry["flagged"] = bool(audited_reg.get("flagged"))
                    item_entry["defects"] = list(audited_reg.get("defects") or ())
                if audit_report is not None:
                    write_audit_report(folder, path.name, audit_report)

            for reg in regions:
                (scratch / reg["mask"]).replace(manifest.parent / reg["mask"])
            saved = scratch / "regions.json"
            saved.write_text(json.dumps(regions), encoding="utf-8")
            saved.replace(manifest)

            report = {
                "source": str(proposals[0].get("source") or "vlm") if proposals else "vlm",
                "proposed_count": len(report_items),
                "matched_count": len(regions),
                "items": report_items,
                "matched": [it["label"] for it in report_items if it["status"] == "matched"],
                "missed": [it["label"] for it in report_items if it["status"] == "missed"],
                "duplicates": [it["label"] for it in report_items if it["status"] == "duplicate"],
                "flagged_verify": [it["label"] for it in report_items if it.get("flagged")],
                "rejected_verify": [],
            }
            report_tmp = scratch / "grounding.json"
            report_tmp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            report_tmp.replace(grounding_report_path(folder, path.name))
        return regions

    return build_regions


def segment_vlm(
    path: Path | str,
    *,
    labels=(),
    row=None,
    subjects=None,
    services=None,
    runtime=None,
    writer=None,
    api_key: str = "",
    verify_masks: bool = False,
    refine_roles: bool = False,
    fallback_to_concepts: bool = True,
    on_status=None,
) -> list[dict]:
    """Run Vision LLM grounding followed by hybrid text + point SAM 3.1 segmentation."""
    job = _ground_still(path, labels, row, subjects, writer, runtime, fallback_to_concepts, on_status)
    if job.fallback_reason:
        return _fallback(job, services, runtime, refine_roles, api_key, on_status)
    return segment_grounded(job.path, job.proposals, services, runtime, cache_labels=job.labels or None,
                            verify_masks=verify_masks, api_key=api_key)


def _ground_still(path, labels, row, subjects, writer, runtime, fallback_to_concepts=True, on_status=None):
    from h3_app.soundstage.region_grounding import ground_regions_vlm

    check_cancelled()
    labels = tuple(labels or (concepts(row, subjects or {}) if row is not None else ()))
    try:
        proposals = ground_regions_vlm(path, row=row, subjects=subjects, writer=writer, runtime=runtime,
                                       on_status=on_status)
    except H3Error as exc:
        if not fallback_to_concepts or not labels:
            raise
        return GroundedStill(Path(path), labels, [], str(exc) or "VLM unavailable")
    reason = "VLM returned 0 regions" if not proposals and fallback_to_concepts and labels else ""
    return GroundedStill(Path(path), labels, proposals, reason)


def _fallback(job, services, runtime, refine_roles, api_key, on_status=None):
    path, label_list, reason = job.path, list(job.labels), job.fallback_reason
    logging.getLogger(__name__).warning("Falling back to concept SAM segmentation for %s: %s", Path(path).name, reason)
    if on_status is not None:
        on_status(f"VLM unavailable ({reason[:80]}) — falling back to concept SAM…")
    regions = (
        segment(path, label_list, services, runtime, refine_roles=True, api_key=api_key)
        if refine_roles
        else segment(path, label_list, services, runtime)
    )
    regions_list = list(regions or ())
    p = Path(path)
    report = {
        "source": "concepts_fallback",
        "error": reason,
        "proposed_count": len(label_list),
        "matched_count": len(regions_list),
        "items": [
            {"label": lbl, "prompt": lbl, "status": "matched" if any(r.get("label") == lbl for r in regions_list) else "missed", "via": "concepts"}
            for lbl in label_list
        ],
        "matched": [r.get("label", "") for r in regions_list],
        "missed": [lbl for lbl in label_list if not any(r.get("label") == lbl for r in regions_list)],
        "duplicates": [],
        "rejected_verify": [],
    }
    rpath = grounding_report_path(p.parent, p.name)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return regions


SAM_GRAPH_STILLS = 2


def start_grounding_prefetch(requests, *, writer, runtime, on_status=None, max_workers: int = 4):
    """Start VLM region grounding in a background thread pool so it overlaps with GPU depth/normal estimation."""
    req_list = list(requests)
    if not req_list:
        return None, []
    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(req_list)), thread_name_prefix="soundstage-grounding")
    futures = [
        pool.submit(copy_context().run, _ground_still, *request, writer, runtime, on_status=on_status)
        for request in req_list
    ]
    return pool, futures


def segment_stills(
    requests,
    services,
    runtime,
    *,
    writer,
    api_key,
    verify_masks,
    refine_roles,
    on_status=None,
    prefetched_grounding=None,
):
    """Overlap parallel VLM grounding calls with SAM 3.1 batch segmentation."""
    unified = _h3_serve_sam31_available(runtime) is not None
    batch_window = 6 if unified else SAM_GRAPH_STILLS

    if unified and prefetched_grounding is None:
        # Keep the VLM workers busy across SAM batch boundaries. Consume
        # futures in request order so masks stay paired with their shots.
        prefetched_grounding = start_grounding_prefetch(
            requests, writer=writer, runtime=runtime, on_status=on_status,
            max_workers=batch_window if writer and writer[2] == "Gemini" else 4,
        )

    if prefetched_grounding is not None:
        pool, all_futures = prefetched_grounding
        try:
            for start in range(0, len(all_futures), batch_window):
                batch = all_futures[start : start + batch_window]
                jobs = []
                results = [None] * len(batch)
                for index, future in enumerate(batch):
                    check_cancelled()
                    try:
                        while not wait([future], timeout=0.25).done:
                            check_cancelled()
                        jobs.append((index, future.result()))
                    except (H3Error, OSError) as exc:
                        results[index] = exc
                grounded = [(index, job) for index, job in jobs if job.proposals]
                if grounded:
                    if on_status:
                        on_status(f"Running SAM 3.1 on {len(grounded)} still(s)…")
                    values = _segment_batch(
                        [job for _, job in grounded],
                        services,
                        runtime,
                        verify_masks=verify_masks,
                        api_key=api_key,
                    )
                    for (index, _), value in zip(grounded, values):
                        results[index] = value
                for index, job in jobs:
                    if job.proposals:
                        continue
                    check_cancelled()
                    try:
                        if job.fallback_reason:
                            results[index] = _fallback(job, services, runtime, refine_roles, api_key, on_status)
                        else:
                            results[index] = segment_grounded(job.path, [], services, runtime, cache_labels=job.labels)
                    except (H3Error, OSError) as exc:
                        results[index] = exc
                for result in results:
                    yield result
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        return

    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="soundstage-grounding")
    queue = []
    pending = iter(requests)

    def prefetch():
        while len(queue) < batch_window:
            request = next(pending, None)
            if request is None:
                break
            check_cancelled()
            queue.append(pool.submit(copy_context().run, _ground_still, *request, writer, runtime, on_status=on_status))

    try:
        prefetch()
        while queue:
            batch, queue = queue, []
            jobs = []
            results = [None] * len(batch)
            for index, future in enumerate(batch):
                check_cancelled()
                try:
                    while not wait([future], timeout=0.25).done:
                        check_cancelled()
                    jobs.append((index, future.result()))
                except (H3Error, OSError) as exc:
                    results[index] = exc
            prefetch()
            grounded = [(index, job) for index, job in jobs if job.proposals]
            if grounded:
                if on_status:
                    on_status(f"Running SAM 3.1 on {len(grounded)} still(s)…")
                values = _segment_batch([job for _, job in grounded], services, runtime,
                                        verify_masks=verify_masks, api_key=api_key)
                for (index, _), value in zip(grounded, values):
                    results[index] = value
            for index, job in jobs:
                if job.proposals:
                    continue
                check_cancelled()
                try:
                    if job.fallback_reason:
                        results[index] = _fallback(job, services, runtime, refine_roles, api_key, on_status)
                    else:
                        results[index] = segment_grounded(job.path, [], services, runtime, cache_labels=job.labels)
                except (H3Error, OSError) as exc:
                    results[index] = exc
            yield from results
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
