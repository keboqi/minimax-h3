"""Estimate, cache, and inspect Depth Pro 2 metric depth maps for Sound Stage stills."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import logging
from pathlib import Path
from shutil import copyfile
import statistics
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import quote
from uuid import uuid4

from PIL import Image

from h3_app.drama3.effect_cache import dir_file_names, manifest_candidates
from h3_app.drama3.effect_enhancement import revision
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_app.jobs import check_cancelled
from h3_models import (
    DEFAULT_SOUNDSTAGE_DEPTH_MODEL,
    MODEL_SPECS,
    SOUNDSTAGE_DEPTH_FOCAL_KEY,
    SOUNDSTAGE_DEPTH_MODEL_KEYS,
)

DEPTH_NODE = "H3EstimateDepthPro2"
DEPTH_FOLDER = ".effect-depth"
FLAT_DEPTH_STYLES = frozenset({
    "Pixel art",
    "Flat illustration",
    "Isometric illustration",
    "Minimal vector",
    "Editorial illustration",
})
STYLIZED_DEPTH_STYLES = frozenset({
    "Anime",
    "Japanese comic",
    "American comic",
    "2D cartoon",
    "Watercolor",
    "Chinese ink painting",
    "Children's book",
})
_LOG = logging.getLogger(__name__)
_DEPTH_CACHE_VERSION = 1


def normalize_depth_model(value: str | None) -> str:
    return value if value in SOUNDSTAGE_DEPTH_MODEL_KEYS else DEFAULT_SOUNDSTAGE_DEPTH_MODEL


def depth_key(depth_model: str | None = None) -> str:
    preset = normalize_depth_model(depth_model)
    model_key = SOUNDSTAGE_DEPTH_MODEL_KEYS[preset]
    return revision([
        MODEL_SPECS[model_key].expected_sha256,
        MODEL_SPECS[SOUNDSTAGE_DEPTH_FOCAL_KEY].expected_sha256,
        _DEPTH_CACHE_VERSION,
    ])[:16]


def artifact_paths(folder: Path | str, image: str, depth_model: str | None = None) -> tuple[Path, Path]:
    key = depth_key(depth_model)
    base = Path(folder) / DEPTH_FOLDER
    return base / f"{image}.{key}.depth.png", base / f"{image}.{key}.depth.json"


def _load_depth(json_path: Path, *, known_files: Collection[str] | None = None) -> dict | None:
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    png_name = meta.get("png") or f"{json_path.stem}.png"
    if not isinstance(png_name, str):
        return None
    if known_files is not None:
        if png_name not in known_files:
            return None
    elif not (json_path.parent / png_name).is_file():
        return None
    try:
        if float(meta.get("inv_max", 0.0)) <= 0.0:
            return None
    except (TypeError, ValueError):
        return None
    return {"png": png_name, "meta": meta}


def read_depth(
    folder: Path | str,
    image: str,
    depth_model: str | None = None,
    *,
    exact: bool = False,
    dir_names: Collection[str] | None = None,
) -> dict | None:
    _, exact_json = artifact_paths(folder, image, depth_model)
    for path in manifest_candidates(
        Path(folder) / DEPTH_FOLDER,
        image,
        exact_json,
        ".depth.json",
        exact=exact,
        dir_names=dir_names,
    ):
        if (loaded := _load_depth(path, known_files=dir_names)) is not None:
            return loaded
    return None


def depth_url(project: str, filename: str) -> str:
    return f"/soundstage/api/video/effect-depth?name={quote(project)}&file={quote(filename)}"


def effective_meta(meta: dict | None, style_preset: str | None = None) -> dict | None:
    if not isinstance(meta, dict):
        return None
    out = dict(meta)
    try:
        auto_strength = float(out.get("auto_strength") if out.get("auto_strength") is not None else 1.0)
    except (TypeError, ValueError):
        auto_strength = 1.0
    if style_preset in FLAT_DEPTH_STYLES:
        out["depth_strength"] = 0.0
        out["parallax_scale"] = 0.0
    else:
        out["depth_strength"] = round(min(1.0, max(0.0, auto_strength)), 3)
        out["parallax_scale"] = 0.65 if style_preset in STYLIZED_DEPTH_STYLES else 1.0
    try:
        subject_z = float(out.get("subject_z") or 0.0)
        rack_z = float(out.get("rack_start_z") or 0.0)
        if subject_z > 0.1 and rack_z > 0.1:
            diopter_gap = abs((1.0 / rack_z) - (1.0 / subject_z))
            if diopter_gap < 0.12:
                z_p10 = float(out.get("z_p10") or subject_z * 0.6)
                z_p90 = float(out.get("z_p90") or subject_z * 2.2)
                near_candidate = min(z_p10, 1.0 / ((1.0 / subject_z) + 0.14))
                far_candidate = max(z_p90, 1.0 / max(1e-3, (1.0 / subject_z) - 0.14))
                prefer_near = subject_z - z_p10 >= subject_z * 0.28 or 1 / subject_z - 1 / 150 < 0.12
                if prefer_near and 1 / max(0.25, near_candidate) - 1 / subject_z >= 0.12:
                    out["rack_start_z"] = round(max(0.25, near_candidate), 3)
                else:
                    out["rack_start_z"] = round(min(150.0, far_candidate), 3)
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return out


def prepare(services, depth_model: str | None = None) -> None:
    preset = normalize_depth_model(depth_model)
    model_key = SOUNDSTAGE_DEPTH_MODEL_KEYS[preset]
    if DEPTH_NODE not in services.execution.object_info():
        raise H3Error(f"Update ComfyUI and the bundled H3 nodes for Depth Pro 2 ({DEPTH_NODE} missing).")
    services.models.ensure_model_keys((model_key, SOUNDSTAGE_DEPTH_FOCAL_KEY))


def _estimate_stills_graph(paths: list[Path], depth_model: str, services, runtime) -> list[dict]:
    """Run Depth Pro 2 for one or more same-size stills and atomically commit RG8 PNG + anchor JSON."""
    if not paths:
        return []
    preset = normalize_depth_model(depth_model)
    model_key = SOUNDSTAGE_DEPTH_MODEL_KEYS[preset]
    paths = [Path(p) for p in paths]
    folder = paths[0].parent
    targets = [artifact_paths(folder, p.name, preset) for p in paths]
    targets[0][0].parent.mkdir(parents=True, exist_ok=True)
    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / "soundstage_depth" / client
    staged = [services.media.stage_file(str(p), "soundstage_depth", reuse=True) for p in paths]

    graph = Graph()
    image_node = graph.add("LoadImage", image=staged[0])
    for staged_img in staged[1:]:
        nxt = graph.add("LoadImage", image=staged_img)
        image_node = graph.add("ImageBatch", image1=Graph.out(image_node), image2=Graph.out(nxt))
    node = graph.add(
        DEPTH_NODE,
        image=Graph.out(image_node),
        preset=preset,
        model_name=MODEL_SPECS[model_key].local_name,
        focal_model_name=MODEL_SPECS[SOUNDSTAGE_DEPTH_FOCAL_KEY].local_name,
        filename_prefix=f"h3/soundstage_depth/{client}/depth",
    )

    try:
        prompt = services.execution.submit_prompt(graph.nodes, client)
        for _ in services.execution.poll_comfy_progress(prompt, graph.nodes):
            check_cancelled()
        history = services.execution.wait_for_history(prompt)
        entries = (history.get("outputs", {}).get(node) or {}).get("depth_maps", [])
        if len(paths) == 1:
            if not entries:
                raise H3Error("Depth Pro 2 produced no depth output for this still.")
            entries = entries[:1]
        elif len(entries) != len(paths):
            raise H3Error("Depth Pro 2 batch output count did not match requested stills.")
        check_cancelled()
        committed = []
        with TemporaryDirectory(dir=targets[0][0].parent) as temporary:
            scratch = Path(temporary)
            staged_commits = []
            for entry, (png_target, json_target) in zip(entries, targets, strict=True):
                src_png = output_folder / Path(entry["filename"]).name
                meta = entry.get("meta")
                if not src_png.is_file() or not isinstance(meta, dict):
                    raise H3Error("Depth Pro 2 output files were incomplete.")
                stored_meta = {**meta, "png": png_target.name}
                tmp_png = scratch / png_target.name
                tmp_json = scratch / json_target.name
                copyfile(src_png, tmp_png)
                tmp_json.write_text(json.dumps(stored_meta, ensure_ascii=False), encoding="utf-8")
                staged_commits.append((tmp_png, png_target, tmp_json, json_target, stored_meta))
            for tmp_png, png_target, tmp_json, json_target, stored_meta in staged_commits:
                tmp_png.replace(png_target)
                tmp_json.replace(json_target)
                committed.append({"png": png_target.name, "meta": stored_meta})
        return committed
    finally:
        if output_folder.is_dir():
            for asset in output_folder.glob("*.png"):
                asset.unlink(missing_ok=True)
            try:
                output_folder.rmdir()
            except OSError:
                pass


def estimate_still(path: Path, depth_model: str, services, runtime) -> dict:
    """Estimate and atomically commit a still's RG8 depth PNG and anchor JSON."""
    return _estimate_stills_graph([Path(path)], depth_model, services, runtime)[0]


def missing_stills(
    folder: Path | str,
    images,
    depth_model: str | None,
    *,
    image_names: Collection[str] | None = None,
    depth_names: Collection[str] | None = None,
    known_depth_files: dict[str, str] | None = None,
) -> list[str]:
    """Return deduplicated existing image filenames that lack exact depth artifacts."""
    root = Path(folder)
    preset = normalize_depth_model(depth_model)
    unique = list(dict.fromkeys(str(name) for name in images if name))
    if not unique:
        return []
    if image_names is None:
        image_names = dir_file_names(root)
    if depth_names is None:
        depth_names = dir_file_names(root / DEPTH_FOLDER)
    key = depth_key(preset)
    missing: list[str] = []
    for name in unique:
        if name not in image_names:
            continue
        exact_png_name = f"{name}.{key}.depth.png"
        if known_depth_files and known_depth_files.get(name) == exact_png_name and exact_png_name in depth_names:
            continue
        if read_depth(root, name, preset, exact=True, dir_names=depth_names) is None:
            missing.append(name)
    return missing


DEPTH_BATCH_SIZE = 8


def estimate_stills_batch(paths: list[Path], depth_model: str, services, runtime) -> list[dict]:
    """Estimate and commit up to ``DEPTH_BATCH_SIZE`` same-size stills in one GPU pass."""
    if not paths:
        return []
    if len(paths) == 1:
        return [estimate_still(paths[0], depth_model, services, runtime)]
    return _estimate_stills_graph(paths, depth_model, services, runtime)


def _group_same_size_batches(folder: Path, names: list[str], batch_size: int) -> list[list[Path]]:
    groups: dict[tuple[int, int], list[Path]] = {}
    singles: list[list[Path]] = []
    for name in names:
        path = folder / name
        try:
            with Image.open(path) as im:
                dims = im.size
        except OSError:
            singles.append([path])
            continue
        groups.setdefault(dims, []).append(path)
    batches: list[list[Path]] = []
    for items in groups.values():
        for start in range(0, len(items), batch_size):
            batches.append(items[start:start + batch_size])
    batches.extend(singles)
    return batches


def ensure_stills_depth(
    folder: Path | str,
    images,
    depth_model: str | None,
    services,
    runtime,
    *,
    on_progress=None,
) -> int:
    """Backfill Depth Pro 2 depth maps for any stills missing exact artifacts."""
    if services is None:
        return 0
    folder = Path(folder)
    preset = normalize_depth_model(depth_model)
    missing = missing_stills(folder, images, preset)
    if not missing:
        return 0
    try:
        prepare(services, preset)
    except (H3Error, OSError) as exc:
        check_cancelled()
        _LOG.warning("Skipping Soundstage Depth Pro 2 estimation: %s", exc)
        return 0

    try:
        info = services.execution.object_info()
        can_batch = isinstance(info, (dict, set, frozenset, list, tuple)) and "ImageBatch" in info
    except Exception:
        can_batch = False

    completed = 0
    processed = 0
    total = len(missing)

    def estimate_one(path: Path) -> bool:
        nonlocal completed, processed
        check_cancelled()
        processed += 1
        if on_progress is not None:
            on_progress(processed, total)
        try:
            estimate_still(path, preset, services, runtime)
            completed += 1
            return True
        except (H3Error, OSError, ValueError) as exc:
            check_cancelled()
            _LOG.warning("Depth Pro 2 failed for %s: %s", path.name, exc)
            return False

    if can_batch and total > 1:
        for batch in _group_same_size_batches(folder, missing, DEPTH_BATCH_SIZE):
            check_cancelled()
            if len(batch) > 1:
                if on_progress is not None:
                    on_progress(min(total, processed + 1), total)
                try:
                    done = estimate_stills_batch(batch, preset, services, runtime)
                    completed += len(done)
                    processed += len(batch)
                    continue
                except (H3Error, OSError, ValueError) as exc:
                    check_cancelled()
                    _LOG.warning("Depth Pro 2 batch failed (%s); retrying individually.", exc)
            for path in batch:
                estimate_one(path)
        return completed

    for name in missing:
        estimate_one(folder / name)
    return completed


_STATS_GRID = (128, 72)


@lru_cache(maxsize=256)
def _decoded_depth_grid(depth_path_str: str, mtime_ns: int, size_bytes: int, inv_min: float, inv_span: float):
    del mtime_ns, size_bytes
    with Image.open(depth_path_str) as d_img:
        depth_rgb = d_img.convert("RGB").resize(_STATS_GRID, Image.Resampling.NEAREST)
        try:
            import numpy as np

            arr = np.asarray(depth_rgb, dtype=np.uint16)
            q = (arr[..., 0] << 8) | arr[..., 1]
            inv = inv_min + (q.astype(np.float32) / 65535.0) * inv_span
            z = np.clip(1.0 / np.maximum(inv, 1e-4), 0.1, 150.0)
            sky = (arr[..., 2] >= 200) & (inv < 1e-3)
            return ("np", z, sky)
        except ImportError:
            d_pixels = getattr(depth_rgb, "get_flattened_data", depth_rgb.getdata)()
            z_list = []
            sky_list = []
            for r, g, b in d_pixels:
                q = (r << 8) | g
                inv = inv_min + (q / 65535.0) * inv_span
                z_list.append(min(150.0, max(0.1, 1.0 / max(inv, 1e-4))))
                sky_list.append(b >= 200 and inv < 1e-3)
            return ("py", tuple(z_list), tuple(sky_list))


@lru_cache(maxsize=2048)
def _cached_region_depth_stats(
    depth_path_str: str,
    depth_mtime_ns: int,
    depth_size: int,
    mask_path_str: str,
    mask_mtime_ns: int,
    mask_size: int,
    inv_min: float,
    inv_span: float,
    z_p25: float,
    z_p75: float,
) -> tuple[float, str] | None:
    del mask_mtime_ns, mask_size
    kind, z_grid, sky_grid = _decoded_depth_grid(depth_path_str, depth_mtime_ns, depth_size, inv_min, inv_span)
    with Image.open(mask_path_str) as m_img:
        alpha_chan = m_img.getchannel("A") if "A" in m_img.getbands() else m_img.convert("RGBA").getchannel("A")
        mask_alpha = alpha_chan.resize(_STATS_GRID, Image.Resampling.NEAREST)
        if kind == "np":
            import numpy as np

            fg = np.asarray(mask_alpha, dtype=np.uint8) >= 128
            if not fg.any():
                return None
            valid = fg & (~sky_grid)
            if valid.any():
                median_z = float(np.median(z_grid[valid]))
            else:
                median_z = 150.0
        else:
            alphas = getattr(mask_alpha, "get_flattened_data", mask_alpha.getdata)()
            samples = []
            sky_samples = []
            for z, is_sky, alpha in zip(z_grid, sky_grid, alphas):
                if alpha < 128:
                    continue
                if is_sky:
                    sky_samples.append(150.0)
                else:
                    samples.append(z)
            if not samples:
                samples = sky_samples
            if not samples:
                return None
            median_z = float(statistics.median(samples))

    if median_z <= z_p25 * 1.1:
        band = "foreground"
    elif median_z >= z_p75 * 0.9:
        band = "background"
    else:
        band = "midground"
    return (round(median_z, 2), band)


def _parse_depth_meta_params(meta: dict | None) -> tuple[float, float, float, float] | None:
    if not isinstance(meta, dict):
        return None
    try:
        inv_min = round(float(meta.get("inv_min", 0.0)), 6)
        inv_max = round(float(meta["inv_max"]), 6)
        z_p25 = round(float(meta.get("z_p25", 2.0)), 4)
        z_p75 = round(float(meta.get("z_p75", 10.0)), 4)
    except (KeyError, TypeError, ValueError):
        return None
    inv_span = round(inv_max - inv_min, 6)
    return (inv_min, inv_span, z_p25, z_p75) if inv_span > 0.0 else None


def region_depth_stats(
    folder: Path | str,
    depth_entry: dict | None,
    mask_filename: str | None,
) -> dict | None:
    """Compute a SAM region's median metric depth and band from cached RG8 depth PNG."""
    if not depth_entry or not mask_filename:
        return None
    folder = Path(folder)
    depth_path = folder / DEPTH_FOLDER / str(depth_entry.get("png") or "")
    mask_path = folder / ".effect-masks" / str(mask_filename)
    params = _parse_depth_meta_params(depth_entry.get("meta"))
    if params is None:
        return None
    inv_min, inv_span, z_p25, z_p75 = params
    try:
        d_stat = depth_path.stat()
        m_stat = mask_path.stat()
    except OSError:
        return None
    try:
        res = _cached_region_depth_stats(
            str(depth_path), d_stat.st_mtime_ns, d_stat.st_size,
            str(mask_path), m_stat.st_mtime_ns, m_stat.st_size,
            inv_min, inv_span, z_p25, z_p75,
        )
    except OSError:
        return None
    if res is None:
        return None
    return {"depth_m": res[0], "depth_band": res[1]}


_REGION_STATS_CACHE_FILE = "_region_stats_cache.json"
_REGION_STATS_CACHE_VERSION = 1
_DISK_STATS_CACHE: OrderedDict[str, tuple[int, int, dict[str, list]]] = OrderedDict()
_DISK_STATS_LOCK = Lock()
_DISK_STATS_WRITE_LOCK = Lock()
_DISK_STATS_LIMIT = 64


def _clear_region_stats_disk_cache() -> None:
    with _DISK_STATS_LOCK:
        _DISK_STATS_CACHE.clear()


def _store_disk_stats_cache(key: str, mtime_ns: int, size: int, entries: dict[str, list]) -> None:
    with _DISK_STATS_LOCK:
        _DISK_STATS_CACHE[key] = (mtime_ns, size, entries)
        _DISK_STATS_CACHE.move_to_end(key)
        while len(_DISK_STATS_CACHE) > _DISK_STATS_LIMIT:
            _DISK_STATS_CACHE.popitem(last=False)


def _load_region_stats_cache(cache_path: Path, *, exists_hint: bool | None = None) -> dict[str, list]:
    if exists_hint is False:
        return {}
    key = str(cache_path)
    try:
        st = cache_path.stat()
    except OSError:
        return {}
    with _DISK_STATS_LOCK:
        cached = _DISK_STATS_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            _DISK_STATS_CACHE.move_to_end(key)
            return cached[2]
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != _REGION_STATS_CACHE_VERSION:
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    _store_disk_stats_cache(key, st.st_mtime_ns, st.st_size, entries)
    return entries


def _save_region_stats_cache(cache_path: Path, entries: dict[str, list]) -> None:
    payload = json.dumps({"version": _REGION_STATS_CACHE_VERSION, "entries": entries}, separators=(",", ":"))
    tmp = cache_path.parent / f".{uuid4().hex[:8]}.stats.tmp"
    try:
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(cache_path)
        st = cache_path.stat()
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return
    _store_disk_stats_cache(str(cache_path), st.st_mtime_ns, st.st_size, entries)


def _merge_save_region_stats_cache(cache_path: Path, new_entries: dict[str, list]) -> None:
    if not new_entries:
        return
    with _DISK_STATS_WRITE_LOCK:
        latest = dict(_load_region_stats_cache(cache_path))
        latest.update(new_entries)
        _save_region_stats_cache(cache_path, latest)


def _stat_path_pair(path: Path) -> tuple[Path, tuple[int, int] | None]:
    try:
        st = path.stat()
        return path, (st.st_mtime_ns, st.st_size)
    except OSError:
        return path, None


def enrich_regions_depth_batch(
    folder: Path | str,
    shot_entries: list[tuple[dict | None, list[dict] | None]],
    *,
    depth_names: Collection[str] | None = None,
    mask_names: Collection[str] | None = None,
    max_workers: int = 12,
) -> list[list[dict] | None]:
    """Enrich many shots' SAM regions with metric depth stats using a persistent disk cache and parallel fallback."""
    if not any(depth_entry and regions for depth_entry, regions in shot_entries):
        return [regions for _, regions in shot_entries]

    root = Path(folder)
    depth_dir = root / DEPTH_FOLDER
    mask_dir = root / ".effect-masks"
    cache_path = depth_dir / _REGION_STATS_CACHE_FILE
    exists_hint = (_REGION_STATS_CACHE_FILE in depth_names) if depth_names is not None else None
    cache_entries = _load_region_stats_cache(cache_path, exists_hint=exists_hint)

    unique_paths: dict[Path, None] = {}
    parsed_shots: list[tuple[str, Path, float, float, float, float] | None] = []
    for depth_entry, regions in shot_entries:
        if not depth_entry or not regions:
            parsed_shots.append(None)
            continue
        depth_png = str(depth_entry.get("png") or "")
        if not depth_png or (depth_names is not None and depth_png not in depth_names):
            parsed_shots.append(None)
            continue
        params = _parse_depth_meta_params(depth_entry.get("meta"))
        if params is None:
            parsed_shots.append(None)
            continue
        inv_min, inv_span, z_p25, z_p75 = params
        depth_path = depth_dir / depth_png
        unique_paths[depth_path] = None
        for region in regions:
            mask_file = region.get("mask")
            if isinstance(mask_file, str) and mask_file and (mask_names is None or mask_file in mask_names):
                unique_paths[mask_dir / mask_file] = None
        parsed_shots.append((depth_png, depth_path, inv_min, inv_span, z_p25, z_p75))

    if not unique_paths:
        return [regions for _, regions in shot_entries]

    targets = list(unique_paths)
    stats_map: dict[Path, tuple[int, int]] = {}
    if len(targets) > 8 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(targets))) as pool:
            for path, info in pool.map(_stat_path_pair, targets):
                if info is not None:
                    stats_map[path] = info
    else:
        for path in targets:
            _, info = _stat_path_pair(path)
            if info is not None:
                stats_map[path] = info

    resolved: dict[tuple[int, int], dict] = {}
    misses_by_depth: dict[str, list[tuple[int, int, str, list, str, int, int, str, int, int, float, float, float, float]]] = {}

    for shot_idx, ((_, regions), parsed) in enumerate(zip(shot_entries, parsed_shots)):
        if parsed is None or not regions:
            continue
        depth_png, depth_path, inv_min, inv_span, z_p25, z_p75 = parsed
        d_stat = stats_map.get(depth_path)
        if d_stat is None:
            continue
        depth_path_str = str(depth_path)
        for reg_idx, region in enumerate(regions):
            mask_file = region.get("mask")
            if not isinstance(mask_file, str) or not mask_file:
                continue
            mask_path = mask_dir / mask_file
            m_stat = stats_map.get(mask_path)
            if m_stat is None:
                continue
            sig = [d_stat[0], d_stat[1], m_stat[0], m_stat[1], inv_min, inv_span, z_p25, z_p75]
            cache_key = f"{depth_png}|{mask_file}"
            cached = cache_entries.get(cache_key)
            if isinstance(cached, list) and len(cached) == 10 and cached[:8] == sig:
                if cached[8] is not None and cached[9] is not None:
                    resolved[(shot_idx, reg_idx)] = {"depth_m": cached[8], "depth_band": cached[9]}
                continue
            misses_by_depth.setdefault(depth_path_str, []).append((
                shot_idx, reg_idx, cache_key, sig,
                depth_path_str, d_stat[0], d_stat[1],
                str(mask_path), m_stat[0], m_stat[1],
                inv_min, inv_span, z_p25, z_p75,
            ))

    if misses_by_depth:
        def _compute_group(group):
            out = []
            for item in group:
                (
                    shot_idx, reg_idx, cache_key, sig,
                    depth_path_str, d_mtime_ns, d_size,
                    mask_path_str, m_mtime_ns, m_size,
                    inv_min, inv_span, z_p25, z_p75,
                ) = item
                try:
                    res = _cached_region_depth_stats(
                        depth_path_str, d_mtime_ns, d_size,
                        mask_path_str, m_mtime_ns, m_size,
                        inv_min, inv_span, z_p25, z_p75,
                    )
                    errored = False
                except OSError:
                    res = None
                    errored = True
                out.append((shot_idx, reg_idx, cache_key, sig, res, errored))
            return out

        groups = list(misses_by_depth.values())
        new_entries: dict[str, list] = {}
        if len(groups) > 1 and max_workers > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(groups))) as pool:
                computed_groups = list(pool.map(_compute_group, groups))
        else:
            computed_groups = [_compute_group(group) for group in groups]
        for group_res in computed_groups:
            for shot_idx, reg_idx, cache_key, sig, res, errored in group_res:
                if errored:
                    continue
                if res is not None:
                    resolved[(shot_idx, reg_idx)] = {"depth_m": res[0], "depth_band": res[1]}
                    new_entries[cache_key] = [*sig, res[0], res[1]]
                else:
                    new_entries[cache_key] = [*sig, None, None]
        _merge_save_region_stats_cache(cache_path, new_entries)

    output: list[list[dict] | None] = []
    for shot_idx, (_, regions) in enumerate(shot_entries):
        if regions is None:
            output.append(None)
            continue
        enriched = []
        for reg_idx, region in enumerate(regions):
            stats = resolved.get((shot_idx, reg_idx))
            enriched.append({**region, **stats} if stats else region)
        output.append(enriched)
    return output


_DEPTH_VIS_PALETTE = (
    (13, 8, 41),
    (92, 26, 122),
    (184, 55, 90),
    (240, 124, 46),
    (252, 242, 156),
)
_SKY_VIS_RGB = (8, 18, 52)


@lru_cache(maxsize=1)
def _depth_vis_lut() -> tuple[tuple[int, int, int], ...]:
    max_idx = len(_DEPTH_VIS_PALETTE) - 1
    entries = []
    for step in range(1024):
        u = step / 1023.0
        t = (u ** 0.7) * max_idx
        lo = min(max_idx - 1, int(t))
        f = t - lo
        a = _DEPTH_VIS_PALETTE[lo]
        b = _DEPTH_VIS_PALETTE[lo + 1]
        entries.append((
            round(a[0] + (b[0] - a[0]) * f),
            round(a[1] + (b[1] - a[1]) * f),
            round(a[2] + (b[2] - a[2]) * f),
        ))
    return tuple(entries)


@lru_cache(maxsize=1)
def _depth_vis_lut_np():
    import numpy as np

    return np.asarray(_depth_vis_lut(), dtype=np.uint8)


def render_depth_preview(
    folder: Path | str,
    depth_entry: dict | None,
    out_path: Path | str,
    *,
    max_side: int = 1024,
) -> Path | None:
    """Render a false-color depth visualization PNG (near=warm yellow, far/sky=dark indigo) for VLMs."""
    if not depth_entry or not depth_entry.get("png"):
        return None
    src_path = Path(folder) / DEPTH_FOLDER / str(depth_entry["png"])
    if not src_path.is_file():
        return None
    try:
        with Image.open(src_path) as d_img:
            packed = d_img.convert("RGB")
            width, height = packed.size
            if width <= 0 or height <= 0:
                return None
            # Downscale packed RG8 depth with NEAREST before colorizing to preserve 16-bit codes and avoid full-res LUT work.
            longest = max(width, height)
            if max_side > 0 and longest > max_side:
                scale = max_side / float(longest)
                width, height = max(1, round(width * scale)), max(1, round(height * scale))
                packed = packed.resize((width, height), Image.Resampling.NEAREST)
            try:
                import numpy as np

                arr = np.asarray(packed, dtype=np.uint16)
                q = (arr[..., 0] << 8) | arr[..., 1]
                vis_arr = _depth_vis_lut_np()[q >> 6]
                sky = (arr[..., 2] >= 200) & (q < 655)
                if sky.any():
                    vis_arr = vis_arr.copy()
                    vis_arr[sky] = _SKY_VIS_RGB
                vis = Image.fromarray(vis_arr, mode="RGB")
            except ImportError:
                lut = _depth_vis_lut()
                raw_pixels = getattr(packed, "get_flattened_data", packed.getdata)()
                colorized = [
                    _SKY_VIS_RGB if (b >= 200 and ((r << 8) | g) < 655) else lut[((r << 8) | g) >> 6]
                    for r, g, b in raw_pixels
                ]
                vis = Image.new("RGB", (width, height))
                vis.putdata(colorized)
    except OSError:
        return None

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    vis.save(dest, format="PNG")
    return dest
