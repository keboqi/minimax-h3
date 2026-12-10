"""Estimate, cache, and inspect MoGe-2 view-space surface normal maps for Sound Stage stills."""

from __future__ import annotations

from collections.abc import Collection
import json
import logging
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote
from uuid import uuid4

from PIL import Image

from h3_app.drama3.effect_cache import dir_file_names, manifest_candidates
from h3_app.drama3.effect_enhancement import revision
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_app.jobs import check_cancelled
from h3_models import (
    DEFAULT_SOUNDSTAGE_NORMAL_MODEL,
    MODEL_SPECS,
    SOUNDSTAGE_NORMAL_MODEL_KEYS,
    SOUNDSTAGE_NORMAL_MODEL_OFF,
)

NORMAL_NODE = "H3EstimateMoGe2Normal"
NORMAL_FOLDER = ".effect-normals"
NORMAL_BATCH_SIZE = 8
_LOG = logging.getLogger(__name__)
_NORMAL_CACHE_VERSION = 2


def normalize_normal_model(value: str | None) -> str:
    if value == SOUNDSTAGE_NORMAL_MODEL_OFF:
        return SOUNDSTAGE_NORMAL_MODEL_OFF
    return value if value in SOUNDSTAGE_NORMAL_MODEL_KEYS else DEFAULT_SOUNDSTAGE_NORMAL_MODEL


def is_enabled(normal_model: str | None) -> bool:
    return normalize_normal_model(normal_model) in SOUNDSTAGE_NORMAL_MODEL_KEYS


def normal_key(normal_model: str | None = None) -> str:
    preset = normalize_normal_model(normal_model)
    model_key = SOUNDSTAGE_NORMAL_MODEL_KEYS.get(preset)
    if not model_key:
        return ""
    return revision([
        MODEL_SPECS[model_key].expected_sha256,
        _NORMAL_CACHE_VERSION,
    ])[:16]


def artifact_paths(folder: Path | str, image: str, normal_model: str | None = None) -> tuple[Path, Path]:
    key = normal_key(normal_model)
    if not key:
        raise ValueError("Cannot build normal artifact paths when normal estimation is disabled.")
    base = Path(folder) / NORMAL_FOLDER
    return base / f"{image}.{key}.normal.png", base / f"{image}.{key}.normal.json"


def _load_normal(json_path: Path, *, known_files: Collection[str] | None = None) -> dict | None:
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
    return {"png": png_name, "meta": meta}


def read_normal(
    folder: Path | str,
    image: str,
    normal_model: str | None = None,
    *,
    exact: bool = False,
    dir_names: Collection[str] | None = None,
) -> dict | None:
    preset = normalize_normal_model(normal_model)
    if preset == SOUNDSTAGE_NORMAL_MODEL_OFF:
        return None
    _, exact_json = artifact_paths(folder, image, preset)
    for path in manifest_candidates(
        Path(folder) / NORMAL_FOLDER,
        image,
        exact_json,
        ".normal.json",
        exact=exact,
        dir_names=dir_names,
    ):
        if (loaded := _load_normal(path, known_files=dir_names)) is not None:
            return loaded
    return None


def normal_url(project: str, filename: str) -> str:
    return f"/soundstage/api/video/effect-normal?name={quote(project)}&file={quote(filename)}"


def prepare(services, normal_model: str | None = None) -> None:
    preset = normalize_normal_model(normal_model)
    model_key = SOUNDSTAGE_NORMAL_MODEL_KEYS.get(preset)
    if not model_key:
        return
    if NORMAL_NODE not in services.execution.object_info():
        raise H3Error(f"Update ComfyUI and the bundled H3 nodes for MoGe-2 ({NORMAL_NODE} missing).")
    services.models.ensure_model_keys((model_key,))


def _estimate_stills_graph(paths: list[Path], normal_model: str, services, runtime) -> list[dict]:
    """Run MoGe-2 normal estimation for one or more same-size stills and atomically commit PNG + JSON."""
    if not paths:
        return []
    preset = normalize_normal_model(normal_model)
    model_key = SOUNDSTAGE_NORMAL_MODEL_KEYS.get(preset)
    if not model_key:
        return []
    paths = [Path(p) for p in paths]
    folder = paths[0].parent
    targets = [artifact_paths(folder, p.name, preset) for p in paths]
    targets[0][0].parent.mkdir(parents=True, exist_ok=True)
    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / "soundstage_normal" / client
    staged = [services.media.stage_file(str(p), "soundstage_normal", reuse=True) for p in paths]

    graph = Graph()
    image_node = graph.add("LoadImage", image=staged[0])
    for staged_img in staged[1:]:
        nxt = graph.add("LoadImage", image=staged_img)
        image_node = graph.add("ImageBatch", image1=Graph.out(image_node), image2=Graph.out(nxt))
    node = graph.add(
        NORMAL_NODE,
        image=Graph.out(image_node),
        preset=preset,
        model_name=MODEL_SPECS[model_key].local_name,
        filename_prefix=f"h3/soundstage_normal/{client}/normal",
    )

    try:
        prompt = services.execution.submit_prompt(graph.nodes, client)
        for _ in services.execution.poll_comfy_progress(prompt, graph.nodes):
            check_cancelled()
        history = services.execution.wait_for_history(prompt)
        entries = (history.get("outputs", {}).get(node) or {}).get("normal_maps", [])
        if len(paths) == 1:
            if not entries:
                raise H3Error("MoGe-2 produced no normal output for this still.")
            entries = entries[:1]
        elif len(entries) != len(paths):
            raise H3Error("MoGe-2 batch output count did not match requested stills.")
        check_cancelled()
        committed = []
        with TemporaryDirectory(dir=targets[0][0].parent) as temporary:
            scratch = Path(temporary)
            staged_commits = []
            for entry, (png_target, json_target) in zip(entries, targets, strict=True):
                src_png = output_folder / Path(entry["filename"]).name
                meta = entry.get("meta")
                if not src_png.is_file() or not isinstance(meta, dict):
                    raise H3Error("MoGe-2 output files were incomplete.")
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


def estimate_still(path: Path, normal_model: str, services, runtime) -> dict:
    """Estimate and atomically commit a still's RGB8 view-space normal PNG and JSON."""
    return _estimate_stills_graph([Path(path)], normal_model, services, runtime)[0]


def estimate_stills_batch(paths: list[Path], normal_model: str, services, runtime) -> list[dict]:
    """Estimate and commit up to ``NORMAL_BATCH_SIZE`` same-size stills in one GPU pass."""
    if not paths:
        return []
    if len(paths) == 1:
        return [estimate_still(paths[0], normal_model, services, runtime)]
    return _estimate_stills_graph(paths, normal_model, services, runtime)


def missing_stills(
    folder: Path | str,
    images,
    normal_model: str | None,
    *,
    image_names: Collection[str] | None = None,
    normal_names: Collection[str] | None = None,
    known_normal_files: dict[str, str] | None = None,
) -> list[str]:
    """Return deduplicated existing image filenames that lack exact normal artifacts."""
    preset = normalize_normal_model(normal_model)
    if preset == SOUNDSTAGE_NORMAL_MODEL_OFF:
        return []
    root = Path(folder)
    unique = list(dict.fromkeys(str(name) for name in images if name))
    if not unique:
        return []
    if image_names is None:
        image_names = dir_file_names(root)
    if normal_names is None:
        normal_names = dir_file_names(root / NORMAL_FOLDER)
    key = normal_key(preset)
    missing: list[str] = []
    for name in unique:
        if name not in image_names:
            continue
        exact_png_name = f"{name}.{key}.normal.png"
        if known_normal_files and known_normal_files.get(name) == exact_png_name and exact_png_name in normal_names:
            continue
        if read_normal(root, name, preset, exact=True, dir_names=normal_names) is None:
            missing.append(name)
    return missing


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


def ensure_stills_normal(
    folder: Path | str,
    images,
    normal_model: str | None,
    services,
    runtime,
    *,
    on_progress=None,
) -> int:
    """Backfill MoGe-2 surface normal maps for any stills missing exact artifacts."""
    if services is None:
        return 0
    preset = normalize_normal_model(normal_model)
    if preset == SOUNDSTAGE_NORMAL_MODEL_OFF:
        return 0
    folder = Path(folder)
    missing = missing_stills(folder, images, preset)
    if not missing:
        return 0
    try:
        prepare(services, preset)
    except (H3Error, OSError) as exc:
        check_cancelled()
        _LOG.warning("Skipping Soundstage MoGe-2 normal estimation: %s", exc)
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
            _LOG.warning("MoGe-2 normal estimation failed for %s: %s", path.name, exc)
            return False

    if can_batch and total > 1:
        for batch in _group_same_size_batches(folder, missing, NORMAL_BATCH_SIZE):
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
                    _LOG.warning("MoGe-2 batch failed (%s); retrying individually.", exc)
            for path in batch:
                estimate_one(path)
        return completed

    for name in missing:
        estimate_one(folder / name)
    return completed
