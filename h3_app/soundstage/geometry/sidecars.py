"""Shared ComfyUI sidecar batching, manifest lookup, and atomic commit helpers for Sound Stage."""

from __future__ import annotations

import base64
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
import json
import logging
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import threading
from uuid import uuid4

from PIL import Image

from h3_app.soundstage.effect_cache import dir_file_names, manifest_candidates
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_app.jobs import check_cancelled


def load_png_manifest(
    json_path: Path,
    *,
    known_files: Collection[str] | None = None,
    validate_meta: Callable[[dict], bool] | None = None,
) -> dict | None:
    """Load a sidecar JSON manifest and verify its companion PNG exists."""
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
    if validate_meta is not None and not validate_meta(meta):
        return None
    return {"png": png_name, "meta": meta}


def read_sidecar_manifest(
    directory: Path,
    image: str,
    exact_json: Path,
    suffix: str,
    *,
    exact: bool = False,
    dir_names: Collection[str] | None = None,
    validate_meta: Callable[[dict], bool] | None = None,
) -> dict | None:
    """Read the exact or newest fallback sidecar manifest for ``image``."""
    for path in manifest_candidates(
        directory,
        image,
        exact_json,
        suffix,
        exact=exact,
        dir_names=dir_names,
    ):
        if (loaded := load_png_manifest(path, known_files=dir_names, validate_meta=validate_meta)) is not None:
            return loaded
    return None


def missing_sidecar_stills(
    folder: Path | str,
    sidecar_folder: str,
    images,
    key: str,
    kind_ext: str,
    read_exact_fn: Callable[[Path, str, Collection[str]], dict | None],
    *,
    image_names: Collection[str] | None = None,
    sidecar_names: Collection[str] | None = None,
    known_files: dict[str, str] | None = None,
) -> list[str]:
    """Return deduplicated existing image filenames that lack exact sidecar artifacts."""
    root = Path(folder)
    unique = list(dict.fromkeys(str(name) for name in images if name))
    if not unique:
        return []
    if image_names is None:
        image_names = dir_file_names(root)
    if sidecar_names is None:
        sidecar_names = dir_file_names(root / sidecar_folder)
    missing: list[str] = []
    for name in unique:
        if name not in image_names:
            continue
        exact_png_name = f"{name}.{key}.{kind_ext}.png"
        if known_files and known_files.get(name) == exact_png_name and exact_png_name in sidecar_names:
            continue
        if read_exact_fn(root, name, sidecar_names) is None:
            missing.append(name)
    return missing


def group_same_size_batches(folder: Path, names: list[str], batch_size: int) -> list[list[Path]]:
    """Group still filenames by pixel dimensions so ComfyUI ImageBatch can run in one pass."""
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


def h3_serve_geometry_enabled(
    runtime,
    *,
    kind: str,
    model_path: Path,
    options: dict | None = None,
) -> bool:
    """Return True when `h3-serve` can run geometry (`depth_pro2` or `moge3`) for `model_path`."""
    if os.environ.get("H3_SERVE_GEOMETRY", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if runtime is None or getattr(runtime, "comfy_dir", None) is None or getattr(runtime, "script_dir", None) is None:
        return False
    from h3_app.serve.client import H3ServeSettings
    from h3_gpu import supports_local_gpu

    cfg = H3ServeSettings.from_environment(runtime)
    if cfg.endpoint_url:
        return True
    if not supports_local_gpu("soundstage_geometry"):
        return False
    if not model_path.is_file():
        return False
    if kind == "depth_pro2":
        focal_p = Path((options or {}).get("focal_path") or (model_path.parent / "depthpro2_focal.safetensors"))
        if not focal_p.is_file():
            return False
    return True


def try_run_h3_serve_geometry(
    paths: list[Path],
    target_groups: dict[str, tuple[list[tuple[Path, Path]], str]],
    *,
    kind: str,
    preset: str,
    model_id: str,
    model_path: Path,
    outputs: str,
    label: str,
    services,
    runtime,
    options: dict | None = None,
    estimated_footprint_mib: float = 2048.0,
) -> dict[str, list[dict]] | None:
    """Run Depth Pro 2 or MoGe-3 natively on `h3-serve` (`/v1/vision/geometry`) and atomically commit sidecars.

    Returns `None` when `h3-serve` geometry is disabled or local weights are not present (allowing callers
    to fall back cleanly to the ComfyUI node path).
    """
    if not paths or not target_groups:
        return {key: [] for key in target_groups}
    if not h3_serve_geometry_enabled(runtime, kind=kind, model_path=model_path, options=options):
        return None
    from h3_app.serve.client import shared_h3_serve

    for targets, _noun in target_groups.values():
        targets[0][0].parent.mkdir(parents=True, exist_ok=True)

    free_gpu = getattr(getattr(services, "execution", None), "free_memory", None)
    mgr = shared_h3_serve(runtime)
    mgr.ensure_model_ready(
        model_id=model_id,
        kind=kind,
        model_path=model_path,
        estimated_footprint_mib=estimated_footprint_mib,
        free_gpu=free_gpu,
        options=dict(options or {}),
        require_triton=False,
    )

    def _encode_img(p: Path) -> dict[str, str]:
        return {"image": base64.b64encode(p.read_bytes()).decode("ascii")}

    if len(paths) >= 4:
        with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
            images_payload = list(pool.map(_encode_img, paths))
    else:
        images_payload = [_encode_img(p) for p in paths]

    check_cancelled()
    resp = mgr.post_json(
        "/v1/vision/geometry",
        {
            "model": model_id,
            "images": images_payload,
            "outputs": outputs,
            "preset": preset,
        },
        timeout=getattr(runtime, "generation_timeout", 600),
    )
    if int(resp.status_code) >= 400:
        raise H3Error(f"h3-serve {label} failed (HTTP {resp.status_code}): {resp.text[:400]}")
    data = resp.json()
    check_cancelled()

    results: dict[str, list[dict]] = {}
    for output_key, (targets, noun) in target_groups.items():
        entries = data.get(output_key) or []
        if len(entries) != len(paths):
            raise H3Error(f"{label} batch {noun} output count did not match requested stills.")
        committed: list[dict] = []
        with TemporaryDirectory(dir=targets[0][0].parent) as temporary:
            scratch = Path(temporary)

            def _stage_one(pair):
                entry, (png_target, json_target) = pair
                b64_png = entry.get("png_base64")
                meta = entry.get("meta")
                if not isinstance(b64_png, str) or not b64_png or not isinstance(meta, dict):
                    raise H3Error(f"{label} output files were incomplete.")
                stored_meta = {**meta, "png": png_target.name}
                tmp_png = scratch / png_target.name
                tmp_json = scratch / json_target.name
                tmp_png.write_bytes(base64.b64decode(b64_png))
                tmp_json.write_text(json.dumps(stored_meta, ensure_ascii=False), encoding="utf-8")
                return (tmp_png, png_target, tmp_json, json_target, stored_meta)

            pairs = list(zip(entries, targets, strict=True))
            if len(pairs) >= 4:
                with ThreadPoolExecutor(max_workers=min(8, len(pairs))) as pool:
                    staged_commits = list(pool.map(_stage_one, pairs))
            else:
                staged_commits = [_stage_one(p) for p in pairs]
            for tmp_png, png_target, tmp_json, json_target, stored_meta in staged_commits:
                tmp_png.replace(png_target)
                tmp_json.replace(json_target)
                committed.append({"png": png_target.name, "meta": stored_meta})
        results[output_key] = committed
    return results


def try_run_moge3_h3_serve(
    paths: list[Path],
    target_groups: dict[str, tuple[list[tuple[Path, Path]], str]],
    *,
    preset: str,
    model_filename: str,
    outputs: str,
    services,
    runtime,
) -> dict[str, list[dict]] | None:
    comfy_dir = getattr(runtime, "comfy_dir", None)
    if comfy_dir is None:
        return None
    return try_run_h3_serve_geometry(
        paths,
        target_groups,
        kind="moge3",
        preset=preset,
        model_id=f"moge3:{preset}",
        model_path=Path(comfy_dir) / "models" / "moge_3" / model_filename,
        outputs=outputs,
        label="MoGe-3",
        services=services,
        runtime=runtime,
        options={"preset": preset},
        estimated_footprint_mib=2.2 * 1024.0,
    )


def try_run_depth_pro2_h3_serve(
    paths: list[Path],
    targets: list[tuple[Path, Path]],
    *,
    preset: str,
    model_filename: str,
    focal_filename: str,
    services,
    runtime,
) -> list[dict] | None:
    comfy_dir = getattr(runtime, "comfy_dir", None)
    if comfy_dir is None:
        return None
    dp_dir = Path(comfy_dir) / "models" / "depth_pro_2"
    served = try_run_h3_serve_geometry(
        paths,
        {"depth_maps": (targets, "depth")},
        kind="depth_pro2",
        preset=preset,
        model_id=f"depthpro2:{preset}",
        model_path=dp_dir / model_filename,
        outputs="depth",
        label="Depth Pro 2",
        services=services,
        runtime=runtime,
        options={"preset": preset, "focal_path": str(dp_dir / focal_filename)},
        estimated_footprint_mib=1.6 * 1024.0,
    )
    return served["depth_maps"] if served is not None else None


def run_multi_sidecar_graph(
    paths: list[Path],
    target_groups: dict[str, tuple[list[tuple[Path, Path]], str]],
    *,
    stage_bucket: str,
    file_stem: str,
    node_type: str,
    node_kwargs: dict,
    label: str,
    services,
    runtime,
) -> dict[str, list[dict]]:
    """Execute one ComfyUI sidecar node for 1..N same-size stills and atomically commit one or more PNG+JSON streams."""
    if not paths or not target_groups:
        return {key: [] for key in target_groups}
    for targets, _noun in target_groups.values():
        targets[0][0].parent.mkdir(parents=True, exist_ok=True)
    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / stage_bucket / client
    staged = [services.media.stage_file(str(p), stage_bucket, reuse=True) for p in paths]

    graph = Graph()
    image_node = graph.add("LoadImage", image=staged[0])
    for staged_img in staged[1:]:
        nxt = graph.add("LoadImage", image=staged_img)
        image_node = graph.add("ImageBatch", image1=Graph.out(image_node), image2=Graph.out(nxt))
    node = graph.add(
        node_type,
        image=Graph.out(image_node),
        filename_prefix=f"h3/{stage_bucket}/{client}/{file_stem}",
        **node_kwargs,
    )

    try:
        prompt = services.execution.submit_prompt(graph.nodes, client)
        for _ in services.execution.poll_comfy_progress(prompt, graph.nodes):
            check_cancelled()
        history = services.execution.wait_for_history(prompt)
        node_outputs = history.get("outputs", {}).get(node) or {}
        validated: dict[str, list[dict]] = {}
        for output_key, (targets, noun) in target_groups.items():
            entries = node_outputs.get(output_key, [])
            if len(paths) == 1:
                if not entries:
                    raise H3Error(f"{label} produced no {noun} output for this still.")
                entries = entries[:1]
            elif len(entries) != len(paths):
                raise H3Error(f"{label} batch output count did not match requested stills.")
            validated[output_key] = entries
        check_cancelled()
        results: dict[str, list[dict]] = {}
        for output_key, (targets, _noun) in target_groups.items():
            entries = validated[output_key]
            committed = []
            with TemporaryDirectory(dir=targets[0][0].parent) as temporary:
                scratch = Path(temporary)
                staged_commits = []
                for entry, (png_target, json_target) in zip(entries, targets, strict=True):
                    src_png = output_folder / Path(entry["filename"]).name
                    meta = entry.get("meta")
                    if not src_png.is_file() or not isinstance(meta, dict):
                        raise H3Error(f"{label} output files were incomplete.")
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
            results[output_key] = committed
        return results
    finally:
        if output_folder.is_dir():
            for asset in output_folder.glob("*.png"):
                asset.unlink(missing_ok=True)
            try:
                output_folder.rmdir()
            except OSError:
                pass


def run_sidecar_graph(
    paths: list[Path],
    targets: list[tuple[Path, Path]],
    *,
    stage_bucket: str,
    file_stem: str,
    node_type: str,
    node_kwargs: dict,
    output_key: str,
    label: str,
    noun: str,
    services,
    runtime,
) -> list[dict]:
    """Execute a ComfyUI sidecar estimation node for 1..N same-size stills and atomically commit PNG + JSON."""
    if not paths:
        return []
    return run_multi_sidecar_graph(
        paths,
        {output_key: (targets, noun)},
        stage_bucket=stage_bucket,
        file_stem=file_stem,
        node_type=node_type,
        node_kwargs=node_kwargs,
        label=label,
        services=services,
        runtime=runtime,
    )[output_key]


def ensure_sidecar_stills(
    folder: Path,
    missing: list[str],
    *,
    batch_size: int,
    label: str,
    skip_label: str,
    prepare_fn: Callable[[], None],
    estimate_one_fn: Callable[[Path], dict],
    estimate_batch_fn: Callable[[list[Path]], list[dict]],
    services,
    on_progress=None,
    logger: logging.Logger | None = None,
    force_batch: bool = False,
    parallel_batches: int = 1,
) -> int:
    """Backfill missing sidecar artifacts using same-size GPU batching with optional parallel batch pipelining."""
    log = logger or logging.getLogger(__name__)
    if not missing:
        return 0
    try:
        prepare_fn()
    except (H3Error, OSError) as exc:
        check_cancelled()
        log.warning("Skipping %s: %s", skip_label, exc)
        return 0

    if force_batch:
        can_batch = True
    else:
        try:
            info = services.execution.object_info()
            can_batch = isinstance(info, (dict, set, frozenset, list, tuple)) and "ImageBatch" in info
        except Exception:
            can_batch = False

    completed = 0
    processed = 0
    total = len(missing)
    state_lock = threading.Lock()

    def _report_progress(delta_processed: int = 0, delta_completed: int = 0) -> None:
        nonlocal completed, processed
        with state_lock:
            processed += delta_processed
            completed += delta_completed
            cur = min(total, processed)
        if on_progress is not None:
            on_progress(cur, total)

    def estimate_one(path: Path) -> bool:
        check_cancelled()
        _report_progress(delta_processed=1)
        try:
            estimate_one_fn(path)
            with state_lock:
                nonlocal completed
                completed += 1
            return True
        except (H3Error, OSError, ValueError) as exc:
            check_cancelled()
            log.warning("%s failed for %s: %s", label, path.name, exc)
            return False

    def _run_batch(batch: list[Path]) -> None:
        check_cancelled()
        if len(batch) > 1:
            if on_progress is not None:
                with state_lock:
                    cur = min(total, processed + 1)
                on_progress(cur, total)
            try:
                done = estimate_batch_fn(batch)
                _report_progress(delta_processed=len(batch), delta_completed=len(done))
                return
            except (H3Error, OSError, ValueError) as exc:
                check_cancelled()
                log.warning("%s batch failed (%s); retrying individually.", label, exc)
        for path in batch:
            estimate_one(path)

    if can_batch and total > 1:
        batches = group_same_size_batches(folder, missing, batch_size)
        workers = max(1, min(int(parallel_batches), len(batches)))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-sidecar-batch") as pool:
                futures = [pool.submit(copy_context().run, _run_batch, batch) for batch in batches]
                pending = set(futures)
                while pending:
                    check_cancelled()
                    done_set, pending = wait(pending, timeout=0.25)
                    for fut in done_set:
                        fut.result()
        else:
            for batch in batches:
                _run_batch(batch)
        return completed

    for name in missing:
        estimate_one(folder / name)
    return completed
