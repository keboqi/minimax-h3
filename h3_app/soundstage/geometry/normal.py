"""Estimate, cache, and inspect MoGe-3 view-space surface normal maps for Sound Stage stills."""

from __future__ import annotations

from collections.abc import Collection
import logging
from pathlib import Path
from urllib.parse import quote

from h3_app.soundstage.effect_enhancement import revision
from h3_app.errors import H3Error
from h3_models import (
    DEFAULT_SOUNDSTAGE_NORMAL_MODEL,
    MODEL_SPECS,
    SOUNDSTAGE_MOGE3_MODEL,
    SOUNDSTAGE_NORMAL_MODEL_KEYS,
    SOUNDSTAGE_NORMAL_MODEL_OFF,
)
from .sidecars import (
    ensure_sidecar_stills,
    h3_serve_geometry_enabled,
    missing_sidecar_stills,
    read_sidecar_manifest,
    run_sidecar_graph,
    try_run_moge3_h3_serve,
)

NORMAL_NODE = "H3EstimateMoGe3"
NORMAL_FOLDER = ".effect-normals"
NORMAL_BATCH_SIZE = 8
_LOG = logging.getLogger(__name__)
_NORMAL_CACHE_VERSION = 2
_LEGACY_NORMAL_MODEL_ALIASES = {
    "moge2-vitl": SOUNDSTAGE_MOGE3_MODEL,
}


def normalize_normal_model(value: str | None) -> str:
    if value == SOUNDSTAGE_NORMAL_MODEL_OFF:
        return SOUNDSTAGE_NORMAL_MODEL_OFF
    if value in _LEGACY_NORMAL_MODEL_ALIASES:
        return _LEGACY_NORMAL_MODEL_ALIASES[value]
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
    return read_sidecar_manifest(
        Path(folder) / NORMAL_FOLDER,
        image,
        exact_json,
        ".normal.json",
        exact=exact,
        dir_names=dir_names,
    )


def normal_url(project: str, filename: str) -> str:
    return f"/soundstage/api/video/effect-normal?name={quote(project)}&file={quote(filename)}"


def _h3_serve_normal_ready(preset: str, runtime) -> bool:
    comfy_dir = getattr(runtime, "comfy_dir", None)
    model_key = SOUNDSTAGE_NORMAL_MODEL_KEYS.get(preset)
    if comfy_dir is None or not model_key:
        return False
    return h3_serve_geometry_enabled(
        runtime,
        kind="moge3",
        model_path=Path(comfy_dir) / "models" / "moge_3" / MODEL_SPECS[model_key].local_name,
        options={"preset": preset},
    )


def prepare(services, normal_model: str | None = None, *, runtime=None) -> None:
    preset = normalize_normal_model(normal_model)
    model_key = SOUNDSTAGE_NORMAL_MODEL_KEYS.get(preset)
    if not model_key:
        return
    if _h3_serve_normal_ready(preset, runtime):
        services.models.ensure_model_keys((model_key,))
        return
    if NORMAL_NODE not in services.execution.object_info():
        raise H3Error(f"Update ComfyUI and the bundled H3 nodes for MoGe-3 ({NORMAL_NODE} missing).")
    services.models.ensure_model_keys((model_key,))


def _estimate_stills_graph(paths: list[Path], normal_model: str, services, runtime) -> list[dict]:
    """Run MoGe-3 normal estimation for one or more same-size stills and atomically commit PNG + JSON."""
    if not paths:
        return []
    preset = normalize_normal_model(normal_model)
    model_key = SOUNDSTAGE_NORMAL_MODEL_KEYS.get(preset)
    if not model_key:
        return []
    paths = [Path(p) for p in paths]
    folder = paths[0].parent
    targets = [artifact_paths(folder, p.name, preset) for p in paths]
    served = try_run_moge3_h3_serve(
        paths,
        {"normal_maps": (targets, "normal")},
        preset=preset,
        model_filename=MODEL_SPECS[model_key].local_name,
        outputs="normal",
        services=services,
        runtime=runtime,
    )
    if served is not None:
        return served["normal_maps"]
    return run_sidecar_graph(
        paths,
        targets,
        stage_bucket="soundstage_normal",
        file_stem="normal",
        node_type=NORMAL_NODE,
        node_kwargs={
            "preset": preset,
            "model_name": MODEL_SPECS[model_key].local_name,
            "outputs": "normal",
        },
        output_key="normal_maps",
        label="MoGe-3",
        noun="normal",
        services=services,
        runtime=runtime,
    )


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
    return missing_sidecar_stills(
        folder,
        NORMAL_FOLDER,
        images,
        normal_key(preset),
        "normal",
        lambda root, name, names: read_normal(root, name, preset, exact=True, dir_names=names),
        image_names=image_names,
        sidecar_names=normal_names,
        known_files=known_normal_files,
    )


def ensure_stills_normal(
    folder: Path | str,
    images,
    normal_model: str | None,
    services,
    runtime,
    *,
    on_progress=None,
) -> int:
    """Backfill MoGe-3 surface normal maps for any stills missing exact artifacts."""
    if services is None:
        return 0
    preset = normalize_normal_model(normal_model)
    if preset == SOUNDSTAGE_NORMAL_MODEL_OFF:
        return 0
    root = Path(folder)
    missing = missing_stills(root, images, preset)
    use_h3_serve = _h3_serve_normal_ready(preset, runtime)
    return ensure_sidecar_stills(
        root,
        missing,
        batch_size=NORMAL_BATCH_SIZE,
        label="MoGe-3 normal estimation",
        skip_label="Soundstage MoGe-3 normal estimation",
        prepare_fn=lambda: prepare(services, preset, runtime=runtime),
        estimate_one_fn=lambda path: estimate_still(path, preset, services, runtime),
        estimate_batch_fn=lambda batch: estimate_stills_batch(batch, preset, services, runtime),
        services=services,
        on_progress=on_progress,
        logger=_LOG,
        force_batch=use_h3_serve,
        parallel_batches=2 if use_h3_serve else 1,
    )
