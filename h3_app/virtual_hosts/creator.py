"""Create `.bcpuppet` virtual host packages using Ideogram 4.6 Dev (T2I/I2I base + pixel-aligned edits + slicer)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import contextvars
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, Callable
import uuid

import numpy as np
from PIL import Image, ImageOps

from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.podcast import haru_serving
from h3_app.podcast.schema import atomic_write_json, path_lock
from . import decision as vh_decision
from . import nextgen
from . import store as podcast_avatars
from .prompts import (
    AVATAR_ASPECTS as AVATAR_ASPECTS, AVATAR_STYLES as AVATAR_STYLES,
    BASE_RIG_SYSTEM_PROMPT as BASE_RIG_SYSTEM_PROMPT,
    BALD_PROMPT, BUILD_PIPELINES as BUILD_PIPELINES, DEFAULT_BUILD_PIPELINE as DEFAULT_BUILD_PIPELINE,
    EXPRESSION_PRESETS, EXPRESSION_PROMPTS, LIDS_PROMPT, MOUTH_PROMPTS,
    MUX_LIDS_OPEN_PROMPT, MUX_SMILE_WIDE_PROMPT, MUX_SURPRISED_ROUND_PROMPT,
    PARTMAP_PROMPT, PROCEDURAL_EXPRESSIONS, _expression_edit_prompt, _mouth_edit_prompt,
    build_base_portrait_prompt, resolve_avatar_style,
)
from .providers import (
    BASE_IMAGE_MODELS, DEFAULT_BASE_IMAGE_MODEL, DEFAULT_EDIT_IMAGE_MODEL, DEFAULT_PARTMAP_MODEL, EDIT_IMAGE_MODELS,
    _run_base_image_model, _run_layer_edit, image_model_available as image_model_available,
    layer_edit_concurrency, private_image_runtime,
)
from .slicer import LayerQualityError, _chroma_key_rgba, slice_and_pack_bcpuppet, validate_partmap


def _draft_dir(avatar_root: Path, draft_id: str) -> Path:
    clean = str(draft_id or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise H3Error("Invalid avatar draft ID.")
    return (Path(avatar_root).resolve() / "_drafts" / clean).resolve()


def draft_preview(avatar_root: Path, draft_id: str) -> Path | None:
    directory = _draft_dir(avatar_root, draft_id)
    for name in ("base_preview.png", "base.png"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _prepare_portrait(src: Path, ddir: Path, tw: int, th: int) -> None:
    """Use the same orientation, framing and transparency for uploads and generated images."""
    try:
        with Image.open(src) as raw_im:
            rgba_im = ImageOps.exif_transpose(raw_im).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise H3Error(f"Could not read image file: {exc}") from exc

    # Aspect-preserving fit inside target canvas, bottom-aligned (never stretched).
    rgba_im = ImageOps.contain(rgba_im, (tw, th), Image.Resampling.LANCZOS)
    ox = (tw - rgba_im.width) // 2
    oy = th - rgba_im.height

    alpha_arr = np.asarray(rgba_im.getchannel("A"), dtype=np.uint8)
    has_transparency = bool(np.mean(alpha_arr < 240) > 0.05)

    base_png = ddir / "base.png"
    preview_png = ddir / "base_preview.png"
    if has_transparency:
        preview_canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        preview_canvas.paste(rgba_im, (ox, oy))
        preview_canvas.save(preview_png, "PNG")

        green_canvas = Image.new("RGBA", (tw, th), (0, 177, 64, 255))
        green_canvas.alpha_composite(preview_canvas)
        green_canvas.convert("RGB").save(base_png, "PNG")
    else:
        rgb_im = rgba_im.convert("RGB")
        if rgb_im.size != (tw, th):
            arr = np.asarray(rgb_im, dtype=np.uint8)
            corner_bg = tuple(int(v) for v in np.median(arr[:8, :8].reshape(-1, 3), axis=0))
            canvas = Image.new("RGB", (tw, th), corner_bg)
            canvas.paste(rgb_im, (ox, oy))
            rgb_im = canvas
        rgb_im.save(base_png, "PNG")
        base_arr = np.asarray(rgb_im, dtype=np.uint8)
        prev_rgb, prev_alpha = _chroma_key_rgba(base_arr)
        Image.fromarray(np.dstack([prev_rgb, prev_alpha]), mode="RGBA").save(preview_png, "PNG")


def generate_base_avatar(
    *,
    avatar_root: Path,
    user_prompt: str,
    style: str = "anime",
    custom_style: str = "",
    custom_aspect: str = "",
    base_model: str = DEFAULT_BASE_IMAGE_MODEL,
    reference_image_path: Path | None = None,
    seed: int = -1,
    steps: int = 12,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Generate a front-facing virtual host base portrait with the chosen image model (T2I or I2I)."""
    style_key, st = resolve_avatar_style(style, custom_style=custom_style, custom_aspect=custom_aspect)
    model_key = base_model if base_model in BASE_IMAGE_MODELS else DEFAULT_BASE_IMAGE_MODEL
    if project is not None and BASE_IMAGE_MODELS[model_key].get("requires_gpu", True):
        haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    draft_id = f"avd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ddir = _draft_dir(avatar_root, draft_id)
    ddir.mkdir(parents=True, exist_ok=True)

    refs: tuple[str, ...] = ()
    if reference_image_path is not None and Path(reference_image_path).is_file():
        ref_copy = ddir / f"ref{Path(reference_image_path).suffix.lower() or '.png'}"
        shutil.copy2(reference_image_path, ref_copy)
        refs = (str(ref_copy),)

    full_prompt = build_base_portrait_prompt(
        user_prompt,
        style=style_key,
        custom_style=custom_style,
        custom_aspect=custom_aspect,
        has_reference=bool(refs),
    )
    model_label = BASE_IMAGE_MODELS[model_key]["label"]
    report(f"Generating base portrait with {model_label}…")
    with private_image_runtime(runtime) as private:
        out_path = _run_base_image_model(
            base_model=model_key,
            prompt=full_prompt,
            width=st["width"],
            height=st["height"],
            reference_images=refs,
            seed=seed,
            steps=max(6, min(30, int(steps or 12))),
            services=services,
            runtime=private,
            progress=report,
        )
        _prepare_portrait(Path(out_path), ddir, st["width"], st["height"])

    meta = {
        "draft_id": draft_id,
        "style": style_key,
        "base_model": model_key,
        "width": st["width"],
        "height": st["height"],
        "user_prompt": user_prompt,
        "full_prompt": full_prompt,
        "has_reference": bool(refs),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(ddir / "draft.json", meta)
    return meta


def import_base_avatar_image(
    *,
    avatar_root: Path,
    image_path: str | Path,
    style: str = "anime",
    custom_aspect: str = "",
    source_label: str = "upload",
) -> dict[str, Any]:
    """Import an existing image (uploaded or selected from Media) as a Step 1 base portrait draft.

    Preserves aspect ratio (bottom-aligned, never stretched). If the input already has a transparent
    background, preserves its alpha for `base_preview.png` and composites it onto solid `#00B140`
    chroma-key green for `base.png` so Ideogram 4.6 Dev Snapback layer edits stay clean.
    """
    src = Path(image_path)
    if not src.is_file():
        raise H3Error("Selected base image file was not found.")
    style_key, st = resolve_avatar_style(style, custom_aspect=custom_aspect)
    tw, th = st["width"], st["height"]

    draft_id = f"avd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ddir = _draft_dir(avatar_root, draft_id)
    ddir.mkdir(parents=True, exist_ok=True)

    _prepare_portrait(src, ddir, tw, th)

    meta = {
        "draft_id": draft_id,
        "style": style_key,
        "base_model": source_label,
        "width": tw,
        "height": th,
        "user_prompt": "",
        "full_prompt": "",
        "has_reference": False,
        "source_name": src.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(ddir / "draft.json", meta)
    return meta


def _check_layer(path: Path, key: str, label: str) -> None:
    try:
        with Image.open(path) as image:
            image.load()
            if key == "partmap":
                validate_partmap(image)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise H3Error(f"{label} returned an unreadable image. Retry this layer.") from exc


def _render_layers(
    *, keys: list[str], base: Path, output: Path, width: int, height: int,
    edit_model: str, snapback: bool, seed: int, steps: int, services: Any,
    runtime: RuntimeConfig, report: Callable[[str], None], note: str = "",
    resume: bool = False, partmap_model: str = DEFAULT_PARTMAP_MODEL,
) -> None:
    """Render edit layers (sequential for local GPU, parallel for cloud API models)."""
    specs = _editable_layer_specs()
    # Only interrupted draft builds can resume. An explicit regeneration always
    # requests fresh samples, even if the seed and prompt haven't changed.
    checkpoint = output / "pending.json"
    completed: dict[str, str] = {}
    base_hash = ""
    if resume:
        base_hash = hashlib.sha256(base.read_bytes()).hexdigest()
        if checkpoint.is_file():
            try:
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    completed = saved
            except (OSError, ValueError):
                pass

    total = len(keys)
    state_lock = Lock()
    done_count = 0

    def _run_one(key: str) -> None:
        nonlocal done_count
        spec = specs[key]
        model = DEFAULT_PARTMAP_MODEL if key == "partmap" else edit_model
        label = EDIT_IMAGE_MODELS[model]["label"]
        target = output / spec["filename"]
        prompt = spec["prompt"] + (f" Additional adjustment: {note}" if note else "")
        align = snapback and spec["snapback"]
        signature = ""
        if resume:
            inputs = [base_hash, model, prompt, width, height, align, seed, steps]
            signature = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
            with state_lock:
                cached = completed.get(key) == signature and target.is_file()
            if cached:
                try:
                    _check_layer(target, key, spec["label"])
                except H3Error:
                    pass
                else:
                    with state_lock:
                        done_count += 1
                        report(f"[{done_count}/{total}] {label}: reusing {spec['label']}")
                    return
            # Invalidate a previous signature before replacing its image.
            with state_lock:
                if key in completed:
                    del completed[key]
                    atomic_write_json(checkpoint, completed)

        with state_lock:
            report(f"[{min(done_count + 1, total)}/{total}] {label}: {spec['label']}…")
        with private_image_runtime(runtime) as private:
            result = _run_layer_edit(
                edit_model=model, prompt=prompt, width=width, height=height,
                reference_images=(str(base),), snapback=align, seed=seed, steps=steps,
                services=services, runtime=private, progress=lambda _m: None,
            )
            shutil.copyfile(result, target)
        _check_layer(target, key, spec["label"])
        with state_lock:
            if resume:
                completed[key] = signature
                atomic_write_json(checkpoint, completed)
            done_count += 1
            report(f"[{done_count}/{total}] {label}: {spec['label']} ✓")

    max_workers = layer_edit_concurrency(edit_model)
    if max_workers <= 1 or total <= 1:
        for key in keys:
            _run_one(key)
        return

    # Always run and validate partmap first so a bad segmentation map fails fast
    # before fanning out the remaining cloud layer edits in parallel.
    remaining = list(keys)
    if "partmap" in remaining:
        remaining.remove("partmap")
        _run_one("partmap")

    if not remaining:
        return
    workers = min(max_workers, len(remaining))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _run_one, key)
            for key in remaining
        ]
        first_err: BaseException | None = None
        for fut in as_completed(futures):
            err = fut.exception()
            if err is not None and first_err is None:
                first_err = err
                for pending in futures:
                    pending.cancel()
        if first_err is not None:
            raise first_err


def normalize_pipeline(raw: str | None) -> str:
    clean = str(raw or "").strip().lower()
    return clean if clean in BUILD_PIPELINES else DEFAULT_BUILD_PIPELINE


def pipeline_step_count(pipeline: str, expression_preset: str = "standard") -> int:
    pipe = normalize_pipeline(pipeline)
    if pipe == "nextgen":
        return 5
    if pipe == "compact":
        return 5
    return 3 + len(MOUTH_PROMPTS) + len(EXPRESSION_PRESETS.get(expression_preset, EXPRESSION_PRESETS["standard"]))


def _compact_layer_paths(
    directory: Path, *, use_mux_expr: bool, existing_only: bool = False
) -> tuple[Path, dict[str, Path], dict[str, Path]]:
    """Resolve multiplexed `(lids_path, mouth_paths, expr_paths)` inside `directory`."""
    lids_png = directory / "mux_lids_open.png"
    smile_mux = directory / "mux_smile_wide.png"
    surp_mux = directory / "mux_surprised_round.png"
    mouth_paths: dict[str, Path] = {"open": lids_png}
    if existing_only:
        if smile_mux.is_file():
            mouth_paths["wide"] = smile_mux
        elif (directory / "mouth_wide.png").is_file():
            mouth_paths["wide"] = directory / "mouth_wide.png"
        if surp_mux.is_file():
            mouth_paths["round"] = surp_mux
        elif (directory / "mouth_round.png").is_file():
            mouth_paths["round"] = directory / "mouth_round.png"
        expr_paths = {
            **({"smile": smile_mux} if smile_mux.is_file() else {}),
            **({"surprised": surp_mux} if surp_mux.is_file() else {}),
        }
        return lids_png, mouth_paths, expr_paths
    mouth_paths["wide"] = smile_mux if use_mux_expr else (directory / "mouth_wide.png")
    mouth_paths["round"] = surp_mux if use_mux_expr else (directory / "mouth_round.png")
    expr_paths = {"smile": smile_mux, "surprised": surp_mux} if use_mux_expr else {}
    return lids_png, mouth_paths, expr_paths


def _compact_build_keys(expression_preset: str) -> list[str]:
    if expression_preset == "none":
        return ["partmap", "bald", "mux_lids_open", "mouth_wide", "mouth_round"]
    return ["partmap", "bald", "mux_lids_open", "mux_smile_wide", "mux_surprised_round"]


def _save_nextgen_sources(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    style: str,
    width: int,
    height: int,
    base_path: Path,
    sheets: dict[str, Image.Image],
) -> Path:
    sdir = avatar_store.sources_dir(avatar_id)
    sdir.mkdir(parents=True, exist_ok=True)
    if base_path.is_file():
        shutil.copy2(base_path, sdir / "base.png")
    saved_parts: list[str] = []
    for pid, im in sheets.items():
        if im is None:
            continue
        arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        if int(arr[..., 3].max()) < 16:
            continue
        im.convert("RGBA").save(sdir / f"{pid}.png", format="PNG")
        saved_parts.append(pid)
    meta = {
        "pipeline": "nextgen",
        "rig_type": "mesh_webgl2",
        "style": style,
        "width": int(width),
        "height": int(height),
        "parts": saved_parts,
        "expressions": ["smile", "surprised", "shy", "angry", "sad"],
        "rig_version": podcast_avatars.HOST_RIG_VERSION,
        "draft_id": base_path.parent.name,
    }
    atomic_write_json(sdir / "meta.json", meta)
    return sdir


def build_puppet_from_draft(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    draft_id: str,
    name: str,
    expression_preset: str = "standard",
    edit_model: str = DEFAULT_EDIT_IMAGE_MODEL,
    pipeline: str = DEFAULT_BUILD_PIPELINE,
    snapback: bool = True,
    auto_regenerate: bool = True,
    seed: int = -1,
    steps: int = 12,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Run layer edit sequence on a generated base portrait and pack into `.bcpuppet`."""
    ddir = _draft_dir(avatar_store.root, draft_id)
    meta_path = ddir / "draft.json"
    base_png = ddir / "base.png"
    if not meta_path.is_file() or not base_png.is_file():
        raise H3Error("Avatar draft not found. Generate a base portrait first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    style = str(meta.get("style") or "anime")
    cw = int(meta.get("width") or 1024)
    ch = int(meta.get("height") or 1536)
    pipe = normalize_pipeline(pipeline)
    exprs = EXPRESSION_PRESETS.get(expression_preset, EXPRESSION_PRESETS["standard"])
    edit_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
    edit_spec = EDIT_IMAGE_MODELS[edit_key]
    display_name = " ".join(str(name or "AI Host").split())[:60] or "AI Host"

    if pipe == "nextgen":
        with path_lock(ddir):
            source_base = ddir / "base_preview.png" if (ddir / "base_preview.png").is_file() else base_png
            sheets, canvas_size, ng_warnings, qa_info = nextgen.run_nextgen_split(
                source_base,
                cache_dir=ddir / "nb3_cache",
                auto_regenerate=bool(auto_regenerate),
                report=report,
            )
            with Image.open(source_base) as preview_im:
                puppet_bytes, thumb_webp = nextgen.pack_nextgen_bcpuppet(
                    name=display_name,
                    style=style,
                    canvas_size=canvas_size,
                    part_sheets=sheets,
                    preview_base=preview_im.copy(),
                    warnings=ng_warnings,
                    qa_info=qa_info,
                )
            entry = avatar_store.import_custom_bcpuppet(f"{display_name}.bcpuppet", puppet_bytes, display_name=display_name)
            podcast_avatars._atomic_write_bytes(avatar_store.custom_dir / f"{entry['id']}.webp", thumb_webp)
            _save_nextgen_sources(
                avatar_store=avatar_store,
                avatar_id=entry["id"],
                style=style,
                width=canvas_size[0],
                height=canvas_size[1],
                base_path=source_base,
                sheets=sheets,
            )
            meta["built_avatar_id"] = entry["id"]
            atomic_write_json(meta_path, meta)
        entry["has_sources"] = True
        if isinstance(qa_info.get("decision"), dict):
            entry["decision"] = qa_info["decision"]
        avatar_store.prepare_small_textures(entry["id"], puppet_bytes)
        return entry

    if project is not None and edit_spec.get("requires_gpu", True):
        haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    with path_lock(ddir):
        eff_steps = max(6, min(30, int(steps or 12)))
        use_snapback = bool(snapback)
        partmap_png, bald_png = ddir / "partmap.png", ddir / "bald.png"
        checkpoint = ddir / "pending.json"

        is_compact = pipe == "compact"
        if is_compact:
            use_mux_expr = expression_preset != "none"
            keys = _compact_build_keys(expression_preset)
            lids_png, mouth_paths, expr_paths = _compact_layer_paths(ddir, use_mux_expr=use_mux_expr)
            slice_kwargs: dict[str, Any] = {
                "mux_expressions": {"smile", "surprised"} if use_mux_expr else set(),
                "procedural_expressions": PROCEDURAL_EXPRESSIONS if use_mux_expr else (),
                "synthesize_half_mouth": True,
                "pipeline": "compact",
            }
            evict_map = {
                "mouth_open": "mux_lids_open",
                "mouth_wide": "mux_smile_wide" if use_mux_expr else "mouth_wide",
                "mouth_round": "mux_surprised_round" if use_mux_expr else "mouth_round",
            }
            extra_source_keys: list[str] | None = keys
        else:
            mouth_paths = {k: ddir / f"mouth_{k}.png" for k in MOUTH_PROMPTS}
            expr_paths = {k: ddir / f"expr_{k}.png" for k in exprs}
            lids_png = ddir / "lids.png"
            keys = ["partmap", "bald", "lids", *(f"mouth_{k}" for k in mouth_paths), *(f"expr_{k}" for k in expr_paths)]
            slice_kwargs = {"pipeline": "classic"}
            evict_map = {}
            extra_source_keys = None

        _render_layers(
            keys=keys, base=base_png, output=ddir, width=cw, height=ch, edit_model=edit_key,
            snapback=use_snapback, seed=seed, steps=eff_steps, services=services,
            runtime=runtime, report=report, resume=True,
        )
        specs = _editable_layer_specs()
        source_paths_by_key = {k: ddir / specs[k]["filename"] for k in keys if k in specs}
        retry_seed = -1 if seed < 0 else (int(seed) + 101)

        def _regenerate_one_layer(layer_key: str, repair_note: str) -> Path | None:
            if layer_key not in specs:
                return None
            _render_layers(
                keys=[layer_key], base=base_png, output=ddir, width=cw, height=ch, edit_model=edit_key,
                snapback=use_snapback, seed=retry_seed, steps=eff_steps, services=services,
                runtime=runtime, report=report, note=repair_note, resume=False,
            )
            return ddir / specs[layer_key]["filename"]

        report("Slicing multiplexed layers & packing .bcpuppet archive…" if is_compact else "Slicing layers & packing .bcpuppet archive…")
        decision_report: dict[str, Any] | None = None
        try:
            puppet_bytes, thumb_webp, decision_report = vh_decision.smart_slice_and_pack(
                name=display_name,
                style=style,
                base_path=base_png,
                partmap_path=partmap_png,
                bald_path=bald_png,
                lids_path=lids_png,
                mouth_paths=mouth_paths,
                expression_paths=expr_paths,
                auto_regenerate=bool(auto_regenerate),
                regenerate_fn=_regenerate_one_layer,
                source_paths_by_key=source_paths_by_key,
                slice_fn=slice_and_pack_bcpuppet,
                report=report,
                **slice_kwargs,
            )
        except LayerQualityError as exc:
            # When Decision 2 smart QC and auto_regenerate are active, retry hard-failed layers once before raising.
            retry_keys = list(dict.fromkeys(evict_map.get(k, k) for k in exc.layers if evict_map.get(k, k) in specs))
            if auto_regenerate and vh_decision.available() and retry_keys:
                report(f"Smart QC: Retrying failed layer(s) ({', '.join(retry_keys)}) once…")
                try:
                    _render_layers(
                        keys=retry_keys, base=base_png, output=ddir, width=cw, height=ch, edit_model=edit_key,
                        snapback=use_snapback, seed=retry_seed, steps=eff_steps, services=services,
                        runtime=runtime, report=report,
                        note="Make the requested facial change clearly visible and cleanly aligned while keeping untouched pixels identical.",
                        resume=False,
                    )
                    puppet_bytes, thumb_webp, decision_report = vh_decision.smart_slice_and_pack(
                        name=display_name,
                        style=style,
                        base_path=base_png,
                        partmap_path=partmap_png,
                        bald_path=bald_png,
                        lids_path=lids_png,
                        mouth_paths=mouth_paths,
                        expression_paths=expr_paths,
                        auto_regenerate=False,
                        source_paths_by_key=source_paths_by_key,
                        slice_fn=slice_and_pack_bcpuppet,
                        report=report,
                        **slice_kwargs,
                    )
                except LayerQualityError as retry_exc:
                    saved = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.is_file() else {}
                    for key in retry_exc.layers:
                        saved.pop(evict_map.get(key, key), None)
                    atomic_write_json(checkpoint, saved)
                    raise
            else:
                saved = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.is_file() else {}
                for key in exc.layers:
                    saved.pop(evict_map.get(key, key), None)
                atomic_write_json(checkpoint, saved)
                raise
        entry = avatar_store.import_custom_bcpuppet(f"{display_name}.bcpuppet", puppet_bytes, display_name=display_name)
        podcast_avatars._atomic_write_bytes(avatar_store.custom_dir / f"{entry['id']}.webp", thumb_webp)
        _save_avatar_sources(
            avatar_store=avatar_store,
            avatar_id=entry["id"],
            style=style,
            width=cw,
            height=ch,
            snapback=use_snapback,
            steps=eff_steps,
            base_path=base_png,
            partmap_path=partmap_png,
            bald_path=bald_png,
            lids_path=lids_png,
            mouth_paths=mouth_paths,
            expression_paths=expr_paths,
            pipeline=pipe,
            extra_source_keys=extra_source_keys,
            expression_preset=expression_preset,
        )
        meta["built_avatar_id"] = entry["id"]
        atomic_write_json(meta_path, meta)
        checkpoint.unlink(missing_ok=True)
    entry["has_sources"] = True
    if decision_report is not None:
        entry["decision"] = decision_report
    avatar_store.prepare_small_textures(entry["id"], puppet_bytes)
    return entry


_MOUTH_LAYER_LABELS: dict[str, str] = {
    "half": "Mouth · Half-open",
    "open": "Mouth · Open (Ah)",
    "round": "Mouth · Round (Oh)",
    "wide": "Mouth · Wide (Ee)",
}


def _editable_layer_specs() -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {
        "partmap": {
            "key": "partmap",
            "label": "Segmentation Map",
            "group": "core",
            "filename": "partmap.png",
            "snapback": False,
            "prompt": PARTMAP_PROMPT,
        },
        "bald": {
            "key": "bald",
            "label": "Bald Head Inpaint",
            "group": "core",
            "filename": "bald.png",
            "snapback": True,
            "prompt": BALD_PROMPT,
        },
        "lids": {
            "key": "lids",
            "label": "Closed Eyelids (Blink)",
            "group": "core",
            "filename": "lids.png",
            "snapback": True,
            "prompt": LIDS_PROMPT,
        },
        "mux_lids_open": {
            "key": "mux_lids_open",
            "label": "Multiplexed · Blink + Open (Ah)",
            "group": "core",
            "filename": "mux_lids_open.png",
            "snapback": True,
            "prompt": MUX_LIDS_OPEN_PROMPT,
        },
        "mux_smile_wide": {
            "key": "mux_smile_wide",
            "label": "Multiplexed · Smile + Wide (Ee)",
            "group": "expression",
            "filename": "mux_smile_wide.png",
            "snapback": True,
            "prompt": MUX_SMILE_WIDE_PROMPT,
        },
        "mux_surprised_round": {
            "key": "mux_surprised_round",
            "label": "Multiplexed · Surprised + Round (Oh)",
            "group": "expression",
            "filename": "mux_surprised_round.png",
            "snapback": True,
            "prompt": MUX_SURPRISED_ROUND_PROMPT,
        },
    }
    for mkey, mdesc in MOUTH_PROMPTS.items():
        specs[f"mouth_{mkey}"] = {
            "key": f"mouth_{mkey}",
            "label": _MOUTH_LAYER_LABELS.get(mkey, f"Mouth · {mkey.title()}"),
            "group": "mouth",
            "filename": f"mouth_{mkey}.png",
            "snapback": True,
            "prompt": _mouth_edit_prompt(mdesc),
        }
    for ek, edesc in EXPRESSION_PROMPTS.items():
        specs[f"expr_{ek}"] = {
            "key": f"expr_{ek}",
            "label": f"Expression · {ek.title()}",
            "group": "expression",
            "filename": f"expr_{ek}.png",
            "snapback": True,
            "prompt": _expression_edit_prompt(edesc),
        }
    return specs


def _save_avatar_sources(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    style: str,
    width: int,
    height: int,
    snapback: bool,
    steps: int,
    base_path: Path,
    partmap_path: Path,
    bald_path: Path,
    lids_path: Path,
    mouth_paths: dict[str, Path],
    expression_paths: dict[str, Path],
    pipeline: str = "classic",
    extra_source_keys: list[str] | None = None,
    expression_preset: str = "standard",
) -> Path:
    sdir = avatar_store.sources_dir(avatar_id)
    sdir.mkdir(parents=True, exist_ok=True)
    specs = _editable_layer_specs()
    if pipeline == "compact" and extra_source_keys:
        if base_path.is_file():
            shutil.copy2(base_path, sdir / "base.png")
        for key in extra_source_keys:
            spec = specs.get(key)
            if not spec:
                continue
            src = base_path.parent / spec["filename"]
            if src.is_file():
                shutil.copy2(src, sdir / spec["filename"])
        saved_exprs = list((expression_paths or {}).keys())
    else:
        for src, fname in (
            (base_path, "base.png"),
            (partmap_path, "partmap.png"),
            (bald_path, "bald.png"),
            (lids_path, "lids.png"),
        ):
            if src.is_file():
                shutil.copy2(src, sdir / fname)
        for mkey, mp in (mouth_paths or {}).items():
            if mp.is_file():
                shutil.copy2(mp, sdir / f"mouth_{mkey}.png")
        saved_exprs = []
        for ek, ep in (expression_paths or {}).items():
            if ep.is_file():
                shutil.copy2(ep, sdir / f"expr_{ek}.png")
                saved_exprs.append(ek)
    meta = {
        "pipeline": pipeline,
        "expression_preset": expression_preset,
        "style": style,
        "width": int(width),
        "height": int(height),
        "snapback": bool(snapback),
        "steps": int(steps),
        "expressions": saved_exprs,
        "rig_version": podcast_avatars.HOST_RIG_VERSION,
        "draft_id": base_path.parent.name,
    }
    atomic_write_json(sdir / "meta.json", meta)
    return sdir


def _cut_source_key(layer_id: str, role: str, tex_path: str, expr_id: str = "", *, pipeline: str = "classic") -> str:
    lid = str(layer_id or "").lower()
    r = str(role or "").lower()
    tp = str(tex_path or "").lower()
    if pipeline == "nextgen":
        return lid
    if pipeline == "compact":
        if expr_id == "smile":
            return "mux_smile_wide"
        if expr_id == "surprised":
            return "mux_surprised_round"
        if r in ("lid_l", "lid_r") or "closed" in lid:
            return "mux_lids_open"
        if r == "mouth" or "mouth_" in tp:
            if "mouth_open." in tp or "mouth_half." in tp:
                return "mux_lids_open"
            if "mouth_wide." in tp:
                return "mux_smile_wide"
            if "mouth_round." in tp:
                return "mux_surprised_round"
            return "partmap"
        if lid == "body":
            return "bald"
        return "partmap"
    if expr_id:
        return f"expr_{expr_id}"
    if r in ("lid_l", "lid_r") or "closed" in lid:
        return "lids"
    if r == "mouth" or "mouth_" in tp:
        for mk in MOUTH_PROMPTS:
            if f"mouth_{mk}." in tp:
                return f"mouth_{mk}"
        return "partmap"
    if lid == "body":
        return "bald"
    return "partmap"


def _file_rev(path: Path | None) -> str:
    """Stable cache-busting token derived from file mtime and size."""
    if path is None:
        return ""
    try:
        st = path.stat()
        return f"{st.st_mtime_ns:x}-{st.st_size:x}"
    except OSError:
        return ""


def _list_bundled_cuts(
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
) -> list[dict[str, Any]]:
    """List every sliced PNG cut currently bundled inside `<avatar_id>.bcpuppet`."""
    try:
        model = avatar_store.read_model_json(avatar_id)
    except Exception:
        return []
    try:
        pkg_rev = avatar_store.package_revision(avatar_store.resolve_package_path(avatar_id))
    except Exception:
        pkg_rev = ""
    pipeline = str((model.get("rig") or {}).get("pipeline") or "classic")
    cuts: list[dict[str, Any]] = []
    seen_tex: set[str] = set()
    for layer in model.get("layers") or []:
        if not isinstance(layer, dict):
            continue
        lid = str(layer.get("id") or "")
        role = str(layer.get("role") or "")
        expr_id = str(layer.get("expression") or "")
        w = int(layer.get("w") or 0)
        h = int(layer.get("h") or 0)
        frames = layer.get("frames")
        visemes = layer.get("visemes") or []
        if isinstance(frames, list) and frames:
            for idx, ftex in enumerate(frames):
                if not isinstance(ftex, str) or not ftex or ftex in seen_tex:
                    continue
                seen_tex.add(ftex)
                vname = str(visemes[idx]) if idx < len(visemes) else Path(ftex).stem
                cuts.append({
                    "id": f"{lid}_{vname}",
                    "label": f"Mouth Cut · {vname}",
                    "role": role or "mouth",
                    "texture": ftex,
                    "w": w,
                    "h": h,
                    "source_key": _cut_source_key(lid, role, ftex, expr_id, pipeline=pipeline),
                    "rev": pkg_rev,
                })
        else:
            tex = str(layer.get("texture") or "")
            if tex and tex not in seen_tex:
                seen_tex.add(tex)
                label = lid.replace("_", " ").title()
                cuts.append({
                    "id": lid,
                    "label": label,
                    "role": role,
                    "texture": tex,
                    "w": w,
                    "h": h,
                    "source_key": _cut_source_key(lid, role, tex, expr_id, pipeline=pipeline),
                    "rev": pkg_rev,
                })
        talk_tex = str(layer.get("talk") or "")
        if talk_tex and talk_tex not in seen_tex:
            seen_tex.add(talk_tex)
            cuts.append({
                "id": f"{lid}_talk",
                "label": f"{lid.replace('_', ' ').title()} (Talk)",
                "role": f"{role}_talk" if role else "expr_talk",
                "texture": talk_tex,
                "w": w,
                "h": h,
                "source_key": _cut_source_key(lid, role, talk_tex, expr_id, pipeline=pipeline),
                "rev": pkg_rev,
            })
    return cuts


def _source_metadata(directory: Path) -> dict[str, Any]:
    try:
        data = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def clean_avatar_sources(avatar_store: podcast_avatars.PodcastAvatarStore, avatar_id: str) -> str:
    """Discard local authoring files only after verifying the playable package."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error("Custom virtual host not found.")
    aid = entry["id"]
    sources = avatar_store.sources_dir(aid)
    with path_lock(sources):
        if sources.resolve() != avatar_store.root / "custom" / f"{aid}.sources":
            raise H3Error("Invalid virtual host source directory.")
        if not sources.is_dir():
            return ""
        avatar_store.read_model_json(aid)
        draft_id = str(_source_metadata(sources).get("draft_id") or "")
        shutil.rmtree(sources)
        shutil.rmtree(avatar_store.root / ".small" / aid / "sources", ignore_errors=True)

    # Old imports may carry arbitrary metadata. Only a matching local build
    # can own a draft, and a subsequent build may still be using it.
    if not draft_id.startswith("avd_") or not draft_id.replace("_", "").isalnum():
        return ""
    draft = avatar_store.root / "_drafts" / draft_id
    with path_lock(draft):
        if draft.resolve() != draft or (draft / "pending.json").exists():
            return ""
        try:
            built = json.loads((draft / "draft.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        if isinstance(built, dict) and built.get("built_avatar_id") == aid:
            shutil.rmtree(draft)
            return draft_id
    return ""


def list_avatar_source_layers(
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
) -> dict[str, Any]:
    """Return metadata, editable source layers, Decision QC flags, and bundled `.bcpuppet` cuts."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")
    sdir = avatar_store.sources_dir(avatar_id)
    base_png = sdir / "base.png"
    cuts = _list_bundled_cuts(avatar_store, entry["id"])
    decision_meta: dict[str, Any] | None = None
    try:
        model_data = avatar_store.read_model_json(entry["id"])
        raw_dec = (model_data.get("quality") or {}).get("decision")
        if isinstance(raw_dec, dict):
            decision_meta = raw_dec
    except Exception:
        decision_meta = None

    flagged_list = list((decision_meta or {}).get("flagged_layers") or [])
    flag_by_source: dict[str, dict[str, Any]] = {}
    flag_by_cut: dict[str, dict[str, Any]] = {}
    for item in flagged_list:
        if not isinstance(item, dict):
            continue
        sk = str(item.get("source_key") or "").strip().lower()
        if sk:
            flag_by_source[sk] = item
        for cid in item.get("cut_ids") or []:
            cs = str(cid or "").strip().lower()
            if cs:
                flag_by_cut[cs] = item

    for cut in cuts:
        cid_low = str(cut.get("id") or "").strip().lower()
        skey_low = str(cut.get("source_key") or "").strip().lower()
        hit = flag_by_cut.get(cid_low) or flag_by_source.get(skey_low)
        cut["flagged"] = hit is not None
        cut["flag_reason"] = str(hit.get("reason") or "") if hit else ""
        cut["suggested_note"] = str(hit.get("suggested_note") or "") if hit else ""
        cut["flag_score"] = hit.get("score") if hit else None

    if not base_png.is_file():
        return {
            "avatar_id": entry["id"],
            "name": entry["name"],
            "has_sources": False,
            "dirty": False,
            "layers": [],
            "cuts": cuts,
            "decision": decision_meta,
            "flagged_count": len(flagged_list),
        }
    meta = _source_metadata(sdir)
    pipeline = str(meta.get("pipeline") or "classic")
    layers_out: list[dict[str, Any]] = [
        {
            "key": "base",
            "label": "Base Portrait (Reference)",
            "group": "base",
            "filename": "base.png",
            "exists": True,
            "editable": False,
            "flagged": False,
            "flag_reason": "",
            "suggested_note": "",
            "flag_score": None,
            "rev": _file_rev(base_png),
        }
    ]
    if pipeline == "nextgen":
        for pid, plabel in nextgen.NEXTGEN_SOURCE_PARTS:
            fpath = sdir / f"{pid}.png"
            exists = fpath.is_file()
            if not exists:
                continue
            hit = flag_by_cut.get(pid.lower())
            layers_out.append({
                "key": pid,
                "label": plabel,
                "group": "nextgen",
                "filename": f"{pid}.png",
                "exists": True,
                "editable": False,
                "flagged": hit is not None,
                "flag_reason": str(hit.get("reason") or "") if hit else "",
                "suggested_note": str(hit.get("suggested_note") or "") if hit else "",
                "flag_score": hit.get("score") if hit else None,
                "rev": _file_rev(fpath),
            })
    else:
        specs = _editable_layer_specs()
        if pipeline == "compact":
            show_keys = _compact_build_keys(str(meta.get("expression_preset") or "standard"))
            # Also show any extra manually generated classic keys if present on disk.
            for k, spec in specs.items():
                if k not in show_keys and (sdir / spec["filename"]).is_file():
                    show_keys.append(k)
        else:
            show_keys = [k for k in specs if not k.startswith("mux_")]
        for key in show_keys:
            spec = specs[key]
            fpath = sdir / spec["filename"]
            exists = fpath.is_file()
            hit = flag_by_source.get(key.lower())
            layers_out.append({
                "key": key,
                "label": spec["label"],
                "group": spec["group"],
                "filename": spec["filename"],
                "exists": exists,
                "editable": True,
                "flagged": hit is not None,
                "flag_reason": str(hit.get("reason") or "") if hit else "",
                "suggested_note": str(hit.get("suggested_note") or "") if hit else "",
                "flag_score": hit.get("score") if hit else None,
                "rev": _file_rev(fpath) if exists else "",
            })
    return {
        "avatar_id": entry["id"],
        "name": entry["name"],
        "pipeline": pipeline,
        "style": str(meta.get("style") or entry.get("style") or "anime"),
        "width": int(meta.get("width") or 1024),
        "height": int(meta.get("height") or 1536),
        "has_sources": True,
        "dirty": bool(meta.get("dirty", False)),
        "updated_at": str(entry.get("updated_at") or ""),
        "layers": layers_out,
        "cuts": cuts,
        "decision": decision_meta,
        "flagged_count": len(flagged_list),
    }


def resolve_avatar_source_layer_image(
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    layer_key: str,
) -> Path:
    """Resolve the raw source PNG for `base` or any editable/nextgen layer key."""
    sdir = avatar_store.sources_dir(avatar_id)
    clean_key = str(layer_key or "").strip()
    low_key = clean_key.lower()
    if low_key == "base":
        target = sdir / "base.png"
    elif low_key in _editable_layer_specs():
        target = sdir / _editable_layer_specs()[low_key]["filename"]
    else:
        ng_map = {pid.lower(): pid for pid, _ in nextgen.NEXTGEN_SOURCE_PARTS}
        if low_key in ng_map:
            target = sdir / f"{ng_map[low_key]}.png"
        else:
            raise H3Error(f"Unknown avatar layer '{layer_key}'.")
    if not target.is_file():
        raise H3Error(f"Layer image '{clean_key}' does not exist for '{avatar_id}'.")
    return target


def rebundle_avatar_from_sources(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    upgrade: bool = False,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Re-slice all saved source layers in `<avatar_id>.sources/` and repack `.bcpuppet` in-place (pure Python, no GPU)."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")
    sdir = avatar_store.sources_dir(avatar_id)
    with path_lock(sdir):
        if upgrade and not avatar_store.can_upgrade_rig(avatar_id):
            raise H3Error("Upgrade unavailable. Refresh the library or review pending layer edits.")
        base_png = sdir / "base.png"
        if not base_png.is_file():
            raise H3Error("This virtual host has no saved edit sources to rebundle.")

        meta = _source_metadata(sdir)
        pipeline = str(meta.get("pipeline") or "classic")
        with Image.open(base_png) as bim:
            bw, bh = bim.size
        style = str(meta.get("style") or entry.get("style") or "anime")
        display_name = str(entry.get("name") or avatar_id)

        if pipeline == "nextgen":
            report("Re-packing Next-Gen WebGL2 .bcpuppet archive…")
            sheets: dict[str, Image.Image] = {}
            for pid, _ in nextgen.NEXTGEN_SOURCE_PARTS:
                p = sdir / f"{pid}.png"
                if p.is_file():
                    with Image.open(p) as im:
                        sheets[pid] = im.convert("RGBA")
            with Image.open(base_png) as preview_im:
                puppet_bytes, thumb_webp = nextgen.pack_nextgen_bcpuppet(
                    name=display_name,
                    style=style,
                    canvas_size=(int(meta.get("width") or bw), int(meta.get("height") or bh)),
                    part_sheets=sheets,
                    preview_base=preview_im.copy(),
                )
            updated = avatar_store.update_custom_bcpuppet(avatar_id, puppet_bytes, thumb_webp=thumb_webp)
            meta["dirty"] = False
            meta["rig_version"] = podcast_avatars.HOST_RIG_VERSION
            atomic_write_json(sdir / "meta.json", meta)
            avatar_store.prepare_small_textures(avatar_id, puppet_bytes)
            return updated

        partmap_png = sdir / "partmap.png"
        bald_png = sdir / "bald.png"
        if pipeline == "compact" and (sdir / "mux_lids_open.png").is_file():
            lids_png, mouth_paths, expr_paths = _compact_layer_paths(sdir, use_mux_expr=True, existing_only=True)
            for req_name, req_path in (("partmap", partmap_png), ("bald", bald_png), ("mux_lids_open", lids_png)):
                if not req_path.is_file():
                    raise H3Error(f"Missing required source layer '{req_name}.png'; regenerate it before rebundling.")
            use_mux_expr = bool(expr_paths)
            report("Re-slicing multiplexed layers & repacking .bcpuppet archive…")
            puppet_bytes, thumb_webp, _dec = vh_decision.smart_slice_and_pack(
                name=display_name,
                style=style,
                base_path=base_png,
                partmap_path=partmap_png,
                bald_path=bald_png,
                lids_path=lids_png,
                mouth_paths=mouth_paths,
                expression_paths=expr_paths,
                mux_expressions=set(expr_paths.keys()),
                procedural_expressions=PROCEDURAL_EXPRESSIONS if use_mux_expr else (),
                synthesize_half_mouth=True,
                pipeline="compact",
                auto_regenerate=False,
                slice_fn=slice_and_pack_bcpuppet,
                report=report,
            )
        else:
            lids_png = sdir / "lids.png"
            for req_name, req_path in (("partmap", partmap_png), ("bald", bald_png), ("lids", lids_png)):
                if not req_path.is_file():
                    raise H3Error(f"Missing required core source layer '{req_name}.png'; regenerate it before rebundling.")

            mouth_paths = {}
            for mkey in MOUTH_PROMPTS:
                mp = sdir / f"mouth_{mkey}.png"
                if mp.is_file():
                    mouth_paths[mkey] = mp

            expr_paths = {}
            for ek in EXPRESSION_PROMPTS:
                ep = sdir / f"expr_{ek}.png"
                if ep.is_file():
                    expr_paths[ek] = ep

            if upgrade:
                current = avatar_store.read_model_json(avatar_id)
                for layer in current["layers"]:
                    if layer.get("expression") and layer["expression"] not in expr_paths:
                        raise H3Error("Missing expression source. The current host was kept.")
                    if layer.get("role") == "mouth":
                        missing = set(layer.get("visemes") or []) - {"closed"} - mouth_paths.keys()
                        if missing:
                            raise H3Error("Missing mouth source. The current host was kept.")

            report("Re-slicing layers & repacking .bcpuppet archive…")
            puppet_bytes, thumb_webp, _dec = vh_decision.smart_slice_and_pack(
                name=display_name,
                style=style,
                base_path=base_png,
                partmap_path=partmap_png,
                bald_path=bald_png,
                lids_path=lids_png,
                mouth_paths=mouth_paths,
                expression_paths=expr_paths,
                pipeline="classic",
                auto_regenerate=False,
                slice_fn=slice_and_pack_bcpuppet,
                report=report,
            )
        updated = avatar_store.update_custom_bcpuppet(
            avatar_id,
            puppet_bytes,
            thumb_webp=thumb_webp,
        )
        meta["expressions"] = list(expr_paths.keys())
        meta["width"] = int(meta.get("width") or bw)
        meta["height"] = int(meta.get("height") or bh)
        meta["style"] = style
        meta["dirty"] = False
        meta["rig_version"] = podcast_avatars.HOST_RIG_VERSION
        atomic_write_json(sdir / "meta.json", meta)
        avatar_store.prepare_small_textures(avatar_id, puppet_bytes)
    return updated


def regenerate_avatar_layers(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    layer_keys: list[str] | tuple[str, ...],
    custom_note: str = "",
    edit_model: str = "",
    auto_partmap: bool = False,
    seed: int = -1,
    steps: int = 12,
    rebundle: bool = False,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Regenerate one or more raw edit layers for an existing custom avatar (optionally rebundling `.bcpuppet`)."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")
    sdir = avatar_store.sources_dir(avatar_id)
    with path_lock(sdir):
        base_png = sdir / "base.png"
        if not base_png.is_file():
            raise H3Error(
                "This virtual host has no saved edit sources (e.g. uploaded .bcpuppet or created before layer editing was enabled)."
            )

        specs = _editable_layer_specs()
        clean_keys: list[str] = []
        seen: set[str] = set()
        for raw_k in layer_keys or ():
            k = str(raw_k or "").strip().lower()
            if not k or k in seen:
                continue
            if k not in specs:
                raise H3Error(f"Unsupported layer key '{raw_k}'.")
            seen.add(k)
            clean_keys.append(k)
        if not clean_keys:
            raise H3Error("Select at least one layer to regenerate.")

        meta = _source_metadata(sdir)
        with Image.open(base_png) as bim:
            bw, bh = bim.size
        style = str(meta.get("style") or entry.get("style") or "anime")
        cw = int(meta.get("width") or bw)
        ch = int(meta.get("height") or bh)
        use_snapback = bool(meta.get("snapback", True))
        eff_steps = max(6, min(30, int(steps or meta.get("steps") or 12)))

        partmap_model = DEFAULT_PARTMAP_MODEL
        edit_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
        if clean_keys == ["partmap"]:
            edit_key = partmap_model
        edit_spec = EDIT_IMAGE_MODELS[edit_key]
        if project is not None and edit_spec.get("requires_gpu", True):
            haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

        with TemporaryDirectory(dir=sdir, prefix=".regen-") as temp:
            staged = Path(temp)
            _render_layers(
                keys=clean_keys, base=base_png, output=staged, width=cw, height=ch,
                edit_model=edit_key, partmap_model=partmap_model, snapback=use_snapback, seed=seed, steps=eff_steps,
                services=services, runtime=runtime, report=report,
                note=" ".join(str(custom_note or "").split()),
            )
            meta.update(width=cw, height=ch, style=style, dirty=True)
            atomic_write_json(staged / "meta.json", meta)
            files = [specs[key]["filename"] for key in clean_keys] + ["meta.json"]
            _publish_sources(staged, sdir, files)

        if rebundle:
            return rebundle_avatar_from_sources(avatar_store=avatar_store, avatar_id=avatar_id, report=report)
    return entry


def _publish_sources(staged: Path, destination: Path, files: list[str]) -> None:
    """Replace validated sources, restoring previous files on a failed commit."""
    backups = staged / "previous"
    backups.mkdir()
    published = []
    try:
        for name in files:
            target = destination / name
            if target.exists():
                shutil.copyfile(target, backups / name)
            (staged / name).replace(target)
            published.append(name)
    except OSError:
        for name in reversed(published):
            if (backups / name).exists():
                (backups / name).replace(destination / name)
            else:
                (destination / name).unlink(missing_ok=True)
        raise
