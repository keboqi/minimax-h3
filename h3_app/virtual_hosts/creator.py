"""Create and rebuild virtual host packages from portrait drafts and saved sources."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import contextvars
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import Any, Callable
import uuid

import numpy as np
from PIL import Image, ImageOps

from h3_app.catalog import (
    INPUT_IMAGE_KANDINSKY_SCALES,
    KANDINSKY_IMAGESR_2X,
    KANDINSKY_IMAGESR_4X,
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_FLASH_2X,
    KANDINSKY_IMAGESR_FLASH_4X,
    KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.outputs import OutputContext, resolve_seedvr2_input_upscale_outputs
from h3_app.podcast import haru_serving
from h3_app.podcast.schema import atomic_write_json, path_lock
from h3_app.workflows.kandinsky_imagesr import (
    build_kandinsky_imagesr_graph,
    check_kandinsky_imagesr_size,
    kandinsky_imagesr_model_keys,
    required_kandinsky_imagesr_nodes,
)
from h3_app.workflows.upscale import (
    build_seedvr2_image_upscale_graph,
    required_seedvr2_image_upscale_nodes,
)
from h3_models import SEEDVR2_MODEL_CHOICES
from . import decision as vh_decision
from . import nextgen, webgl_sheets
from . import store as podcast_avatars
from .layers import LayerPlan, layer_plan
from .prompts import (
    AVATAR_ASPECTS as AVATAR_ASPECTS, AVATAR_STYLES as AVATAR_STYLES,
    BASE_RIG_SYSTEM_PROMPT as BASE_RIG_SYSTEM_PROMPT,
    BALD_PROMPT, BUILD_PIPELINES as BUILD_PIPELINES, DEFAULT_BUILD_PIPELINE as DEFAULT_BUILD_PIPELINE,
    DEFAULT_AVATAR_STYLE,
    EXPRESSION_PRESETS as EXPRESSION_PRESETS, EXPRESSION_PROMPTS, LIDS_PROMPT, MOUTH_PROMPTS,
    PROCEDURAL_EXPRESSIONS as PROCEDURAL_EXPRESSIONS,
    MUX_LIDS_OPEN_PROMPT, MUX_SMILE_WIDE_PROMPT, MUX_SURPRISED_ROUND_PROMPT,
    PARTMAP_PROMPT, _expression_edit_prompt, _mouth_edit_prompt,
    build_base_portrait_prompt, resolve_avatar_style,
)
from .providers import (
    BASE_IMAGE_MODELS, DEFAULT_BASE_IMAGE_MODEL, DEFAULT_EDIT_IMAGE_MODEL, DEFAULT_FAST_SHEET_MODEL,
    DEFAULT_PARTMAP_MODEL, EDIT_IMAGE_MODELS, FAST_SHEET_MODELS,
    _run_base_image_model, _run_fast_sheet_model, _run_layer_edit,
    fast_sheet_model_available as fast_sheet_model_available,
    image_model_available as image_model_available,
    layer_edit_concurrency, private_image_runtime,
)
from .sheet import (
    SHEET_PANEL_KEYS, align_sheet_panels, build_fast_sheet_prompt,
    normalize_fast_sheet_model as normalize_fast_sheet_model, split_contact_sheet,
)
from .slicer import (
    LayerQualityError,
    SlicerTuning,
    _chroma_key_rgba,
    patch_bcpuppet_quality,
    slice_and_pack_bcpuppet,
    validate_partmap,
)


def _draft_dir(avatar_root: Path, draft_id: str) -> Path:
    clean = str(draft_id or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise H3Error("Invalid avatar draft ID.")
    return (Path(avatar_root).resolve() / "_drafts" / clean).resolve()


def draft_sheet_mode(avatar_root: Path, draft_id: str) -> str:
    directory = _draft_dir(avatar_root, draft_id)
    if not (directory / "portrait_sheet.png").is_file() or not (directory / "draft.json").is_file():
        return ""
    meta = json.loads((directory / "draft.json").read_text(encoding="utf-8"))
    return str(meta.get("nextgen_mode", "sheets")) if meta.get("webgl_sheet") else ""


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
    style: str = DEFAULT_AVATAR_STYLE,
    custom_style: str = "",
    custom_aspect: str = "",
    base_model: str = DEFAULT_BASE_IMAGE_MODEL,
    webgl_sheet: bool = False,
    nextgen_mode: str = "sheets",
    sheet_resolution: str = "4K",
    gpt_model: str = "",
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
    if webgl_sheet:
        model_key = "nano_banana"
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

    if webgl_sheet:
        single = nextgen_mode == "single"
        layout = webgl_sheets.SINGLE if single else webgl_sheets.PORTRAIT
        if not single:
            sheet_resolution = "4K"
        webgl_sheets.sheet_options(sheet_resolution, 1)
        report(f"Generating the complete {sheet_resolution} WebGL2 sheet…" if single else
               "Generating WebGL2 portrait and body together in one 4K sheet…")
        character = " ".join((
            st["i2i_lead"] if refs else "", st["style_prompt"],
            " ".join(user_prompt.split()) or "Friendly podcast host.",
            st["framing_prompt"].replace("solid green", "transparent").replace("green headroom", "transparent headroom"),
            "Upright, level head facing straight forward. Eyes open with visible whites and separate brows. "
            "Bangs above brows. Closed neutral mouth. Shoulders level, hands out of frame. No props.",
        ))
        full_prompt = layout.prompt(character)
        reference = None
        if refs:
            try:
                with Image.open(refs[0]) as im:
                    reference = ImageOps.exif_transpose(im).convert("RGBA")
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise H3Error("Could not read the WebGL2 reference image.") from exc
        sheet = webgl_sheets.generate_sheet(
            reference, layout, "2:3" if single else "1:1", ddir, report,
            character=character, resolution=sheet_resolution,
        )
        sheet.accept()
        portrait = sheet.tiles[0].resize((st["width"], st["height"]), Image.Resampling.LANCZOS)
        portrait.save(ddir / "base_preview.png")
        keyed = Image.new("RGB", portrait.size, (0, 177, 64))
        keyed.paste(portrait, mask=portrait.getchannel("A"))
        keyed.save(ddir / "base.png")
    else:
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
                **({"gpt_model": gpt_model} if gpt_model else {}),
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
    if webgl_sheet:
        meta.update(webgl_sheet=True, nextgen_mode=nextgen_mode, sheet_resolution=sheet_resolution)
    elif gpt_model:
        meta["gpt_model"] = gpt_model
    atomic_write_json(ddir / "draft.json", meta)
    return meta


def import_base_avatar_image(
    *,
    avatar_root: Path,
    image_path: str | Path,
    style: str = DEFAULT_AVATAR_STYLE,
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
    ref_ext = src.suffix.lower() if src.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg") else ".png"
    shutil.copy2(src, ddir / f"ref{ref_ext}")

    meta = {
        "draft_id": draft_id,
        "style": style_key,
        "base_model": source_label,
        "width": tw,
        "height": th,
        "user_prompt": "",
        "full_prompt": "",
        "has_reference": True,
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


def pipeline_step_count(pipeline: str, expression_preset: str = "standard", nextgen_mode: str = "sheets") -> int:
    pipe = normalize_pipeline(pipeline)
    if pipe == "nextgen":
        return {"single": 1, "sheets": 2, "layers": len(nextgen.NEXTGEN_PASS_PROMPTS)}[nextgen_mode]
    if pipe == "fast_sheet":
        return 2
    return len(layer_plan(pipe, expression_preset).keys)


def _pack_rendered_layers(
    plan: LayerPlan, directory: Path, *, name: str, style: str, seed: int,
    render: Callable[..., None], auto_regenerate: bool, report: Callable[[str], None],
) -> tuple[bytes, bytes, dict[str, Any] | None]:
    """Allow one hard quality retry and invalidate only failed edits on final failure."""
    specs = _editable_layer_specs()
    retry_seed = -1 if seed < 0 else int(seed) + 101

    def regenerate(key: str, note: str) -> Path | None:
        if key not in specs:
            return None
        render(keys=[key], seed=retry_seed, note=note, resume=False)
        return directory / specs[key]["filename"]

    pack = partial(
        vh_decision.smart_slice_and_pack,
        name=name, style=style, report=report, slice_fn=slice_and_pack_bcpuppet,
        source_paths_by_key={k: directory / specs[k]["filename"] for k in plan.keys},
        **plan.slice_inputs(directory),
    )
    try:
        try:
            return pack(auto_regenerate=auto_regenerate, regenerate_fn=regenerate)
        except LayerQualityError as exc:
            failed = dict.fromkeys(plan.source_key(k) for k in exc.layers)
            keys = [k for k in failed if k in specs]
            if not (auto_regenerate and vh_decision.available() and keys):
                raise
            report(f"Smart QC: Retrying failed layer(s) ({', '.join(keys)}) once…")
            render(
                keys=keys, seed=retry_seed, resume=False,
                note="Make the requested facial change clearly visible and cleanly aligned while keeping untouched pixels identical.",
            )
            return pack(auto_regenerate=False)
    except LayerQualityError as exc:
        checkpoint = directory / "pending.json"
        saved = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.is_file() else {}
        for key in exc.layers:
            saved.pop(plan.source_key(key), None)
        atomic_write_json(checkpoint, saved)
        raise


def _save_nextgen_sources(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    style: str,
    width: int,
    height: int,
    base_path: Path,
    sheets: dict[str, Image.Image],
    generation_info: dict[str, Any],
) -> Path:
    sdir = avatar_store.sources_dir(avatar_id)
    sdir.mkdir(parents=True, exist_ok=True)
    if base_path.is_file():
        shutil.copy2(base_path, sdir / "base.png")

    def save_part(item: tuple[str, Image.Image]) -> str | None:
        pid, im = item
        if im is None:
            return None
        rgba = im if im.mode == "RGBA" else im.convert("RGBA")
        if rgba.getchannel("A").getextrema()[1] < 16:
            return None
        rgba.save(sdir / f"{pid}.png", format="PNG", compress_level=3)
        return pid

    with ThreadPoolExecutor(max_workers=4) as pool:
        saved_parts = [pid for pid in pool.map(save_part, sheets.items()) if pid]
    meta = {
        "pipeline": "nextgen",
        **generation_info,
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


def _generate_and_split_sheet(
    *,
    ddir: Path,
    sheet_model: str,
    prompt: str,
    reference_images: tuple[str, ...],
    reference_base: Image.Image | None,
    runtime: RuntimeConfig,
    report: Callable[[str], None],
) -> tuple[int, int]:
    """Run one 6-in-1 sheet generation call, split into 6 aligned PNG layers, and return (width, height)."""
    model_key = normalize_fast_sheet_model(sheet_model)
    spec = FAST_SHEET_MODELS[model_key]
    report(f"[1/2] Generating 6-in-1 contact sheet with {spec['short_label']}…")
    with private_image_runtime(runtime) as private:
        sheet_out = _run_fast_sheet_model(
            sheet_model=model_key,
            prompt=prompt,
            reference_images=reference_images,
            runtime=private,
            progress=lambda _m: None,
        )
        sheet_dst = ddir / "sheet.png"
        shutil.copyfile(sheet_out, sheet_dst)

    report("[2/2] Splitting & aligning 6 rig panels…")
    with Image.open(sheet_dst) as sheet_im:
        raw_panels = split_contact_sheet(sheet_im, cols=int(spec["cols"]), rows=int(spec["rows"]))
    aligned = align_sheet_panels(raw_panels, reference_base=reference_base)
    # A failed sheet build must not leave valid compact signatures for overwritten PNGs.
    (ddir / "pending.json").unlink(missing_ok=True)
    for key in SHEET_PANEL_KEYS:
        aligned[key].save(ddir / f"{key}.png", "PNG")
    bw, bh = aligned["base"].size
    if not (ddir / "base_preview.png").is_file():
        base_arr = np.asarray(aligned["base"].convert("RGB"), dtype=np.uint8)
        prev_rgb, prev_alpha = _chroma_key_rgba(base_arr)
        Image.fromarray(np.dstack([prev_rgb, prev_alpha]), mode="RGBA").save(ddir / "base_preview.png", "PNG")
    return bw, bh


def generate_fast_sheet_avatar(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    user_prompt: str,
    name: str = "AI Host",
    style: str = DEFAULT_AVATAR_STYLE,
    custom_style: str = "",
    sheet_model: str = DEFAULT_FAST_SHEET_MODEL,
    reference_image_path: Path | None = None,
    auto_regenerate: bool = False,
    auto_upscale: bool = False,
    upscale_model: str = "",
    seed: int = -1,
    steps: int = 12,
    services: Any = None,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Generate a complete rigged virtual host in a single 6-in-1 contact-sheet API call."""
    style_key, _st = resolve_avatar_style(style, custom_style=custom_style)
    model_key = normalize_fast_sheet_model(sheet_model)
    spec = FAST_SHEET_MODELS[model_key]
    display_name = " ".join(str(name or "AI Host").split())[:60] or "AI Host"

    draft_id = f"avd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ddir = _draft_dir(avatar_store.root, draft_id)
    ddir.mkdir(parents=True, exist_ok=True)

    refs: tuple[str, ...] = ()
    raw_ref: Path | None = None
    if reference_image_path is not None and Path(reference_image_path).is_file():
        ref_ext = Path(reference_image_path).suffix.lower()
        if ref_ext not in (".png", ".webp", ".jpg", ".jpeg"):
            ref_ext = ".png"
        ref_copy = ddir / f"ref{ref_ext}"
        shutil.copy2(reference_image_path, ref_copy)
        refs = (str(ref_copy),)
        raw_ref = ref_copy

    sheet_prompt = build_fast_sheet_prompt(
        user_prompt,
        style=style_key,
        custom_style=custom_style,
        sheet_model=model_key,
        has_reference=bool(refs),
        from_base_draft=False,
    )

    with path_lock(ddir):
        cw, ch = _generate_and_split_sheet(
            ddir=ddir,
            sheet_model=model_key,
            prompt=sheet_prompt,
            reference_images=refs,
            reference_base=None,
            runtime=runtime,
            report=report,
        )
        base_png = ddir / "base.png"
        plan = layer_plan("fast_sheet", "full")
        fallback_edit_model = spec["provider"] if spec["provider"] in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
        eff_steps = max(6, min(30, int(steps or 12)))
        render = partial(
            _render_layers, base=base_png, output=ddir, width=cw, height=ch, edit_model=fallback_edit_model,
            snapback=True, steps=eff_steps, services=services, runtime=runtime, report=report,
        )
        report("Slicing 6-in-1 sheet & packing .bcpuppet archive…")
        puppet_bytes, thumb_webp, decision_report = _pack_rendered_layers(
            plan, ddir, name=display_name, style=style_key, seed=seed, render=render,
            auto_regenerate=bool(auto_regenerate), report=report,
        )
        entry = avatar_store.import_custom_bcpuppet(f"{display_name}.bcpuppet", puppet_bytes, display_name=display_name)
        podcast_avatars._atomic_write_bytes(avatar_store.custom_dir / f"{entry['id']}.webp", thumb_webp)
        _save_avatar_sources(
            avatar_store=avatar_store, avatar_id=entry["id"], style=style_key, width=cw, height=ch,
            snapback=True, steps=eff_steps, base_path=base_png, plan=plan, expression_preset="full",
        )
        raw_prompt = str(user_prompt or "").strip()
        if raw_prompt or raw_ref is not None:
            entry = avatar_store.set_creation_source(
                entry["id"],
                prompt=raw_prompt if raw_prompt else None,
                ref_image_path=raw_ref,
            )
        meta = {
            "draft_id": draft_id,
            "style": style_key,
            "base_model": model_key,
            "pipeline": "fast_sheet",
            "sheet_model": model_key,
            "width": cw,
            "height": ch,
            "user_prompt": user_prompt,
            "full_prompt": sheet_prompt,
            "has_reference": bool(refs),
            "built_avatar_id": entry["id"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        atomic_write_json(ddir / "draft.json", meta)

    entry["has_sources"] = True
    if isinstance(decision_report, dict):
        entry["decision"] = decision_report
    avatar_store.prepare_small_textures(entry["id"], puppet_bytes)
    if auto_upscale:
        from h3_gpu import comfy_enabled, supports_local_gpu

        local_flash = (services is None or not comfy_enabled()) and supports_local_gpu("kandinsky_imagesr_flash")
        if services is not None or local_flash:
            chosen_up = upscale_model or (KANDINSKY_IMAGESR_FLASH_2X if local_flash else DEFAULT_AVATAR_UPSCALE_MODEL)
            report(f"Auto 2× upscaling Fast 6-in-1 panels with {chosen_up}…")
            entry, up_info = upscale_avatar_sources_and_rebundle(
                avatar_store=avatar_store,
                avatar_id=entry["id"],
                upscale_model=chosen_up,
                services=services,
                runtime=runtime,
                project=project,
                report=report,
            )
            entry["has_sources"] = True
            entry["upscale"] = up_info
            if isinstance(decision_report, dict):
                entry["decision"] = decision_report
    return entry


def build_puppet_from_draft(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    draft_id: str,
    name: str,
    expression_preset: str = "standard",
    edit_model: str = DEFAULT_EDIT_IMAGE_MODEL,
    pipeline: str = DEFAULT_BUILD_PIPELINE,
    nextgen_mode: str = "",
    sheet_resolution: str = "4K",
    sheet_upscale: int = 1,
    sheet_upscaler: str = "lanczos",
    sheet_model: str = DEFAULT_FAST_SHEET_MODEL,
    snapback: bool = True,
    auto_regenerate: bool = False,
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
    edit_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
    edit_spec = EDIT_IMAGE_MODELS[edit_key]
    display_name = " ".join(str(name or "AI Host").split())[:60] or "AI Host"

    if pipe not in ("nextgen", "fast_sheet") and project is not None and edit_spec.get("requires_gpu", True):
        haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    with path_lock(ddir):
        if pipe == "nextgen":
            source_base = ddir / "base_preview.png" if (ddir / "base_preview.png").is_file() else base_png
            nextgen_mode = nextgen_mode or meta.get("nextgen_mode") or "sheets"
            reuse_sheet = meta.get("webgl_sheet") and meta.get("nextgen_mode", "sheets") == nextgen_mode
            if reuse_sheet:
                sheet_resolution = meta.get("sheet_resolution", "4K")
            sheets, canvas_size, ng_warnings, qa_info = nextgen.run_nextgen_split(
                source_base,
                cache_dir=ddir / "nb3_cache",
                mode=nextgen_mode,
                portrait_sheet=ddir / "portrait_sheet.png" if reuse_sheet else None,
                resolution=sheet_resolution, upscale=sheet_upscale,
                upscaler=sheet_upscaler, runtime=runtime,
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
            decision_report = qa_info.get("decision")
            save_sources = partial(
                _save_nextgen_sources, avatar_store=avatar_store, style=style,
                width=canvas_size[0], height=canvas_size[1], base_path=source_base, sheets=sheets,
                generation_info={k: qa_info[k] for k in ("generation_mode", "image_sizes", "sheet_upscale", "sheet_upscaler", "working_cell") if k in qa_info},
            )
        elif pipe == "fast_sheet":
            s_model = normalize_fast_sheet_model(sheet_model)
            s_spec = FAST_SHEET_MODELS[s_model]
            sheet_prompt = build_fast_sheet_prompt(
                str(meta.get("user_prompt") or ""),
                style=style,
                sheet_model=s_model,
                has_reference=True,
                from_base_draft=True,
            )
            with Image.open(base_png) as ref_im:
                ref_base_rgb = ref_im.convert("RGB")
            cw, ch = _generate_and_split_sheet(
                ddir=ddir,
                sheet_model=s_model,
                prompt=sheet_prompt,
                reference_images=(str(base_png),),
                reference_base=ref_base_rgb,
                runtime=runtime,
                report=report,
            )
            plan = layer_plan("fast_sheet", "full")
            eff_steps = max(6, min(30, int(steps or 12)))
            fallback_edit = s_spec["provider"] if s_spec["provider"] in EDIT_IMAGE_MODELS else edit_key
            render = partial(
                _render_layers, base=base_png, output=ddir, width=cw, height=ch, edit_model=fallback_edit,
                snapback=bool(snapback), steps=eff_steps, services=services, runtime=runtime, report=report,
            )
            report("Slicing 6-in-1 sheet & packing .bcpuppet archive…")
            puppet_bytes, thumb_webp, decision_report = _pack_rendered_layers(
                plan, ddir, name=display_name, style=style, seed=seed, render=render,
                auto_regenerate=bool(auto_regenerate), report=report,
            )
            save_sources = partial(
                _save_avatar_sources, avatar_store=avatar_store, style=style, width=cw, height=ch,
                snapback=bool(snapback), steps=eff_steps, base_path=base_png, plan=plan,
                expression_preset="full",
            )
        else:
            plan = layer_plan(pipe, expression_preset)
            eff_steps = max(6, min(30, int(steps or 12)))
            render = partial(
                _render_layers, base=base_png, output=ddir, width=cw, height=ch, edit_model=edit_key,
                snapback=bool(snapback), steps=eff_steps, services=services, runtime=runtime, report=report,
            )
            render(keys=plan.keys, seed=seed, resume=True)
            report("Slicing multiplexed layers & packing .bcpuppet archive…")
            puppet_bytes, thumb_webp, decision_report = _pack_rendered_layers(
                plan, ddir, name=display_name, style=style, seed=seed, render=render,
                auto_regenerate=bool(auto_regenerate), report=report,
            )
            save_sources = partial(
                _save_avatar_sources, avatar_store=avatar_store, style=style, width=cw, height=ch,
                snapback=bool(snapback), steps=eff_steps, base_path=base_png, plan=plan,
                expression_preset=expression_preset,
            )

        entry = avatar_store.import_custom_bcpuppet(f"{display_name}.bcpuppet", puppet_bytes, display_name=display_name)
        podcast_avatars._atomic_write_bytes(avatar_store.custom_dir / f"{entry['id']}.webp", thumb_webp)
        save_sources(avatar_id=entry["id"])
        raw_prompt = str(meta.get("user_prompt") or "").strip()
        raw_ref = next(
            (cand for ext in (".png", ".webp", ".jpg", ".jpeg") if (cand := ddir / f"ref{ext}").is_file()),
            None,
        )
        if raw_prompt or raw_ref is not None:
            entry = avatar_store.set_creation_source(
                entry["id"],
                prompt=raw_prompt if raw_prompt else None,
                ref_image_path=raw_ref,
            )
        meta["built_avatar_id"] = entry["id"]
        atomic_write_json(meta_path, meta)
        if pipe != "nextgen":
            (ddir / "pending.json").unlink(missing_ok=True)

    entry["has_sources"] = True
    if isinstance(decision_report, dict):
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
    plan: LayerPlan,
    expression_preset: str,
) -> Path:
    sdir = avatar_store.sources_dir(avatar_id)
    sdir.mkdir(parents=True, exist_ok=True)
    for key in ["base", *plan.keys]:
        src = base_path.parent / f"{key}.png"
        if src.is_file():
            shutil.copy2(src, sdir / src.name)
    sheet_src = base_path.parent / "sheet.png"
    if plan.pipeline == "fast_sheet" and sheet_src.is_file():
        shutil.copy2(sheet_src, sdir / "sheet.png")
    saved_exprs = [
        expr for expr, key in plan.expressions.items()
        if plan.pipeline in ("compact", "fast_sheet") or (base_path.parent / f"{key}.png").is_file()
    ]
    meta = {
        "pipeline": plan.pipeline,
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
    if pipeline in ("compact", "fast_sheet"):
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
        if pipeline in ("compact", "fast_sheet"):
            show_keys = layer_plan(pipeline, str(meta.get("expression_preset") or "standard")).keys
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
    skip_decision: bool = False,
    reuse_tuning: dict[str, Any] | None = None,
    preserve_decision: dict[str, Any] | None = None,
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
                    qa_info={
                        "generation_mode": meta.get("generation_mode", "layers"),
                        **{k: meta[k] for k in ("image_sizes", "sheet_upscale", "sheet_upscaler", "working_cell") if k in meta},
                    },
                )
            updated = avatar_store.update_custom_bcpuppet(avatar_id, puppet_bytes, thumb_webp=thumb_webp)
            meta["dirty"] = False
            meta["rig_version"] = podcast_avatars.HOST_RIG_VERSION
            atomic_write_json(sdir / "meta.json", meta)
            avatar_store.prepare_small_textures(avatar_id, puppet_bytes)
            return updated

        plan = layer_plan(pipeline, saved_dir=sdir)
        compact = plan.pipeline in ("compact", "fast_sheet")
        for key in ("partmap", "bald", plan.lids):
            if not (sdir / f"{key}.png").is_file():
                kind = "source" if compact else "core source"
                raise H3Error(f"Missing required {kind} layer '{key}.png'; regenerate it before rebundling.")

        if upgrade:
            current = avatar_store.read_model_json(avatar_id)
            for layer in current["layers"]:
                if layer.get("expression") and layer["expression"] not in plan.expressions:
                    raise H3Error("Missing expression source. The current host was kept.")
                if layer.get("role") == "mouth":
                    missing = set(layer.get("visemes") or []) - {"closed"} - plan.mouths.keys()
                    if compact and "open" in plan.mouths:
                        missing.discard("half")  # synthesized locally from the open shape
                    if missing:
                        raise H3Error("Missing mouth source. The current host was kept.")

        label = "multiplexed layers" if compact else "layers"
        report(f"Re-slicing {label} & repacking .bcpuppet archive…")
        if skip_decision:
            tuning = SlicerTuning().with_patch(reuse_tuning)
            puppet_bytes, thumb_webp = slice_and_pack_bcpuppet(
                name=display_name, style=style, tuning=tuning, **plan.slice_inputs(sdir),
            )
            if isinstance(preserve_decision, dict):
                puppet_bytes = patch_bcpuppet_quality(puppet_bytes, decision_report=preserve_decision)
        else:
            puppet_bytes, thumb_webp, _dec = vh_decision.smart_slice_and_pack(
                name=display_name, style=style, auto_regenerate=False,
                slice_fn=slice_and_pack_bcpuppet, report=report, **plan.slice_inputs(sdir),
            )
        updated = avatar_store.update_custom_bcpuppet(
            avatar_id,
            puppet_bytes,
            thumb_webp=thumb_webp,
        )
        meta["expressions"] = list(plan.expressions)
        meta["width"] = int(bw)
        meta["height"] = int(bh)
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


DEFAULT_AVATAR_UPSCALE_MODEL = KANDINSKY_IMAGESR_2X
KANDINSKY_IMAGESR_FLASH_2X_BF16 = "Kandinsky ImageSR Flash 2x BF16"
KANDINSKY_IMAGESR_FLASH_4X_BF16 = "Kandinsky ImageSR Flash 4x BF16"
AVATAR_UPSCALE_KANDINSKY_ORDER: tuple[str, ...] = (
    KANDINSKY_IMAGESR_2X,
    KANDINSKY_IMAGESR_FLASH_2X,
    KANDINSKY_IMAGESR_FLASH_2X_BF16,
    KANDINSKY_IMAGESR_4X,
    KANDINSKY_IMAGESR_FLASH_4X,
    KANDINSKY_IMAGESR_FLASH_4X_BF16,
)
AVATAR_UPSCALE_FLASH_SPECS: dict[str, tuple[str, int, str, str]] = {
    # id: (comfy_option, scale, precision, comfy_model_label)
    KANDINSKY_IMAGESR_FLASH_2X: (KANDINSKY_IMAGESR_FLASH_2X, 2, "int8", "Flash 2B INT8 ConvRot"),
    KANDINSKY_IMAGESR_FLASH_2X_BF16: (KANDINSKY_IMAGESR_FLASH_2X, 2, "bf16", "Flash 2B BF16"),
    KANDINSKY_IMAGESR_FLASH_4X: (KANDINSKY_IMAGESR_FLASH_4X, 4, "int8", "Flash 2B INT8 ConvRot"),
    KANDINSKY_IMAGESR_FLASH_4X_BF16: (KANDINSKY_IMAGESR_FLASH_4X, 4, "bf16", "Flash 2B BF16"),
}
AVATAR_UPSCALE_MODELS: tuple[str, ...] = (
    *AVATAR_UPSCALE_KANDINSKY_ORDER,
    *SEEDVR2_MODEL_CHOICES,
)


def normalize_avatar_upscale_model(raw: str | None) -> str:
    clean = str(raw or "").strip()
    return clean if clean in AVATAR_UPSCALE_MODELS else DEFAULT_AVATAR_UPSCALE_MODEL


def avatar_upscale_models(*, gpu_available: bool, local_flash_available: bool = False) -> list[dict[str, Any]]:
    """Return selectable GPU image upscalers for post-generation virtual host upscaling."""
    kandinsky_labels = {
        KANDINSKY_IMAGESR_2X: "Kandinsky ImageSR 2x (4B · Default)",
        KANDINSKY_IMAGESR_FLASH_2X: "Kandinsky ImageSR Flash 2x (2B · INT8 ConvRot)",
        KANDINSKY_IMAGESR_FLASH_2X_BF16: "Kandinsky ImageSR Flash 2x (2B · BF16)",
        KANDINSKY_IMAGESR_4X: "Kandinsky ImageSR 4x (4B)",
        KANDINSKY_IMAGESR_FLASH_4X: "Kandinsky ImageSR Flash 4x (2B · INT8 ConvRot)",
        KANDINSKY_IMAGESR_FLASH_4X_BF16: "Kandinsky ImageSR Flash 4x (2B · BF16)",
    }
    items: list[dict[str, Any]] = []
    for mid in AVATAR_UPSCALE_KANDINSKY_ORDER:
        scale = (
            AVATAR_UPSCALE_FLASH_SPECS[mid][1]
            if mid in AVATAR_UPSCALE_FLASH_SPECS
            else int(INPUT_IMAGE_KANDINSKY_SCALES[mid])
        )
        items.append({
            "id": mid,
            "label": kandinsky_labels.get(mid, mid),
            "scale": scale,
            "requires_gpu": True,
            "available": bool(gpu_available or (local_flash_available and mid in AVATAR_UPSCALE_FLASH_SPECS)),
        })
    for mid in SEEDVR2_MODEL_CHOICES:
        items.append({
            "id": mid,
            "label": f"SeedVR2 · {mid} (2x)",
            "scale": 2,
            "requires_gpu": True,
            "available": bool(gpu_available),
        })
    return items


def upscale_avatar_sources_and_rebundle(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    upscale_model: str = DEFAULT_AVATAR_UPSCALE_MODEL,
    creativity: int = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    seed: int = -1,
    force_offload: bool = False,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Upscale all saved source layer images (e.g. the 6 Fast 6-in-1 panels) and rebundle `.bcpuppet`."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")

    from h3_gpu import comfy_enabled, supports_local_gpu

    model_choice = normalize_avatar_upscale_model(upscale_model)
    flash_spec = AVATAR_UPSCALE_FLASH_SPECS.get(model_choice)
    use_local_flash = (services is None or not comfy_enabled()) and supports_local_gpu("kandinsky_imagesr_flash")
    if use_local_flash:
        if flash_spec is None:
            raise H3Error(
                f"{model_choice} requires Studio GPU (ComfyUI). "
                "Select Kandinsky ImageSR Flash 2x/4x (INT8 ConvRot or BF16) on local Workshop GPU."
            )
    elif services is None:
        raise H3Error("Local GPU image upscaling services are unavailable in this runtime.")

    comfy_option = flash_spec[0] if flash_spec is not None else model_choice
    comfy_model_label = flash_spec[3] if flash_spec is not None else None
    is_kandinsky = comfy_option in INPUT_IMAGE_KANDINSKY_SCALES
    scale = flash_spec[1] if flash_spec is not None else (int(INPUT_IMAGE_KANDINSKY_SCALES[comfy_option]) if is_kandinsky else 2)
    creativity_val = max(0, min(8, int(creativity if creativity is not None else KANDINSKY_IMAGESR_DEFAULT_CREATIVITY)))

    sdir = avatar_store.sources_dir(avatar_id)
    with path_lock(sdir):
        base_png = sdir / "base.png"
        if not base_png.is_file():
            raise H3Error(
                "This virtual host has no saved source images to upscale."
            )
        meta = _source_metadata(sdir)
        pipeline = str(meta.get("pipeline") or "classic")
        if pipeline == "nextgen":
            raise H3Error(
                "Next-Gen WebGL2 hosts are already 2K RGBA part sheets and cannot be RGB-upscaled."
            )

        plan = layer_plan(pipeline, saved_dir=sdir)
        all_keys = [k for k in dict.fromkeys(("base", *plan.keys)) if (sdir / f"{k}.png").is_file()]
        rgb_keys = [k for k in all_keys if k != "partmap"]
        has_partmap = "partmap" in all_keys
        if not rgb_keys:
            raise H3Error("No source portrait images found to upscale.")

        with Image.open(base_png) as bim:
            old_w, old_h = ImageOps.exif_transpose(bim).size
        for key in rgb_keys:
            with Image.open(sdir / f"{key}.png") as im:
                iw, ih = ImageOps.exif_transpose(im).size
            if is_kandinsky:
                check_kandinsky_imagesr_size(comfy_option, iw, ih)
            elif max(iw, ih) * scale > KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE:
                raise H3Error(
                    f"{model_choice} would produce {iw * scale}×{ih * scale}, over the "
                    f"{KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE}-pixel limit."
                )

        if project is not None and not use_local_flash:
            haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

        if use_local_flash:
            from h3_app.imaging import kandinsky_imagesr as local_kandinsky

            if force_offload:
                report("Unloading resident GPU models…")
                from h3_app.gpu_runtime import release_local_gpu_workers

                release_local_gpu_workers()
            resolved_paths = local_kandinsky.upscale_images(
                [(key, sdir / f"{key}.png") for key in rgb_keys],
                scale=float(scale),
                creativity=float(creativity_val),
                precision=flash_spec[2],
                runtime=runtime,
                free_gpu=None,
                report=report,
            )
            resolved = {key: str(path) for key, path in resolved_paths.items()}
        else:
            from h3_app.catalog import SEEDVR2_UPSCALE
            from h3_app.progress import no_progress
            from h3_app.status import StageTimings
            from h3_app.tela_sidecar import (
                build_upscaler_tela_command,
                can_route_upscaler_to_tela,
                shared_tela_server,
            )

            use_tela_seedvr2 = (
                not is_kandinsky
                and runtime is not None
                and can_route_upscaler_to_tela(SEEDVR2_UPSCALE, runtime, seedvr2_model=model_choice)[0]
            )
            if use_tela_seedvr2:
                report(f"Preparing {model_choice} weights for Tela…")
                models_cfg = services.models.load_model_config()
                services.models.ensure_seedvr2_upscale_models(models_cfg, model_choice)
                actual_seed = random.randrange(0, 2**63 - 1) if int(seed) < 0 else int(seed)
                output_token = uuid.uuid4().hex
                resolved = {}
                for idx, key in enumerate(rgb_keys, 1):
                    report(f"Upscaling {key} ({idx}/{len(rgb_keys)}) with {model_choice} (Tela)…")
                    src_path = sdir / f"{key}.png"
                    target_png = (
                        Path(runtime.output_dir)
                        / "h3"
                        / "input_upscale"
                        / f"avatar_{output_token}_{key}.png"
                    ).resolve()
                    timings = StageTimings(
                        f"SeedVR2 {model_choice}",
                        time.monotonic(),
                        f"Upscaling {key} (Tela)",
                    )
                    gen = shared_tela_server(runtime).run_cli_render(
                        lambda binary, pending, src=src_path: build_upscaler_tela_command(
                            binary,
                            runtime,
                            option=SEEDVR2_UPSCALE,
                            source_path=src,
                            output_path=pending,
                            seed=actual_seed,
                            scale=float(scale),
                            seedvr2_model=model_choice,
                            is_image=True,
                        ),
                        target_png,
                        stage_label=f"Upscaling {key} with SeedVR2 {model_choice} (Tela)",
                        started=time.monotonic(),
                        timings=timings,
                        progress=no_progress,
                    )
                    try:
                        while True:
                            next(gen)
                    except StopIteration as stop:
                        resolved[key] = str(stop.value)
                    finally:
                        timings.finish()
            else:
                report(f"Checking {model_choice} nodes…")
                available_nodes = set(services.execution.object_info())
                required_nodes = (
                    required_kandinsky_imagesr_nodes(comfy_model_label or comfy_option)
                    if is_kandinsky
                    else required_seedvr2_image_upscale_nodes()
                )
                missing = required_nodes - available_nodes
                if missing:
                    raise H3Error(
                        f"{model_choice} requires current ComfyUI nodes: " + ", ".join(sorted(missing))
                    )

                report(f"Preparing {model_choice} weights…")
                if is_kandinsky:
                    services.models.ensure_model_keys(kandinsky_imagesr_model_keys(comfy_option, comfy_model_label))
                    models_cfg = None
                else:
                    models_cfg = services.models.load_model_config()
                    services.models.ensure_seedvr2_upscale_models(models_cfg, model_choice)

                if force_offload:
                    report("Unloading resident GPU models…")
                    services.models.unload_comfy_models()

                staged_rgb: list[tuple[str, str]] = [
                    (key, services.media.stage_file(str(sdir / f"{key}.png"), "avatar_upscale"))
                    for key in rgb_keys
                ]
                output_token = uuid.uuid4().hex
                if is_kandinsky:
                    graph = build_kandinsky_imagesr_graph(
                        option=comfy_option,
                        source_images=staged_rgb,
                        creativity=creativity_val,
                        model_choice=comfy_model_label,
                        output_token=output_token,
                    )
                else:
                    actual_seed = random.randrange(0, 2**63 - 1) if int(seed) < 0 else int(seed)
                    graph = build_seedvr2_image_upscale_graph(
                        source_images=[(key, staged_path, float(scale)) for key, staged_path in staged_rgb],
                        seed=actual_seed,
                        models=models_cfg,
                        model_choice=model_choice,
                        output_token=output_token,
                    )

                report(f"Upscaling {len(rgb_keys)} source images with {model_choice}…")
                client_id = str(uuid.uuid4())
                queued_at = time.time()
                prompt_id = services.execution.submit_prompt(graph, client_id)
                for stage, _completed, _total, _step, _step_total in services.execution.poll_comfy_progress(prompt_id, graph):
                    if stage:
                        report(f"Upscaling ({model_choice}): {stage}")
                history = services.execution.wait_for_history(prompt_id)
                resolved = resolve_seedvr2_input_upscale_outputs(
                    history,
                    queued_at,
                    output_token,
                    rgb_keys,
                    context=OutputContext(runtime),
                )

        report("Aligning upscaled layers & categorical partmap…")
        with TemporaryDirectory(dir=sdir, prefix=".upscale-") as temp:
            staged_dir = Path(temp)
            with Image.open(resolved["base"]) as base_up:
                base_rgb_im = ImageOps.exif_transpose(base_up).convert("RGB")
                new_w, new_h = base_rgb_im.size
                base_rgb_im.save(staged_dir / "base.png", "PNG")

            files_to_publish = ["base.png"]
            for key in rgb_keys:
                if key == "base":
                    continue
                with Image.open(resolved[key]) as up_im:
                    rgb_im = ImageOps.exif_transpose(up_im).convert("RGB")
                    if rgb_im.size != (new_w, new_h):
                        rgb_im = rgb_im.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    rgb_im.save(staged_dir / f"{key}.png", "PNG")
                files_to_publish.append(f"{key}.png")

            if has_partmap:
                # Preserve exact 13-color categorical segmentation labels without interpolation artifacts.
                with Image.open(sdir / "partmap.png") as pm_im:
                    pm_up = pm_im.convert("RGB").resize((new_w, new_h), Image.Resampling.NEAREST)
                    pm_up.save(staged_dir / "partmap.png", "PNG")
                files_to_publish.append("partmap.png")

            meta.update(
                width=int(new_w),
                height=int(new_h),
                dirty=True,
                upscaled_with=model_choice,
                upscaled_from=[int(old_w), int(old_h)],
            )
            atomic_write_json(staged_dir / "meta.json", meta)
            files_to_publish.append("meta.json")
            _publish_sources(staged_dir, sdir, files_to_publish)

        for tmp_out in resolved.values():
            try:
                Path(tmp_out).unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(avatar_store.root / ".small" / entry["id"] / "sources", ignore_errors=True)

        existing_decision: dict[str, Any] | None = None
        try:
            existing_model = avatar_store.read_model_json(entry["id"])
            raw_dec = (existing_model.get("quality") or {}).get("decision")
            if isinstance(raw_dec, dict):
                existing_decision = raw_dec
        except Exception:
            existing_decision = None

        report("Re-slicing upscaled layers & rebundling .bcpuppet…")
        updated = rebundle_avatar_from_sources(
            avatar_store=avatar_store,
            avatar_id=entry["id"],
            skip_decision=existing_decision is not None,
            reuse_tuning=(existing_decision.get("tuning") if existing_decision else None),
            preserve_decision=existing_decision,
            report=report,
        )

    upscale_info = {
        "model": model_choice,
        "scale": scale,
        "from": [int(old_w), int(old_h)],
        "to": [int(new_w), int(new_h)],
        "count": len(all_keys),
    }
    return updated, upscale_info
