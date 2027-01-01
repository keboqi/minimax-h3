"""Kandinsky3D client, option normalization, cutout preview, and 3D orchestration via `h3-serve`."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryDirectory
import threading
from typing import Any, Callable, Iterator, Sequence
import uuid

from h3_app.catalog import (
    KANDINSKY3D_BACKGROUND_MODES,
    KANDINSKY3D_DEFAULT_BACKGROUND_MODE,
    KANDINSKY3D_DEFAULT_FACE_PRESET,
    KANDINSKY3D_DEFAULT_MAX_FACES,
    KANDINSKY3D_FACE_PRESET_LABELS,
    KANDINSKY3D_FACE_PRESETS,
    KANDINSKY3D_MAX_FACES,
    KANDINSKY3D_MIN_FACES,
)
from h3_app.errors import H3Error
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, detect_local_gpu, supports_local_gpu

from .cutout import (
    _decode_sam31_mask_arrays,
    _merge_sam31_subject_masks,
    apply_mask_to_rgba_png,
    extract_clean_background_mask,
    image_has_alpha as _image_has_alpha,
    inspect_conditioning_source,
    load_mask_bytes as _load_mask_bytes,
)
from .weights import (
    DINO_FALLBACK_FILENAME,
    DINO_FALLBACK_MODEL_ID,
    DINO_FALLBACK_REVISION,
    DINO_MODEL_ID,
    DINO_REVISION,
    GEO_MODEL_ID,
    GEO_REQUIRED_SUBDIRS,
    GEO_REVISION,
    RMBG_MODEL_ID,
    RMBG_REVISION,
    TEX_MODEL_ID,
    TEX_REQUIRED_SUBDIRS,
    TEX_REVISION,
    convert_dinov3_pth_to_hf_dir,
    convert_dinov3_pth_to_hf_state_dict,
    dino_bundle_dir,
    dino_weights_ready,
    download_dino,
    download_geo,
    download_rmbg,
    download_tex,
    ensure_dino_weights,
    ensure_geo_weights,
    ensure_rmbg_weights,
    ensure_tex_weights,
    geo_bundle_dir,
    geo_weights_ready,
    models_dir,
    rmbg_bundle_dir,
    rmbg_weights_ready,
    tex_bundle_dir,
    tex_weights_ready,
    with_online_hf_env as _with_online_hf_env,
)

LABEL = "Kandinsky3D"
FAMILY = "kandinsky3d"
GEO_HEADROOM_MIB = 18.0 * 1024.0
GEO_STAGED_HEADROOM_MIB = 15.5 * 1024.0
GEO_RESIDENT_HEADROOM_MIB = 32.0 * 1024.0
TEX_HEADROOM_MIB = 24.0 * 1024.0
TEX_MODEL_OFFLOAD_HEADROOM_MIB = 20.0 * 1024.0
TEX_SEQUENTIAL_HEADROOM_MIB = 12.0 * 1024.0
DEFAULT_SAM31_FOREGROUND_PROMPT = ""

__all__ = [
    "DEFAULT_SAM31_FOREGROUND_PROMPT",
    "DINO_FALLBACK_FILENAME",
    "DINO_FALLBACK_MODEL_ID",
    "DINO_FALLBACK_REVISION",
    "DINO_MODEL_ID",
    "DINO_REVISION",
    "FAMILY",
    "GEO_HEADROOM_MIB",
    "GEO_MODEL_ID",
    "GEO_REQUIRED_SUBDIRS",
    "GEO_REVISION",
    "KANDINSKY3D_DEFAULT_FACE_PRESET",
    "KANDINSKY3D_DEFAULT_MAX_FACES",
    "KANDINSKY3D_FACE_PRESET_LABELS",
    "KANDINSKY3D_FACE_PRESETS",
    "LABEL",
    "RMBG_MODEL_ID",
    "RMBG_REVISION",
    "RequestFailed",
    "TEX_HEADROOM_MIB",
    "TEX_MODEL_ID",
    "TEX_REQUIRED_SUBDIRS",
    "TEX_REVISION",
    "apply_mask_to_rgba_png",
    "convert_dinov3_pth_to_hf_dir",
    "convert_dinov3_pth_to_hf_state_dict",
    "dino_bundle_dir",
    "dino_weights_ready",
    "download_dino",
    "download_geo",
    "download_rmbg",
    "download_tex",
    "ensure_dino_weights",
    "ensure_geo_weights",
    "ensure_rmbg_weights",
    "ensure_tex_weights",
    "extract_clean_background_mask",
    "extract_foreground_mask_via_sam31",
    "generate_mesh",
    "geo_bundle_dir",
    "geo_weights_ready",
    "image_to_3d",
    "inspect_conditioning_source",
    "loaded_models",
    "models_dir",
    "parse_kandinsky3d_options",
    "preview_conditioning_cutout",
    "release_for_job",
    "render_turnaround",
    "resolve_face_preset",
    "resolve_seed",
    "rmbg_bundle_dir",
    "rmbg_weights_ready",
    "stop",
    "tex_bundle_dir",
    "tex_weights_ready",
    "texture_mesh",
    "write_preview_sidecar",
]

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def resolve_seed(seed: int | None) -> int:
    """Resolve `None` or negative (`-1`) seeds to a fresh non-negative 31-bit integer."""
    if seed is None:
        return secrets.randbelow(2**31 - 1)
    val = int(seed)
    return secrets.randbelow(2**31 - 1) if val < 0 else val


def _detected_local_vram_gib() -> float:
    info = detect_local_gpu()
    return (float(info[1]) / 1024.0) if info is not None and info[1] > 0 else 0.0


def _estimate_geo_footprint_mib(placement: str | None) -> float:
    """Estimate Geometry VRAM reservation matching `_resolve_geo_placement` on the active GPU."""
    eff = str(placement or "auto").strip().lower()
    if eff == "resident":
        return GEO_RESIDENT_HEADROOM_MIB
    if eff == "staged":
        return GEO_STAGED_HEADROOM_MIB
    vram_gib = _detected_local_vram_gib()
    if vram_gib >= 40.0:
        return GEO_RESIDENT_HEADROOM_MIB
    if vram_gib > 0.0:
        return GEO_STAGED_HEADROOM_MIB
    return GEO_HEADROOM_MIB


def _estimate_tex_footprint_mib(offload: str | None) -> float:
    """Estimate Texture VRAM reservation matching `_resolve_tex_offload` on the active GPU."""
    eff = str(offload or "auto").strip().lower()
    if eff == "sequential":
        return TEX_SEQUENTIAL_HEADROOM_MIB
    if eff == "model":
        return TEX_MODEL_OFFLOAD_HEADROOM_MIB
    if eff == "none":
        return TEX_HEADROOM_MIB
    vram_gib = _detected_local_vram_gib()
    if vram_gib >= 32.0:
        return TEX_HEADROOM_MIB
    if vram_gib >= 20.0:
        return TEX_MODEL_OFFLOAD_HEADROOM_MIB
    if vram_gib > 0.0:
        return TEX_SEQUENTIAL_HEADROOM_MIB
    return TEX_HEADROOM_MIB


def _local_serve_media_dir(mgr: Any) -> Path | None:
    """Return local `h3-serve`'s pre-authorized `media_dir` when running on the same host."""
    settings = getattr(mgr, "settings", None)
    if settings is None or getattr(settings, "endpoint_url", ""):
        return None
    media_dir = getattr(settings, "media_dir", None)
    return media_dir if isinstance(media_dir, Path) else None


@contextmanager
def _staged_local_input(mgr: Any, src: Path, suffix: str | None = None) -> Iterator[Path | None]:
    """Hardlink (or copy) a local media file into `mgr.settings.media_dir` for zero-base64 IPC."""
    media_dir = _local_serve_media_dir(mgr)
    if media_dir is None:
        yield None
        return
    scratch = media_dir / "mesh3d_ipc"
    try:
        scratch.mkdir(parents=True, exist_ok=True)
    except OSError:
        yield None
        return
    ext = suffix if suffix is not None else (src.suffix.lower() or ".bin")
    staged = scratch / f"in_{uuid.uuid4().hex}{ext}"
    try:
        try:
            os.link(src, staged)
        except OSError:
            shutil.copyfile(src, staged)
        yield staged
    except OSError:
        yield None
    finally:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass


def resolve_face_preset(
    face_preset: Any = None,
    raw_faces: Any = None,
    *,
    strict: bool = False,
    default_faces: int = KANDINSKY3D_DEFAULT_MAX_FACES,
) -> tuple[str, int]:
    """Resolve `(face_preset, max_faces)` from an optional named preset and/or numeric budget."""
    valid_ids = (*KANDINSKY3D_FACE_PRESETS.keys(), "custom")
    preset = str(face_preset or "").strip().lower()
    if preset and preset not in valid_ids:
        if strict:
            raise H3Error(f"Choose a valid mesh detail preset ({', '.join(valid_ids)}).")
        preset = ""

    if preset in KANDINSKY3D_FACE_PRESETS:
        return preset, KANDINSKY3D_FACE_PRESETS[preset]

    if raw_faces in (None, ""):
        max_faces = int(default_faces)
    else:
        try:
            max_faces = int(raw_faces)
        except (TypeError, ValueError) as exc:
            if strict:
                raise H3Error("Max faces must be a whole number.") from exc
            max_faces = int(default_faces)
        else:
            if strict and not KANDINSKY3D_MIN_FACES <= max_faces <= KANDINSKY3D_MAX_FACES:
                raise H3Error(
                    f"Max faces must be between {KANDINSKY3D_MIN_FACES:,} and {KANDINSKY3D_MAX_FACES:,}."
                )
            max_faces = max(KANDINSKY3D_MIN_FACES, min(KANDINSKY3D_MAX_FACES, max_faces))

    if preset == "custom":
        return "custom", max_faces
    inferred = next((pid for pid, count in KANDINSKY3D_FACE_PRESETS.items() if count == max_faces), "custom")
    return inferred, max_faces


def parse_kandinsky3d_options(raw: dict[str, Any] | None, *, strict: bool = False) -> dict[str, Any]:
    """Normalize and validate Kandinsky3D generation / cutout options once for all UI routes."""
    cfg = raw if isinstance(raw, dict) else {}
    with_texture = bool(cfg.get("with_texture", True))
    renderer = str(cfg.get("renderer") or "auto").strip().lower()
    if renderer not in {"auto", "native", "blender", "official", "fast"}:
        if strict:
            raise H3Error("Unknown Kandinsky3D texture renderer.")
        renderer = "auto"

    face_preset, max_faces = resolve_face_preset(
        cfg.get("face_preset"),
        cfg.get("max_faces"),
        strict=strict,
    )

    bg_mode = str(cfg.get("background_mode") or KANDINSKY3D_DEFAULT_BACKGROUND_MODE).strip().lower()
    if bg_mode not in KANDINSKY3D_BACKGROUND_MODES:
        if strict:
            raise H3Error(f"Choose a valid foreground masking mode ({', '.join(KANDINSKY3D_BACKGROUND_MODES)}).")
        bg_mode = KANDINSKY3D_DEFAULT_BACKGROUND_MODE

    sam31_prompt = str(cfg.get("sam31_prompt") or "").strip()[:240]

    bg_tolerance: float | None = None
    raw_tol = cfg.get("bg_tolerance")
    if raw_tol not in (None, ""):
        try:
            bg_tolerance = max(8.0, min(80.0, float(raw_tol)))
        except (TypeError, ValueError) as exc:
            if strict:
                raise H3Error("Background tolerance must be a number.") from exc

    layer_id: int | None = None
    raw_layer_id = cfg.get("layer_id")
    if raw_layer_id not in (None, ""):
        try:
            layer_id = int(raw_layer_id)
        except (TypeError, ValueError) as exc:
            if strict:
                raise H3Error("Layer ID must be a whole number.") from exc
        else:
            if layer_id < 0:
                if strict:
                    raise H3Error("Layer ID must be non-negative.")
                layer_id = None

    return {
        "with_texture": with_texture,
        "renderer": renderer,
        "face_preset": face_preset,
        "max_faces": max_faces,
        "background_mode": bg_mode,
        "sam31_prompt": sam31_prompt,
        "bg_tolerance": bg_tolerance,
        "layer_id": layer_id,
    }


def write_preview_sidecar(glb_path: Path, preview_png_base64: Any) -> Path | None:
    """Persist an optional base64 PNG preview next to a generated `.glb` file."""
    b64 = str(preview_png_base64 or "").strip()
    if not b64:
        return None
    sidecar = glb_path.with_name(f"{glb_path.name}.preview")
    try:
        sidecar.write_bytes(base64.b64decode(b64))
        return sidecar
    except (OSError, ValueError):
        return None


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def stop() -> bool:
    """Sleep any loaded Kandinsky3D runners in `h3-serve` so their VRAM is reclaimed."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        active = list(_LOADED_MODELS)
        rt = _LAST_RUNTIME
        _LOADED_MODELS.clear()
    if not active or rt is None:
        return False
    mgr = shared_h3_serve(rt)
    slept = False
    for mid in active:
        slept = mgr.sleep_model(mid) or slept
    return slept


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by sleeping Kandinsky3D runners."""
    if family not in {FAMILY, "kandinsky3d_geo", "kandinsky3d_tex"}:
        stop()


def _save_bytes_atomic(output_path: Path, data: bytes) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.stem}.tmp.{os.getpid()}{output_path.suffix}")
    try:
        tmp.write_bytes(data)
        tmp.replace(output_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _move_file_atomic(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = int(src.stat().st_size)
    try:
        os.replace(src, dst)
    except OSError:
        tmp = dst.with_name(f"{dst.stem}.tmp.{os.getpid()}{dst.suffix}")
        try:
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
            src.unlink(missing_ok=True)
    return size


def _resolve_sam31_bpe_path(runtime, sam_path: Path) -> Path | None:
    comfy_dir = getattr(runtime, "comfy_dir", None)
    search_dirs = ([Path(comfy_dir) / "comfy" / "sd1_tokenizer"] if comfy_dir else []) + [sam_path.parent]
    for directory in search_dirs:
        for fname in ("merges.txt", "bpe_simple_vocab_16e6.txt.gz"):
            cand = directory / fname
            if cand.is_file():
                return cand
    try:
        from huggingface_hub import hf_hub_download

        _with_online_hf_env(
            None,
            lambda: hf_hub_download(
                repo_id="openai/clip-vit-large-patch14",
                filename="merges.txt",
                local_dir=str(sam_path.parent),
            ),
        )
        cached = sam_path.parent / "merges.txt"
        return cached if cached.is_file() else None
    except Exception:
        return None


def extract_foreground_mask_via_sam31(
    *,
    image_path: Path | str,
    runtime,
    free_gpu=None,
    prompt: str = DEFAULT_SAM31_FOREGROUND_PROMPT,
    threshold: float = 0.35,
    report: Callable[[str], None] | None = None,
) -> bytes | None:
    """Use co-hosted SAM 3.1 on `h3-serve` to extract a PNG foreground mask."""
    from h3_app.serve.client import shared_h3_serve
    from h3_models import MODEL_SPECS

    src = Path(image_path).resolve()
    mgr = shared_h3_serve(runtime)
    sam_loaded_here = False
    if not mgr.settings.endpoint_url:
        sam_spec = MODEL_SPECS.get("soundstage_sam31")
        if sam_spec is None:
            return None
        folder = getattr(sam_spec, "folder", None) or getattr(sam_spec, "subfolder", "")
        sam_path = (models_dir(runtime) / folder / sam_spec.local_name).resolve()
        if not sam_path.is_file():
            return None
        if report is not None:
            report("Extracting foreground silhouette with SAM 3.1…")
        bpe = _resolve_sam31_bpe_path(runtime, sam_path)
        mgr.ensure_model_ready(
            model_id="Comfy-Org/sam3.1",
            kind="sam31",
            model_path=sam_path,
            estimated_footprint_mib=1.8 * 1024.0,
            free_gpu=free_gpu,
            progress=report or (lambda _m: None),
            options={"bpe_path": str(bpe)} if bpe is not None else None,
            require_triton=False,
        )
        sam_loaded_here = True

    custom_prompt = str(prompt or "").strip()
    is_auto_prompt = custom_prompt.lower() in {"", "main foreground object", "foreground object"}
    if is_auto_prompt:
        attempts = (
            [
                {
                    "text": "person, anime character, character, human, creature, animal",
                    "threshold": float(threshold),
                    "refine_iterations": 2,
                    "individual_masks": False,
                },
                {
                    "text": "object, figurine, statue, vehicle, robot, furniture, prop",
                    "threshold": float(threshold),
                    "refine_iterations": 2,
                    "individual_masks": False,
                },
                {
                    "text": "foreground subject, main subject",
                    "threshold": max(0.28, float(threshold) - 0.05),
                    "refine_iterations": 2,
                    "individual_masks": False,
                },
            ],
            [
                {
                    "text": "person, character, animal, object, subject",
                    "threshold": max(0.20, float(threshold) - 0.12),
                    "refine_iterations": 2,
                    "individual_masks": False,
                }
            ],
        )
    else:
        attempts = (
            [
                {
                    "text": custom_prompt,
                    "threshold": float(threshold),
                    "refine_iterations": 2,
                    "individual_masks": False,
                }
            ],
        )

    timeout = min(180.0, float(getattr(runtime, "generation_timeout", 600.0)))
    try:
        with _staged_local_input(mgr, src) as staged_img:
            img_field = (
                {"image_path": str(staged_img)}
                if staged_img is not None
                else {"image": base64.b64encode(src.read_bytes()).decode("ascii")}
            )
            for attempt_queries in attempts:
                resp = mgr.post_json(
                    "/v1/vision/segment",
                    {"model": "Comfy-Org/sam3.1", **img_field, "queries": attempt_queries},
                    timeout=timeout,
                )
                if int(resp.status_code) >= 400:
                    return None
                mask_png = _merge_sam31_subject_masks(_decode_sam31_mask_arrays(resp.json()))
                if mask_png is not None:
                    return mask_png
        return None
    finally:
        if sam_loaded_here:
            try:
                mgr.sleep_model("Comfy-Org/sam3.1")
            except Exception:
                pass


def _resolve_foreground_cutout(
    *,
    src_path: Path,
    mask_path: Path | str | None,
    mask_bytes: bytes | None,
    remove_background: bool,
    background_mode: str,
    sam31_prompt: str,
    bg_tolerance: float | None = None,
    runtime,
    free_gpu=None,
    report: Callable[[str], None] | None = None,
) -> tuple[bytes | None, bool, str]:
    """Resolve `(mask_bytes, use_rmbg, method_used)` in deterministic priority order."""
    resolved_mask = _load_mask_bytes(mask_path, mask_bytes)
    if resolved_mask is not None:
        return resolved_mask, False, "mask"
    if _image_has_alpha(src_path):
        return None, False, "alpha"

    eff_mode = str(background_mode or "auto").strip().lower()
    if eff_mode == "alpha":
        raise H3Error(
            "This image has no transparent alpha channel. Switch Foreground masking to Clean BG / "
            "Checkerboard or Auto, or use a transparent PNG / Ming-Image layer."
        )
    if eff_mode == "rmbg":
        return None, True, "rmbg"

    if eff_mode in {"clean_bg", "auto"}:
        studio_mask, bg_kind = extract_clean_background_mask(src_path, tolerance=bg_tolerance)
        if studio_mask is not None:
            if report is not None:
                report(
                    "Converted baked checkerboard background to transparent RGBA…"
                    if bg_kind == "checkerboard"
                    else "Isolated foreground from clean solid studio background…"
                )
            return studio_mask, False, bg_kind
        if eff_mode == "clean_bg":
            raise H3Error(
                "No uniform solid or checkerboard background was detected on this image's borders. "
                "Try raising BG tolerance, or switch to SAM 3.1 guided subject cutout."
            )

    if eff_mode in {"auto", "sam31"}:
        sam_mask = extract_foreground_mask_via_sam31(
            image_path=src_path,
            runtime=runtime,
            free_gpu=free_gpu,
            prompt=sam31_prompt,
            report=report,
        )
        if sam_mask is not None:
            return sam_mask, False, "sam31"
        if eff_mode == "sam31":
            raise H3Error(
                "SAM 3.1 could not extract a foreground mask for that prompt. Try a simpler subject "
                "description (e.g. 'person', 'anime character', 'object') or switch to Clean BG / Auto."
            )
        if remove_background or (runtime is not None and rmbg_weights_ready(models_dir(runtime))):
            return None, True, "rmbg"
        raise H3Error(
            "Could not isolate the foreground automatically (no transparent alpha or uniform/checkerboard "
            "background detected, and SAM 3.1 is unavailable or found no subject). Specify a SAM 3.1 "
            "subject prompt, provide a transparent/clean-background image, or switch to BRIA RMBG-2.0."
        )

    return None, bool(remove_background), "rmbg" if remove_background else "alpha"


def preview_conditioning_cutout(
    *,
    input_path: Path | str,
    background_mode: str = "auto",
    sam31_prompt: str = "",
    bg_tolerance: float | None = None,
    runtime=None,
    free_gpu=None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate the exact isolated RGBA PNG Kandinsky3D will see so the user can confirm it first."""
    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")

    eff_mode = str(background_mode or "auto").strip().lower()
    if eff_mode == "rmbg":
        raise H3Error("Instant cutout preview supports Alpha, Clean BG / Checkerboard, and SAM 3.1.")

    mask_bytes, use_rmbg, method_used = _resolve_foreground_cutout(
        src_path=src_path,
        mask_path=None,
        mask_bytes=None,
        remove_background=False,
        background_mode=eff_mode,
        sam31_prompt=sam31_prompt,
        bg_tolerance=bg_tolerance,
        runtime=runtime,
        free_gpu=free_gpu,
        report=report,
    )
    if use_rmbg:
        raise H3Error("Preview cutout requires alpha, a clean/checkerboard background, or SAM 3.1.")

    rgba_bytes, fg_cov = apply_mask_to_rgba_png(src_path, mask_bytes)
    pct = int(round(fg_cov * 100))
    warning = (
        f"Cutout covers only {pct}% of the frame — check that the full character/object is included before generating 3D."
        if fg_cov < 0.06
        else (
            f"Cutout covers {pct}% of the frame — some background may still remain. Try increasing BG tolerance or using a specific SAM 3.1 subject prompt."
            if fg_cov > 0.90
            else ""
        )
    )
    return {
        "rgba_png_bytes": rgba_bytes,
        "mask_png_bytes": mask_bytes,
        "method_used": method_used,
        "fg_coverage": round(fg_cov, 4),
        "warning": warning,
    }


def _consume_sse_or_json(
    mgr,
    endpoint: str,
    req_body: dict[str, Any],
    *,
    timeout: float,
    label: str,
    report: Callable[[str], None] | None,
) -> dict[str, Any]:
    if report is None:
        resp = mgr.post_json(endpoint, {**req_body, "stream": False}, timeout=timeout)
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve {label} failed (HTTP {resp.status_code}): {resp.text[:400]}")
        return resp.json()

    with mgr.post_json_stream(endpoint, {**req_body, "stream": True}, timeout=timeout) as resp:
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve {label} failed (HTTP {resp.status_code}): {resp.text[:400]}")
        done_ev: dict[str, Any] | None = None
        for raw_line in resp.iter_lines(decode_unicode=True):
            line = (raw_line or "").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            ev = json.loads(data_str)
            ev_type = ev.get("type")
            if ev_type == "progress":
                stage = str(ev.get("stage") or "working")
                pct = int(round(float(ev.get("progress") or 0.0) * 100.0))
                step, total = ev.get("step"), ev.get("total_steps")
                report(
                    f"{label} · {stage} {step}/{total} ({pct}%)"
                    if step is not None and total
                    else f"{label} · {stage} ({pct}%)"
                )
            elif ev_type == "error":
                raise H3Error(f"{label} failed: {ev.get('message') or ev.get('error') or ev}")
            elif ev_type == "done":
                done_ev = ev
        if not done_ev:
            raise H3Error(f"{label} stream ended without a completion payload.")
        return done_ev


def _release_after_inference(mgr, model_id: str) -> None:
    # Avoid copying ~17.5 GiB back to host memory just to discard it on smaller-RAM hosts.
    if model_id == GEO_MODEL_ID and not mgr.settings.endpoint_url:
        try:
            import psutil

            total = psutil.virtual_memory().total
        except Exception:
            total = 0
        if 0 < total < 96 * 1024**3:
            mgr.unload_model(model_id)
            return
    mgr.sleep_model(model_id)


def _invoke_serve_glb(
    *,
    runtime,
    model_id: str,
    kind: str,
    model_path: Path,
    estimated_footprint_mib: float,
    options: dict[str, Any],
    endpoint: str,
    req_body: dict[str, Any],
    output_path: Path,
    label: str,
    free_gpu=None,
    force_offload: bool = False,
    report: Callable[[str], None] | None = None,
    extra_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Shared `h3-serve` dispatch for Kandinsky3D Geometry and Texture requests."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches
    from h3_app.serve.client import shared_h3_serve

    mgr = shared_h3_serve(runtime)
    mgr.ensure_model_ready(
        model_id=model_id,
        kind=kind,
        model_path=model_path,
        estimated_footprint_mib=estimated_footprint_mib,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        options=options,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(model_id)

    staged_out: Path | None = None
    media_dir = _local_serve_media_dir(mgr)
    body_to_send = dict(req_body)
    if media_dir is not None and "output_path" not in body_to_send:
        ipc_dir = media_dir / "mesh3d_ipc"
        try:
            ipc_dir.mkdir(parents=True, exist_ok=True)
            staged_out = ipc_dir / f"out_{uuid.uuid4().hex}.glb"
            body_to_send["output_path"] = str(staged_out)
        except OSError:
            staged_out = None

    try:
        done = _consume_sse_or_json(
            mgr,
            endpoint,
            body_to_send,
            timeout=max(600.0, float(getattr(runtime, "generation_timeout", 600.0))),
            label=label,
            report=report,
        )
        if staged_out is not None and staged_out.is_file():
            written_bytes = _move_file_atomic(staged_out, output_path)
        else:
            glb_b64 = done.get("glb_base64")
            if not glb_b64:
                raise H3Error(f"{label} returned no GLB payload.")
            glb_bytes = base64.b64decode(glb_b64)
            _save_bytes_atomic(output_path, glb_bytes)
            written_bytes = len(glb_bytes)
        persist_caches()
        result: dict[str, Any] = {
            "output": str(output_path),
            "bytes": int(done.get("bytes") or written_bytes),
            "vertices": int(done.get("vertices") or 0),
            "faces": int(done.get("faces") or 0),
            "watertight": bool(done.get("watertight", False)),
            "bounds": done.get("bounds"),
            "elapsed_s": float(done.get("elapsed_s") or 0.0),
        }
        if done.get("seed") is not None:
            result["seed"] = int(done["seed"])
        for key in extra_keys:
            if done.get(key):
                result[key] = done[key]
        return result
    finally:
        if staged_out is not None:
            try:
                staged_out.unlink(missing_ok=True)
            except OSError:
                pass
        if force_offload:
            _release_after_inference(mgr, model_id)


def _require_gpu_or_remote() -> None:
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("kandinsky3d"):
        raise H3Error(CPU_ONLY_MESSAGE)


def generate_mesh(
    *,
    input_path: Path | str,
    output_path: Path | str,
    mask_path: Path | str | None = None,
    mask_bytes: bytes | None = None,
    remove_background: bool = False,
    background_mode: str = "auto",
    sam31_prompt: str = DEFAULT_SAM31_FOREGROUND_PROMPT,
    bg_tolerance: float | None = None,
    seed: int | None = 42,
    coarse_steps: int | None = None,
    detail_steps: int | None = None,
    max_faces: int | None = None,
    face_preset: str | None = None,
    placement: str = "auto",
    render_preview: bool = False,
    runtime,
    free_gpu=None,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
    _pre_resolved_cutout: tuple[bytes | None, bool, str] | None = None,
) -> dict[str, Any]:
    """Generate a watertight 3D triangle mesh (`.glb`) from a single image via unified `h3-serve`."""
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    _require_gpu_or_remote()
    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")

    if face_preset not in (None, ""):
        _, max_faces = resolve_face_preset(face_preset, max_faces, strict=True)
    actual_seed = resolve_seed(seed)
    if _pre_resolved_cutout is not None:
        resolved_mask, use_rmbg, _method = _pre_resolved_cutout
    else:
        resolved_mask, use_rmbg, _method = _resolve_foreground_cutout(
            src_path=src_path,
            mask_path=mask_path,
            mask_bytes=mask_bytes,
            remove_background=remove_background,
            background_mode=background_mode,
            sam31_prompt=sam31_prompt,
            bg_tolerance=bg_tolerance,
            runtime=runtime,
            free_gpu=free_gpu,
            report=report,
        )

    mgr = shared_h3_serve(runtime)
    opts: dict[str, Any] = {"placement": placement}
    if not mgr.settings.endpoint_url:
        geo_dir, dino_dir = ensure_geo_weights(runtime, hf_token=hf_token, report=report)
        opts["dino_path"] = str(dino_dir)
        if use_rmbg:
            opts["rmbg_path"] = str(ensure_rmbg_weights(runtime, hf_token=hf_token, report=report))
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        geo_dir = Path(GEO_MODEL_ID)

    with _staged_local_input(mgr, src_path) as staged_img:
        req_body: dict[str, Any] = {
            "model": GEO_MODEL_ID,
            **(
                {"image_path": str(staged_img)}
                if staged_img is not None
                else {"image": base64.b64encode(src_path.read_bytes()).decode("ascii")}
            ),
            "seed": actual_seed,
            "remove_background": bool(use_rmbg),
            "render_preview": bool(render_preview),
        }
        if resolved_mask is not None:
            req_body["mask"] = base64.b64encode(resolved_mask).decode("ascii")
        for key, val in (("coarse_steps", coarse_steps), ("detail_steps", detail_steps), ("max_faces", max_faces)):
            if val is not None:
                req_body[key] = int(val)

        res = _invoke_serve_glb(
            runtime=runtime,
            model_id=GEO_MODEL_ID,
            kind="kandinsky3d_geo",
            model_path=geo_dir,
            estimated_footprint_mib=_estimate_geo_footprint_mib(placement),
            options=opts,
            endpoint="/v1/vision/mesh3d",
            req_body=req_body,
            output_path=Path(output_path),
            label="Kandinsky3D Geometry",
            free_gpu=free_gpu,
            force_offload=force_offload,
            report=report,
            extra_keys=("preview_png_base64",),
        )
        res.setdefault("seed", actual_seed)
        return res


def texture_mesh(
    *,
    input_path: Path | str,
    mesh_path: Path | str,
    output_path: Path | str,
    mask_path: Path | str | None = None,
    mask_bytes: bytes | None = None,
    remove_background: bool = False,
    seed: int | None = 42,
    num_inference_steps: int | None = None,
    guidance_scale: float | None = None,
    material_guidance_scale: float | None = None,
    max_uv_faces: int | None = KANDINSKY3D_DEFAULT_MAX_FACES,
    face_preset: str | None = None,
    offload: str = "auto",
    renderer: str = "auto",
    blender_path: Path | str | None = None,
    return_textures: bool = False,
    render_preview: bool = False,
    runtime,
    free_gpu=None,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate and bake PBR albedo + metallic-roughness textures onto an existing 3D mesh via `h3-serve`."""
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    _require_gpu_or_remote()
    src_img = Path(input_path).resolve()
    src_mesh = Path(mesh_path).resolve()
    if not src_img.is_file():
        raise H3Error(f"Reference image not found: {src_img}")
    if not src_mesh.is_file():
        raise H3Error(f"Input mesh not found: {src_mesh}")

    if face_preset not in (None, ""):
        _, max_uv_faces = resolve_face_preset(face_preset, max_uv_faces, strict=True)
    actual_seed = resolve_seed(seed)
    resolved_mask = _load_mask_bytes(mask_path, mask_bytes)
    mgr = shared_h3_serve(runtime)
    opts: dict[str, Any] = {"offload": offload}
    if blender_path:
        opts["blender_path"] = str(Path(blender_path).expanduser().resolve())
    if not mgr.settings.endpoint_url:
        tex_dir = ensure_tex_weights(runtime, hf_token=hf_token, report=report)
        if remove_background and resolved_mask is None and not _image_has_alpha(src_img):
            opts["rmbg_path"] = str(ensure_rmbg_weights(runtime, hf_token=hf_token, report=report))
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        tex_dir = Path(TEX_MODEL_ID)

    mesh_ext = src_mesh.suffix.lower() or ".glb"
    with (
        _staged_local_input(mgr, src_img) as staged_img,
        _staged_local_input(mgr, src_mesh, suffix=mesh_ext) as staged_mesh,
    ):
        req_body: dict[str, Any] = {
            "model": TEX_MODEL_ID,
            **(
                {"image_path": str(staged_img)}
                if staged_img is not None
                else {"image": base64.b64encode(src_img.read_bytes()).decode("ascii")}
            ),
            **(
                {"mesh_path": str(staged_mesh)}
                if staged_mesh is not None
                else {"mesh": base64.b64encode(src_mesh.read_bytes()).decode("ascii")}
            ),
            "mesh_format": mesh_ext.lstrip(".") or "glb",
            "seed": actual_seed,
            "remove_background": bool(remove_background),
            "renderer": renderer,
            "return_textures": bool(return_textures),
            "render_preview": bool(render_preview),
        }
        if resolved_mask is not None:
            req_body["mask"] = base64.b64encode(resolved_mask).decode("ascii")
        for key, val, cast in (
            ("num_inference_steps", num_inference_steps, int),
            ("guidance_scale", guidance_scale, float),
            ("material_guidance_scale", material_guidance_scale, float),
            ("max_uv_faces", max_uv_faces, int),
        ):
            if val is not None:
                req_body[key] = cast(val)

        res = _invoke_serve_glb(
            runtime=runtime,
            model_id=TEX_MODEL_ID,
            kind="kandinsky3d_tex",
            model_path=tex_dir,
            estimated_footprint_mib=_estimate_tex_footprint_mib(offload),
            options=opts,
            endpoint="/v1/vision/texture3d",
            req_body=req_body,
            output_path=Path(output_path),
            label="Kandinsky3D PBR Texture",
            free_gpu=free_gpu,
            force_offload=force_offload,
            report=report,
            extra_keys=(
                "renderer",
                "uv_method",
                "albedo_png_base64",
                "metallic_roughness_png_base64",
                "preview_png_base64",
            ),
        )
        res.setdefault("renderer", renderer)
        res.setdefault("seed", actual_seed)
        return res


def image_to_3d(
    *,
    input_path: Path | str,
    output_path: Path | str,
    with_texture: bool = True,
    max_faces: int | None = KANDINSKY3D_DEFAULT_MAX_FACES,
    face_preset: str | None = None,
    mask_path: Path | str | None = None,
    remove_background: bool = True,
    background_mode: str = "auto",
    sam31_prompt: str = DEFAULT_SAM31_FOREGROUND_PROMPT,
    bg_tolerance: float | None = None,
    seed: int | None = 42,
    renderer: str = "auto",
    offload: str = "auto",
    render_preview: bool = True,
    keep_geometry: bool = True,
    runtime,
    free_gpu=None,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """End-to-end Image -> 3D Mesh -> (optional) PBR Textured GLB via unified `h3-serve`."""
    out_file = Path(output_path)
    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")

    resolved_preset: str | None = None
    if face_preset not in (None, ""):
        resolved_preset, max_faces = resolve_face_preset(face_preset, max_faces, strict=True)
    elif max_faces is not None:
        resolved_preset, _ = resolve_face_preset(None, max_faces, strict=False)

    actual_seed = resolve_seed(seed)
    cutout_resolved = _resolve_foreground_cutout(
        src_path=src_path,
        mask_path=mask_path,
        mask_bytes=None,
        remove_background=remove_background,
        background_mode=background_mode,
        sam31_prompt=sam31_prompt,
        bg_tolerance=bg_tolerance,
        runtime=runtime,
        free_gpu=free_gpu,
        report=report,
    )
    resolved_mask, use_rmbg, cutout_method = cutout_resolved

    if not with_texture:
        geo_res = generate_mesh(
            input_path=src_path,
            output_path=out_file,
            mask_bytes=resolved_mask,
            remove_background=use_rmbg,
            background_mode="rmbg" if use_rmbg else ("alpha" if resolved_mask is None else "auto"),
            sam31_prompt=sam31_prompt,
            bg_tolerance=bg_tolerance,
            seed=actual_seed,
            max_faces=max_faces,
            render_preview=render_preview,
            runtime=runtime,
            free_gpu=free_gpu,
            force_offload=force_offload,
            hf_token=hf_token,
            report=report,
            _pre_resolved_cutout=cutout_resolved,
        )
        return {
            **geo_res,
            "seed": actual_seed,
            "textured": False,
            "cutout_method": cutout_method,
            **({"face_preset": resolved_preset} if resolved_preset else {}),
        }

    tmp_geo_ctx = (
        None
        if keep_geometry
        else TemporaryDirectory(prefix="h3-k3d-geo-")
    )
    try:
        geo_target = (
            out_file.with_name(f"{out_file.stem}_geometry.glb")
            if tmp_geo_ctx is None
            else (Path(tmp_geo_ctx.name) / f"{out_file.stem}_geometry.glb")
        )
        geo_res = generate_mesh(
            input_path=src_path,
            output_path=geo_target,
            mask_bytes=resolved_mask,
            remove_background=use_rmbg,
            background_mode="rmbg" if use_rmbg else ("alpha" if resolved_mask is None else "auto"),
            sam31_prompt=sam31_prompt,
            bg_tolerance=bg_tolerance,
            seed=actual_seed,
            max_faces=max_faces,
            render_preview=False,
            runtime=runtime,
            free_gpu=free_gpu,
            force_offload=True,
            hf_token=hf_token,
            report=report,
            _pre_resolved_cutout=cutout_resolved,
        )
        tex_res = texture_mesh(
            input_path=src_path,
            mesh_path=geo_target,
            output_path=out_file,
            mask_bytes=resolved_mask,
            remove_background=use_rmbg,
            seed=actual_seed,
            max_uv_faces=max_faces,
            offload=offload,
            renderer=renderer,
            render_preview=render_preview,
            runtime=runtime,
            free_gpu=free_gpu,
            force_offload=force_offload,
            hf_token=hf_token,
            report=report,
        )
        out_payload: dict[str, Any] = {
            **tex_res,
            "seed": actual_seed,
            "textured": True,
            "cutout_method": cutout_method,
            "geometry_elapsed_s": geo_res.get("elapsed_s", 0.0),
            **({"face_preset": resolved_preset} if resolved_preset else {}),
        }
        if keep_geometry:
            out_payload["geometry_output"] = str(geo_target)
        return out_payload
    finally:
        if tmp_geo_ctx is not None:
            tmp_geo_ctx.cleanup()


def render_turnaround(
    *,
    mesh_path: Path | str,
    angles: Sequence[dict[str, Any]] | None = None,
    resolution: int = 512,
    include_contact_sheet: bool = True,
    runtime,
) -> dict[str, Any]:
    """Render deterministic multi-angle PNG views and a contact sheet from a `.glb` mesh."""
    from h3_app.serve.client import shared_h3_serve

    src_mesh = Path(mesh_path).resolve()
    if not src_mesh.is_file():
        raise H3Error(f"Mesh file not found: {src_mesh}")

    mgr = shared_h3_serve(runtime)
    if mgr.running() or mgr.healthy(timeout=1.0):
        mesh_ext = src_mesh.suffix.lower() or ".glb"
        with _staged_local_input(mgr, src_mesh, suffix=mesh_ext) as staged_mesh:
            body: dict[str, Any] = {
                **(
                    {"mesh_path": str(staged_mesh)}
                    if staged_mesh is not None
                    else {"mesh": base64.b64encode(src_mesh.read_bytes()).decode("ascii")}
                ),
                "mesh_format": mesh_ext.lstrip(".") or "glb",
                "resolution": int(resolution),
                "include_contact_sheet": bool(include_contact_sheet),
            }
            if angles:
                body["angles"] = list(angles)
            resp = mgr.post_json("/v1/vision/mesh3d/render", body, timeout=120.0)
            if int(resp.status_code) < 400:
                return resp.json()

    from h3_app.serve.models.kandinsky3d import render_mesh_http

    parsed_angles = (
        [
            (
                str(a.get("label") or f"view_{i}"),
                float(a.get("azimuth_deg", 0.0)),
                float(a.get("elevation_deg", 12.0)),
            )
            for i, a in enumerate(angles)
        ]
        if angles
        else None
    )
    return render_mesh_http(
        mesh_source=src_mesh,
        mesh_file_type=src_mesh.suffix.lstrip(".").lower() or "glb",
        angles=parsed_angles,
        resolution=int(resolution),
        include_contact_sheet=bool(include_contact_sheet),
    )
