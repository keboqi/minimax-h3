"""Local conditioning image & master voice-card generation for Prism Storyboard projects.

Image generation:
  - Default engine: GPT Image 2.5 (`gpt-image-2.5-flare` + `gpt-image-2.5-sunburst`) across
    BOTH `primary` and `failback` endpoints for parallel generation (up to 8 concurrent slots).
  - Optional engines: Nano Banana 3 (`gemini-nano-banana-3` via GEMINI_API_KEY) and MAI-Image.
  - Supports single-image generation/editing as well as dependency-ordered parallel waves from
    `ref_assets_spec.json` (`style_anchor`, `reference_assets`, `derived_assets`, `clip_keyframes`).

Voice design:
  - Default backend (`auto`): tries remote `MODAL_TTS_URL` (`/api/design-voice`) first.
  - If `MODAL_TTS_URL` is unset or the remote request fails, automatically falls back to local
    CUDA GPU inference with `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` via `h3_app.voice_design`
    (`h3/audio-tools-venv`, releasing VRAM immediately after completion).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any
import uuid

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Env, runtime & media format helpers
# ---------------------------------------------------------------------------

def load_dotenv_into_env() -> dict[str, str]:
    from h3_app.gpt_image import read_dotenv

    loaded = read_dotenv()
    for key, value in loaded.items():
        if value and key not in os.environ:
            os.environ[key] = value
    return loaded


def env_or_dotenv(name: str) -> str:
    from h3_app.gpt_image import gpt_image_env

    return gpt_image_env(name)


def _runtime_for_output(output_dir: Path) -> Any:
    from h3_app.config import RuntimeConfig

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        RuntimeConfig.from_environment(_REPO_ROOT),
        output_root=output_dir,
        outputs_dir=output_dir,
    )


def _save_image_to_target(src_path: Path, dst_path: Path) -> tuple[int, int]:
    """Atomically save/convert ``src_path`` to ``dst_path`` matching ``dst_path``'s image suffix."""
    from PIL import Image

    dst_path = dst_path.resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst_path.suffix.lower() or ".png"
    tmp = dst_path.with_name(f"{dst_path.stem}.{uuid.uuid4().hex[:8]}.tmp{suffix}")
    try:
        with Image.open(src_path) as im:
            size = im.size
            if suffix in (".jpg", ".jpeg"):
                im.convert("RGB").save(tmp, format="JPEG", quality=94, optimize=True)
            elif suffix == ".webp":
                im.save(tmp, format="WEBP", quality=92)
            else:
                im.save(tmp, format="PNG")
        tmp.replace(dst_path)
        return size
    finally:
        tmp.unlink(missing_ok=True)


def _detect_audio_ext(data: bytes) -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"OggS":
        return ".ogg"
    return ".bin"


def _write_audio_to_target(src_bytes: bytes, dst_path: Path) -> Path:
    """Validate audio bytes and write/transcode atomically to ``dst_path`` matching its extension."""
    if not src_bytes or len(src_bytes) <= 44:
        raise RuntimeError("Voice generator returned empty or truncated audio.")
    dst_path = dst_path.resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    src_ext = _detect_audio_ext(src_bytes)
    dst_ext = dst_path.suffix.lower() or (src_ext if src_ext != ".bin" else ".wav")
    if dst_path.suffix == "":
        dst_path = dst_path.with_suffix(dst_ext)

    tmp = dst_path.with_name(f"{dst_path.stem}.{uuid.uuid4().hex[:8]}.tmp{dst_ext}")
    try:
        if src_ext == dst_ext or src_ext == ".bin":
            tmp.write_bytes(src_bytes)
            tmp.replace(dst_path)
            return dst_path
        if shutil.which("ffmpeg") is None:
            # No ffmpeg available; keep raw bytes rather than failing.
            tmp.write_bytes(src_bytes)
            tmp.replace(dst_path)
            return dst_path
        with TemporaryDirectory(prefix="sb-voice-conv-") as td:
            raw_in = Path(td) / f"in{src_ext}"
            raw_in.write_bytes(src_bytes)
            codec = ["-c:a", "libmp3lame", "-b:a", "192k"] if dst_ext == ".mp3" else ["-c:a", "pcm_s16le"]
            proc = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_in), *codec, str(tmp)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size <= 44:
                raise RuntimeError(f"ffmpeg audio conversion failed: {proc.stderr.strip()[-200:]}")
        tmp.replace(dst_path)
        return dst_path
    finally:
        tmp.unlink(missing_ok=True)


def _aspect_ratio_from_size(width: int, height: int) -> str:
    if width == height:
        return "1:1"
    return "16:9" if width > height else "9:16"


def _parse_size(size_str: str) -> tuple[int, int]:
    cleaned = str(size_str or "").strip().lower().replace("×", "x")
    m = re.fullmatch(r"(\d+)\s*x\s*(\d+)", cleaned)
    if not m:
        raise ValueError(f"Invalid --size {size_str!r}; expected WxH (e.g. 1920x1088 or 1088x1920).")
    return int(m.group(1)), int(m.group(2))


# ---------------------------------------------------------------------------
# Image generation (GPT Image 2.5 flare+sunburst primary+failback & Nano Banana 3)
# ---------------------------------------------------------------------------

def default_gpt_image_models() -> tuple[str, ...]:
    """Default to GPT Image 2.5 flare + sunburst (both models for parallel throughput)."""
    return ("gpt-image-2.5-flare", "gpt-image-2.5-sunburst")


def default_gpt_image_endpoints() -> tuple[str, ...]:
    """Default to BOTH primary and failback endpoints whenever configured in .env."""
    from h3_app.gpt_image import gpt_image_credentials

    creds = gpt_image_credentials()
    eps = creds.default_endpoints
    if not eps:
        raise RuntimeError(
            "No GPT Image credentials configured (set GPT_IMAGE_API_URL/KEY and/or GPT_IMAGE_API_FAILBACK_URL/KEY in .env)."
        )
    return eps


def generate_one_image(
    prompt: str,
    out_path: Path,
    *,
    references: list[Path] | tuple[Path, ...] = (),
    engine: str = "gpt_image",
    fallback_engine: str = "none",
    models: tuple[str, ...] | None = None,
    endpoints: tuple[str, ...] | None = None,
    quality: str = "low",
    width: int = 1920,
    height: int = 1088,
    variants: int = 1,
    nb_model: str = "gemini-nano-banana-3",
    nb_resolution: str = "2K",
    nb_aspect_ratio: str = "",
    nb_thinking: str = "medium",
    mai_model: str = "MAI-Image-2.7-Flash",
    mai_resolution: str = "2K",
    slot_index: int = 0,
) -> list[dict[str, Any]]:
    """Generate one image (or ``variants`` parallel variants) and save to ``out_path``."""
    load_dotenv_into_env()
    ref_strs = tuple(str(Path(r).resolve()) for r in references)
    for r in ref_strs:
        if not Path(r).is_file():
            raise FileNotFoundError(f"Missing reference image: {r}")

    def run_engine(chosen_engine: str) -> list[dict[str, Any]]:
        with TemporaryDirectory(prefix="sb-imggen-") as td:
            rt = _runtime_for_output(Path(td))
            generated_paths: list[str] = []
            last_msg = ""

            if chosen_engine == "gpt_image":
                from h3_app.generation.gpt_image import GptImageRequest, generate_gpt_image

                chosen_models = tuple(models) if models else default_gpt_image_models()
                chosen_eps = tuple(endpoints) if endpoints else default_gpt_image_endpoints()
                # For single-variant distinct jobs in a parallel wave, round-robin the single model
                # across flare & sunburst while keeping BOTH primary+failback endpoints active so
                # GptImageRateLimiter spreads all 8 concurrent slots immediately with full failover.
                if int(variants) == 1 and len(chosen_models) > 1:
                    req_models = (chosen_models[slot_index % len(chosen_models)],)
                else:
                    req_models = chosen_models
                req = GptImageRequest(
                    prompt=prompt,
                    models=req_models,
                    endpoints=chosen_eps,
                    quality=quality,
                    width=width,
                    height=height,
                    batch_count=int(variants),
                    reference_images=ref_strs,
                )
                for upd in generate_gpt_image(req, rt):
                    last_msg = str(upd.status or "")
                    if upd.output:
                        generated_paths = list(upd.output) if isinstance(upd.output, (list, tuple)) else [str(upd.output)]
                if not generated_paths or last_msg.startswith("Error:"):
                    raise RuntimeError(last_msg or "GPT Image produced no outputs.")
            elif chosen_engine in ("nano_banana", "mai_image"):
                from h3_app.generation.hosted_image import generate_hosted_image

                ar = nb_aspect_ratio or _aspect_ratio_from_size(width, height)
                model_name = nb_model if chosen_engine == "nano_banana" else mai_model
                res_tier = nb_resolution if chosen_engine == "nano_banana" else mai_resolution
                for upd in generate_hosted_image(
                    chosen_engine,
                    model_name,
                    res_tier,
                    int(variants),
                    prompt,
                    list(ref_strs),
                    rt,
                    aspect_ratio=ar,
                    thinking_level=nb_thinking,
                ):
                    last_msg = str(upd.status or "")
                    if upd.output:
                        generated_paths = list(upd.output) if isinstance(upd.output, (list, tuple)) else [str(upd.output)]
                if not generated_paths or last_msg.startswith("Error:"):
                    raise RuntimeError(last_msg or f"{chosen_engine} produced no outputs.")
            else:
                raise ValueError(f"Unsupported image engine: {chosen_engine!r}")

            results: list[dict[str, Any]] = []
            for idx, raw_src in enumerate(generated_paths):
                src = Path(raw_src)
                if int(variants) == 1:
                    target = out_path
                else:
                    target = out_path.with_name(f"{out_path.stem}_v{idx + 1}{out_path.suffix or '.png'}")
                w_out, h_out = _save_image_to_target(src, target)
                results.append(
                    {
                        "path": str(target.resolve()),
                        "width": w_out,
                        "height": h_out,
                        "engine": chosen_engine,
                        "status": last_msg,
                    }
                )
            return results

    try:
        return run_engine(engine)
    except Exception as primary_exc:
        fb = str(fallback_engine or "none").strip().lower()
        if fb and fb != "none" and fb != engine:
            print(
                f"  [fallback] {engine} failed for {out_path.name} ({primary_exc}); retrying with {fb}...",
                flush=True,
            )
            return run_engine(fb)
        raise


def _collect_spec_assets(spec: dict[str, Any], base_dir: Path, out_dir: Path | None) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse ``ref_assets_spec.json`` into normalized asset records keyed by asset ID."""
    root = (out_dir or base_dir).resolve()
    images_dir = root / "assets" / "images" if (base_dir / "assets" / "images").exists() or out_dir is None else root
    style_lock = str(spec.get("global_style_lock") or "").strip()
    style_anchor = str(spec.get("style_anchor") or "").strip()

    records: dict[str, dict[str, Any]] = {}

    def add_record(aid: str, raw: dict[str, Any], category: str) -> None:
        if aid in records:
            raise ValueError(f"Duplicate asset ID in spec: {aid!r}")
        fname = str(raw.get("filename") or f"{aid}.png")
        if category == "keyframes":
            path = (root / fname).resolve() if not Path(fname).is_absolute() else Path(fname)
        else:
            p = Path(fname)
            path = p if p.is_absolute() else ((root / fname).resolve() if "/" in fname or "\\" in fname else (images_dir / fname).resolve())
        prompt = str(raw.get("prompt") or raw.get("description") or "").strip()
        if style_lock and style_lock.casefold() not in prompt.casefold() and category != "keyframes":
            prompt = f"{style_lock}. {prompt}" if prompt else style_lock
        raw_inputs = list(raw.get("input_images") or [])
        base_asset = str(raw.get("base_asset") or raw.get("derived_from") or "").strip()
        records[aid] = {
            "id": aid,
            "category": category,
            "path": path,
            "prompt": prompt,
            "raw_inputs": raw_inputs,
            "base_asset": base_asset,
            "conditioning_allowed": raw.get("conditioning_allowed", True),
            "asset_kind": str(raw.get("asset_kind") or ""),
            "style_anchor_exempt": bool(raw.get("style_anchor_exempt")),
            "size": raw.get("size"),
            "engine": raw.get("engine"),
        }

    for container in ("reference_assets", "master_characters", "hero_props", "environments"):
        for aid, item in (spec.get(container) or {}).items():
            add_record(str(aid), dict(item), "anchor" if str(aid) == style_anchor else "refs")
    for aid, item in (spec.get("derived_assets") or {}).items():
        add_record(str(aid), dict(item), "derived")
    for aid, item in (spec.get("clip_keyframes") or {}).items():
        add_record(str(aid), dict(item), "keyframes")

    path_to_id = {rec["path"].resolve(): aid for aid, rec in records.items()}
    name_to_id = {rec["path"].name: aid for aid, rec in records.items()}

    # Resolve dependencies & verify review-only assets are never used as conditioning inputs.
    for aid, rec in records.items():
        resolved_refs: list[Path] = []
        deps: set[str] = set()
        raw_inputs = list(rec["raw_inputs"])
        if not raw_inputs and rec["base_asset"]:
            if rec["base_asset"] not in records:
                raise ValueError(f"Asset {aid!r} references unknown base_asset {rec['base_asset']!r}.")
            raw_inputs = [str(records[rec["base_asset"]]["path"])]
        for ref_str in raw_inputs:
            if ref_str in records:
                ref_path = records[ref_str]["path"]
                dep_id = ref_str
            else:
                rp = Path(ref_str)
                if rp.is_absolute():
                    ref_path = rp.resolve()
                else:
                    cand_base = (base_dir / rp).resolve()
                    cand_root = (root / rp).resolve()
                    cand_img = (images_dir / rp.name).resolve()
                    if cand_root in path_to_id:
                        ref_path = cand_root
                    elif cand_base in path_to_id:
                        ref_path = cand_base
                    elif cand_img in path_to_id:
                        ref_path = cand_img
                    elif cand_root.is_file():
                        ref_path = cand_root
                    elif cand_base.is_file():
                        ref_path = cand_base
                    else:
                        ref_path = cand_root
                dep_id = path_to_id.get(ref_path) or name_to_id.get(ref_path.name)
            if dep_id:
                parent = records[dep_id]
                if parent["conditioning_allowed"] is False or parent["asset_kind"] == "design_sheet":
                    raise ValueError(
                        f"Asset {aid!r} cannot condition on review-only asset {dep_id!r} "
                        "(use a clean single-figure card instead)."
                    )
                deps.add(dep_id)
                ref_path = parent["path"]
            resolved_refs.append(ref_path)
        rec["refs"] = resolved_refs
        rec["deps"] = deps

    return records, style_anchor


def _topological_waves(records: dict[str, dict[str, Any]], selected: set[str]) -> list[list[str]]:
    """Group selected assets (+ missing ancestors) into parallelizable dependency waves."""
    needed: set[str] = set()

    def add_with_ancestors(aid: str, stack: tuple[str, ...] = ()) -> None:
        if aid in stack:
            raise ValueError(f"Cyclic asset dependency detected: {' -> '.join((*stack, aid))}")
        if aid in needed:
            return
        needed.add(aid)
        for dep in records[aid]["deps"]:
            if dep in selected or not records[dep]["path"].is_file():
                add_with_ancestors(dep, (*stack, aid))

    for aid in selected:
        add_with_ancestors(aid)

    remaining = set(needed)
    done: set[str] = set()
    waves: list[list[str]] = []
    while remaining:
        ready = sorted(
            aid for aid in remaining if all(dep not in remaining for dep in records[aid]["deps"])
        )
        if not ready:
            raise ValueError(f"Cyclic dependency among assets: {sorted(remaining)}")
        waves.append(ready)
        done.update(ready)
        remaining.difference_update(ready)
    return waves


def generate_images_from_spec(
    spec_path: Path,
    *,
    out_dir: Path | None = None,
    stage: str = "all",
    assets: list[str] | None = None,
    engine: str = "gpt_image",
    fallback_engine: str = "none",
    models: tuple[str, ...] | None = None,
    endpoints: tuple[str, ...] | None = None,
    quality: str = "low",
    width: int = 1920,
    height: int = 1088,
    workers: int = 8,
    force: bool = False,
    dry_run: bool = False,
    nb_model: str = "gemini-nano-banana-3",
    nb_resolution: str = "2K",
    nb_aspect_ratio: str = "",
    nb_thinking: str = "medium",
) -> list[dict[str, Any]]:
    """Execute dependency-ordered parallel conditioning image generation from ``ref_assets_spec.json``."""
    load_dotenv_into_env()
    spec_path = spec_path.resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    records, _anchor = _collect_spec_assets(spec, spec_path.parent, out_dir)
    if not records:
        raise ValueError(f"No assets found in {spec_path}")

    if assets:
        unknown = sorted(set(assets) - set(records))
        if unknown:
            raise ValueError(f"Unknown --asset ID(s): {unknown}")
        selected = set(assets)
    elif stage == "anchor":
        selected = {aid for aid, r in records.items() if r["category"] == "anchor"}
    elif stage == "refs":
        selected = {aid for aid, r in records.items() if r["category"] in ("anchor", "refs")}
    elif stage == "derived":
        selected = {aid for aid, r in records.items() if r["category"] in ("anchor", "refs", "derived")}
    elif stage == "keyframes":
        selected = {aid for aid, r in records.items() if r["category"] == "keyframes"}
    else:
        selected = set(records)

    if not selected:
        print(f"No assets matched stage={stage!r}.")
        return []

    waves = _topological_waves(records, selected)
    all_results: list[dict[str, Any]] = []
    for wave_idx, wave in enumerate(waves, 1):
        to_run: list[dict[str, Any]] = []
        for aid in wave:
            rec = records[aid]
            if not force and rec["path"].is_file():
                print(f"  [skip] {aid} already exists -> {rec['path']}")
                all_results.append({"id": aid, "status": "skipped", "path": str(rec["path"])})
                continue
            if dry_run:
                print(
                    f"  [dry-run wave {wave_idx}] {aid} ({rec['category']}) -> {rec['path']} "
                    f"(refs={len(rec['refs'])}, engine={rec['engine'] or engine})"
                )
                all_results.append({"id": aid, "status": "planned", "path": str(rec["path"])})
                continue
            to_run.append(rec)

        if not to_run:
            continue

        print(
            f"[Wave {wave_idx}/{len(waves)}] Generating {len(to_run)} image(s) in parallel "
            f"(engine={engine}, models={models or default_gpt_image_models() if engine == 'gpt_image' else nb_model})...",
            flush=True,
        )
        max_w = max(1, min(int(workers), len(to_run)))

        def _run_rec(slot_idx: int, rec: dict[str, Any]) -> dict[str, Any]:
            w, h = _parse_size(rec["size"]) if rec.get("size") else (width, height)
            chosen_eng = rec.get("engine") or engine
            outs = generate_one_image(
                rec["prompt"],
                rec["path"],
                references=rec["refs"],
                engine=chosen_eng,
                fallback_engine=fallback_engine,
                models=models,
                endpoints=endpoints,
                quality=quality,
                width=w,
                height=h,
                variants=1,
                nb_model=nb_model,
                nb_resolution=nb_resolution,
                nb_aspect_ratio=nb_aspect_ratio,
                nb_thinking=nb_thinking,
                slot_index=slot_idx,
            )
            info = outs[0]
            return {**info, "id": rec["id"], "status": "generated", "detail": info.get("status", "")}

        wave_errors: list[str] = []
        with ThreadPoolExecutor(max_workers=max_w, thread_name_prefix="sb-img-wave") as pool:
            futs = {pool.submit(_run_rec, i, rec): rec["id"] for i, rec in enumerate(to_run)}
            for fut in as_completed(futs):
                aid = futs[fut]
                try:
                    res = fut.result()
                    print(f"  [ok] {aid} -> {res['path']} ({res['width']}x{res['height']}, {res['engine']})", flush=True)
                    all_results.append(res)
                except Exception as exc:
                    print(f"  [FAIL] {aid}: {exc}", flush=True)
                    wave_errors.append(f"{aid}: {exc}")
                    all_results.append({"id": aid, "status": "failed", "error": str(exc)})
        if wave_errors:
            raise RuntimeError(f"Wave {wave_idx} had {len(wave_errors)} failure(s): " + "; ".join(wave_errors))
    return all_results


# ---------------------------------------------------------------------------
# Voice design (Remote MODAL_TTS_URL -> Local RTX GPU Qwen3-TTS fallback)
# ---------------------------------------------------------------------------

def _call_remote_voice_design(
    base_url: str,
    description: str,
    text: str,
    *,
    timeout: float = 300.0,
) -> bytes:
    import requests

    endpoint = f"{base_url.rstrip('/')}/api/design-voice"
    payload = {
        "voice_description": description,
        "text": text,
        "temperature": 0.7,
        "top_p": 0.95,
    }
    resp = requests.post(endpoint, json=payload, timeout=(15.0, float(timeout)))
    resp.raise_for_status()
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype.startswith("audio/") or _detect_audio_ext(resp.content) != ".bin":
        if len(resp.content) <= 44:
            raise RuntimeError("Remote voice endpoint returned empty audio.")
        return resp.content
    data = resp.json()
    audio_url = data.get("audio_url") or data.get("url")
    if not audio_url:
        raise RuntimeError(f"Remote voice endpoint returned JSON without audio_url: {list(data)}")
    dl = requests.get(audio_url, timeout=(15.0, float(timeout)))
    dl.raise_for_status()
    if len(dl.content) <= 44:
        raise RuntimeError("Downloaded audio from remote voice endpoint was empty.")
    return dl.content


def _run_local_qwen_voice_batch(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Synthesize one or more voice cards locally on CUDA GPU using Qwen3-TTS VoiceDesign."""
    from h3_app import audio_tools, voice_design

    if not items:
        return []

    prev_cpu = os.environ.get("H3_CPU_ONLY")
    if prev_cpu == "1":
        os.environ.pop("H3_CPU_ONLY", None)
    try:
        with TemporaryDirectory(prefix="sb-local-voices-") as td:
            rt = _runtime_for_output(Path(td))
            briefs = [
                (it["description"], it["text"], it.get("language") or "Auto")
                for it in items
            ]
            print(
                f"[Local GPU VoiceDesign] Running Qwen3-TTS-12Hz-1.7B-VoiceDesign on local CUDA GPU "
                f"for {len(briefs)} voice(s)...",
                flush=True,
            )
            raw_results = voice_design.generate_references(
                briefs,
                rt,
                free_gpu=lambda: None,
                hf_token=env_or_dotenv("HF_TOKEN") or None,
            )
            outcomes: list[dict[str, Any]] = []
            for it, (wav_path, _transcript, err) in zip(items, raw_results):
                if err or wav_path is None or not Path(wav_path).is_file():
                    outcomes.append(
                        {
                            "id": it["id"],
                            "status": "failed",
                            "backend": "local_qwen_voice_design",
                            "error": err or "Local Qwen VoiceDesign produced no audio.",
                        }
                    )
                    continue
                saved = _write_audio_to_target(Path(wav_path).read_bytes(), Path(it["out_path"]))
                outcomes.append(
                    {
                        "id": it["id"],
                        "status": "generated",
                        "backend": "local_qwen_voice_design",
                        "path": str(saved),
                        "bytes": saved.stat().st_size,
                    }
                )
            return outcomes
    finally:
        # Release local GPU VRAM immediately once batch completes.
        try:
            audio_tools.stop()
        except Exception:
            pass
        if prev_cpu is not None:
            os.environ["H3_CPU_ONLY"] = prev_cpu


def generate_voices(
    items: list[dict[str, Any]],
    *,
    backend: str = "auto",
    voice_url: str = "",
    timeout: float | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Generate one or more master voice cards.

    ``backend='auto'`` tries remote ``MODAL_TTS_URL`` first; if unset or any request fails,
    automatically falls back to local CUDA GPU ``Qwen3-TTS-12Hz-1.7B-VoiceDesign`` inference.
    """
    load_dotenv_into_env()
    from h3_app.voice_design import validate_inputs

    resolved_url = str(voice_url or "").strip() or env_or_dotenv("MODAL_TTS_URL")
    if timeout is None:
        raw_to = env_or_dotenv("MODAL_TTS_TIMEOUT")
        try:
            timeout = float(raw_to) if raw_to else 300.0
        except ValueError:
            timeout = 300.0

    results: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for it in items:
        desc, text, lang = validate_inputs(it["description"], it["text"], it.get("language") or "Auto")
        if not re.search(r"\b(?:male|female|man|woman|boy|girl|男|女)\b", desc, re.I):
            print(f"  [WARN] Voice {it['id']!r}: description does not explicitly state sex (male/female).", flush=True)
        out_path = Path(it["out_path"]).resolve()
        if not force and out_path.is_file() and out_path.stat().st_size > 44:
            print(f"  [skip] {it['id']} already exists -> {out_path}", flush=True)
            results.append({"id": it["id"], "status": "skipped", "path": str(out_path)})
            continue
        norm_item = {**it, "description": desc, "text": text, "language": lang, "out_path": out_path}
        if dry_run:
            target_mode = (
                "local_qwen_voice_design"
                if backend == "local" or (backend == "auto" and not resolved_url)
                else f"remote({resolved_url})" + (" -> fallback:local" if backend == "auto" else "")
            )
            print(f"  [dry-run] {it['id']} -> {out_path} ({target_mode})", flush=True)
            results.append({"id": it["id"], "status": "planned", "path": str(out_path)})
            continue
        pending.append(norm_item)

    if not pending:
        return results

    local_queue: list[dict[str, Any]] = []
    if backend == "local":
        local_queue = pending
    else:
        if not resolved_url:
            if backend == "remote":
                raise RuntimeError("MODAL_TTS_URL is not configured in .env or --voice-url.")
            print(
                "[VoiceDesign] MODAL_TTS_URL not configured; falling back to local RTX GPU Qwen3-TTS VoiceDesign.",
                flush=True,
            )
            local_queue = pending
        else:
            remote_dead = False
            for it in pending:
                if remote_dead and backend == "auto":
                    local_queue.append(it)
                    continue
                try:
                    print(f"[VoiceDesign] Generating {it['id']} via remote {resolved_url} ...", flush=True)
                    raw_audio = _call_remote_voice_design(
                        resolved_url, it["description"], it["text"], timeout=float(timeout)
                    )
                    saved = _write_audio_to_target(raw_audio, it["out_path"])
                    print(f"  [ok/remote] {it['id']} -> {saved} ({saved.stat().st_size} bytes)", flush=True)
                    results.append(
                        {
                            "id": it["id"],
                            "status": "generated",
                            "backend": "remote_modal_tts",
                            "path": str(saved),
                            "bytes": saved.stat().st_size,
                        }
                    )
                except Exception as exc:
                    if backend == "remote":
                        results.append(
                            {"id": it["id"], "status": "failed", "backend": "remote_modal_tts", "error": str(exc)}
                        )
                        continue
                    print(
                        f"  [fallback] Remote MODAL_TTS_URL failed for {it['id']} ({exc}); "
                        "queuing for local CUDA GPU Qwen3-TTS VoiceDesign...",
                        flush=True,
                    )
                    remote_dead = True
                    local_queue.append(it)

    if local_queue:
        local_outcomes = _run_local_qwen_voice_batch(local_queue)
        for out in local_outcomes:
            if out["status"] == "generated":
                print(f"  [ok/local-gpu] {out['id']} -> {out['path']} ({out['bytes']} bytes)", flush=True)
            else:
                print(f"  [FAIL/local-gpu] {out['id']}: {out.get('error')}", flush=True)
        results.extend(local_outcomes)

    failed = [r for r in results if r.get("status") == "failed"]
    if failed:
        raise RuntimeError(f"Voice generation failed for {len(failed)} item(s): {failed}")
    return results


def parse_voice_profiles_spec(
    spec_path: Path, *, out_dir: Path | None = None, speakers_filter: list[str] | None = None
) -> list[dict[str, Any]]:
    """Parse ``voice_profiles.json`` (both ``{"speakers": {...}}`` and list formats)."""
    spec_path = spec_path.resolve()
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    audio_dir = (out_dir.resolve() if out_dir else spec_path.parent).resolve()

    items: list[dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get("speakers"), dict):
        for spk_id, spk in data["speakers"].items():
            if speakers_filter and spk_id not in speakers_filter:
                continue
            fname = str(spk.get("filename") or f"ref_voice_{spk_id}.wav")
            out_path = Path(fname) if Path(fname).is_absolute() else (audio_dir / fname)
            items.append(
                {
                    "id": str(spk_id),
                    "description": str(spk.get("timbre") or spk.get("voice_description") or spk.get("description") or "").strip(),
                    "text": str(spk.get("sample_reference_text") or spk.get("sample_text") or spk.get("text") or "").strip(),
                    "language": str(spk.get("language") or "Auto"),
                    "out_path": out_path,
                }
            )
    elif isinstance(data, list):
        for idx, spk in enumerate(data, 1):
            spk_id = str(spk.get("id") or spk.get("speaker") or spk.get("name") or f"S{idx}")
            if speakers_filter and spk_id not in speakers_filter:
                continue
            fname = str(spk.get("filename") or f"ref_voice_{spk_id}.wav")
            out_path = Path(fname) if Path(fname).is_absolute() else (audio_dir / fname)
            items.append(
                {
                    "id": spk_id,
                    "description": str(spk.get("timbre") or spk.get("voice_description") or spk.get("description") or "").strip(),
                    "text": str(spk.get("sample_reference_text") or spk.get("sample_text") or spk.get("text") or "").strip(),
                    "language": str(spk.get("language") or "Auto"),
                    "out_path": out_path,
                }
            )
    else:
        raise ValueError("voice_profiles.json must contain a 'speakers' object or a list of voice entries.")
    return items
