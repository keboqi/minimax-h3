"""Baidu Unlimited-SVG client, weight layout, and SVG streaming helpers backed by unified `h3-serve`."""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable
from xml.etree import ElementTree

from h3_app.catalog import (
    UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    UNLIMITED_SVG_MAX_TEMPERATURE,
)
from h3_app.errors import H3Error
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

LABEL = "Unlimited-SVG"
FAMILY = "unlimited_svg"
LOAD_HEADROOM_MIB = 8.5 * 1024

UNLIMITED_SVG_ID = "baidu/Unlimited-SVG"
UNLIMITED_SVG_REVISION = "63a509cb38ff64917dbc76662bf2fdf4856e47b2"
UNLIMITED_SVG_FILES = (
    "config.json",
    "modeling_unlimitedsvg.py",
    "modeling_deepseekv2.py",
    "configuration_deepseek_v2.py",
    "deepencoder.py",
    "conversation.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "model-00001-of-000001.safetensors",
)
CANVAS_SIZE = 2048
MAX_NEW_TOKENS = 30000

_SVG_SHAPE_RE = re.compile(r"<(?:path|rect|circle|ellipse|line|polyline|polygon|text|use)\b")
_SVG_TAG_RE = re.compile(r"<(/?)([A-Za-z_][\w:.-]*)([^>]*?)(/?)>", re.DOTALL)

__all__ = [
    "CANVAS_SIZE",
    "FAMILY",
    "LABEL",
    "MAX_NEW_TOKENS",
    "RequestFailed",
    "UNLIMITED_SVG_FILES",
    "UNLIMITED_SVG_ID",
    "UNLIMITED_SVG_REVISION",
    "build_live_svg_preview",
    "bundle_dir",
    "download",
    "ensure_weights",
    "extract_and_validate_svg",
    "flatten_alpha",
    "format_elapsed",
    "loaded_models",
    "log_dir",
    "models_dir",
    "release_for_job",
    "run",
    "stop",
    "validate_unlimited_svg_temperature",
    "weights_ready",
]

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def bundle_dir(models_dir: Path | str) -> Path:
    return Path(models_dir) / "unlimited_svg" / "Unlimited-SVG"


def weights_ready(models_dir: Path | str) -> bool:
    root = bundle_dir(models_dir)
    return all((root / name).is_file() for name in UNLIMITED_SVG_FILES)


def download(models_dir: str) -> None:
    """Fetch the pinned Baidu Unlimited-SVG BF16 bundle once."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    target = bundle_dir(models)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        UNLIMITED_SVG_ID,
        revision=UNLIMITED_SVG_REVISION,
        ignore_patterns=["assets/*", "README.md"],
        local_dir=str(target),
    )
    if not weights_ready(models):
        raise RuntimeError("Unlimited-SVG download finished without its model files.")


def format_elapsed(seconds: float) -> str:
    whole = max(0, int(seconds))
    if whole < 60:
        return f"{whole}s"
    return f"{whole // 60}m {whole % 60:02d}s"


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def build_live_svg_preview(raw: str) -> tuple[str | None, int]:
    """Build a valid, renderable partial <svg> document from in-progress token output."""
    text = str(raw or "")
    open_match = re.search(r"<svg\b[^>]*>", text, re.DOTALL)
    if open_match is None:
        return None, 0

    open_tag = open_match.group()
    if "xmlns=" not in open_tag:
        open_tag = open_tag[:-1] + ' xmlns="http://www.w3.org/2000/svg">'

    rest = text[open_match.end() :]
    close_idx = rest.find("</svg>")
    if close_idx != -1:
        body = rest[:close_idx]
        candidate = open_tag + body + "</svg>"
        shapes = len(_SVG_SHAPE_RE.findall(body))
        try:
            ElementTree.fromstring(candidate)
            return candidate, shapes
        except ElementTree.ParseError:
            return None, shapes

    cutoff = rest.rfind(">")
    if cutoff < 0:
        return None, 0

    for _ in range(6):
        if cutoff < 0:
            break
        complete_body = rest[: cutoff + 1]
        shapes = len(_SVG_SHAPE_RE.findall(complete_body))
        stack: list[str] = []
        for closing, tag_name, _attrs, self_closing in _SVG_TAG_RE.findall(complete_body):
            if closing:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == tag_name:
                        del stack[idx:]
                        break
            elif not self_closing:
                stack.append(tag_name)
        closing_tags = "".join(f"</{name}>" for name in reversed(stack)) + "</svg>"
        candidate = open_tag + complete_body + closing_tags
        try:
            ElementTree.fromstring(candidate)
            return candidate, shapes
        except ElementTree.ParseError:
            cutoff = rest.rfind(">", 0, cutoff)

    return None, len(_SVG_SHAPE_RE.findall(rest))


def extract_and_validate_svg(raw: str) -> tuple[str, int | None, int | None]:
    """Extract the first complete <svg>...</svg> element, validate XML, and read its dimensions."""
    match = re.search(r"<svg\b.*?</svg>", str(raw or ""), re.DOTALL)
    if match is None:
        raise RuntimeError("Unlimited-SVG did not return a complete <svg> document.")
    svg = match.group()
    root = ElementTree.fromstring(svg)

    def _px(value: str | None) -> int | None:
        if not value:
            return None
        parsed = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*$", str(value))
        if not parsed:
            return None
        number = round(float(parsed.group(1)))
        return number if number > 0 else None

    width, height = _px(root.attrib.get("width")), _px(root.attrib.get("height"))
    if width and height:
        return svg, width, height
    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if view_box:
        parts = re.split(r"[\s,]+", view_box.strip())
        if len(parts) == 4:
            try:
                vw, vh = round(float(parts[2])), round(float(parts[3]))
                if vw > 0 and vh > 0:
                    return svg, vw, vh
            except ValueError:
                pass
    return svg, None, None


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_UNLIMITED_SVG_LOG_DIR") or runtime.output_dir / "unlimited_svg")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def validate_unlimited_svg_temperature(value: float | str | None) -> float:
    """Validate sampling temperature for Unlimited-SVG (0.0 greedy through 1.0)."""
    if value in (None, ""):
        return UNLIMITED_SVG_DEFAULT_TEMPERATURE
    try:
        temperature = float(value)
    except (TypeError, ValueError) as exc:
        raise H3Error("Unlimited-SVG temperature must be a number between 0.0 and 1.0.") from exc
    if not math.isfinite(temperature) or not 0.0 <= temperature <= UNLIMITED_SVG_MAX_TEMPERATURE:
        raise H3Error(
            f"Unlimited-SVG temperature must be between 0.0 and {UNLIMITED_SVG_MAX_TEMPERATURE:.1f}."
        )
    return round(temperature, 3)


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def stop() -> bool:
    """Sleep the Unlimited-SVG runner in `h3-serve` so its VRAM is reclaimed."""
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
    """Other GPU job families reclaim VRAM by sleeping the Unlimited-SVG runner."""
    if family != FAMILY:
        stop()


def ensure_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    models = models_dir(runtime)
    root = bundle_dir(models)
    if weights_ready(models):
        return root
    if report is not None:
        report(f"Downloading {LABEL} weights…")
    token = hf_token
    if not token:
        from h3_models import resolve_hf_token

        token = resolve_hf_token()
    prev_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        if token:
            os.environ["HF_TOKEN"] = token
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        download(str(models))
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    from h3_app.gpu_runtime import persist_caches

    persist_caches()
    return root


def _save_svg_atomic(output_path: Path, svg: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.stem}.tmp.svg")
    tmp.write_text(svg, encoding="utf-8")
    tmp.replace(output_path)


def run(
    *,
    input_path: Path | str,
    output_path: Path | str,
    temperature: float = UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    seed: int = -1,
    runtime,
    free_gpu,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
    preview_path: Path | str | None = None,
) -> dict[str, Any]:
    """Convert one raster image into an editable SVG via unified `h3-serve` (`POST /v1/vision/svg`)."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    checked_temp = validate_unlimited_svg_temperature(temperature)
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("unlimited_svg"):
        raise H3Error(CPU_ONLY_MESSAGE)

    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")
    out_file = Path(output_path)

    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        root = ensure_weights(runtime, hf_token=hf_token, report=report)
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        root = Path(UNLIMITED_SVG_ID)

    resolved_preview = (
        Path(preview_path).resolve()
        if (preview_path is not None and not mgr.settings.endpoint_url)
        else None
    )
    model_id = UNLIMITED_SVG_ID
    mgr.ensure_model_ready(
        model_id=model_id,
        kind="unlimited_svg",
        model_path=root,
        estimated_footprint_mib=LOAD_HEADROOM_MIB,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        allowed_media_dir=resolved_preview.parent if resolved_preview is not None else None,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(model_id)

    req_body: dict[str, Any] = {
        "model": model_id,
        "image": base64.b64encode(src_path.read_bytes()).decode("ascii"),
        "temperature": checked_temp,
        "seed": int(seed),
        "max_new_tokens": MAX_NEW_TOKENS,
        "image_size": CANVAS_SIZE,
        "stream": report is not None,
    }
    if resolved_preview is not None:
        req_body["preview_path"] = str(resolved_preview)

    try:
        done_ev: dict[str, Any] | None = None
        if report is not None:
            report(f"Preparing `{src_path.name}` for Unlimited-SVG…")
            with mgr.post_json_stream("/v1/vision/svg", req_body, timeout=runtime.generation_timeout) as resp:
                if int(resp.status_code) >= 400:
                    raise H3Error(
                        f"h3-serve Unlimited-SVG failed (HTTP {resp.status_code}): {resp.text[:400]}"
                    )
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    ev = json.loads(data_str)
                    ev_type = ev.get("type")
                    if ev_type == "progress":
                        tokens = int(ev.get("tokens") or 0)
                        shapes = int(ev.get("shapes") or 0)
                        rate = float(ev.get("tok_per_s") or 0.0)
                        elapsed = float(ev.get("elapsed_s") or 0.0)
                        shape_note = f" · {shapes:,} shapes" if shapes > 0 else ""
                        report(
                            f"Drawing SVG · {tokens:,} tokens{shape_note} · {rate:.1f} tok/s · "
                            f"{format_elapsed(elapsed)}"
                        )
                    elif ev_type == "error":
                        raise H3Error(f"Unlimited-SVG failed: {ev.get('error') or ev}")
                    elif ev_type == "done":
                        done_ev = ev
        else:
            resp = mgr.post_json("/v1/vision/svg", req_body, timeout=runtime.generation_timeout)
            if int(resp.status_code) >= 400:
                raise H3Error(
                    f"h3-serve Unlimited-SVG failed (HTTP {resp.status_code}): {resp.text[:400]}"
                )
            done_ev = resp.json()

        if not done_ev or not done_ev.get("svg"):
            raise H3Error("Unlimited-SVG did not return a completed SVG.")

        if report is not None:
            report("Validating and saving SVG…")
        svg_text = str(done_ev["svg"])
        _save_svg_atomic(out_file, svg_text)
        persist_caches()
        return {
            "output": str(out_file),
            "width": int(done_ev.get("width") or 0),
            "height": int(done_ev.get("height") or 0),
            "bytes": int(done_ev.get("bytes") or len(svg_text.encode("utf-8"))),
        }
    finally:
        if force_offload:
            stop()
