"""Standalone entry point: run only with the isolated Unlimited-SVG interpreter.

Baidu Unlimited-SVG (DeepSeek-OCR / MoE) requires transformers==4.46.3 and
tokenizers==0.20.3, which cannot coexist with ComfyUI's transformers>=4.57 stack.

``serve`` keeps the Unlimited-SVG model resident on CUDA until the parent stops
the process. Requests arrive one JSON line at a time on stdin; replies go to the
original stdout, and everything else goes to stderr (the log). Serving runs offline;
``download`` fetches the pinned BF16 bundle once beforehand.

The parent imports this module for weight paths and helpers, so keep heavy imports
inside functions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from typing import Callable
from xml.etree import ElementTree

UNLIMITED_SVG_ID = "baidu/Unlimited-SVG"
UNLIMITED_SVG_REVISION = "b75458ab68df9088cbb3ad64db7ea59ac6d062d6"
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


def build_live_svg_preview(raw: str) -> tuple[str | None, int]:
    """Build a valid, renderable partial <svg> document from in-progress token output."""
    text = str(raw or "")
    open_match = re.search(r"<svg\b[^>]*>", text, re.DOTALL)
    if open_match is None:
        return None, 0

    open_tag = open_match.group()
    if "xmlns=" not in open_tag:
        open_tag = open_tag[:-1] + ' xmlns="http://www.w3.org/2000/svg">'

    rest = text[open_match.end():]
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


def _format_elapsed(seconds: float) -> str:
    whole = max(0, int(seconds))
    if whole < 60:
        return f"{whole}s"
    return f"{whole // 60}m {whole % 60:02d}s"


class _SvgProgressStreamer:
    """Transformers-compatible streamer emitting token/shape progress and live SVG previews."""

    def __init__(
        self,
        tokenizer,
        emit: Callable[[str], None],
        *,
        preview_path: Path | None = None,
        interval: float = 0.5,
        delegate=None,
    ):
        self._tokenizer = tokenizer
        self._emit = emit
        self._preview_path = Path(preview_path) if preview_path else None
        self._interval = interval
        self._delegate = delegate
        self._started = time.monotonic()
        self._last_emit = 0.0
        self._skip_prompt = True
        self._token_ids: list[int] = []
        self._last_preview_len = -1

    def put(self, value) -> None:
        if self._delegate is not None:
            self._delegate.put(value)
        if self._skip_prompt:
            self._skip_prompt = False
            return
        if hasattr(value, "detach"):
            ids = value.detach().cpu().reshape(-1).tolist()
        elif hasattr(value, "tolist"):
            raw = value.tolist()
            ids = raw if isinstance(raw, list) else [raw]
        elif isinstance(value, (list, tuple)):
            ids = list(value)
        else:
            ids = [int(value)]
        flat: list[int] = []
        for item in ids:
            if isinstance(item, (list, tuple)):
                flat.extend(int(x) for x in item)
            else:
                flat.append(int(item))
        if not flat:
            return
        first = not self._token_ids
        self._token_ids.extend(flat)
        now = time.monotonic()
        if first or (now - self._last_emit) >= self._interval:
            self._flush(now)

    def end(self) -> None:
        if self._delegate is not None:
            self._delegate.end()
        if self._token_ids:
            self._flush(time.monotonic())

    def _flush(self, now: float) -> None:
        text = self._tokenizer.decode(self._token_ids, skip_special_tokens=True)
        preview_svg, shapes = build_live_svg_preview(text)
        if preview_svg and self._preview_path is not None and len(preview_svg) != self._last_preview_len:
            try:
                self._preview_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._preview_path.with_name(f"{self._preview_path.stem}.tmp.svg")
                tmp.write_text(preview_svg, encoding="utf-8")
                tmp.replace(self._preview_path)
                self._last_preview_len = len(preview_svg)
            except OSError:
                pass
        tokens = len(self._token_ids)
        elapsed = max(0.1, now - self._started)
        rate = tokens / elapsed
        shape_note = f" · {shapes:,} shape{'s' if shapes != 1 else ''}" if shapes else ""
        self._emit(
            f"Drawing SVG · {tokens:,} tokens{shape_note} · {rate:.1f} tok/s · {_format_elapsed(elapsed)}"
        )
        self._last_emit = now


def bundle_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "unlimited_svg" / "Unlimited-SVG"


def weights_ready(models_dir: Path) -> bool:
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


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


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


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.model = None
        self.tokenizer = None
        self._original_generate = None

    @property
    def loaded(self) -> list[str]:
        return ["unlimited_svg"] if self.model is not None else []

    def load_model(self):
        if self.model is not None and self.tokenizer is not None:
            return self.model, self.tokenizer
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Unlimited-SVG requires an available CUDA GPU.")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Unlimited-SVG requires a CUDA GPU with native bfloat16 support.")
        root = bundle_dir(self.models_dir)
        if not weights_ready(self.models_dir):
            raise RuntimeError(f"Unlimited-SVG weights are missing in {root}.")

        tokenizer = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True, local_files_only=True)
        options: dict = {"low_cpu_mem_usage": True}
        weights = list(root.glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                metadata = shard.metadata()
            if metadata is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

        model = AutoModel.from_pretrained(
            str(root),
            trust_remote_code=True,
            use_safetensors=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **options,
        ).eval().cuda()
        self.model = model
        self.tokenizer = tokenizer
        self._original_generate = model.generate
        return model, tokenizer

    def vectorize(self, request: dict, *, emit: Callable[[str], None] | None = None) -> dict:
        import torch
        from PIL import Image, ImageOps

        progress = emit or (lambda _msg: None)
        if self.model is None or self.tokenizer is None:
            progress("Loading Unlimited-SVG model onto GPU…")
        model, tokenizer = self.load_model()
        input_path = Path(str(request["input_path"]))
        output_path = Path(str(request["output_path"]))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        preview_raw = request.get("preview_path")
        preview_path = Path(str(preview_raw)) if preview_raw else None
        temperature = float(request.get("temperature", 0.0))
        if not 0.0 <= temperature <= 1.0:
            raise ValueError(f"Unlimited-SVG temperature must be between 0.0 and 1.0, got {temperature}")
        seed = int(request.get("seed", -1))

        original_generate = self._original_generate

        def patched_generate(*args, **kwargs):
            kwargs.pop("temperature", None)
            kwargs.update(
                max_new_tokens=MAX_NEW_TOKENS,
                no_repeat_ngram_size=0,
                repetition_penalty=1,
            )
            if temperature > 0.0:
                kwargs.update(do_sample=True, temperature=temperature)
            else:
                kwargs.update(do_sample=False)
            if emit is not None:
                delegate = kwargs.pop("streamer", None)
                kwargs["streamer"] = _SvgProgressStreamer(
                    tokenizer,
                    progress,
                    preview_path=preview_path,
                    delegate=delegate,
                )
            return original_generate(*args, **kwargs)

        model.generate = patched_generate
        try:
            if seed >= 0:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            progress(f"Preparing `{input_path.name}` for Unlimited-SVG…")
            with TemporaryDirectory() as directory:
                prepared = Path(directory) / "input.png"
                with Image.open(input_path) as raw_image:
                    transposed = ImageOps.exif_transpose(raw_image)
                    src_w, src_h = transposed.size
                    ImageOps.pad(
                        flatten_alpha(transposed),
                        (CANVAS_SIZE, CANVAS_SIZE),
                        method=Image.Resampling.BICUBIC,
                        color=(127, 127, 127),
                    ).save(prepared)
                progress("Drawing SVG (encoding image & waiting for first tokens)…")
                with torch.inference_mode():
                    raw = model.infer(
                        tokenizer,
                        prompt="<image> SVG:",
                        image_file=str(prepared),
                        output_path=directory,
                        base_size=CANVAS_SIZE,
                        image_size=CANVAS_SIZE,
                        crop_mode=False,
                        eval_mode=True,
                    )
        finally:
            model.generate = original_generate

        progress("Validating and saving SVG…")
        try:
            svg, svg_w, svg_h = extract_and_validate_svg(raw)
        except Exception as exc:
            text = str(raw or "")
            tail = text[-200:].replace("\n", " ").strip()
            print(
                f"[Unlimited-SVG] Invalid or incomplete output ({len(text)} chars, temp={temperature:g}). Tail: {tail!r}",
                file=sys.stderr,
                flush=True,
            )
            if "<svg" in text and "</svg>" not in text:
                hint = (
                    " Try raising Temperature to 0.5–0.8 for photos or complex images."
                    if temperature == 0.0
                    else ""
                )
                raise RuntimeError(
                    f"Unlimited-SVG reached the {MAX_NEW_TOKENS:,}-token limit before closing </svg>.{hint}"
                ) from exc
            raise
        temporary = output_path.with_name(f"{output_path.stem}.tmp.svg")
        temporary.write_text(svg, encoding="utf-8")
        temporary.replace(output_path)
        return {
            "output": str(output_path),
            "width": svg_w or src_w,
            "height": svg_h or src_h,
            "bytes": len(svg.encode("utf-8")),
        }

    def handle(self, request: dict, *, emit: Callable[[str], None] | None = None) -> dict:
        op = request.get("op")
        if op == "vectorize":
            return self.vectorize(request, emit=emit)
        if op == "load":
            if self.model is None or self.tokenizer is None:
                if emit is not None:
                    emit("Loading Unlimited-SVG model onto GPU…")
            self.load_model()
            return {}
        if op == "ping":
            return {}
        raise ValueError(f"Unknown Unlimited-SVG request: {op!r}")


def serve(models_dir: str, requests=None, replies=None) -> None:
    if replies is None:
        replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
    worker = Worker(Path(models_dir))
    for line in requests if requests is not None else sys.stdin.buffer:
        line = line.decode("utf-8") if isinstance(line, bytes) else line
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        emit = None
        if request.get("progress"):
            def emit(message: str, _req_id=request_id) -> None:
                replies.write(
                    json.dumps(
                        {"id": _req_id, "event": "progress", "status": message},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                replies.flush()
        try:
            reply = {"ok": True, **worker.handle(request, emit=emit)}
        except Exception as exc:
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stderr.flush()
        replies.write(json.dumps({"id": request_id, "loaded": worker.loaded, **reply}) + "\n")
        replies.flush()


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download(sys.argv[2])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
