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
import traceback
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

    def vectorize(self, request: dict) -> dict:
        import torch
        from PIL import Image, ImageOps

        model, tokenizer = self.load_model()
        input_path = Path(str(request["input_path"]))
        output_path = Path(str(request["output_path"]))
        output_path.parent.mkdir(parents=True, exist_ok=True)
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
            return original_generate(*args, **kwargs)

        model.generate = patched_generate
        try:
            if seed >= 0:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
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

        svg, svg_w, svg_h = extract_and_validate_svg(raw)
        temporary = output_path.with_name(f"{output_path.stem}.tmp.svg")
        temporary.write_text(svg, encoding="utf-8")
        temporary.replace(output_path)
        return {
            "output": str(output_path),
            "width": svg_w or src_w,
            "height": svg_h or src_h,
            "bytes": len(svg.encode("utf-8")),
        }

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        if op == "vectorize":
            return self.vectorize(request)
        if op == "load":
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
        try:
            reply = {"ok": True, **worker.handle(request)}
        except Exception as exc:
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stderr.flush()
        replies.write(json.dumps({"id": request.get("id"), "loaded": worker.loaded, **reply}) + "\n")
        replies.flush()


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download(sys.argv[2])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
