"""Standalone entry point: run only with the isolated Kandinsky ImageSR 2.0 interpreter.

Kandinsky ImageSR 2.0 requires diffusers>=0.41 and transformers>=5.20, which cannot
coexist with ComfyUI's pinned diffusers 0.36 / transformers <5.18 stack.

``serve`` keeps ``KandinskyImageSRPipeline`` resident on CUDA until the parent stops
the process. Requests arrive one JSON line at a time on stdin; replies go to the
original stdout, and everything else goes to stderr (the log). Serving runs offline;
``download`` fetches the pinned BF16 bundle once beforehand.

The parent imports this module for weight paths, so keep heavy imports inside functions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import traceback

KANDINSKY_IMAGESR_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
KANDINSKY_IMAGESR_REVISION = "7b97cf49816622f60b1b5282dab0e1d24b553171"
KANDINSKY_IMAGESR_FILES = (
    "model_index.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


def bundle_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "kandinsky_imagesr" / "Kandinsky-ImageSR-2.0"


def weights_ready(models_dir: Path) -> bool:
    root = bundle_dir(models_dir)
    return all((root / name).is_file() for name in KANDINSKY_IMAGESR_FILES)


def download(models_dir: str) -> None:
    """Fetch the pinned Kandinsky ImageSR 2.0 BF16 bundle once."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    target = bundle_dir(models)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        KANDINSKY_IMAGESR_ID,
        revision=KANDINSKY_IMAGESR_REVISION,
        allow_patterns=["model_index.json", "transformer/*", "vae/*"],
        local_dir=str(target),
    )
    if not weights_ready(models):
        raise RuntimeError("Kandinsky ImageSR 2.0 download finished without its model files.")


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.pipeline = None

    @property
    def loaded(self) -> list[str]:
        return ["kandinsky_imagesr"] if self.pipeline is not None else []

    def load_pipeline(self):
        if self.pipeline is not None:
            return self.pipeline
        import torch
        from kandinsky_image_sr import KandinskyImageSRPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("Kandinsky ImageSR 2.0 requires an available CUDA GPU.")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Kandinsky ImageSR 2.0 requires a CUDA GPU with native bfloat16 support.")
        root = bundle_dir(self.models_dir)
        if not weights_ready(self.models_dir):
            raise RuntimeError(f"Kandinsky ImageSR 2.0 weights are missing in {root}.")
        self.pipeline = KandinskyImageSRPipeline.from_pretrained(
            str(root),
            dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        return self.pipeline

    def upscale(self, request: dict) -> dict:
        import torch
        from PIL import Image, ImageOps
        from kandinsky_image_sr.png import save_png

        pipe = self.load_pipeline()
        input_path = Path(str(request["input_path"]))
        output_path = Path(str(request["output_path"]))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        upscale_factor = int(request.get("upscale_factor", 2))
        if upscale_factor not in (1, 2, 4):
            raise ValueError(f"Unsupported Kandinsky ImageSR scale factor: {upscale_factor}")
        creativity = int(request.get("creativity", 4))
        if not 0 <= creativity <= 8:
            raise ValueError(f"Kandinsky ImageSR creativity must be between 0 and 8, got {creativity}")

        with Image.open(input_path) as raw:
            source = ImageOps.exif_transpose(raw).convert("RGB")
        with torch.inference_mode():
            result = pipe(
                source,
                upscale_factor=upscale_factor,
                creativity=creativity,
            )
        image = result.images[0]
        save_png(image, output_path)
        return {"output": str(output_path), "width": image.width, "height": image.height}

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        if op == "upscale":
            return self.upscale(request)
        if op == "load":
            self.load_pipeline()
            return {}
        if op == "ping":
            return {}
        raise ValueError(f"Unknown Kandinsky ImageSR request: {op!r}")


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
