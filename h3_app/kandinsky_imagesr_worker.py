"""Standalone entry point: run only with the isolated Kandinsky ImageSR 2.0 interpreter.

Kandinsky ImageSR 2.0 requires diffusers>=0.41 and transformers>=5.20, which cannot
coexist with ComfyUI's pinned diffusers 0.36 / transformers <5.18 stack.

``serve`` keeps ``KandinskyImageSRPipeline`` resident on CUDA until the parent stops
the process. Requests arrive one JSON line at a time on stdin; replies go to the
original stdout, and everything else goes to stderr (the log). Serving runs offline;
``download`` fetches the selected pinned BF16 bundle beforehand.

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
PRUNED_ID = "lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B"
PRUNED_REVISION = "e2cf70c33a75ccfa15ddc1e7537a3e0c538d821c"
PRUNED_TRANSFORMER = "kandinsky_imagesr_2.0_2.7B.safetensors"
PRUNED_LOADER = Path("comfyui/ComfyUI-Kandinsky-ImageSR")
PRUNED_FILES = (
    PRUNED_TRANSFORMER,
    "config.json",
    *(f"{PRUNED_LOADER.as_posix()}/{name}" for name in ("ksr_torch.py", "quant.py", "convrot_hadamard_256.npy")),
)
VAE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
KANDINSKY_IMAGESR_FILES = (
    "model_index.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    *VAE_FILES,
)


def bundle_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "kandinsky_imagesr" / "Kandinsky-ImageSR-2.0"


def pruned_dir(models_dir: Path) -> Path:
    return bundle_dir(models_dir).with_name("Kandinsky-ImageSR-2.0-Prune-2.7B")


def weights_ready(models_dir: Path, *, pruned: bool = True) -> bool:
    root = bundle_dir(models_dir)
    if pruned:
        return all((root / name).is_file() for name in VAE_FILES) and all(
            (pruned_dir(models_dir) / name).is_file() for name in PRUNED_FILES
        )
    return all((root / name).is_file() for name in KANDINSKY_IMAGESR_FILES)


def download(models_dir: str, *, pruned: bool = True) -> None:
    """Fetch the selected BF16 checkpoint and its shared VAE."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    root = bundle_dir(models)
    original_files = VAE_FILES if pruned else KANDINSKY_IMAGESR_FILES
    if not all((root / name).is_file() for name in original_files):
        snapshot_download(
            KANDINSKY_IMAGESR_ID,
            revision=KANDINSKY_IMAGESR_REVISION,
            allow_patterns=list(original_files),
            local_dir=str(root),
        )
    if pruned and not all((pruned_dir(models) / name).is_file() for name in PRUNED_FILES):
        snapshot_download(
            PRUNED_ID,
            revision=PRUNED_REVISION,
            allow_patterns=list(PRUNED_FILES),
            local_dir=str(pruned_dir(models)),
        )
    if not weights_ready(models, pruned=pruned):
        raise RuntimeError("Kandinsky ImageSR 2.0 download finished without its model files.")


class PrunedPipeline:
    """Adapt the publisher's standalone PyTorch loader to the shared VAE."""

    def __init__(self, models_dir: Path):
        import torch
        from diffusers import AutoencoderKL

        root = pruned_dir(models_dir)
        # The pinned loader imports its sibling quant module by name.
        sys.path.insert(0, str(root / PRUNED_LOADER))
        try:
            import ksr_torch
        finally:
            sys.path.pop(0)
        self.loader = ksr_torch
        self.transformer = ksr_torch.load_transformer(str(root / PRUNED_TRANSFORMER)).to("cuda").eval()
        self.vae = AutoencoderKL.from_pretrained(
            str(bundle_dir(models_dir) / "vae"),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda").eval()

    def __call__(self, source, *, upscale_factor: int, creativity: int):
        import numpy as np
        import torch
        from PIL import Image

        loader = self.loader
        timestep = loader.resolve_t(upscale_factor, creativity, self.transformer.baked)
        index = torch.tensor([loader.t_index(timestep, self.transformer.baked)], device="cuda")

        def encode(pixels):
            image = pixels.permute(0, 3, 1, 2).to("cuda", torch.bfloat16) * 2 - 1
            return self.vae.encode(image).latent_dist.mean.float() * loader.VAE_SCALE

        def step(latent):
            return self.transformer(latent.to("cuda"), index).float()

        def decode(latent):
            pixels = self.vae.decode((latent / loader.VAE_SCALE).to("cuda", torch.bfloat16)).sample.float()
            return ((pixels.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1)

        pixels = torch.from_numpy(np.asarray(source, dtype=np.float32) / 255)
        output = loader.upscale_image(pixels, upscale_factor, timestep, step, encode, decode)
        return Image.fromarray((output.clamp(0, 1) * 255 + 0.5).byte().numpy())


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.pipeline = None
        self.pruned = None

    @property
    def loaded(self) -> list[str]:
        return ["kandinsky_imagesr"] if self.pipeline is not None else []

    def load_pipeline(self, *, pruned: bool = True):
        if self.pipeline is not None and self.pruned == pruned:
            return self.pipeline
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Kandinsky ImageSR 2.0 requires an available CUDA GPU.")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Kandinsky ImageSR 2.0 requires a CUDA GPU with native bfloat16 support.")
        if not weights_ready(self.models_dir, pruned=pruned):
            raise RuntimeError(f"Kandinsky ImageSR 2.0 weights are missing under {bundle_dir(self.models_dir).parent}.")
        self.pipeline = None
        if pruned:
            self.pipeline = PrunedPipeline(self.models_dir)
        else:
            from kandinsky_image_sr import KandinskyImageSRPipeline

            self.pipeline = KandinskyImageSRPipeline.from_pretrained(
                str(bundle_dir(self.models_dir)),
                dtype=torch.bfloat16,
                local_files_only=True,
            ).to("cuda")
        self.pruned = pruned
        return self.pipeline

    def upscale(self, request: dict) -> dict:
        import torch
        from PIL import Image, ImageOps
        from kandinsky_image_sr.png import save_png

        input_path = Path(str(request["input_path"]))
        output_path = Path(str(request["output_path"]))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        upscale_factor = int(request.get("upscale_factor", 2))
        if upscale_factor not in (1, 2, 4):
            raise ValueError(f"Unsupported Kandinsky ImageSR scale factor: {upscale_factor}")
        creativity = int(request.get("creativity", 4))
        if not 0 <= creativity <= 8:
            raise ValueError(f"Kandinsky ImageSR creativity must be between 0 and 8, got {creativity}")

        pruned = request.get("pruned", True)
        pipe = self.load_pipeline(pruned=pruned)
        with Image.open(input_path) as raw:
            source = ImageOps.exif_transpose(raw).convert("RGB")
        with torch.inference_mode():
            result = pipe(
                source,
                upscale_factor=upscale_factor,
                creativity=creativity,
            )
        image = result if pruned else result.images[0]
        save_png(image, output_path)
        return {"output": str(output_path), "width": image.width, "height": image.height}

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        if op == "upscale":
            return self.upscale(request)
        if op == "load":
            self.load_pipeline(pruned=request.get("pruned", True))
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
        download(sys.argv[2], pruned=sys.argv[3:] != ["original"])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
