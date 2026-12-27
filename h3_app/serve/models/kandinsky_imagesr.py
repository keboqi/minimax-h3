"""Unified `h3-serve` runner for Kandinsky ImageSR 2.0 Flash (2B DiT + FLUX.1 VAE).

Keeps the pure-PyTorch Kandinsky ImageSR 2.0 Flash 2B DiT (INT8 ConvRot or BF16) and
FLUX.1 AutoencoderKL resident in the shared `h3-serve` CUDA context with:
- `PinnedBulkLoader` DMA safetensors streaming
- `DiffusionCohortScheduler` adaptive micro-batching by `(padded_h, padded_w, sigma)`
- Parallel CPU image decoding & PNG encoding
- `<0.25s` pinned-RAM `/sleep` & `/wake_up` (preserving INT8 weights and FP32 scales)
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from h3_app.imaging.kandinsky_imagesr_worker import (
    DEFAULT_PRECISION,
    FLUX_SCALE_FACTOR,
    _build_models,
    _infer_flash_layout,
    _wavelet_color_transfer,
    compute_sigma,
    normalize_precision,
)
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.sched.cohort import DiffusionCohortScheduler

DEFAULT_KANDINSKY_IMAGESR_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"


def _module_tensor_refs(module: torch.nn.Module) -> list[tuple[Any, str]]:
    """Collect `(owner_dict, key)` refs for every parameter and buffer in `module`."""
    refs: list[tuple[Any, str]] = []
    for sub in module.modules():
        for k, v in sub._parameters.items():
            if torch.is_tensor(v):
                refs.append((sub._parameters, k))
        for k, v in sub._buffers.items():
            if torch.is_tensor(v):
                refs.append((sub._buffers, k))
    return refs


def _offload_module_to_pinned_cpu(module: torch.nn.Module, device: torch.device) -> float:
    cpu_dev = torch.device("cpu")
    use_pin = device.type == "cuda"
    moved_bytes = 0
    seen: dict[int, torch.Tensor] = {}
    for container, key in _module_tensor_refs(module):
        t = container[key]
        ptr = t.data_ptr()
        cached = seen.get(ptr)
        if cached is not None:
            container[key] = torch.nn.Parameter(cached, requires_grad=False) if isinstance(t, torch.nn.Parameter) else cached
            continue
        moved_bytes += t.numel() * t.element_size()
        cpu_t = t.detach().to(cpu_dev, copy=True)
        if use_pin:
            try:
                cpu_t = cpu_t.pin_memory()
            except RuntimeError:
                pass
        seen[ptr] = cpu_t
        container[key] = torch.nn.Parameter(cpu_t, requires_grad=False) if isinstance(t, torch.nn.Parameter) else cpu_t
    return moved_bytes / float(1 << 30)


def _restore_module_to_device(module: torch.nn.Module, device: torch.device) -> None:
    non_blocking = device.type == "cuda"
    seen: dict[int, torch.Tensor] = {}
    for container, key in _module_tensor_refs(module):
        t = container[key]
        ptr = t.data_ptr()
        cached = seen.get(ptr)
        if cached is not None:
            container[key] = torch.nn.Parameter(cached, requires_grad=False) if isinstance(t, torch.nn.Parameter) else cached
            continue
        gpu_t = t.to(device, non_blocking=non_blocking)
        seen[ptr] = gpu_t
        container[key] = torch.nn.Parameter(gpu_t, requires_grad=False) if isinstance(t, torch.nn.Parameter) else gpu_t


def _load_pil_rgb(source: Path | bytes) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    with Image.open(io.BytesIO(source)) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def _encode_png_b64(rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG", compress_level=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _map_parallel(items: list[Any], fn: Callable[[Any], Any], *, min_parallel: int = 2) -> list[Any]:
    if len(items) < min_parallel:
        return [fn(x) for x in items]
    workers = min(8, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


@dataclass(eq=False)
class _UpscaleTask:
    ref_np: np.ndarray  # [H, W, 3] float32 in [0, 1]
    target_w: int
    target_h: int
    pad_w: int
    pad_h: int
    sigma: float


class KandinskyImageSRRunner:
    """Resident `h3-serve` runner for Kandinsky ImageSR 2.0 Flash (2B DiT + FLUX.1 VAE)."""

    model_id: str = DEFAULT_KANDINSKY_IMAGESR_MODEL_ID

    def __init__(
        self,
        dit: torch.nn.Module,
        vae: torch.nn.Module,
        *,
        precision: str = DEFAULT_PRECISION,
        model_id: str = DEFAULT_KANDINSKY_IMAGESR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = 4,
    ) -> None:
        self.dit = dit
        self.vae = vae
        self.precision = normalize_precision(precision)
        self.model_id = model_id
        self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        self.max_batch_size = max(1, int(max_batch_size))

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._processed_images = 0

        self._scheduler: DiffusionCohortScheduler[_UpscaleTask, np.ndarray] = DiffusionCohortScheduler(
            name="kandinsky_imagesr",
            plan_fn=self._plan_task,
            infer_fn=self._infer_cohort,
            coalesce_window_s=0.003,
            max_pending=64,
        )

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return 4.5 * 1024.0 if self.precision == "int8" else 6.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "precision": self.precision,
                "active_requests": int(self._active_requests),
                "processed_images": int(self._processed_images),
                "queued_items": int(self._scheduler.queued_count()),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError(f"Cannot sleep {self.model_id!r} while requests are active")
            _offload_module_to_pinned_cpu(self.dit, self.device)
            _offload_module_to_pinned_cpu(self.vae, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            _restore_module_to_device(self.dit, self.device)
            _restore_module_to_device(self.vae, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        self._scheduler.stop()
        with self._lock:
            self.dit = None  # type: ignore[assignment]
            self.vae = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        vae_path: str | Path | None = None,
        precision: str = DEFAULT_PRECISION,
        model_id: str = DEFAULT_KANDINSKY_IMAGESR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = 4,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "KandinskyImageSRRunner":
        prec = normalize_precision(precision)
        dev = torch.device(device)
        if dtype is not None:
            act_dtype = dtype
        elif dev.type == "cuda":
            act_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            act_dtype = torch.float32

        src = Path(model_path).resolve()
        if src.is_dir():
            dit_candidates = [
                p for p in sorted(src.glob("*.safetensors"))
                if "ae" != p.stem.lower() and "vae" not in p.name.lower()
            ]
            if not dit_candidates:
                raise FileNotFoundError(f"No Kandinsky ImageSR DiT safetensors found in {src}")
            dit_file = dit_candidates[0]
            if vae_path is not None:
                vae_file = Path(vae_path).resolve()
            elif (src / "ae.safetensors").is_file():
                vae_file = src / "ae.safetensors"
            elif (src.parent / "vae" / "ae.safetensors").is_file():
                vae_file = src.parent / "vae" / "ae.safetensors"
            else:
                raise FileNotFoundError(f"Could not locate FLUX.1 VAE ae.safetensors for {src}")
        else:
            dit_file = src
            if vae_path is not None:
                vae_file = Path(vae_path).resolve()
            elif (src.parent / "ae.safetensors").is_file():
                vae_file = src.parent / "ae.safetensors"
            elif (src.parent.parent / "vae" / "ae.safetensors").is_file():
                vae_file = src.parent.parent / "vae" / "ae.safetensors"
            else:
                raise FileNotFoundError(f"Could not locate FLUX.1 VAE ae.safetensors beside {src}")

        if not vae_file.is_file():
            raise FileNotFoundError(f"Missing FLUX.1 VAE checkpoint: {vae_file}")

        if prec == "int8":
            try:
                import comfy_kitchen as _ck  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Kandinsky ImageSR 2.0 Flash INT8 ConvRot requires comfy-kitchen in the h3-serve environment."
                ) from exc

        FluxAutoencoderKL, KandinskyImageSRFlashModel, prepare_quant = _build_models()

        stamp(f"DMA-streaming Kandinsky ImageSR 2.0 Flash ({prec}) + FLUX.1 VAE")
        with PinnedBulkLoader(dev) as bulk:
            _, vae_hdr, _ = bulk.read_header(vae_file)
            vae_sd, _ = bulk.load_tensors_to_device(vae_file, list(vae_hdr.keys()))
            _, dit_hdr, _ = bulk.read_header(dit_file)
            dit_sd, _ = bulk.load_tensors_to_device(dit_file, list(dit_hdr.keys()))

        vae = FluxAutoencoderKL()
        vae.load_state_dict(vae_sd, strict=True, assign=True)
        vae.eval().to(device=dev, dtype=act_dtype)
        del vae_sd

        layout = _infer_flash_layout(dit_sd)
        model_dim = int(dit_sd["visual_embeddings.in_layer.bias"].shape[0])
        dit = KandinskyImageSRFlashModel(layout, model_dim=model_dim)
        dit_sd = prepare_quant(dit, dit_sd)
        dit.load_state_dict(dit_sd, strict=True, assign=True)
        dit.eval()
        for _name, param in dit.named_parameters():
            if param.dtype.is_floating_point:
                param.data = param.data.to(device=dev, dtype=act_dtype)
            else:
                param.data = param.data.to(device=dev)
        for _name, buf in dit.named_buffers():
            buf.data = buf.data.to(device=dev)
        del dit_sd

        return cls(
            dit,
            vae,
            precision=prec,
            model_id=model_id,
            device=dev,
            dtype=act_dtype,
            max_batch_size=max_batch_size,
        )

    def _plan_task(self, task: _UpscaleTask) -> tuple[Any, int, float]:
        padded_h = task.target_h + task.pad_h
        padded_w = task.target_w + task.pad_w
        pixels = padded_h * padded_w
        # Cap batch size on large 2K+ outputs to keep VRAM bounded.
        limit = 1 if pixels >= (1536 * 1536) else self.max_batch_size
        group_key = (padded_h, padded_w, round(task.sigma, 6))
        return group_key, limit, float(pixels)

    @torch.inference_mode()
    def _infer_cohort(self, tasks: list[_UpscaleTask]) -> list[np.ndarray]:
        with self._lock:
            if self._sleeping:
                raise RuntimeError(f"{self.model_id!r} is sleeping; wake_up() before inference")
            ref_list: list[torch.Tensor] = []
            enc_list: list[torch.Tensor] = []
            for tk in tasks:
                ref_t = (
                    torch.from_numpy(np.ascontiguousarray(tk.ref_np))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=self.device, dtype=torch.float32)
                )
                ref_list.append(ref_t)
                if tk.pad_w or tk.pad_h:
                    enc_in = F.pad(ref_t, (0, tk.pad_w, 0, tk.pad_h), mode="reflect")
                else:
                    enc_in = ref_t
                enc_list.append((enc_in * 2.0 - 1.0).to(dtype=self.dtype))

            enc_batch = torch.cat(enc_list, dim=0)
            latent = self.vae.encode_tiled(enc_batch)
            x = (latent * FLUX_SCALE_FACTOR).to(dtype=self.dtype)
            sigma = float(tasks[0].sigma)
            t_tensor = torch.full((len(tasks),), sigma * 1000.0, device=self.device, dtype=torch.float32)
            vel = self.dit(x, t_tensor)
            denoised = (x - sigma * vel).to(dtype=self.dtype)
            decoded = self.vae.decode_tiled((denoised / FLUX_SCALE_FACTOR).to(dtype=self.dtype))
            out_batch = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)

            results: list[np.ndarray] = []
            for idx, tk in enumerate(tasks):
                out_t = out_batch[idx : idx + 1, :, : tk.target_h, : tk.target_w]
                colored = _wavelet_color_transfer(out_t, ref_list[idx])
                out_np = colored[0].permute(1, 2, 0).mul(255.0).round().clamp(0, 255).byte().cpu().numpy()
                results.append(out_np)

            with self._state_lock:
                self._processed_images += len(tasks)
            return results

    def upscale_images_http(
        self,
        *,
        image_sources: list[Path | bytes],
        scales: list[float] | None = None,
        creativities: list[float] | None = None,
        scale: float = 2.0,
        creativity: float = 4.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not image_sources:
            return {"images": []}
        eff_scales = scales if (scales and len(scales) == len(image_sources)) else [float(scale)] * len(image_sources)
        eff_creats = (
            creativities
            if (creativities and len(creativities) == len(image_sources))
            else [float(creativity)] * len(image_sources)
        )

        def _prep_one(item: tuple[Path | bytes, float, float]) -> _UpscaleTask:
            src, sc, cr = item
            img = _load_pil_rgb(src)
            orig_w, orig_h = img.size
            target_w = max(8, int(round(orig_w * float(sc))))
            target_h = max(8, int(round(orig_h * float(sc))))
            scaled = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
            pad_w = (8 - (target_w % 8)) % 8
            pad_h = (8 - (target_h % 8)) % 8
            ref_np = np.asarray(scaled, dtype=np.float32) / 255.0
            return _UpscaleTask(
                ref_np=ref_np,
                target_w=target_w,
                target_h=target_h,
                pad_w=pad_w,
                pad_h=pad_h,
                sigma=compute_sigma(sc, cr),
            )

        tasks = _map_parallel(list(zip(image_sources, eff_scales, eff_creats)), _prep_one)

        with self._state_lock:
            self._active_requests += 1
        try:
            out_arrays, _errors = self._scheduler.submit_many(tasks, cancel_event=cancel_event)
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

        def _enc_one(pair: tuple[np.ndarray | None, _UpscaleTask]) -> dict[str, Any]:
            arr, tk = pair
            if arr is None:
                raise RuntimeError("Kandinsky ImageSR produced no output")
            return {
                "png_base64": _encode_png_b64(arr),
                "width": int(tk.target_w),
                "height": int(tk.target_h),
            }

        return {"images": _map_parallel(list(zip(out_arrays, tasks)), _enc_one)}


__all__ = [
    "DEFAULT_KANDINSKY_IMAGESR_MODEL_ID",
    "KandinskyImageSRRunner",
]
