"""Unified `h3-serve` geometry runners for Depth Pro 2 and MoGe-3 (`h3_app.serve.models.geometry`).

Keeps `DepthPro2` (metric depth + focal length) and `MoGe-3` (metric depth + view-space surface normals)
resident in the shared `h3-serve` CUDA context with `<0.15s` pinned-RAM `/sleep` & `/wake_up`,
adaptive GPU batching, and parallel CPU image decoding + PNG encoding (eliminating ComfyUI graph
serialization, `model.to(device) -> model.to("cpu")` thrashing, and temp PNG round-trips).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import math
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch

from h3_app.serve.io import PinnedBulkLoader

DEFAULT_DEPTH_PRO2_MODEL_ID = "apple/DepthPro2-L"
DEFAULT_MOGE3_MODEL_ID = "Ruicheng/moge-3-vitg"


# ---------------------------------------------------------------------------
# Exact Artifact Encoders (Bit-Identical to `H3EstimateDepthPro2` / `H3EstimateMoGe3`)
# ---------------------------------------------------------------------------


def encode_depthpro2_artifacts(
    depth_np: np.ndarray,
    rgb_np: np.ndarray,
    f_px: float | None,
    preset: str,
) -> tuple[Image.Image, dict[str, Any]]:
    """Pack metric depth into lossless 16-bit RG8+sky PNG and auto-derived scene anchors."""
    depth_arr = np.asarray(depth_np, dtype=np.float32)
    while depth_arr.ndim > 2 and depth_arr.shape[0] == 1:
        depth_arr = depth_arr[0]
    if depth_arr.ndim != 2:
        raise ValueError(f"Expected 2D depth map, got shape {depth_arr.shape}")
    height, width = int(depth_arr.shape[0]), int(depth_arr.shape[1])
    rgb_arr = np.asarray(rgb_np, dtype=np.uint8)

    sky_mask = (~np.isfinite(depth_arr)) | (depth_arr <= 0.0) | (depth_arr > 150.0)
    sky_depth = np.where((~np.isfinite(depth_arr)) | (depth_arr <= 0.0), 150.0, depth_arr)
    sky_float = np.clip((sky_depth - 60.0) / 90.0, 0.0, 1.0).astype(np.float32)
    sky_u8 = np.rint(sky_float * 255.0).astype(np.uint8)
    inv = np.where(sky_mask, 0.0, 1.0 / np.clip(depth_arr, 0.05, 150.0)).astype(np.float32)

    valid_mask = ~sky_mask
    valid_count = int(valid_mask.sum())
    if valid_count >= 16:
        valid_inv = inv[valid_mask]
        valid_z = np.clip(depth_arr[valid_mask], 0.1, 150.0)
        inv_min = 0.0
        inv_max = float(max(float(np.percentile(valid_inv, 99.5)), 1e-3))
        z_p10, z_p25, z_p50, z_p75, z_p90 = [
            float(v) for v in np.percentile(valid_z, (10.0, 25.0, 50.0, 75.0, 90.0))
        ]
    else:
        inv_min, inv_max = 0.0, 1.0
        z_p10, z_p25, z_p50, z_p75, z_p90 = 2.0, 4.0, 8.0, 16.0, 32.0
        valid_z = np.array([z_p50], dtype=np.float32)

    u = np.clip((inv - inv_min) / (inv_max - inv_min), 0.0, 1.0).astype(np.float32)
    q = np.rint(u * 65535.0).astype(np.uint16)
    r_ch = (q >> 8).astype(np.uint8)
    g_ch = (q & 0xFF).astype(np.uint8)
    png_image = Image.fromarray(np.stack((r_ch, g_ch, sky_u8), axis=-1), mode="RGB")

    scale = min(1.0, 160.0 / max(width, height))
    aw = max(16, int(round(width * scale)))
    ah = max(16, int(round(height * scale)))
    ys = np.linspace(0, height - 1, ah).astype(np.intp)
    xs = np.linspace(0, width - 1, aw).astype(np.intp)
    u_s = u[np.ix_(ys, xs)]
    z_s = np.clip(depth_arr[np.ix_(ys, xs)], 0.1, 150.0)
    valid_s = valid_mask[np.ix_(ys, xs)]
    sky_s = sky_float[np.ix_(ys, xs)]
    rgb_s = np.asarray(rgb_arr[np.ix_(ys, xs)], dtype=np.float32) / 255.0
    gx = (np.arange(aw, dtype=np.float32) + 0.5) / aw
    gy = (np.arange(ah, dtype=np.float32) + 0.5) / ah
    uu, vv = np.meshgrid(gx, gy)

    su, sv, subject_z = 0.5, 0.46, z_p50
    if int(valid_s.sum()) >= 16:
        salience = np.exp(-(((uu - 0.5) ** 2) / 0.09 + ((vv - 0.46) ** 2) / 0.11)) * (0.5 + 0.5 * u_s)
        salience = np.where(valid_s, salience, 0.0)
        lo_u, hi_u = [float(v) for v in np.percentile(u_s[valid_s], (20.0, 92.0))]
        if hi_u - lo_u > 1e-4:
            hist, edges = np.histogram(u_s[valid_s], bins=32, range=(lo_u, hi_u), weights=salience[valid_s])
            peak = int(np.argmax(hist))
            target_u = 0.5 * float(edges[peak] + edges[peak + 1])
            in_bin = valid_s & (u_s >= edges[peak]) & (u_s <= edges[peak + 1] + 1e-6)
            w_bin = np.where(in_bin, salience, 0.0)
            w_sum = float(w_bin.sum())
            if w_sum > 1e-6:
                su = float((uu * w_bin).sum() / w_sum)
                sv = float((vv * w_bin).sum() / w_sum)
            subject_inv = inv_min + target_u * (inv_max - inv_min)
        else:
            subject_inv = float(np.median(inv[valid_mask]))
        subject_z = float(min(150.0, max(0.1, 1.0 / max(subject_inv, 1e-4))))

    fg_frac = float((valid_z < subject_z * 0.68).mean()) if valid_count >= 16 else 0.0
    if z_p10 < subject_z * 0.62 and fg_frac >= 0.04:
        rack_start_z = float(z_p10)
    else:
        rack_start_z = float(min(150.0, max(z_p75, subject_z * 1.9)))

    luma = 0.299 * rgb_s[..., 0] + 0.587 * rgb_s[..., 1] + 0.114 * rgb_s[..., 2]
    warm = np.where(
        valid_s,
        np.clip(rgb_s[..., 0] - rgb_s[..., 2], 0.0, 1.0)
        * np.clip(rgb_s[..., 0] - 0.45 * rgb_s[..., 1], 0.0, 1.0)
        * (luma ** 2),
        0.0,
    )
    wu, wv, wz, warm_strength = 0.5, 0.62, float(min(150.0, subject_z * 0.9)), 0.45
    if int(valid_s.sum()) >= 16:
        warm_valid = warm[valid_s]
        thresh = float(np.percentile(warm_valid, 98.5))
        top_mask = valid_s & (warm >= max(thresh, 1e-6))
        if top_mask.any():
            mean_top_warm = float(warm[top_mask].mean())
            if mean_top_warm > 0.02:
                w_warm = np.where(top_mask, warm, 0.0)
                w_sum = float(w_warm.sum())
                if w_sum > 1e-6:
                    wu = float((uu * w_warm).sum() / w_sum)
                    wv = float((vv * w_warm).sum() / w_sum)
                    wz = float(np.median(z_s[top_mask]))
                    warm_strength = float(min(1.0, mean_top_warm * 8.0))

    upper = vv <= 0.55
    sky_w = np.where(upper, (0.7 * sky_s + 0.3 * (1.0 - u_s)) * (luma ** 2), 0.0)
    sky_w_sum = float(sky_w.sum())
    if sky_w_sum > max(0.05, 0.002 * sky_w.size):
        sky_u = float((uu * sky_w).sum() / sky_w_sum)
        sky_v = float((vv * sky_w).sum() / sky_w_sum)
    else:
        sky_u, sky_v = 0.26, 0.12

    log_span = math.log(max(z_p90, 0.2) / max(z_p10, 0.1))
    auto_strength = round(min(1.0, max(0.0, (log_span - 0.15) / 0.85)), 3)
    focal_px = (
        float(f_px)
        if (f_px is not None and math.isfinite(float(f_px)) and float(f_px) > 1.0)
        else max(width, height) * 1.1
    )

    meta = {
        "version": 1,
        "preset": str(preset),
        "width": width,
        "height": height,
        "f_px": round(focal_px, 2),
        "inv_min": round(inv_min, 6),
        "inv_max": round(inv_max, 6),
        "is_metric": True,
        "z_p10": round(z_p10, 3),
        "z_p25": round(z_p25, 3),
        "z_p50": round(z_p50, 3),
        "z_p75": round(z_p75, 3),
        "z_p90": round(z_p90, 3),
        "sky_fraction": round(float(sky_mask.mean()), 4),
        "subject_z": round(subject_z, 3),
        "subject_uv": [round(su, 4), round(sv, 4)],
        "rack_start_z": round(rack_start_z, 3),
        "warm_anchor": {
            "u": round(wu, 4),
            "v": round(wv, 4),
            "z": round(wz, 3),
            "strength": round(warm_strength, 3),
        },
        "sky_dir": {"u": round(sky_u, 4), "v": round(sky_v, 4)},
        "auto_strength": auto_strength,
    }
    return png_image, meta


def encode_moge_normal_artifacts(
    normal_np: np.ndarray,
    mask_np: np.ndarray | None,
    preset: str,
) -> tuple[Image.Image, dict[str, Any]]:
    """Encode MoGe view-space OpenCV normals + validity mask into an RGBA8 PNG matching WebGPU fsBakeNormalAo."""
    arr = np.asarray(normal_np, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) normal map, got {arr.shape}")
    height, width = int(arr.shape[0]), int(arr.shape[1])

    finite = np.isfinite(arr).all(axis=-1)
    norms = np.linalg.norm(np.where(finite[..., None], arr, 0.0), axis=-1)
    valid = finite & (norms > 1e-4)
    if mask_np is not None:
        mask_arr = np.asarray(mask_np)
        if mask_arr.shape[:2] == (height, width):
            if np.issubdtype(mask_arr.dtype, np.floating):
                valid = valid & (mask_arr > 0.5)
            else:
                valid = valid & (mask_arr.astype(bool))

    safe_norms = np.where(valid, norms, 1.0)[..., None]
    raw_unit = np.where(valid[..., None], arr / safe_norms, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    clamped = raw_unit.copy()
    clamped[..., 2] = np.minimum(clamped[..., 2], 0.0)
    clamped_norms = np.linalg.norm(clamped, axis=-1)
    ok_clamped = valid & (clamped_norms > 1e-4)
    safe_clamped = np.where(ok_clamped, clamped_norms, 1.0)[..., None]
    unit = np.where(ok_clamped[..., None], clamped / safe_clamped, np.array([0.0, 0.0, -1.0], dtype=np.float32))

    r_ch = np.rint(np.clip(unit[..., 0] * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    g_ch = np.rint(np.clip(unit[..., 1] * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    b_ch = np.rint(np.clip(-unit[..., 2], 0.0, 1.0) * 255.0).astype(np.uint8)
    a_ch = np.where(valid, 255, 0).astype(np.uint8)
    png_image = Image.fromarray(np.stack((r_ch, g_ch, b_ch, a_ch), axis=-1), mode="RGBA")

    valid_fraction = float(valid.mean()) if height * width > 0 else 0.0
    meta = {
        "preset": str(preset),
        "width": width,
        "height": height,
        "encoding": "view_opencv_hemisphere_rgba",
        "valid_fraction": round(valid_fraction, 4),
    }
    return png_image, meta


def _image_to_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_rgb_array(source: Path | bytes) -> np.ndarray:
    if isinstance(source, Path):
        with Image.open(source) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
    with Image.open(io.BytesIO(source)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def _map_parallel(items: list[Any], fn: Callable[[Any], Any], *, min_parallel: int = 2) -> list[Any]:
    if len(items) >= min_parallel:
        with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
            return list(pool.map(fn, items))
    return [fn(item) for item in items]


def _decode_images_parallel(sources: list[Path | bytes]) -> list[np.ndarray]:
    return _map_parallel(sources, _load_rgb_array, min_parallel=3)


def _offload_module(module: torch.nn.Module, device: torch.device) -> None:
    if device.type == "cuda":
        # Move parameters & buffers to pinned CPU RAM for `<0.15s` H2D wake.
        for sub in module.modules():
            for name, param in list(sub._parameters.items()):
                if param is not None:
                    cpu_t = param.data.detach().to("cpu", copy=True)
                    try:
                        cpu_t = cpu_t.pin_memory()
                    except RuntimeError:
                        pass
                    param.data = cpu_t
            for name, buf in list(sub._buffers.items()):
                if buf is not None:
                    cpu_t = buf.detach().to("cpu", copy=True)
                    try:
                        cpu_t = cpu_t.pin_memory()
                    except RuntimeError:
                        pass
                    sub._buffers[name] = cpu_t
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    else:
        module.to("cpu")


def _restore_module(module: torch.nn.Module, device: torch.device) -> None:
    if device.type == "cuda":
        for sub in module.modules():
            for name, param in list(sub._parameters.items()):
                if param is not None:
                    param.data = param.data.to(device, non_blocking=True)
            for name, buf in list(sub._buffers.items()):
                if buf is not None:
                    sub._buffers[name] = buf.to(device, non_blocking=True)
        torch.cuda.synchronize(device)
    else:
        module.to(device)


# ---------------------------------------------------------------------------
# Shared Base Geometry Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class _BaseGeometryRunner:
    """Shared lifecycle, pinned-RAM sleep/wake, and stats for resident geometry models."""

    model_id: str = ""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        preset: str,
        model_id: str,
        device: torch.device,
    ) -> None:
        self.model = model
        self.preset = preset
        self.model_id = model_id
        self.device = device
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._processed_images = 0

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "preset": self.preset,
                "active_requests": int(self._active_requests),
                "processed_images": int(self._processed_images),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError(f"Cannot sleep {type(self).__name__} while requests are active")
            _offload_module(self.model, self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            _restore_module(self.model, self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self.model = None  # type: ignore[assignment]
            with self._state_lock:
                self._sleeping = True
            if self.device.type == "cuda":
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Depth Pro 2 Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class DepthPro2Runner(_BaseGeometryRunner):
    """Resident `h3-serve` runner for Apple Depth Pro 2 (`depthpro2-s/b/l/h`)."""

    model_id: str = DEFAULT_DEPTH_PRO2_MODEL_ID

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        preset: str,
        model_id: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(model, preset=preset, model_id=model_id, device=device)
        self.dtype = dtype

    def footprint_mib(self) -> float:
        p = self.preset.lower()
        if p.endswith("-h"):
            return 2.4 * 1024.0
        if p.endswith("-l"):
            return 1.6 * 1024.0
        return 1.1 * 1024.0

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        focal_path: str | Path | None = None,
        preset: str = "depthpro2-l",
        model_id: str = DEFAULT_DEPTH_PRO2_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "DepthPro2Runner":
        from depth_pro_2.model import PRESETS, DepthPro2

        if preset not in PRESETS:
            raise ValueError(f"Unknown Depth Pro 2 preset: {preset}")
        dev = torch.device(device)
        prec = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        src_path = Path(model_path).resolve()
        if src_path.is_dir():
            # Accept either a direct `.safetensors` file or a directory containing `depthpro2_<size>.safetensors`
            slug = preset.replace("-", "_") + ".safetensors"
            main_file = src_path / slug
            if not main_file.is_file():
                cands = [p for p in sorted(src_path.glob("*.safetensors")) if "focal" not in p.name.lower()]
                if not cands:
                    raise FileNotFoundError(f"No Depth Pro 2 checkpoint found in {src_path}")
                main_file = cands[0]
            fov_file = Path(focal_path).resolve() if focal_path else (src_path / "depthpro2_focal.safetensors")
        else:
            main_file = src_path
            fov_file = Path(focal_path).resolve() if focal_path else (src_path.parent / "depthpro2_focal.safetensors")
        if not fov_file.is_file():
            raise FileNotFoundError(f"Missing Depth Pro 2 focal checkpoint: {fov_file}")

        stamp(f"DMA-streaming Depth Pro 2 ({preset}) weights")
        cfg = PRESETS[preset]
        model = DepthPro2(
            backbone_preset=cfg.backbone_preset,
            reassembled_blocks=cfg.reassembled_blocks,
            cross_frame_blocks=cfg.cross_frame_blocks,
            dims_reassemble=cfg.dims_reassemble,
            dim_decoder=cfg.dim_decoder,
            fov=True,
            precision=prec,
        )
        with PinnedBulkLoader(dev) as bulk:
            state_dict = bulk.load_file(main_file)
            fov_state = bulk.load_file(fov_file)
        state_dict.update({f"fov.{k}": v for k, v in fov_state.items()})
        model.load_state_dict(state_dict, strict=True)
        model.to(dev).eval()
        return cls(model, preset=preset, model_id=model_id, device=dev, dtype=prec)

    @torch.inference_mode()
    def estimate_geometry_http(
        self,
        *,
        image_sources: list[Path | bytes],
        outputs: str = "depth",
        preset: str | None = None,
        cancel_event: threading.Event | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if outputs not in ("depth", "both"):
            raise ValueError("Depth Pro 2 only supports depth estimation")
        if not image_sources:
            return {"depth_maps": []}

        eff_preset = preset or self.preset
        rgb_list = _decode_images_parallel(image_sources)

        with self._state_lock:
            self._active_requests += 1
        try:
            raw_preds: list[tuple[np.ndarray, np.ndarray, float]] = []
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("DepthPro2Runner is sleeping; wake_up() before inference")
                for rgb_np in rgb_list:
                    if cancel_event is not None and cancel_event.is_set():
                        return {"depth_maps": []}
                    t_rgb = (
                        torch.from_numpy(np.ascontiguousarray(rgb_np))
                        .to(device=self.device, dtype=torch.float32)
                        .div_(255.0)
                        .permute(2, 0, 1)
                        .mul_(2.0)
                        .sub_(1.0)
                    )
                    pred = self.model.infer(t_rgb, f_px=None)
                    depth_np = pred["depth"].detach().float().squeeze().cpu().numpy()
                    focal_t = pred.get("focallength_px")
                    f_px = (
                        float(focal_t.detach().float().cpu().item())
                        if focal_t is not None
                        else float(max(rgb_np.shape[0], rgb_np.shape[1]) * 1.1)
                    )
                    raw_preds.append((depth_np, rgb_np, f_px))
                with self._state_lock:
                    self._processed_images += len(raw_preds)

            def _encode_one(item: tuple[np.ndarray, np.ndarray, float]) -> dict[str, Any]:
                d_np, r_np, fp = item
                png_img, meta = encode_depthpro2_artifacts(d_np, r_np, fp, eff_preset)
                return {"png_base64": _image_to_png_b64(png_img), "meta": meta}

            return {"depth_maps": _map_parallel(raw_preds, _encode_one)}
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)


# ---------------------------------------------------------------------------
# MoGe-3 Runner (`ManagedModelRunner` — Metric Depth + Surface Normals)
# ---------------------------------------------------------------------------


class MoGe3Runner(_BaseGeometryRunner):
    """Resident `h3-serve` runner for MoGe-3 (`moge3-vitg`) metric depth + view-space normal estimation."""

    model_id: str = DEFAULT_MOGE3_MODEL_ID

    def footprint_mib(self) -> float:
        return 2.2 * 1024.0

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        preset: str = "moge3-vitg",
        model_id: str = DEFAULT_MOGE3_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "MoGe3Runner":
        try:
            from custom_nodes.H3Acceleration import H3EstimateMoGe3

            H3EstimateMoGe3._patch_flex_gemm_triton_kernels()
        except Exception:
            pass
        from moge.model.v3 import MoGeModel

        dev = torch.device(device)
        src = Path(model_path).resolve()
        if src.is_dir():
            cands = sorted(src.glob("*.pt")) + sorted(src.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No MoGe-3 checkpoint found in {src}")
            ckpt_file = cands[0]
        else:
            ckpt_file = src
        stamp(f"Loading MoGe-3 ({preset}) onto {dev}")
        model = MoGeModel.from_pretrained(str(ckpt_file))
        model.to(dev).eval()
        return cls(model, preset=preset, model_id=model_id, device=dev)

    @torch.inference_mode()
    def estimate_geometry_http(
        self,
        *,
        image_sources: list[Path | bytes],
        outputs: str = "both",
        preset: str | None = None,
        refine_steps: int = 3,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        want_depth = outputs in ("both", "depth")
        want_normal = outputs in ("both", "normal")
        if not want_depth and not want_normal:
            raise ValueError(f"Unsupported MoGe-3 outputs mode: {outputs}")
        if not image_sources:
            out: dict[str, Any] = {}
            if want_depth:
                out["depth_maps"] = []
            if want_normal:
                out["normal_maps"] = []
            return out

        eff_preset = preset or self.preset
        steps = max(0, int(refine_steps))
        rgb_list = _decode_images_parallel(image_sources)

        # Group indices by `(H, W)` so same-size stills run in true batched GPU passes!
        size_groups: dict[tuple[int, int], list[int]] = {}
        for idx, arr in enumerate(rgb_list):
            size_groups.setdefault((int(arr.shape[0]), int(arr.shape[1])), []).append(idx)

        raw_depth: list[tuple[np.ndarray, np.ndarray, float] | None] = [None] * len(rgb_list)
        raw_normal: list[tuple[np.ndarray, np.ndarray | None] | None] = [None] * len(rgb_list)

        use_fp16 = self.device.type == "cuda"
        can_direct_forward = hasattr(self.model, "num_tokens_range") and callable(getattr(self.model, "forward", None))
        model_dtype = getattr(self.model, "dtype", torch.float32)
        max_tokens = int(getattr(self.model, "num_tokens_range", (1200, 3600))[1])

        with self._state_lock:
            self._active_requests += 1
        try:
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("MoGe3Runner is sleeping; wake_up() before inference")
                for (_h, _w), indices in size_groups.items():
                    chunk_size = min(2 if want_depth else 4, max(1, len(indices)))
                    pos = 0
                    while pos < len(indices):
                        if cancel_event is not None and cancel_event.is_set():
                            return {}
                        cur = min(chunk_size, len(indices) - pos)
                        sub_indices = indices[pos : pos + cur]
                        sub_np = np.stack([rgb_list[i] for i in sub_indices], axis=0)
                        sub_t = (
                            torch.from_numpy(sub_np)
                            .to(device=self.device, dtype=model_dtype)
                            .div_(255.0)
                            .permute(0, 3, 1, 2)
                            .contiguous()
                        )
                        try:
                            if want_depth:
                                pred = self.model.infer(
                                    sub_t,
                                    force_projection=False,
                                    apply_mask=True,
                                    refine_steps=steps,
                                    use_fp16=use_fp16,
                                )
                            elif can_direct_forward:
                                amp_ctx = (
                                    torch.autocast(device_type="cuda", dtype=torch.float16)
                                    if (use_fp16 and model_dtype != torch.float16)
                                    else contextlib.nullcontext()
                                )
                                with amp_ctx:
                                    pred = self.model(sub_t, num_tokens=max_tokens, refine_steps=0)
                            else:
                                pred = self.model.infer(
                                    sub_t,
                                    force_projection=False,
                                    refine_steps=0,
                                    use_fp16=use_fp16,
                                )
                        except getattr(torch, "OutOfMemoryError", RuntimeError) as exc:
                            if (
                                not isinstance(exc, getattr(torch, "OutOfMemoryError", ()))
                                and "out of memory" not in str(exc).lower()
                            ):
                                raise
                            if cur <= 1:
                                raise
                            chunk_size = max(1, cur // 2)
                            if self.device.type == "cuda":
                                torch.cuda.empty_cache()
                            continue

                        depth_b = pred.get("depth") if want_depth else None
                        intr_b = pred.get("intrinsics") if want_depth else None
                        normal_b = pred.get("normal") if want_normal else None
                        mask_b = pred.get("mask")

                        for local_i, orig_idx in enumerate(sub_indices):
                            rgb_np = rgb_list[orig_idx]
                            h_i, w_i = int(rgb_np.shape[0]), int(rgb_np.shape[1])
                            if want_depth:
                                if depth_b is None:
                                    raise RuntimeError("MoGe-3 produced no metric depth output.")
                                d_np = depth_b[local_i].detach().float().squeeze().cpu().numpy()
                                f_px = float(max(h_i, w_i) * 1.1)
                                if intr_b is not None:
                                    k_mat = intr_b[local_i].detach().float().cpu().numpy()
                                    if k_mat.shape == (3, 3):
                                        fx = float(k_mat[0, 0]) * w_i
                                        fy = float(k_mat[1, 1]) * h_i
                                        if math.isfinite(fx) and math.isfinite(fy) and fx > 1.0 and fy > 1.0:
                                            f_px = 0.5 * (fx + fy)
                                raw_depth[orig_idx] = (d_np, rgb_np, f_px)
                            if want_normal:
                                if normal_b is None:
                                    raise RuntimeError("MoGe-3 produced no surface normal output.")
                                n_np = normal_b[local_i].detach().float().cpu().numpy()
                                m_np = mask_b[local_i].detach().float().cpu().numpy() if mask_b is not None else None
                                raw_normal[orig_idx] = (n_np, m_np)
                        pos += cur
                with self._state_lock:
                    self._processed_images += len(rgb_list)

            result: dict[str, Any] = {}
            if want_depth:
                def _enc_d(item: tuple[np.ndarray, np.ndarray, float] | None) -> dict[str, Any]:
                    assert item is not None
                    png_img, meta = encode_depthpro2_artifacts(item[0], item[1], item[2], eff_preset)
                    return {"png_base64": _image_to_png_b64(png_img), "meta": meta}

                result["depth_maps"] = _map_parallel(raw_depth, _enc_d)

            if want_normal:
                def _enc_n(item: tuple[np.ndarray, np.ndarray | None] | None) -> dict[str, Any]:
                    assert item is not None
                    png_img, meta = encode_moge_normal_artifacts(item[0], item[1], eff_preset)
                    return {"png_base64": _image_to_png_b64(png_img), "meta": meta}

                result["normal_maps"] = _map_parallel(raw_normal, _enc_n)

            return result
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)


__all__ = [
    "DEFAULT_DEPTH_PRO2_MODEL_ID",
    "DEFAULT_MOGE3_MODEL_ID",
    "DepthPro2Runner",
    "MoGe3Runner",
    "encode_depthpro2_artifacts",
    "encode_moge_normal_artifacts",
]
