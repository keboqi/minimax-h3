"""ComfyUI custom node for server-side hustvl/Moebius (0.22B) image inpainting."""

from __future__ import annotations

import os
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import comfy.model_management
import folder_paths

from .arch import build_moebius_model, build_moebius_scheduler, build_moebius_vae

_MOEBIUS_LOCK = Lock()
_MOEBIUS_CACHE: dict[str, Any] = {}


def _resolve_weight(name: str) -> str:
    base_dir = os.path.realpath(os.path.join(folder_paths.models_dir, "moebius"))
    clean = os.path.basename(str(name or "").strip())
    if not clean:
        raise ValueError("Moebius checkpoint filename must not be empty.")
    resolved = os.path.realpath(os.path.join(base_dir, clean))
    if os.path.commonpath((base_dir, resolved)) != base_dir or not os.path.isfile(resolved):
        raise FileNotFoundError(f"Missing Moebius checkpoint: {resolved}")
    return resolved


def _load_state_dict(path: str) -> dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return dict(load_file(path))
    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict) and "state_dict" in data and isinstance(data["state_dict"], dict):
        return data["state_dict"]
    return data


def _load_pipeline(model_path: str, vae_path: str, dtype: torch.dtype):
    key = f"{model_path}|{vae_path}|{dtype}"
    with _MOEBIUS_LOCK:
        cached = _MOEBIUS_CACHE.get("entry")
        if cached is not None and cached[0] == key:
            return cached[1]
        _MOEBIUS_CACHE.clear()
        model = build_moebius_model()
        model.load_state_dict(_load_state_dict(model_path), strict=True)
        model.to(dtype=dtype).eval()

        vae = build_moebius_vae()
        vae.load_state_dict(_load_state_dict(vae_path), strict=True)
        vae.to(dtype=dtype).eval()

        scheduler = build_moebius_scheduler()
        entry = (model, vae, scheduler)
        _MOEBIUS_CACHE["entry"] = (key, entry)
        return entry


class H3InpaintMoebius:
    """Inpaint masked 512x512 RGB crops in a single batched pass using hustvl/Moebius."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "model_name": ("STRING", {"default": "moebius_places2.bin"}),
                "vae_name": ("STRING", {"default": "moebius_vae.bin"}),
                "steps": ("INT", {"default": 20, "min": 4, "max": 50}),
                "cfg": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 7.5, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "filename_prefix": ("STRING", {"default": "h3/soundstage_moebius/crop"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "inpaint"
    OUTPUT_NODE = True
    CATEGORY = "H3/Effects"

    def inpaint(self, image, mask, model_name, vae_name, steps, cfg, seed, filename_prefix):
        model_path = _resolve_weight(model_name)
        vae_path = _resolve_weight(vae_name)
        device = comfy.model_management.get_torch_device()
        dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
        model, vae, scheduler = _load_pipeline(model_path, vae_path, dtype)

        if image.shape[0] != mask.shape[0]:
            raise ValueError(f"Moebius batch mismatch: {image.shape[0]} images vs {mask.shape[0]} masks.")
        batch = int(image.shape[0])
        h_in, w_in = int(image.shape[1]), int(image.shape[2])
        target_size = 512

        full_output_folder, filename, counter, subfolder, _prefix = folder_paths.get_save_image_path(
            str(filename_prefix), folder_paths.get_output_directory(), w_in, h_in
        )
        os.makedirs(full_output_folder, exist_ok=True)

        results = []
        with _MOEBIUS_LOCK:
            try:
                if device.type != "cpu":
                    memory = (
                        comfy.model_management.module_size(model)
                        + comfy.model_management.module_size(vae)
                        + comfy.model_management.minimum_inference_memory()
                    )
                    comfy.model_management.free_memory(memory, device)
                model = model.to(device=device, dtype=dtype).eval()
                vae = vae.to(device=device, dtype=dtype).eval()

                img = image[..., :3].detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                img = img.permute(0, 3, 1, 2)  # (B, 3, H, W)
                if img.shape[-2:] != (target_size, target_size):
                    img = F.interpolate(img, size=(target_size, target_size), mode="bilinear", align_corners=False)
                img_norm = (img * 2.0 - 1.0).to(dtype=dtype)

                msk = mask.detach().to(device=device, dtype=torch.float32)
                if msk.ndim == 2:
                    msk = msk.unsqueeze(0)
                msk = msk.unsqueeze(1)  # (B, 1, H, W)
                if msk.shape[-2:] != (target_size, target_size):
                    msk = F.interpolate(msk, size=(target_size, target_size), mode="nearest")
                msk_bin = (msk >= 0.5).to(dtype=dtype)
                masked_img = img_norm * (1.0 - msk_bin)

                generator = torch.Generator(device=device if device.type != "mps" else "cpu").manual_seed(int(seed))
                scaling = float(getattr(vae.config, "scaling_factor", 0.13025))
                with torch.inference_mode():
                    latents = (vae.encode(img_norm).latent_dist.sample(generator=generator) * scaling).to(dtype=dtype)
                    masked_latents = (vae.encode(masked_img).latent_dist.sample(generator=generator) * scaling).to(dtype=dtype)
                    lat_mask = F.interpolate(msk_bin, size=(target_size // 8, target_size // 8), mode="nearest").to(dtype=dtype)

                    scheduler.set_timesteps(num_inference_steps=int(steps), device=device)
                    strength = 0.99
                    init_timestep = min(int(int(steps) * strength), int(steps))
                    t_start = max(int(steps) - init_timestep, 0)
                    timesteps = scheduler.timesteps[t_start * scheduler.order:]
                    noise = torch.randn(latents.shape, generator=generator, device=device, dtype=dtype)
                    noise = noise + 0.0357 * torch.randn(
                        (latents.shape[0], latents.shape[1], 1, 1), generator=generator, device=device, dtype=dtype
                    )
                    noisy_latents = scheduler.add_noise(latents, noise, timesteps[:1]).to(dtype=dtype)

                    half_id = model.num_embeddings // 2
                    cond_ids = torch.arange(half_id, dtype=torch.int64, device=device).unsqueeze(0).repeat(batch, 1)
                    uncond_ids = torch.arange(half_id, model.num_embeddings, dtype=torch.int64, device=device).unsqueeze(0).repeat(batch, 1)
                    input_ids = torch.cat([uncond_ids, cond_ids], dim=0)

                    cfg_val = float(cfg)
                    for t in timesteps:
                        comfy.model_management.throw_exception_if_processing_interrupted()
                        t_scalar = t.to(device=device)
                        t_in = t_scalar.unsqueeze(0)
                        scaled_lat = scheduler.scale_model_input(noisy_latents, t_scalar)
                        latent_in = torch.cat([
                            torch.cat([scaled_lat, scaled_lat], dim=0),
                            torch.cat([lat_mask, lat_mask], dim=0),
                            torch.cat([masked_latents, masked_latents], dim=0),
                        ], dim=1).to(dtype=dtype)
                        noise_pred = model(latent_in, timesteps=t_in, input_ids=input_ids).sample
                        uncond_pred, cond_pred = noise_pred.chunk(2, dim=0)
                        guided = uncond_pred + cfg_val * (cond_pred - uncond_pred)
                        noisy_latents = scheduler.step(guided, t_scalar, noisy_latents, return_dict=False)[0].to(dtype=dtype)

                    decoded = vae.decode((noisy_latents / scaling).to(dtype=dtype)).sample
                    decoded = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                    if (h_in, w_in) != (target_size, target_size):
                        decoded = F.interpolate(decoded, size=(h_in, w_in), mode="bilinear", align_corners=False)
                    out_np = (decoded.permute(0, 2, 3, 1).mul(255.0).round().to(torch.uint8)).cpu().numpy()

                for index in range(batch):
                    out_name = f"{filename}_{counter + index:05}_.png"
                    Image.fromarray(out_np[index], mode="RGB").save(
                        os.path.join(full_output_folder, out_name), format="PNG", compress_level=6
                    )
                    results.append({
                        "filename": out_name,
                        "subfolder": subfolder,
                        "type": "output",
                        "meta": {"engine": "moebius", "steps": int(steps), "cfg": float(cfg)},
                    })
            finally:
                if device.type != "cpu":
                    model.to("cpu")
                    vae.to("cpu")
                    comfy.model_management.soft_empty_cache()

        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {
    "H3InpaintMoebius": H3InpaintMoebius,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3InpaintMoebius": "Soundstage Inpaint Moebius (0.22B)",
}
