"""Managed `h3-serve` runners for Kandinsky3D Geometry and Six-View PBR Texture."""

from __future__ import annotations

import base64
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    restore_module_to_device,
)

from .mesh_io import (
    DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
    DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
    _RequestCancelledError,
    _export_mesh_glb_bytes,
    _gpu_free_gib,
    _image_to_png_b64,
    _import_kandinsky3d_error_message,
    _mesh_metadata,
    _offload_module_for_sleep,
    _pipeline_torch_modules,
    _pkg,
    _preserve_postprocess_faces,
    _resolve_geo_placement,
    _resolve_tex_offload,
    _trim_host_heap,
    _write_bytes_atomic,
    patch_flex_gemm_triton_kernels,
    patch_kandinsky3d_batched_kandi_attention,
    prepare_conditioning_rgba,
    resolve_seed,
    sanitize_rgba_for_3d_conditioning,
)
from .rasterizer import render_mesh_views, render_six_view_native
from .texture_bake import _check_texture_cancel, _extend_uv_edges, run_def_fast
from .uv_atlas import prepare_mesh_uv_fast


# ---------------------------------------------------------------------------
# Fast Cached-Layout & Batched-CFG Samplers for Geometry & Texture DiTs
# ---------------------------------------------------------------------------


def _dino_cond_signature(transformer: Any) -> tuple[int, bool, bool]:
    cfg = getattr(getattr(transformer, "config", None), "dit_config", None) or {}
    return (
        int(cfg.get("img_res", 1024)),
        bool(cfg.get("mask_image", True)),
        bool(cfg.get("luma", False)),
    )


def _flow_forward_cached(
    flow: Any,
    x: torch.Tensor,
    scaled_pos: torch.Tensor,
    t: torch.Tensor,
    clf_base: torch.Tensor,
    image_init: torch.Tensor,
    scaled_image_pos: torch.Tensor,
    layout: Any,
) -> torch.Tensor:
    """Run `MPFlowModel` reusing precomputed `BranchLayout`, `rope_tables`, positions, and `image_proj`."""
    from kandinsky3d.nn.layers.common import layer_norm
    from kandinsky3d.nn.layers.embeddings import get_time_encoding

    temb = get_time_encoding(t.reshape(-1) * 10000, flow.time_pos_features) * np.sqrt(2)
    clf = F.silu(flow.time_embed1(F.silu(flow.time_embed0(temb))) + clf_base)
    h = flow.patchify(x)
    image = image_init
    for block in flow.blocks:
        h, image = block(h, image, scaled_pos, scaled_image_pos, clf, layout)
    h = layer_norm(h) * (1 + flow.out_scale(clf)[:, None]) + flow.out_shift(clf)[:, None]
    return flow.unpatchify(h)


def _sample_geometry_flow_fast(
    pipe: Any,
    transformer: Any,
    scheduler_proto: Any,
    condition: Any,
    positions: torch.Tensor | None,
    *,
    num_inference_steps: int | None,
    guidance_scale: float | None,
    generator: torch.Generator | None,
    allow_batched_cfg: bool,
    on_step: Callable[[int, Any, torch.Tensor], None] | None,
) -> torch.Tensor:
    """Sample flow latents with cached `BranchLayout` / FP64 RoPE tables and optional `B=2` batched CFG."""
    from kandinsky3d.nn.dit.inference_stack import BranchLayout
    from kandinsky3d.schedulers import KandinskyFlowMatchEulerScheduler, copy_flow_scheduler

    defaults = transformer.sampling_defaults()
    steps = defaults["num_inference_steps"] if num_inference_steps is None else int(num_inference_steps)
    cfg = defaults["guidance_scale"] if guidance_scale is None else float(guidance_scale)
    cfg_range = tuple(defaults["guidance_interval"])
    scheduler = (
        KandinskyFlowMatchEulerScheduler(shift=defaults["shift"])
        if scheduler_proto is None
        else copy_flow_scheduler(scheduler_proto)
    )

    device = pipe._execution_device
    with pipe._stage(transformer):
        image_embeds = [f.to(device) for f in condition.features]
        image_positions = [p.to(device) for p in condition.positions]
        image_token = condition.token.to(device)

        emb = transformer.embed_image(image_embeds, image_token, batch_size=len(image_embeds))
        context = emb.context
        exec_dev = context[0].device
        context_uncond = emb.context_uncond
        clf_token = emb.pooled
        context_pos = [item.to(device=exec_dev, dtype=torch.float32) for item in image_positions]
        pos = transformer.latent_positions(
            len(context),
            positions.to(exec_dev) if positions is not None else None,
            device=exec_dev,
        )

        flow = transformer.flow
        can_cache_flow = (
            len(context) == 1
            and all(
                hasattr(flow, attr)
                for attr in (
                    "patchify",
                    "image_proj",
                    "rope_scale",
                    "image_rope_scale",
                    "blocks",
                    "time_pos_features",
                    "time_embed0",
                    "time_embed1",
                    "out_scale",
                    "out_shift",
                    "unpatchify",
                )
            )
        )

        xt = torch.randn(
            len(context),
            pos.shape[1],
            transformer.latent_dim,
            dtype=torch.float32,
            device=exec_dev,
            generator=generator,
        )
        scheduler.set_timesteps(steps, device=exec_dev)
        t_seq = scheduler.sigmas.to(exec_dev)

        # Precompute single-stream and batched-CFG layouts once for the entire denoising stage.
        cached_1: tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any] | None = None
        cached_uncond_1: tuple[torch.Tensor, torch.Tensor, Any] | None = None
        cached_cfg_2: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any] | None = None
        batched_cfg_enabled = bool(allow_batched_cfg and can_cache_flow and cfg > 0.0)

        if can_cache_flow:
            with transformer._autocast(exec_dev):
                dummy_h1 = torch.empty((1, pos.shape[1], 1), device=exec_dev, dtype=torch.float16)
                scaled_pos_1 = (pos * (flow.rope_scale / 2)).contiguous()
                img_init_1 = flow.image_proj(torch.cat(context))
                img_pos_1 = (torch.cat(context_pos) * (flow.image_rope_scale / 2)).contiguous()
                layout_1 = BranchLayout.build(dummy_h1, context)
                cached_1 = (scaled_pos_1, img_init_1, img_pos_1, layout_1)

                if cfg > 0.0:
                    uncond_pos_list = [cpos[:5] for cpos in context_pos]
                    img_init_u1 = flow.image_proj(torch.cat(context_uncond))
                    img_pos_u1 = (torch.cat(uncond_pos_list) * (flow.image_rope_scale / 2)).contiguous()
                    layout_u1 = BranchLayout.build(dummy_h1, context_uncond)
                    cached_uncond_1 = (img_init_u1, img_pos_u1, layout_u1)

                if batched_cfg_enabled:
                    cond_2 = [context[0], context_uncond[0]]
                    cond_pos_2 = [context_pos[0], context_pos[0][:5]]
                    dummy_h2 = torch.empty((2, pos.shape[1], 1), device=exec_dev, dtype=torch.float16)
                    scaled_pos_2 = scaled_pos_1.expand(2, -1, -1).contiguous()
                    clf_2 = clf_token.expand(2, -1).contiguous()
                    img_init_2 = flow.image_proj(torch.cat(cond_2))
                    img_pos_2 = (torch.cat(cond_pos_2) * (flow.image_rope_scale / 2)).contiguous()
                    layout_2 = BranchLayout.build(dummy_h2, cond_2)
                    cached_cfg_2 = (scaled_pos_2, clf_2, img_init_2, img_pos_2, layout_2)

        for index, timestep in enumerate(scheduler.timesteps):
            t = t_seq[index]
            do_cfg = (cfg > 0.0) and (cfg_range[0] <= float(t.item()) <= cfg_range[1])

            if do_cfg and batched_cfg_enabled and cached_cfg_2 is not None:
                try:
                    s_pos_2, clf_2, img_2, ipos_2, lay_2 = cached_cfg_2
                    xt_2 = torch.cat((xt, xt), dim=0)
                    t_2 = t.expand(2)
                    with transformer._autocast(exec_dev):
                        pred_2 = _flow_forward_cached(flow, xt_2, s_pos_2, t_2, clf_2, img_2, ipos_2, lay_2)
                    pred_c, neg_pred = pred_2[0:1], pred_2[1:2]
                    pred = pred_c.float() + cfg * (pred_c.float() - neg_pred.float())
                except torch.cuda.OutOfMemoryError:
                    batched_cfg_enabled = False
                    torch.cuda.empty_cache()
                    do_cfg = True
                    pred = None
                else:
                    pred = pred if isinstance(scheduler, KandinskyFlowMatchEulerScheduler) else pred.float()
                    xt = scheduler.step(pred, timestep, xt).prev_sample
                    if on_step is not None:
                        on_step(index, timestep, xt)
                    continue

            if can_cache_flow and cached_1 is not None:
                s_pos_1, img_1, ipos_1, lay_1 = cached_1
                t_1 = t.repeat_interleave(len(context))
                with transformer._autocast(exec_dev):
                    pred = _flow_forward_cached(flow, xt, s_pos_1, t_1, clf_token, img_1, ipos_1, lay_1)
                if do_cfg and cached_uncond_1 is not None:
                    img_u1, ipos_u1, lay_u1 = cached_uncond_1
                    with transformer._autocast(exec_dev):
                        neg_pred = _flow_forward_cached(flow, xt, s_pos_1, t_1, clf_token, img_u1, ipos_u1, lay_u1)
                    pred = pred.float() + cfg * (pred.float() - neg_pred.float())
            else:
                t_b = t.repeat_interleave(len(context))
                with transformer._autocast(exec_dev):
                    pred = flow(xt, pos, t_b, clf_token, context, context_pos)
                if do_cfg:
                    with transformer._autocast(exec_dev):
                        neg_pred = flow(
                            xt,
                            pos,
                            t_b,
                            clf_token,
                            context_uncond,
                            [cpos[:5] for cpos in context_pos],
                        )
                    pred = pred.float() + cfg * (pred.float() - neg_pred.float())

            if not isinstance(scheduler, KandinskyFlowMatchEulerScheduler):
                pred = pred.float()
            xt = scheduler.step(pred, timestep, xt).prev_sample
            if on_step is not None:
                on_step(index, timestep, xt)

        return transformer.denormalize_latents(xt)


def _is_native_geometry_pipeline(pipe: Any) -> bool:
    required = (
        "prepare_image",
        "encode_image",
        "decode_coarse",
        "prepare_detail_points",
        "decode_mesh",
        "_stage",
        "image_encoder",
        "coarse_transformer",
        "coarse_scheduler",
        "transformer",
        "scheduler",
    )
    if not all(hasattr(pipe, name) for name in required):
        return False
    exec_dev = getattr(pipe, "_execution_device", None)
    return isinstance(exec_dev, torch.device) and exec_dev.type == "cuda"


def _run_geometry_pipeline_fast(
    pipe: Any,
    image: Image.Image,
    *,
    seed: int,
    anchor_voxel_seed: int,
    remove_background: bool,
    coarse_steps: int | None,
    detail_steps: int | None,
    coarse_guidance_scale: float | None,
    guidance_scale: float | None,
    decode_budget_seconds: float | None,
    return_intermediates: bool,
    on_stage: Callable[[str, float], None],
    on_step: Callable[[str, int, Any, torch.Tensor], None],
) -> Any:
    """Accelerated execution of `Kandinsky3DGeometryPipeline` with deduplicated DINOv3 & cached/batched DiT."""
    from kandinsky3d.pipelines.kandinsky3d_geometry.pipeline_output import Kandinsky3DGeometryPipelineOutput

    try:
        device = pipe._execution_device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        coarse_generator = torch.Generator(device=device).manual_seed(generator.initial_seed())
        voxel_generator = torch.Generator(device=device).manual_seed(int(anchor_voxel_seed))

        if remove_background and image.mode != "RGBA":
            if getattr(pipe, "_background_remover", None) is None:
                from kandinsky3d.background_removal import RMBG_MODEL_ID, RMBG_REVISION, RMBGBackgroundRemover

                pipe._background_remover = RMBGBackgroundRemover.from_pretrained(
                    RMBG_MODEL_ID,
                    revision=RMBG_REVISION,
                    trust_remote_code=True,
                    device="cpu",
                    **getattr(pipe, "_rmbg_options", {}),
                )
            if getattr(pipe, "_stage_device", None) is None:
                pipe._background_remover.model.to(device)
            with pipe._stage(pipe._background_remover.model):
                image = pipe._background_remover(image)
            image = sanitize_rgba_for_3d_conditioning(image.convert("RGBA"))
            remove_background = False

        canvas = pipe.prepare_image(image, remove_background=remove_background)
        on_stage("encode_image", 0.04)
        with pipe._stage(pipe.image_encoder):
            detail_condition = pipe.encode_image(canvas, pipe.transformer)
            if _dino_cond_signature(pipe.coarse_transformer) == _dino_cond_signature(pipe.transformer):
                coarse_condition = detail_condition
            else:
                coarse_condition = pipe.encode_image(canvas.clone(), pipe.coarse_transformer)

        free_gib = _gpu_free_gib(device)
        coarse_latents = _sample_geometry_flow_fast(
            pipe,
            pipe.coarse_transformer,
            pipe.coarse_scheduler,
            coarse_condition,
            None,
            num_inference_steps=coarse_steps,
            guidance_scale=coarse_guidance_scale,
            generator=coarse_generator,
            allow_batched_cfg=(free_gib >= 3.0),
            on_step=lambda i, t, x: on_step("coarse", i, t, x),
        )

        on_stage("decode_coarse", 0.42)
        vertices, faces = pipe.decode_coarse(coarse_latents)
        anchors = pipe.prepare_detail_points(vertices, faces, generator=voxel_generator)
        del vertices, faces, coarse_condition

        free_gib_detail = _gpu_free_gib(device)
        latents = _sample_geometry_flow_fast(
            pipe,
            pipe.transformer,
            pipe.scheduler,
            detail_condition,
            anchors.key_pcd,
            num_inference_steps=detail_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            allow_batched_cfg=(free_gib_detail >= 16.0),
            on_step=lambda i, t, x: on_step("detail", i, t, x),
        )

        on_stage("decode_detail", 0.82)
        deadline = time.monotonic() + float(decode_budget_seconds) if decode_budget_seconds is not None else None
        mesh = pipe.decode_mesh(latents, anchors.key_pcd, deadline, False)
        return Kandinsky3DGeometryPipelineOutput(
            meshes=[mesh],
            runtime_info=pipe.runtime_info() if hasattr(pipe, "runtime_info") else {},
            coarse_meshes=[anchors.coarse_mesh] if return_intermediates else None,
            latents=latents if return_intermediates else None,
            coarse_latents=coarse_latents if return_intermediates else None,
            key_pcd=anchors.key_pcd if return_intermediates else None,
            source_shift=anchors.shift if return_intermediates else None,
            source_scale=anchors.scale if return_intermediates else None,
            source_margin=anchors.margin if return_intermediates else None,
            image=canvas if return_intermediates else None,
        )
    finally:
        if hasattr(pipe, "maybe_free_model_hooks"):
            pipe.maybe_free_model_hooks()


def _can_use_fast_texture_diffusion(pipe: Any) -> bool:
    required = (
        "transformer",
        "vae",
        "scheduler",
        "config",
        "vae_scale_factor",
        "_rgba",
        "_canvas",
        "_encode",
        "_normal_vae_range",
    )
    if not all(hasattr(pipe, name) for name in required):
        return False
    gen_fn = getattr(pipe, "generate_texture_maps", None)
    return callable(gen_fn) and str(getattr(gen_fn, "__module__", "")).startswith("kandinsky3d")


def _cogview_calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
    max_seq_len: int = 4096,
) -> float:
    m = (float(max_shift) - float(base_shift)) / float(max_seq_len - base_seq_len)
    b = float(base_shift) - m * float(base_seq_len)
    return float(image_seq_len) * m + b


def _diffuse_texture_maps_fast(
    pipe: Any,
    aligned_image: Image.Image,
    *,
    position_maps: list[np.ndarray],
    normal_maps: list[np.ndarray],
    generator: torch.Generator | None,
    num_inference_steps: int | None,
    guidance_scale: float | None,
    material_guidance_scale: float | None,
    cancel_event: threading.Event | None,
    on_step: Callable[[int, int], None] | None,
) -> Any:
    """Batched-CFG (`B=2`) + cached-RoPE six-view PBR diffusion with step-level progress & cancellation."""
    import inspect
    from types import SimpleNamespace

    try:
        from diffusers.pipelines.cogview4.pipeline_cogview4 import calculate_shift, retrieve_timesteps
    except ImportError:
        calculate_shift = None
        retrieve_timesteps = None

    try:
        from diffusers.utils.torch_utils import randn_tensor
    except ImportError:
        def randn_tensor(shape, generator=None, device=None, dtype=None):
            return torch.randn(shape, generator=generator, device=device, dtype=dtype)

    try:
        from kandinsky3d.pipelines.kandinsky3d_texture.output import Kandinsky3DTexturePipelineOutput
    except ImportError:
        Kandinsky3DTexturePipelineOutput = SimpleNamespace

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    source_rgb, source_alpha = pipe._rgba(aligned_image, device=device)

    # Preserve upstream RNG draw sequence for seeded determinism.
    source_mask = (source_alpha > (128.0 / 255.0)).to(source_rgb.dtype)
    source_tile = source_rgb * source_mask
    n_cells = int(pipe.config.n_rows) * int(pipe.config.n_cols)
    image_canvas = pipe._canvas([source_tile] * n_cells, device=device)
    image_canvas = image_canvas * pipe._canvas([source_mask] * n_cells, device=device)
    pipe._encode(image_canvas * 2 - 1)

    pos_canvas = pipe._canvas(position_maps, device=device)
    normal_canvas = pipe._canvas(normal_maps, device=device)
    cell_h = int(pipe.config.canvas_height) // 3
    cell_w = int(pipe.config.canvas_width) // 2
    source = F.interpolate((source_rgb * source_mask)[None], size=(cell_h, cell_w), mode="bilinear", align_corners=False) * 2 - 1
    alpha = F.interpolate(source_mask[None], size=(cell_h, cell_w), mode="bilinear", align_corners=False)
    source_latent = pipe._encode(source)
    mask_latent = pipe._encode(alpha.expand(-1, 3, -1, -1))
    zeros = torch.zeros_like(source_latent)
    img_cond = torch.cat([source_latent, zeros, zeros, mask_latent], dim=1).to(dtype=dtype)

    normal_signed = pipe._normal_vae_range(normal_canvas)
    control = torch.cat([pipe._encode(pos_canvas), pipe._encode(normal_signed)], dim=1).to(dtype=dtype)

    batch = int(image_canvas.shape[0])
    latent_h = int(pipe.config.canvas_height) // int(pipe.vae_scale_factor)
    latent_w = int(pipe.config.canvas_width) // int(pipe.vae_scale_factor)
    latent_channels = int(pipe.transformer.config.out_channels)
    latents = randn_tensor(
        (batch, latent_channels, latent_h, latent_w),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    if bool(getattr(pipe.config, "pbr_start", True)) and latent_channels >= 2:
        roughness_start = torch.where((normal_signed == -1).all(dim=1, keepdim=True), -1.0, 1.0)
        material_start = torch.cat(
            (-torch.ones_like(roughness_start), roughness_start, -torch.ones_like(roughness_start)),
            dim=1,
        )
        material_latent = pipe._encode(material_start).to(dtype=dtype)
        half_ch = latent_channels // 2
        if material_latent.shape[1] != half_ch:
            raise ValueError(f"PBR start VAE has {material_latent.shape[1]} channels; expected {half_ch}")
        latents[:, half_ch:] = material_latent

    del image_canvas, pos_canvas, normal_canvas, normal_signed

    steps = int(pipe.config.num_inference_steps if num_inference_steps is None else num_inference_steps)
    patch_size = int(pipe.transformer.config.patch_size)
    image_seq_len = latent_h * latent_w // (patch_size**2)
    if calculate_shift is not None:
        mu = calculate_shift(
            image_seq_len,
            pipe.scheduler.config.base_image_seq_len,
            pipe.scheduler.config.base_shift,
            pipe.scheduler.config.max_shift,
        )
    else:
        mu = _cogview_calculate_shift(
            image_seq_len,
            pipe.scheduler.config.base_image_seq_len,
            pipe.scheduler.config.base_shift,
            pipe.scheduler.config.max_shift,
        )
    timesteps_schedule = np.linspace(pipe.scheduler.config.num_train_timesteps, 1.0, steps).astype(np.int64).astype(np.float32)
    sigmas = timesteps_schedule / pipe.scheduler.config.num_train_timesteps
    if retrieve_timesteps is not None:
        timesteps, _ = retrieve_timesteps(
            pipe.scheduler,
            steps,
            device,
            timesteps=timesteps_schedule.tolist(),
            sigmas=sigmas.tolist(),
            mu=mu,
        )
    else:
        sched_params = set(inspect.signature(pipe.scheduler.set_timesteps).parameters)
        st_kwargs: dict[str, Any] = {"device": device}
        if "timesteps" in sched_params:
            st_kwargs["timesteps"] = timesteps_schedule.tolist()
        if "sigmas" in sched_params:
            st_kwargs["sigmas"] = sigmas.tolist()
        if "mu" in sched_params:
            st_kwargs["mu"] = mu
        pipe.scheduler.set_timesteps(**st_kwargs)
        timesteps = pipe.scheduler.timesteps

    scale = float(pipe.config.guidance_scale if guidance_scale is None else guidance_scale)
    mat_scale = float(pipe.config.material_guidance_scale if material_guidance_scale is None else material_guidance_scale)
    do_cfg = scale > 1.0 or mat_scale > 1.0
    batched_cfg = bool(do_cfg and batch == 1)

    orig_1 = torch.tensor([[pipe.config.canvas_height, pipe.config.canvas_width]], device=device, dtype=dtype).expand(batch, -1)
    crop_1 = torch.zeros((batch, 2), device=device, dtype=dtype)
    prompt_1 = torch.zeros((batch, 16, 4096), device=device)
    uncond_img_1 = torch.zeros_like(img_cond)

    if batched_cfg:
        img_cond_2 = torch.cat((img_cond, uncond_img_1), dim=0)
        control_2 = torch.cat((control, control), dim=0)
        orig_2 = orig_1.expand(2, -1).contiguous()
        crop_2 = crop_1.expand(2, -1).contiguous()
        prompt_2 = prompt_1.expand(2, -1, -1).contiguous()

    autocast_enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    cached_raw_rope: Any = None
    has_rope_fn = callable(getattr(pipe.transformer, "rope", None))

    for step_idx, t in enumerate(timesteps):
        _check_texture_cancel(cancel_event)
        autocast_ctx = torch.autocast("cuda", dtype=dtype, enabled=True) if autocast_enabled else nullcontext()

        with autocast_ctx:
            if cached_raw_rope is None and has_rope_fn:
                try:
                    dummy_in = torch.empty(
                        (1, latents.shape[1] + control.shape[1], latents.shape[2], latents.shape[3]),
                        device=device,
                        dtype=dtype,
                    )
                    rotary_input = torch.cat(
                        [torch.cat([img_cond, img_cond], dim=-1), dummy_in],
                        dim=-2,
                    )
                    cached_raw_rope = pipe.transformer.rope(rotary_input)
                except Exception:
                    cached_raw_rope = None

            if do_cfg and batched_cfg:
                try:
                    lat_2 = torch.cat((latents, latents), dim=0)
                    model_in_2 = torch.cat((lat_2, control_2), dim=1)
                    t_2 = t.expand(2)
                    pred_2 = pipe.transformer(
                        model_in_2,
                        prompt_2,
                        img_cond_2,
                        t_2,
                        orig_2,
                        orig_2,
                        crop_2,
                        return_dict=False,
                        image_rotary_emb=cached_raw_rope,
                    )[0]
                    cond, uncond = pred_2[0:1], pred_2[1:2]
                except torch.cuda.OutOfMemoryError:
                    batched_cfg = False
                    torch.cuda.empty_cache()
                    model_in_1 = torch.cat((latents, control), dim=1)
                    t_1 = t.expand(batch)
                    cond = pipe.transformer(
                        model_in_1,
                        prompt_1,
                        img_cond,
                        t_1,
                        orig_1,
                        orig_1,
                        crop_1,
                        return_dict=False,
                        image_rotary_emb=cached_raw_rope,
                    )[0]
                    uncond = pipe.transformer(
                        model_in_1,
                        prompt_1,
                        uncond_img_1,
                        t_1,
                        orig_1,
                        orig_1,
                        crop_1,
                        return_dict=False,
                        image_rotary_emb=cached_raw_rope,
                    )[0]
                prediction = uncond + scale * (cond - uncond)
                if latent_channels >= 2 and mat_scale != scale:
                    half = latent_channels // 2
                    prediction[:, half:] = uncond[:, half:] + mat_scale * (cond - uncond)[:, half:]
            else:
                model_in_1 = torch.cat((latents, control), dim=1)
                t_1 = t.expand(batch)
                cond = pipe.transformer(
                    model_in_1,
                    prompt_1,
                    img_cond,
                    t_1,
                    orig_1,
                    orig_1,
                    crop_1,
                    return_dict=False,
                    image_rotary_emb=cached_raw_rope,
                )[0]
                if do_cfg:
                    uncond = pipe.transformer(
                        model_in_1,
                        prompt_1,
                        uncond_img_1,
                        t_1,
                        orig_1,
                        orig_1,
                        crop_1,
                        return_dict=False,
                        image_rotary_emb=cached_raw_rope,
                    )[0]
                    prediction = uncond + scale * (cond - uncond)
                    if latent_channels >= 2 and mat_scale != scale:
                        half = latent_channels // 2
                        prediction[:, half:] = uncond[:, half:] + mat_scale * (cond - uncond)[:, half:]
                else:
                    prediction = cond

        latents = pipe.scheduler.step(prediction, t, latents, generator=generator).prev_sample
        if on_step is not None:
            on_step(step_idx + 1, steps)

    _check_texture_cancel(cancel_event)
    if not torch.isfinite(latents).all():
        raise FloatingPointError(
            f"Texture DiT produced non-finite latents in {dtype}; load this checkpoint with torch.bfloat16."
        )

    chunks = latents.chunk(2, dim=1)
    vae_ac = device.type == "cuda" and pipe.vae.dtype in (torch.float16, torch.bfloat16)
    with torch.autocast("cuda", dtype=pipe.vae.dtype, enabled=True) if vae_ac else nullcontext():
        decoded = [
            (pipe.vae.decode(chunk / pipe.vae.config.scaling_factor).sample.float().clamp(-1, 1) + 1.0) * 0.5
            for chunk in chunks
        ]
    if any(not torch.isfinite(sample).all() for sample in decoded):
        raise FloatingPointError("CogView VAE decode produced non-finite texture values")
    if hasattr(pipe, "maybe_free_model_hooks"):
        pipe.maybe_free_model_hooks()
    return Kandinsky3DTexturePipelineOutput(albedo=decoded[0], material=decoded[1], latents=latents)


# ---------------------------------------------------------------------------
# Shared Kandinsky3D Runner Base (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


@contextmanager
def _cancel_between_forwards(pipe: Any, event: threading.Event | None):
    handles = []
    try:
        if event is not None:
            for module in _pipeline_torch_modules(pipe, ("transformer", "vae")):
                handles.append(module.register_forward_pre_hook(lambda *_: _check_texture_cancel(event)))
        yield
    finally:
        for handle in handles:
            handle.remove()


class _Kandinsky3DRunnerBase:
    """Shared lock, sleep/stop state, streaming thread harness, and GLB export for Kandinsky3D runners."""

    model_id: str = ""

    def __init__(
        self,
        pipe: Any,
        *,
        model_id: str,
        device: torch.device | str = "cuda:0",
        rmbg_path: str | Path | None = None,
    ) -> None:
        self.pipe = pipe
        self.model_id = model_id
        self.device = torch.device(device)
        self.rmbg_path = Path(rmbg_path).expanduser().resolve() if rmbg_path else None
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def stop(self) -> None:
        with self._lock:
            pipe = self.pipe
            self.pipe = None
            if pipe is not None:
                if hasattr(pipe, "remove_all_hooks"):
                    try:
                        pipe.remove_all_hooks()
                    except Exception:
                        pass
                for name in getattr(self, "_SUBMODULE_NAMES", ()):
                    try:
                        setattr(pipe, name, None)
                    except Exception:
                        pass
                del pipe
            if hasattr(self, "_rmbg_remover"):
                self._rmbg_remover = None
            with self._state_lock:
                self._sleeping = True
            _trim_host_heap()
            cuda_sync_and_empty_cache(self.device)
            _trim_host_heap()

    def _run_stream(
        self,
        thread_name: str,
        worker_fn: Callable[[queue.Queue[dict[str, Any] | BaseException | None]], None],
        cancel_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        with self._state_lock:
            self._active_requests += 1

        event_q: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue()

        def _entry() -> None:
            try:
                with torch.inference_mode():
                    worker_fn(event_q)
            except BaseException as exc:
                event_q.put(exc)
            finally:
                with self._state_lock:
                    self._active_requests -= 1
                event_q.put(None)

        thread = threading.Thread(target=_entry, daemon=True, name=thread_name)
        try:
            thread.start()
        except BaseException:
            with self._state_lock:
                self._active_requests -= 1
            raise
        try:
            while True:
                item = event_q.get()
                if item is None:
                    break
                if isinstance(item, _RequestCancelledError):
                    return
                if isinstance(item, BaseException):
                    raise item
                try:
                    yield item
                except GeneratorExit:
                    if item.get("type") != "done":
                        cancel_event.set()
                    raise
        finally:
            thread.join(timeout=5.0)

    @staticmethod
    def _collect_http(stream: Iterator[dict[str, Any]], label: str) -> dict[str, Any]:
        final: dict[str, Any] | None = None
        for ev in stream:
            if ev.get("type") == "done":
                final = ev
        if final is None:
            raise RuntimeError(f"Kandinsky3D {label} request did not produce a completed mesh")
        return final

    def _finalize_glb_payload(
        self,
        mesh: Any,
        *,
        elapsed_s: float,
        output_path: Path | None,
        render_preview: bool,
        preview_resolution: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        glb_bytes = _export_mesh_glb_bytes(mesh)
        if output_path is not None:
            _write_bytes_atomic(output_path, glb_bytes)
        payload: dict[str, Any] = {
            "type": "done",
            "model": self.model_id,
            "bytes": len(glb_bytes),
            "elapsed_s": round(elapsed_s, 2),
            **_mesh_metadata(mesh),
            **(extra or {}),
        }
        if output_path is not None:
            payload["output_path"] = str(output_path)
        else:
            payload["glb_base64"] = base64.b64encode(glb_bytes).decode("ascii")
        if render_preview:
            rendered = render_mesh_views(
                mesh,
                angles=(("hero", 300.0, 12.0),),
                resolution=int(preview_resolution),
                include_contact_sheet=False,
            )
            if rendered["views"]:
                payload["preview_png_base64"] = rendered["views"][0]["png_base64"]
        return payload


# ---------------------------------------------------------------------------
# Kandinsky3D Geometry Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class Kandinsky3DGeometryRunner(_Kandinsky3DRunnerBase):
    """Unified `h3-serve` runner for `ai-forever/Kandinsky3D-geo` (Image -> 3D Triangle Mesh GLB)."""

    model_id: str = DEFAULT_KANDINSKY3D_GEO_MODEL_ID
    _SUBMODULE_NAMES: tuple[str, ...] = (
        "image_encoder",
        "coarse_transformer",
        "coarse_vae",
        "transformer",
        "vae",
    )

    def __init__(
        self,
        pipe: Any,
        *,
        model_id: str = DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
        device: torch.device | str = "cuda:0",
        placement: str = "staged",
        rmbg_path: str | Path | None = None,
    ) -> None:
        super().__init__(pipe, model_id=model_id, device=device, rmbg_path=rmbg_path)
        self.placement = _resolve_geo_placement(placement, self.device)
        self._generated_meshes = 0

    def footprint_mib(self) -> float:
        return (32.0 if self.placement == "resident" else 18.0) * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "placement": self.placement,
                "active_requests": int(self._active_requests),
                "generated_meshes": int(self._generated_meshes),
            }

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        dino_path: str | Path | None = None,
        rmbg_path: str | Path | None = None,
        placement: str = "staged",
        dtype: str = "float16",
        dit_flash_backend: str | None = None,
        vae_flash_backend: str | None = None,
        model_id: str = DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "Kandinsky3DGeometryRunner":
        patch_flex_gemm_triton_kernels()
        if dit_flash_backend:
            os.environ["KANDINSKY3D_DIT_FLASH_BACKEND"] = str(dit_flash_backend).strip().lower()
        if vae_flash_backend:
            os.environ["KANDINSKY3D_VAE_FLASH_BACKEND"] = str(vae_flash_backend).strip().lower()

        try:
            from kandinsky3d import Kandinsky3DGeometryPipeline
        except Exception as exc:
            raise RuntimeError(_import_kandinsky3d_error_message(exc)) from exc

        patch_kandinsky3d_batched_kandi_attention()
        dev = torch.device(device)
        torch_dtype = torch.bfloat16 if str(dtype or "float16").strip().lower() == "bfloat16" else torch.float16
        eff_placement = _resolve_geo_placement(placement, dev)

        src = Path(model_path).expanduser().resolve()
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
            "pinned_cpu_offload": False,
        }
        if dino_path:
            load_kwargs["dino_model_id"] = str(Path(dino_path).expanduser().resolve())
            load_kwargs["dino_revision"] = None
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            load_kwargs["token"] = token

        stamp(f"Loading Kandinsky3D Geometry ({eff_placement}, {torch_dtype}) from {src.name}")
        pipe = Kandinsky3DGeometryPipeline.from_pretrained(str(src), **load_kwargs)
        if dev.type == "cuda":
            gpu_id = dev.index if dev.index is not None else 0
            if eff_placement == "resident":
                pipe.to(dev)
                _trim_host_heap()
            elif hasattr(pipe, "enable_stage_cpu_offload"):
                # Pageable staged offload avoids locking 18 GiB in PyTorch's persistent CachingHostAllocator.
                pipe.enable_stage_cpu_offload(gpu_id=gpu_id, pin_memory=False)
            else:
                pipe.enable_pinned_cpu_offload(gpu_id=gpu_id)
        return cls(
            pipe,
            model_id=model_id,
            device=dev,
            placement=eff_placement,
            rmbg_path=rmbg_path,
        )

    def _ensure_local_rmbg(self) -> None:
        if self.rmbg_path is None or getattr(self.pipe, "_background_remover", None) is not None:
            return
        from kandinsky3d.background_removal import RMBGBackgroundRemover

        self.pipe._background_remover = RMBGBackgroundRemover.from_pretrained(
            str(self.rmbg_path),
            device="cpu",
            trust_remote_code=True,
            local_files_only=True,
        )

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep Kandinsky3DGeometryRunner while requests are active")
            for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                _offload_module_for_sleep(mod, self.device)
            if hasattr(self.pipe, "_stage_device"):
                self.pipe._stage_device = None
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            if self.placement == "resident":
                for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                    restore_module_to_device(mod, self.device)
                cuda_sync(self.device)
                _trim_host_heap()
            elif self.device.type == "cuda" and hasattr(self.pipe, "_stage_device"):
                self.pipe._stage_device = self.device
            with self._state_lock:
                self._sleeping = False

    def generate_mesh_stream(
        self,
        *,
        image_source: Path | bytes,
        mask_source: Path | bytes | None = None,
        invert_mask: bool = False,
        remove_background: bool = False,
        seed: int | None = 42,
        anchor_voxel_seed: int | None = 42,
        coarse_steps: int | None = None,
        detail_steps: int | None = None,
        guidance_scale: float | None = None,
        coarse_guidance_scale: float | None = None,
        max_faces: int | None = None,
        decode_budget_seconds: float | None = None,
        output_path: Path | None = None,
        render_preview: bool = False,
        preview_resolution: int = 512,
        return_coarse_mesh: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run two-stage Kandinsky3D geometry generation while yielding structured SSE progress events."""
        cancel_event = cancel_event or threading.Event()
        actual_seed = resolve_seed(seed)
        actual_voxel_seed = resolve_seed(anchor_voxel_seed)

        def _worker(event_q: queue.Queue[dict[str, Any] | BaseException | None]) -> None:
            t0 = time.monotonic()
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("Kandinsky3DGeometryRunner is sleeping; wake_up() before inference")
                if cancel_event is not None and cancel_event.is_set():
                    raise _RequestCancelledError("Cancelled before starting geometry generation")

                event_q.put({"type": "progress", "stage": "prepare", "progress": 0.02, "elapsed_s": 0.0})
                pil_img, has_alpha = prepare_conditioning_rgba(
                    image_source,
                    mask_source=mask_source,
                    invert_mask=invert_mask,
                )
                effective_rmbg = bool(remove_background) and not has_alpha
                if not has_alpha and not effective_rmbg:
                    raise ValueError(
                        "Kandinsky3D geometry requires an RGBA image with foreground alpha, a `mask` / "
                        "`mask_path`, or `remove_background: true`."
                    )
                if has_alpha:
                    pil_img = sanitize_rgba_for_3d_conditioning(pil_img)
                if effective_rmbg:
                    self._ensure_local_rmbg()

                coarse_total = int(coarse_steps or 50)
                detail_total = int(detail_steps or 30)

                def _emit_stage(stage_name: str, frac: float) -> None:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _RequestCancelledError("Geometry generation cancelled")
                    event_q.put(
                        {
                            "type": "progress",
                            "stage": stage_name,
                            "progress": round(frac, 4),
                            "elapsed_s": round(time.monotonic() - t0, 2),
                        }
                    )

                def _emit_step(stage: str, index: int) -> None:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _RequestCancelledError("Geometry generation cancelled")
                    step_num = int(index) + 1
                    total = coarse_total if stage == "coarse" else detail_total
                    base = 0.06 if stage == "coarse" else 0.46
                    frac = base + 0.34 * min(1.0, step_num / max(1, total))
                    event_q.put(
                        {
                            "type": "progress",
                            "stage": stage,
                            "step": step_num,
                            "total_steps": total,
                            "progress": round(frac, 4),
                            "elapsed_s": round(time.monotonic() - t0, 2),
                        }
                    )

                with _preserve_postprocess_faces(self.pipe, max_faces):
                    if _is_native_geometry_pipeline(self.pipe):
                        out = _run_geometry_pipeline_fast(
                            self.pipe,
                            pil_img,
                            seed=actual_seed,
                            anchor_voxel_seed=actual_voxel_seed,
                            remove_background=effective_rmbg,
                            coarse_steps=coarse_steps,
                            detail_steps=detail_steps,
                            coarse_guidance_scale=coarse_guidance_scale,
                            guidance_scale=guidance_scale,
                            decode_budget_seconds=decode_budget_seconds,
                            return_intermediates=bool(return_coarse_mesh),
                            on_stage=_emit_stage,
                            on_step=lambda stage, idx, _t, _x: _emit_step(stage, idx),
                        )
                    else:
                        def _on_step(_pipe: Any, index: int, _timestep: Any, info: dict[str, Any]) -> None:
                            _emit_step(str((info or {}).get("stage") or "coarse"), index)

                        call_kwargs: dict[str, Any] = {
                            "seed": actual_seed,
                            "anchor_voxel_seed": actual_voxel_seed,
                            "remove_background": effective_rmbg,
                            "callback_on_step_end": _on_step,
                            "return_intermediates": bool(return_coarse_mesh),
                        }
                        for key, val, cast in (
                            ("coarse_num_inference_steps", coarse_steps, int),
                            ("num_inference_steps", detail_steps, int),
                            ("guidance_scale", guidance_scale, float),
                            ("coarse_guidance_scale", coarse_guidance_scale, float),
                            ("decode_budget_seconds", decode_budget_seconds, float),
                        ):
                            if val is not None:
                                call_kwargs[key] = cast(val)
                        out = self.pipe(pil_img, **call_kwargs)

                if cancel_event is not None and cancel_event.is_set():
                    raise _RequestCancelledError("Geometry generation cancelled")

                mesh = out.meshes[0]
                if max_faces is not None and len(getattr(mesh, "faces", ())) > int(int(max_faces) * 1.05):
                    _emit_stage(f"decimate ({len(mesh.faces):,} -> {int(max_faces):,} faces)", 0.88)
                    mesh = _pkg()._decimate_mesh_to_target(mesh, int(max_faces))
                _emit_stage("export", 0.92)
                extra: dict[str, Any] = {"seed": actual_seed}
                if return_coarse_mesh and getattr(out, "coarse_meshes", None):
                    extra["coarse_glb_base64"] = base64.b64encode(_export_mesh_glb_bytes(out.coarse_meshes[0])).decode(
                        "ascii"
                    )
                done_payload = self._finalize_glb_payload(
                    mesh,
                    elapsed_s=time.monotonic() - t0,
                    output_path=output_path,
                    render_preview=render_preview,
                    preview_resolution=preview_resolution,
                    extra=extra,
                )
                with self._state_lock:
                    self._generated_meshes += 1
                cuda_sync_and_empty_cache(self.device)
                event_q.put(done_payload)

        return self._run_stream("h3-kandinsky3d-geo", _worker, cancel_event)

    def generate_mesh_http(self, **kwargs: Any) -> dict[str, Any]:
        return self._collect_http(self.generate_mesh_stream(**kwargs), "geometry")


# ---------------------------------------------------------------------------
# Kandinsky3D Texture Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class Kandinsky3DTextureRunner(_Kandinsky3DRunnerBase):
    """Unified `h3-serve` runner for `ai-forever/Kandinsky3D-tex` (Image + Mesh -> PBR Textured GLB)."""

    model_id: str = DEFAULT_KANDINSKY3D_TEX_MODEL_ID
    _SUBMODULE_NAMES: tuple[str, ...] = ("transformer", "vae")

    def __init__(
        self,
        pipe: Any,
        *,
        model_id: str = DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
        device: torch.device | str = "cuda:0",
        offload: str = "model",
        blender_path: str | Path | None = None,
        renderer: str = "auto",
        rmbg_path: str | Path | None = None,
    ) -> None:
        super().__init__(pipe, model_id=model_id, device=device, rmbg_path=rmbg_path)
        self.offload = _resolve_tex_offload(offload, self.device)
        self.blender_path = str(Path(blender_path).expanduser().resolve()) if blender_path else None
        eff_renderer = str(renderer or "auto").strip().lower()
        self.renderer = eff_renderer if eff_renderer in {"auto", "blender", "native", "official", "fast"} else "auto"
        self._rmbg_remover: Any = None
        self._textured_meshes = 0

    def footprint_mib(self) -> float:
        return (12.0 if self.offload == "sequential" else 24.0) * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "offload": self.offload,
                "renderer": self.renderer,
                "active_requests": int(self._active_requests),
                "textured_meshes": int(self._textured_meshes),
            }

    def _apply_placement(self) -> None:
        if self.device.type != "cuda":
            return
        gpu_id = self.device.index if self.device.index is not None else 0
        if self.offload == "model" and hasattr(self.pipe, "enable_model_cpu_offload"):
            self.pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        elif self.offload == "sequential" and hasattr(self.pipe, "enable_sequential_cpu_offload"):
            self.pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
        elif hasattr(self.pipe, "to"):
            self.pipe.to(self.device)

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        offload: str = "model",
        blender_path: str | Path | None = None,
        renderer: str = "auto",
        rmbg_path: str | Path | None = None,
        uv_resolution: int | None = None,
        render_resolution: int | None = None,
        model_id: str = DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "Kandinsky3DTextureRunner":
        try:
            from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline
        except Exception as exc:
            raise RuntimeError(_import_kandinsky3d_error_message(exc)) from exc

        dev = torch.device(device)
        src = Path(model_path).expanduser().resolve()
        torch_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        eff_offload = _resolve_tex_offload(offload, dev)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
        }
        if uv_resolution is not None:
            load_kwargs["uv_resolution"] = int(uv_resolution)
        if render_resolution is not None:
            load_kwargs["render_resolution"] = int(render_resolution)
        if blender_path:
            load_kwargs["blender_path"] = str(Path(blender_path).expanduser().resolve())

        stamp(f"Loading Kandinsky3D Texture ({eff_offload}, {torch_dtype}) from {src.name}")
        pipe = Kandinsky3DTexturePipeline.from_pretrained(str(src), **load_kwargs)
        runner = cls(
            pipe,
            model_id=model_id,
            device=dev,
            offload=eff_offload,
            blender_path=blender_path,
            renderer=renderer,
            rmbg_path=rmbg_path,
        )
        runner._apply_placement()
        if dev.type == "cuda" and eff_offload == "none":
            _trim_host_heap()
        return runner

    def _resolve_blender_executable(self, requested_renderer: str) -> str | None:
        if requested_renderer not in {"blender", "official"}:
            return None
        from kandinsky3d.rendering.blender import resolve_blender

        return resolve_blender(self.blender_path)

    def _get_rmbg_remover(self) -> Any:
        if self._rmbg_remover is not None:
            return self._rmbg_remover
        from kandinsky3d.background_removal import RMBG_MODEL_ID, RMBG_REVISION, RMBGBackgroundRemover

        if self.rmbg_path is not None and self.rmbg_path.is_dir():
            self._rmbg_remover = RMBGBackgroundRemover.from_pretrained(
                str(self.rmbg_path),
                device=str(self.device),
                trust_remote_code=True,
                local_files_only=True,
            )
        else:
            self._rmbg_remover = RMBGBackgroundRemover.from_pretrained(
                RMBG_MODEL_ID,
                revision=RMBG_REVISION,
                device=str(self.device),
                trust_remote_code=True,
                local_files_only=True,
            )
        return self._rmbg_remover

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep Kandinsky3DTextureRunner while requests are active")
            if hasattr(self.pipe, "remove_all_hooks"):
                try:
                    self.pipe.remove_all_hooks()
                except Exception:
                    pass
            for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                _offload_module_for_sleep(mod, self.device)
            if self._rmbg_remover is not None and isinstance(getattr(self._rmbg_remover, "model", None), torch.nn.Module):
                _offload_module_for_sleep(self._rmbg_remover.model, self.device)
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            if self.offload == "none":
                for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                    restore_module_to_device(mod, self.device)
                cuda_sync(self.device)
                _trim_host_heap()
            else:
                self._apply_placement()
            with self._state_lock:
                self._sleeping = False

    @contextmanager
    def _stage_heartbeat(
        self,
        stage_label: str,
        start_frac: float,
        end_frac: float,
        expected_seconds: float,
        emit: Callable[[str, float], None],
        cancel_event: threading.Event | None,
    ) -> Iterator[None]:
        stop_ev = threading.Event()
        started = time.monotonic()

        def _beat() -> None:
            while not stop_ev.wait(2.5):
                if cancel_event is not None and cancel_event.is_set():
                    return
                el = time.monotonic() - started
                frac = start_frac + (end_frac - start_frac) * min(0.95, el / max(expected_seconds, 1.0))
                try:
                    emit(f"{stage_label} ({int(el)}s)", frac)
                except Exception:
                    return

        thread = threading.Thread(target=_beat, daemon=True, name=f"h3-k3d-hb-{stage_label}")
        thread.start()
        try:
            yield
        finally:
            stop_ev.set()
            thread.join(timeout=1.0)

    @torch.inference_mode()
    def _run_native_texture_pipeline(
        self,
        source_rgba: Image.Image,
        mesh: Any,
        *,
        generator: torch.Generator | None,
        num_inference_steps: int | None,
        guidance_scale: float | None,
        material_guidance_scale: float | None,
        max_uv_faces: int | None,
        blender_exe: str | None,
        skip_xatlas: bool,
        render_timeout_seconds: float,
        xatlas_timeout_seconds: float,
        cancel_event: threading.Event | None,
        emit: Callable[[str, float], None],
        emit_step: Callable[[str, int, int, float], None],
    ) -> tuple[Any, str]:
        import trimesh
        from kandinsky3d.pipelines.kandinsky3d_texture.output import Kandinsky3DTexturePipelineOutput

        pipe = self.pipe
        uv_res = int(getattr(pipe.config, "uv_resolution", 2048))
        render_res = int(getattr(pipe.config, "render_resolution", 512))
        canvas_h = int(getattr(pipe.config, "canvas_height", 1536))

        with tempfile.TemporaryDirectory(prefix="h3-kandinsky3d-tex-") as tmp_dir:
            prepared_mesh, uv_method = prepare_mesh_uv_fast(
                mesh,
                uv_resolution=uv_res,
                max_uv_faces=max_uv_faces,
                work_dir=tmp_dir,
                skip_xatlas=skip_xatlas,
                xatlas_timeout_seconds=xatlas_timeout_seconds,
                cancel_event=cancel_event,
                emit=emit,
            )
            emit("render_six_view", 0.25)
            if blender_exe is not None:
                from kandinsky3d.rendering.blender import render_six_view as render_six_view_blender

                rendered, normal_maps, position_maps = render_six_view_blender(
                    prepared_mesh,
                    tmp_dir,
                    blender_path=blender_exe,
                    resolution=render_res,
                    timeout_seconds=float(render_timeout_seconds),
                )
            else:
                rendered, normal_maps, position_maps = render_six_view_native(
                    prepared_mesh,
                    resolution=render_res,
                )
            aligned_image = source_rgba
            if bool(getattr(pipe.config, "align_image_to_mesh", True)):
                aligned_image = pipe._align_image_to_depth(
                    source_rgba,
                    [item["depth"] for item in rendered],
                    size=canvas_h // 3,
                )
            emit("diffuse_textures", 0.36)
            if _can_use_fast_texture_diffusion(pipe):
                diffusion = _diffuse_texture_maps_fast(
                    pipe,
                    aligned_image,
                    position_maps=position_maps,
                    normal_maps=normal_maps,
                    generator=generator,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    material_guidance_scale=material_guidance_scale,
                    cancel_event=cancel_event,
                    on_step=lambda step, total: emit_step(
                        "diffuse_textures",
                        step,
                        total,
                        0.36 + 0.42 * min(1.0, step / max(1, total)),
                    ),
                )
            else:
                with self._stage_heartbeat("diffuse_textures", 0.36, 0.78, 20.0, emit, cancel_event):
                    diffusion = pipe.generate_texture_maps(
                        aligned_image,
                        position_maps=position_maps,
                        normal_maps=normal_maps,
                        generator=generator,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        material_guidance_scale=material_guidance_scale,
                        output_type="pt",
                        return_dict=True,
                    )

            emit("project_bake", 0.80)
            albedo_views = pipe._split_contact_sheet(diffusion.albedo[0])
            material_views = pipe._split_contact_sheet(diffusion.material[0])
            views = [
                np.concatenate((albedo, material[..., 1:2], material[..., :1]), axis=-1)
                for albedo, material in zip(albedo_views, material_views)
            ]
            exec_dev = getattr(pipe, "_execution_device", self.device)
            baked, _observed, diagnostics = run_def_fast(
                prepared_mesh,
                views,
                rendered,
                uv_res,
                exec_dev,
                [1.0] * 6,
                cancel_event=cancel_event,
            )
            coverage = diagnostics["surface"]["valid"]
            del diagnostics
            _extend_uv_edges(baked, coverage)

        albedo_image = Image.fromarray(baked[..., :3], mode="RGB")
        metallic_roughness = np.zeros((*baked.shape[:2], 3), dtype=np.uint8)
        metallic_roughness[..., 1] = baked[..., 3]  # glTF G = roughness
        metallic_roughness[..., 2] = baked[..., 4]  # glTF B = metallic
        mr_image = Image.fromarray(metallic_roughness, mode="RGB")
        material = trimesh.visual.texture.PBRMaterial(
            baseColorTexture=albedo_image,
            metallicRoughnessTexture=mr_image,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        )
        prepared_mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.asarray(prepared_mesh.visual.uv),
            image=albedo_image,
            material=material,
        )
        return (
            Kandinsky3DTexturePipelineOutput(
                albedo=diffusion.albedo,
                material=diffusion.material,
                latents=diffusion.latents,
                mesh=prepared_mesh,
                albedo_texture=albedo_image,
                metallic_roughness_texture=mr_image,
            ),
            uv_method,
        )

    def texture_mesh_stream(
        self,
        *,
        image_source: Path | bytes,
        mesh_source: Path | bytes,
        mesh_file_type: str = "glb",
        mask_source: Path | bytes | None = None,
        invert_mask: bool = False,
        remove_background: bool = False,
        seed: int | None = 42,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        material_guidance_scale: float | None = None,
        max_uv_faces: int | None = 50_000,
        renderer: str | None = None,
        render_timeout_seconds: float = 600.0,
        xatlas_timeout_seconds: float | None = None,
        output_path: Path | None = None,
        return_textures: bool = False,
        render_preview: bool = False,
        preview_resolution: int = 512,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Generate six-view PBR albedo + metallic-roughness maps and bake them onto a mesh."""
        cancel_event = cancel_event or threading.Event()
        actual_seed = resolve_seed(seed)

        def _worker(event_q: queue.Queue[dict[str, Any] | BaseException | None]) -> None:
            t0 = time.monotonic()

            def _emit(stage: str, frac: float) -> None:
                _check_texture_cancel(cancel_event)
                event_q.put(
                    {
                        "type": "progress",
                        "stage": stage,
                        "progress": round(frac, 4),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                )

            def _emit_step(stage: str, step: int, total: int, frac: float) -> None:
                _check_texture_cancel(cancel_event)
                event_q.put(
                    {
                        "type": "progress",
                        "stage": stage,
                        "step": int(step),
                        "total_steps": int(total),
                        "progress": round(frac, 4),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                )

            with self._lock, _cancel_between_forwards(self.pipe, cancel_event):
                if self._sleeping:
                    raise RuntimeError("Kandinsky3DTextureRunner is sleeping; wake_up() before inference")
                _emit("prepare", 0.04)
                pil_img, has_alpha = prepare_conditioning_rgba(
                    image_source,
                    mask_source=mask_source,
                    invert_mask=invert_mask,
                )
                effective_rmbg = bool(remove_background) and not has_alpha
                if not has_alpha and not effective_rmbg:
                    raise ValueError(
                        "Kandinsky3D texturing requires an RGBA image with foreground alpha, a `mask` / "
                        "`mask_path`, or `remove_background: true`."
                    )
                if effective_rmbg:
                    bg_remover = self._get_rmbg_remover()
                    pil_img = bg_remover(pil_img.convert("RGB")).convert("RGBA")
                    if isinstance(getattr(bg_remover, "model", None), torch.nn.Module):
                        _offload_module_for_sleep(bg_remover.model, self.device)
                        cuda_sync_and_empty_cache(self.device)
                pil_img = sanitize_rgba_for_3d_conditioning(pil_img)

                mesh = _pkg()._load_trimesh_from_source(mesh_source, file_type=mesh_file_type)
                eff_renderer = str(renderer or self.renderer or "auto").strip().lower()
                if eff_renderer not in {"auto", "blender", "native", "official", "fast"}:
                    raise ValueError(f"Unsupported Kandinsky3D texture renderer: {eff_renderer!r}")

                gen_dev = self.device if self.device.type == "cuda" else torch.device("cpu")
                gen = torch.Generator(device=gen_dev).manual_seed(actual_seed)

                blender_exe = self._resolve_blender_executable(eff_renderer)
                official = eff_renderer == "official"
                used_renderer = "native" if eff_renderer == "auto" else eff_renderer
                uv_method = "upstream_xatlas" if official else "pipeline"
                if xatlas_timeout_seconds is None:
                    uv_timeout = 300.0 if official else 60.0
                else:
                    uv_timeout = float(xatlas_timeout_seconds)

                if official or not hasattr(self.pipe, "generate_texture_maps"):
                    _emit("texture_pipeline", 0.20)
                    call_kwargs: dict[str, Any] = {
                        "generator": gen,
                        "remove_background": False,
                        "render_timeout_seconds": float(render_timeout_seconds),
                        "xatlas_timeout_seconds": uv_timeout,
                    }
                    if blender_exe is not None:
                        call_kwargs["blender_path"] = blender_exe
                    for key, val, cast in (
                        ("num_inference_steps", num_inference_steps, int),
                        ("guidance_scale", guidance_scale, float),
                        ("material_guidance_scale", material_guidance_scale, float),
                    ):
                        if val is not None:
                            call_kwargs[key] = cast(val)
                    with self._stage_heartbeat("texture_pipeline", 0.20, 0.93, 120.0, _emit, cancel_event):
                        textured = self.pipe(pil_img, mesh, **call_kwargs)
                else:
                    textured, uv_method = self._run_native_texture_pipeline(
                        pil_img,
                        mesh,
                        generator=gen,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        material_guidance_scale=material_guidance_scale,
                        max_uv_faces=max_uv_faces,
                        blender_exe=blender_exe,
                        skip_xatlas=(eff_renderer == "fast"),
                        render_timeout_seconds=float(render_timeout_seconds),
                        xatlas_timeout_seconds=uv_timeout,
                        cancel_event=cancel_event,
                        emit=_emit,
                        emit_step=_emit_step,
                    )

                _emit("export", 0.94)
                extra: dict[str, Any] = {
                    "seed": actual_seed,
                    "renderer": used_renderer,
                    "uv_method": uv_method,
                }
                if return_textures:
                    albedo_im = getattr(textured, "albedo_texture", None)
                    mr_im = getattr(textured, "metallic_roughness_texture", None)
                    if isinstance(albedo_im, Image.Image):
                        extra["albedo_png_base64"] = _image_to_png_b64(albedo_im)
                    if isinstance(mr_im, Image.Image):
                        extra["metallic_roughness_png_base64"] = _image_to_png_b64(mr_im)
                done_payload = self._finalize_glb_payload(
                    textured.mesh,
                    elapsed_s=time.monotonic() - t0,
                    output_path=output_path,
                    render_preview=render_preview,
                    preview_resolution=preview_resolution,
                    extra=extra,
                )
                with self._state_lock:
                    self._textured_meshes += 1
                cuda_sync_and_empty_cache(self.device)
                event_q.put(done_payload)

        return self._run_stream("h3-kandinsky3d-tex", _worker, cancel_event)

    def texture_mesh_http(self, **kwargs: Any) -> dict[str, Any]:
        return self._collect_http(self.texture_mesh_stream(**kwargs), "texture")
