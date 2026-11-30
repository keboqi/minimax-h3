#!/usr/bin/env python3
"""Shared MiniMax H3 model inventory and Hugging Face provisioning.

This module is intentionally independent of Gradio, ComfyUI, and Modal so the
local and Modal deployment paths use exactly the same model sources, manifest
rules, parallel download behavior, and generated h3_models.json schema.
"""

from __future__ import annotations

import json
import os
import errno
import uuid
import hashlib
from contextlib import contextmanager
from threading import RLock
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from h3_gpu import is_a100


MODEL_REPO = "lilcheaty/MiniMax-H3-NVFP4"
ORIGINAL_MODEL_REPO = "Comfy-Org/MiniMax-H3"
SINGULARITY_MODEL_REPO = "WarmBloodAban/Minimax-h3_Singularity"
EROS_MAX_REPO = "TenStrip/10Eros-Max"
EROS_MAX_V1_REVISION = "875036a9e9c363483095c82ee5da18fee3cef08b"
EROS_MAX_V1_REF2VA_REVISION = "252b9650c8477c61747ddf10f11c43eb82fc19a8"
TURBO_REPO = "lightx2v/Minimax-h3-Turbo"
TURBO_FUSION_REPO = "lightx2v/Minimax-H3-Turbo-Fusion"
TURBO_FUSION_REVISION = "660ce29d8082a504bc14bf6b7299e60441c05633"
LARRY_TURBO_REPO = "larryvrh/MiniMax-H3-Turbo-Lora"
SINGLE_FRAME_VAE_REPO = "iamkaikai/MiniMax-H3-Single-Frame-VAE-500K"
TRT_VAE_REPO = "lihaoyun6/MiniMax-H3-VAE-ONNX"
QWEN35_H3_WEIGHTS_REPO = "Alissonerdx/Qwen3.5-9B-Minimax-H3"
QWEN35_H3_WEIGHTS_REVISION = "d47830a2576ffac2f20ff31bcf754d73250dea33"
TEXT_ENCODER_REPO = "Comfy-Org/MiniMax-H3"
SEEDVR2_REPO = "Comfy-Org/SeedVR2"
H3_LATENT_UPSCALER_REPO = "LBH-123-AI/Minimax_h3_latent_Upscaler"
LTX25_REPO = "Lightricks/LTX-2.5"
LTX25_PIXEL_UPSCALER_REPO = "Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler"
LTX25_CQ_ENHANCER_REPO = "CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs"
MINIMAX_MUSIC3_REPO = "Comfy-Org/MiniMax-Music-3"
YUE2_REPO = "Comfy-Org/YuE2"
QWEN_IMAGE21_REPO = "Comfy-Org/Qwen-Image-2.1"
QWEN_IMAGE21_LIGHTNING_REPO = "lightx2v/Qwen-Image-2.1-Lightning"
QWEN_IMAGE21_VIGGLE_REPO = "Viggle/Qwen-Image-2.1-viggle-turbo"
QWEN_IMAGE21_PRUNA_REPO = "PrunaAI/P-Q-Image-2.1-Comfy"
MOSS_IMAGE_REPO = "Comfy-Org/MOSS-Image"
MOSS_IMAGE_DMD_REPO = "lodestones/MOSS-Image-SFT-8-steps-dmd"
MOSS_IMAGE_4STEP_REPO = "akhaliq/MOSS-Image-SFT-4-steps"
FIBO2_REPO = "Comfy-Org/Fibo-2.0"
MING_IMAGE_REPO = "Comfy-Org/Ming-Image"
MING_IMAGE_REVISION = "a9c56d4ca8f91013ed55b698fa43197856769a39"
NEMOTRON_IMAGE_REPO = "PedroMarinhoDev/Nemotron-Labs-Image-ComfyUI"
NEMOTRON_IMAGE_REVISION = "125b2ec3c90ea443664f42d0c9ce49965059e886"
DRAMA3_COMFY_REPO = "PedroMarinhoDev/Drama-3-ComfyUI"
DRAMA3_COMFY_REVISION = "28eee7f3ef71d7104de710ef956ecbaf793819f6"

HF_METADATA_WORKERS = 2
HF_DOWNLOAD_WORKERS = 6
MIN_VALID_MODEL_BYTES = 1024 * 1024
TRT_VAE_ENGINE_BUILD_ID = "mixed-fp32-normalization-v4"
TRT_VAE_ENGINE_MARKER = ".h3-trt-vae-quality-v4"
TRT_VAE_RUNTIME_MODEL_KEYS = (
    "video_vae_trt_decoder",
    "video_vae_trt_decoder_data",
)


def resolve_hf_token(token: str | None = None) -> str | None:
    """Resolve an explicit/Modal token, then the active Hugging Face CLI login."""
    configured = token or os.getenv("HF_TOKEN")
    if configured:
        return configured

    # ``hf auth login`` persists the active token under HF_HOME. Using the Hub
    # helper keeps standalone launches aligned with the CLI's path overrides
    # and multi-token selection instead of assuming ~/.cache/huggingface/token.
    from huggingface_hub import get_token

    return get_token()


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    folder: str
    filename: str
    source: str
    local_filename: str | None = None
    expected_sha256: str | None = None
    revision: str | None = None

    @property
    def local_name(self) -> str:
        return self.local_filename or Path(self.filename).name

    @property
    def minimum_size(self) -> int:
        return 1 if self.local_name.endswith(".json") else MIN_VALID_MODEL_BYTES + 1


MODEL_SPECS: dict[str, ModelSpec] = {
    **{
        key: ModelSpec(
            "Comfy-Org/MiniMax-H3-Image", folder, f"{folder}/{filename}",
            "Official MiniMax H3 Image · ComfyUI", revision="892de7cb61df49753bf15145a711154803a355cb",
        )
        for key, folder, filename in (
            ("h3_image_dit", "diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors"),
            ("h3_image_vae", "vae", "minimax_h3_image_vae_fp16.safetensors"),
            ("h3_image_upsampler", "text_encoders", "qwen3.5_9b_w4a8_gptq.safetensors"),
        )
    },
    **{
        f"relayvsr_{scale}x_{part}": ModelSpec(
            "Comfy-Org/RelayVSR", folder, f"{folder}/{filename}",
            f"RelayVSR {scale}x · ComfyUI",
            revision="340486a3adf9544e660e9146911c3ced59e58dd3",
        )
        for scale in (2, 4)
        for part, folder, filename in (
            ("dit", "diffusion_models", f"relayvsr_x{scale}{'_lightx2v' if scale == 2 else ''}_int8_convrot.safetensors"),
            ("vae", "vae", f"relayvsr_flash_vae_x{scale}_fp32.safetensors"),
        )
    },
    "recavsr_dit": ModelSpec(
        "PedroMarinhoDev/ReCaVSR-ComfyUI", "recavsr", "recavsr/transformer_int8_convrot.safetensors",
        "ReCaVSR · INT8 ConvRot DiT",
        revision="2fffebd4413433ad4b8be7aec44b7fb60c897d6a",
    ),
    "recavsr_prompt": ModelSpec(
        "kopper/ReCaVSR", "recavsr", "prompt.safetensors",
        "ReCaVSR · Prompt Embedding",
        revision="9c874580eedeea516f31ee1f7c562a311dbf9cf7",
    ),
    "recavsr_flashdecoder": ModelSpec(
        "kopper/ReCaVSR", "recavsr", "flashdecoder.safetensors",
        "ReCaVSR · FlashDecoder",
        revision="9c874580eedeea516f31ee1f7c562a311dbf9cf7",
    ),
    **{
        key: ModelSpec(
            "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
            "diffusion_models",
            relpath,
            "Kandinsky 6.0 VSR 2.0 · Distilled 2-Step",
            local_filename=f"Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/{relpath}",
            revision="97dec7ebe8b617aecbaac1938d265c7b6cdb35a3",
        )
        for key, relpath in (
            ("kandinsky_vsr_model_index", "model_index.json"),
            ("kandinsky_vsr_scheduler_config", "scheduler/scheduler_config.json"),
            ("kandinsky_vsr_dit", "transformer/diffusion_pytorch_model.safetensors"),
            ("kandinsky_vsr_dit_config", "transformer/config.json"),
            ("kandinsky_vsr_vae", "vae/diffusion_pytorch_model.safetensors"),
            ("kandinsky_vsr_vae_config", "vae/config.json"),
            ("kandinsky_vsr_latent_upscaler", "latent_upscaler/diffusion_pytorch_model.safetensors"),
            ("kandinsky_vsr_latent_upscaler_config", "latent_upscaler/config.json"),
        )
    },
    **{
        key: ModelSpec(
            "PrunaAI/P-H3-Image-Comfy", folder, f"{folder}/{filename}",
            "Pruna P-H3-Image · ComfyUI", revision="44a0fb73f299da1bb715bdb5ff59ce3fd3c6f543",
        )
        for key, folder, filename in (
            ("ph3_image_lora", "loras", "p-h3-image_lora_bf16.safetensors"),
            ("ph3_image_text_encoder", "text_encoders", "p-h3-image_text_encoder_int8_convrot.safetensors"),
            ("ph3_image_upsampler", "text_encoders", "p-h3-image_prompt_upsampler_bf16.safetensors"),
            ("ph3_image_vae", "vae", "p-h3-image_vae_int8_convrot.safetensors"),
        )
    },
    "pika_flex_fl2va_lora": ModelSpec(
        ORIGINAL_MODEL_REPO, "loras", "loras/pika_h3_flex_fl2va_v1_bf16.safetensors",
        "Pika H3 Flex FL2VA · official ComfyUI BF16 · 6-step",
        expected_sha256="cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7",
        revision="912b6e38b2092ec4d2e86d24183e0d59ea059d48",
    ),
    "pika_flex_ref2va_lora": ModelSpec(
        ORIGINAL_MODEL_REPO, "loras", "loras/pika_h3_flex_ref2va_v1_bf16.safetensors",
        "Pika H3 Flex Ref2VA · official ComfyUI BF16 · 6-step",
        expected_sha256="de3745ceb7d8d5c20898dd8fa3a05f1c0b00089ccd55297b2a8bab95c766b0e0",
        revision="912b6e38b2092ec4d2e86d24183e0d59ea059d48",
    ),
    "soundstage_sam31": ModelSpec(
        "Comfy-Org/sam3.1", "checkpoints", "checkpoints/sam3.1_multiplex_fp16.safetensors",
        "SAM 3.1 Multiplex · ComfyUI",
        expected_sha256="9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03",
        revision="5febd4769e8802cdfdb75e1f733abd8c68434a85",
    ),
    "soundstage_depthpro2_s": ModelSpec(
        "apple/DepthPro2-S", "depth_pro_2", "model.safetensors",
        "Depth Pro 2 Small · Soundstage",
        local_filename="depthpro2_s.safetensors",
        expected_sha256="583c4d630779fd231f969c738733624963ad34bd3c29f9c64088257e3436f97c",
        revision="903a1c1ade918831d138adcc4aedbcc8f4da0078",
    ),
    "soundstage_depthpro2_b": ModelSpec(
        "apple/DepthPro2-B", "depth_pro_2", "model.safetensors",
        "Depth Pro 2 Base · Soundstage",
        local_filename="depthpro2_b.safetensors",
        expected_sha256="244ff85e0d9bde6e0f985de1c61420abc4c2110265b495c974556225ac2b60ed",
        revision="85e67fdfb7f5b36a6f6c4495e6789d331b1d8a04",
    ),
    "soundstage_depthpro2_l": ModelSpec(
        "apple/DepthPro2-L", "depth_pro_2", "model.safetensors",
        "Depth Pro 2 Large · Soundstage",
        local_filename="depthpro2_l.safetensors",
        expected_sha256="d799d8a91f2e8dc91715f9b33a405a1ff0727212041d206ebbb04e6c1424ff9f",
        revision="849dc5461267e0bc006ec63ab46920ea1ed98702",
    ),
    "soundstage_depthpro2_h": ModelSpec(
        "apple/DepthPro2-H", "depth_pro_2", "model.safetensors",
        "Depth Pro 2 Huge+ · Soundstage",
        local_filename="depthpro2_h.safetensors",
        expected_sha256="cfc532336019abd2128b04be2c2967175522e46de69222ef72b87c6675ee3b17",
        revision="68426c789f75a7c760273e857222625b4fe69576",
    ),
    "soundstage_depthpro2_focal": ModelSpec(
        "apple/DepthPro2-focal", "depth_pro_2", "model.safetensors",
        "Depth Pro 2 Focal Estimator · Soundstage",
        local_filename="depthpro2_focal.safetensors",
        expected_sha256="8f567d1c97ff916137288668f6bd306ce2094da2e2b852b0e4539dbb139c8c86",
        revision="622659d44a2002cf9ae4333f2569afa938290d9a",
    ),
    "face_yolov8m": ModelSpec(
        "Bingsu/adetailer", "ultralytics/bbox", "face_yolov8m.pt",
        "ADetailer · YOLOv8m face detector",
        expected_sha256="717923c19b3f4bbf5250b728f1fa6b2cb72a33aed1d236ea9caf0e21ad943e5f",
        revision="53cc19de382014514d9d4038601d261a7faa9b7b",
    ),
    "remake_swap_lora": ModelSpec(
        "Viggle/Viggle-Remake", "loras", "comfyui/viggle_remake_swap_comfyui.safetensors",
        "Viggle Remake · Swap LoRA for ComfyUI",
        expected_sha256="9967f1cd71a81d9263d1148e3eebb951e24579d9388b9ae671b966ca1f0a1c3b",
        revision="21665fa7a1e038e0a5312fb15f37b18d0f06f117",
    ),
    "remake_edit_lora": ModelSpec(
        "Viggle/Viggle-Remake", "loras", "comfyui/viggle_remake_edit_comfyui.safetensors",
        "Viggle Remake · Edit LoRA for ComfyUI",
        expected_sha256="98709d3f1c1a7a8b524d373868b245138e658e2e44ab47bc61ffb40b3dd545f9",
        revision="21665fa7a1e038e0a5312fb15f37b18d0f06f117",
    ),
    "h3_regenerate_refiner_16": ModelSpec(
        "Kijai/MiniMax-H3-experimental", "loras",
        "loras/minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors",
        "Open H3 Regenerate 2K refiner only · rank 16 BF16",
        expected_sha256="add559cd92e2b17b42ac080516b476df120903e485fc98add4538e0217820fbd",
    ),
    "h3_regenerate_refiner_384": ModelSpec(
        "Kijai/MiniMax-H3-experimental", "loras",
        "loras/minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors",
        "Open H3 Regenerate 2K refiner only · rank 384 BF16",
        expected_sha256="4bf30291343eef5e51ee867ba37dd31bce3133d1da1ace1a245a7130b88818c2",
    ),
    "flux3_nvfp4": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models",
        "diffusion_models/flux3-image-klein-nvfp4.safetensors", "FLUX 3 Klein distilled NVFP4",
        local_filename="flux3_image_klein_sd_nvfp4.safetensors",
        expected_sha256="15d421e2558443fcf83ba46f3cd884d9d181c2c7a0a7bdcd2974af234a2d4f5c",
    ),
    "flux3_bf16": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models",
        "diffusion_models/flux3-image-klein-bf16.safetensors", "FLUX 3 Klein distilled BF16",
        local_filename="flux3_image_klein_sd_bf16.safetensors",
        expected_sha256="c3e9813cdd049c831c836b2e9db61150e49a93fc1a4c63b256494642fee0bd7c",
    ),
    "flux3_base_bf16": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models",
        "diffusion_models/flux3-image-klein-base-bf16.safetensors", "FLUX 3 Klein Base BF16",
        expected_sha256="5c921759dc03663dbb67df11d8e3d317d2d5b893b31b969c95dc77ebf861b19c",
    ),
    "flux3_base_int8": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models",
        "diffusion_models/flux3-image-klein-base-int8-convrot.safetensors", "FLUX 3 Klein Base INT8 ConvRot",
        expected_sha256="8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92",
    ),
    "flux3_base_nvfp4": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models",
        "diffusion_models/flux3-image-klein-base-nvfp4.safetensors", "FLUX 3 Klein Base NVFP4",
        expected_sha256="f99714a57ada7b7f39ebb7d916a1b842324c8ec483943816f5b3ea5c062b08a9",
    ),
    "flux3_int8": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models",
        "diffusion_models/flux3-image-klein-int8-convrot.safetensors", "FLUX 3 Klein distilled INT8 ConvRot",
        expected_sha256="847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2",
    ),
    "flux3_text_encoder": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "text_encoders",
        "text_encoders/qwen3vl_4b_int8_convrot.safetensors", "FLUX 3 Qwen3-VL 4B INT8",
        expected_sha256="32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c",
    ),
    "flux3_vae": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "vae", "vae/flux2-vae.safetensors", "FLUX VAE",
        expected_sha256="868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
    ),
    "flux3_upsampler": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "text_encoders",
        "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors", "FLUX 3 prompt upsampler INT8",
        expected_sha256="cb8cb9b9dcd2569509de755dca54d96fd93a16a7aabfd2f4051f0a144230620f",
    ),
    "flux3_upsampler_w4a8": ModelSpec(
        "black-forest-labs/flux-3-image-klein-comfy", "text_encoders",
        "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors", "FLUX 3 prompt upsampler W4A8",
        expected_sha256="e5d85a7421d197bf5a12474511936ecabce19a833252f16e9310a983194a4458",
    ),
    "moss_image_base_bf16": ModelSpec(
        MOSS_IMAGE_REPO, "diffusion_models", "diffusion_models/moss_image_base_bf16.safetensors",
        "MOSS-Image Base BF16",
        expected_sha256="cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f",
    ),
    "moss_image_base_int8": ModelSpec(
        MOSS_IMAGE_REPO, "diffusion_models", "diffusion_models/moss_image_base_int8_convrot.safetensors",
        "MOSS-Image Base INT8 ConvRot",
        expected_sha256="f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f",
    ),
    "moss_image_sft_bf16": ModelSpec(
        MOSS_IMAGE_REPO, "diffusion_models", "diffusion_models/moss_image_sft_bf16.safetensors",
        "MOSS-Image SFT BF16",
        expected_sha256="f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f",
    ),
    "moss_image_sft_int8": ModelSpec(
        MOSS_IMAGE_REPO, "diffusion_models", "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        "MOSS-Image SFT INT8 ConvRot",
        expected_sha256="b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f",
    ),
    "moss_image_text_bf16": ModelSpec(
        MOSS_IMAGE_REPO, "text_encoders", "text_encoders/qwen3.5_9b_bf16.safetensors",
        "MOSS-Image Qwen3.5 9B BF16 text encoder",
        expected_sha256="7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53",
    ),
    "moss_image_text_int8": ModelSpec(
        MOSS_IMAGE_REPO, "text_encoders", "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        "MOSS-Image Qwen3.5 9B INT8 ConvRot text encoder",
        expected_sha256="32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a",
    ),
    "moss_image_text_w4a8": ModelSpec(
        MOSS_IMAGE_REPO, "text_encoders", "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
        "MOSS-Image Qwen3.5 9B W4A8 text encoder",
        expected_sha256="4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c",
    ),
    # Upstream ships the small FLUX.2 decoder plus the full VAE, which is
    # byte-identical to flux3_vae and therefore shared with FLUX 3.
    "moss_image_vae": ModelSpec(
        MOSS_IMAGE_REPO, "vae", "vae/flux2-vae_small.safetensors", "MOSS-Image small FLUX.2 VAE",
        expected_sha256="d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b",
    ),
    "moss_image_dmd_8step_lora": ModelSpec(
        MOSS_IMAGE_DMD_REPO, "loras", "lora.safetensors",
        "Lodestones MOSS-Image SFT 8-step DMD LoRA",
        local_filename="moss_image_sft_dmd_8step_lora.safetensors",
        expected_sha256="4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe",
    ),
    # Frozen v2.0 name: the canonical lora.safetensors is overwritten by later releases.
    "moss_image_4step_v2_lora": ModelSpec(
        MOSS_IMAGE_4STEP_REPO, "loras", "moss_image_sft_4step_v2.0.safetensors",
        "akhaliq MOSS-Image SFT 4-step DMD LoRA v2.0",
        expected_sha256="154c7f1455c3bf9925945c2f1ea2e4f09d0d0c67256081384a094b2b585f913f",
    ),
    # Ungated ComfyUI repack. Its INT8 Qwen3-VL and FLUX.2 VAE are byte-identical to
    # flux3_text_encoder and flux3_vae, which Fibo shares.
    "fibo2_dev_bf16": ModelSpec(
        FIBO2_REPO, "diffusion_models", "diffusion_models/fibo2_dev_bf16.safetensors", "Fibo 2.0 Dev BF16",
        expected_sha256="2a09866ff073cae9114f5fd93c0f530f84d41f74dc06e3d0c1372587bb3e9984",
    ),
    "fibo2_dev_int8": ModelSpec(
        FIBO2_REPO, "diffusion_models", "diffusion_models/fibo2_dev_int8_convrot.safetensors",
        "Fibo 2.0 Dev INT8 ConvRot",
        expected_sha256="063dd397395809fd22234c6bd32932cfcb22619f4d2282bdbf1dc58c406fe325",
    ),
    "fibo2_edit_turbo_bf16": ModelSpec(
        FIBO2_REPO, "diffusion_models", "diffusion_models/fibo2_edit_turbo_bf16.safetensors",
        "Fibo 2.0 Edit Turbo BF16",
        expected_sha256="028f6cf13af75840d7cc7346a5784fe55887c6b9299d173c8271161ba5ccf7d0",
    ),
    "fibo2_edit_turbo_int8": ModelSpec(
        FIBO2_REPO, "diffusion_models", "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors",
        "Fibo 2.0 Edit Turbo INT8 ConvRot",
        expected_sha256="1f6fa7c499191f405467123f655f11762661eaa5bd479d1da8f161398ef72c3b",
    ),
    "fibo2_text_bf16": ModelSpec(
        FIBO2_REPO, "text_encoders", "text_encoders/qwen3vl_4b_bf16.safetensors",
        "Fibo 2.0 Qwen3-VL 4B BF16 text encoder",
        expected_sha256="36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34",
    ),
    "ming_image_02_bf16": ModelSpec(
        MING_IMAGE_REPO, "diffusion_models", "diffusion_models/ming_image_0.2_design_bf16.safetensors",
        "Ming-Image 0.2 Design BF16 · official ComfyUI",
        expected_sha256="a1c168101f77348673a22106e81c5e3247a14035c1ce4f90a166af394fcabb03",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_02_int8": ModelSpec(
        MING_IMAGE_REPO, "diffusion_models", "diffusion_models/ming_image_0.2_design_int8_convrot.safetensors",
        "Ming-Image 0.2 Design INT8 ConvRot · official ComfyUI",
        expected_sha256="40732a86d99e47df8decc99acdee45ee42fd5d7ea6d3c70d5b6d40ec999a55a1",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_02_text_int8": ModelSpec(
        MING_IMAGE_REPO, "text_encoders", "text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors",
        "Ming-Image 0.2 Ling-Mini-2.0 INT8 ConvRot text encoder",
        expected_sha256="ea4403f8b20a46585273e277ea3ce505e0b96469e0b6ff3e9884654691fd9310",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_02_text_w4a8": ModelSpec(
        MING_IMAGE_REPO, "text_encoders", "text_encoders/ming_image_0.2_ling_mini_2.0_w4a8.safetensors",
        "Ming-Image 0.2 Ling-Mini-2.0 W4A8 text encoder",
        expected_sha256="568f398909e5333877f8eae6167f97550541b6b568cf130da7b6900083c20cb0",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_layer_int8": ModelSpec(
        MING_IMAGE_REPO, "diffusion_models", "diffusion_models/ming_image_0.1_design_layer_int8_convrot.safetensors",
        "Ming-Image 0.1 Design-Layer INT8 ConvRot",
        expected_sha256="ef3f306c7981ac477f1fc28693144338ea35fb3f17cb0954c570553f53727a92",
    ),
    "ming_image_layer_text_int8": ModelSpec(
        MING_IMAGE_REPO, "text_encoders", "text_encoders/ming_image_0.1_ling_mini_2.0_layer_int8_convrot.safetensors",
        "Ming-Image 0.1 Design-Layer Ling-Mini-2.0 INT8 ConvRot",
        expected_sha256="086324b766a04844dc918866e48e40b5cede499d869ac3fa05ceaa87ad7c6850",
    ),
    "ming_image_vae": ModelSpec(
        MING_IMAGE_REPO, "vae", "vae/ming_image_vae_bf16.safetensors",
        "Ming-Image BF16 VAE",
        expected_sha256="7f5bed402dc8c77dc2e0ab1929a85d4df433b7cf7b599dfa8c353da98db0b90a",
        revision=MING_IMAGE_REVISION,
    ),
    "nemotron_image_int8": ModelSpec(
        NEMOTRON_IMAGE_REPO, "diffusion_models", "nemotron_labs_image_30b_a3b_int8_convrot.safetensors",
        "Nemotron-Labs-Image-30B-A3B INT8 ConvRot · ComfyUI",
        expected_sha256="d048205b540e3de8b041951f197fa1ebc2c1ad2418354371783ba4a305d99f17",
        revision=NEMOTRON_IMAGE_REVISION,
    ),
    "nemotron_image_w4a8_int8dense": ModelSpec(
        NEMOTRON_IMAGE_REPO, "diffusion_models", "nemotron_labs_image_30b_a3b_w4a8_int8dense.safetensors",
        "Nemotron-Labs-Image-30B-A3B W4A8 INT8 dense · ComfyUI",
        expected_sha256="fb9031b3e3e3462a6e52e487652a99fd194ce55c3fcab6af1b26c03f5b71c4e7",
        revision=NEMOTRON_IMAGE_REVISION,
    ),
    "nemotron_image_vae": ModelSpec(
        NEMOTRON_IMAGE_REPO, "vae", "nemotron_labs_image_tokenizer_bf16.safetensors",
        "Nemotron-Labs-Image L24SQ pixel decoder (VAE)",
        expected_sha256="944ee1507429764af1bbd9ede289b785cec034e70c37f993f6dd108a71d97e98",
        revision=NEMOTRON_IMAGE_REVISION,
    ),
    "drama3_asr": ModelSpec(
        "PedroMarinhoDev/Qwen3-ASR-ComfyUI", "asr", "qwen3_asr_1.7b_bf16.safetensors",
        "Qwen3-ASR 1.7B for Drama 3 voice transcripts",
        expected_sha256="958ac49a7015ad546206e87fbcf390ac567b81d1cc7d613a1255a41033b8345f",
    ),
    "drama3_asr_small": ModelSpec(
        "PedroMarinhoDev/Qwen3-ASR-ComfyUI", "asr", "qwen3_asr_0.6b_bf16.safetensors",
        "Qwen3-ASR 0.6B for Drama 3 voice transcripts",
        expected_sha256="eb350ce7510a538eb136d8320db470a0761713c47de6e12b0fca090d4fc15ecf",
    ),
    "drama3_comfy_codec": ModelSpec(
        DRAMA3_COMFY_REPO, "vae", "drama3_codec.safetensors",
        "Drama 3 DAC Codec for ComfyUI",
        expected_sha256="4fecf102907a48414230da9a74d72d07c3a92368eab53fab655797837bddf5ae",
        revision=DRAMA3_COMFY_REVISION,
    ),
    "drama3_comfy_fp8": ModelSpec(
        DRAMA3_COMFY_REPO, "diffusion_models", "drama3_fp8experts_bf16.safetensors",
        "Drama 3 ComfyUI FP8 experts + BF16",
        expected_sha256="e7c4b4fa46b8d8887d84a02507ea11ff61fabdc046b0849d4ec7442e6280991a",
        revision=DRAMA3_COMFY_REVISION,
    ),
    "drama3_comfy_int8": ModelSpec(
        DRAMA3_COMFY_REPO, "diffusion_models", "drama3_int8experts_bf16.safetensors",
        "Drama 3 ComfyUI INT8 experts + BF16",
        expected_sha256="e2cb0bd0fee81b7405f7d1567eb5149ac2d41075e37d87b91a354e88afaf9f7b",
        revision=DRAMA3_COMFY_REVISION,
    ),
    "drama3_comfy_w6a8": ModelSpec(
        DRAMA3_COMFY_REPO, "diffusion_models", "drama3_w6a8experts_bf16.safetensors",
        "Drama 3 ComfyUI W6A8 experts + BF16",
        expected_sha256="064494693232da96e35626fa13616a165b1a166698788ab8dcbba1ee0a0a8f24",
        revision=DRAMA3_COMFY_REVISION,
    ),
    "drama3_comfy_w4a8": ModelSpec(
        DRAMA3_COMFY_REPO, "diffusion_models", "drama3_w4a8experts_bf16.safetensors",
        "Drama 3 ComfyUI W4A8 experts + BF16",
        expected_sha256="782cfbbdd504b68cc33700cef8066edd8033bb8a811e2e0e645d77a0d72194c9",
        revision=DRAMA3_COMFY_REVISION,
    ),
    "breeze_tts2_codec": ModelSpec(
        "drbaph/Breeze-TTS-2-comfyui",
        "breezetts2/drbaph_Breeze-TTS-2-comfyui/audio_tokenizer",
        "audio_tokenizer/model.safetensors",
        "Breeze-TTS-2 Qwen3 audio tokenizer/codec (Research & Non-Commercial)",
        local_filename="model.safetensors",
        expected_sha256="836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
        revision="a6bfd9d0d4e8b3b61c3a5ed3ecf55468c8ab88e4",
    ),
    "breeze_tts2_int8_hybrid": ModelSpec(
        "drbaph/Breeze-TTS-2-comfyui",
        "breezetts2/drbaph_Breeze-TTS-2-comfyui",
        "Breeze-TTS-2-int8-hybrid.safetensors",
        "Breeze-TTS-2 ComfyUI INT8 Hybrid + BF16 depth decoder (~5.5 GB, Research & Non-Commercial)",
        expected_sha256="e9f80ab9976caa3b5905e3d87e71d053aad8fae6b0e75caecbca9efdcf1cb2c8",
        revision="a6bfd9d0d4e8b3b61c3a5ed3ecf55468c8ab88e4",
    ),
    "breeze_tts2_bf16": ModelSpec(
        "drbaph/Breeze-TTS-2-comfyui",
        "breezetts2/drbaph_Breeze-TTS-2-comfyui",
        "Breeze-TTS-2-bf16.safetensors",
        "Breeze-TTS-2 ComfyUI BF16 combined (~7.5 GB, Research & Non-Commercial)",
        expected_sha256="86fb2aba30c63e826393dba09168ebd6ef52278f0c0b57fb8dde4448e323300a",
        revision="a6bfd9d0d4e8b3b61c3a5ed3ecf55468c8ab88e4",
    ),
    "breeze_tts2_int8_convrot": ModelSpec(
        "drbaph/Breeze-TTS-2-comfyui",
        "breezetts2/drbaph_Breeze-TTS-2-comfyui",
        "Breeze-TTS-2-int8-convrot.safetensors",
        "Breeze-TTS-2 ComfyUI INT8 ConvRot smallest (~5.2 GB, Research & Non-Commercial)",
        expected_sha256="62a356ec2f09d5fa9ecc5ea9141cc49a3e0e130c13b889ce7e73200881470819",
        revision="a6bfd9d0d4e8b3b61c3a5ed3ecf55468c8ab88e4",
    ),
    "lightvae_encoder": ModelSpec(
        "lightx2v/LightVAE", "vae/LightVAE", "lightvae-lite-h3-encoder.safetensors", "LightVAE Lite H3 encoder",
        expected_sha256="4b0e5af102da19324c64df40abbd95008d8acb0b9cf76e4704d74c8ac20cefac",
    ),
    "lightvae_decoder": ModelSpec(
        "lightx2v/LightVAE", "vae/LightVAE", "lightvae-lite-h3-decoder.safetensors", "LightVAE Lite H3 decoder",
        expected_sha256="d060ad616a33f422fcb8395f525d6d71185b5ddb3e016b31cc210ba2c9c06ee9",
    ),
    "lightvae_decoder_int8": ModelSpec(
        "lightx2v/LightVAE", "vae/LightVAE", "lightvae-lite-h3-decoder-int8-convrot.safetensors", "LightVAE Lite H3 INT8 ConvRot decoder",
        expected_sha256="247de59ddd078d121ba9ba4bac1bcbf1285c2ce68304d9d78eaea3e5a947a7e8",
    ),
    "veda_t2va": ModelSpec(
        "Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview",
        "veda",
        "minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors",
        "Veda T2VA / FL2VA sparse-attention predictor",
        expected_sha256="2a8d8845c5342756a2781e8e69563940e4bb573c9a40ebb534915ff8fd76573a",
    ),
    "veda_r2va": ModelSpec(
        "Veda-Sparse/Minimax-H3-R2VA-Veda-Preview",
        "veda",
        "minimax_h3_r2va_veda_preview_fp8.safetensors",
        "Veda R2VA sparse-attention predictor",
        expected_sha256="23edace948693772be33d5cc945d302d2b037a29bd44bd57071bfbdd8b02517d",
    ),
    "semantic_bridge_v1": ModelSpec(
        "speach1sdef178/MiniMax-H3-Semantic-Bridge",
        "semantic_bridge",
        "MiniMaxH3_SemanticBridge_v1.safetensors",
        "Semantic Bridge v1 · experimental FL2VA conditioning",
        expected_sha256="ac0dc8ac05f545ebdee12e2fcebe4515b049f9cfd9558eb4887a9bf3fd6d562e",
    ),
    "speed_fl2va": ModelSpec(
        MODEL_REPO,
        "diffusion_models",
        "minimax_h3_fl2va_pruned_nvfp4.safetensors",
        "Speed · single-pass NVFP4",
    ),
    "speed_ref2va": ModelSpec(
        MODEL_REPO,
        "diffusion_models",
        "minimax_h3_ref2va_pruned_nvfp4.safetensors",
        "Speed · single-pass NVFP4",
    ),
    "quality_fl2va": ModelSpec(
        MODEL_REPO,
        "diffusion_models",
        "minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors",
        "Quality · mixed NVFP4 / FP8 / INT8 ConvRot",
    ),
    "quality_ref2va": ModelSpec(
        MODEL_REPO,
        "diffusion_models",
        "minimax_h3_ref2va_pruned_nvfp4_convrot_int8.safetensors",
        "Quality · mixed NVFP4 / FP8 / INT8 ConvRot",
    ),
    "original_fl2va": ModelSpec(
        ORIGINAL_MODEL_REPO,
        "diffusion_models",
        "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
        "Original · BF16",
    ),
    "original_ref2va": ModelSpec(
        ORIGINAL_MODEL_REPO,
        "diffusion_models",
        "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        "Original · BF16",
    ),
    "singularity_fl2va": ModelSpec(
        SINGULARITY_MODEL_REPO,
        "diffusion_models",
        "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors",
        "Singularity · pruned v1.3 INT8",
    ),
    "singularity_ref2va": ModelSpec(
        SINGULARITY_MODEL_REPO,
        "diffusion_models",
        "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors",
        "Singularity · pruned v1.3 INT8",
    ),
    "singularity_v2_fl2va": ModelSpec(
        SINGULARITY_MODEL_REPO,
        "diffusion_models",
        "Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors",
        "Singularity V2 · pruned INT8",
        expected_sha256="d7637c2c35cd30facd9e93778c491f6d82f91c4a441aecbdb4c384a62a5f3d9f",
    ),
    "singularity_v2_ref2va": ModelSpec(
        SINGULARITY_MODEL_REPO,
        "diffusion_models",
        "Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors",
        "Singularity V2 · pruned INT8",
        expected_sha256="d7637c2c35cd30facd9e93778c491f6d82f91c4a441aecbdb4c384a62a5f3d9f",
    ),
    "eros_max_v1_fl2va": ModelSpec(
        EROS_MAX_REPO,
        "diffusion_models",
        "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
        "10Eros v1.0 · hybrid 8-step Turbo INT8 HQ",
        expected_sha256="776194990379ecaf81f8c56925164894f78f3ab27d905c23d85c1164f20ec5bc",
        revision=EROS_MAX_V1_REVISION,
    ),
    "eros_max_v1_ref2va": ModelSpec(
        EROS_MAX_REPO,
        "diffusion_models",
        "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors",
        "10Eros v1.0 · Ref2VA Orthfix 8-step Turbo INT8",
        expected_sha256="267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2",
        revision=EROS_MAX_V1_REF2VA_REVISION,
    ),
    "text_encoder": ModelSpec(
        TEXT_ENCODER_REPO,
        "text_encoders",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "Official Qwen3-VL 32B NVFP4/AWQ text encoder",
    ),
    "text_encoder_int8": ModelSpec(
        TEXT_ENCODER_REPO,
        "text_encoders",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "Official Qwen3-VL 32B INT8 ConvRot text encoder",
    ),
    "qwen35_h3_projection": ModelSpec(
        QWEN35_H3_WEIGHTS_REPO, "clip_projections", "minimax_h3_qwen3.5_9b_projection_v2.safetensors",
        "Qwen3.5 9B MiniMax H3 projection v2", revision=QWEN35_H3_WEIGHTS_REVISION,
        expected_sha256="2975d7cdb68c29077b63ec5072a727bbcc36d7b1d46d394f64332a33e0581366",
    ),
    "qwen35_h3_lora": ModelSpec(
        QWEN35_H3_WEIGHTS_REPO, "clip_projections", "minimax_h3_qwen3.5_9b_lora_v2.safetensors",
        "Qwen3.5 9B MiniMax H3 lora v2", revision=QWEN35_H3_WEIGHTS_REVISION,
        expected_sha256="37f690a8896d6c630c2458a7960b4a4fa2c394f112a73173c311e7e5f61b4e9a",
    ),
    "text_encoder_bf16": ModelSpec(
        TEXT_ENCODER_REPO,
        "text_encoders",
        "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
        "Official Qwen3-VL 32B BF16 text encoder",
    ),
    "video_vae": ModelSpec(
        MODEL_REPO,
        "vae",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "FP16 video VAE",
    ),
    "video_vae_sol_int8": ModelSpec(
        ORIGINAL_MODEL_REPO, "vae", "vae/minimax_h3_sol_vae_int8_convrot.safetensors",
        "Sol H3 INT8 ConvRot video decoder",
        expected_sha256="a742069ba173bc3aba64cf8d8289d073e0818f2753f2fc2768f0342645089682",
    ),
    "video_vae_int8": ModelSpec(
        ORIGINAL_MODEL_REPO,
        "vae",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "Official INT8 ConvRot video VAE",
        expected_sha256="52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
    ),
    "video_vae_lynnreal_int8": ModelSpec(
        "Kijai/MiniMax-H3-experimental",
        "vae",
        "minimax_h3_lynnreal_light_vae_int8_convrot.safetensors",
        "LynnReal Light INT8 ConvRot video VAE",
        expected_sha256="f11f8b9b96c9dd22b36bc6c18464b6929c207d247e6d865d90fe31588e58e7e2",
    ),
    "video_vae_trt_encoder": ModelSpec(
        TRT_VAE_REPO,
        "vae",
        "minimax_h3_vae_encoder.onnx",
        "TensorRT video VAE encoder source",
    ),
    "video_vae_trt_decoder": ModelSpec(
        TRT_VAE_REPO,
        "vae",
        "minimax_h3_vae_decoder.onnx",
        "TensorRT video VAE decoder source",
    ),
    "video_vae_trt_decoder_data": ModelSpec(
        TRT_VAE_REPO,
        "vae",
        "minimax_h3_vae_decoder.onnx.data",
        "TensorRT video VAE decoder weights sidecar",
    ),
    "image_vae_500k": ModelSpec(
        SINGLE_FRAME_VAE_REPO,
        "vae",
        "minimax_h3_single_frame_decoder_500k.safetensors",
        "Experimental 500K single-frame image decoder",
        expected_sha256=(
            "6c5ff2caa8fade6769f4dd53ee244f77a06652c8cb66b2fedc93f75046d9f001"
        ),
    ),
    "audio_vae": ModelSpec(
        MODEL_REPO,
        "vae",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "FP32 audio VAE",
    ),
    "turbo_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "LightX2V Turbo 4-step v1.3 · official 768p ComfyUI BF16",
        expected_sha256=(
            "70103fd0d80a947ed4e7fe6f88915863d54ef22c5cab03bd5d2fd649385ffe1e"
        ),
    ),
    "turbo_ref_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "LightX2V Ref2V Turbo 4-step v1.0 · official 768p ComfyUI BF16",
        expected_sha256=(
            "b4da466e43588004097dfbcde245ccc439c34a26bc997cb76a0b53a1d549ea0d"
        ),
    ),
    "turbo_8step_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        "LightX2V Turbo 8-step v1.2 · official 768p ComfyUI BF16",
        expected_sha256=(
            "2d8e2235c2f24c44507ab762f7b48e6f80dcd6cca3d304b9eb80212be2d93fd2"
        ),
    ),
    "turbo_8step_ref_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        "LightX2V Turbo 8-step v1.2 (Ref2VA) · official 768p ComfyUI BF16",
        expected_sha256=(
            "2d8e2235c2f24c44507ab762f7b48e6f80dcd6cca3d304b9eb80212be2d93fd2"
        ),
    ),
    "turbo_fusion_4step_full_lora": ModelSpec(
        TURBO_FUSION_REPO,
        "loras",
        "minimax_h3_ref2v_turbo_fusion_4step_v1.0_comfyui.safetensors",
        "LightX2V Turbo Fusion v1.0 · 4-step Full ComfyUI BF16",
        expected_sha256=(
            "6ca1cd6e9bb227051f97e7dfd69184fe3b287f2e18abba3319b8174dfa916907"
        ),
        revision=TURBO_FUSION_REVISION,
    ),
    "turbo_fusion_8step_full_lora": ModelSpec(
        TURBO_FUSION_REPO,
        "loras",
        "minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors",
        "LightX2V Turbo Fusion v1.0 · 8-step Full ComfyUI BF16",
        expected_sha256=(
            "7ae8101c7c6d6576b4bc410e38e0a4bc4f21aa9108570d0f7394655a3700ce22"
        ),
        revision=TURBO_FUSION_REVISION,
    ),
    "pdmd_4step_lora": ModelSpec(
        "Kijai/MiniMax-H3-experimental", "loras",
        "loras/minimax_h3_pdmd_4step_lora_avg_rank_57_bf16.safetensors",
        "Experimental PDMD 4-step LoRA · rank reduced BF16",
    ),
    "dmad_4step_lora": ModelSpec(
        "ZhengmingYu/DMAD", "loras",
        "minimax_h3/dmad_minimax_h3_4step_full_critic_comfyui.safetensors",
        "DMAD 4-step full-critic LoRA · official exact ComfyUI BF16 conversion",
        expected_sha256=(
            "d3ee9f599ef1ac2d76850e90372ce9064fdc2c16e7f3de6a7ba9bc90cb91eb1b"
        ),
    ),
    "larry_turbo_lora": ModelSpec(
        LARRY_TURBO_REPO,
        "loras",
        "minimax_h3_turbo_v4_step600_ema.safetensors",
        "Larry v4-600 EMA Turbo · recommended 6-step quality option",
    ),
    "seedvr2_3b_fp16": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_3b_fp16.safetensors",
        "SeedVR2 3B FP16 · lazy native 2x upscale model",
    ),
    "seedvr2_3b_nvfp4": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_3b_nvfp4.safetensors",
        "SeedVR2 3B NVFP4 · lazy native 2x upscale model",
    ),
    "seedvr2_3b_int8": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        "SeedVR2 3B INT8 ConvRot · lazy native 2x upscale model",
    ),
    "seedvr2_7b_fp16": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_7b_fp16.safetensors",
        "SeedVR2 7B FP16 · lazy native 2x upscale model",
    ),
    "seedvr2_7b_int8": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_7b_int8_convrot.safetensors",
        "SeedVR2 7B INT8 ConvRot · lazy native 2x upscale model",
    ),
    "seedvr2_7b_mxfp8": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_7b_mxfp8.safetensors",
        "SeedVR2 7B MXFP8 · lazy native 2x upscale model",
    ),
    "seedvr2_7b_nvfp4": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_7b_nvfp4.safetensors",
        "SeedVR2 7B NVFP4 · lazy native 2x upscale model",
    ),
    "seedvr2_7b_sharp_nvfp4": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_7b_sharp_nvfp4.safetensors",
        "SeedVR2 7B Sharp NVFP4 · lazy native 2x upscale model",
    ),
    "seedvr2_7b_sharp_fp16": ModelSpec(
        SEEDVR2_REPO,
        "diffusion_models",
        "diffusion_models/seedvr2_7b_sharp_fp16.safetensors",
        "SeedVR2 7B Sharp FP16 · lazy native 2x upscale model",
    ),
    "seedvr2_vae": ModelSpec(
        SEEDVR2_REPO,
        "vae",
        "vae/seedvr2_ema_vae_fp16.safetensors",
        "SeedVR2 FP16 VAE · lazy native upscale asset",
    ),
    "h3_latent_upscaler_3d_bf16": ModelSpec(
        H3_LATENT_UPSCALER_REPO,
        "latent_upscale_models",
        "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        "MiniMax H3 native 3D latent upscaler · Balanced BF16",
    ),
    "h3_latent_upscaler_3d_fp16": ModelSpec(
        H3_LATENT_UPSCALER_REPO,
        "latent_upscale_models",
        "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
        "MiniMax H3 native 3D latent upscaler · Fast FP16",
    ),
    "h3_latent_upscaler_3d_fp32": ModelSpec(
        H3_LATENT_UPSCALER_REPO,
        "latent_upscale_models",
        "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp32.pth",
        "MiniMax H3 native 3D latent upscaler · Quality FP32",
    ),
    "ltx25_distilled": ModelSpec(
        LTX25_REPO,
        "diffusion_models",
        "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        "LTX-2.5 22B distilled transformer; lazy 8-step model",
    ),
    "ltx25_distilled_int8": ModelSpec(
        LTX25_REPO,
        "diffusion_models",
        "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "LTX-2.5 22B distilled Comfy INT8 ConvRot transformer",
    ),
    "ltx25_text_encoder": ModelSpec(
        LTX25_REPO,
        "text_encoders",
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "Gemma 4 12B text encoder fine-tuned for LTX-2.5",
    ),
    "ltx25_video_vae": ModelSpec(
        LTX25_REPO,
        "vae",
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        "LTX-2.5 convolutional video VAE; lower-memory decoder",
    ),
    "ltx25_audio_vae": ModelSpec(
        LTX25_REPO,
        "vae",
        "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "LTX-2.5 audio VAE",
    ),
    "ltx25_video_vae_full": ModelSpec(
        LTX25_REPO,
        "vae",
        "vae/ltx-2.5-video-vae-bf16.safetensors",
        "LTX-2.5 diffusion-decoder video VAE for official workflows",
    ),
    "ltx25_duration_head": ModelSpec(
        LTX25_REPO,
        "model_patches",
        "model_patches/ltx-2.5-duration-head-bf16.safetensors",
        "LTX-2.5 duration model patch for official workflows",
    ),
    "ltx25_text_enhancer": ModelSpec(
        "Comfy-Org/gemma-4",
        "text_encoders",
        "text_encoders/gemma4_e2b_it_bf16.safetensors",
        "Optional Gemma 4 prompt enhancer used by official workflows",
    ),
    "ltx25_spatial_upscaler": ModelSpec(
        LTX25_REPO,
        "latent_upscale_models",
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "LTX-2.5 latent spatial upscaler for official two-stage workflows",
    ),
    "ltx25_temporal_upscaler": ModelSpec(
        LTX25_REPO,
        "latent_upscale_models",
        "latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors",
        "LTX-2.5 latent temporal upscaler for official two-stage workflows",
    ),
    "ltx25_pixel_upscaler_x2": ModelSpec(
        LTX25_PIXEL_UPSCALER_REPO,
        "loras",
        "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors",
        "LTX-2.5 22B IC-LoRA generative pixel-space 2x video upscaler",
    ),
    "ltx25_decompression": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Decompression",
        "loras",
        "ltx-2.5-22b-ic-lora-decompression-0.9.safetensors",
        "LTX-2.5 IC-LoRA compression artifact removal",
    ),
    "ltx25_deblur": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Deblur",
        "loras",
        "ltx-2.5-22b-ic-lora-deblur-0.9.safetensors",
        "LTX-2.5 IC-LoRA defocus restoration",
    ),
    "ltx25_cq_video_enhancer_v2": ModelSpec(
        LTX25_CQ_ENHANCER_REPO,
        "loras",
        "ltx2.5-CQ-enhancer-lora-V2.safetensors",
        "LTX-2.5 CQ generative video quality enhancer V2",
    ),
    "ltx25_cq_image_enhancer": ModelSpec(
        LTX25_CQ_ENHANCER_REPO,
        "loras",
        "ltx2.5-CQ-enhancer-lora-for-images-rank128.safetensors",
        "LTX-2.5 CQ generative image enhancer",
    ),
    "ltx25_dev_int8": ModelSpec(
        LTX25_REPO,
        "diffusion_models",
        "diffusion_models/ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors",
        "LTX-2.5 development INT8 transformer for CQ image enhancement",
    ),
    "ltx25_distillation_lora": ModelSpec(
        LTX25_REPO,
        "loras",
        "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
        "LTX-2.5 distillation adapter for CQ image enhancement",
    ),
    "ltx25_iclora_ingredients": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients",
        "loras",
        "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors",
        "LTX IC-LoRA ingredients/reference-sheet control",
    ),
    "ltx25_refine_details": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details",
        "loras",
        "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors",
        "LTX-2.5 IC-LoRA detail refinement",
    ),
    "ltx25_restore": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Restore",
        "loras",
        "ltx-2.5-22b-ic-lora-restore-1.0.safetensors",
        "LTX-2.5 IC-LoRA archive footage restoration",
    ),
    "ltx25_sdr_to_hdr": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR",
        "loras",
        "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors",
        "LTX-2.5 IC-LoRA SDR to HDR conversion",
    ),
    "ltx25_sdr_to_hdr_conditioning": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR",
        "embeddings",
        "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors",
        "LTX-2.5 SDR to HDR precomputed scene conditioning",
    ),
    "ltx25_iclora_in_outpaint": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting",
        "loras",
        "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors",
        "LTX IC-LoRA video inpainting and outpainting",
    ),
    "ltx25_iclora_motion_track": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control",
        "loras",
        "ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors",
        "LTX IC-LoRA sparse motion-track control",
    ),
    "ltx25_iclora_union_control": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
        "loras",
        "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        "LTX IC-LoRA pose, depth, and canny union control",
    ),
    "ltx25_iclora_instant_shave": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-Instant-Shave",
        "loras",
        "ltx-2.3-22b-ic-lora-instant-shave-0.9.safetensors",
        "LTX IC-LoRA instant-shave video edit",
    ),
    "music3_dit_int8": ModelSpec(
        MINIMAX_MUSIC3_REPO,
        "diffusion_models",
        "diffusion_models/minimax_music3_dit_int8_convrot.safetensors",
        "MiniMax Music 3 DiT INT8 ConvRot; low-VRAM lazy model",
    ),
    "music3_dit_fp16": ModelSpec(
        MINIMAX_MUSIC3_REPO,
        "diffusion_models",
        "diffusion_models/minimax_music3_dit_fp16.safetensors",
        "MiniMax Music 3 DiT FP16; highest-quality lazy model",
    ),
    "music3_text_encoder": ModelSpec(
        MINIMAX_MUSIC3_REPO,
        "text_encoders",
        "text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors",
        "MiniMax Music 3 pruned INT8 ConvRot autoregressive text encoder",
    ),
    "music3_vae": ModelSpec(
        MINIMAX_MUSIC3_REPO,
        "vae",
        "vae/minimax_music3_dav.safetensors",
        "MiniMax Music 3 stereo audio decoder",
    ),
    "yue2_int8": ModelSpec(
        YUE2_REPO,
        "checkpoints",
        "checkpoints/yue2_3b_int8_convrot.safetensors",
        "YuE2 3B INT8 ConvRot",
    ),
    "yue2_bf16": ModelSpec(
        YUE2_REPO,
        "checkpoints",
        "checkpoints/yue2_3b_bf16.safetensors",
        "YuE2 3B BF16",
    ),
    "qwen_image21_pe_t2i_int8": ModelSpec(
        QWEN_IMAGE21_REPO, "text_encoders", "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors",
        "Qwen Image 2.1 native T2I prompt enhancer INT8",
        expected_sha256="9182abae56fe05459840a86d22abd21f972061c92fce032630af680c8c5178d3",
    ),
    "qwen_image21_pe_t2i_w4a8": ModelSpec(
        QWEN_IMAGE21_REPO, "text_encoders", "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i_w4a8.safetensors",
        "Qwen Image 2.1 native T2I prompt enhancer W4A8",
        expected_sha256="bdc244869e71e91f9e66638dd85872d8906ac26ce24ef9f32fecbc488e6bc708",
    ),
    "qwen_image21_pe_i2i_int8": ModelSpec(
        QWEN_IMAGE21_REPO, "text_encoders", "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors",
        "Qwen Image 2.1 native edit prompt enhancer INT8",
        expected_sha256="32707d01b427e488af252b95c551989aad59f9fec611a694f5db6bde7f0f1f6c",
    ),
    "qwen_image21_pe_i2i_w4a8": ModelSpec(
        QWEN_IMAGE21_REPO, "text_encoders", "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i_w4a8.safetensors",
        "Qwen Image 2.1 native edit prompt enhancer W4A8",
        expected_sha256="3c7c88f786f1bac5baf2c4b314fe28172cc03d93b29dfc8b445e85a655cbabb1",
    ),
    "qwen_image21_dit_int8": ModelSpec(
        QWEN_IMAGE21_REPO,
        "diffusion_models",
        "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
        "Qwen Image 2.1 DiT INT8 ConvRot",
    ),
    "qwen_image21_dit_bf16": ModelSpec(
        QWEN_IMAGE21_REPO,
        "diffusion_models",
        "diffusion_models/qwen_image_2.1_bf16.safetensors",
        "Qwen Image 2.1 DiT BF16",
    ),
    "qwen_image21_text_int8": ModelSpec(
        QWEN_IMAGE21_REPO,
        "text_encoders",
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "Qwen Image 2.1 Qwen3-VL 8B INT8 ConvRot encoder",
    ),
    "qwen_image21_text_w4a8": ModelSpec(
        QWEN_IMAGE21_REPO,
        "text_encoders",
        "text_encoders/qwen3vl_8b_w4a8.safetensors",
        "Qwen Image 2.1 Qwen3-VL 8B W4A8 encoder",
    ),
    "qwen_image21_text_bf16": ModelSpec(
        QWEN_IMAGE21_REPO,
        "text_encoders",
        "text_encoders/qwen3vl_8b_bf16.safetensors",
        "Qwen Image 2.1 Qwen3-VL 8B BF16 encoder",
    ),
    "qwen_image21_vae": ModelSpec(
        QWEN_IMAGE21_REPO,
        "vae",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "Qwen Image 2.1 BF16 VAE",
    ),
    "qwen_image21_official_turbo_lora": ModelSpec(
        QWEN_IMAGE21_REPO,
        "loras",
        "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
        "Official Qwen Image 2.1 Turbo 8-step LoRA extraction by Kijai",
        expected_sha256="208dd43250e1e01467ba190572ae2e7107a7870ec1ff026bc65f791fa1e80e95",
    ),
    "qwen_image21_lightning_lora": ModelSpec(
        QWEN_IMAGE21_LIGHTNING_REPO,
        "loras",
        "pytorch_lora_weights.safetensors",
        "LightX2V Qwen Image 2.1 Lightning 4-step LoRA",
        local_filename="qwen_image_2.1_lightning_4step.safetensors",
        expected_sha256="53c69320d4163da51032f90275074028cb098556039c72b45f8dce9f0f9e34a3",
    ),
    "qwen_image21_pruna_v02_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors",
        "Pruna v0.2 6-step LoRA",
        expected_sha256="683877d06c234b8bd8b870855b38b914642a41d050593db7661faf57d66596b0",
    ),
    "qwen_image21_pruna_v02_upsampled_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_6_steps_upsampled_v0.2_comfyui_bf16.safetensors",
        "Pruna v0.2 upsampled 6-step LoRA",
        expected_sha256="b10e6231bebc4852d921f168366fdb0f495ff867bcabd592a0626ca11dba7561",
    ),
    "qwen_image21_pruna_v01_5_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_5_steps_v0.1_comfyui_bf16.safetensors",
        "Pruna v0.1 5-step LoRA",
        expected_sha256="1e6bf020221d890bfd838f99f1136a4cacc33a07a14752d583ed99e7c35673c6",
    ),
    "qwen_image21_pruna_v01_8_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_8_steps_v0.1_comfyui_bf16.safetensors",
        "Pruna v0.1 8-step LoRA",
        expected_sha256="0c9ff10dc5f8007ed53db3e9084f7082b60d5c82d4e2eb74326048e0d55740eb",
    ),
    "qwen_image21_viggle_v02_lora": ModelSpec(
        QWEN_IMAGE21_VIGGLE_REPO,
        "loras",
        "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256.safetensors",
        "Viggle Qwen Image 2.1 Turbo v0.2.1 6-step LoRA",
    ),
    "qwen_image21_viggle_v03_lora": ModelSpec(
        QWEN_IMAGE21_VIGGLE_REPO,
        "loras",
        "Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256.safetensors",
        "Viggle Qwen Image 2.1 Turbo v0.3 LoRA (6-step or 9-step hybrid)",
    ),
}

PROFILE_MODEL_KEYS = {
    "speed": ("speed_fl2va", "speed_ref2va"),
    "quality": ("quality_fl2va", "quality_ref2va"),
    "original": ("original_fl2va", "original_ref2va"),
    "singularity": ("singularity_fl2va", "singularity_ref2va"),
    "singularity_v2": ("singularity_v2_fl2va", "singularity_v2_ref2va"),
    "10eros": ("eros_max_v1_fl2va", "eros_max_v1_ref2va"),
}
PROFILE_LABELS = {
    "speed": "Speed",
    "quality": "Quality",
    "original": "Original",
    "singularity": "Singularity",
    "singularity_v2": "Singularity V2",
    "10eros": "10Eros v1.0",
}
BAKED_TURBO_PROFILES = frozenset({"10eros"})


def is_baked_turbo_profile(profile: str | None) -> bool:
    """Return whether a base model profile has Turbo distillation baked in."""
    key = str(profile or "").strip().lower()
    return key in BAKED_TURBO_PROFILES or any(
        PROFILE_LABELS[item].strip().lower() == key for item in BAKED_TURBO_PROFILES
    )


PRELOAD_PROFILES = ("quality",)
PRELOAD_PROFILE_MODEL_KEYS = ("quality_fl2va",)
PROFILE_MODEL_KEY_SET = frozenset(
    key for keys in PROFILE_MODEL_KEYS.values() for key in keys
)
SEEDVR2_MODEL_CHOICES = {
    "7B FP16": "seedvr2_7b_fp16",
    "7B INT8": "seedvr2_7b_int8",
    "3B FP16": "seedvr2_3b_fp16",
    "3B INT8": "seedvr2_3b_int8",
    "7B Sharp FP16": "seedvr2_7b_sharp_fp16",
    "7B MXFP8": "seedvr2_7b_mxfp8",
    "3B NVFP4": "seedvr2_3b_nvfp4",
    "7B NVFP4": "seedvr2_7b_nvfp4",
    "7B Sharp NVFP4": "seedvr2_7b_sharp_nvfp4",
}
DEFAULT_SEEDVR2_MODEL = "7B INT8"
CQ_IMAGE_MODEL_KEYS = (
    "ltx25_dev_int8",
    "ltx25_distillation_lora",
    "ltx25_cq_image_enhancer",
    "ltx25_text_encoder",
    "ltx25_video_vae",
)
SEEDVR2_UPSCALE_MODEL_KEYS = (
    *SEEDVR2_MODEL_CHOICES.values(),
    "seedvr2_vae",
)
RELAYVSR_MODEL_KEYS = tuple(
    f"relayvsr_{scale}x_{part}" for scale in (2, 4) for part in ("dit", "vae")
)
RECAVSR_MODEL_KEYS = (
    "recavsr_dit",
    "recavsr_prompt",
    "recavsr_flashdecoder",
)
KANDINSKY_VSR_BUNDLE_DIR = "Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
KANDINSKY_VSR_MODEL_KEYS = (
    "kandinsky_vsr_model_index",
    "kandinsky_vsr_scheduler_config",
    "kandinsky_vsr_dit",
    "kandinsky_vsr_dit_config",
    "kandinsky_vsr_vae",
    "kandinsky_vsr_vae_config",
    "kandinsky_vsr_latent_upscaler",
    "kandinsky_vsr_latent_upscaler_config",
)
LAZY_POSTPROCESS_MODEL_KEYS = (
    *RELAYVSR_MODEL_KEYS,
    *RECAVSR_MODEL_KEYS,
    *KANDINSKY_VSR_MODEL_KEYS,
    *SEEDVR2_UPSCALE_MODEL_KEYS,
    "ltx25_pixel_upscaler_x2",
    "ltx25_decompression",
    "ltx25_deblur",
    "ltx25_cq_video_enhancer_v2",
    "ltx25_cq_image_enhancer",
    "ltx25_dev_int8",
    "ltx25_distillation_lora",
    "ltx25_refine_details",
    "ltx25_restore",
    "ltx25_sdr_to_hdr",
    "ltx25_sdr_to_hdr_conditioning",
)
H3_LATENT_UPSCALER_MODEL_CHOICES = {
    "Balanced (BF16)": "h3_latent_upscaler_3d_bf16",
    "Fast (FP16)": "h3_latent_upscaler_3d_fp16",
    "Quality (FP32)": "h3_latent_upscaler_3d_fp32",
}
DEFAULT_H3_LATENT_UPSCALER_MODEL = "Quality (FP32)"
QWEN35_H3_ENCODERS = {
    "Qwen3.5 9B BF16": "moss_image_text_bf16",
    "Qwen3.5 9B INT8 ConvRot": "moss_image_text_int8",
}
QWEN35_H3_FILENAMES = frozenset(MODEL_SPECS[key].local_name for key in QWEN35_H3_ENCODERS.values())
QWEN35_H3_ADAPTER_KEYS = ("qwen35_h3_projection", "qwen35_h3_lora")
H3_TEXT_ENCODER_CHOICES = {
    "NVFP4 / AWQ": "text_encoder",
    "INT8 ConvRot": "text_encoder_int8",
    "BF16": "text_encoder_bf16",
    **QWEN35_H3_ENCODERS,
}
DEFAULT_H3_TEXT_ENCODER_KEY = "text_encoder_int8"
H3_OPTIONAL_TEXT_ENCODER_KEYS = tuple(H3_TEXT_ENCODER_CHOICES.values())
LTX25_MODEL_CHOICES = {
    "INT8 ConvRot": "ltx25_distilled_int8",
    "BF16": "ltx25_distilled",
}
DEFAULT_LTX25_MODEL = "INT8 ConvRot"
LTX25_SHARED_MODEL_KEYS = (
    "ltx25_text_encoder",
    "ltx25_video_vae",
    "ltx25_audio_vae",
)
LTX25_MODEL_KEYS = (
    *LTX25_MODEL_CHOICES.values(),
    *LTX25_SHARED_MODEL_KEYS,
)
LTX25_ICLORA_MODEL_KEYS = (
    "ltx25_iclora_ingredients",
    "ltx25_iclora_in_outpaint",
    "ltx25_iclora_motion_track",
    "ltx25_iclora_union_control",
    "ltx25_iclora_instant_shave",
)
LTX25_OFFICIAL_WORKFLOW_MODEL_KEYS = (
    "ltx25_video_vae_full",
    "ltx25_text_enhancer",
    "ltx25_duration_head",
    "ltx25_spatial_upscaler",
    "ltx25_temporal_upscaler",
    *LTX25_ICLORA_MODEL_KEYS,
)
MUSIC3_MODEL_CHOICES = {
    "INT8 ConvRot (lower VRAM)": "music3_dit_int8",
    "FP16": "music3_dit_fp16",
}
DEFAULT_MUSIC3_MODEL = "INT8 ConvRot (lower VRAM)"
MUSIC3_SHARED_MODEL_KEYS = ("music3_text_encoder", "music3_vae")
MUSIC3_MODEL_KEYS = (*MUSIC3_MODEL_CHOICES.values(), *MUSIC3_SHARED_MODEL_KEYS)
YUE2_MODEL_CHOICES = {
    "INT8 ConvRot (lower VRAM)": "yue2_int8",
    "BF16": "yue2_bf16",
}
DEFAULT_YUE2_MODEL = "INT8 ConvRot (lower VRAM)"
YUE2_MODEL_KEYS = tuple(YUE2_MODEL_CHOICES.values())
QWEN_IMAGE21_MODEL_CHOICES = {
    "INT8 ConvRot (lower VRAM)": "qwen_image21_dit_int8",
    "BF16": "qwen_image21_dit_bf16",
}
DEFAULT_QWEN_IMAGE21_MODEL = "BF16"
QWEN_IMAGE21_TEXT_ENCODER_CHOICES = {
    "INT8 ConvRot (recommended)": "qwen_image21_text_int8",
    "W4A8 (lowest VRAM)": "qwen_image21_text_w4a8",
    "BF16": "qwen_image21_text_bf16",
}
DEFAULT_QWEN_IMAGE21_TEXT_ENCODER = "BF16"
QWEN_IMAGE21_OFFICIAL_TURBO = "Official Turbo (8-step)"
QWEN_IMAGE21_LIGHTNING = "LightX2V Lightning (4-step)"
QWEN_IMAGE21_LIGHTNING_6STEP = "LightX2V Lightning (6-step, community)"
QWEN_IMAGE21_PRUNA_MODES = {
    "Pruna v0.2 (6-step)": ("qwen_image21_pruna_v02_lora", 6),
    "Pruna v0.2 Upsampled (6-step)": ("qwen_image21_pruna_v02_upsampled_lora", 6),
    "Pruna v0.1 (5-step)": ("qwen_image21_pruna_v01_5_lora", 5),
    "Pruna v0.1 (8-step)": ("qwen_image21_pruna_v01_8_lora", 8),
}
QWEN_IMAGE21_TURBO_MODES = {
    QWEN_IMAGE21_OFFICIAL_TURBO: ("qwen_image21_official_turbo_lora", 8),
    QWEN_IMAGE21_LIGHTNING: ("qwen_image21_lightning_lora", 4),
    QWEN_IMAGE21_LIGHTNING_6STEP: ("qwen_image21_lightning_lora", 6),
    **QWEN_IMAGE21_PRUNA_MODES,
    "Viggle Turbo v0.2.1 (6-step)": ("qwen_image21_viggle_v02_lora", 6),
    "Viggle Turbo v0.3 (6-step)": ("qwen_image21_viggle_v03_lora", 6),
    "Viggle Turbo v0.3 (9-step)": ("qwen_image21_viggle_v03_lora", 9),
}

def qwen_image21_reference_limit(variant: str) -> int:
    """Combined-edit limit shared by request validation and composer guidance."""
    unrestricted = {"Off", QWEN_IMAGE21_OFFICIAL_TURBO, QWEN_IMAGE21_LIGHTNING,
                    QWEN_IMAGE21_LIGHTNING_6STEP, *QWEN_IMAGE21_PRUNA_MODES}
    return 3 if variant in QWEN_IMAGE21_TURBO_MODES and variant not in unrestricted else 10


QWEN_IMAGE21_PROMPT_ENHANCERS = {
    "INT8 ConvRot": ("qwen_image21_pe_t2i_int8", "qwen_image21_pe_i2i_int8"),
    "W4A8 (lower VRAM)": ("qwen_image21_pe_t2i_w4a8", "qwen_image21_pe_i2i_w4a8"),
}
QWEN_IMAGE21_MODEL_KEYS = (
    *(key for pair in QWEN_IMAGE21_PROMPT_ENHANCERS.values() for key in pair),
    *QWEN_IMAGE21_MODEL_CHOICES.values(),
    *QWEN_IMAGE21_TEXT_ENCODER_CHOICES.values(),
    "qwen_image21_vae",
    "qwen_image21_official_turbo_lora",
    "qwen_image21_lightning_lora",
    "qwen_image21_pruna_v02_lora",
    "qwen_image21_pruna_v02_upsampled_lora",
    "qwen_image21_pruna_v01_5_lora",
    "qwen_image21_pruna_v01_8_lora",
    "qwen_image21_viggle_v02_lora",
    "qwen_image21_viggle_v03_lora",
)
FLUX3_BASE_MODEL_CHOICES = {"Base BF16": "flux3_base_bf16", "Base INT8 ConvRot": "flux3_base_int8",
                            "Base NVFP4 (Blackwell)": "flux3_base_nvfp4"}
FLUX3_MODEL_CHOICES = {"NVFP4 (Blackwell)": "flux3_nvfp4", "BF16": "flux3_bf16",
                       "INT8 ConvRot (lower VRAM)": "flux3_int8", **FLUX3_BASE_MODEL_CHOICES}
FLUX3_UPSAMPLER_CHOICES = {"INT8 ConvRot": "flux3_upsampler", "W4A8 (lower VRAM)": "flux3_upsampler_w4a8"}
DEFAULT_FLUX3_UPSAMPLER = "INT8 ConvRot"
FLUX3_MODEL_KEYS = (*FLUX3_MODEL_CHOICES.values(), "flux3_text_encoder", "flux3_vae", *FLUX3_UPSAMPLER_CHOICES.values())
MOSS_IMAGE_SFT_BF16 = "BF16"
MOSS_IMAGE_SFT_INT8 = "INT8 ConvRot (lower VRAM)"
MOSS_IMAGE_MODEL_CHOICES = {
    MOSS_IMAGE_SFT_BF16: "moss_image_sft_bf16", MOSS_IMAGE_SFT_INT8: "moss_image_sft_int8",
    "Base BF16": "moss_image_base_bf16", "Base INT8 ConvRot (lower VRAM)": "moss_image_base_int8",
}
DEFAULT_MOSS_IMAGE_MODEL = MOSS_IMAGE_SFT_INT8
MOSS_IMAGE_VAE_FULL = "Full FLUX.2 VAE"
MOSS_IMAGE_VAE_SMALL = "Small FLUX.2 VAE (faster decode)"
MOSS_IMAGE_VAE_CHOICES = {MOSS_IMAGE_VAE_FULL: "flux3_vae", MOSS_IMAGE_VAE_SMALL: "moss_image_vae"}
DEFAULT_MOSS_IMAGE_VAE = MOSS_IMAGE_VAE_SMALL
MOSS_IMAGE_TEXT_ENCODER_CHOICES = {
    "INT8 ConvRot (recommended)": "moss_image_text_int8",
    "W4A8 (lowest VRAM)": "moss_image_text_w4a8",
    "BF16": "moss_image_text_bf16",
}
DEFAULT_MOSS_IMAGE_TEXT_ENCODER = "INT8 ConvRot (recommended)"
MOSS_IMAGE_DMD_8STEP = "Lodestones DMD (8-step)"
MOSS_IMAGE_4STEP_V2 = "akhaliq DMD v2.0 (4-step)"
# Turbo label -> (LoRA model key, ((max output pixels or None, required steps), ...)).
# The 4-step anchors cover about 1024x1024; larger canvases need 6 or 8 steps.
MOSS_IMAGE_TURBO_MODES = {
    MOSS_IMAGE_DMD_8STEP: ("moss_image_dmd_8step_lora", ((None, 8),)),
    MOSS_IMAGE_4STEP_V2: ("moss_image_4step_v2_lora", ((1024 * 1024, 4), (1536 * 1024, 6), (None, 8))),
}


def moss_image_turbo_steps(variant, width, height):
    """Step count a Turbo LoRA was distilled for at this output size."""
    for max_pixels, steps in MOSS_IMAGE_TURBO_MODES[variant][1]:
        if max_pixels is None or int(width) * int(height) <= max_pixels:
            return steps
MOSS_IMAGE_MODEL_KEYS = (
    *MOSS_IMAGE_MODEL_CHOICES.values(),
    *MOSS_IMAGE_TEXT_ENCODER_CHOICES.values(),
    *MOSS_IMAGE_VAE_CHOICES.values(),
    *dict.fromkeys(key for key, _steps in MOSS_IMAGE_TURBO_MODES.values()),
)
FIBO2_PRECISION_BF16 = "BF16"
FIBO2_PRECISION_INT8 = "INT8 ConvRot (lower VRAM)"
FIBO2_MODEL_CHOICES = {
    "Dev": {FIBO2_PRECISION_BF16: "fibo2_dev_bf16", FIBO2_PRECISION_INT8: "fibo2_dev_int8"},
    "Edit Turbo": {FIBO2_PRECISION_BF16: "fibo2_edit_turbo_bf16", FIBO2_PRECISION_INT8: "fibo2_edit_turbo_int8"},
}
DEFAULT_FIBO2_PRECISION = FIBO2_PRECISION_BF16
# The INT8 encoder fails on image inputs (Comfy-Org/ComfyUI#17231), so edits use BF16.
FIBO2_TEXT_ENCODERS = {"generate": "flux3_text_encoder", "edit": "fibo2_text_bf16"}
FIBO2_MODEL_KEYS = (
    *(key for weights in FIBO2_MODEL_CHOICES.values() for key in weights.values()),
    *FIBO2_TEXT_ENCODERS.values(), "flux3_vae",
)
MING_IMAGE_MODEL_BF16 = "BF16"
MING_IMAGE_MODEL_INT8 = "INT8 ConvRot (lower VRAM)"
MING_IMAGE_MODEL_CHOICES = {
    MING_IMAGE_MODEL_BF16: "ming_image_02_bf16",
    MING_IMAGE_MODEL_INT8: "ming_image_02_int8",
}
DEFAULT_MING_IMAGE_MODEL = MING_IMAGE_MODEL_BF16
MING_IMAGE_TEXT_ENCODER_CHOICES = {
    "INT8 ConvRot (recommended)": "ming_image_02_text_int8",
    "W4A8 (lower VRAM)": "ming_image_02_text_w4a8",
}
DEFAULT_MING_IMAGE_TEXT_ENCODER = "INT8 ConvRot (recommended)"
MING_IMAGE_MODEL_KEYS = (
    *MING_IMAGE_MODEL_CHOICES.values(),
    *MING_IMAGE_TEXT_ENCODER_CHOICES.values(),
    "ming_image_vae",
)
MING_IMAGE_LAYER_MODEL_KEYS = (
    "ming_image_layer_int8",
    "ming_image_layer_text_int8",
    "ming_image_vae",
)
NEMOTRON_IMAGE_MODEL_INT8 = "INT8 ConvRot (quality)"
NEMOTRON_IMAGE_MODEL_W4A8 = "W4A8 INT8 dense (faster / lower VRAM)"
NEMOTRON_IMAGE_MODEL_CHOICES = {
    NEMOTRON_IMAGE_MODEL_INT8: "nemotron_image_int8",
    NEMOTRON_IMAGE_MODEL_W4A8: "nemotron_image_w4a8_int8dense",
}
DEFAULT_NEMOTRON_IMAGE_MODEL = NEMOTRON_IMAGE_MODEL_INT8
NEMOTRON_IMAGE_MODEL_KEYS = (
    *NEMOTRON_IMAGE_MODEL_CHOICES.values(),
    "nemotron_image_vae",
)
DRAMA3_ASR_CHOICES = {"1.7B (quality)": "drama3_asr", "0.6B (smaller)": "drama3_asr_small"}
DEFAULT_DRAMA3_ASR = "1.7B (quality)"
DRAMA3_ASR_MODEL_KEYS = tuple(DRAMA3_ASR_CHOICES.values())
DRAMA3_COMFY_CODEC_KEY = "drama3_comfy_codec"
DRAMA3_COMFY_MODELS = {
    "drama3_comfy_fp8": "FP8 experts + BF16 (38.6 GB)",
    "drama3_comfy_int8": "INT8 experts + BF16 (38.7 GB)",
    "drama3_comfy_w6a8": "W6A8 experts + BF16 (32.7 GB)",
    "drama3_comfy_w4a8": "W4A8 experts + BF16 (24.6 GB, fastest)",
}
DEFAULT_DRAMA3_COMFY_MODEL = "drama3_comfy_fp8"
DRAMA3_COMFY_MODEL_KEYS = (
    DRAMA3_COMFY_CODEC_KEY,
    *DRAMA3_COMFY_MODELS,
)
BREEZE_TTS2_COMFY_CODEC_KEY = "breeze_tts2_codec"
BREEZE_TTS2_COMFY_MODELS = {
    "breeze_tts2_int8_hybrid": "INT8 Hybrid + BF16 decoder (~5.5 GB, recommended)",
    "breeze_tts2_bf16": "BF16 combined (~7.5 GB, best quality)",
    "breeze_tts2_int8_convrot": "INT8 ConvRot all linears (~5.2 GB, smallest)",
}
BREEZE_TTS2_COMFY_LOADER_LABELS = {
    "breeze_tts2_int8_hybrid": "int8 hybrid (recommended)",
    "breeze_tts2_bf16": "bf16 (best quality)",
    "breeze_tts2_int8_convrot": "int8 (smallest, slower)",
}
DEFAULT_BREEZE_TTS2_COMFY_MODEL = "breeze_tts2_int8_hybrid"
BREEZE_TTS2_COMFY_MODEL_KEYS = (
    BREEZE_TTS2_COMFY_CODEC_KEY,
    *BREEZE_TTS2_COMFY_MODELS,
)
SOUNDSTAGE_DEPTH_MODEL_KEYS = {
    "depthpro2-s": "soundstage_depthpro2_s",
    "depthpro2-b": "soundstage_depthpro2_b",
    "depthpro2-l": "soundstage_depthpro2_l",
    "depthpro2-h": "soundstage_depthpro2_h",
}
SOUNDSTAGE_DEPTH_MODEL_LABELS = {
    "depthpro2-s": "Depth Pro 2 Small (~97 MB, fastest)",
    "depthpro2-b": "Depth Pro 2 Base (~386 MB, balanced)",
    "depthpro2-l": "Depth Pro 2 Large (~1.3 GB, sharper edges)",
    "depthpro2-h": "Depth Pro 2 Huge+ (~3.5 GB, max detail)",
}
SOUNDSTAGE_DEPTH_FOCAL_KEY = "soundstage_depthpro2_focal"
DEFAULT_SOUNDSTAGE_DEPTH_MODEL = "depthpro2-s"
TURBO_FUSION_MODEL_KEYS = (
    "turbo_fusion_4step_full_lora",
    "turbo_fusion_8step_full_lora",
)
LAZY_OPTIONAL_MODEL_KEYS = (
    "h3_image_dit", "h3_image_vae", "h3_image_upsampler",
    "ph3_image_lora", "ph3_image_text_encoder", "ph3_image_vae", "ph3_image_upsampler",
    "h3_regenerate_refiner_16",
    "h3_regenerate_refiner_384",
    "face_yolov8m",
    "soundstage_sam31",
    *SOUNDSTAGE_DEPTH_MODEL_KEYS.values(),
    SOUNDSTAGE_DEPTH_FOCAL_KEY,
    "remake_swap_lora",
    "remake_edit_lora",
    *FLUX3_MODEL_KEYS,
    *MOSS_IMAGE_MODEL_KEYS,
    *FIBO2_MODEL_KEYS,
    *MING_IMAGE_MODEL_KEYS,
    "ming_image_layer_int8",
    "ming_image_layer_text_int8",
    *NEMOTRON_IMAGE_MODEL_KEYS,
    *DRAMA3_ASR_MODEL_KEYS,
    *DRAMA3_COMFY_MODEL_KEYS,
    *BREEZE_TTS2_COMFY_MODEL_KEYS,
    "lightvae_encoder",
    "lightvae_decoder",
    "lightvae_decoder_int8",
    "veda_t2va",
    "veda_r2va",
    "semantic_bridge_v1",
    *QWEN35_H3_ADAPTER_KEYS,
    *H3_OPTIONAL_TEXT_ENCODER_KEYS,
    "video_vae_int8",
    "video_vae_lynnreal_int8",
    "video_vae_sol_int8",
    "video_vae_trt_encoder",
    "video_vae_trt_decoder",
    "video_vae_trt_decoder_data",
    "image_vae_500k",
    "pdmd_4step_lora",
    "dmad_4step_lora",
    "pika_flex_fl2va_lora",
    "pika_flex_ref2va_lora",
    "turbo_8step_lora",
    "turbo_8step_ref_lora",
    *TURBO_FUSION_MODEL_KEYS,
    "larry_turbo_lora",
    "h3_latent_upscaler_3d_bf16",
    "h3_latent_upscaler_3d_fp16",
    *LAZY_POSTPROCESS_MODEL_KEYS,
    *LTX25_MODEL_KEYS,
    *LTX25_OFFICIAL_WORKFLOW_MODEL_KEYS,
    *MUSIC3_MODEL_KEYS,
    *YUE2_MODEL_KEYS,
    *QWEN_IMAGE21_MODEL_KEYS,
)
SHARED_MODEL_KEYS = tuple(
    key
    for key in MODEL_SPECS
    if key not in PROFILE_MODEL_KEY_SET and key not in LAZY_OPTIONAL_MODEL_KEYS
)
PRELOAD_MODEL_KEYS = (
    *PRELOAD_PROFILE_MODEL_KEYS,
    # Keep provisioning aligned with the UI's initial Balanced preset.
    "text_encoder_int8",
    "larry_turbo_lora",
    "h3_latent_upscaler_3d_fp32",
    *SHARED_MODEL_KEYS,
)


_MANIFEST_THREAD_LOCK = RLock()
_PATH_THREAD_LOCKS: dict[str, RLock] = {}


@contextmanager
def model_manifest_lock(path: Path):
    """Coordinate installers and UI preparation across threads and processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    # A global thread lock would serialize unrelated model transfers too.
    with _MANIFEST_THREAD_LOCK:
        thread_lock = _PATH_THREAD_LOCKS.setdefault(os.path.normcase(str(lock_path.absolute())), RLock())
    with thread_lock, lock_path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_json(path: Path, default: Any):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.partial")
    try:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def model_manifest_key(spec: ModelSpec) -> str:
    return f"{spec.folder}/{spec.local_name}"


def model_file_matches_manifest(
    root: Path,
    manifest: dict[str, Any],
    spec: ModelSpec,
) -> bool:
    """Return whether a local model matches its recorded source and size."""
    path = Path(root) / spec.folder / spec.local_name
    if not path.is_file():
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size < spec.minimum_size:
        return False

    files = manifest.get("files", {})
    if not isinstance(files, dict):
        return False
    entry = files.get(model_manifest_key(spec), {})
    if not isinstance(entry, dict):
        return False
    recorded_size = entry.get("size")
    return (
        entry.get("repo_id") == spec.repo_id
        and (spec.revision is None or entry.get("repo_revision") == spec.revision)
        # A renamed remote file with the same pinned content can keep its local
        # name and manifest. Unpinned models still require an exact source path.
        and (entry.get("filename") == spec.filename or (
            spec.expected_sha256 is not None
            and entry.get("sha256") == spec.expected_sha256
        ))
        and isinstance(recorded_size, int)
        and recorded_size == size
        and (
            spec.expected_sha256 is None or entry.get("sha256") == spec.expected_sha256
        )
    )


def stale_model_keys(
    *,
    root: Path,
    manifest_path: Path,
    model_keys: Iterable[str],
) -> list[str]:
    """Return selected model keys missing or stale against the local manifest."""
    selected = tuple(model_keys)
    unknown = sorted(set(selected) - set(MODEL_SPECS))
    if unknown:
        raise KeyError("Unknown model keys: " + ", ".join(unknown))
    manifest = read_json(manifest_path, {"files": {}})
    if not isinstance(manifest, dict):
        manifest = {"files": {}}
    return [
        key
        for key in selected
        if not model_file_matches_manifest(root, manifest, MODEL_SPECS[key])
    ]


def metadata_value(value: Any, name: str):
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _fetch_repo(repo_id: str, token: str | None, revision: str = "main"):
    from huggingface_hub import HfApi

    info = HfApi(token=token).model_info(
        repo_id,
        revision=revision,
        files_metadata=True,
    )
    return info.sha, {item.rfilename: item for item in info.siblings}


def _fetch_repositories(
    repo_ids: list[str | tuple[str, str]],
    token: str | None,
    metadata_workers: int,
) -> dict[str | tuple[str, str], tuple[str, dict[str, Any]] | Exception]:
    results: dict[str | tuple[str, str], tuple[str, dict[str, Any]] | Exception] = {}
    workers = max(1, min(metadata_workers, len(repo_ids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for source in repo_ids:
            if isinstance(source, str):
                future = pool.submit(_fetch_repo, source, token)
            else:
                future = pool.submit(_fetch_repo, source[0], token, source[1])
            futures[future] = source
        for future in as_completed(futures):
            repo_id = futures[future]
            try:
                results[repo_id] = future.result()
            except Exception as exc:
                results[repo_id] = exc
    return results


def _plan_model(
    *,
    root: Path,
    manifest: dict[str, Any],
    repo_results: dict[str | tuple[str, str], tuple[str, dict[str, Any]] | Exception],
    key: str,
    spec: ModelSpec,
    log_prefix: str,
) -> dict[str, Any]:
    dest = root / spec.folder / spec.local_name
    manifest_key = model_manifest_key(spec)
    old = manifest.setdefault("files", {}).get(manifest_key, {})

    repo_result = repo_results[(spec.repo_id, spec.revision) if spec.revision else spec.repo_id]
    if isinstance(repo_result, Exception):
        if spec.revision and not model_file_matches_manifest(root, manifest, spec):
            raise RuntimeError(f"Cannot verify pinned model {key}: {repo_result}") from repo_result
        if spec.revision and spec.expected_sha256:
            _verify_pinned_model(dest, spec)
        if dest.is_file() and dest.stat().st_size >= spec.minimum_size:
            print(
                f"{log_prefix} WARNING remote check failed for {key}; "
                f"reusing {dest}: {repo_result}",
                flush=True,
            )
            return {
                "key": key,
                "spec": spec,
                "dest": dest,
                "manifest_key": manifest_key,
                "remote_ok": False,
                "needs_download": False,
            }
        raise RuntimeError(
            f"Cannot check or download {key}: {repo_result}"
        ) from repo_result

    revision, files = repo_result
    if spec.revision and revision != spec.revision:
        raise RuntimeError(f"Unexpected revision for {key}: {revision} != {spec.revision}")
    sibling = files.get(spec.filename)
    if sibling is None:
        raise FileNotFoundError(f"{spec.repo_id}/{spec.filename} is not present")

    lfs = getattr(sibling, "lfs", None)
    sha256 = metadata_value(lfs, "sha256")
    size = getattr(sibling, "size", None) or metadata_value(lfs, "size")
    blob_id = getattr(sibling, "blob_id", None)
    identity = sha256 or blob_id or f"{revision}:{spec.filename}:{size}"
    if spec.expected_sha256 and sha256 != spec.expected_sha256:
        raise RuntimeError(
            f"Unexpected SHA-256 for {spec.repo_id}/{spec.filename}: "
            f"{sha256 or 'missing'} != {spec.expected_sha256}"
        )

    valid = dest.is_file() and dest.stat().st_size >= spec.minimum_size
    size_ok = size is None or (valid and dest.stat().st_size == int(size))
    identity_ok = old.get("remote_identity") == identity and (
        spec.revision is None or model_file_matches_manifest(root, manifest, spec)
    )
    needs_download = not (valid and size_ok and identity_ok)

    if needs_download:
        if not valid:
            reason = "missing"
        elif not old:
            reason = "untracked local file; refreshing once"
        elif not identity_ok:
            reason = "remote file changed"
        else:
            reason = "local size mismatch"
        print(f"{log_prefix} queued {dest.name} ({reason})", flush=True)
    else:
        print(
            f"{log_prefix} up to date {dest.name} ({str(identity)[:16]})",
            flush=True,
        )

    return {
        "key": key,
        "spec": spec,
        "dest": dest,
        "manifest_key": manifest_key,
        "remote_ok": True,
        "revision": revision,
        "sha256": sha256,
        "size": int(size) if size is not None else None,
        "blob_id": blob_id,
        "identity": identity,
        "needs_download": needs_download,
    }


def _remove_hf_cache(
    cached: Path,
    plan: dict[str, Any] | None = None,
    log_prefix: str = "[h3-cache]",
) -> None:
    """Remove redundant Hugging Face cache files and blobs after copying to dest.

    On Linux (e.g. AWS EC2 g4 instance), hf_hub_download creates a symlink in
    snapshots/ pointing to blobs/. On Windows, it creates a copy or hardlink.
    This helper unlinks the snapshot reference and removes its blob only when no
    other snapshot still references it.
    """
    try:
        dest = plan.get("dest") if plan else None
        if not cached.exists() and not cached.is_symlink():
            return
        # Safety guard: never delete the final destination model file
        if dest and (cached.resolve() == dest.resolve() or cached == dest):
            return

        # Only remove a Hub snapshot file. An unexpected download path must not
        # cause us to delete a model supplied directly from another directory.
        snapshot_root = next(
            (parent for parent in cached.parents if parent.name == "snapshots"),
            None,
        )
        if snapshot_root is None or not snapshot_root.parent.name.startswith("models--"):
            return
        repo_dir = snapshot_root.parent

        resolved = None
        try:
            resolved = cached.resolve()
        except OSError:
            pass

        cached_ino = None
        try:
            cached_ino = cached.stat().st_ino
        except OSError:
            pass

        # 1. Unlink the snapshot reference
        try:
            cached.unlink(missing_ok=True)
        except OSError:
            pass

        if repo_dir.is_dir():
            blobs_dir = repo_dir / "blobs"
            if blobs_dir.is_dir():
                blob_candidates = set()
                if resolved is not None and resolved.parent == blobs_dir:
                    blob_candidates.add(resolved)
                if plan:
                    for id_key in ("sha256", "blob_id"):
                        blob_val = plan.get(id_key)
                        if blob_val and isinstance(blob_val, str):
                            blob_file = blobs_dir / blob_val
                            if blob_file.is_file() and cached_ino is not None:
                                try:
                                    if blob_file.stat().st_ino == cached_ino:
                                        blob_candidates.add(blob_file)
                                except OSError:
                                    pass
                if cached_ino is not None:
                    try:
                        for entry in blobs_dir.iterdir():
                            if entry.is_file():
                                try:
                                    if entry.stat().st_ino == cached_ino:
                                        blob_candidates.add(entry)
                                except OSError:
                                    pass
                    except OSError:
                        pass

                snapshots_dir = repo_dir / "snapshots"
                for blob_file in blob_candidates:
                    try:
                        # Hard links still in use have more than one directory entry;
                        # the destination may be one of them (_download_model links it).
                        blob_stat = blob_file.stat()
                        own_links = 1
                        try:
                            dest_stat = dest.stat() if dest else None
                        except OSError:
                            dest_stat = None
                        if dest_stat and (dest_stat.st_dev, dest_stat.st_ino) == (blob_stat.st_dev, blob_stat.st_ino):
                            own_links = 2
                        if blob_stat.st_nlink > own_links:
                            continue
                        # Symlinks do not increase st_nlink; check every snapshot.
                        if snapshots_dir.is_dir() and any(
                            snapshot.is_symlink() and snapshot.resolve() == blob_file
                            for snapshot in snapshots_dir.rglob("*")
                        ):
                            continue
                        blob_file.unlink(missing_ok=True)
                    except OSError:
                        pass

            # 4. Clean up empty parent directories up to repo_dir
            curr = cached.parent
            while curr != repo_dir and curr != curr.parent:
                try:
                    if curr.is_dir() and not any(curr.iterdir()):
                        curr.rmdir()
                    else:
                        break
                except OSError:
                    break
                curr = curr.parent

            # Clean up empty cache directories. Refs and negative lookup entries
            # are useful only while a snapshot or blob remains in this repository.
            for sub_name in ("snapshots", "blobs", "refs"):
                sub_path = repo_dir / sub_name
                try:
                    if sub_name == "refs" and not any(
                        (repo_dir / name).exists() for name in ("snapshots", "blobs")
                    ):
                        shutil.rmtree(sub_path)
                    if sub_path.is_dir() and not any(sub_path.iterdir()):
                        sub_path.rmdir()
                except OSError:
                    pass

            if not any((repo_dir / name).exists() for name in ("snapshots", "blobs")):
                shutil.rmtree(repo_dir / ".no_exist", ignore_errors=True)

            locks_path = repo_dir / ".locks"
            try:
                if locks_path.is_dir():
                    for lock_file in locks_path.iterdir():
                        if lock_file.is_file() and lock_file.stat().st_size == 0:
                            try:
                                lock_file.unlink(missing_ok=True)
                            except OSError:
                                pass
                    if not any(locks_path.iterdir()):
                        locks_path.rmdir()
            except OSError:
                pass

            try:
                if repo_dir.is_dir() and not any(repo_dir.iterdir()):
                    repo_dir.rmdir()
            except OSError:
                pass
    except Exception as exc:
        print(
            f"{log_prefix} note: cache cleanup skipped for {cached.name}: {exc}",
            flush=True,
        )


def prune_hf_cache(
    repo_ids: Iterable[str] | None = None,
    log_prefix: str = "[h3-cache]",
) -> int:
    """Free disk space by deleting cached Hugging Face revisions and duplicate blobs.

    Scans Hugging Face hub cache for repositories managed by MiniMax H3.
    Since models are copied to ComfyUI/models/<folder>/, hub cache entries
    are duplicates that consume disk space (crucial for 237GB g4 instances).
    """
    total_freed = 0
    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return 0

    cache_dir = Path(HF_HUB_CACHE).expanduser().resolve()
    if not cache_dir.exists() or not cache_dir.is_dir():
        return 0

    if repo_ids is None:
        target_repos = {spec.repo_id for spec in MODEL_SPECS.values()}
    else:
        target_repos = set(repo_ids)

    # 1. First attempt programmatic revision deletion via scan_cache_dir
    try:
        cache_info = scan_cache_dir(cache_dir=cache_dir)
        revisions_to_delete = []
        for repo in cache_info.repos:
            if repo.repo_id in target_repos:
                for rev in repo.revisions:
                    revisions_to_delete.append(rev.commit_hash)
        if revisions_to_delete:
            strategy = cache_info.delete_revisions(*revisions_to_delete)
            freed = strategy.expected_freed_size
            strategy.execute()
            total_freed += freed
            print(
                f"{log_prefix} pruned {len(revisions_to_delete)} cached HF revision(s), "
                f"freed {strategy.expected_freed_size_str}",
                flush=True,
            )
    except Exception:
        # scan_cache_dir can raise if cache contains corrupted files; continue with direct cleanup
        pass

    # 2. Direct cleanup of any remaining repo cache directories for target repos
    for repo_id in target_repos:
        folder_name = f"models--{repo_id.replace('/', '--')}"
        repo_path = cache_dir / folder_name
        if repo_path.is_dir():
            try:
                for root_dir, _, files in os.walk(repo_path):
                    for f in files:
                        try:
                            fp = Path(root_dir) / f
                            if fp.is_file() and not fp.is_symlink():
                                total_freed += fp.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(repo_path, ignore_errors=True)
            except OSError:
                pass

    return total_freed


def _verify_pinned_model(path: Path, spec: ModelSpec) -> None:
    if spec.revision and spec.expected_sha256:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != spec.expected_sha256:
            raise RuntimeError(f"Downloaded SHA-256 mismatch for {spec.filename}: {actual} != {spec.expected_sha256}")


# Keeping checkpoints in RAM (Colab's notebook sets H3_RAM_MODELS_DIR to a tmpfs folder):
# a file downloads there and its ComfyUI path becomes a symlink to it, so the bytes never
# touch the disk. Colab's disk writes about 340 MB/s and lets only ~2% of RAM wait to be
# written, so tens of gigabytes on disk stall every other writer, setup included. Files go
# to RAM only while this much system RAM and tmpfs space would stay free; otherwise to disk.
RAM_MODELS_ENV = "H3_RAM_MODELS_DIR"
RAM_HEADROOM_BYTES = 32 * 1024**3
RAM_DIR_HEADROOM_BYTES = 8 * 1024**3
# Qwen Image 2.1 checkpoints always use RAM when it is enabled; route_to_ram adds others
# (h3_prepare: the defaults it preloads).
_RAM_KEY_PREFIXES = ("qwen_image21_",)
_ram_keys: set[str] = set()
_ram_lock = RLock()
_ram_reserved = 0


def route_to_ram(keys: Iterable[str]) -> None:
    """Download these model keys into RAM too, when H3_RAM_MODELS_DIR is set and has room."""
    _ram_keys.update(keys)


def ram_models_dir() -> Path | None:
    configured = os.environ.get(RAM_MODELS_ENV, "").strip()
    return Path(configured) if configured else None


def _available_memory() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _reserve_ram(plan: dict[str, Any]) -> Path | None:
    """The RAM folder for this download with its size reserved, or None to use the disk.

    Reservations count downloads still in flight, so parallel workers cannot all claim
    the same free space; release with _release_ram once the file is complete.
    """
    key = plan["key"]
    if not (key in _ram_keys or key.startswith(_RAM_KEY_PREFIXES)):
        return None
    size = plan.get("size")
    root = ram_models_dir()
    if root is not None and isinstance(size, int) and size > 0 and "spec" in plan:
        # Partial cache bytes already occupy RAM; reserve only what is left.
        cache = _model_download_cache(root, plan)
        try:
            remaining = max(1, size - _directory_bytes(cache))
        except OSError:
            return None
        plan["ram_reserved_bytes"] = remaining
        return reserve_ram_bytes(remaining)
    return reserve_ram_bytes(size)


def reserve_ram_bytes(size: int | None) -> Path | None:
    """H3_RAM_MODELS_DIR with ``size`` bytes reserved there, or None when RAM is off or short.

    The headroom counts reservations still downloading (across processes on Linux), so parallel
    downloads cannot all claim the same free space; release with _release_ram.
    """
    global _ram_reserved
    root = ram_models_dir()
    if root is None or not isinstance(size, int) or size <= 0:
        return None
    with _ram_lock:
        previous = _ram_reserved
        try:
            root.mkdir(parents=True, exist_ok=True)
            with _shared_ram_reservations(root) as reservations:
                free = shutil.disk_usage(root).free
                reserved = _ram_reserved + sum(
                    value for pid, value in reservations.items() if pid != str(os.getpid()))
                if (free - reserved < size + RAM_DIR_HEADROOM_BYTES
                        or _available_memory() - reserved < size + RAM_HEADROOM_BYTES):
                    return None
                _ram_reserved += size
                reservations[str(os.getpid())] = _ram_reserved
        except OSError:
            _ram_reserved = previous
            return None
        return root


@contextmanager
def _shared_ram_reservations(root: Path | None):
    """Linux tmpfs users in separate processes share the same headroom budget."""
    if root is None or os.name == "nt":
        yield {}
        return
    path = root / ".h3-ram-reservations.json"
    with model_manifest_lock(path):
        saved = read_json(path, {})
        live = {pid: size for pid, size in saved.items()
                if pid.isdecimal() and isinstance(size, int) and size >= 0
                and Path(f"/proc/{pid}").exists()} if isinstance(saved, dict) else {}
        try:
            yield live
        finally:
            write_json_atomic(path, live)


def _release_ram(size: int) -> None:
    global _ram_reserved
    with _ram_lock:
        _ram_reserved = max(0, _ram_reserved - size)
        try:
            with _shared_ram_reservations(ram_models_dir()) as reservations:
                reservations[str(os.getpid())] = _ram_reserved
        except OSError:
            # A missing/full tmpfs must not mask the original transfer failure.
            pass


def hub_snapshot_bytes(repo_id: str, revision: str | None = None, token: str | None = None) -> int | None:
    """A whole repository snapshot's size from the Hub, or None when it cannot be read."""
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=resolve_hf_token(token)).model_info(repo_id, revision=revision, files_metadata=True)
        return sum(int(sibling.size or 0) for sibling in info.siblings) or None
    except Exception:
        return None


@contextmanager
def ram_directory(target: Path, size: int | None, *, log=print, new: bool = True):
    """Let a whole-folder download (snapshot_download into ``target``) land in RAM.

    With room for ``size`` bytes (and ``new``), ``target`` becomes a symlink to a folder
    under H3_RAM_MODELS_DIR for the download inside the block; otherwise it stays (or is
    left to become) a normal folder on disk. A RAM download from earlier in this runtime
    resumes there while RAM still has room for the rest, else its partial files are
    dropped and it starts again on disk. A link left dangling by an ended runtime is
    removed either way, so the download starts clean. Yields whether RAM is used.
    """
    target = Path(target)
    if target.is_symlink() and not target.exists():
        target.unlink()
    if target.is_symlink():  # already in RAM from earlier in this runtime
        folder = target.resolve()
        have = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
        remaining = max(0, size - have) if isinstance(size, int) else 0
        if not remaining:  # complete, or the size is unknown
            yield True
            return
        if reserve_ram_bytes(remaining) is not None:
            try:
                yield True
            finally:
                _release_ram(remaining)
            return
        log(f"[colab-ram] {target.name}: not enough free RAM to finish; downloading to disk")
        target.unlink()
        shutil.rmtree(folder, ignore_errors=True)
    if not new or target.exists() or ram_models_dir() is None:  # a disk copy, perhaps partial, keeps resuming there
        yield False
        return
    root = reserve_ram_bytes(size)
    if root is None:
        log(f"[colab-ram] {target.name}: not enough free RAM; downloading to disk")
        yield False
        return
    try:
        ram_folder = root / target.parent.name / target.name
        ram_folder.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(ram_folder, target_is_directory=True)
        log(f"[colab-ram] {target.name} downloads into RAM: {ram_folder}")
        yield True
    finally:
        _release_ram(size)


def _model_download_cache(root: Path, plan: dict[str, Any]) -> Path:
    """Private, resumable cache shared only by requests for this exact source.

    Grouped by destination, so a transfer can find ones its source has superseded.
    """
    spec = plan["spec"]
    dest = str(plan["dest"].absolute())
    source = json.dumps([spec.repo_id, spec.filename, plan["revision"], plan.get("identity")],
                        separators=(",", ":"))
    return (root / ".hf-download-cache" / hashlib.sha256(dest.encode()).hexdigest()
            / hashlib.sha256(source.encode()).hexdigest())


def _clear_download_caches(cache: Path) -> None:
    """Drop every transfer for ``cache``'s destination; callers hold its lock."""
    shutil.rmtree(cache.parent, ignore_errors=True)


def _drop_superseded_caches(cache: Path) -> None:
    """A changed source can never resume these bytes; only this cache remains useful."""
    if cache.parent.is_dir():
        for sibling in cache.parent.iterdir():
            if sibling != cache:
                shutil.rmtree(sibling, ignore_errors=True)


def _directory_bytes(path: Path) -> int:
    """Count allocated bytes once (Hub snapshots may link to their blobs)."""
    total = 0
    seen = set()
    for item in path.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        stat = item.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in seen:
            seen.add(identity)
            total += getattr(stat, "st_blocks", (stat.st_size + 511) // 512) * 512
    return total


def _download_to_ram(plan: dict[str, Any], token: str | None, log_prefix: str, root: Path) -> str:
    """Download into RAM and point the ComfyUI path at it; the bytes never reach the disk."""
    from huggingface_hub import hf_hub_download

    spec: ModelSpec = plan["spec"]
    logical_dest: Path = plan["dest"]
    ram_dest = root / spec.folder / spec.local_name
    # A private Hub cache per download, also in RAM: parallel workers never share
    # (or remove) each other's snapshot folders.
    cache_dir = _model_download_cache(root, plan)
    temporary_model = ram_dest.with_name(ram_dest.name + ".partial")
    temporary_link = logical_dest.with_name(logical_dest.name + ".ram-link-partial")
    print(f"{log_prefix} downloading {logical_dest.name} into RAM", flush=True)
    try:
        cached = Path(hf_hub_download(repo_id=spec.repo_id, filename=spec.filename,
                                      revision=plan["revision"], token=token, cache_dir=str(cache_dir)))
        try:
            if cached.stat().st_size != plan["size"]:
                raise RuntimeError(f"Downloaded size mismatch for {spec.filename}: "
                                   f"{cached.stat().st_size} != {plan['size']}")
            _verify_pinned_model(cached, spec)
        except Exception:
            # A completed but invalid blob cannot be resumed; let the retry
            # fetch it again rather than repeatedly returning the bad cache hit.
            _clear_download_caches(cache_dir)
            raise
        ram_dest.parent.mkdir(parents=True, exist_ok=True)
        logical_dest.parent.mkdir(parents=True, exist_ok=True)
        temporary_model.unlink(missing_ok=True)
        os.link(cached.resolve(), temporary_model)
        os.replace(temporary_model, ram_dest)
        temporary_link.unlink(missing_ok=True)
        temporary_link.symlink_to(ram_dest)
        os.replace(temporary_link, logical_dest)
        plan["cached_path"] = cached  # The caller's later cache cleanup becomes a no-op.
        # Preserve incomplete Hub transfers on failure, including interruption.
        _clear_download_caches(cache_dir)
        print(f"{log_prefix} ready {logical_dest.name} (in RAM: {ram_dest})", flush=True)
        return plan["key"]
    finally:
        temporary_model.unlink(missing_ok=True)
        temporary_link.unlink(missing_ok=True)


def _shared_hub_file(plan: dict[str, Any], token: str | None) -> Path | None:
    """A complete, valid copy already in the shared Hub cache; never touches the network."""
    from huggingface_hub import hf_hub_download

    spec: ModelSpec = plan["spec"]
    try:
        cached = Path(hf_hub_download(repo_id=spec.repo_id, filename=spec.filename, revision=plan["revision"],
                                      token=token, local_files_only=True))
        if plan["size"] is not None and cached.stat().st_size != plan["size"]:
            return None
        _verify_pinned_model(cached, spec)
    except Exception:
        # A miss, a pruned entry or a bad copy all just mean downloading it.
        return None
    return cached


def _download_model(
    plan: dict[str, Any],
    token: str | None,
    log_prefix: str,
    cleanup_cache: bool = True,
) -> str:
    from huggingface_hub import hf_hub_download

    spec: ModelSpec = plan["spec"]
    dest: Path = plan["dest"]
    root = ram_models_dir()
    ram_cache = _model_download_cache(root, plan) if root is not None else None
    # Before reserving, so superseded partial bytes do not count against headroom.
    for cache in (ram_cache, plan.get("cache_dir")):
        if cache is not None:
            _drop_superseded_caches(cache)
    ram_root = _reserve_ram(plan)
    if ram_root is not None:
        try:
            return _download_to_ram(plan, token, log_prefix, ram_root)
        finally:
            _release_ram(plan.get("ram_reserved_bytes", plan["size"]))
    if root is not None and (plan["key"] in _ram_keys or plan["key"].startswith(_RAM_KEY_PREFIXES)):
        print(f"{log_prefix} {dest.name}: not enough free RAM; downloading to disk", flush=True)
    # A RAM copy an earlier download left behind; the disk file replaces its link below.
    stale_ram = dest.resolve() if dest.is_symlink() else None
    print(f"{log_prefix} downloading {dest.name}", flush=True)

    cached = _shared_hub_file(plan, token) if "cache_dir" in plan else None
    if cached is None:
        cached = Path(
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=spec.filename,
                revision=plan["revision"],
                token=token,
                **({"cache_dir": str(plan["cache_dir"])} if "cache_dir" in plan else {}),
            )
        )
        expected = plan["size"]
        try:
            if expected is not None and cached.stat().st_size != expected:
                raise RuntimeError(
                    f"Downloaded size mismatch for {spec.filename}: "
                    f"{cached.stat().st_size} != {expected}"
                )
            _verify_pinned_model(cached, spec)
        except Exception:
            # A private cache would return this bad blob to every retry, and
            # prune_hf_cache cannot reach it. Never touch the shared Hub cache here.
            if "cache_dir" in plan:
                _clear_download_caches(plan["cache_dir"])
            raise

    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.unlink(missing_ok=True)
        try:
            # Share the cached blob's bytes; removing the cache entry then frees
            # nothing but the link, so a multi-gigabyte file is written only once.
            os.link(cached.resolve(), tmp)
        except OSError:
            shutil.copy2(cached, tmp)  # another filesystem, or no hard links
        if tmp.stat().st_size != cached.stat().st_size:
            raise RuntimeError(f"Copied size mismatch for {spec.filename}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    if stale_ram is not None and root is not None and stale_ram.is_relative_to(root.resolve()):
        stale_ram.unlink(missing_ok=True)
    if ram_cache is not None:
        # A partial RAM transfer that this disk copy replaced would never resume.
        _clear_download_caches(ram_cache)
    # Concurrent downloads from this repository may still be creating snapshot
    # links. The batch caller defers cleanup until every worker has finished.
    plan["cached_path"] = cached
    if cleanup_cache:
        _remove_hf_cache(cached, plan=plan, log_prefix=log_prefix)
    print(f"{log_prefix} ready {dest.name}", flush=True)
    return plan["key"]


def _profile_config(profile: str) -> dict[str, str]:
    fl2va_key, ref2va_key = PROFILE_MODEL_KEYS[profile]
    fl2va = MODEL_SPECS[fl2va_key]
    ref2va = MODEL_SPECS[ref2va_key]
    return {
        "label": PROFILE_LABELS[profile],
        "fl2va": fl2va.local_name,
        "ref2va": ref2va.local_name,
        "fl2va_source": fl2va.source,
        "ref2va_source": ref2va.source,
    }


def _build_config(manifest_name: str) -> dict[str, Any]:
    text = MODEL_SPECS[DEFAULT_H3_TEXT_ENCODER_KEY]
    video_vae = MODEL_SPECS["video_vae"]
    video_vae_int8 = MODEL_SPECS["video_vae_int8"]
    video_vae_trt_encoder = MODEL_SPECS["video_vae_trt_encoder"]
    video_vae_trt_decoder = MODEL_SPECS["video_vae_trt_decoder"]
    image_vae_500k = MODEL_SPECS["image_vae_500k"]
    audio_vae = MODEL_SPECS["audio_vae"]
    turbo_lora = MODEL_SPECS["turbo_lora"]
    turbo_ref_lora = MODEL_SPECS["turbo_ref_lora"]
    turbo_8step_lora = MODEL_SPECS["turbo_8step_lora"]
    turbo_8step_ref_lora = MODEL_SPECS["turbo_8step_ref_lora"]
    larry_turbo_lora = MODEL_SPECS["larry_turbo_lora"]
    seedvr2_vae = MODEL_SPECS["seedvr2_vae"]
    seedvr2_models = {
        label: MODEL_SPECS[key].local_name
        for label, key in SEEDVR2_MODEL_CHOICES.items()
    }

    return {
        "schema_version": 21,
        "default_profile": "speed",
        "profiles": {
            profile: _profile_config(profile) for profile in PROFILE_MODEL_KEYS
        },
        "text_encoder": text.local_name,
        "text_encoders": {
            label: MODEL_SPECS[key].local_name
            for label, key in H3_TEXT_ENCODER_CHOICES.items()
        },
        "video_vae": video_vae.local_name,
        "video_vae_sol_int8": MODEL_SPECS["video_vae_sol_int8"].local_name,
        "video_vae_sol_int8_source": MODEL_SPECS["video_vae_sol_int8"].source,
        "video_vae_int8": video_vae_int8.local_name,
        "video_vae_int8_source": video_vae_int8.source,
        "video_vae_lynnreal_int8": MODEL_SPECS["video_vae_lynnreal_int8"].local_name,
        "video_vae_lynnreal_int8_source": MODEL_SPECS["video_vae_lynnreal_int8"].source,
        "video_vae_trt_encoder": video_vae_trt_encoder.local_name,
        "video_vae_trt_decoder": video_vae_trt_decoder.local_name,
        "video_vae_trt_source": video_vae_trt_encoder.source,
        "image_vae_500k": image_vae_500k.local_name,
        "image_vae_500k_source": image_vae_500k.source,
        "audio_vae": audio_vae.local_name,
        "turbo_lora": turbo_lora.local_name,
        "turbo_source": turbo_lora.source,
        "turbo_ref_lora": turbo_ref_lora.local_name,
        "turbo_ref_source": turbo_ref_lora.source,
        "turbo_8step_lora": turbo_8step_lora.local_name,
        "turbo_8step_source": turbo_8step_lora.source,
        "turbo_8step_ref_lora": turbo_8step_ref_lora.local_name,
        "turbo_8step_ref_source": turbo_8step_ref_lora.source,
        "pdmd_4step_lora": MODEL_SPECS["pdmd_4step_lora"].local_name,
        "dmad_4step_lora": MODEL_SPECS["dmad_4step_lora"].local_name,
        "pika_flex_fl2va_lora": MODEL_SPECS["pika_flex_fl2va_lora"].local_name,
        "pika_flex_ref2va_lora": MODEL_SPECS["pika_flex_ref2va_lora"].local_name,
        **{key: MODEL_SPECS[key].local_name for key in TURBO_FUSION_MODEL_KEYS},
        "larry_turbo_lora": larry_turbo_lora.local_name,
        "larry_turbo_source": larry_turbo_lora.source,
        # Larry's FL2VA-trained LoRA is also exposed for experimental Ref2VA.
        "larry_turbo_ref_lora": larry_turbo_lora.local_name,
        "larry_turbo_ref_source": larry_turbo_lora.source,
        # Retain the original fields for compatibility with older app code.
        "seedvr2_dit": seedvr2_models[DEFAULT_SEEDVR2_MODEL],
        "seedvr2_dit_source": MODEL_SPECS[
            SEEDVR2_MODEL_CHOICES[DEFAULT_SEEDVR2_MODEL]
        ].source,
        "seedvr2_models": seedvr2_models,
        "seedvr2_vae": seedvr2_vae.local_name,
        "seedvr2_vae_source": seedvr2_vae.source,
        "ltx25_models": {
            "transformers": {
                label: MODEL_SPECS[key].local_name
                for label, key in LTX25_MODEL_CHOICES.items()
            },
            **{
                key.removeprefix("ltx25_"): MODEL_SPECS[key].local_name
                for key in LTX25_SHARED_MODEL_KEYS
            },
        },
        "turbo_supported_profiles": list(PROFILE_MODEL_KEYS),
        "turbo_supported_modes": ["fl2va", "ref2va"],
        "manifest": manifest_name,
    }


def build_model_config(manifest_name: str) -> dict[str, Any]:
    """Build the runtime catalog without downloading or checking remote files."""
    return _build_config(manifest_name)


def sync_models(
    *,
    root: Path,
    manifest_path: Path,
    token: str | None = None,
    log_prefix: str = "[h3-models]",
    metadata_workers: int = HF_METADATA_WORKERS,
    download_workers: int = HF_DOWNLOAD_WORKERS,
    model_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Refresh selected model files and return the complete model catalog."""
    model_keys = None if model_keys is None else tuple(model_keys)
    if model_keys == ():
        # Only the catalog: no manifest change, so no waiting on a background download's lock.
        return build_model_config(Path(manifest_path).name)
    root = Path(root).resolve()
    manifest_path = Path(manifest_path)
    selected_keys = tuple(dict.fromkeys(MODEL_SPECS if model_keys is None else model_keys))
    unknown = sorted(set(selected_keys) - set(MODEL_SPECS))
    if unknown:
        raise KeyError("Unknown model keys: " + ", ".join(unknown))
    token = resolve_hf_token(token)
    repo_ids = sorted({
        (MODEL_SPECS[key].repo_id, MODEL_SPECS[key].revision)
        if MODEL_SPECS[key].revision else MODEL_SPECS[key].repo_id
        for key in selected_keys
    }, key=str)
    # Network metadata and transfers never hold the manifest lock.
    repo_results = _fetch_repositories(repo_ids, token, metadata_workers)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    def load_manifest():
        manifest = read_json(manifest_path, {"schema_version": 1, "files": {}})
        if not isinstance(manifest, dict):
            manifest = {"schema_version": 1, "files": {}}
        if not isinstance(manifest.get("files"), dict):
            manifest["files"] = {}
        return manifest

    def sync_one(key):
        spec = MODEL_SPECS[key]
        # Lock the destination, not the catalog key: aliases share one transfer.
        dest = root / spec.folder / spec.local_name
        lock_id = hashlib.sha256(os.path.normcase(str(dest.absolute())).encode()).hexdigest()
        with model_manifest_lock(root / ".model-locks" / lock_id):
            with model_manifest_lock(manifest_path):
                manifest = load_manifest()
            plan = _plan_model(root=root, manifest=manifest, repo_results=repo_results,
                               key=key, spec=spec, log_prefix=log_prefix)
            if not plan["remote_ok"]:
                return
            if plan["needs_download"]:
                # A private cache prevents another batch pruning a shared Hub
                # snapshot while this transfer is still using it.
                plan["cache_dir"] = _model_download_cache(root, plan)
                _download_model(plan, token, log_prefix, False)
            entry = {
                "repo_id": spec.repo_id,
                "filename": spec.filename,
                "local_path": plan["manifest_key"],
                "source": spec.source,
                "repo_revision": plan["revision"],
                "blob_id": plan["blob_id"],
                "sha256": plan["sha256"],
                "size": plan["size"] if plan["size"] is not None else dest.stat().st_size,
                "remote_identity": plan["identity"],
            }
            # An up-to-date file needs no lock or write; this destination's lock
            # keeps its entry from changing since it was planned.
            if plan["needs_download"] or manifest["files"].get(plan["manifest_key"]) != entry:
                with model_manifest_lock(manifest_path):
                    # Merge with the latest entries, including unrelated transfers
                    # that completed since planning started.
                    manifest = load_manifest()
                    manifest["files"][plan["manifest_key"]] = entry
                    manifest.update(schema_version=1, repo_id=MODEL_REPO,
                                    checked_at_unix=int(time.time()))
                    write_json_atomic(manifest_path, manifest)
            if plan["needs_download"]:
                _remove_hf_cache(plan["cached_path"], plan=plan, log_prefix=log_prefix)
                _clear_download_caches(plan["cache_dir"])

    workers = max(1, min(download_workers, len(selected_keys)))
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(sync_one, key): key for key in selected_keys}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append((futures[future], exc))
    if failures:
        details = "; ".join(f"{key} ({MODEL_SPECS[key].repo_id}): {exc}" for key, exc in failures)
        raise RuntimeError(f"{len(failures)} model download(s) failed: {details}") from failures[0][1]
    return build_model_config(manifest_path.name)


def validate_config_files(
    root: Path,
    config: dict[str, Any],
    profiles: Iterable[str] = PRELOAD_PROFILES,
) -> list[str]:
    """Return missing/invalid files from the startup preload inventory.

    The default Balanced UI preset preloads the Quality FL2VA checkpoint and
    the official INT8 ConvRot text encoder. Do not validate every file named in
    the complete catalog here, or Modal will fail startup before the on-demand
    downloader can run.
    """
    root = Path(root)
    # ``config`` and ``profiles`` remain accepted for API compatibility with
    # callers from older releases. The source of truth for startup is the same
    # inventory passed to ``sync_models``.
    del config, profiles
    required = [
        (MODEL_SPECS[key].folder, MODEL_SPECS[key].local_name)
        for key in PRELOAD_MODEL_KEYS
    ]

    return [
        f"{folder}/{name}"
        for folder, name in required
        if folder and name
        if (
            not name
            or not (root / folder / name).is_file()
            or (root / folder / name).stat().st_size <= MIN_VALID_MODEL_BYTES
        )
    ]


def selftest() -> None:
    import tempfile
    from unittest.mock import patch

    assert resolve_hf_token("explicit-token") == "explicit-token"
    with patch.dict(os.environ, {"HF_TOKEN": "environment-token"}):
        assert resolve_hf_token() == "environment-token"
    with (
        patch.dict(os.environ, {"HF_TOKEN": ""}),
        patch("huggingface_hub.get_token", return_value="cli-token"),
    ):
        assert resolve_hf_token() == "cli-token"

    assert MODEL_SPECS["text_encoder"].repo_id == TEXT_ENCODER_REPO
    assert MODEL_SPECS["text_encoder"].local_name == (
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    )
    assert set(MODEL_SPECS) == {
        "h3_image_dit", "h3_image_vae", "h3_image_upsampler",
        *RELAYVSR_MODEL_KEYS,
        *RECAVSR_MODEL_KEYS,
        *KANDINSKY_VSR_MODEL_KEYS,
        "ph3_image_lora", "ph3_image_text_encoder", "ph3_image_vae", "ph3_image_upsampler",
        "pika_flex_fl2va_lora", "pika_flex_ref2va_lora",
        *FLUX3_MODEL_KEYS, *MOSS_IMAGE_MODEL_KEYS, *FIBO2_MODEL_KEYS, *MING_IMAGE_MODEL_KEYS, *MING_IMAGE_LAYER_MODEL_KEYS, *NEMOTRON_IMAGE_MODEL_KEYS, *DRAMA3_ASR_MODEL_KEYS, *DRAMA3_COMFY_MODEL_KEYS, *BREEZE_TTS2_COMFY_MODEL_KEYS,
        *(key for pair in QWEN_IMAGE21_PROMPT_ENHANCERS.values() for key in pair),
        "lightvae_encoder", "lightvae_decoder", "lightvae_decoder_int8",
        "veda_t2va",
        "veda_r2va",
        "semantic_bridge_v1",
        "speed_fl2va",
        "speed_ref2va",
        "quality_fl2va",
        "quality_ref2va",
        "original_fl2va",
        "original_ref2va",
        "singularity_fl2va",
        "singularity_ref2va",
        "singularity_v2_fl2va",
        "singularity_v2_ref2va",
        "eros_max_v1_fl2va",
        "eros_max_v1_ref2va",
        "text_encoder",
        "text_encoder_int8",
        "text_encoder_bf16",
        *QWEN35_H3_ADAPTER_KEYS,
        "video_vae",
        "video_vae_int8",
        "video_vae_lynnreal_int8",
        "video_vae_sol_int8",
        "h3_regenerate_refiner_16",
        "h3_regenerate_refiner_384",
        "face_yolov8m",
        "soundstage_sam31",
        *SOUNDSTAGE_DEPTH_MODEL_KEYS.values(),
        SOUNDSTAGE_DEPTH_FOCAL_KEY,
        "remake_swap_lora",
        "remake_edit_lora",
        "video_vae_trt_encoder",
        "video_vae_trt_decoder",
        "video_vae_trt_decoder_data",
        "image_vae_500k",
        "audio_vae",
        "turbo_lora",
        "turbo_ref_lora",
        "turbo_8step_lora",
        "turbo_8step_ref_lora",
        *TURBO_FUSION_MODEL_KEYS,
        "pdmd_4step_lora",
        "dmad_4step_lora",
        "larry_turbo_lora",
        "seedvr2_3b_fp16",
        "seedvr2_3b_nvfp4",
        "seedvr2_3b_int8",
        "seedvr2_7b_fp16",
        "seedvr2_7b_int8",
        "seedvr2_7b_mxfp8",
        "seedvr2_7b_nvfp4",
        "seedvr2_7b_sharp_fp16",
        "seedvr2_7b_sharp_nvfp4",
        "seedvr2_vae",
        "h3_latent_upscaler_3d_bf16",
        "h3_latent_upscaler_3d_fp16",
        "h3_latent_upscaler_3d_fp32",
        "ltx25_distilled",
        "ltx25_distilled_int8",
        "ltx25_text_encoder",
        "ltx25_video_vae",
        "ltx25_audio_vae",
        "ltx25_video_vae_full",
        "ltx25_duration_head",
        "ltx25_text_enhancer",
        "ltx25_spatial_upscaler",
        "ltx25_temporal_upscaler",
        "ltx25_pixel_upscaler_x2",
        "ltx25_decompression",
        "ltx25_deblur",
        "ltx25_cq_video_enhancer_v2",
        "ltx25_cq_image_enhancer",
        "ltx25_dev_int8",
        "ltx25_distillation_lora",
        "ltx25_refine_details",
        "ltx25_restore",
        "ltx25_sdr_to_hdr",
        "ltx25_sdr_to_hdr_conditioning",
        "ltx25_iclora_ingredients",
        "ltx25_iclora_in_outpaint",
        "ltx25_iclora_motion_track",
        "ltx25_iclora_union_control",
        "ltx25_iclora_instant_shave",
        "music3_dit_int8",
        "music3_dit_fp16",
        "music3_text_encoder",
        "music3_vae",
        "yue2_int8",
        "yue2_bf16",
        "qwen_image21_dit_int8",
        "qwen_image21_dit_bf16",
        "qwen_image21_text_int8",
        "qwen_image21_text_w4a8",
        "qwen_image21_text_bf16",
        "qwen_image21_vae",
        "qwen_image21_official_turbo_lora",
        "qwen_image21_lightning_lora",
        "qwen_image21_pruna_v02_lora",
        "qwen_image21_pruna_v02_upsampled_lora",
        "qwen_image21_pruna_v01_5_lora",
        "qwen_image21_pruna_v01_8_lora",
        "qwen_image21_viggle_v02_lora",
        "qwen_image21_viggle_v03_lora",
    }

    cfg = _build_config("manifest.json")
    missing = validate_config_files(Path(tempfile.mkdtemp()), cfg)
    assert "diffusion_models/" + cfg["profiles"]["quality"]["fl2va"] in missing
    assert "speed_fl2va" not in PRELOAD_MODEL_KEYS
    preload_encoder = "text_encoder_int8"
    assert "text_encoders/" + MODEL_SPECS[preload_encoder].local_name in missing
    assert "text_encoders/" + MODEL_SPECS["text_encoder_bf16"].local_name not in missing
    assert "diffusion_models/" + cfg["profiles"]["speed"]["ref2va"] not in missing
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["original"])
    assert "quality_fl2va" in PRELOAD_MODEL_KEYS
    assert PRELOAD_PROFILE_MODEL_KEYS == ("quality_fl2va",)
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["singularity"])
    assert (
        MODEL_SPECS["singularity_fl2va"].local_name
        == MODEL_SPECS["singularity_ref2va"].local_name
    )
    assert "speed_ref2va" not in PRELOAD_MODEL_KEYS
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["singularity_v2"])
    assert (
        MODEL_SPECS["singularity_v2_fl2va"].local_name
        == MODEL_SPECS["singularity_v2_ref2va"].local_name
    )
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(PROFILE_MODEL_KEYS["10eros"])
    assert set(PRELOAD_MODEL_KEYS).isdisjoint(MING_IMAGE_LAYER_MODEL_KEYS)
    assert (
        MODEL_SPECS["eros_max_v1_fl2va"].local_name
        != MODEL_SPECS["eros_max_v1_ref2va"].local_name
    )
    assert MODEL_SPECS["eros_max_v1_fl2va"].repo_id == EROS_MAX_REPO
    assert MODEL_SPECS["eros_max_v1_fl2va"].revision == EROS_MAX_V1_REVISION
    assert is_baked_turbo_profile("10eros") and is_baked_turbo_profile("10Eros v1.0")
    assert not is_baked_turbo_profile("Quality")
    assert set(SEEDVR2_UPSCALE_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert "h3_latent_upscaler_3d_fp32" in PRELOAD_MODEL_KEYS
    assert "h3_latent_upscaler_3d_bf16" not in PRELOAD_MODEL_KEYS
    assert tuple(cfg["profiles"]) == tuple(PROFILE_MODEL_KEYS)
    assert cfg["schema_version"] == 21
    assert cfg["default_profile"] == "speed"
    assert cfg["profiles"]["quality"]["fl2va"] == (
        "minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors"
    )
    assert cfg["profiles"]["original"]["fl2va"] == (
        "minimax_h3_fl2va_pruned_bf16.safetensors"
    )
    assert cfg["text_encoder"] == (
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    )
    assert cfg["text_encoders"] == {
        "NVFP4 / AWQ": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "INT8 ConvRot": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "BF16": "qwen3vl_32b_minimax_h3_bf16.safetensors",
        "Qwen3.5 9B BF16": "qwen3.5_9b_bf16.safetensors",
        "Qwen3.5 9B INT8 ConvRot": "qwen3.5_9b_int8_convrot.safetensors",
    }
    assert (set(H3_OPTIONAL_TEXT_ENCODER_KEYS) - {preload_encoder}).isdisjoint(
        PRELOAD_MODEL_KEYS
    )
    assert preload_encoder in PRELOAD_MODEL_KEYS
    assert cfg["video_vae_int8"] == ("minimax_h3_video_vae_int8_convrot.safetensors")
    assert MODEL_SPECS["video_vae_int8"].repo_id == ORIGINAL_MODEL_REPO
    assert MODEL_SPECS["video_vae_int8"].filename == (
        "vae/minimax_h3_video_vae_int8_convrot.safetensors"
    )
    assert MODEL_SPECS["video_vae_int8"].expected_sha256 == (
        "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e"
    )
    assert "video_vae_int8" not in PRELOAD_MODEL_KEYS
    assert cfg["image_vae_500k"] == ("minimax_h3_single_frame_decoder_500k.safetensors")
    assert "image_vae_500k" not in PRELOAD_MODEL_KEYS
    assert (
        cfg["turbo_lora"]
        == "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    )
    assert cfg["turbo_ref_lora"] == (
        "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    )
    assert (
        cfg["turbo_8step_lora"]
        == "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
    )
    assert cfg["turbo_8step_ref_lora"] == (
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
    )
    assert {"turbo_lora", "turbo_ref_lora"}.issubset(PRELOAD_MODEL_KEYS)
    assert "turbo_8step_lora" not in PRELOAD_MODEL_KEYS
    assert "turbo_8step_ref_lora" not in PRELOAD_MODEL_KEYS
    assert set(TURBO_FUSION_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    for key in TURBO_FUSION_MODEL_KEYS:
        assert cfg[key] == MODEL_SPECS[key].local_name
        assert MODEL_SPECS[key].repo_id == TURBO_FUSION_REPO
        assert MODEL_SPECS[key].revision == TURBO_FUSION_REVISION
    assert cfg["larry_turbo_lora"] == "minimax_h3_turbo_v4_step600_ema.safetensors"
    assert cfg["larry_turbo_ref_lora"] == cfg["larry_turbo_lora"]
    assert "larry_turbo_lora" in PRELOAD_MODEL_KEYS
    h3_upscaler = MODEL_SPECS["h3_latent_upscaler_3d_bf16"]
    assert h3_upscaler.repo_id == H3_LATENT_UPSCALER_REPO
    assert h3_upscaler.folder == "latent_upscale_models"
    assert h3_upscaler.local_name == (
        "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    )
    assert DEFAULT_H3_LATENT_UPSCALER_MODEL == "Quality (FP32)"
    assert {
        label: MODEL_SPECS[key].local_name
        for label, key in H3_LATENT_UPSCALER_MODEL_CHOICES.items()
    } == {
        "Balanced (BF16)": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        "Fast (FP16)": "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
        "Quality (FP32)": "minimax_h3_latent_upscaler_3d_conv_v1_fp32.pth",
    }
    assert cfg["seedvr2_dit"] == "seedvr2_7b_int8_convrot.safetensors"
    assert cfg["seedvr2_models"] == {
        "7B FP16": "seedvr2_7b_fp16.safetensors",
        "7B INT8": "seedvr2_7b_int8_convrot.safetensors",
        "3B FP16": "seedvr2_3b_fp16.safetensors",
        "3B INT8": "seedvr2_3b_int8_convrot.safetensors",
        "7B Sharp FP16": "seedvr2_7b_sharp_fp16.safetensors",
        "7B MXFP8": "seedvr2_7b_mxfp8.safetensors",
        "3B NVFP4": "seedvr2_3b_nvfp4.safetensors",
        "7B NVFP4": "seedvr2_7b_nvfp4.safetensors",
        "7B Sharp NVFP4": "seedvr2_7b_sharp_nvfp4.safetensors",
    }
    assert cfg["seedvr2_vae"] == "seedvr2_ema_vae_fp16.safetensors"
    assert cfg["ltx25_models"] == {
        "transformers": {
            "INT8 ConvRot": (
                "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
            ),
            "BF16": "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        },
        "text_encoder": "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "video_vae": "ltx-2.5-video-vae-conv-bf16.safetensors",
        "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
    }
    assert DEFAULT_LTX25_MODEL == "INT8 ConvRot"
    assert MODEL_SPECS["ltx25_pixel_upscaler_x2"].repo_id == (LTX25_PIXEL_UPSCALER_REPO)
    with tempfile.TemporaryDirectory() as model_temp:
        root = Path(model_temp)
        int8 = MODEL_SPECS["ltx25_distilled_int8"]
        path = root / int8.folder / int8.local_name
        path.parent.mkdir(parents=True)
        with path.open("wb") as handle:
            handle.seek(MIN_VALID_MODEL_BYTES)
            handle.write(b"x")
        manifest = {
            "files": {
                model_manifest_key(int8): {
                    "repo_id": int8.repo_id,
                    "filename": int8.filename,
                    "sha256": int8.expected_sha256,
                    "size": path.stat().st_size,
                }
            }
        }
        assert model_file_matches_manifest(root, manifest, int8)
        manifest["files"][model_manifest_key(int8)]["size"] += 1
        assert not model_file_matches_manifest(root, manifest, int8)
    assert set(LTX25_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert set(MUSIC3_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert set(YUE2_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert DEFAULT_YUE2_MODEL == "INT8 ConvRot (lower VRAM)"
    assert DEFAULT_MUSIC3_MODEL == "INT8 ConvRot (lower VRAM)"
    assert len(LTX25_ICLORA_MODEL_KEYS) == 5
    assert all(MODEL_SPECS[key].folder == "loras" for key in LTX25_ICLORA_MODEL_KEYS)
    assert set(LTX25_OFFICIAL_WORKFLOW_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS)
    assert cfg["turbo_supported_profiles"] == [
        "speed",
        "quality",
        "original",
        "singularity",
        "singularity_v2",
        "10eros",
    ]
    assert cfg["turbo_supported_modes"] == ["fl2va", "ref2va"]
    assert DRAMA3_COMFY_CODEC_KEY == "drama3_comfy_codec"
    assert DEFAULT_DRAMA3_COMFY_MODEL == "drama3_comfy_fp8"
    assert MODEL_SPECS["drama3_comfy_codec"].repo_id == DRAMA3_COMFY_REPO
    assert MODEL_SPECS["drama3_comfy_codec"].revision == DRAMA3_COMFY_REVISION
    assert MODEL_SPECS["drama3_comfy_codec"].folder == "vae"
    for key in DRAMA3_COMFY_MODELS:
        assert MODEL_SPECS[key].repo_id == DRAMA3_COMFY_REPO
        assert MODEL_SPECS[key].revision == DRAMA3_COMFY_REVISION
        assert MODEL_SPECS[key].folder == "diffusion_models"
        assert key in LAZY_OPTIONAL_MODEL_KEYS
    assert DEFAULT_SOUNDSTAGE_DEPTH_MODEL == "depthpro2-s"
    assert SOUNDSTAGE_DEPTH_FOCAL_KEY in LAZY_OPTIONAL_MODEL_KEYS
    for key in SOUNDSTAGE_DEPTH_MODEL_KEYS.values():
        assert MODEL_SPECS[key].folder == "depth_pro_2"
        assert key in LAZY_OPTIONAL_MODEL_KEYS
    print("h3_models selftest OK")


if __name__ == "__main__":
    import sys

    if "--prune-cache" in sys.argv:
        freed = prune_hf_cache()
        print(f"Hugging Face cache pruned ({freed} bytes freed)")
    else:
        selftest()
