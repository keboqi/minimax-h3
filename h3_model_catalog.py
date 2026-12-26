"""Declarative MiniMax H3 model inventory, profile mappings, and runtime config schema.

Shared by local installers, Modal deployments, and runtime model services without
importing Gradio, ComfyUI, or Modal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from h3_gpu import default_text_encoder, is_b300


MODEL_REPO = "lilcheaty/MiniMax-H3-NVFP4"
ORIGINAL_MODEL_REPO = "Comfy-Org/MiniMax-H3"
SINGULARITY_MODEL_REPO = "WarmBloodAban/Minimax-h3_Singularity"
SINGULARITY_V3_MODEL_REPO = "DataifyResearch/Minimax-h3_Singularity_V3"
SINGULARITY_V3_REVISION = "84f681f33ae00fe194b508392da926555b502e95"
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
H3_TEMPORAL_UPSCALER_REPO = "BobMcoy/MinimaxH3_Temporal_Upscaler4x"
H3_TEMPORAL_UPSCALER_REVISION = "1a45812b8598d7225fb18dcf9e7a13def7aff59a"
LTX25_REPO = "Lightricks/LTX-2.5"
LTX25_PIXEL_UPSCALER_REPO = "Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler"
LTX25_CQ_ENHANCER_REPO = "CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs"
MINIMAX_MUSIC3_REPO = "Comfy-Org/MiniMax-Music-3"
YUE2_REPO = "Comfy-Org/YuE2"
ACE_MUSIC_FLASH_REPO = "Comfy-Org/ACE-Music-V1-Flash"
QWEN_IMAGE21_REPO = "Comfy-Org/Qwen-Image-2.1"
QWEN_IMAGE21_LIGHTNING_REPO = "lightx2v/Qwen-Image-2.1-Lightning"
QWEN_IMAGE21_VIGGLE_REPO = "Viggle/Qwen-Image-2.1-viggle-turbo"
QWEN_IMAGE21_PRUNA_REPO = "PrunaAI/P-Q-Image-2.1-Comfy"
MOSS_IMAGE_REPO = "Comfy-Org/MOSS-Image"
MOSS_IMAGE_DMD_REPO = "lodestones/MOSS-Image-SFT-8-steps-dmd"
MOSS_IMAGE_4STEP_REPO = "akhaliq/MOSS-Image-SFT-4-steps"
FIBO2_REPO = "Comfy-Org/Fibo-2.0"
MING_IMAGE_REPO = "Comfy-Org/Ming-Image"
MING_IMAGE_REVISION = "6d403d8d73dcad7de33d60c856ceeb1e6a90e591"
NEMOTRON_IMAGE_REPO = "PedroMarinhoDev/Nemotron-Labs-Image-ComfyUI"
NEMOTRON_IMAGE_REVISION = "125b2ec3c90ea443664f42d0c9ce49965059e886"
IDEOGRAM46_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
IDEOGRAM46_REVISION = "d93b2476272e07ca999f8931ed950b7d8691c2ac"
IDEOGRAM46_DMD2_REPO = "siraxe/FUSION_ideogram_4.6"
IDEOGRAM46_DMD2_REVISION = "5d7278e833eb93a53bf3540aa25598399ad7cfa7"
DRAMA3_COMFY_REPO = "PedroMarinhoDev/Drama-3-ComfyUI"
DRAMA3_COMFY_REVISION = "28eee7f3ef71d7104de710ef956ecbaf793819f6"
CODECOPSD_REF2VA_REPO = "HikariDawn/CodecOPSD-H3-Ref2VA"
CODECOPSD_REF2VA_REVISION = "bbed8513c65d06008f07d4e6be7140eab86c6d41"
SILENT_ACTING_REPO = "garyswansrs/index_tts_2_vllm"
SILENT_ACTING_REVISION = "246184f126c55c65d86a29fec0e17dcb8a32fbed"
SENSENOVA_REALITA_REPO = "Comfy-Org/SenseNova-Realita"
SENSENOVA_REALITA_REVISION = "067a6670a4e3ea461782b2179d29a0601dc6a32c"
BASALT_UNCENSORED_REPO = "Delamain21/Qwen4-35B-A3B-benthecarman-Uncensored-NVFP4-Basalt"
BASALT_UNCENSORED_FILE = "Qwen4-35B-A3B-benthecarman-Uncensored-NVFP4.basalt"
BASALT_OFFICIAL_REPO = "jesdga/Qwen4-35B-A3B-Basalt"
BASALT_OFFICIAL_FILE = "Qwen4-35B-A3B-NVFP4.basalt"
BASALT_MUSE_GLIMMER_REPO = "jesdga/Muse-Glimmer-1.5-Basalt"
BASALT_MUSE_GLIMMER_REVISION = "cc9927ff66a17699b784c3840ca2537e61a841d3"

HF_METADATA_WORKERS = 2
HF_DOWNLOAD_WORKERS = 6
MIN_VALID_MODEL_BYTES = 1024 * 1024
TRT_VAE_ENGINE_BUILD_ID = "mixed-fp32-normalization-v4"
TRT_VAE_ENGINE_MARKER = ".h3-trt-vae-quality-v4"
TRT_VAE_RUNTIME_MODEL_KEYS = (
    "video_vae_trt_decoder",
    "video_vae_trt_decoder_data",
)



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
    "recavsr_dit_bf16": ModelSpec(
        "kopper/ReCaVSR", "recavsr", "transformer.safetensors",
        "ReCaVSR · BF16 DiT",
        revision="9c874580eedeea516f31ee1f7c562a311dbf9cf7",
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
    "kandinsky_imagesr_dit": ModelSpec(
        "kandinskylab/Kandinsky-ImageSR-2.0",
        "diffusion_models",
        "transformer/diffusion_pytorch_model.safetensors",
        "Kandinsky ImageSR 2.0 · BF16 DiT",
        local_filename="kandinsky_imagesr_2.0_bf16.safetensors",
        revision="124c46dec91d01085e2f13cb791bb8ca04ff5722",
    ),
    "kandinsky_imagesr_int8": ModelSpec(
        "kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
        "diffusion_models",
        "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
        "Kandinsky ImageSR 2.0 · 4B INT8 ConvRot DiT",
        expected_sha256="0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084",
        revision="5e70a96166b13154cad9f773d1fc3d66a27f3946",
    ),
    "kandinsky_imagesr_w4a8": ModelSpec(
        "kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot",
        "diffusion_models",
        "Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors",
        "Kandinsky ImageSR 2.0 · 4B W4A8 ConvRot DiT",
        expected_sha256="230402d7e2fb34a3b1babc8bb2f6df7cf4a5e001f72f2a9f063cc4fae6d064fd",
        revision="466774f4f160b1f1691599c878aa9bec888e33de",
    ),
    "kandinsky_imagesr_flash_bf16": ModelSpec(
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash",
        "diffusion_models",
        "transformer/diffusion_pytorch_model.safetensors",
        "Kandinsky ImageSR 2.0 Flash · 2B BF16 DiT",
        local_filename="kandinsky_imagesr_2.0_flash_bf16.safetensors",
        expected_sha256="c58b7ff67398e69290cf7a99c0eb0b2955d84a8af682067e45e2045579739b06",
        revision="18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6",
    ),
    "kandinsky_imagesr_flash_int8": ModelSpec(
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot",
        "diffusion_models",
        "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
        "Kandinsky ImageSR 2.0 Flash · 2B INT8 ConvRot DiT",
        expected_sha256="8f40eb1821cf3391f54a688fa955c701d06cd577b27ac5b191636b6bd85f38d9",
        revision="b20680de1a5f756a0fa0c4f25683c656460263e2",
    ),
    "kandinsky_imagesr_flash_w4a8": ModelSpec(
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot",
        "diffusion_models",
        "Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot.safetensors",
        "Kandinsky ImageSR 2.0 Flash · 2B W4A8 ConvRot DiT",
        expected_sha256="9799324f007422b46fa077ab8e7144934c10c59ac8bba3c5826724c5d96dd1b4",
        revision="1bea89bfd72162d39cb245c4d8bedba689372b71",
    ),
    "kandinsky_imagesr_vae": ModelSpec(
        "Comfy-Org/Lumina-Image-2",
        "vae",
        "split_files/vae/ae.safetensors",
        "FLUX.1 VAE (Kandinsky ImageSR 2.0)",
        local_filename="ae.safetensors",
        revision="5b072540ef86570fecb8249c505f23d5bdeb88cd",
    ),
    **{
        key: ModelSpec(
            "PrunaAI/P-H3-Image-Comfy", folder, f"{folder}/{filename}",
            "Pruna P-H3-Image · ComfyUI", revision="44a0fb73f299da1bb715bdb5ff59ce3fd3c6f543",
            expected_sha256="0e9013ae2873e3415dcb7bb59a9677293bdbdb6f663e138a79bb9bdced00ea61" if folder == "loras" else None,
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
    "soundstage_moge3_vitg": ModelSpec(
        "microsoft/moge-3-vitg", "moge_3", "model.pt",
        "MoGe-3 Giant Depth & Surface Normal · Soundstage",
        local_filename="moge3_vitg.pt",
        expected_sha256="ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c",
        revision="338f3b634fe6f67af2481d74e923542ff994c57d",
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
        revision="43680538b2fc75274b1852b41b1e9cc7956b5dfb",
    ),
    "h3_regenerate_refiner_384": ModelSpec(
        "Kijai/MiniMax-H3-experimental", "loras",
        "loras/minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors",
        "Open H3 Regenerate 2K refiner only · rank 384 BF16",
        expected_sha256="4bf30291343eef5e51ee867ba37dd31bce3133d1da1ace1a245a7130b88818c2",
        revision="43680538b2fc75274b1852b41b1e9cc7956b5dfb",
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
        revision="f95df83b5e90ae91ea412434b3f9b7f1c8c6314f",
    ),
    # Frozen v2.0 name: the canonical lora.safetensors is overwritten by later releases.
    "moss_image_4step_v2_lora": ModelSpec(
        MOSS_IMAGE_4STEP_REPO, "loras", "moss_image_sft_4step_v2.0.safetensors",
        "akhaliq MOSS-Image SFT 4-step DMD LoRA v2.0",
        expected_sha256="154c7f1455c3bf9925945c2f1ea2e4f09d0d0c67256081384a094b2b585f913f",
        revision="2ded95c37a029360245926fe72e475e30039bbfb",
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
    "ming_image_layer_bf16": ModelSpec(
        MING_IMAGE_REPO, "diffusion_models", "diffusion_models/ming_image_0.2_design_layer_bf16.safetensors",
        "Ming-Image 0.2 Design-Layer BF16 · official ComfyUI",
        expected_sha256="bc34dde58843b8c43e2969b79ce6178a4c21472494a05db6912dfc252b381113",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_layer_int8": ModelSpec(
        MING_IMAGE_REPO, "diffusion_models", "diffusion_models/ming_image_0.2_design_layer_int8_convrot.safetensors",
        "Ming-Image 0.2 Design-Layer INT8 ConvRot · official ComfyUI",
        expected_sha256="b5fab38660e0350634a199a04f39b019ec5fe0d134b60934a3541bf28dd5b86f",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_layer_text_bf16": ModelSpec(
        MING_IMAGE_REPO, "text_encoders", "text_encoders/ming_image_0.2_ling_mini_2.0_layer_bf16.safetensors",
        "Ming-Image 0.2 Design-Layer Ling-Mini-2.0 BF16",
        expected_sha256="8abba0b3525ee78c01cd04c9158f2d0266128ca13e1830d0c4e3f56e7d1c8559",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_layer_text_int8": ModelSpec(
        MING_IMAGE_REPO, "text_encoders", "text_encoders/ming_image_0.2_ling_mini_2.0_layer_int8_convrot.safetensors",
        "Ming-Image 0.2 Design-Layer Ling-Mini-2.0 INT8 ConvRot",
        expected_sha256="7fa50b3b2eafc0013a0d5eeade692007f841218c751893c0944f9f318253edca",
        revision=MING_IMAGE_REVISION,
    ),
    "ming_image_layer_text_w4a8": ModelSpec(
        MING_IMAGE_REPO, "text_encoders", "text_encoders/ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors",
        "Ming-Image 0.2 Design-Layer Ling-Mini-2.0 W4A8",
        expected_sha256="9a150919e3066f65d6612a46c501980c7c248e80f1c08859030fec9092e436f6",
        revision=MING_IMAGE_REVISION,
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
    "ideogram46_bf16": ModelSpec(
        IDEOGRAM46_REPO, "diffusion_models", "diffusion_models/ideogram_4.6_bf16.safetensors",
        "Ideogram 4.6 Dev BF16 · ComfyUI",
        revision=IDEOGRAM46_REVISION,
    ),
    "ideogram46_int8": ModelSpec(
        IDEOGRAM46_REPO, "diffusion_models", "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
        "Ideogram 4.6 Dev INT8 ConvRot · ComfyUI",
        revision=IDEOGRAM46_REVISION,
    ),
    "ideogram46_magic_prompt_lora": ModelSpec(
        IDEOGRAM46_REPO, "loras", "loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
        "Ideogram 4.6 Dev Magic Prompt LoRA BF16",
        revision=IDEOGRAM46_REVISION,
        expected_sha256="6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0",
    ),
    "ideogram46_edmd_3step_lora": ModelSpec(
        "lvladikov/Ideogram-4.6-dev-Distill-3steps-eDMD-LADD-LoRA", "loras",
        "ideogram46_3steps_edmd_ladd_rank_64_lora_comfyui.safetensors",
        "Ideogram 4.6 Dev · eDMD-LADD 3-step ComfyUI",
        expected_sha256="255667cc2f9f613dc2e6d6b4f39ffd2549a23fcf873924dc181f220fe96e5492",
        revision="0e0a21847a1848ba62ecf9ed8d95a83db64b01df",
    ),
    "ideogram46_dmd2_2step_lora": ModelSpec(
        IDEOGRAM46_DMD2_REPO, "loras", "Ideogram46_dev_DMD2_2steps_comfy.safetensors",
        "Ideogram 4.6 Dev 2-step DMD2 LoRA · ComfyUI fused-QKV conversion (linoyts)",
        expected_sha256="da3ca8f565a96e2c4d94346a4f7185c41089b8da043174caef8583385201f721",
        revision=IDEOGRAM46_DMD2_REVISION,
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
    "basalt_qwen4_35b_uncensored": ModelSpec(
        BASALT_UNCENSORED_REPO,
        "basalt",
        BASALT_UNCENSORED_FILE,
        "Local LLM · Qwen4-35B-A3B Uncensored NVFP4 (Basalt, ~43.4 GB)",
    ),
    "basalt_qwen4_35b_official": ModelSpec(
        BASALT_OFFICIAL_REPO,
        "basalt",
        BASALT_OFFICIAL_FILE,
        "Local LLM · Qwen4-35B-A3B Official NVFP4 (Basalt, ~32.0 GB)",
    ),
    "basalt_muse_glimmer_15_30b": ModelSpec(
        BASALT_MUSE_GLIMMER_REPO,
        "basalt",
        "Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "Basalt Local LLM · Muse-Glimmer-1.5-30B NVFP4 (jesdga)",
        expected_sha256="81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e",
        revision=BASALT_MUSE_GLIMMER_REVISION,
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
    "codecopsd_ref2va_lora": ModelSpec(
        CODECOPSD_REF2VA_REPO,
        "loras",
        "codecopsd_minimax_h3_ref2va.safetensors",
        "CodecOPSD Ref2VA · reference-row token pruning LoRA (rank 128)",
        expected_sha256="6836d3496613f806e2c3bd69b81e267c9f8741a0bb9ef24ad1ea3692ed1b79c8",
        revision=CODECOPSD_REF2VA_REVISION,
    ),
    "singularity_v3_r32_lora": ModelSpec(
        "WAS/Minimax-h3_Singularity_v3_lora", "loras",
        "minimax_h3_singularity_v3_lora_r32_bf16.safetensors",
        "WAS Singularity V3 · Ref2VA rank 32",
        expected_sha256="d63bff4109eb57f583626b73efd0f724dd0e96a27c79e6414ab880c34822a95a",
        revision="ecc94c1e266895c801c6ac4e3c5facd349afd8fc",
    ),
    "silent_acting_lora": ModelSpec(
        SILENT_ACTING_REPO,
        "loras",
        "Silent_Acting_H3_v1.safetensors",
        "SOLRICKS Silent Acting v1 · facial motion LoRA (BF16, rank 32)",
        expected_sha256="5a346758af26a08e2146abbc78e69ae37b35f8ef633dccd7b2bdc2768e4fc85c",
        revision=SILENT_ACTING_REVISION,
    ),
    "sensenova_realita_int8": ModelSpec(
        SENSENOVA_REALITA_REPO,
        "diffusion_models",
        "diffusion_models/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors",
        "SenseNova-Realita V1.0 · INT8 ConvRot streaming H3 Avatar",
        expected_sha256="98abf2489c2b8ec98592bf93378e885cdb255dfdb3d2b7dea45e70bdcb5bb8f7",
        revision=SENSENOVA_REALITA_REVISION,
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
    "singularity_r32_base": ModelSpec(
        "Comfy-Org/MiniMax-H3", "diffusion_models",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "Ref2VA · pruned INT8 ConvRot",
        expected_sha256="9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
        revision="7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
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
    "singularity_v3_fl2va": ModelSpec(
        SINGULARITY_V3_MODEL_REPO,
        "diffusion_models",
        "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
        "Singularity V3 · INT8 ConvRot",
        expected_sha256="3aa181e678330a715906865a68e6189fcc1202498092e9b98fe2e7eec095230c",
        revision=SINGULARITY_V3_REVISION,
    ),
    "singularity_v3_ref2va": ModelSpec(
        SINGULARITY_V3_MODEL_REPO,
        "diffusion_models",
        "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
        "Singularity V3 · INT8 ConvRot",
        expected_sha256="3aa181e678330a715906865a68e6189fcc1202498092e9b98fe2e7eec095230c",
        revision=SINGULARITY_V3_REVISION,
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
    "video_vae_crisp_int8": ModelSpec(
        "indhic-ai/MiniMax-H3-CrispVAE", "vae", "minimax_h3_crispvae_enc_int8_convrot.safetensors",
        "CrispVAE INT8 ConvRot video decoder with H3 encoder",
        expected_sha256="8e521e126f0934dc88f19e1ffe1f9fcaad0188fb6d20d9daae9fd0a72bae4a65",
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
        expected_sha256="70103fd0d80a947ed4e7fe6f88915863d54ef22c5cab03bd5d2fd649385ffe1e",
        revision="ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
    ),
    "turbo_ref_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "LightX2V Ref2V Turbo 4-step v1.0 · official 768p ComfyUI BF16",
        expected_sha256="b4da466e43588004097dfbcde245ccc439c34a26bc997cb76a0b53a1d549ea0d",
        revision="ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
    ),
    "turbo_8step_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        "LightX2V Turbo 8-step v1.2 · official 768p ComfyUI BF16",
        expected_sha256="2d8e2235c2f24c44507ab762f7b48e6f80dcd6cca3d304b9eb80212be2d93fd2",
        revision="ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
    ),
    "turbo_8step_ref_lora": ModelSpec(
        TURBO_REPO,
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        "LightX2V Turbo 8-step v1.2 (Ref2VA) · official 768p ComfyUI BF16",
        expected_sha256="2d8e2235c2f24c44507ab762f7b48e6f80dcd6cca3d304b9eb80212be2d93fd2",
        revision="ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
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
        expected_sha256="b5c62eb228a4f604890566ad698713703ed221302e0df1c067725c39f11efc37",
        revision="43680538b2fc75274b1852b41b1e9cc7956b5dfb",
    ),
    "dmad_4step_lora": ModelSpec(
        "ZhengmingYu/DMAD", "loras",
        "minimax_h3/dmad_minimax_h3_4step_full_critic_comfyui.safetensors",
        "DMAD 4-step full-critic LoRA · official exact ComfyUI BF16 conversion",
        expected_sha256="d3ee9f599ef1ac2d76850e90372ce9064fdc2c16e7f3de6a7ba9bc90cb91eb1b",
        revision="17c0d9cf1f271105d0a9b91551ebef44d5837a8a",
    ),
    "dmad_8step_lora": ModelSpec(
        "ZhengmingYu/DMAD", "loras",
        "minimax_h3/dmad_minimax_h3_8step_full_critic_comfyui.safetensors",
        "DMAD 8-step full-critic LoRA · official exact ComfyUI BF16 conversion",
        expected_sha256="acb2c015ca171eb175165fca962ba29e2ace8a78f6ce015017561c4b78474933",
        revision="17c0d9cf1f271105d0a9b91551ebef44d5837a8a",
    ),
    "larry_turbo_lora": ModelSpec(
        LARRY_TURBO_REPO,
        "loras",
        "minimax_h3_turbo_v4_step600_ema.safetensors",
        "Larry v4-600 EMA Turbo · recommended 6-step quality option",
        expected_sha256="5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3",
        revision="43a74557ac3f6539db8e0f2a959d03feb7a81480",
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
    "h3_temporal_upscaler_4x_v3": ModelSpec(
        "BobMcoy/MinimaxH3_Temporal_Upscaler4x", "h3_temporal_models",
        "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
        "H3 temporal latent upscaler V3-A · BF16",
        expected_sha256="41f0c93a703916814fa243fb0d57b00d582f1f710ee0e7d8000a6b1ae0d8be0b",
        revision="527521d7964e8741592340f2eac091414b8b1ef3",
    ),
    "h3_temporal_upscaler_4x_v2": ModelSpec(
        H3_TEMPORAL_UPSCALER_REPO,
        "h3_temporal_models",
        "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
        "MiniMax H3 4x temporal latent upscaler V2 (De-Smear / DeGhostTemporalBridge · BF16 · lazy on demand)",
        revision=H3_TEMPORAL_UPSCALER_REVISION,
        expected_sha256="b300dc17e1a378de83a2e1a54b54e33eaf33bbf4872ede36443d78fd340475cc",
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
        expected_sha256="984851b769ea2bcb4c9e0a239a7676239e42c6a6001ddc69943b41ff0b283c1d",
        revision="0d85601add8298d431507144d370c9aa00ac7863",
    ),
    "ltx25_decompression": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Decompression",
        "loras",
        "ltx-2.5-22b-ic-lora-decompression-0.9.safetensors",
        "LTX-2.5 IC-LoRA compression artifact removal",
        expected_sha256="dd42b8fb53e2fb004bc36479ce4f1ea977ec5ba2160aba51e0fbfdcce00db0b1",
        revision="34d894589c9ae0e4e62646c8d3e24fe95862a033",
    ),
    "ltx25_deblur": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Deblur",
        "loras",
        "ltx-2.5-22b-ic-lora-deblur-0.9.safetensors",
        "LTX-2.5 IC-LoRA defocus restoration",
        expected_sha256="62dce32f671429c0ca98fdba997cabb9925fcfe79bbf788c5aa62a3a4c4a5a93",
        revision="3cb83280c7559fbfd85a499a888f16728f548090",
    ),
    "ltx25_cq_video_enhancer_v2": ModelSpec(
        LTX25_CQ_ENHANCER_REPO,
        "loras",
        "ltx2.5-CQ-enhancer-lora-V2.safetensors",
        "LTX-2.5 CQ generative video quality enhancer V2",
        expected_sha256="bc0924477007509db63a5a1a6c51c83194e724e8db6f04bc1fc3ba8225a5b730",
        revision="aae40cc5b3137c2bfac35673e5d075c5e0352038",
    ),
    "ltx25_cq_video_enhancer_rank128": ModelSpec(
        LTX25_CQ_ENHANCER_REPO,
        "loras",
        "ltx2.5-CQ-enhancer-lora-for-videos-rank128.safetensors",
        "LTX-2.5 CQ generative video enhancer (Rank 128)",
        expected_sha256="cbd721d4e462832977f0d23a533fdf998016b63608820424f993a2ed9e21aa10",
        revision="aae40cc5b3137c2bfac35673e5d075c5e0352038",
    ),
    "ltx25_cq_image_enhancer": ModelSpec(
        LTX25_CQ_ENHANCER_REPO,
        "loras",
        "ltx2.5-CQ-enhancer-lora-for-images-rank128.safetensors",
        "LTX-2.5 CQ generative image enhancer",
        expected_sha256="c62abb5ef784c24b5bffc798c0ed9098404f3118ab8c446693de647821c6ee96",
        revision="aae40cc5b3137c2bfac35673e5d075c5e0352038",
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
        expected_sha256="86370bbf79a9eb4edaa158907e2b48a5188fe4c5dc8ce30c7eb8f2f131a9bbf5",
        revision="69ecadd4932572caf956135d41cbcdbd697aa442",
    ),
    "ltx25_iclora_ingredients": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients",
        "loras",
        "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors",
        "LTX IC-LoRA ingredients/reference-sheet control",
        expected_sha256="ff873a5beada3c579a8137c7c53343916f78bcc9a529ba910143073fe8715e95",
        revision="e7ab724d46630b9f8b974c7ed807826ab040f4e6",
    ),
    "ltx25_refine_details": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details",
        "loras",
        "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors",
        "LTX-2.5 IC-LoRA detail refinement",
        expected_sha256="771a84f70e143af89867fc714ebbf7bd6edcaa4974c0360cba4a2d292a99f0e6",
        revision="92ff73686c0d6c69a7202caad7e22d1aaa309b9d",
    ),
    "ltx25_restore": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Restore",
        "loras",
        "ltx-2.5-22b-ic-lora-restore-1.0.safetensors",
        "LTX-2.5 IC-LoRA archive footage restoration",
        expected_sha256="357728bc704b3f56e59c5f09cf0540ef3b3fb88a93bbd0b050dbfacd5e05c8b0",
        revision="edcc59233ba034620962fd0fd554a37abaf64c23",
    ),
    "ltx25_sdr_to_hdr": ModelSpec(
        "Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR",
        "loras",
        "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors",
        "LTX-2.5 IC-LoRA SDR to HDR conversion",
        expected_sha256="0b39eac09672c18d0d10f401d5e71a68a73225f1169df826b092b7e5ef489675",
        revision="d634dfb62a077b528a6e68ec5c8fd5d6cee88142",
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
        expected_sha256="73dd0841c0d4f0eb26fb1f017781b841b2752021944ac5ecefe57917f6dae6b5",
        revision="2518b28f758b5fd9d21089400ea983187156e490",
    ),
    "ltx25_iclora_motion_track": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control",
        "loras",
        "ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors",
        "LTX IC-LoRA sparse motion-track control",
        expected_sha256="e279807ee3aa3db1ce60188d665ff83342860367dcd6bac19f8bd5a99a9e1dca",
        revision="022bf183b6da565fd2e2800e135ba0b46db57d32",
    ),
    "ltx25_iclora_union_control": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
        "loras",
        "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        "LTX IC-LoRA pose, depth, and canny union control",
        expected_sha256="a1b888a87f661d27f08b394ae559e8e1050be33900bcc36a5cdf659e48f88d18",
        revision="20a580c8606c06a0988d40375a61309e0fe5893d",
    ),
    "ltx25_iclora_instant_shave": ModelSpec(
        "Lightricks/LTX-2.3-22b-IC-LoRA-Instant-Shave",
        "loras",
        "ltx-2.3-22b-ic-lora-instant-shave-0.9.safetensors",
        "LTX IC-LoRA instant-shave video edit",
        expected_sha256="04231f1befeda653ab98081dd0f58114b9bc71782cdc687239a1610a39a9b0a2",
        revision="04963ce005065594f7224e89ff1315253c99af65",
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
    "ace_music_flash_int8": ModelSpec(
        ACE_MUSIC_FLASH_REPO,
        "checkpoints",
        "checkpoints/ace_music_v1_flash_int8_convrot.safetensors",
        "ACE Music V1 Flash INT8 ConvRot",
        expected_sha256="488199ccb20e60b094a89b4f0a1e3a1d490a474e82eafe81ccb7c8baaa7fa71f",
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
        revision="aacf31a6d48e707f352ecba714cee0680da3479b",
    ),
    "qwen_image21_lightning_lora": ModelSpec(
        QWEN_IMAGE21_LIGHTNING_REPO,
        "loras",
        "pytorch_lora_weights.safetensors",
        "LightX2V Qwen Image 2.1 Lightning 4-step LoRA",
        local_filename="qwen_image_2.1_lightning_4step.safetensors",
        expected_sha256="53c69320d4163da51032f90275074028cb098556039c72b45f8dce9f0f9e34a3",
        revision="6b0a1176327c01522a44276c5da67331a025b6fc",
    ),
    "qwen_image21_pruna_v02_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors",
        "Pruna v0.2 6-step LoRA",
        expected_sha256="683877d06c234b8bd8b870855b38b914642a41d050593db7661faf57d66596b0",
        revision="471b431e09f63ed3b6f8235e8a0c4860a3e89d7a",
    ),
    "qwen_image21_pruna_v02_upsampled_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_6_steps_upsampled_v0.2_comfyui_bf16.safetensors",
        "Pruna v0.2 upsampled 6-step LoRA",
        expected_sha256="b10e6231bebc4852d921f168366fdb0f495ff867bcabd592a0626ca11dba7561",
        revision="471b431e09f63ed3b6f8235e8a0c4860a3e89d7a",
    ),
    "qwen_image21_pruna_v01_5_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_5_steps_v0.1_comfyui_bf16.safetensors",
        "Pruna v0.1 5-step LoRA",
        expected_sha256="1e6bf020221d890bfd838f99f1136a4cacc33a07a14752d583ed99e7c35673c6",
        revision="471b431e09f63ed3b6f8235e8a0c4860a3e89d7a",
    ),
    "qwen_image21_pruna_v01_8_lora": ModelSpec(
        QWEN_IMAGE21_PRUNA_REPO, "loras", "p_q_image_2.1_8_steps_v0.1_comfyui_bf16.safetensors",
        "Pruna v0.1 8-step LoRA",
        expected_sha256="0c9ff10dc5f8007ed53db3e9084f7082b60d5c82d4e2eb74326048e0d55740eb",
        revision="471b431e09f63ed3b6f8235e8a0c4860a3e89d7a",
    ),
    "qwen_image21_viggle_v02_lora": ModelSpec(
        QWEN_IMAGE21_VIGGLE_REPO,
        "loras",
        "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256.safetensors",
        "Viggle Qwen Image 2.1 Turbo v0.2.1 6-step LoRA",
        expected_sha256="2a0148f5c73abbed5f97da5ea356e439318aadb281d01fce4af39cdf43728803",
        revision="009a44a895ef85f7e643c80fdca9543795248867",
    ),
    "qwen_image21_viggle_v03_lora": ModelSpec(
        QWEN_IMAGE21_VIGGLE_REPO,
        "loras",
        "Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256.safetensors",
        "Viggle Qwen Image 2.1 Turbo v0.3 LoRA (6-step or 9-step hybrid)",
        expected_sha256="f06c266e04438b5272bdfb99410421d52a65d7a37f6f42aabc3cb1faf0142644",
        revision="009a44a895ef85f7e643c80fdca9543795248867",
    ),
}

PROFILE_MODEL_KEYS = {
    "speed": ("speed_fl2va", "speed_ref2va"),
    "quality": ("quality_fl2va", "quality_ref2va"),
    "original": ("original_fl2va", "original_ref2va"),
    "singularity": ("singularity_fl2va", "singularity_ref2va"),
    "singularity_v2": ("singularity_v2_fl2va", "singularity_v2_ref2va"),
    "singularity_v3": ("singularity_v3_fl2va", "singularity_v3_ref2va"),
    "singularity_r32": ("singularity_r32_base", "singularity_r32_base"),
    "10eros": ("eros_max_v1_fl2va", "eros_max_v1_ref2va"),
}
PROFILE_LABELS = {
    "speed": "Speed",
    "quality": "Quality",
    "original": "Original",
    "singularity": "Singularity",
    "singularity_v2": "Singularity V2",
    "singularity_v3": "Singularity V3",
    "singularity_r32": "Singularity V3 LoRA (Ref2VA only)",
    "10eros": "10Eros v1.0",
}
BAKED_TURBO_PROFILES = frozenset({"10eros"})


def is_baked_turbo_profile(profile: str | None) -> bool:
    """Return whether a base model profile has Turbo distillation baked in."""
    key = str(profile or "").strip().lower()
    return key in BAKED_TURBO_PROFILES or any(
        PROFILE_LABELS[item].strip().lower() == key for item in BAKED_TURBO_PROFILES
    )


PRELOAD_PROFILES = ("original",) if is_b300() else ("quality",)
PRELOAD_PROFILE_MODEL_KEYS = ("original_fl2va",) if is_b300() else ("quality_fl2va",)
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
DEFAULT_SEEDVR2_MODEL = "7B NVFP4" if is_b300() else "7B INT8"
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
RECAVSR_BF16_MODEL_KEYS = (
    "recavsr_dit_bf16",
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
KANDINSKY_IMAGESR_MODEL_CHOICES = {
    "4B INT8 ConvRot": "kandinsky_imagesr_int8",
    "4B W4A8 ConvRot": "kandinsky_imagesr_w4a8",
    "4B BF16": "kandinsky_imagesr_dit",
    "Flash 2B INT8 ConvRot": "kandinsky_imagesr_flash_int8",
    "Flash 2B W4A8 ConvRot": "kandinsky_imagesr_flash_w4a8",
    "Flash 2B BF16": "kandinsky_imagesr_flash_bf16",
}
DEFAULT_KANDINSKY_IMAGESR_MODEL = "4B INT8 ConvRot"
KANDINSKY_IMAGESR_FLASH_DIT_KEYS = frozenset({
    "kandinsky_imagesr_flash_bf16",
    "kandinsky_imagesr_flash_int8",
    "kandinsky_imagesr_flash_w4a8",
})
KANDINSKY_IMAGESR_ALL_MODEL_KEYS = (
    *KANDINSKY_IMAGESR_MODEL_CHOICES.values(),
    "kandinsky_imagesr_vae",
)
KANDINSKY_IMAGESR_MODEL_KEYS = (
    KANDINSKY_IMAGESR_MODEL_CHOICES[DEFAULT_KANDINSKY_IMAGESR_MODEL],
    "kandinsky_imagesr_vae",
)
LAZY_POSTPROCESS_MODEL_KEYS = (
    *RELAYVSR_MODEL_KEYS,
    *RECAVSR_MODEL_KEYS,
    "recavsr_dit_bf16",
    *KANDINSKY_VSR_MODEL_KEYS,
    *KANDINSKY_IMAGESR_ALL_MODEL_KEYS,
    *SEEDVR2_UPSCALE_MODEL_KEYS,
    "ltx25_pixel_upscaler_x2",
    "ltx25_decompression",
    "ltx25_deblur",
    "ltx25_cq_video_enhancer_v2",
    "ltx25_cq_video_enhancer_rank128",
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
DEFAULT_H3_TEXT_ENCODER_KEY = (
    "text_encoder_bf16"
    if is_b300()
    else H3_TEXT_ENCODER_CHOICES[default_text_encoder()]
)
H3_OPTIONAL_TEXT_ENCODER_KEYS = tuple(H3_TEXT_ENCODER_CHOICES.values())
LTX25_MODEL_CHOICES = {
    "INT8 ConvRot": "ltx25_distilled_int8",
    "BF16": "ltx25_distilled",
}
DEFAULT_LTX25_MODEL = "BF16" if is_b300() else "INT8 ConvRot"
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
DEFAULT_MUSIC3_MODEL = "FP16" if is_b300() else "INT8 ConvRot (lower VRAM)"
MUSIC3_SHARED_MODEL_KEYS = ("music3_text_encoder", "music3_vae")
MUSIC3_MODEL_KEYS = (*MUSIC3_MODEL_CHOICES.values(), *MUSIC3_SHARED_MODEL_KEYS)
YUE2_MODEL_CHOICES = {
    "INT8 ConvRot (lower VRAM)": "yue2_int8",
    "BF16": "yue2_bf16",
}
DEFAULT_YUE2_MODEL = "BF16" if is_b300() else "INT8 ConvRot (lower VRAM)"
YUE2_MODEL_KEYS = tuple(YUE2_MODEL_CHOICES.values())
ACE_MUSIC_FLASH_MODEL_CHOICES = {
    "INT8 ConvRot": "ace_music_flash_int8",
}
DEFAULT_ACE_MUSIC_FLASH_MODEL = "INT8 ConvRot"
ACE_MUSIC_FLASH_MODEL_KEYS = tuple(ACE_MUSIC_FLASH_MODEL_CHOICES.values())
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
DEFAULT_MOSS_IMAGE_MODEL = MOSS_IMAGE_SFT_BF16 if is_b300() else MOSS_IMAGE_SFT_INT8
MOSS_IMAGE_VAE_FULL = "Full FLUX.2 VAE"
MOSS_IMAGE_VAE_SMALL = "Small FLUX.2 VAE (faster decode)"
MOSS_IMAGE_VAE_CHOICES = {MOSS_IMAGE_VAE_FULL: "flux3_vae", MOSS_IMAGE_VAE_SMALL: "moss_image_vae"}
DEFAULT_MOSS_IMAGE_VAE = MOSS_IMAGE_VAE_FULL if is_b300() else MOSS_IMAGE_VAE_SMALL
MOSS_IMAGE_TEXT_ENCODER_CHOICES = {
    "INT8 ConvRot (recommended)": "moss_image_text_int8",
    "W4A8 (lowest VRAM)": "moss_image_text_w4a8",
    "BF16": "moss_image_text_bf16",
}
DEFAULT_MOSS_IMAGE_TEXT_ENCODER = "BF16" if is_b300() else "INT8 ConvRot (recommended)"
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
    "ming_image_layer_bf16",
    "ming_image_layer_int8",
    "ming_image_layer_text_bf16",
    "ming_image_layer_text_int8",
    "ming_image_layer_text_w4a8",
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
IDEOGRAM46_MODEL_INT8 = "INT8 ConvRot (recommended)"
IDEOGRAM46_MODEL_BF16 = "BF16"
IDEOGRAM46_MODEL_CHOICES = {
    IDEOGRAM46_MODEL_INT8: "ideogram46_int8",
    IDEOGRAM46_MODEL_BF16: "ideogram46_bf16",
}
DEFAULT_IDEOGRAM46_MODEL = IDEOGRAM46_MODEL_BF16 if is_b300() else IDEOGRAM46_MODEL_INT8
IDEOGRAM46_TEXT_ENCODER_INT8 = "INT8 ConvRot (recommended)"
IDEOGRAM46_TEXT_ENCODER_BF16 = "BF16"
IDEOGRAM46_TEXT_ENCODER_CHOICES = {
    IDEOGRAM46_TEXT_ENCODER_INT8: "qwen_image21_text_int8",
    IDEOGRAM46_TEXT_ENCODER_BF16: "qwen_image21_text_bf16",
}
DEFAULT_IDEOGRAM46_TEXT_ENCODER = IDEOGRAM46_TEXT_ENCODER_BF16 if is_b300() else IDEOGRAM46_TEXT_ENCODER_INT8
IDEOGRAM46_MODEL_KEYS = (
    *IDEOGRAM46_MODEL_CHOICES.values(),
    "ideogram46_magic_prompt_lora",
    "ideogram46_dmd2_2step_lora",
    "ideogram46_edmd_3step_lora",
    *IDEOGRAM46_TEXT_ENCODER_CHOICES.values(),
    "flux3_vae",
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
BASALT_LLM_MODELS = {
    "basalt_qwen4_35b_official": "Qwen4-35B-A3B Official NVFP4 · jesdga (~32.0 GB)",
    "basalt_qwen4_35b_uncensored": "Qwen4-35B-A3B Uncensored NVFP4 · Delamain21 (~43.4 GB)",
    "basalt_muse_glimmer_15_30b": "Muse-Glimmer-1.5-30B NVFP4 · jesdga (~19.3 GB)",
}
BASALT_LLM_ALIASES = {
    "basalt_qwen4_35b_official": "qwen4-35b-a3b",
    "basalt_qwen4_35b_uncensored": "qwen4-35b-a3b-uncensored",
    "basalt_muse_glimmer_15_30b": "muse-glimmer-1.5-30b",
}
DEFAULT_BASALT_LLM_MODEL = "basalt_qwen4_35b_official"
BASALT_LLM_MODEL_KEYS = tuple(BASALT_LLM_MODELS)
SOUNDSTAGE_MOGE3_MODEL = "moge3-vitg"
SOUNDSTAGE_DEPTH_MODEL_KEYS = {
    "depthpro2-s": "soundstage_depthpro2_s",
    "depthpro2-b": "soundstage_depthpro2_b",
    "depthpro2-l": "soundstage_depthpro2_l",
    "depthpro2-h": "soundstage_depthpro2_h",
    SOUNDSTAGE_MOGE3_MODEL: "soundstage_moge3_vitg",
}
SOUNDSTAGE_DEPTH_MODEL_LABELS = {
    "depthpro2-s": "Depth Pro 2 Small (~97 MB, fastest)",
    "depthpro2-b": "Depth Pro 2 Base (~386 MB, fast)",
    "depthpro2-l": "Depth Pro 2 Large (~1.3 GB, balanced default)",
    "depthpro2-h": "Depth Pro 2 Huge+ (~3.5 GB, max detail)",
    SOUNDSTAGE_MOGE3_MODEL: "MoGe-3 Giant (~5.0 GB, joint depth & normals)",
}
SOUNDSTAGE_DEPTH_FOCAL_KEY = "soundstage_depthpro2_focal"
DEFAULT_SOUNDSTAGE_DEPTH_MODEL = "depthpro2-l"
SOUNDSTAGE_NORMAL_MODEL_OFF = "off"
SOUNDSTAGE_NORMAL_MODEL_KEYS = {
    SOUNDSTAGE_MOGE3_MODEL: "soundstage_moge3_vitg",
}
SOUNDSTAGE_NORMAL_MODEL_LABELS = {
    SOUNDSTAGE_NORMAL_MODEL_OFF: "Off (derive from depth)",
    SOUNDSTAGE_MOGE3_MODEL: "MoGe-3 Giant (~5.0 GB, best quality)",
}
DEFAULT_SOUNDSTAGE_NORMAL_MODEL = SOUNDSTAGE_MOGE3_MODEL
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
    *(k for k in SOUNDSTAGE_NORMAL_MODEL_KEYS.values() if k not in SOUNDSTAGE_DEPTH_MODEL_KEYS.values()),
    "remake_swap_lora",
    "remake_edit_lora",
    *FLUX3_MODEL_KEYS,
    *MOSS_IMAGE_MODEL_KEYS,
    *FIBO2_MODEL_KEYS,
    *MING_IMAGE_MODEL_KEYS,
    "ming_image_layer_bf16",
    "ming_image_layer_int8",
    "ming_image_layer_text_bf16",
    "ming_image_layer_text_int8",
    "ming_image_layer_text_w4a8",
    *NEMOTRON_IMAGE_MODEL_KEYS,
    *IDEOGRAM46_MODEL_KEYS,
    *DRAMA3_ASR_MODEL_KEYS,
    *DRAMA3_COMFY_MODEL_KEYS,
    *BASALT_LLM_MODEL_KEYS,
    "lightvae_encoder",
    "lightvae_decoder",
    "lightvae_decoder_int8",
    "veda_t2va",
    "veda_r2va",
    "semantic_bridge_v1",
    "codecopsd_ref2va_lora",
    "silent_acting_lora",
    "singularity_v3_r32_lora",
    *QWEN35_H3_ADAPTER_KEYS,
    *H3_OPTIONAL_TEXT_ENCODER_KEYS,
    "video_vae_int8",
    "video_vae_lynnreal_int8",
    "video_vae_sol_int8",
    "video_vae_crisp_int8",
    "video_vae_trt_encoder",
    "video_vae_trt_decoder",
    "video_vae_trt_decoder_data",
    "image_vae_500k",
    "pdmd_4step_lora",
    "dmad_4step_lora",
    "dmad_8step_lora",
    "pika_flex_fl2va_lora",
    "pika_flex_ref2va_lora",
    "turbo_8step_lora",
    "turbo_8step_ref_lora",
    *TURBO_FUSION_MODEL_KEYS,
    "larry_turbo_lora",
    "h3_latent_upscaler_3d_bf16",
    "h3_latent_upscaler_3d_fp16",
    "h3_temporal_upscaler_4x_v2",
    "h3_temporal_upscaler_4x_v3",
    *LAZY_POSTPROCESS_MODEL_KEYS,
    *LTX25_MODEL_KEYS,
    *LTX25_OFFICIAL_WORKFLOW_MODEL_KEYS,
    *MUSIC3_MODEL_KEYS,
    *YUE2_MODEL_KEYS,
    *ACE_MUSIC_FLASH_MODEL_KEYS,
    *QWEN_IMAGE21_MODEL_KEYS,
)
SHARED_MODEL_KEYS = tuple(
    key
    for key in MODEL_SPECS
    if key not in PROFILE_MODEL_KEY_SET and key not in LAZY_OPTIONAL_MODEL_KEYS
)
PRELOAD_MODEL_KEYS = (
    *PRELOAD_PROFILE_MODEL_KEYS,
    # Keep provisioning aligned with the UI's initial preset.
    DEFAULT_H3_TEXT_ENCODER_KEY,
    "larry_turbo_lora",
    "h3_latent_upscaler_3d_fp32",
    *SHARED_MODEL_KEYS,
)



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
        "video_vae_crisp_int8": MODEL_SPECS["video_vae_crisp_int8"].local_name,
        "video_vae_sol_int8_source": MODEL_SPECS["video_vae_sol_int8"].source,
        "video_vae_crisp_int8_source": MODEL_SPECS["video_vae_crisp_int8"].source,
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
        "dmad_8step_lora": MODEL_SPECS["dmad_8step_lora"].local_name,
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

