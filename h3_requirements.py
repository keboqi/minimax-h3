#!/usr/bin/env python3
"""Shared dependency compatibility policy for MiniMax H3 deployments."""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePath, PureWindowsPath
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import urlopen


TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
TORCH_VERSION = "2.11.0"
TORCHVISION_VERSION = "0.26.0"
TORCHAUDIO_VERSION = "2.11.0"
TENSORRT_PACKAGE = "tensorrt-cu13>=11.2,<12"
NUMPY_VERSION = "1.26.4"
SCIPY_VERSION = "1.15.3"
# Keep the validated Hub 1.x stack; newer Transformers releases allow Hub 2.x
# but require a separate model-loading and kernels compatibility review.
HUGGINGFACE_HUB_REQUIREMENT = "huggingface-hub>=1.5,<2"
# Transformers' fine-grained FP8 loader requires this exact minor release.
KERNELS_VERSION = "0.16.0"
# Transformers 5.15-5.17 accept kernels 0.16; 5.18 and later require 0.17.
TRANSFORMERS_REQUIREMENT = "transformers>=4.57.1,<5.18"
DIFFUSERS_REQUIREMENT = "diffusers>=0.36,<0.37"
OPENCV_VERSION = "4.11.0.86"
# Pinned LTXVideo uses torch.nn.functional.pad instead of Kornia's removed
# pyramid.pad export.
KORNIA_VERSION = "0.8.3"
KORNIA_RS_VERSION = "0.1.14"
# New LTX HDR nodes require these packages. Later releases require NumPy 2,
# so keep their versions compatible with the pinned NumPy 1.26/CUDA stack.
LTX_HDR_REQUIREMENTS = ("colour-science==0.4.6", "openimageio==3.0.12.0")
# Media's Download from a URL. Sites change often, so yt-dlp keeps only a floor;
# Deno (from PyPI) runs yt-dlp's YouTube challenge solver without a system runtime.
VIDEO_DOWNLOAD_REQUIREMENTS = ("yt-dlp[default]>=2026.8.19", "deno>=2.5")
PLAYWRIGHT_REQUIREMENT = "playwright==1.62.0"  # Soundstage stage-frame capture.
TIMM_REQUIREMENT = "timm>=1.0.27,<1.1"
DEPTH_PRO2_EXTRA_REQUIREMENTS = ("pillow-heif>=0.20", "av>=14.1")
H3_AUDIO_T8_REPO = "https://github.com/T8mars/comfyui-minimax-h3-audio-T8.git"
H3_AUDIO_T8_REF = "523e1af41530d83bc5e38825d43b8d48430669d3"  # v1.110.0: Director reference scopes, footage ingest & AV fixes

# ComfyUI main after v0.49.0: ACE Music V1 Flash comfy-kitchen fix (#18428),
# SAM 3 / 3.1 detection & object-pointer fixes (#18394, #18453), seamless tiling (#18431),
# quantized weight dequant/GEMM optimizations (#18415, #17861), and comfy-kitchen 0.2.44.
COMFY_REF = "d165b10a4d38dd71a2e3202429fe8ce187b2cfb5"
# Keep these versions aligned with the pinned ComfyUI requirements.
COMFY_KITCHEN_VERSION = "0.2.44"
COMFY_FRONTEND_VERSION = "1.61.21"
# Drama 3 speech supports SGLang-Omni or ComfyUI-Drama3; this node pack supplies both
# Qwen3-ASR transcription nodes and ComfyUI Drama 3 speech generation/codec nodes.
DRAMA3_REPO = "https://github.com/PedroMarinhoDev/ComfyUI-Drama3.git"
# 2026-10-29 weights support (line_head.weight), pin_experts, Speed Options, voice_guidance.
DRAMA3_REF = "cb44d7cbbe80f51611153579df58da69ee9dc01f"
# ReCaVSR native ComfyUI streaming video super-resolution (Wan2.2 TI2V-5B + FlashDecoder).
RECAVSR_REPO = "https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR.git"
RECAVSR_REF = "831769467c89b35ee47926189ac8189be63883d1"
# Nemotron-Labs-Image-30B-A3B native ComfyUI autoregressive image generation nodes.
NEMOTRON_IMAGE_REPO = "https://github.com/PedroMarinhoDev/ComfyUI-Nemotron-Image.git"
NEMOTRON_IMAGE_REF = "8f0d8e2d26814d815adbc1d93a3935e5faf417c7"
# Kandinsky 6.0 Video SR standalone ComfyUI custom nodes (under comfyui/ subdirectory).
KANDINSKY_VSR_REPO = "https://github.com/kandinskylab/kandinsky-video-sr.git"
KANDINSKY_VSR_REF = "45594943c2929538392ca3bf6272621b6dc7740c"
# Kandinsky ImageSR 2.0 requires diffusers>=0.41 and transformers>=5.20, so it runs
# in its own isolated venv beside ComfyUI.
KANDINSKY_IMAGESR_REPO = "https://github.com/kandinskylab/kandinsky-image-sr.git"
KANDINSKY_IMAGESR_REF = "908daa1a26cf942b1ecb06a0b02cab5776e39bb6"
KANDINSKY_IMAGESR_READY_MARKER = "h3-kandinsky-imagesr-ready.txt"
KANDINSKY_IMAGESR_PYTHON = "3.12"
KANDINSKY_IMAGESR_REQUIREMENTS = (
    f"torch=={TORCH_VERSION}",
    f"torchvision=={TORCHVISION_VERSION}",
    "accelerate>=0.31.0",
    "diffusers>=0.41.0",
    "huggingface-hub>=1.32,<2",
    "hf-xet>=1.1",
    "numpy>=1.26",
    "Pillow>=10.0,<13",
    "safetensors>=0.8",
    "transformers>=5.20,<6",
    "click>=8.1",
    "loguru>=0.7",
    "omegaconf>=2.3",
    "pydantic>=2.0",
)
KANDINSKY_IMAGESR_SMOKE = (
    "import torch, diffusers, transformers, accelerate, safetensors, hf_xet; "
    "from kandinsky_image_sr import KandinskyImageSRPipeline; "
    "from kandinsky_image_sr.png import save_png; "
    "assert torch.version.cuda, 'Kandinsky ImageSR installed CPU-only Torch'; "
    "assert callable(KandinskyImageSRPipeline.from_pretrained) and callable(save_png)"
)
# Baidu Unlimited-SVG (DeepSeek-OCR / MoE) requires transformers==4.46.3 and
# tokenizers==0.20.3, so it runs in its own isolated venv beside ComfyUI.
UNLIMITED_SVG_HF_REPO = "baidu/Unlimited-SVG"
UNLIMITED_SVG_HF_REVISION = "b75458ab68df9088cbb3ad64db7ea59ac6d062d6"
UNLIMITED_SVG_READY_MARKER = "h3-unlimited-svg-ready.txt"
UNLIMITED_SVG_PYTHON = "3.12"
UNLIMITED_SVG_REQUIREMENTS = (
    f"torch=={TORCH_VERSION}",
    f"torchvision=={TORCHVISION_VERSION}",
    "transformers==4.46.3",
    "tokenizers==0.20.3",
    "safetensors>=0.8",
    "Pillow>=10.0,<14",
    "einops>=0.8.2",
    "addict>=2.4.0",
    "easydict>=1.14",
    "accelerate>=1.0",
    "requests>=2.32",
    "huggingface-hub==0.36.0",
    "hf-xet>=1.1",
)
UNLIMITED_SVG_SMOKE = (
    "import torch, torchvision, transformers, tokenizers, safetensors, einops, addict, easydict, accelerate, huggingface_hub; "
    "from PIL import Image, ImageOps; "
    "assert torch.version.cuda, 'Unlimited-SVG installed CPU-only Torch'; "
    "assert transformers.__version__ == '4.46.3'"
)
# Shengshu Vidu S3 (Avatar + Editing): requires Python 3.14, PyTorch 2.11+cu130,
# NumPy >=2.2.1, Transformers 4.57.x, and prebuilt cp314 SageAttention/FlashAttention wheels,
# so it runs in its own isolated venv beside ComfyUI (single-GPU staged inference).
VIDU_S3_REPO = "https://github.com/shengshu-ai/Vidu-S3.git"
VIDU_S3_REF = "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85"
VIDU_S3_HF_REPO = "GensPI/Vidu-S3"
VIDU_S3_TEXT_ENCODER_REPO = "google/t5gemma-9b-9b-prefixlm-it"
VIDU_S3_VIDEO_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
VIDU_S3_VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
VIDU_S3_WAV2VEC_REPO = "facebook/wav2vec2-base-960h"
VIDU_S3_READY_MARKER = "h3-vidu-s3-ready.txt"
VIDU_S3_PYTHON = "3.14"
VIDU_S3_TORCH_WHEEL = (
    "torch @ https://download-r2.pytorch.org/whl/cu130/"
    "torch-2.11.0%2Bcu130-cp314-cp314-manylinux_2_28_x86_64.whl"
    "#sha256=6ccc36928fd17c86011b46fb81bd2c85475f1fbf967dde758672d6a8d83a212a"
)
VIDU_S3_SAGEATTENTION_WHEEL = (
    "sageattention @ https://github.com/shengshu-ai/Vidu-S3/releases/download/"
    "attention-wheels-cu130-cp314-v2/sageattention-2.2.0-cp314-cp314-linux_x86_64.whl"
    "#sha256=5c788eabb75c23bf5017a5246723780a677160664aa73d44ddaa641f5cc2ead2"
)
VIDU_S3_FLASH_ATTN_WHEEL = (
    "flash-attn @ https://github.com/shengshu-ai/Vidu-S3/releases/download/"
    "attention-wheels-cu130-cp314-v2/flash_attn-2.8.3.post2-cp314-cp314-linux_x86_64.whl"
    "#sha256=d18c9a9f7fe9a5f29484e683e8c7f9848c8c053bc63bd42c6310ab0e1a24cb8a"
)
VIDU_S3_EXTRA_REQUIREMENTS = (
    "hf-xet>=1.1",
)
VIDU_S3_SMOKE = (
    "import torch, triton, sageattention, flash_attn, transformers, safetensors, av, soundfile, imageio_ffmpeg; "
    "from engine.transformer import build_vidu_s3_model, ViduS3AvatarBackboneRequest, ViduS3EditingBackboneRequest; "
    "from engine.text_encoder import T5GemmaTextEncoder; "
    "from engine.video_vae.wvae.wvae_processor import WVAEProcessor; "
    "from engine.timeline import parse_prompt_timeline, load_avatar_reference_timeline; "
    "assert torch.version.cuda, 'Vidu S3 installed CPU-only Torch'; "
    "assert callable(build_vidu_s3_model)"
)
# Drama 3 backend, isolated from ComfyUI's Torch stack.
DRAMA3_SGLANG_TORCH_BACKEND = "cu130"
DRAMA3_SGLANG_PYTHON = "3.12"
# SGLang-Omni main (2026-12-14): Drama 3 kernel fusion + chunk decode (#3630),
# CUDA-graph reference encodes (#3647), tensor parallelism (#3717), Fish Audio S2-Pro
# TTS, and Fish Audio Realtime1-Mini Thinker + ATD (#5261, #5264, #5265, #5268).
DRAMA3_SGLANG_OMNI_REPO = "https://github.com/sgl-project/sglang-omni.git"
DRAMA3_SGLANG_OMNI_REF = "9563428e5a9c427ead98cf0372fe7184d3908bf9"
DRAMA3_HF_REPO = "fishaudio/drama-3"
# October 29 FP8 repack; revision-specific directories invalidate older caches.
DRAMA3_HF_REVISION = "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"
# Opt-in official 4-bit GPTQ quantization (H3_DRAMA3_SGLANG_CHECKPOINT=int4): 24 GB to
# download instead of 41.5 GB and 20.8 GiB of engine weights instead of 37 GiB, about
# 8% slower per request at the same WER (SGLang-Omni's Drama 3 cookbook).
DRAMA3_INT4_HF_REPO = "fishaudio/drama-3-int4"
DRAMA3_INT4_HF_REVISION = "a6f588691a13b6607cb09f9800556487ab7aa0fe"
# Fish Audio S2-Pro (4.5B Dual-AR TTS): lightweight Drama 3-tag-compatible alternative
# served through the shared SGLang-Omni environment (~9.1 GB weights).
S2_PRO_HF_REPO = "fishaudio/s2-pro"
S2_PRO_HF_REVISION = "1de9996b6be38b745688de084d87a5633f714e4e"
# Fish Audio Realtime1-Mini (35B-A3B Thinker + 4.86B ATD): speech-in audio reasoning
# paired with S2-Pro TTS for Podcast Studio.
FISH_REALTIME_THINKER_HF_REPO = "fishaudio/realtime1-mini-thinker"
FISH_REALTIME_THINKER_HF_REVISION = "ef956067ef3ec89fc59d9391719b5472854d8a59"
FISH_REALTIME_ATD_HF_REPO = "fishaudio/realtime1-mini-atd"
FISH_REALTIME_ATD_HF_REVISION = "86d58f08907d3c9f304eff936109f586516fb2d2"
# Shared vLLM-Omni serving stack for Breeze-TTS-2 and Haru full-duplex Podcast Studio.
# vLLM-Omni main after v0.34.0 on vLLM 0.34.0: adds native Haru-122B / Haru-122B-NVFP4
# + Haru-4B Model Runner V2 support (#11069, #11685) and resolved_gpu_memory_utilization
# alongside Breeze-TTS-2, eliminating the external `haru-speech-vllm` plugin (MRv1-only).
VLLM_OMNI_VERSION = "0.34.0"
VLLM_OMNI_REPO = "https://github.com/vllm-project/vllm-omni.git"
VLLM_OMNI_REF = "f2fd25ed47e3fff321b753a221d4f2cf4ba28965"
# Breeze-TTS-2 (BreezeBlue Research & Non-Commercial License): ComfyUI node pack and vLLM-Omni serving.
BREEZE_TTS2_COMFY_REPO = "https://github.com/Saganaki22/ComfyUI-Breeze-TTS-2.git"
BREEZE_TTS2_COMFY_REF = "0a7f8db7990439d417f8d04f1629785aa35dd120"
BREEZE_TTS2_HF_REPO = "BreezeBlue/Breeze-TTS-2"
BREEZE_TTS2_HF_REVISION = "3e28c5151381a722f1d8661b4118c298caa77aa4"
VLLM_OMNI_READY_MARKER = "h3-vllm-omni-ready.txt"
VLLM_OMNI_PYTHON = "3.12"
VLLM_OMNI_REQUIREMENTS = (
    f"vllm=={VLLM_OMNI_VERSION}",
    f"vllm-omni @ git+{VLLM_OMNI_REPO}@{VLLM_OMNI_REF}",
    "hf-xet>=1.1",
    "soundfile>=0.13",
    "requests>=2.32",
)
VLLM_OMNI_SMOKE = (
    "import importlib.util, pathlib, torch, vllm, vllm_omni, soundfile, hf_xet; "
    "from vllm.plugins import load_general_plugins; "
    "from vllm.model_executor.models import ModelRegistry; "
    "import vllm_omni.transformers_utils.configs; "
    "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
    "from vllm_omni.model_executor.models.haru.configuration_haru import HaruConfig; "
    "from vllm_omni.config.pipeline_registry import OMNI_PIPELINES; "
    "from vllm_omni.entrypoints.cli.main import main; "
    "assert importlib.util.find_spec('haru_vllm') is None, 'Stale haru-speech-vllm plugin must be uninstalled'; "
    "load_general_plugins(); "
    "assert torch.version.cuda, 'vLLM-Omni installed CPU-only Torch'; "
    "assert CONFIG_MAPPING['haru'] is HaruConfig, f'Expected native HaruConfig, got {CONFIG_MAPPING[\"haru\"]}'; "
    "assert 'vllm_omni.model_executor.models.haru' in str(ModelRegistry.models['HaruForConditionalGeneration']), "
    "f'Haru model registry mismatch: {ModelRegistry.models[\"HaruForConditionalGeneration\"]}'; "
    "assert 'vllm_omni.model_executor.models.haru.duplex.plugin' in str(OMNI_PIPELINES['haru'].duplex_plugin); "
    "assert 'breeze' in OMNI_PIPELINES; "
    "deploy = pathlib.Path(vllm_omni.__file__).resolve().parent / 'deploy'; "
    "missing = [n for n in ('haru.yaml', 'haru_122b.yaml', 'haru_122b_nvfp4.yaml', 'breeze_tts_2.yaml') "
    "if not (deploy / n).is_file()]; "
    "assert not missing, f'Missing native deploy configs in {deploy}: {missing}'; "
    "assert callable(main)"
)
# Backward-compatible aliases
BREEZE_OMNI_READY_MARKER = VLLM_OMNI_READY_MARKER
BREEZE_OMNI_PYTHON = VLLM_OMNI_PYTHON
BREEZE_OMNI_REQUIREMENTS = VLLM_OMNI_REQUIREMENTS
BREEZE_OMNI_SMOKE = VLLM_OMNI_SMOKE
WSPROTO_VERSION = "1.2.0"
# Drama 3 speaker vocal effects; without it they fall back to cruder scipy versions.
PEDALBOARD_VERSION = "0.9.19"
# Face refine's YOLO face detector. AGPL-3.0, used as an installed runtime dependency.
ULTRALYTICS_VERSION = "8.4.188"
# CodecOPSD codec pruning requires imageio-ffmpeg's exact ffmpeg 7.0.2 / x264 build.
IMAGEIO_FFMPEG_VERSION = "0.7.0"
GRADIO_VERSION = "6.31.0"
LTX25_WORKFLOW_FILENAMES = (
    "LTX-2.5_T2V_I2V_Single_Stage_Distilled.json",
    "LTX-2.5_T2V_I2V_Two_Stage_Distilled.json",
    "LTX-2.5_A2V_Two_Stage_Distilled.json",
    "LTX-2.5_T2A_Single_Stage_Distilled.json",
    "LTX-2.5_ICLoRA_Ingredients_Single_Stage_Distilled.json",
    # Template only: needs the dev transformer and alpha-gen IC-LoRA (not provisioned).
    "LTX-2.5_ICLoRA_AlphaGen_Chunked_Full.json",
    "LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json",
    "LTX-2.5_ICLoRA_Motion_Track_Distilled.json",
    "LTX-2.5_ICLoRA_Inpaint_Two_Stage_Distilled.json",
    "LTX-2.5_ICLoRA_Outpaint_Two_Stage_Distilled.json",
    "LTX-2.5_ICLoRA_Union_Control_Distilled.json",
    "LTX-2.5_V2V_TiledFusion_Native_4K_8K.json",
    "LTX-2.5_V2V_TiledFusion_Upscale.json",
)

ABI_CONSTRAINTS = (
    f"torch=={TORCH_VERSION}",
    f"torchvision=={TORCHVISION_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
    f"numpy=={NUMPY_VERSION}",
    f"scipy=={SCIPY_VERSION}",
)
# Node installs must not move Transformers and kernels apart. They use --upgrade,
# often with --no-deps, so a package a node lists without a version needs its limit
# here: otherwise it jumps past what the rest of the environment requires.
INSTALL_CONSTRAINTS = (
    *ABI_CONSTRAINTS,
    HUGGINGFACE_HUB_REQUIREMENT,
    TRANSFORMERS_REQUIREMENT,
    f"kernels=={KERNELS_VERSION}",
    DIFFUSERS_REQUIREMENT,
    "pillow<13",  # Gradio's own limit.
    # All three distributions share the cv2 folder, so they must match. Newer
    # releases require NumPy 2, and --no-deps steps would not notice.
    f"opencv-python=={OPENCV_VERSION}",
    f"opencv-python-headless=={OPENCV_VERSION}",
    f"opencv-contrib-python=={OPENCV_VERSION}",
    f"imageio-ffmpeg=={IMAGEIO_FFMPEG_VERSION}",
)

PINNED_REQUIREMENTS = frozenset(
    {"torch", "torchvision", "torchaudio", "numpy", "scipy", "huggingface-hub"}
)


def sync_ltx25_workflows(source: Path, destination: Path) -> tuple[Path, ...]:
    """Install the exact official LTX 2.5 templates from the pinned node."""
    source = Path(source)
    destination = Path(destination)
    discovered = {path.name for path in source.glob("*.json")}
    expected = set(LTX25_WORKFLOW_FILENAMES)
    if discovered != expected:
        missing = sorted(expected - discovered)
        extra = sorted(discovered - expected)
        raise RuntimeError(
            "Official LTX 2.5 workflow set does not match the pinned release; "
            f"missing={missing}, extra={extra}"
        )

    destination.mkdir(parents=True, exist_ok=True)
    installed = []
    for filename in LTX25_WORKFLOW_FILENAMES:
        target = destination / filename
        shutil.copy2(source / filename, target)
        installed.append(target)
    return tuple(installed)


def comfy_frontend_static_references(content: str) -> list[str]:
    """Return immutable browser assets referenced by a ComfyUI index."""
    candidates = re.findall(
        r"(?i)\b(?:href|src)\s*=\s*[\"']([^\"']+)",
        content,
    )
    references = []
    for candidate in candidates:
        parsed = urlsplit(candidate)
        if candidate.startswith(("//", "#")) or parsed.scheme or not parsed.path:
            continue
        normalized = parsed.path.lstrip("/").removeprefix("./")
        # user.css and api/userdata/user.css are optional, runtime-served files.
        # Hashed assets and the icon stylesheet must exist in the frontend wheel.
        if normalized.startswith("assets/") or normalized == (
            "materialdesignicons.min.css"
        ):
            references.append(candidate)
    return references


def comfy_frontend_package_is_ready() -> bool:
    """Validate assets using the same containment rule as aiohttp static."""
    try:
        if version("comfyui-frontend-package") != COMFY_FRONTEND_VERSION:
            return False
        import comfyui_frontend_package
    except (ImportError, PackageNotFoundError):
        return False

    root = Path(resources.files(comfyui_frontend_package) / "static")
    index = root / "index.html"
    if not index.is_file():
        return False
    try:
        content = index.read_text(encoding="utf-8")
    except OSError:
        return False

    references = comfy_frontend_static_references(content)
    try:
        resolved_root = root.resolve(strict=True)
        resolved_assets = [
            (root / urlsplit(reference).path.lstrip("/").removeprefix("./")).resolve(
                strict=True
            )
            for reference in references
        ]
    except (OSError, RuntimeError):
        return False
    return bool(resolved_assets) and all(
        asset.is_file() and asset.is_relative_to(resolved_root)
        for asset in resolved_assets
    )


def probe_comfy_frontend(base_url: str, timeout: float = 5) -> int:
    """Fetch a ComfyUI index and all immutable assets; return asset count."""
    index_url = base_url.rstrip("/") + "/"
    with urlopen(index_url, timeout=timeout) as response:
        if response.status >= 400:
            raise RuntimeError(f"ComfyUI index returned HTTP {response.status}")
        content = response.read().decode(
            response.headers.get_content_charset() or "utf-8",
            errors="replace",
        )

    references = comfy_frontend_static_references(content)
    if not references:
        raise RuntimeError("ComfyUI index did not reference any static assets")
    for reference in references:
        asset_url = urljoin(index_url, reference)
        with urlopen(asset_url, timeout=timeout) as response:
            if response.status >= 400:
                raise RuntimeError(
                    f"ComfyUI asset returned HTTP {response.status}: {asset_url}"
                )
    return len(references)


def probe_comfy_workflow(base_url: str, timeout: float = 5) -> int:
    """Fetch one bundled nested workflow through ComfyUI's userdata route."""
    relative_path = f"workflows/LTX 2.5/{LTX25_WORKFLOW_FILENAMES[3]}"
    workflow_url = urljoin(
        base_url.rstrip("/") + "/",
        "api/userdata/" + quote(relative_path, safe=""),
    )
    with urlopen(workflow_url, timeout=timeout) as response:
        if response.status >= 400:
            raise RuntimeError(
                f"ComfyUI workflow returned HTTP {response.status}: {workflow_url}"
            )
        content = response.read()
    if not content:
        raise RuntimeError(f"ComfyUI workflow was empty: {workflow_url}")
    return len(content)


def requirement_name(line: str) -> str | None:
    """Return a normalized package name for a requirement-file line."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    # Keep options, includes, URLs, and editable requirements untouched. They
    # are not safely comparable to one of our pinned package names.
    if stripped.startswith(("-", "http://", "https://", "git+")):
        return None

    name = re.split(r"[<>=!~;\[\s]", stripped, maxsplit=1)[0]
    return name.lower().replace("_", "-") or None


def filter_pinned_requirements(
    lines: Iterable[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Remove protected packages and report the skipped entries."""
    filtered: list[str] = []
    skipped: list[tuple[str, str]] = []
    for line in lines:
        package = requirement_name(line)
        if package in PINNED_REQUIREMENTS:
            skipped.append((package, line.strip()))
        else:
            filtered.append(line)
    return filtered, skipped


DRAMA3_SGLANG_READY_MARKER = "h3-soundstage-ready.txt"

DRAMA3_SGLANG_SMOKE = (
    "import importlib.metadata as m, torch; "
    "assert torch.version.cuda, 'SGLang-Omni installed CPU-only Torch'; "
    "print('sglang', m.version('sglang'), 'sglang-omni', m.version('sglang-omni'), 'cuda', torch.version.cuda)"
)


# Mirrors sglang-omni's [tool.uv] override-dependencies for Linux.
DRAMA3_SGLANG_OVERRIDES = "protobuf>=6.33.5,<7.0.0\n"
# Bytecode compiled at install time; otherwise each fresh container (Modal bakes the
# venv into its image) compiles torch, sglang and transformers in every stage process.
DRAMA3_SGLANG_PIP_FLAGS = ("--prerelease=allow", "--compile-bytecode")


def drama3_sglang_fingerprint() -> str:
    """Identifies an installed SGLang-Omni environment built from these exact pins."""
    import hashlib

    pins = "|".join((DRAMA3_SGLANG_PYTHON, DRAMA3_SGLANG_OMNI_REPO, DRAMA3_SGLANG_OMNI_REF,
                     DRAMA3_SGLANG_TORCH_BACKEND, DRAMA3_SGLANG_OVERRIDES, *DRAMA3_SGLANG_PIP_FLAGS))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def drama3_sglang_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install steps for the SGLang-Omni Drama 3 environment (image build and first use)."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / "bin" / "python")
    overrides = str(base / "h3-overrides.txt")
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", DRAMA3_SGLANG_PYTHON, "--seed", str(base)],
        # The [fishaudio] extra's descript-audiotools pins protobuf<3.20, while SGLang
        # needs >=6.30. The project overrides it in [tool.uv], which uv ignores for a
        # git-URL install, so apply the same override explicitly.
        [python, "-c", f"open({overrides!r}, 'w').write({DRAMA3_SGLANG_OVERRIDES!r})"],
        # SGLang-Omni pins Torch 2.14.1; select CUDA wheels on GPU-less builders.
        [*uv, "pip", "install", "--python", python, *DRAMA3_SGLANG_PIP_FLAGS,
         f"--torch-backend={DRAMA3_SGLANG_TORCH_BACKEND}", "--overrides", overrides,
         f"sglang-omni[fishaudio] @ git+{DRAMA3_SGLANG_OMNI_REPO}@{DRAMA3_SGLANG_OMNI_REF}"],
        [python, "-c", DRAMA3_SGLANG_SMOKE],
    ]


NEMOTRON_READY_MARKER = "h3-nemotron-ready.txt"
NEMOTRON_PYTHON = "3.13"
# NVIDIA's NVFP4 recipe installs NeMo Speech's locked vLLM stack (vLLM 0.32, CUDA 13) from main;
# this is main as of 2026-10-31, pinned so first-use installs match the Modal image.
NEMOTRON_SPEECH_REPO = "https://github.com/NVIDIA-NeMo/Speech.git"
NEMOTRON_SPEECH_REF = "a837f4e588ca778f46e586a8ad1acf5dc9a244a7"
# Installed without dependencies, as the recipe does: PyAV decodes audio, and vLLM needs
# OpenCV, which NeMo's dependency settings exclude.
NEMOTRON_EXTRA_PACKAGES = ("av==19.0.2", "opencv-python-headless==5.0.0.93")
NEMOTRON_SMOKE = (
    "import importlib.metadata as m, torch; import nemo.collections.speechlm2.vllm.salm.ctc_serving; "
    "assert torch.version.cuda, 'NeMo Speech installed CPU-only Torch'; "
    "print('vllm', m.version('vllm'), 'cuda', torch.version.cuda)"
)


def nemotron_fingerprint() -> str:
    """Identifies an installed Nemotron environment built from these exact pins."""
    import hashlib

    pins = "|".join((NEMOTRON_PYTHON, NEMOTRON_SPEECH_REPO, NEMOTRON_SPEECH_REF, *NEMOTRON_EXTRA_PACKAGES,
                     NEMOTRON_SMOKE))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def nemotron_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install steps for Nemotron's vLLM environment (image build and first use; Linux only).

    NeMo Speech is installed editable, so its checkout stays beside the venv.
    """
    base = venv if isinstance(venv, PurePath) else Path(venv)
    source = str(base.with_name(base.name + "-src"))
    python = str(base / "bin" / "python")
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        ["rm", "-rf", source],
        ["git", "clone", "--filter=blob:none", NEMOTRON_SPEECH_REPO, source],
        ["git", "-C", source, "checkout", "--detach", NEMOTRON_SPEECH_REF],
        [*uv, "venv", "--clear", "--python", NEMOTRON_PYTHON, "--seed", str(base)],
        ["env", f"UV_PROJECT_ENVIRONMENT={base}", *uv, "sync", "--directory", source,
         "--extra", "asr", "--extra", "vllm", "--locked", "--no-install-project"],
        [*uv, "pip", "install", "--python", python, "--no-deps", "-e", source],
        [*uv, "pip", "install", "--python", python, "--no-deps", *NEMOTRON_EXTRA_PACKAGES],
        [python, "-c", NEMOTRON_SMOKE],
    ]


AUDIO_TOOLS_READY_MARKER = "h3-audio-tools-ready.txt"
AUDIO_TOOLS_PYTHON = "3.12"
STABLE_AUDIO_TOOLS_REPO = "https://github.com/Stability-AI/stable-audio-tools.git"
# Pinned: an unpinned main moved its imports without changing the fingerprint.
STABLE_AUDIO_TOOLS_REF = "3241adba4fc2a85cf5b29d9eb68d42f40a28e820"
# Community FlashAttention 2.8.3 builds for this exact Torch/CUDA/Python ABI;
# Dao-AILab ships none for cu130 + Torch 2.11. Both models fall back to SDPA without it.
_FLASH_ATTN_RELEASES = "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download"
FLASH_ATTN_WHEELS = {
    "linux": (f"{_FLASH_ATTN_RELEASES}/v0.9.4/flash_attn-2.8.3%2Bcu130torch2.11-cp312-cp312-linux_x86_64.whl",
              "173b0e1a5d6a0becb4ce11b755605c4b20289a6d17816a00cfd7a69078c3e612"),
    "windows": (f"{_FLASH_ATTN_RELEASES}/v0.9.6/flash_attn-2.8.3%2Bcu130torch2.11-cp312-cp312-win_amd64.whl",
                "c779503a38ec91f8fed4cfd8b3446c1d1724df03fad13dad3997dc5fbed5f5fd"),
}
# Qwen VoiceDesign and Stable Audio 3 Medium share one interpreter and one resident
# worker. qwen-tts pins Transformers 4.57.3 (Hub < 1), which also provides
# stable-audio-tools' T5Gemma encoder; keep both outside ComfyUI's environment.
AUDIO_TOOLS_REQUIREMENTS = (
    "qwen-tts==0.1.1",
    f"torch=={TORCH_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
    f"torchvision=={TORCHVISION_VERSION}",
    f"numpy=={NUMPY_VERSION}",
    f"scipy=={SCIPY_VERSION}",
    "huggingface-hub>=0.34,<1",
    "hf-xet>=1.1",
    # stable-audio-tools' runtime imports (it installs with --no-deps).
    "alias-free-torch",
    "dill",
    "einops",
    "einops-exts",
    "importlib-resources",
    "nnAudio",
    "PyWavelets",
    # Its models.lora package imports a Lightning checkpoint callback at model load.
    "pytorch-lightning==2.5.5",
    "safetensors",
    "sentencepiece",
    "setuptools<81",
    "soundfile",
    "soxr",
    "torchsde",
    "tqdm",
    "v-diffusion-pytorch",
    "vector-quantize-pytorch",
)
AUDIO_TOOLS_SMOKE = (
    "import importlib.metadata as m, inspect, torch, soundfile, hf_xet; "
    "from qwen_tts import Qwen3TTSModel; "
    # The worker's own imports: model loading pulls in diffusion, DiT and LoRA modules.
    "import stable_audio_tools.models.diffusion, stable_audio_tools.inference.generation; "
    "from stable_audio_tools.models.transformer import TransformerBlock; "
    "from transformers import T5GemmaEncoderModel; "
    "assert torch.version.cuda, 'Audio tools installed CPU-only Torch'; "
    "assert callable(Qwen3TTSModel.generate_voice_design); "
    "assert 'local_add_cond_dim' in inspect.signature(TransformerBlock.__init__).parameters, "
    "'stable-audio-tools is missing Stable Audio 3 local_add_cond_dim support'; "
    # Builders have no GPU, so check the wheel without loading its CUDA extension.
    "print('flash-attn', m.version('flash-attn'))"
)


def flash_attn_wheel(windows: bool) -> str:
    url, digest = FLASH_ATTN_WHEELS["windows" if windows else "linux"]
    return f"flash-attn @ {url}#sha256={digest}"


def audio_tools_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal audio tools environment."""
    import hashlib

    wheels = (part for wheel in FLASH_ATTN_WHEELS.values() for part in wheel)
    pins = "|".join((AUDIO_TOOLS_PYTHON, *AUDIO_TOOLS_REQUIREMENTS, STABLE_AUDIO_TOOLS_REPO,
                     STABLE_AUDIO_TOOLS_REF, *wheels, TORCH_INDEX, AUDIO_TOOLS_SMOKE))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def audio_tools_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install VoiceDesign, stable-audio-tools (--no-deps, pinned) and FlashAttention together."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    windows = isinstance(base, PureWindowsPath)
    python = str(base / ("Scripts/python.exe" if windows else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", AUDIO_TOOLS_PYTHON, "--seed", str(base)],
        # Use the index URL: older uv releases do not recognize --torch-backend=cu130.
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *AUDIO_TOOLS_REQUIREMENTS],
        [*uv, "pip", "install", "--python", python, "--no-deps",
         f"git+{STABLE_AUDIO_TOOLS_REPO}@{STABLE_AUDIO_TOOLS_REF}", flash_attn_wheel(windows)],
        [python, "-c", AUDIO_TOOLS_SMOKE],
    ]


MOSS_PYTHON_READY_MARKER = "h3-moss-python-ready.txt"
MOSS_PYTHON_VERSION = "3.12"
MOSS_PYTHON_REVISION = "61bc29cd4120be7b5d3b761b64cd5dff57263642"
MOSS_PYTHON_REQUIREMENTS = (
    "moss-transcribe-diarize @ https://github.com/OpenMOSS/MOSS-Transcribe-Diarize"
    f"/archive/{MOSS_PYTHON_REVISION}.tar.gz",
    "transformers==5.6.0",
    f"torch=={TORCH_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
)
MOSS_PYTHON_SMOKE = (
    "import torch; "
    "from transformers import AutoModelForCausalLM, AutoProcessor; "
    "from moss_transcribe_diarize.inference_utils import generate_transcription; "
    "assert torch.version.cuda, 'MOSS Python installed CPU-only Torch'"
)


def moss_python_fingerprint() -> str:
    import hashlib

    pins = "|".join((MOSS_PYTHON_VERSION, *MOSS_PYTHON_REQUIREMENTS, TORCH_INDEX, MOSS_PYTHON_SMOKE))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def moss_python_install_commands(venv: PurePath, uv: str | list[str] = "uv") -> list[list[str]]:
    python = str(venv / ("Scripts/python.exe" if isinstance(venv, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else uv
    return [
        [*uv, "venv", "--python", MOSS_PYTHON_VERSION, "--seed", str(venv)],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *MOSS_PYTHON_REQUIREMENTS],
        [python, "-c", MOSS_PYTHON_SMOKE],
    ]


# Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`, 2B Conformer ASR with native 10 ms
# word timestamps) uses `cohere_asr_v2`, added on transformers main (PR #51833), so it runs in its
# own isolated venv beside ComfyUI and Dub & Translate tools.
COHERE_TRANSCRIBE_HF_REPO = "CohereLabs/cohere-transcribe-2.0"
COHERE_TRANSCRIBE_HF_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"
COHERE_TRANSCRIBE_TRANSFORMERS_REPO = "https://github.com/huggingface/transformers.git"
COHERE_TRANSCRIBE_TRANSFORMERS_REF = "581cb5576f975c0d36a1d05a23ea41d0b5b7cc16"
COHERE_TRANSCRIBE_READY_MARKER = "h3-cohere-transcribe-ready.txt"
COHERE_TRANSCRIBE_PYTHON = "3.12"
COHERE_TRANSCRIBE_REQUIREMENTS = (
    f"torch=={TORCH_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
    f"transformers @ git+{COHERE_TRANSCRIBE_TRANSFORMERS_REPO}@{COHERE_TRANSCRIBE_TRANSFORMERS_REF}",
    "omnivad==0.2.13",
    "onnxruntime>=1.17",
    "accelerate>=0.34",
    "safetensors>=0.8",
    "huggingface-hub>=1.5",
    "hf-xet>=1.1",
    "numpy>=1.26",
    "scipy>=1.13",
    "soundfile",
    "librosa>=0.10",
)
COHERE_TRANSCRIBE_SMOKE = (
    "import torch, torchaudio, soundfile, librosa, hf_xet; "
    "from omnivad import OmniVAD; "
    "from torchaudio.functional import forced_align, merge_tokens; "
    "from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, "
    "CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor; "
    "assert torch.version.cuda, 'Cohere Transcribe installed CPU-only Torch'; "
    "assert callable(CohereAsrV2Processor.apply_transcription_request) "
    "and callable(CohereAsrV2Processor.align_word_timestamps)"
)


def cohere_transcribe_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal Cohere Transcribe 2.0 environment."""
    import hashlib

    pins = "|".join((
        COHERE_TRANSCRIBE_PYTHON,
        COHERE_TRANSCRIBE_TRANSFORMERS_REPO,
        COHERE_TRANSCRIBE_TRANSFORMERS_REF,
        *COHERE_TRANSCRIBE_REQUIREMENTS,
        TORCH_INDEX,
        COHERE_TRANSCRIBE_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def cohere_transcribe_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install Cohere Transcribe 2.0 in an isolated Transformers main + CUDA Torch venv."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", COHERE_TRANSCRIBE_PYTHON, "--seed", str(base)],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *COHERE_TRANSCRIBE_REQUIREMENTS],
        [python, "-c", COHERE_TRANSCRIBE_SMOKE],
    ]


DUB_TOOLS_READY_MARKER = "h3-dub-tools-ready.txt"
DUB_TOOLS_PYTHON = "3.12"
SR_CORRNET_REVISION = "7340365b9cc9a021bf7d400f52fce4b88593b67a"
# Dub & Translate's audio-separator, OmniVAD, Qwen3-ASR + ForcedAligner and Hy-MT share
# one interpreter. qwen-asr pins Transformers 4.57.6 (and audio-separator needs NumPy 2),
# so neither fits ComfyUI's environment or the VoiceDesign/Stable Audio one.
DUB_TOOLS_REQUIREMENTS = (
    "qwen-asr==0.0.6",
    "sr-corrnet-ss @ https://github.com/dmlguq456/SR_CorrNet_SS/archive/"
    f"{SR_CORRNET_REVISION}.tar.gz",
    "omnivad==0.2.13",
    "audio-separator==0.48.0",
    # audio-separator imports audioread but no longer gets it: librosa 0.11 made it optional.
    "audioread==3.1.0",
    "inworld-voice-isolation==1.0.0",
    "onnxruntime>=1.17",
    f"torch=={TORCH_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
    "huggingface-hub>=0.34,<1",
    "hf-xet>=1.1",
    "librosa>=0.10",
    "soundfile",
)
DUB_TOOLS_SMOKE = (
    "import torch, soundfile, librosa, hf_xet; "
    "from qwen_asr import Qwen3ASRModel; "
    "from sr_corrnet import SSInference; "
    "from omnivad import OmniVAD; "
    "from audio_separator.separator import Separator; "
    "from audio_separator.separator.architectures import mdx_separator, mdxc_separator; "
    "from inworld.voice_isolation import VoiceIsolator; "
    "from transformers import AutoModelForCausalLM; "
    "assert torch.version.cuda, 'Dubbing tools installed CPU-only Torch'; "
    "assert callable(Qwen3ASRModel.transcribe) and callable(SSInference.process_waveform) "
    "and callable(VoiceIsolator.isolate)"
)


def dub_tools_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal dubbing tools environment."""
    import hashlib

    pins = "|".join((DUB_TOOLS_PYTHON, *DUB_TOOLS_REQUIREMENTS, TORCH_INDEX, DUB_TOOLS_SMOKE))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def dub_tools_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install the dubbing tools with CUDA Torch from the shared index."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", DUB_TOOLS_PYTHON, "--seed", str(base)],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *DUB_TOOLS_REQUIREMENTS],
        [python, "-c", DUB_TOOLS_SMOKE],
    ]


# Nemotron 3 Diarization (open, ungated, up to 8 concurrent speakers) + optional Pyannote
# + WeSpeaker voice identity matching for transcribe-only ASR models (Qwen3-ASR, Cohere Transcribe 2.0).
# Runs in its own isolated venv because nemotron3_diarization uses Transformers main (>=5.24)
# and pyannote.audio 4.x pulls lightning and torchcodec, keeping dub-tools-venv clean.
NEMOTRON_DIARIZATION_MODEL_REPO = "nvidia/Nemotron-3-Diarization"
DIARIZATION_MODEL_REPO = "pyannote/speaker-diarization-community-1"
WESPEAKER_MODEL_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
DIARIZATION_READY_MARKER = "h3-diarization-ready.txt"
DIARIZATION_PYTHON = "3.12"
DIARIZATION_REQUIREMENTS = (
    f"torch=={TORCH_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
    f"transformers @ git+{COHERE_TRANSCRIBE_TRANSFORMERS_REPO}@{COHERE_TRANSCRIBE_TRANSFORMERS_REF}",
    "accelerate>=0.34",
    "safetensors>=0.8",
    "pyannote.audio>=4.0,<5",
    "huggingface-hub>=1.5",
    "hf-xet>=1.1",
    "numpy>=1.26",
    "scipy>=1.13",
    "soundfile",
    "librosa>=0.10",
)
DIARIZATION_SMOKE = (
    "import torch, torchaudio, soundfile, librosa, scipy, hf_xet; "
    "from transformers import AutoModelForAudioFrameClassification, AutoProcessor, Nemotron3DiarizationProcessor; "
    "from pyannote.audio import Pipeline, Model, Inference; "
    "assert torch.version.cuda, 'Diarization tools installed CPU-only Torch'; "
    "assert callable(Nemotron3DiarizationProcessor.extract_speaker_dict); "
    "assert callable(Pipeline.from_pretrained) and callable(Model.from_pretrained)"
)


def diarization_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal Pyannote + WeSpeaker environment."""
    import hashlib

    pins = "|".join((
        DIARIZATION_PYTHON,
        *DIARIZATION_REQUIREMENTS,
        TORCH_INDEX,
        DIARIZATION_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def diarization_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install Pyannote + WeSpeaker in an isolated CUDA Torch environment."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", DIARIZATION_PYTHON, "--seed", str(base)],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *DIARIZATION_REQUIREMENTS],
        [python, "-c", DIARIZATION_SMOKE],
    ]


LIP_SYNC_READY_MARKER = "h3-lip-sync-ready.txt"
LIP_SYNC_PYTHON = "3.12"
MUSETALK_REPO = "https://github.com/TMElyralab/MuseTalk.git"
MUSETALK_REF = "2536eaf06b85f775d8e04b7fd81bf6699155a58d"
LATENTSYNC_REPO = "https://github.com/bytedance/LatentSync.git"
LATENTSYNC_REF = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
TBDUB_REPO = "https://github.com/TaoLiveAIGC/TBDub.git"
TBDUB_REF = "19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3"
# MuseTalk 1.5, LatentSync 1.6, and TBDub V1.1 share one CUDA 13 environment on
# diffusers 0.32.2 (ComfyUI uses >=0.36). MuseTalk's OpenMMLab detection is
# replaced by MediaPipe / InsightFace so no mmcv/mmdet/mmpose C++ extensions are
# built against Torch 2.11. TBDub's vendored diffsynth stack runs cleanly on the
# same Torch, Transformers, Diffusers, and MediaPipe 0.10.21 stack.
LIP_SYNC_REQUIREMENTS = (
    f"torch=={TORCH_VERSION}",
    f"torchvision=={TORCHVISION_VERSION}",
    f"torchaudio=={TORCHAUDIO_VERSION}",
    f"numpy=={NUMPY_VERSION}",
    f"scipy=={SCIPY_VERSION}",
    "diffusers==0.32.2",
    "transformers>=4.46,<5",
    "accelerate>=0.34",
    "huggingface-hub>=0.34,<1",
    "hf-xet>=1.1",
    "einops",
    "omegaconf",
    f"opencv-python-headless=={OPENCV_VERSION}",
    "pillow<13",
    "scikit-image==0.25.2",
    "sentencepiece",
    "soundfile",
    "librosa",
    "safetensors",
    "timm",
    "kornia",
    "av",
    "imageio",
    "imageio-ffmpeg",
    "flatbuffers",
    "absl-py",
    "attrs",
    "matplotlib",
    "sounddevice",
    "protobuf>=4.25.3,<5",
    "insightface",
    "onnxruntime-gpu",
    "face-alignment",
    "decord",
    "ffmpeg-python",
    "python_speech_features",
    "scenedetect",
    "tiktoken",
    "more-itertools",
    "pyyaml",
    "tqdm",
)
LIP_SYNC_MEDIAPIPE_REQUIREMENT = "mediapipe==0.10.21"
LIP_SYNC_SMOKE = (
    "import os, sys, types, torch, diffusers, transformers, cv2, mediapipe, insightface, skimage.color; "
    "from mediapipe.tasks import python as _mp_python; "
    "from mediapipe.tasks.python import vision as _mp_vision; "
    "assert torch.version.cuda, 'Lip-sync runtime installed CPU-only Torch'; "
    "assert hasattr(mediapipe, 'solutions'), 'mediapipe.solutions is required by LatentSync and TBDub'; "
    "assert hasattr(_mp_vision, 'FaceLandmarker'), 'mediapipe FaceLandmarker is required by TBDub'; "
    "mediapipe.solutions.face_mesh.FaceMesh().close(); "
    "mediapipe.solutions.face_detection.FaceDetection().close(); "
    "src = os.environ.get('H3_LIP_SYNC_SRC_DIR'); "
    "src and [sys.path.insert(0, os.path.join(src, name)) for name in ('musetalk', 'latentsync', 'tbdub')]; "
    "ms = types.ModuleType('modelscope'); ms.snapshot_download = lambda *a, **k: None; "
    "sys.modules.setdefault('modelscope', ms); "
    "import musetalk.models.unet, musetalk.models.vae, musetalk.utils.audio_processor, "
    "musetalk.utils.face_parsing, musetalk.utils.blending, "
    "latentsync.models.unet, latentsync.pipelines.lipsync_pipeline, latentsync.whisper.audio2feature, "
    "diffsynth.pipelines.tbdub, diffsynth.models.tbdub_dit, diffsynth.models.wan_video_vae, "
    "diffsynth.thirdparties.audio_processor, preprocessing, video_utils, runtime_config"
)


def lip_sync_src_dirs(venv: str | Path) -> tuple[Path, Path, Path, Path]:
    """Return ``(src_root, musetalk_dir, latentsync_dir, tbdub_dir)`` beside ``venv``."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    source_root = base.with_name(base.name + "-src")
    return source_root, source_root / "musetalk", source_root / "latentsync", source_root / "tbdub"


def lip_sync_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal lip-sync environment."""
    import hashlib

    pins = "|".join((
        LIP_SYNC_PYTHON,
        MUSETALK_REPO,
        MUSETALK_REF,
        LATENTSYNC_REPO,
        LATENTSYNC_REF,
        TBDUB_REPO,
        TBDUB_REF,
        *LIP_SYNC_REQUIREMENTS,
        LIP_SYNC_MEDIAPIPE_REQUIREMENT,
        TORCH_INDEX,
        LIP_SYNC_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def lip_sync_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install steps for the MuseTalk 1.5 + LatentSync 1.6 + TBDub worker environment."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    source_root, musetalk_dir, latentsync_dir, tbdub_dir = lip_sync_src_dirs(base)
    musetalk = str(musetalk_dir)
    latentsync = str(latentsync_dir)
    tbdub = str(tbdub_dir)
    clear_sources = (
        "import pathlib, shutil; "
        f"[shutil.rmtree(p, ignore_errors=True) for p in (pathlib.Path({musetalk!r}), pathlib.Path({latentsync!r}), pathlib.Path({tbdub!r}))]; "
        f"pathlib.Path({str(source_root)!r}).mkdir(parents=True, exist_ok=True)"
    )
    smoke = (
        f"import os; os.environ['H3_LIP_SYNC_SRC_DIR'] = {str(source_root)!r}; "
        f"{LIP_SYNC_SMOKE}"
    )
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", LIP_SYNC_PYTHON, "--seed", str(base)],
        [python, "-c", clear_sources],
        ["git", "clone", "--filter=blob:none", MUSETALK_REPO, musetalk],
        ["git", "-C", musetalk, "checkout", "--detach", MUSETALK_REF],
        ["git", "clone", "--filter=blob:none", LATENTSYNC_REPO, latentsync],
        ["git", "-C", latentsync, "checkout", "--detach", LATENTSYNC_REF],
        ["git", "clone", "--filter=blob:none", TBDUB_REPO, tbdub],
        ["git", "-C", tbdub, "checkout", "--detach", TBDUB_REF],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *LIP_SYNC_REQUIREMENTS],
        [*uv, "pip", "install", "--python", python, "--no-deps", LIP_SYNC_MEDIAPIPE_REQUIREMENT],
        [python, "-c", smoke],
    ]


def kandinsky_imagesr_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal Kandinsky ImageSR 2.0 environment."""
    import hashlib

    pins = "|".join((
        KANDINSKY_IMAGESR_PYTHON,
        KANDINSKY_IMAGESR_REPO,
        KANDINSKY_IMAGESR_REF,
        *KANDINSKY_IMAGESR_REQUIREMENTS,
        TORCH_INDEX,
        KANDINSKY_IMAGESR_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def kandinsky_imagesr_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install Kandinsky ImageSR 2.0 in an isolated diffusers>=0.41/transformers>=5.20 venv."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", KANDINSKY_IMAGESR_PYTHON, "--seed", str(base)],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *KANDINSKY_IMAGESR_REQUIREMENTS],
        [*uv, "pip", "install", "--python", python, "--no-deps",
         f"git+{KANDINSKY_IMAGESR_REPO}@{KANDINSKY_IMAGESR_REF}"],
        [python, "-c", KANDINSKY_IMAGESR_SMOKE],
    ]


def unlimited_svg_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal Unlimited-SVG environment."""
    import hashlib

    pins = "|".join((
        UNLIMITED_SVG_PYTHON,
        UNLIMITED_SVG_HF_REPO,
        UNLIMITED_SVG_HF_REVISION,
        *UNLIMITED_SVG_REQUIREMENTS,
        TORCH_INDEX,
        UNLIMITED_SVG_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def unlimited_svg_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install Baidu Unlimited-SVG in an isolated transformers==4.46.3 venv."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", UNLIMITED_SVG_PYTHON, "--seed", str(base)],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *UNLIMITED_SVG_REQUIREMENTS],
        [python, "-c", UNLIMITED_SVG_SMOKE],
    ]


def vidu_s3_src_dir(venv: str | Path) -> Path | PurePath:
    """Source checkout directory kept beside the isolated Vidu S3 venv."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    return base.parent / f"{base.name}-src"


def vidu_s3_fingerprint() -> str:
    """Match first-use installs and the prebuilt Modal Vidu S3 environment."""
    import hashlib

    pins = "|".join((
        VIDU_S3_PYTHON,
        VIDU_S3_REPO,
        VIDU_S3_REF,
        VIDU_S3_TORCH_WHEEL,
        VIDU_S3_SAGEATTENTION_WHEEL,
        VIDU_S3_FLASH_ATTN_WHEEL,
        *VIDU_S3_EXTRA_REQUIREMENTS,
        TORCH_INDEX,
        VIDU_S3_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def vidu_s3_install_commands(venv: str | Path, uv: str | list[str] = "uv") -> list[list[str]]:
    """Install Shengshu Vidu S3 in an isolated Python 3.14 + cu130 venv for single-GPU inference."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    src_dir = vidu_s3_src_dir(base)
    src = str(src_dir)
    clear_src = (
        "import pathlib, shutil; "
        f"shutil.rmtree(pathlib.Path({src!r}), ignore_errors=True); "
        f"pathlib.Path({str(src_dir.parent)!r}).mkdir(parents=True, exist_ok=True)"
    )
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", VIDU_S3_PYTHON, "--seed", str(base)],
        [python, "-c", clear_src],
        ["git", "clone", "--filter=blob:none", VIDU_S3_REPO, src],
        ["git", "-C", src, "checkout", "--detach", VIDU_S3_REF],
        [*uv, "pip", "install", "--python", python, "--only-binary=:all:",
         VIDU_S3_TORCH_WHEEL, VIDU_S3_SAGEATTENTION_WHEEL, VIDU_S3_FLASH_ATTN_WHEEL],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", "-e", src, *VIDU_S3_EXTRA_REQUIREMENTS],
        [python, "-c", VIDU_S3_SMOKE],
    ]


def vllm_omni_ref(omni_ref: str | None = None) -> str:
    """Resolve the git ref used for `vllm-omni` in the shared Breeze-TTS-2 + Haru environment."""
    raw = omni_ref if omni_ref is not None else os.getenv("H3_VLLM_OMNI_REF", VLLM_OMNI_REF)
    return str(raw or "").strip() or VLLM_OMNI_REF


def vllm_omni_requirements(omni_ref: str | None = None) -> tuple[str, ...]:
    """Full requirement list for the shared vLLM-Omni environment (Breeze-TTS-2 + native Haru)."""
    ref = vllm_omni_ref(omni_ref)
    return (
        f"vllm=={VLLM_OMNI_VERSION}",
        f"vllm-omni @ git+{VLLM_OMNI_REPO}@{ref}",
        "hf-xet>=1.1",
        "soundfile>=0.13",
        "requests>=2.32",
    )


def vllm_omni_fingerprint(omni_ref: str | None = None) -> str:
    """Fingerprint for the shared vLLM-Omni environment (Breeze-TTS-2 + native Haru)."""
    import hashlib

    reqs = vllm_omni_requirements(omni_ref)
    pins = "|".join((
        VLLM_OMNI_PYTHON,
        BREEZE_TTS2_HF_REPO,
        BREEZE_TTS2_HF_REVISION,
        *reqs,
        TORCH_INDEX,
        VLLM_OMNI_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def vllm_omni_install_commands(
    venv: str | Path,
    uv: str | list[str] = "uv",
    *,
    omni_ref: str | None = None,
) -> list[list[str]]:
    """Install steps for the shared vLLM-Omni environment (Breeze-TTS-2 + native Haru)."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    uv = [uv] if isinstance(uv, str) else list(uv)
    reqs = vllm_omni_requirements(omni_ref)
    return [
        [*uv, "venv", "--python", VLLM_OMNI_PYTHON, "--seed", str(base)],
        # Remove legacy out-of-tree haru-speech-vllm plugin when upgrading an existing venv so it
        # cannot clobber vLLM-Omni's native MRv2 Haru-4B / Haru-122B / Haru-122B-NVFP4 registration.
        [*uv, "pip", "uninstall", "--python", python, "haru-speech-vllm", "haru-speech"],
        [*uv, "pip", "install", "--python", python, "--extra-index-url", TORCH_INDEX,
         "--index-strategy", "unsafe-best-match", *reqs],
        [python, "-c", VLLM_OMNI_SMOKE],
    ]


# Backward-compatible aliases
breeze_omni_requirements = vllm_omni_requirements
breeze_omni_fingerprint = vllm_omni_fingerprint
breeze_omni_install_commands = vllm_omni_install_commands

# AmphionLive-1.0 full-duplex speech server (optional Podcast Studio backend engine).
# Runs in its own isolated Python 3.12 + cu128 venv because AmphionLive pins
# transformers==5.14.1, torch==2.10.0, numpy==1.26.4, NVIDIA-NeMo/Speech (--no-deps),
# and rednote-hilab/dots.tts imported from model_serving/third_party/dots.tts/src.
AMPHIONLIVE_PYTHON = "3.12"
AMPHIONLIVE_REPO = "https://github.com/AmphionTeam/AmphionLive.git"
# v1.0.0+ main: chunked duplex window attention, interruptible queued replies (#163),
# 9B delegate schema & steer routing (#165), tool-call speech continuity (#166).
AMPHIONLIVE_REF = "8dfe8651954768a0d3f9b5d7463e95be090956a9"
AMPHIONLIVE_DOTS_REPO = "https://github.com/rednote-hilab/dots.tts.git"
AMPHIONLIVE_DOTS_REF = "b65ca71"
AMPHIONLIVE_NEMO_SPEC = "nemo_toolkit @ git+https://github.com/NVIDIA-NeMo/Speech.git@097dfe9e2f"
AMPHIONLIVE_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
AMPHIONLIVE_READY_MARKER = ".h3-amphionlive-ready"
AMPHIONLIVE_TORCH_REQUIREMENTS = (
    "torch==2.10.0",
    "torchaudio==2.10.0",
)
AMPHIONLIVE_EXTRA_REQUIREMENTS = (
    "hf-xet>=1.1",
    "bitsandbytes>=0.45",
)
# NeMo's `requirements_common.txt` deps omitted by upstream `requirements-nemo.txt`
# (`nemo.collections.asr` imports `datasets` at module load; `pyarrow<26` and `pandas<3`
# keep runtime compatibility with AmphionLive's `numpy==1.26.4` pin).
AMPHIONLIVE_NEMO_EXTRA_REQUIREMENTS = (
    "datasets>=4.0,<5.0",
    "pyarrow>=21.0.0,<26",
    "pandas<3",
    "inflect",
    "mediapy==1.1.6",
    "sacremoses>=0.0.43",
)
AMPHIONLIVE_SMOKE = (
    "import torch, transformers, websockets, soundfile, silero_vad, onnxruntime; "
    "import transformers.models.qwen3_5; "
    "import nemo.collections.asr.modules; "
    "import dots_tts.models.dots_tts.model; "
    "import amphionlive1.layout; "
    "print('amphionlive env ok', torch.__version__, transformers.__version__)"
)


def amphionlive_ref(ref: str | None = None) -> str:
    """Resolve the git ref used for `AmphionTeam/AmphionLive`."""
    raw = ref if ref is not None else os.getenv("H3_AMPHIONLIVE_REF", AMPHIONLIVE_REF)
    return str(raw or "").strip() or AMPHIONLIVE_REF


def amphionlive_src_dir(venv: str | Path) -> Path | PurePath:
    """Source checkout directory kept beside the isolated AmphionLive venv."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    return base.parent / f"{base.name}-src"


def amphionlive_fingerprint(ref: str | None = None) -> str:
    """Fingerprint for the isolated AmphionLive serving environment."""
    import hashlib

    resolved = amphionlive_ref(ref)
    pins = "|".join((
        AMPHIONLIVE_PYTHON,
        AMPHIONLIVE_REPO,
        resolved,
        AMPHIONLIVE_DOTS_REPO,
        AMPHIONLIVE_DOTS_REF,
        AMPHIONLIVE_NEMO_SPEC,
        AMPHIONLIVE_TORCH_INDEX,
        *AMPHIONLIVE_TORCH_REQUIREMENTS,
        *AMPHIONLIVE_EXTRA_REQUIREMENTS,
        *AMPHIONLIVE_NEMO_EXTRA_REQUIREMENTS,
        AMPHIONLIVE_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def amphionlive_install_commands(
    venv: str | Path,
    uv: str | list[str] = "uv",
    *,
    ref: str | None = None,
) -> list[list[str]]:
    """Install steps for the isolated AmphionLive-1.0 full-duplex server environment."""
    base = venv if isinstance(venv, PurePath) else Path(venv)
    python = str(base / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    src_dir = amphionlive_src_dir(base)
    src = str(src_dir)
    serving_dir = src_dir / "model_serving"
    dots_dir = serving_dir / "third_party" / "dots.tts"
    reqs = str(serving_dir / "requirements.txt")
    nemo_reqs = str(serving_dir / "requirements-nemo.txt")
    constraints = str(serving_dir / "constraints.txt")
    resolved_ref = amphionlive_ref(ref)
    clear_src = (
        "import pathlib, shutil; "
        f"shutil.rmtree(pathlib.Path({src!r}), ignore_errors=True); "
        f"pathlib.Path({str(src_dir.parent)!r}).mkdir(parents=True, exist_ok=True)"
    )
    smoke_with_path = (
        f"import sys; sys.path.insert(0, {str(serving_dir)!r}); "
        f"sys.path.insert(0, {str(dots_dir / 'src')!r}); "
        "import amphionlive1.batched_server; "
        + AMPHIONLIVE_SMOKE
    )
    uv = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv, "venv", "--python", AMPHIONLIVE_PYTHON, "--seed", str(base)],
        [python, "-c", clear_src],
        ["git", "clone", "--filter=blob:none", AMPHIONLIVE_REPO, src],
        ["git", "-C", src, "checkout", "--detach", resolved_ref],
        ["git", "clone", "--filter=blob:none", AMPHIONLIVE_DOTS_REPO, str(dots_dir)],
        ["git", "-C", str(dots_dir), "checkout", "--detach", AMPHIONLIVE_DOTS_REF],
        [*uv, "pip", "install", "--python", python, "--index-url", AMPHIONLIVE_TORCH_INDEX,
         *AMPHIONLIVE_TORCH_REQUIREMENTS],
        [*uv, "pip", "install", "--python", python, "-r", reqs, "-c", constraints,
         *AMPHIONLIVE_EXTRA_REQUIREMENTS],
        [*uv, "pip", "install", "--python", python, "--no-deps", AMPHIONLIVE_NEMO_SPEC],
        [*uv, "pip", "install", "--python", python, "-r", nemo_reqs, "-c", constraints,
         *AMPHIONLIVE_NEMO_EXTRA_REQUIREMENTS],
        [python, "-c", smoke_with_path],
    ]

# Basalt local LLM engine (Blackwell sm_120 NVFP4 MoE serving with native sleep/wake).
BASALT_VERSION = "v0.7.3"
BASALT_REPO = "jesdga95/basalt"
BASALT_READY_MARKER = "h3-basalt-ready.txt"
BASALT_PYTHON = "3.12"
BASALT_RELEASE_ASSETS = {
    "linux-x64": f"basalt-{BASALT_VERSION}-linux-x64.tar.gz",
    "linux-arm64": f"basalt-{BASALT_VERSION}-linux-arm64.tar.gz",
    "windows-x64": f"basalt-{BASALT_VERSION}-windows-x64.zip",
}
BASALT_REQUIREMENTS = (
    "numpy==2.5.3",
    "jinja2==3.1.6",
    "markupsafe==3.0.3",
    "regex==2026.9.10",
    "pyyaml==6.0.3",
    "tqdm==4.70.1",
    "pillow==12.3.0",
    "pypdf==7.0.1",
    "psutil==7.2.2",
)
BASALT_SMOKE = "import numpy, jinja2, regex, yaml, tqdm, PIL, pypdf, psutil"


def basalt_platform_key(system_name: str | None = None, machine: str | None = None) -> str:
    """Map OS/arch to Basalt release asset key (`linux-x64`, `linux-arm64`, or `windows-x64`)."""
    import platform as _platform

    sys_name = (system_name or _platform.system()).strip().lower()
    arch = (machine or _platform.machine()).strip().lower()
    if sys_name == "windows":
        if arch in {"amd64", "x86_64", "x64"}:
            return "windows-x64"
        raise RuntimeError(f"Prebuilt Basalt archives are not available for Windows/{arch}.")
    if sys_name == "linux":
        if arch in {"x86_64", "amd64"}:
            return "linux-x64"
        if arch in {"aarch64", "arm64"}:
            return "linux-arm64"
    raise RuntimeError(f"Prebuilt Basalt archives require Linux x64/Arm64 or Windows x64 (got {sys_name}/{arch}).")


def basalt_release_url(platform_key: str | None = None, version: str = BASALT_VERSION) -> str:
    """GitHub release archive URL for the pinned Basalt prebuilt binary pack."""
    key = platform_key or basalt_platform_key()
    asset = f"basalt-{version}-{key}.{'zip' if key.startswith('windows') else 'tar.gz'}"
    return f"https://github.com/{BASALT_REPO}/releases/download/{version}/{asset}"


def basalt_fingerprint(platform_key: str | None = None, version: str = BASALT_VERSION) -> str:
    """Fingerprint for the installed Basalt binary archive + server venv."""
    import hashlib

    key = platform_key or basalt_platform_key()
    pins = "|".join((
        BASALT_REPO,
        version,
        key,
        BASALT_PYTHON,
        *BASALT_REQUIREMENTS,
        BASALT_SMOKE,
    ))
    return hashlib.sha256(pins.encode("utf-8")).hexdigest()


def basalt_venv_install_commands(
    basalt_dir: str | Path,
    uv: str | list[str] = "uv",
) -> list[list[str]]:
    """Create `<basalt_dir>/.venv` and install Basalt's lightweight Python server requirements."""
    base = basalt_dir if isinstance(basalt_dir, PurePath) else Path(basalt_dir)
    venv = base / ".venv"
    python = str(venv / ("Scripts/python.exe" if isinstance(base, PureWindowsPath) else "bin/python"))
    req_file = str(base / "requirements.txt")
    uv_cmd = [uv] if isinstance(uv, str) else list(uv)
    return [
        [*uv_cmd, "venv", "--python", BASALT_PYTHON, "--seed", str(venv)],
        [*uv_cmd, "pip", "install", "--python", python, "-r", req_file],
        [python, "-c", BASALT_SMOKE],
    ]


def selftest() -> None:
    import tempfile
    from unittest.mock import patch

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def read() -> bytes:
            return b"{}"

    source = [
        "torch>=2.0",
        "NumPy==2.0; python_version >= '3.12'",
        "scipy[extra]~=1.14",
        "huggingface_hub>=2.0",
        "requests>=2.32",
        "-r optional.txt",
        "# torch is intentionally pinned elsewhere",
        "",
    ]
    filtered, skipped = filter_pinned_requirements(source)
    assert [package for package, _ in skipped] == [
        "torch",
        "numpy",
        "scipy",
        "huggingface-hub",
    ]
    assert filtered == source[4:]
    assert ABI_CONSTRAINTS == (
        "torch==2.11.0",
        "torchvision==0.26.0",
        "torchaudio==2.11.0",
        "numpy==1.26.4",
        "scipy==1.15.3",
    )
    assert INSTALL_CONSTRAINTS == (
        *ABI_CONSTRAINTS,
        "huggingface-hub>=1.5,<2",
        "transformers>=4.57.1,<5.18",
        "kernels==0.16.0",
        "diffusers>=0.36,<0.37",
        "pillow<13",
        "opencv-python==4.11.0.86",
        "opencv-python-headless==4.11.0.86",
        "opencv-contrib-python==4.11.0.86",
        "imageio-ffmpeg==0.7.0",
    )
    assert KORNIA_VERSION == "0.8.3"
    assert KORNIA_RS_VERSION == "0.1.14"
    assert LTX_HDR_REQUIREMENTS == ("colour-science==0.4.6", "openimageio==3.0.12.0")
    assert KERNELS_VERSION == "0.16.0"
    assert TRANSFORMERS_REQUIREMENT == "transformers>=4.57.1,<5.18"
    assert COMFY_REF == "d165b10a4d38dd71a2e3202429fe8ce187b2cfb5"
    assert DRAMA3_REF == "cb44d7cbbe80f51611153579df58da69ee9dc01f"
    assert COMFY_KITCHEN_VERSION == "0.2.44"
    assert COMFY_FRONTEND_VERSION == "1.61.21"
    assert WSPROTO_VERSION == "1.2.0"
    assert len(LTX25_WORKFLOW_FILENAMES) == 13
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source = root / "source"
        destination = root / "destination"
        source.mkdir()
        for filename in LTX25_WORKFLOW_FILENAMES:
            (source / filename).write_text(filename, encoding="utf-8")
        installed = sync_ltx25_workflows(source, destination)
        assert tuple(path.name for path in installed) == LTX25_WORKFLOW_FILENAMES
        assert all(path.read_text(encoding="utf-8") == path.name for path in installed)
    assert comfy_frontend_static_references(
        '<link href="user.css"><link href="materialdesignicons.min.css">'
        '<script src="./assets/index-abc.js"></script>'
    ) == ["materialdesignicons.min.css", "./assets/index-abc.js"]
    with patch(f"{__name__}.urlopen", return_value=FakeResponse()) as request:
        assert probe_comfy_workflow("http://127.0.0.1:7860/comfyui/") == 2
        workflow_url = request.call_args.args[0]
        assert "/api/userdata/workflows%2FLTX%202.5%2F" in workflow_url
    assert len(lip_sync_fingerprint()) == 64
    cmds = lip_sync_install_commands(Path("/opt/h3/lip-sync-venv"))
    assert cmds[0][:2] == ["uv", "venv"]
    assert any("git" in cmd and MUSETALK_REPO in cmd for cmd in cmds)
    assert any("git" in cmd and LATENTSYNC_REPO in cmd for cmd in cmds)
    assert any("git" in cmd and TBDUB_REPO in cmd for cmd in cmds)
    assert any("diffusers==0.32.2" in cmd for cmd in cmds)
    assert len(kandinsky_imagesr_fingerprint()) == 64
    sr_cmds = kandinsky_imagesr_install_commands(Path("/opt/h3/kandinsky-imagesr-venv"))
    assert sr_cmds[0][:2] == ["uv", "venv"]
    assert any(f"git+{KANDINSKY_IMAGESR_REPO}@{KANDINSKY_IMAGESR_REF}" in cmd for cmd in sr_cmds)
    assert len(unlimited_svg_fingerprint()) == 64
    svg_cmds = unlimited_svg_install_commands(Path("/opt/h3/unlimited-svg-venv"))
    assert svg_cmds[0][:2] == ["uv", "venv"]
    assert any("transformers==4.46.3" in cmd for cmd in svg_cmds)
    assert len(vllm_omni_fingerprint()) == 64
    omni_cmds = vllm_omni_install_commands(Path("/opt/h3/vllm-omni-venv"))
    assert omni_cmds[0][:2] == ["uv", "venv"]
    assert len(amphionlive_fingerprint()) == 64
    amp_cmds = amphionlive_install_commands(Path("/opt/h3/amphionlive-venv"))
    assert amp_cmds[0][:2] == ["uv", "venv"]
    assert any(AMPHIONLIVE_REPO in cmd for cmd in amp_cmds)
    assert any(AMPHIONLIVE_DOTS_REPO in cmd for cmd in amp_cmds)
    assert any(AMPHIONLIVE_NEMO_SPEC in cmd for cmd in amp_cmds)
    assert len(cohere_transcribe_fingerprint()) == 64
    cohere_cmds = cohere_transcribe_install_commands(Path("/opt/h3/cohere-transcribe-venv"))
    assert cohere_cmds[0][:2] == ["uv", "venv"]
    assert any(COHERE_TRANSCRIBE_TRANSFORMERS_REF in part for cmd in cohere_cmds for part in cmd)
    print("h3_requirements selftest OK")


if __name__ == "__main__":
    selftest()
