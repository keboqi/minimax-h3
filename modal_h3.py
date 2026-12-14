#!/usr/bin/env python3
"""Self-contained MiniMax H3 Modal deployment."""
from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

import modal


IS_LOCAL = modal.is_local()
LOCAL = Path(__file__).resolve().parent

ROOT = PurePosixPath("/opt/h3")
COMFY = ROOT / "ComfyUI"
UI = ROOT / "gradio_app.py"
SHARED_MODELS = ROOT / "h3_models.py"
SHARED_REQUIREMENTS = ROOT / "h3_requirements.py"
SHARED_SOURCES = ROOT / "h3_sources.py"
NODE_PATCHES = ROOT / "h3_node_patches.py"
ATTENTION_HELPER = ROOT / "h3_attention.py"
PROMPT_REWRITER = ROOT / "h3_prompt_rewriter.py"
PROMPTS = ROOT / "prompts"
PROMPT_FILES = (
    "prompt.txt",
    "prompt_h3_image_t2i.txt",
    "prompt_h3_image_edit.txt",
    "prompt_music3.txt",
    "prompt_ltx25.txt",
    "prompt_qwen_image21.txt",
    "prompt_yue2.txt",
    "prompt_flux3_t2i.txt",
    "prompt_flux3_i2i.txt",
    "prompt_soundstage.txt",
    "prompt_soundstage_direction.txt",
    "prompt_soundstage_visuals.txt",
    "prompt_soundstage_effects.txt",
    "prompt_soundstage_shot_effects.txt",
    "prompt_soundstage_region_grounding.txt",
    "prompt_soundstage_guided_plan.txt",
    "prompt_soundstage_guided_preserve.txt",
    "prompt_soundstage_guided_brief.txt",
    "prompt_soundstage_guided_voices.txt",
    "prompt_soundstage_guided_direction.txt",
    "prompt_soundstage_guided_sound.txt",
    "prompt_moss_image.txt",
    "prompt_remake.txt",
    "prompt_breeze_script_adapt.txt",
    "prompt_vidu_s3_avatar.txt",
    "prompt_vidu_s3_editing.txt",
)
ACCEL_DEST = COMFY / "custom_nodes" / "H3Acceleration" / "__init__.py"

LOCAL_UI = LOCAL / "gradio_app.py"
LOCAL_UI_PACKAGE = LOCAL / "h3_ui"
LOCAL_ACCEL = LOCAL / "custom_nodes" / "H3Acceleration" / "__init__.py"
LOCAL_SHARED_MODELS = LOCAL / "h3_models.py"
LOCAL_SHARED_REQUIREMENTS = LOCAL / "h3_requirements.py"
LOCAL_WORKSHOP_REQUIREMENTS = LOCAL / "h3_workshop_requirements.py"
LOCAL_SHARED_SOURCES = LOCAL / "h3_sources.py"
LOCAL_NODE_PATCHES = LOCAL / "h3_node_patches.py"
LOCAL_ATTENTION_HELPER = LOCAL / "h3_attention.py"
LOCAL_PROMPT_REWRITER = LOCAL / "h3_prompt_rewriter.py"
LOCAL_PROMPTS = LOCAL / "prompts"

DATA = PurePosixPath("/data")
# Shared SGLang-Omni serving (Drama 3 + MOSS): isolated env in the image, checkpoints/caches on the volume.
SGLANG_OMNI_VENV = ROOT / "sglang-omni-venv"
DRAMA3_SGLANG_VENV = SGLANG_OMNI_VENV
DRAMA3_SGLANG_DATA = DATA / "drama3-serving"
AUDIO_TOOLS_VENV = ROOT / "audio-tools-venv"
DUB_TOOLS_VENV = ROOT / "dub-tools-venv"
MOSS_PYTHON_VENV = ROOT / "moss-python-venv"
COHERE_TRANSCRIBE_VENV = ROOT / "cohere-transcribe-venv"
DIARIZATION_VENV = ROOT / "diarization-venv"
LIP_SYNC_VENV = ROOT / "lip-sync-venv"
KANDINSKY_IMAGESR_VENV = ROOT / "kandinsky-imagesr-venv"
UNLIMITED_SVG_VENV = ROOT / "unlimited-svg-venv"
VIDU_S3_VENV = ROOT / "vidu-s3-venv"
# Nemotron transcription: its vLLM environment in the image, compile caches and logs on the volume.
NEMOTRON_VENV = ROOT / "nemotron-venv"
NEMOTRON_DATA = DATA / "nemotron-serving"
# Shared vLLM-Omni 0.34 serving (Breeze-TTS-2 + Haru): isolated env in the image, compile caches/logs/media on the volume.
VLLM_OMNI_VENV = ROOT / "vllm-omni-venv"
BREEZE_OMNI_VENV = VLLM_OMNI_VENV
BREEZE_OMNI_DATA = DATA / "breeze-serving"
HARU_SERVING_DATA = DATA / "haru-serving"
# Basalt local LLM engine (Qwen4-35B-A3B NVFP4 with sleep/wake): prebuilt binary + tiny venv in the image, model packs on the volume.
BASALT_DIR = ROOT / "basalt"
BASALT_DATA = DATA / "basalt-serving"
MODELS = DATA / "models"
INPUT = DATA / "input"
OUTPUT = DATA / "output"
LOGS = DATA / "logs"
CONFIG = DATA / "h3_models.json"
MANIFEST = DATA / "h3_model_manifest.json"

COMFY_PORT = 8188
UI_PORT = 7860

APP = os.getenv("H3_MODAL_APP_NAME", "minimax-h3")
VOL = os.getenv("H3_MODAL_VOLUME", "minimax-h3-data")
GPU = os.getenv("H3_MODAL_GPU", "RTX-PRO-6000").strip().upper()
GPU_PROFILES = {"RTX-PRO-6000": "default", "A100-40GB": "a100", "A100-80GB": "a100", "A100": "a100", "H100": "h100", "H200": "h200", "B200": "b200", "B300": "b300"}
if GPU not in GPU_PROFILES:
    raise ValueError(f"H3_MODAL_GPU must be one of {', '.join(GPU_PROFILES)}")
MIN_CONTAINERS = int(os.getenv("H3_MODAL_MIN_CONTAINERS", "0"))
SCALEDOWN_WINDOW = int(
    os.getenv("H3_MODAL_SCALEDOWN_WINDOW", "300")
)
PROXY_AUTH = os.getenv("H3_MODAL_PROXY_AUTH", "0") != "0"
HF_SECRET_NAME = os.getenv("H3_MODAL_HF_SECRET", "custom-secret")
TAILSCALE_SECRET_NAME = os.getenv("H3_MODAL_TAILSCALE_SECRET", "prism-tailscale-client").strip()
WORKSHOP_TAILSCALE_SECRET_NAME = os.getenv("H3_MODAL_WORKSHOP_TAILSCALE_SECRET", "").strip()
GPT_IMAGE_SECRET_ENVS = (
    "GPT_IMAGE_API_URL",
    "GPT_IMAGE_API_FAILBACK_URL",
    "GPT_IMAGE_API_KEY",
    "GPT_IMAGE_API_FAILBACK_KEY",
)


def _shared_import_path() -> Path:
    return LOCAL if IS_LOCAL else Path(ROOT)


sys.path.insert(0, str(_shared_import_path()))
# Only build inputs may be imported while Modal constructs the image. Helpers
# mounted after run_function() must be imported lazily inside runtime functions.
from h3_sources import (  # noqa: E402
    COMFY_REPO,
    CONTROLNET_AUX_REF,
    CONTROLNET_AUX_REPO,
    KJNODES_REF,
    KJNODES_REPO,
    LARRY_TURBO_REF,
    LARRY_TURBO_REPO,
    LTXVIDEO_REF,
    LTXVIDEO_REPO,
    SAGE_WHEEL_NAME,
    SAGE_WHEEL_URL,
    SLA_REF,
    SLA_REPO,
    VEDA_REF,
    VEDA_REPO,
    SOL_REF,
    SOL_REPO,
    FACE_REFINE_REF,
    FACE_REFINE_REPO,
    SPECTRUM_REF,
    SPECTRUM_REPO,
    SPECTRUM_QWEN_REF,
    SPECTRUM_QWEN_REPO,
    QWEN35_H3_REF,
    QWEN35_H3_REPO,
    SPECTRUM_MOSS_REF,
    SPECTRUM_MOSS_REPO,
    VIDEO_DEPTH_REF,
    VIDEO_DEPTH_REPO,
    DEPTH_PRO2_REF,
    DEPTH_PRO2_REPO,
    FLEX_GEMM_REF,
    FLEX_GEMM_REPO,
    MOGE_REF,
    MOGE_REPO,
    UTILS3D_MOGE_REF,
    UTILS3D_MOGE_REPO,
    CODECOPSD_REF,
    CODECOPSD_REPO,
)
from h3_requirements import (  # noqa: E402
    DRAMA3_SGLANG_READY_MARKER,
    drama3_sglang_fingerprint,
    drama3_sglang_install_commands,
    AUDIO_TOOLS_READY_MARKER,
    audio_tools_fingerprint,
    audio_tools_install_commands,
    DUB_TOOLS_READY_MARKER,
    dub_tools_fingerprint,
    dub_tools_install_commands,
    MOSS_PYTHON_READY_MARKER,
    moss_python_fingerprint,
    moss_python_install_commands,
    COHERE_TRANSCRIBE_READY_MARKER,
    cohere_transcribe_fingerprint,
    cohere_transcribe_install_commands,
    DIARIZATION_READY_MARKER,
    diarization_fingerprint,
    diarization_install_commands,
    LIP_SYNC_READY_MARKER,
    lip_sync_fingerprint,
    lip_sync_install_commands,
    KANDINSKY_IMAGESR_READY_MARKER,
    kandinsky_imagesr_fingerprint,
    kandinsky_imagesr_install_commands,
    UNLIMITED_SVG_READY_MARKER,
    unlimited_svg_fingerprint,
    unlimited_svg_install_commands,
    VIDU_S3_READY_MARKER,
    vidu_s3_fingerprint,
    vidu_s3_install_commands,
    NEMOTRON_READY_MARKER,
    nemotron_fingerprint,
    nemotron_install_commands,
    VLLM_OMNI_READY_MARKER,
    vllm_omni_fingerprint,
    vllm_omni_install_commands,
    BASALT_READY_MARKER,
    BASALT_VERSION,
    basalt_fingerprint,
    basalt_release_url,
    basalt_venv_install_commands,
    BREEZE_TTS2_COMFY_REPO,
    BREEZE_TTS2_COMFY_REF,
    PLAYWRIGHT_REQUIREMENT,
    TIMM_REQUIREMENT,
    DEPTH_PRO2_EXTRA_REQUIREMENTS,
    VIDEO_DOWNLOAD_REQUIREMENTS,
    H3_AUDIO_T8_REPO,
    H3_AUDIO_T8_REF,
    DRAMA3_REPO,
    DRAMA3_REF,
    RECAVSR_REPO,
    RECAVSR_REF,
    NEMOTRON_IMAGE_REPO,
    NEMOTRON_IMAGE_REF,
    KANDINSKY_VSR_REPO,
    KANDINSKY_VSR_REF,
    COMFY_FRONTEND_VERSION,
    COMFY_REF,
    GRADIO_VERSION,
    IMAGEIO_FFMPEG_VERSION,
    PEDALBOARD_VERSION,
    ULTRALYTICS_VERSION,
    HUGGINGFACE_HUB_REQUIREMENT,
    DIFFUSERS_REQUIREMENT,
    INSTALL_CONSTRAINTS,
    KERNELS_VERSION,
    TRANSFORMERS_REQUIREMENT,
    KORNIA_VERSION,
    KORNIA_RS_VERSION,
    LTX_HDR_REQUIREMENTS,
    NUMPY_VERSION,
    SCIPY_VERSION,
    TORCH_INDEX,
    TORCH_VERSION,
    TORCHAUDIO_VERSION,
    TENSORRT_PACKAGE,
    TORCHVISION_VERSION,
    WSPROTO_VERSION,
    comfy_frontend_package_is_ready,
    filter_pinned_requirements,
    probe_comfy_frontend,
    probe_comfy_workflow,
    sync_ltx25_workflows,
)
from h3_node_patches import (  # noqa: E402
    TRT_VAE_NODE_REF,
    TRT_VAE_NODE_REPO,
    patch_comfy_realita_streaming,
    patch_larry_turbo_node,
    patch_qwen_spectrum_node,
    patch_trt_vae_node,
)

_BUILD_LOCAL_MOUNTS = (
    (LOCAL_SHARED_REQUIREMENTS, SHARED_REQUIREMENTS),
    (LOCAL_SHARED_SOURCES, SHARED_SOURCES),
    (LOCAL_NODE_PATCHES, NODE_PATCHES),
    (LOCAL / "h3_modal_sources.py", ROOT / "h3_modal_sources.py"),
)
_RUNTIME_LOCAL_MOUNTS = (
    (LOCAL_UI, UI),
    (LOCAL_ACCEL, ACCEL_DEST),
    *((LOCAL / "custom_nodes" / "H3LightVAE" / filename,
       COMFY / "custom_nodes" / "H3LightVAE" / filename)
      for filename in ("__init__.py", "nodes.py", "h3_vae.py", "UPSTREAM.md")),
    *((LOCAL / "custom_nodes" / "H3Remake" / filename,
       COMFY / "custom_nodes" / "H3Remake" / filename)
      for filename in ("__init__.py", "nodes.py", "hold_audio.py", "hold_frames.py", "UPSTREAM.md", "LICENSE-CODE")),
    (LOCAL_SHARED_MODELS, SHARED_MODELS),
    (LOCAL / "h3_model_catalog.py", ROOT / "h3_model_catalog.py"),
    (LOCAL / "h3_gpu.py", ROOT / "h3_gpu.py"),
    (LOCAL_ATTENTION_HELPER, ATTENTION_HELPER),
    (LOCAL_PROMPT_REWRITER, PROMPT_REWRITER),
    *((LOCAL_PROMPTS / name, PROMPTS / name) for name in PROMPT_FILES),
)
_BUILD_LOCAL_FILES = tuple(local for local, _ in _BUILD_LOCAL_MOUNTS)
_RUNTIME_LOCAL_FILES = tuple(local for local, _ in _RUNTIME_LOCAL_MOUNTS)
_REQUIRED_LOCAL_FILES = _BUILD_LOCAL_FILES + _RUNTIME_LOCAL_FILES + (LOCAL_WORKSHOP_REQUIREMENTS,)
if IS_LOCAL:
    from h3_modal_image import PACKAGES, WORKSHOP_FILES, install_tailscale, mount_runtime

    required = set(_REQUIRED_LOCAL_FILES).union(LOCAL / name for name in WORKSHOP_FILES)
    missing = sorted(str(path) for path in required if not path.is_file())
    for package in (LOCAL_UI_PACKAGE, LOCAL / "h3_app"):
        if not package.is_dir():
            missing.append(str(package))
    if missing:
        raise RuntimeError(
            "Keep these files beside modal_h3.py: " + ", ".join(missing)
        )


def _revision() -> str:
    if not IS_LOCAL:
        return "remote-import"

    digest = hashlib.sha256()
    # Runtime-mounted files must not invalidate the expensive image build.
    for path in _BUILD_LOCAL_FILES:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


REVISION = _revision()


def _run(
    *args,
    cwd: Path | PurePosixPath | None = None,
    env: dict[str, str] | None = None,
) -> None:
    subprocess.run(
        [str(arg) for arg in args],
        cwd=str(cwd) if cwd else None,
        env=env,
        check=True,
    )


def build(revision: str) -> None:
    """Build-time clone/install step baked into the Modal image."""
    from h3_modal_sources import checkout, install_nodes

    print("[modal-h3] runtime", revision, flush=True)
    comfy = Path(COMFY)
    checkout(COMFY_REPO, COMFY_REF, comfy)
    patch_comfy_realita_streaming(comfy)

    nodes = comfy / "custom_nodes"
    sources = {
        "ComfyUI-Drama3": (DRAMA3_REPO, DRAMA3_REF),
        "minimax-h3-audio-T8": (H3_AUDIO_T8_REPO, H3_AUDIO_T8_REF),
        "ComfyUI-Breeze-TTS-2": (BREEZE_TTS2_COMFY_REPO, BREEZE_TTS2_COMFY_REF),
        "ComfyUI-ReCaVSR": (RECAVSR_REPO, RECAVSR_REF),
        "ComfyUI-Nemotron-Image": (NEMOTRON_IMAGE_REPO, NEMOTRON_IMAGE_REF),
        "kandinsky6-sr": (KANDINSKY_VSR_REPO, KANDINSKY_VSR_REF),
        "ComfyUI-CodecOPSD": (CODECOPSD_REPO, CODECOPSD_REF),
        "ComfyUI_sol-attn_Blackwell": (SOL_REPO, SOL_REF),
        "ComfyUI-PlagueKind-Nodes": (SLA_REPO, SLA_REF),
        "Veda-on-ComfyUI": (VEDA_REPO, VEDA_REF),
        "ComfyUI-H3-FaceRefine": (FACE_REFINE_REPO, FACE_REFINE_REF),
        "ComfyUI-Spectrum-MiniMax-H3": (SPECTRUM_REPO, SPECTRUM_REF),
        "ComfyUI-Spectrum-Qwen-Proper": (SPECTRUM_QWEN_REPO, SPECTRUM_QWEN_REF),
        "ComfyUI-Qwen3.5-H3": (QWEN35_H3_REPO, QWEN35_H3_REF),
        "ComfyUI-Spectrum-MOSS": (SPECTRUM_MOSS_REPO, SPECTRUM_MOSS_REF),
        "ComfyUI-H3VAE_TRT": (TRT_VAE_NODE_REPO, TRT_VAE_NODE_REF),
        "ComfyUI-MiniMax-H3-Turbo": (LARRY_TURBO_REPO, LARRY_TURBO_REF),
        "ComfyUI-LTXVideo": (LTXVIDEO_REPO, LTXVIDEO_REF),
        "ComfyUI-KJNodes": (KJNODES_REPO, KJNODES_REF),
        "comfyui_controlnet_aux": (CONTROLNET_AUX_REPO, CONTROLNET_AUX_REF),
        "ComfyUI-Video-Depth-Anything": (VIDEO_DEPTH_REPO, VIDEO_DEPTH_REF),
    }
    install_nodes(nodes, sources, subtree_only={"kandinsky6-sr", "ComfyUI-CodecOPSD"})
    patch_qwen_spectrum_node(nodes / "ComfyUI-Spectrum-Qwen-Proper")
    patch_trt_vae_node(nodes / "ComfyUI-H3VAE_TRT")
    patch_larry_turbo_node(nodes / "ComfyUI-MiniMax-H3-Turbo")

    workflow_source = nodes / "ComfyUI-LTXVideo" / "example_workflows" / "2.5"
    workflow_destination = (
        Path(COMFY) / "user" / "default" / "workflows" / "LTX 2.5"
    )
    workflows = sync_ltx25_workflows(workflow_source, workflow_destination)
    print(
        f"[modal-h3] baked {len(workflows)} official LTX 2.5 workflows",
        flush=True,
    )

    # ComfyUI currently lists torch/torchvision/torchaudio unpinned.
    # Filter those entries so image build cannot replace the pinned cu130 ABI.
    comfy_requirements = Path(COMFY) / "requirements.txt"
    filtered_requirements = Path("/tmp/comfy-requirements-no-torch.txt")
    filtered_lines, skipped = filter_pinned_requirements(
        comfy_requirements.read_text(encoding="utf-8").splitlines()
    )
    for package, requirement in skipped:
        print(
            f"[modal-h3] Keeping pinned {package}; "
            f"skipping ComfyUI entry: {requirement}",
            flush=True,
        )

    filtered_requirements.write_text(
        "\n".join(filtered_lines) + "\n",
        encoding="utf-8",
    )
    install_constraints = Path("/tmp/h3-install-constraints.txt")
    install_constraints.write_text(
        "\n".join(INSTALL_CONSTRAINTS) + "\n",
        encoding="utf-8",
    )
    _run(
        "uv",
        "pip",
        "install",
        "--system",
        "--upgrade",
        "--constraint",
        install_constraints,
        "-r",
        filtered_requirements,
    )
    if not comfy_frontend_package_is_ready():
        print(
            "[modal-h3] Reinstalling ComfyUI frontend as contained files",
            flush=True,
        )
        _run(
            "uv",
            "pip",
            "install",
            "--system",
            "--force-reinstall",
            "--no-deps",
            "--link-mode",
            "copy",
            f"comfyui-frontend-package=={COMFY_FRONTEND_VERSION}",
        )
    if not comfy_frontend_package_is_ready():
        raise RuntimeError(
            "ComfyUI frontend package is incomplete after reinstall"
        )

    # Reassert the ABI trio after all Comfy requirements.
    _run(
        "uv",
        "pip",
        "install",
        "--system",
        "--upgrade",
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        f"torchaudio=={TORCHAUDIO_VERSION}",
        "--index-url",
        TORCH_INDEX,
    )
    _run(
        "uv",
        "pip",
        "install",
        "--system",
        "--upgrade",
        f"numpy=={NUMPY_VERSION}",
        f"scipy=={SCIPY_VERSION}",
    )
    _run(
        "uv",
        "pip",
        "install",
        "--system",
        "--upgrade",
        f"gradio=={GRADIO_VERSION}",
        HUGGINGFACE_HUB_REQUIREMENT,
        TRANSFORMERS_REQUIREMENT,
        DIFFUSERS_REQUIREMENT,
        f"kernels=={KERNELS_VERSION}",
        "accelerate>=1.12",
        "peft>=0.18",
        "safetensors>=0.7",
        "einops>=0.8.2",
        "onnx>=1.19,<2",  # TensorRT compiler graph-based quantization detection
        "decord==0.6.0",
        "imageio>=2.37.2",
        f"imageio-ffmpeg=={IMAGEIO_FFMPEG_VERSION}",
        "requests>=2.32",
        "openai>=3.16.2,<4",
        "json-repair>=0.60",
        "websocket-client>=1.8",
        "aiohttp>=3.11,<4",
        "httpx>=0.27",
        "socksio>=1.0",
        "uvicorn>=0.30",
        f"wsproto=={WSPROTO_VERSION}",
        f"pedalboard=={PEDALBOARD_VERSION}",
        f"ultralytics=={ULTRALYTICS_VERSION}",
        "Pillow>=10",
        *DEPTH_PRO2_EXTRA_REQUIREMENTS,
        *VIDEO_DOWNLOAD_REQUIREMENTS,
        f"numpy=={NUMPY_VERSION}",
        f"scipy=={SCIPY_VERSION}",
        TENSORRT_PACKAGE,
        "setuptools<82",
        "--constraint",
        install_constraints,
    )

    import torch as _torch
    if not str(_torch.__version__).startswith(TORCH_VERSION + "+cu130"):
        raise RuntimeError(
            f"Unexpected Torch ABI before Sage install: "
            f"{_torch.__version__}; expected {TORCH_VERSION}+cu130"
        )

    raw_profile = os.environ.get("H3_GPU_PROFILE", "").strip().lower()
    gpu_profile = raw_profile if raw_profile in {"a100", "h100", "h200", "b200", "b300"} else "default"
    if gpu_profile == "default":
        print(
            f"[modal-h3] Installing prebuilt SageAttention wheel: "
            f"{SAGE_WHEEL_NAME}",
            flush=True,
        )
        _run(
            "uv",
            "pip",
            "install",
            "--system",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            SAGE_WHEEL_URL,
        )
        sage_import = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sageattention; "
                    "print(getattr(sageattention, '__version__', 'unknown')); "
                    "print(sageattention.__file__)"
                ),
            ],
            text=True,
            capture_output=True,
        )
        if sage_import.returncode != 0:
            raise RuntimeError(
                "Prebuilt SageAttention wheel failed fresh-process import: "
                + (sage_import.stderr or sage_import.stdout).strip()
            )
        print(
            "[modal-h3] SageAttention fresh-import OK: "
            + sage_import.stdout.strip().replace("\\n", " | "),
            flush=True,
        )
    else:
        print(
            f"[modal-h3] {gpu_profile.upper()}: using PyTorch dense attention; "
            "skipping SM120 SageAttention wheel",
            flush=True,
        )

    # Only these nodes install requirements. Preserve the tested resolution order.
    for name in (
        "kandinsky6-sr", "ComfyUI-CodecOPSD", "ComfyUI_sol-attn_Blackwell",
        "ComfyUI-PlagueKind-Nodes", "Veda-on-ComfyUI", "ComfyUI-Spectrum-MiniMax-H3",
        "ComfyUI-MiniMax-H3-Turbo", "ComfyUI-LTXVideo", "ComfyUI-KJNodes",
        "comfyui_controlnet_aux", "ComfyUI-Video-Depth-Anything",
    ):
        requirements = nodes / name / "requirements.txt"
        if not requirements.is_file():
            continue
        filtered, skipped = filter_pinned_requirements(
            requirements.read_text(encoding="utf-8").splitlines()
        )
        for package, requirement in skipped:
            print(
                f"[modal-h3] Keeping pinned {package}; skipping "
                f"{requirements.parent.name} entry: {requirement}",
                flush=True,
            )
        filtered_path = requirements.with_name(".h3-filtered-requirements.txt")
        filtered_path.write_text(
            "\n".join(filtered) + "\n", encoding="utf-8"
        )
        try:
            if requirements.parent.name == "comfyui_controlnet_aux":
                _run(
                    "uv", "pip", "install", "--system", "--upgrade",
                    "--constraint", install_constraints,
                    "-r", filtered_path,
                )
            else:
                _run(
                    "uv",
                    "pip",
                    "install",
                    "--system",
                    "--no-deps",
                    "--constraint",
                    install_constraints,
                    "-r",
                    filtered_path,
                    *(LTX_HDR_REQUIREMENTS if requirements.parent.name == "ComfyUI-LTXVideo" else ()),
                )
        finally:
            filtered_path.unlink(missing_ok=True)
    _run(
        "uv", "pip", "install", "--system", "--upgrade", "--no-deps",
        HUGGINGFACE_HUB_REQUIREMENT,
    )
    # Restore the Kornia version checked with the pinned LTXVideo source.
    _run(
        "uv", "pip", "install", "--system", "--upgrade", "--no-deps",
        f"kornia=={KORNIA_VERSION}", f"kornia-rs=={KORNIA_RS_VERSION}",
    )
    kornia_import = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import kornia; "
                "from kornia.geometry.transform.pyramid import build_pyramid; "
                "print(kornia.__version__)"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if kornia_import.returncode != 0:
        raise RuntimeError(
            "LTX Kornia compatibility verification failed: "
            + (kornia_import.stderr or kornia_import.stdout).strip()
        )
    print(
        "[modal-h3] LTX Kornia compatibility OK: "
        + kornia_import.stdout.strip(),
        flush=True,
    )
    _run(
        "uv", "pip", "install", "--system", "--upgrade", "--no-deps",
        TIMM_REQUIREMENT,
    )
    _run(
        "uv", "pip", "install", "--system", "--upgrade", "--no-deps",
        f"git+{DEPTH_PRO2_REPO}@{DEPTH_PRO2_REF}",
        f"git+{UTILS3D_MOGE_REPO}@{UTILS3D_MOGE_REF}",
        f"git+{FLEX_GEMM_REPO}@{FLEX_GEMM_REF}",
        f"git+{MOGE_REPO}@{MOGE_REF}",
    )
    controlnet_import = subprocess.run(
        [
            sys.executable,
            "-c",
            "import lazy_loader, matplotlib, pyparsing, skimage",
        ],
        text=True,
        capture_output=True,
    )
    if controlnet_import.returncode != 0:
        raise RuntimeError(
            "ControlNet Aux dependency verification failed: "
            + (controlnet_import.stderr or controlnet_import.stdout).strip()
        )
    depth_import = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from depth_pro_2.model import PRESETS, DepthPro2, to_normalized_tensor; "
                "import pillow_heif, timm; assert 'depthpro2-s' in PRESETS; print(timm.__version__)"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if depth_import.returncode != 0:
        raise RuntimeError(
            "Depth Pro 2 dependency verification failed: "
            + (depth_import.stderr or depth_import.stdout).strip()
        )
    # Custom-node requirements must not drift the pinned Torch/NumPy ABI.
    _run(
        "uv", "pip", "install", "--system", "--upgrade",
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        f"torchaudio=={TORCHAUDIO_VERSION}",
        "--index-url", TORCH_INDEX,
    )
    _run(
        "uv", "pip", "install", "--system", "--upgrade",
        f"numpy=={NUMPY_VERSION}",
        f"scipy=={SCIPY_VERSION}",
    )
    trt_import = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import tensorrt as trt; "
                "assert hasattr(trt, 'Builder'); "
                "print(trt.__version__)"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if trt_import.returncode != 0:
        raise RuntimeError(
            "TensorRT builder failed fresh-process import: "
            + (trt_import.stderr or trt_import.stdout).strip()
        )
    print(
        "[modal-h3] TensorRT builder fresh-import OK: "
        + trt_import.stdout.strip(),
        flush=True,
    )

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.2-devel-ubuntu24.04",
        add_python="3.12",
    )
    .entrypoint([])
    .apt_install(
        "build-essential",
        "ca-certificates",
        "curl",
        "ffmpeg",
        "git",
        "libgl1",
        "libglib2.0-0",
        "libsndfile1",
        "pkg-config",
    )
    .uv_pip_install("uv>=0.8", "setuptools<82", "wheel")
    .uv_pip_install(
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        f"torchaudio=={TORCHAUDIO_VERSION}",
        index_url=TORCH_INDEX,
    )
)


# SGLang-Omni in its own cached layer before ComfyUI. Some of
# its dependencies (cdifflib) compile C extensions; the standalone Python asks
# for clang, which the image lacks, so build them with the installed gcc.
image = image.run_commands(
    *(f"CC=gcc CXX=g++ {shlex.join(command)}"
      for command in drama3_sglang_install_commands(SGLANG_OMNI_VENV)),
    f"echo {drama3_sglang_fingerprint()} > "
    f"{(SGLANG_OMNI_VENV / DRAMA3_SGLANG_READY_MARKER).as_posix()}",
)

# Nemotron 3.5 Transcribe's NeMo Speech + vLLM stack (Python 3.13, its own lockfile) in a
# fourth interpreter; the image's CUDA 13 nvcc builds FlashInfer's NVFP4 kernels on first start.
image = image.run_commands(
    *(f"CC=gcc CXX=g++ {shlex.join(command)}" for command in nemotron_install_commands(NEMOTRON_VENV)),
    f"echo {nemotron_fingerprint()} > {(NEMOTRON_VENV / NEMOTRON_READY_MARKER).as_posix()}",
)

# Qwen VoiceDesign and Stable Audio 3 Medium share one cached layer: Qwen's pinned
# Transformers stack, stable-audio-tools and FlashAttention. Weights stay on the
# models volume and download only when a voice or sound is first requested.
image = image.run_commands(
    *(shlex.join(command) for command in audio_tools_install_commands(AUDIO_TOOLS_VENV)),
    f"echo {audio_tools_fingerprint()} > "
    f"{(AUDIO_TOOLS_VENV / AUDIO_TOOLS_READY_MARKER).as_posix()}",
)

# Dub & Translate's audio-separator, OmniVAD, Qwen3-ASR and Hy-MT: qwen-asr's own
# Transformers pin keeps them in a third interpreter. Weights download on first use.
# audio-separator's diffq compiles from source; build it with gcc, as for SGLang-Omni.
image = image.run_commands(
    *(f"CC=gcc CXX=g++ {shlex.join(command)}" for command in dub_tools_install_commands(DUB_TOOLS_VENV)),
    f"echo {dub_tools_fingerprint()} > "
    f"{(DUB_TOOLS_VENV / DUB_TOOLS_READY_MARKER).as_posix()}",
)

# MuseTalk 1.5, LatentSync 1.6, and TBDub lip-sync backends share one isolated
# diffusers 0.32.2 environment beside ComfyUI. Model checkpoints download lazily on first use.
image = image.run_commands(
    *(f"CC=gcc CXX=g++ {shlex.join(command)}" for command in lip_sync_install_commands(LIP_SYNC_VENV)),
    f"echo {lip_sync_fingerprint()} > "
    f"{(LIP_SYNC_VENV / LIP_SYNC_READY_MARKER).as_posix()}",
)

# Kandinsky ImageSR 2.0 requires diffusers>=0.41 and transformers>=5.20, so it runs in
# an isolated environment beside ComfyUI. Model weights download lazily on first use.
image = image.run_commands(
    *(shlex.join(command) for command in kandinsky_imagesr_install_commands(KANDINSKY_IMAGESR_VENV)),
    f"echo {kandinsky_imagesr_fingerprint()} > "
    f"{(KANDINSKY_IMAGESR_VENV / KANDINSKY_IMAGESR_READY_MARKER).as_posix()}",
)

# Baidu Unlimited-SVG requires transformers==4.46.3, so it runs in an isolated
# environment beside ComfyUI. Model weights download lazily on first use.
image = image.run_commands(
    *(shlex.join(command) for command in unlimited_svg_install_commands(UNLIMITED_SVG_VENV)),
    f"echo {unlimited_svg_fingerprint()} > "
    f"{(UNLIMITED_SVG_VENV / UNLIMITED_SVG_READY_MARKER).as_posix()}",
)

# Shengshu Vidu S3 (Avatar + Editing) requires Python 3.14 + cp314 attention wheels,
# so it runs in its own isolated single-GPU environment beside ComfyUI. Weights download on first use.
image = image.run_commands(
    *(shlex.join(command) for command in vidu_s3_install_commands(VIDU_S3_VENV)),
    f"echo {vidu_s3_fingerprint()} > "
    f"{(VIDU_S3_VENV / VIDU_S3_READY_MARKER).as_posix()}",
)

# Keep MOSS Python's Transformers environment in its own layer so the first short
# clip in a fresh container only needs the model checkpoint from the volume.
image = image.run_commands(
    *(shlex.join(command) for command in moss_python_install_commands(MOSS_PYTHON_VENV)),
    f"echo {moss_python_fingerprint()} > {(MOSS_PYTHON_VENV / MOSS_PYTHON_READY_MARKER).as_posix()}",
)

# Prebuild the shared vLLM-Omni environment (Breeze-TTS-2 + native Haru) in its own layer; weights download lazily to the volume.
image = image.run_commands(
    *(
        f"VLLM_OMNI_TARGET_DEVICE=cuda CC=gcc CXX=g++ {shlex.join(command)}"
        for command in vllm_omni_install_commands(VLLM_OMNI_VENV)
    ),
    f"echo {vllm_omni_fingerprint()} > {(VLLM_OMNI_VENV / VLLM_OMNI_READY_MARKER).as_posix()}",
)

# Preinstall the pinned Basalt local LLM binary + lightweight Python server venv; `.basalt` weights download lazily to the volume.
_BASALT_ARCHIVE_URL = basalt_release_url("linux-x64", BASALT_VERSION)
image = image.run_commands(
    (
        f"rm -rf {shlex.quote(BASALT_DIR.as_posix())} /tmp/h3-basalt-extract "
        f"&& mkdir -p {shlex.quote(BASALT_DIR.as_posix())} /tmp/h3-basalt-extract "
        f"&& curl -fsSL --retry 3 --connect-timeout 20 {shlex.quote(_BASALT_ARCHIVE_URL)} -o /tmp/h3-basalt.tar.gz "
        f"&& tar -xzf /tmp/h3-basalt.tar.gz -C /tmp/h3-basalt-extract "
        f"&& python -c \"import pathlib, shutil; "
        f"src = pathlib.Path('/tmp/h3-basalt-extract'); "
        f"items = [p for p in src.iterdir() if p.name != '__MACOSX']; "
        f"root = items[0] if len(items) == 1 and items[0].is_dir() else src; "
        f"dst = pathlib.Path({BASALT_DIR.as_posix()!r}); "
        f"[shutil.move(str(p), str(dst / p.name)) for p in root.iterdir()]\" "
        f"&& chmod +x {shlex.quote((BASALT_DIR / 'bin').as_posix())}/basalt* "
        f"&& rm -rf /tmp/h3-basalt.tar.gz /tmp/h3-basalt-extract"
    ),
    *(shlex.join(command) for command in basalt_venv_install_commands(BASALT_DIR)),
    f"echo {basalt_fingerprint('linux-x64', BASALT_VERSION)} > {(BASALT_DIR / BASALT_READY_MARKER).as_posix()}",
)

# Cohere Transcribe 2.0 requires transformers main (`cohere_asr_v2`), isolated from ComfyUI and dub-tools.
# Weights download lazily to the volume on first use.
image = image.run_commands(
    *(shlex.join(command) for command in cohere_transcribe_install_commands(COHERE_TRANSCRIBE_VENV)),
    f"echo {cohere_transcribe_fingerprint()} > {(COHERE_TRANSCRIBE_VENV / COHERE_TRANSCRIBE_READY_MARKER).as_posix()}",
)

# Optional Pyannote + WeSpeaker diarization and voice identity worker, isolated from dub-tools.
image = image.run_commands(
    *(shlex.join(command) for command in diarization_install_commands(DIARIZATION_VENV)),
    f"echo {diarization_fingerprint()} > {(DIARIZATION_VENV / DIARIZATION_READY_MARKER).as_posix()}",
)

# Keep source pins and GPU selection downstream of all isolated workers.
if IS_LOCAL:
    for local_path, remote_path in _BUILD_LOCAL_MOUNTS:
        image = image.add_local_file(
            local_path,
            remote_path=remote_path.as_posix(),
            copy=True,
        )

image = image.env({"H3_MODAL_GPU": GPU, "H3_GPU_PROFILE": GPU_PROFILES[GPU]}).run_function(
    build,
    timeout=7200,
    kwargs={"revision": REVISION},
)

# Dub & Translate enables Desert Ant Align timestamp refinement by default.
# Ubuntu 24.04's Node package is too old for its native SDK (Node >=22).
# Keep this after the expensive Python layers so adding it reuses those builds.
image = (
    image.run_commands(
        "curl -fsSL --retry 3 --connect-timeout 20 https://deb.nodesource.com/setup_22.x -o /tmp/h3-nodesource-setup.sh",
        "bash /tmp/h3-nodesource-setup.sh",
        "grep -rq nodesource /etc/apt/sources.list.d/",
    )
    .apt_install("nodejs")
    .run_commands(
        "node -e \"if (Number(process.versions.node.split('.')[0]) < 22) process.exit(1)\"",
        "npm --version",
        "rm /tmp/h3-nodesource-setup.sh",
    )
    # Soundstage burns subtitles into its videos; Noto CJK covers Chinese, Japanese and Korean
    # (and Latin). After the expensive layers, so adding it reuses those builds.
    .apt_install("fonts-noto-cjk", "fontconfig")
    .uv_pip_install(PLAYWRIGHT_REQUIREMENT)
    .env({"PLAYWRIGHT_BROWSERS_PATH": "/opt/playwright"})
    .run_commands("python -m playwright install --with-deps --only-shell chromium")
    # MediaPipe FaceMesh for lip-sync mouth-motion (MAR) backup and landmark lip/jaw masks.
    # Installed with --no-deps so pinned numpy/opencv/protobuf constraints stay untouched.
    .run_commands(
        "uv pip install --system --no-deps mediapipe==0.10.21",
        "uv pip install --system flatbuffers absl-py attrs",
    )
)

def with_project_tailscale(image, secret_name, secret_env="H3_MODAL_TAILSCALE_SECRET"):
    if not secret_name:
        return image
    return install_tailscale(image).env({
        secret_env: secret_name,
        "H3_TAILSCALE_WORKSHOP_TAG": os.getenv("H3_TAILSCALE_WORKSHOP_TAG", "tag:persistent"),
    })


if IS_LOCAL:
    image = with_project_tailscale(image, TAILSCALE_SECRET_NAME)
    image = mount_runtime(image, LOCAL, ROOT, _RUNTIME_LOCAL_MOUNTS, PACKAGES)

volume = modal.Volume.from_name(VOL, create_if_missing=True)
app = modal.App(APP, image=image)
hf_secret = modal.Secret.from_name(
    HF_SECRET_NAME,
    required_keys=["HF_TOKEN"],
)
deployment_secrets = [hf_secret]
if TAILSCALE_SECRET_NAME:
    deployment_secrets.append(modal.Secret.from_name(TAILSCALE_SECRET_NAME))

# Prism Workshop uses this small CPU image; it does not build or import ComfyUI.
console_image = (
    modal.Image.debian_slim(python_version="3.12")
    # ffmpeg/ffprobe: media library posters and video metadata.
    .apt_install("ffmpeg")
    .env({"PLAYWRIGHT_BROWSERS_PATH": "/opt/playwright"})
)
workshop_secrets = deployment_secrets
if WORKSHOP_TAILSCALE_SECRET_NAME:
    workshop_secrets = [hf_secret, modal.Secret.from_name(WORKSHOP_TAILSCALE_SECRET_NAME)]
if IS_LOCAL:
    # Image recipes are resolved by the local deploy process. The GPU build's
    # remote module import must not need this CPU-only dependency module.
    from h3_workshop_requirements import WORKSHOP_REQUIREMENTS

    console_image = console_image.uv_pip_install(*WORKSHOP_REQUIREMENTS).run_commands(
        "python -m playwright install --with-deps --only-shell chromium",
    )
    if WORKSHOP_TAILSCALE_SECRET_NAME:
        console_image = with_project_tailscale(
            console_image, WORKSHOP_TAILSCALE_SECRET_NAME, "H3_MODAL_WORKSHOP_TAILSCALE_SECRET",
        )
    else:
        console_image = with_project_tailscale(console_image, TAILSCALE_SECRET_NAME)
    # This CPU image also imports the main deploy module's build configuration.
    console_files = (
        *WORKSHOP_FILES, "h3_sources.py", "h3_node_patches.py",
        *(f"prompts/{name}" for name in PROMPT_FILES),
    )
    console_image = mount_runtime(
        console_image, LOCAL, ROOT, ((LOCAL / name, ROOT / name) for name in console_files), PACKAGES,
    )


def layout() -> None:
    for path in (MODELS, INPUT, OUTPUT, LOGS):
        Path(path).mkdir(parents=True, exist_ok=True)

    mappings = (
        (COMFY / "models", MODELS),
        (COMFY / "input", INPUT),
        (COMFY / "output", OUTPUT),
    )
    for destination, source in mappings:
        dest = Path(destination)
        src = Path(source)

        if dest.is_symlink():
            dest.unlink()
        elif dest.exists():
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(src, target_is_directory=True)


def prepare_runtime_models() -> None:
    """Use the Workshop's files; generation downloads missing assets on demand.

    No volume.reload(): the Workshop and this endpoint never run at once, so the
    container starts with the latest commits.
    """
    from h3_models import build_model_config, write_json_atomic

    layout()
    write_json_atomic(Path(CONFIG), build_model_config(Path(MANIFEST).name))
    volume.commit()


def service_env() -> dict[str, str]:
    env = os.environ.copy()
    pytorch_attention = env.get("H3_GPU_PROFILE", "").strip().lower() in {"a100", "h100", "h200", "b200", "b300"}
    env.update(
        {
            "COMFY_DIR": COMFY.as_posix(),
            "COMFY_URL": f"http://127.0.0.1:{COMFY_PORT}",
            "MODELS_CONFIG": CONFIG.as_posix(),
            "GRADIO_OUTPUT_DIR": OUTPUT.as_posix(),
            "H3_WORKSPACE_DIR": (DATA / "h3-workspace").as_posix(),
            "H3_SGLANG_OMNI_VENV": SGLANG_OMNI_VENV.as_posix(),
            "H3_DRAMA3_SGLANG_VENV": SGLANG_OMNI_VENV.as_posix(),
            "H3_DRAMA3_SGLANG_DATA": DRAMA3_SGLANG_DATA.as_posix(),
            "H3_AUDIO_TOOLS_VENV": AUDIO_TOOLS_VENV.as_posix(),
            "H3_DUB_TOOLS_VENV": DUB_TOOLS_VENV.as_posix(),
            "H3_MOSS_PYTHON_VENV": MOSS_PYTHON_VENV.as_posix(),
            "H3_COHERE_TRANSCRIBE_VENV": COHERE_TRANSCRIBE_VENV.as_posix(),
            "H3_DIARIZATION_VENV": DIARIZATION_VENV.as_posix(),
            "H3_LIP_SYNC_VENV": LIP_SYNC_VENV.as_posix(),
            "H3_KANDINSKY_IMAGESR_VENV": KANDINSKY_IMAGESR_VENV.as_posix(),
            "H3_UNLIMITED_SVG_VENV": UNLIMITED_SVG_VENV.as_posix(),
            "H3_VIDU_S3_VENV": VIDU_S3_VENV.as_posix(),
            "H3_NEMOTRON_VENV": NEMOTRON_VENV.as_posix(),
            "H3_NEMOTRON_DATA": NEMOTRON_DATA.as_posix(),
            "H3_VLLM_OMNI_VENV": VLLM_OMNI_VENV.as_posix(),
            "H3_BREEZE_OMNI_VENV": VLLM_OMNI_VENV.as_posix(),
            "H3_BREEZE_OMNI_DATA": BREEZE_OMNI_DATA.as_posix(),
            "H3_BREEZE_OMNI_MODELS": (MODELS / "breeze_serving").as_posix(),
            "H3_DRAMA3_SGLANG_MODELS": (MODELS / "drama3_serving").as_posix(),
            "H3_PODCAST_HARU_VENV": VLLM_OMNI_VENV.as_posix(),
            "H3_PODCAST_HARU_DATA": HARU_SERVING_DATA.as_posix(),
            "H3_PODCAST_HARU_MODELS": (MODELS / "haru_serving").as_posix(),
            "H3_BASALT_DIR": BASALT_DIR.as_posix(),
            "H3_BASALT_DATA": BASALT_DATA.as_posix(),
            # The Drama 3 server commits its kernel caches to this volume.
            "H3_MODAL_COMMIT_VOLUME": VOL,
            "SERVER_ATTENTION_BACKEND": "sla" if pytorch_attention else "sol",
            "SERVER_DENSE_ATTENTION_BACKEND": "pytorch" if pytorch_attention else "comfy-kitchen",
            # Modal already provides the public endpoint.
            "ENABLE_CLOUDFLARE_TUNNEL": "false",
            "GRADIO_SHARE": "false",
            "SERVER_MEMORY_PROFILE": "dynamic",
            "GRADIO_ANALYTICS_ENABLED": "False",
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": "/tmp/hf",
            "XDG_CACHE_HOME": "/tmp/cache",
        }
    )
    for name in (*GPT_IMAGE_SECRET_ENVS, "MAISPEECH_API_KEY", "maispeech_api_key", "MAISPEECH_ENDPOINT", "maispeech_endpoint"):
        value = os.getenv(name, "").strip()
        if value:
            env[name] = value
        else:
            env.pop(name, None)
    return env


def wait_for_service(
    url: str,
    process: subprocess.Popen,
    *,
    timeout: int,
    label: str,
) -> None:
    print(f"[modal-h3] Waiting for {label}: {url}", flush=True)
    deadline = time.monotonic() + timeout
    last_error = None

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"{label} exited before becoming ready: "
                f"{process.returncode}"
            )
        try:
            with urlopen(url, timeout=5) as response:
                if response.status < 500:
                    print(f"[modal-h3] {label} is ready", flush=True)
                    return
        except Exception as exc:
            last_error = exc
        time.sleep(2)

    raise TimeoutError(f"{label} did not start: {last_error}")


def wait_for_comfy_frontend(
    url: str,
    process: subprocess.Popen,
    *,
    timeout: int,
    label: str,
) -> None:
    print(f"[modal-h3] Checking {label}: {url}", flush=True)
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"{label} exited before its frontend became ready: "
                f"{process.returncode}"
            )
        try:
            count = probe_comfy_frontend(url)
            workflow_size = probe_comfy_workflow(url)
            print(
                f"[modal-h3] {label} served {count} frontend assets and "
                f"a {workflow_size}-byte nested workflow",
                flush=True,
            )
            return
        except Exception as exc:
            last_error = exc
        time.sleep(2)
    raise TimeoutError(f"{label} frontend did not start: {last_error}")


@app.function(
    image=console_image,
    timeout=21600,
    volumes={DATA.as_posix(): volume},
    secrets=workshop_secrets,
    max_containers=1,
    scaledown_window=SCALEDOWN_WINDOW,
)
@modal.concurrent(max_inputs=100)
@modal.web_server(
    UI_PORT, startup_timeout=180, label="workshop", requires_proxy_auth=PROXY_AUTH,
)
def workshop():
    from h3_workshop import serve

    prepare_runtime_models()
    os.environ.update(cpu_studio_env())
    serve(Path(DATA), volume, port=UI_PORT, script_dir=Path(ROOT))


def start_comfy() -> subprocess.Popen:
    """Prepare the volume layout and start ComfyUI; returns once it answers."""
    print(
        "[modal-h3] Hugging Face token injected: "
        + ("yes" if os.getenv("HF_TOKEN") else "no"),
        flush=True,
    )
    prepare_runtime_models()

    # User workflow files live in the image filesystem rather than the model
    # volume. Re-sync before snapshotting so a reused image layer can never
    # expose newer UI mappings without their corresponding JSON templates.
    workflow_source = (
        Path(COMFY) / "custom_nodes" / "ComfyUI-LTXVideo"
        / "example_workflows" / "2.5"
    )
    workflow_destination = (
        Path(COMFY) / "user" / "default" / "workflows" / "LTX 2.5"
    )
    workflows = sync_ltx25_workflows(workflow_source, workflow_destination)
    print(
        f"[modal-h3] runtime-synced {len(workflows)} official LTX 2.5 "
        f"workflows to {workflow_destination}",
        flush=True,
    )

    env = service_env()
    # ComfyUI-H3-FaceRefine's face picker routes read any path a request names. Prism never
    # uses them, so confine them to ComfyUI's folder.
    env.setdefault("H3_FACEREFINE_STRICT_PATHS", "1")

    comfy_args = [
        "python",
        "-u",
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(COMFY_PORT),
        "--fast",
        "fp16_accumulation",
        "--use-pytorch-cross-attention" if env.get("SERVER_DENSE_ATTENTION_BACKEND") == "pytorch" else "--use-ck-attention",
        # ComfyUI's default RAM-pressure cache keeps every node result until free RAM
        # runs low. Inside a Modal container it measures the whole host's RAM, so the
        # decoded frames and latents of every render pile up (hundreds of GiB over a
        # storyboard queue) and are billed. Classic caching keeps only the latest
        # prompt's results, which is all the unchanged-node reuse between renders needs.
        "--cache-classic",
    ]
    dense_label = (
        "PyTorch"
        if env.get("SERVER_DENSE_ATTENTION_BACKEND") == "pytorch"
        else "Comfy Kitchen"
    )
    print(
        f"[modal-h3] GPU profile: {env.get('H3_GPU_PROFILE', 'default')}; "
        f"dense/fallback attention: {dense_label}",
        flush=True,
    )
    comfy_args += ["--enable-cors-header", "*"]

    print("[modal-h3] Launching ComfyUI", flush=True)
    comfy_process = subprocess.Popen(
        comfy_args,
        cwd=COMFY.as_posix(),
        env=env,
    )
    wait_for_service(
        f"http://127.0.0.1:{COMFY_PORT}/system_stats",
        comfy_process,
        timeout=20 * 60,
        label="ComfyUI",
    )
    return comfy_process


def gradio_env() -> dict[str, str]:
    env = service_env()
    env["GRADIO_SERVER_NAME"] = "0.0.0.0"
    env["GRADIO_SERVER_PORT"] = str(UI_PORT)
    return env


def cpu_studio_env() -> dict[str, str]:
    env = gradio_env()
    env["H3_CPU_ONLY"] = "1"
    return env


def publish_gradio(gradio_process: subprocess.Popen) -> None:
    """Wait for the UI, persist its workspace, and check the ComfyUI proxy."""
    wait_for_service(
        f"http://127.0.0.1:{UI_PORT}/",
        gradio_process,
        timeout=10 * 60,
        label="Gradio",
    )
    # Persist the initialized database and owner secret before serving the UI;
    # do not depend on a background volume commit for the next cold start.
    volume.commit()
    print(
        f"[modal-h3] Public Gradio server is listening on port {UI_PORT}",
        flush=True,
    )
    try:
        wait_for_comfy_frontend(
            f"http://127.0.0.1:{UI_PORT}/comfyui/",
            gradio_process,
            timeout=30,
            label="ComfyUI proxy",
        )
    except Exception as exc:
        print(
            "[modal-h3] WARNING: Main UI is running, but "
            f"/comfyui asset validation failed: {exc}",
            flush=True,
        )


GPU_SERVICE = dict(
    gpu=GPU,
    cpu=1,
    memory=1024,
    timeout=86400,
    startup_timeout=3600,
    volumes={DATA.as_posix(): volume},
    secrets=deployment_secrets,
    min_containers=MIN_CONTAINERS,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=SCALEDOWN_WINDOW,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)


@app.cls(**GPU_SERVICE)
@modal.concurrent(max_inputs=100)
class H3Service:
    @modal.enter(snap=True)
    def start(self):
        print("[modal-h3] Starting MiniMax H3 service", flush=True)
        self.comfy_process = start_comfy()

    @modal.enter(snap=False)
    def check_services(self):
        # Reuse ComfyUI, but initialize Gradio against this container's mounted
        # volume. Capturing its WorkspaceStore, owner secret and job coordinator
        # would retain stale state after the volume changes between restores.
        wait_for_service(
            f"http://127.0.0.1:{COMFY_PORT}/system_stats",
            self.comfy_process,
            timeout=20 * 60,
            label="ComfyUI after restore",
        )
        print("[modal-h3] Launching Gradio", flush=True)
        self.gradio_process = subprocess.Popen(
            ["python", "-u", UI.as_posix()],
            env=gradio_env(),
        )
        publish_gradio(self.gradio_process)

    @modal.web_server(
        UI_PORT,
        startup_timeout=3600,
        label="h3",
        requires_proxy_auth=PROXY_AUTH,
    )
    def serve(self):
        """Expose the servers initialized by the snapshot lifecycle hooks."""

    @modal.exit()
    def stop(self):
        try:
            volume.commit()
        except Exception as exc:
            print(f"[modal-h3] Could not commit volume on exit: {exc}", flush=True)


# Preloaded endpoints: the snapshot also holds a workflow's default models on the
# GPU, so a restored container serves its first request without loading them.
# Prism Studio loads them before opening the workspace (h3_ui/snapshot_preload.py)
# and builds the UI only after each restore, against the current volume.
SNAPSHOT_READY = PurePosixPath("/tmp/h3-snapshot-preload-ready")
PRELOAD_TIMEOUT = 55 * 60  # A first start downloads the default models.
# Files the loaded Soundstage processes keep open stay off the volume while a
# snapshot is taken; their caches and logs are copied to the volume instead.
SNAPSHOT_LOCAL = PurePosixPath("/opt/h3-snapshot")
SNAPSHOT_DRAMA3_DATA = SNAPSHOT_LOCAL / "drama3-serving"
SNAPSHOT_AUDIO_TOOLS_LOGS = SNAPSHOT_LOCAL / "audio_tools"


def wait_for_preload(process: subprocess.Popen, *, timeout: int, label: str) -> None:
    print(f"[modal-h3] Waiting for {label}", flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"{label} exited before its models loaded: {process.returncode}"
            )
        if Path(SNAPSHOT_READY).is_file():
            print(f"[modal-h3] {label} finished", flush=True)
            return
        time.sleep(2)
    raise TimeoutError(f"{label} did not finish in {timeout}s")


class PreloadedService:
    """Snapshot lifecycle shared by the preloaded endpoints; ``preload`` names the workflow."""

    preload = ""

    def preload_env(self) -> dict[str, str]:
        return {}

    def persist(self) -> None:
        """Copy container-local caches and logs to the volume."""

    @modal.enter(snap=True)
    def start(self):
        print(f"[modal-h3] Starting MiniMax H3 with {self.preload} models", flush=True)
        self.comfy_process = start_comfy()
        Path(SNAPSHOT_READY).unlink(missing_ok=True)
        env = gradio_env()
        env.update(
            self.preload_env(),
            H3_SNAPSHOT_PRELOAD=self.preload,
            H3_SNAPSHOT_READY_FILE=SNAPSHOT_READY.as_posix(),
        )
        print("[modal-h3] Launching Gradio to preload models", flush=True)
        self.gradio_process = subprocess.Popen(
            ["python", "-u", UI.as_posix()],
            env=env,
            stdin=subprocess.PIPE,
        )
        wait_for_preload(
            self.gradio_process,
            timeout=PRELOAD_TIMEOUT,
            label=f"{self.preload} preload",
        )
        # Restore resolves volume paths before any hook runs; commit downloads and
        # caches synchronously now, as a background commit is no barrier.
        self.persist()
        volume.commit()

    @modal.enter(snap=False)
    def resume(self):
        wait_for_service(
            f"http://127.0.0.1:{COMFY_PORT}/system_stats",
            self.comfy_process,
            timeout=20 * 60,
            label="ComfyUI after restore",
        )
        print("[modal-h3] Starting the Gradio UI after restore", flush=True)
        self.gradio_process.stdin.write(b"serve\n")
        self.gradio_process.stdin.flush()
        publish_gradio(self.gradio_process)

    @modal.exit()
    def stop(self):
        try:
            self.persist()
            volume.commit()
        except Exception as exc:
            print(f"[modal-h3] Could not persist runtime caches: {exc}", flush=True)


@app.cls(**GPU_SERVICE)
@modal.concurrent(max_inputs=100)
class H3VideoService(PreloadedService):
    """The MiniMax H3 tab's default Video workflow models, loaded in ComfyUI."""

    preload = "video"

    @modal.web_server(
        UI_PORT,
        startup_timeout=3600,
        label="h3-video",
        requires_proxy_auth=PROXY_AUTH,
    )
    def serve(self):
        """Expose the servers initialized by the snapshot lifecycle hooks."""


@app.cls(**GPU_SERVICE)
@modal.concurrent(max_inputs=100)
class H3SoundstageService(PreloadedService):
    """Soundstage Auto's default models: Qwen VoiceDesign, Stable Audio 3 and Drama 3 on SGLang-Omni."""

    preload = "soundstage"

    def preload_env(self) -> dict[str, str]:
        local = Path(SNAPSHOT_DRAMA3_DATA)
        # Seed compiled kernels; never inherit earlier logs or reference media.
        if (Path(DRAMA3_SGLANG_DATA) / "cache").is_dir():
            shutil.copytree(
                Path(DRAMA3_SGLANG_DATA) / "cache", local / "cache", dirs_exist_ok=True,
            )
        for name in ("cache", "logs", "media"):
            (local / name).mkdir(parents=True, exist_ok=True)
        Path(SNAPSHOT_AUDIO_TOOLS_LOGS).mkdir(parents=True, exist_ok=True)
        return {
            "H3_DRAMA3_SGLANG_DATA": local.as_posix(),
            "H3_AUDIO_TOOLS_LOG_DIR": SNAPSHOT_AUDIO_TOOLS_LOGS.as_posix(),
        }

    def persist(self) -> None:
        local = Path(SNAPSHOT_DRAMA3_DATA)
        for name in ("cache", "logs"):
            if (local / name).is_dir():
                shutil.copytree(
                    local / name, Path(DRAMA3_SGLANG_DATA) / name, dirs_exist_ok=True,
                )
        if Path(SNAPSHOT_AUDIO_TOOLS_LOGS).is_dir():
            shutil.copytree(
                Path(SNAPSHOT_AUDIO_TOOLS_LOGS), Path(OUTPUT) / "audio_tools",
                dirs_exist_ok=True,
            )

    @modal.web_server(
        UI_PORT,
        startup_timeout=3600,
        label="h3-soundstage",
        requires_proxy_auth=PROXY_AUTH,
    )
    def serve(self):
        """Expose the servers initialized by the snapshot lifecycle hooks."""
