"""Kandinsky3D client, weight layout, and Image-to-3D + PBR orchestration backed by unified `h3-serve`.

Routes two-stage Image-to-3D mesh generation (`POST /v1/vision/mesh3d`), six-view PBR texture
baking (`POST /v1/vision/texture3d`), and deterministic multi-view turnaround rendering
(`POST /v1/vision/mesh3d/render`) through the shared single-process `h3-serve` daemon so
Kandinsky3D co-hosts cleanly with SAM 3.1, Depth Pro 2, MoGe-3, Kandinsky ImageSR,
Unlimited-SVG, and audio models with `<0.5s` pinned-RAM `/sleep` and `/wake_up`.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from typing import Any, Callable, Sequence

from h3_app.errors import H3Error
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu
from h3_requirements import (
    KANDINSKY3D_DINO_FALLBACK_FILENAME,
    KANDINSKY3D_DINO_FALLBACK_HF_REPO,
    KANDINSKY3D_DINO_FALLBACK_HF_REVISION,
    KANDINSKY3D_DINO_HF_REPO,
    KANDINSKY3D_DINO_HF_REVISION,
    KANDINSKY3D_GEO_HF_REPO,
    KANDINSKY3D_GEO_HF_REVISION,
    KANDINSKY3D_RMBG_HF_REPO,
    KANDINSKY3D_RMBG_HF_REVISION,
    KANDINSKY3D_TEX_HF_REPO,
    KANDINSKY3D_TEX_HF_REVISION,
)

LABEL = "Kandinsky3D"
FAMILY = "kandinsky3d"
GEO_HEADROOM_MIB = 18.0 * 1024.0
TEX_HEADROOM_MIB = 24.0 * 1024.0
TEX_SEQUENTIAL_HEADROOM_MIB = 12.0 * 1024.0

GEO_MODEL_ID = KANDINSKY3D_GEO_HF_REPO
GEO_REVISION = KANDINSKY3D_GEO_HF_REVISION
TEX_MODEL_ID = KANDINSKY3D_TEX_HF_REPO
TEX_REVISION = KANDINSKY3D_TEX_HF_REVISION
DINO_MODEL_ID = KANDINSKY3D_DINO_HF_REPO
DINO_REVISION = KANDINSKY3D_DINO_HF_REVISION
DINO_FALLBACK_MODEL_ID = KANDINSKY3D_DINO_FALLBACK_HF_REPO
DINO_FALLBACK_REVISION = KANDINSKY3D_DINO_FALLBACK_HF_REVISION
DINO_FALLBACK_FILENAME = KANDINSKY3D_DINO_FALLBACK_FILENAME
RMBG_MODEL_ID = KANDINSKY3D_RMBG_HF_REPO
RMBG_REVISION = KANDINSKY3D_RMBG_HF_REVISION

GEO_REQUIRED_SUBDIRS = ("coarse_transformer", "coarse_vae", "transformer", "vae")
TEX_REQUIRED_SUBDIRS = ("transformer", "vae")

__all__ = [
    "DINO_FALLBACK_FILENAME",
    "DINO_FALLBACK_MODEL_ID",
    "DINO_FALLBACK_REVISION",
    "DINO_MODEL_ID",
    "DINO_REVISION",
    "FAMILY",
    "GEO_HEADROOM_MIB",
    "GEO_MODEL_ID",
    "GEO_REVISION",
    "LABEL",
    "RMBG_MODEL_ID",
    "RMBG_REVISION",
    "RequestFailed",
    "TEX_HEADROOM_MIB",
    "TEX_MODEL_ID",
    "TEX_REVISION",
    "convert_dinov3_pth_to_hf_dir",
    "convert_dinov3_pth_to_hf_state_dict",
    "dino_bundle_dir",
    "dino_weights_ready",
    "download_dino",
    "download_geo",
    "download_rmbg",
    "download_tex",
    "ensure_dino_weights",
    "ensure_geo_weights",
    "ensure_rmbg_weights",
    "ensure_tex_weights",
    "extract_foreground_mask_via_sam31",
    "extract_uniform_background_mask",
    "generate_mesh",
    "geo_bundle_dir",
    "geo_weights_ready",
    "image_to_3d",
    "loaded_models",
    "models_dir",
    "release_for_job",
    "render_turnaround",
    "rmbg_bundle_dir",
    "rmbg_weights_ready",
    "stop",
    "tex_bundle_dir",
    "tex_weights_ready",
    "texture_mesh",
]

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def _kandinsky3d_root(models_root: Path | str) -> Path:
    return Path(models_root) / "kandinsky3d"


def geo_bundle_dir(models_root: Path | str) -> Path:
    return _kandinsky3d_root(models_root) / "Kandinsky3D-geo"


def tex_bundle_dir(models_root: Path | str) -> Path:
    return _kandinsky3d_root(models_root) / "Kandinsky3D-tex"


def dino_bundle_dir(models_root: Path | str) -> Path:
    return _kandinsky3d_root(models_root) / "dinov3-vith16plus-pretrain-lvd1689m"


def rmbg_bundle_dir(models_root: Path | str) -> Path:
    return _kandinsky3d_root(models_root) / "RMBG-2.0"


def _subdir_has_safetensors(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    idx = folder / "diffusion_pytorch_model.safetensors.index.json"
    if idx.is_file():
        try:
            wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
            shards = set(wm.values())
            return bool(shards) and all((folder / s).is_file() for s in shards)
        except (OSError, ValueError, TypeError):
            return False
    return any(folder.glob("*.safetensors"))


def geo_weights_ready(models_root: Path | str) -> bool:
    root = geo_bundle_dir(models_root)
    if not (root / "model_index.json").is_file():
        return False
    return all(
        (root / sub / "config.json").is_file() and _subdir_has_safetensors(root / sub)
        for sub in GEO_REQUIRED_SUBDIRS
    )


def tex_weights_ready(models_root: Path | str) -> bool:
    root = tex_bundle_dir(models_root)
    if not (root / "model_index.json").is_file():
        return False
    return all(
        (root / sub / "config.json").is_file() and _subdir_has_safetensors(root / sub)
        for sub in TEX_REQUIRED_SUBDIRS
    )


def dino_weights_ready(models_root: Path | str) -> bool:
    root = dino_bundle_dir(models_root)
    return (
        root.is_dir()
        and (root / "config.json").is_file()
        and (root / "preprocessor_config.json").is_file()
        and any(root.glob("*.safetensors"))
    )


def rmbg_weights_ready(models_root: Path | str) -> bool:
    root = rmbg_bundle_dir(models_root)
    return root.is_dir() and (root / "config.json").is_file() and any(root.glob("*.safetensors"))


def _with_online_hf_env(hf_token: str | None, fn: Callable[[], None]) -> None:
    token = hf_token
    if not token:
        from h3_models import resolve_hf_token

        token = resolve_hf_token()
    prev_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        if token:
            os.environ["HF_TOKEN"] = token
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        fn()
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def download_geo(models_root: str | Path, *, token: str | None = None) -> None:
    """Download the pinned `ai-forever/Kandinsky3D-geo` geometry snapshot."""
    from huggingface_hub import snapshot_download

    root = Path(models_root)
    target = geo_bundle_dir(root)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        GEO_MODEL_ID,
        revision=GEO_REVISION,
        ignore_patterns=["assets/*", "README.md", "image_encoder/**", "feature_extractor/**"],
        local_dir=str(target),
        token=token,
    )
    if not geo_weights_ready(root):
        raise RuntimeError("Kandinsky3D Geometry download finished without required model files.")


def download_tex(models_root: str | Path, *, token: str | None = None) -> None:
    """Download the pinned `ai-forever/Kandinsky3D-tex` PBR texture snapshot."""
    from huggingface_hub import snapshot_download

    root = Path(models_root)
    target = tex_bundle_dir(root)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        TEX_MODEL_ID,
        revision=TEX_REVISION,
        ignore_patterns=["assets/*", "README.md"],
        local_dir=str(target),
        token=token,
    )
    if not tex_weights_ready(root):
        raise RuntimeError("Kandinsky3D Texture download finished without required model files.")


_DINOV3_VITH16PLUS_CONFIG: dict[str, Any] = {
    "architectures": ["DINOv3ViTModel"],
    "attention_dropout": 0.0,
    "drop_path_rate": 0.0,
    "dtype": "float32",
    "hidden_act": "silu",
    "hidden_size": 1280,
    "image_size": 224,
    "initializer_range": 0.02,
    "intermediate_size": 5120,
    "key_bias": False,
    "layer_norm_eps": 1e-5,
    "layerscale_value": 1.0,
    "mlp_bias": True,
    "model_type": "dinov3_vit",
    "num_attention_heads": 20,
    "num_channels": 3,
    "num_hidden_layers": 32,
    "num_register_tokens": 4,
    "patch_size": 16,
    "pos_embed_jitter": None,
    "pos_embed_rescale": 2.0,
    "pos_embed_shift": None,
    "proj_bias": True,
    "query_bias": True,
    "rope_theta": 100.0,
    "use_gated_mlp": True,
    "value_bias": True,
}

_DINOV3_PREPROCESSOR_CONFIG: dict[str, Any] = {
    "crop_size": None,
    "do_center_crop": False,
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_processor_type": "DINOv3ViTImageProcessorFast",
    "image_std": [0.229, 0.224, 0.225],
    "resample": 2,
    "rescale_factor": 0.00392156862745098,
    "size": {"height": 224, "width": 224},
}

_DINOV3_KEY_MAPPING: tuple[tuple[str, str], ...] = (
    (r"^cls_token$", r"embeddings.cls_token"),
    (r"^mask_token$", r"embeddings.mask_token"),
    (r"^storage_tokens$", r"embeddings.register_tokens"),
    (r"^patch_embed\.proj", r"embeddings.patch_embeddings"),
    (r"periods", r"inv_freq"),
    (r"^rope_embed", r"rope_embeddings"),
    (r"^blocks\.(\d+)\.attn\.proj", r"layer.\1.attention.o_proj"),
    (r"^blocks\.(\d+)\.attn\.", r"layer.\1.attention."),
    (r"^blocks\.(\d+)\.ls(\d+)\.gamma$", r"layer.\1.layer_scale\2.lambda1"),
    (r"^blocks\.(\d+)\.mlp\.fc1", r"layer.\1.mlp.up_proj"),
    (r"^blocks\.(\d+)\.mlp\.fc2", r"layer.\1.mlp.down_proj"),
    (r"^blocks\.(\d+)\.mlp", r"layer.\1.mlp"),
    (r"^blocks\.(\d+)\.norm", r"layer.\1.norm"),
    (r"\.w1\b", r".gate_proj"),
    (r"\.w2\b", r".up_proj"),
    (r"\.w3\b", r".down_proj"),
)


def _is_gated_hf_error(exc: BaseException) -> bool:
    """Return True when a Hugging Face download failure is caused by gated/unapproved repo access."""
    try:
        from huggingface_hub.errors import GatedRepoError

        if isinstance(exc, GatedRepoError):
            return True
    except Exception:
        pass
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status in (401, 403):
        return True
    text = str(exc or "").lower()
    return any(
        needle in text
        for needle in (
            "gated repo",
            "cannot access gated",
            "awaiting a review",
            "401 client error",
            "403 client error",
            "restricted and you must be authenticated",
            "access to model",
        )
    )


def convert_dinov3_pth_to_hf_state_dict(original_state_dict: dict[str, Any]) -> dict[str, Any]:
    """Convert an upstream Meta DINOv3 ViT `.pth` state dict to canonical HF `DINOv3ViTModel` keys.

    Produces `layer.<N>.*` keys matching `facebook/dinov3-vith16plus-pretrain-lvd1689m`, which load
    natively in Transformers 4.57.x and auto-map via `WeightRenaming` in Transformers 5.x.
    """
    import torch

    state = dict(original_state_dict)
    if "cls_token" not in state:
        for wrapper_key in ("model", "teacher", "state_dict"):
            nested = state.get(wrapper_key)
            if isinstance(nested, dict) and "cls_token" in nested:
                state = dict(nested)
                break

    for key in [k for k in list(state.keys()) if "qkv" in k]:
        tensor = state.pop(key)
        if "bias_mask" in key:
            continue
        q, k, v = torch.chunk(tensor, 3, dim=0)
        state[key.replace("qkv", "q_proj")] = q
        state[key.replace("qkv", "k_proj")] = k
        state[key.replace("qkv", "v_proj")] = v

    converted: dict[str, Any] = {}
    for key, weight in state.items():
        if "bias_mask" in key or "attn.k_proj.bias" in key or "local_cls_norm" in key:
            continue
        if key.startswith("projectors."):
            continue
        new_key = key
        for pattern, replacement in _DINOV3_KEY_MAPPING:
            new_key = re.sub(pattern, replacement, new_key)
        if "inv_freq" in new_key:
            continue
        tensor = weight.detach().cpu() if isinstance(weight, torch.Tensor) else torch.as_tensor(weight)
        if new_key == "embeddings.mask_token" and tensor.ndim == 2:
            tensor = tensor.unsqueeze(1)
        converted[new_key] = tensor.contiguous()
    return converted


def _find_converter_python() -> Path | None:
    """Locate an existing `h3-serve` Python with torch + safetensors if the current venv lacks them."""
    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    explicit_venv = os.getenv("H3_SERVE_VENV", "").strip()
    if explicit_venv:
        candidates.append(Path(explicit_venv))
    candidates.append(repo_root / ".venvs" / "h3-serve")
    for venv in candidates:
        for rel in ("Scripts/python.exe", "bin/python"):
            py = venv / rel
            if py.is_file():
                return py
    return None


def convert_dinov3_pth_to_hf_dir(pth_path: str | Path, target_dir: str | Path) -> Path:
    """Convert a Meta DINOv3 ViT-H+/16 `.pth` file into a local Hugging Face Transformers folder."""
    src = Path(pth_path).expanduser().resolve()
    dst = Path(target_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f"DINOv3 fallback checkpoint not found: {src}")

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as exc:
        helper_py = _find_converter_python()
        if helper_py is not None and helper_py.resolve() != Path(sys.executable).resolve():
            repo_root = str(Path(__file__).resolve().parents[1])
            code = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from h3_app.kandinsky3d import convert_dinov3_pth_to_hf_dir; "
                "convert_dinov3_pth_to_hf_dir(sys.argv[2], sys.argv[3])"
            )
            proc = subprocess.run(
                [str(helper_py), "-c", code, repo_root, str(src), str(dst)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed converting DINOv3 .pth via {helper_py}: {(proc.stderr or proc.stdout).strip()}"
                ) from exc
            return dst
        raise RuntimeError(
            "Converting the fallback DINOv3 .pth checkpoint requires `torch` and `safetensors`."
        ) from exc

    try:
        raw_state = torch.load(str(src), map_location="cpu", weights_only=True)
    except TypeError:
        raw_state = torch.load(str(src), map_location="cpu")
    if not isinstance(raw_state, dict):
        raise RuntimeError(f"Unexpected DINOv3 checkpoint payload type: {type(raw_state).__name__}")

    hf_state = convert_dinov3_pth_to_hf_state_dict(raw_state)
    required_keys = (
        "embeddings.cls_token",
        "embeddings.patch_embeddings.weight",
        "layer.0.attention.q_proj.weight",
        "layer.31.mlp.down_proj.weight",
        "norm.weight",
    )
    missing = [k for k in required_keys if k not in hf_state]
    if missing:
        raise RuntimeError(f"Converted DINOv3 state dict is missing expected keys: {missing}")

    tmp_weights = dst / "model.safetensors.tmp"
    final_weights = dst / "model.safetensors"
    try:
        save_file(hf_state, str(tmp_weights), metadata={"format": "pt"})
        tmp_weights.replace(final_weights)
    finally:
        tmp_weights.unlink(missing_ok=True)

    (dst / "config.json").write_text(
        json.dumps(_DINOV3_VITH16PLUS_CONFIG, indent=2) + "\n", encoding="utf-8"
    )
    (dst / "preprocessor_config.json").write_text(
        json.dumps(_DINOV3_PREPROCESSOR_CONFIG, indent=2) + "\n", encoding="utf-8"
    )
    return dst


def download_dino(
    models_root: str | Path,
    *,
    token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> None:
    """Download the pinned DINOv3 ViT-H+/16 encoder required by Kandinsky3D Geometry.

    Tries the official gated `facebook/dinov3-vith16plus-pretrain-lvd1689m` repository first.
    While access is still gated/unapproved, automatically falls back to downloading
    `dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth` from `jaychempan/dinov3` and converting
    it locally into a standard Hugging Face Transformers bundle (`model.safetensors` + configs).
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    root = Path(models_root)
    target = dino_bundle_dir(root)
    target.mkdir(parents=True, exist_ok=True)
    primary_error: Exception | None = None
    try:
        snapshot_download(
            DINO_MODEL_ID,
            revision=DINO_REVISION,
            ignore_patterns=["README.md"],
            local_dir=str(target),
            token=token,
        )
    except Exception as exc:
        if not _is_gated_hf_error(exc):
            raise
        primary_error = exc
        if report is not None:
            report(
                f"{DINO_MODEL_ID} is gated/unapproved; downloading fallback "
                f"{DINO_FALLBACK_MODEL_ID}/{DINO_FALLBACK_FILENAME}…"
            )
        with TemporaryDirectory(prefix="h3-dinov3-fallback-") as tmp_dir:
            try:
                pth_file = hf_hub_download(
                    DINO_FALLBACK_MODEL_ID,
                    filename=DINO_FALLBACK_FILENAME,
                    revision=DINO_FALLBACK_REVISION,
                    local_dir=tmp_dir,
                    token=token,
                )
            except Exception as fb_exc:
                if token and _is_gated_hf_error(fb_exc):
                    pth_file = hf_hub_download(
                        DINO_FALLBACK_MODEL_ID,
                        filename=DINO_FALLBACK_FILENAME,
                        revision=DINO_FALLBACK_REVISION,
                        local_dir=tmp_dir,
                        token=False,
                    )
                else:
                    raise
            if report is not None:
                report("Converting fallback DINOv3 ViT-H+/16 .pth checkpoint to Hugging Face format…")
            convert_dinov3_pth_to_hf_dir(pth_file, target)

    if not dino_weights_ready(root):
        hint = (
            f" Primary gated repo ({DINO_MODEL_ID}) failed ({primary_error}) and fallback "
            f"({DINO_FALLBACK_MODEL_ID}/{DINO_FALLBACK_FILENAME}) did not yield a complete HF bundle."
            if primary_error is not None
            else f" Accept access to {DINO_MODEL_ID} on Hugging Face and configure HF_TOKEN."
        )
        raise RuntimeError(f"DINOv3 ViT-H+ download finished without required files.{hint}")


def download_rmbg(models_root: str | Path, *, token: str | None = None) -> None:
    """Download the optional pinned BRIA RMBG-2.0 foreground matting checkpoint."""
    from huggingface_hub import snapshot_download

    root = Path(models_root)
    target = rmbg_bundle_dir(root)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        RMBG_MODEL_ID,
        revision=RMBG_REVISION,
        ignore_patterns=["README.md"],
        local_dir=str(target),
        token=token,
    )
    if not rmbg_weights_ready(root):
        raise RuntimeError(
            "RMBG-2.0 download finished without required files. Accept access to "
            f"{RMBG_MODEL_ID} on Hugging Face and configure HF_TOKEN."
        )


def ensure_geo_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> tuple[Path, Path]:
    """Ensure both Kandinsky3D-geo and its DINOv3 ViT-H+ encoder are present locally."""
    root = models_dir(runtime)
    geo_dir = geo_bundle_dir(root)
    dino_dir = dino_bundle_dir(root)
    downloaded = False
    if not geo_weights_ready(root):
        if report is not None:
            report("Downloading Kandinsky3D Geometry weights…")
        _with_online_hf_env(hf_token, lambda: download_geo(root, token=hf_token))
        downloaded = True
    if not dino_weights_ready(root):
        if report is not None:
            report("Downloading DINOv3 ViT-H+ image encoder for Kandinsky3D…")
        _with_online_hf_env(hf_token, lambda: download_dino(root, token=hf_token, report=report))
        downloaded = True
    if downloaded:
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
    return geo_dir, dino_dir


def ensure_tex_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    """Ensure Kandinsky3D-tex weights are present locally."""
    root = models_dir(runtime)
    tex_dir = tex_bundle_dir(root)
    if not tex_weights_ready(root):
        if report is not None:
            report("Downloading Kandinsky3D PBR Texture weights…")
        _with_online_hf_env(hf_token, lambda: download_tex(root, token=hf_token))
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
    return tex_dir


def ensure_dino_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    root = models_dir(runtime)
    dino_dir = dino_bundle_dir(root)
    if not dino_weights_ready(root):
        if report is not None:
            report("Downloading DINOv3 ViT-H+ image encoder…")
        _with_online_hf_env(hf_token, lambda: download_dino(root, token=hf_token, report=report))
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
    return dino_dir


def ensure_rmbg_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    root = models_dir(runtime)
    rmbg_dir = rmbg_bundle_dir(root)
    if not rmbg_weights_ready(root):
        if report is not None:
            report("Downloading BRIA RMBG-2.0 background remover…")
        _with_online_hf_env(hf_token, lambda: download_rmbg(root, token=hf_token))
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
    return rmbg_dir


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def stop() -> bool:
    """Sleep any loaded Kandinsky3D runners in `h3-serve` so their VRAM is reclaimed."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        active = list(_LOADED_MODELS)
        rt = _LAST_RUNTIME
        _LOADED_MODELS.clear()
    if not active or rt is None:
        return False
    mgr = shared_h3_serve(rt)
    slept = False
    for mid in active:
        slept = mgr.sleep_model(mid) or slept
    return slept


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by sleeping Kandinsky3D runners."""
    if family not in {FAMILY, "kandinsky3d_geo", "kandinsky3d_tex"}:
        stop()


def _save_bytes_atomic(output_path: Path, data: bytes) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    tmp.write_bytes(data)
    tmp.replace(output_path)


def _image_has_alpha(image_path: Path) -> bool:
    from PIL import Image
    import numpy as np

    with Image.open(image_path) as im:
        if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
            return False
        alpha = np.asarray(im.convert("RGBA").getchannel("A"), dtype=np.uint8)
        return bool(alpha.size > 0 and alpha.min() < 250 and alpha.max() > 5)


def extract_uniform_background_mask(image_path: Path | str) -> bytes | None:
    """Extract a border-connected foreground matte for clean solid/studio background images.

    Returns PNG mask bytes (``L`` mode, 255 = foreground, 0 = background) when the image border
    is sufficiently uniform, or ``None`` for complex/textured scenes where semantic matting is
    required instead.
    """
    from collections import deque
    from io import BytesIO
    import numpy as np
    from PIL import Image

    src = Path(image_path).resolve()
    with Image.open(src) as im:
        rgb_img = im.convert("RGB")
        orig_w, orig_h = rgb_img.size
        if orig_w < 8 or orig_h < 8:
            return None
        # Compute connected border flood-fill at <= 512px for guaranteed fast CPU execution
        max_dim = max(orig_w, orig_h)
        if max_dim > 512:
            scale = 512.0 / float(max_dim)
            work_img = rgb_img.resize((max(8, int(round(orig_w * scale))), max(8, int(round(orig_h * scale)))), Image.BILINEAR)
        else:
            work_img = rgb_img
        arr = np.asarray(work_img, dtype=np.float32)

    h, w, _ = arr.shape
    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    bg_rgb = np.median(border, axis=0)
    border_dist = np.linalg.norm(border - bg_rgb[None, :], axis=-1)
    if float((border_dist <= 32.0).mean()) < 0.78:
        return None

    dist = np.linalg.norm(arr - bg_rgb[None, None, :], axis=-1)
    bg_cand = dist <= 34.0

    # Keep only background pixels 4-connected to the image perimeter so interior object regions stay solid.
    bg_conn = np.zeros((h, w), dtype=bool)
    try:
        from scipy import ndimage

        labeled, _ = ndimage.label(bg_cand)
        border_labels = np.unique(
            np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]])
        )
        border_labels = border_labels[border_labels > 0]
        if border_labels.size:
            bg_conn = np.isin(labeled, border_labels)
    except Exception:
        q: deque[tuple[int, int]] = deque()
        for x in range(w):
            if bg_cand[0, x] and not bg_conn[0, x]:
                bg_conn[0, x] = True
                q.append((0, x))
            if bg_cand[h - 1, x] and not bg_conn[h - 1, x]:
                bg_conn[h - 1, x] = True
                q.append((h - 1, x))
        for y in range(h):
            if bg_cand[y, 0] and not bg_conn[y, 0]:
                bg_conn[y, 0] = True
                q.append((y, 0))
            if bg_cand[y, w - 1] and not bg_conn[y, w - 1]:
                bg_conn[y, w - 1] = True
                q.append((y, w - 1))
        while q:
            cy, cx = q.popleft()
            if cy > 0 and bg_cand[cy - 1, cx] and not bg_conn[cy - 1, cx]:
                bg_conn[cy - 1, cx] = True
                q.append((cy - 1, cx))
            if cy + 1 < h and bg_cand[cy + 1, cx] and not bg_conn[cy + 1, cx]:
                bg_conn[cy + 1, cx] = True
                q.append((cy + 1, cx))
            if cx > 0 and bg_cand[cy, cx - 1] and not bg_conn[cy, cx - 1]:
                bg_conn[cy, cx - 1] = True
                q.append((cy, cx - 1))
            if cx + 1 < w and bg_cand[cy, cx + 1] and not bg_conn[cy, cx + 1]:
                bg_conn[cy, cx + 1] = True
                q.append((cy, cx + 1))

    fg = ~bg_conn
    fg_ratio = float(fg.mean())
    if fg_ratio < 0.02 or fg_ratio > 0.96:
        return None

    # Soften 1-pixel fringe adjacent to the connected background for clean anti-aliased edges.
    padded_bg = np.pad(bg_conn, 1, mode="constant", constant_values=True)
    adj_bg = (
        padded_bg[:-2, 1:-1]
        | padded_bg[2:, 1:-1]
        | padded_bg[1:-1, :-2]
        | padded_bg[1:-1, 2:]
    )
    alpha = np.where(fg, 255.0, 0.0)
    fringe = fg & adj_bg & (dist < 48.0)
    alpha[fringe] = np.clip((dist[fringe] - 24.0) / 24.0, 0.0, 1.0) * 255.0

    mask_img = Image.fromarray(alpha.astype(np.uint8), mode="L")
    if mask_img.size != (orig_w, orig_h):
        mask_img = mask_img.resize((orig_w, orig_h), Image.BILINEAR)
    buf = BytesIO()
    mask_img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_sam31_mask_bytes(data: dict[str, Any]) -> bytes | None:
    """Decode the combined foreground PNG mask returned by `POST /v1/vision/segment`."""
    results = data.get("results") or []
    for res in results:
        if not isinstance(res, dict):
            continue
        # Canonical SAM31Runner.segment_http() field: list of PNG base64 masks
        png_list = res.get("masks_png_base64")
        if isinstance(png_list, list):
            for raw in png_list:
                if raw:
                    return base64.b64decode(raw)
        for key in ("combined_mask_base64", "mask_base64"):
            raw = res.get(key)
            if raw:
                return base64.b64decode(raw)
        for m in res.get("masks") or []:
            if isinstance(m, dict):
                raw = m.get("png_base64") or m.get("mask_base64")
                if raw:
                    return base64.b64decode(raw)
    return None


def extract_foreground_mask_via_sam31(
    *,
    image_path: Path | str,
    runtime,
    free_gpu=None,
    prompt: str = "main foreground object",
    threshold: float = 0.35,
    report: Callable[[str], None] | None = None,
) -> bytes | None:
    """Use co-hosted SAM 3.1 on `h3-serve` to extract a PNG foreground mask (zero gated RMBG needed).

    Returns PNG bytes of the union foreground alpha mask, or ``None`` if SAM 3.1 weights are not
    locally installed and no remote `h3-serve` URL is configured (or no foreground is detected).
    """
    from h3_app.serve.client import shared_h3_serve
    from h3_models import MODEL_SPECS

    src = Path(image_path).resolve()
    mgr = shared_h3_serve(runtime)
    sam_loaded_here = False
    if not mgr.settings.endpoint_url:
        sam_spec = MODEL_SPECS.get("soundstage_sam31")
        if sam_spec is None:
            return None
        folder = getattr(sam_spec, "folder", None) or getattr(sam_spec, "subfolder", "")
        sam_path = (models_dir(runtime) / folder / sam_spec.local_name).resolve()
        if not sam_path.is_file():
            return None
        if report is not None:
            report("Extracting foreground silhouette with SAM 3.1…")
        sam_opts: dict[str, Any] = {}
        comfy_dir = getattr(runtime, "comfy_dir", None)
        bpe_found: Path | None = None
        if comfy_dir:
            for fname in ("merges.txt", "bpe_simple_vocab_16e6.txt.gz"):
                bpe_cand = Path(comfy_dir) / "comfy" / "sd1_tokenizer" / fname
                if bpe_cand.is_file():
                    bpe_found = bpe_cand
                    break
        if bpe_found is None:
            for fname in ("merges.txt", "bpe_simple_vocab_16e6.txt.gz"):
                local_cand = sam_path.parent / fname
                if local_cand.is_file():
                    bpe_found = local_cand
                    break
        if bpe_found is None:
            # Ensure merges.txt is cached beside the checkpoint while online (h3-serve runs HF_HUB_OFFLINE=1).
            try:
                from huggingface_hub import hf_hub_download

                def _fetch_merges() -> None:
                    hf_hub_download(
                        repo_id="openai/clip-vit-large-patch14",
                        filename="merges.txt",
                        local_dir=str(sam_path.parent),
                    )

                _with_online_hf_env(None, _fetch_merges)
                if (sam_path.parent / "merges.txt").is_file():
                    bpe_found = sam_path.parent / "merges.txt"
            except Exception:
                pass
        if bpe_found is not None:
            sam_opts["bpe_path"] = str(bpe_found)
        mgr.ensure_model_ready(
            model_id="Comfy-Org/sam3.1",
            kind="sam31",
            model_path=sam_path,
            estimated_footprint_mib=1.8 * 1024.0,
            free_gpu=free_gpu,
            progress=report or (lambda _m: None),
            options=sam_opts or None,
            require_triton=False,
        )
        sam_loaded_here = True

    img_b64 = base64.b64encode(src.read_bytes()).decode("ascii")
    prompts_to_try: list[str] = []
    for cand in (prompt, "object", "subject", "person, animal, vehicle, item"):
        cleaned = str(cand or "").strip()
        if cleaned and cleaned not in prompts_to_try:
            prompts_to_try.append(cleaned)

    timeout = min(180.0, float(getattr(runtime, "generation_timeout", 600.0)))
    try:
        for idx, query_text in enumerate(prompts_to_try):
            thresh = float(threshold) if idx == 0 else max(0.25, float(threshold) - 0.08)
            resp = mgr.post_json(
                "/v1/vision/segment",
                {
                    "model": "Comfy-Org/sam3.1",
                    "image": img_b64,
                    "text": query_text,
                    "threshold": thresh,
                    "refine_iterations": 2,
                    "individual_masks": False,
                },
                timeout=timeout,
            )
            if int(resp.status_code) >= 400:
                return None
            mask_png = _extract_sam31_mask_bytes(resp.json())
            if mask_png is not None:
                return mask_png
        return None
    finally:
        if sam_loaded_here:
            try:
                mgr.sleep_model("Comfy-Org/sam3.1")
            except Exception:
                pass


def _resolve_foreground_cutout(
    *,
    src_path: Path,
    mask_path: Path | str | None,
    mask_bytes: bytes | None,
    remove_background: bool,
    background_mode: str,
    sam31_prompt: str,
    runtime,
    free_gpu=None,
    report: Callable[[str], None] | None = None,
) -> tuple[bytes | None, bool]:
    """Resolve foreground mask bytes and whether to invoke RMBG for opaque RGB inputs."""
    resolved_mask_bytes = mask_bytes
    if resolved_mask_bytes is None and mask_path is not None:
        mp = Path(mask_path).resolve()
        if not mp.is_file():
            raise H3Error(f"Mask image not found: {mp}")
        resolved_mask_bytes = mp.read_bytes()

    if resolved_mask_bytes is not None or _image_has_alpha(src_path):
        return resolved_mask_bytes, False

    eff_bg_mode = str(background_mode or "auto").strip().lower()
    if eff_bg_mode == "alpha":
        raise H3Error(
            "This image has no transparent alpha channel. Switch Background mode to Auto (SAM 3.1) "
            "or use a transparent PNG / Ming-Image foreground layer."
        )
    if eff_bg_mode == "rmbg":
        return None, True

    if eff_bg_mode in {"auto", "sam31"}:
        sam_mask = extract_foreground_mask_via_sam31(
            image_path=src_path,
            runtime=runtime,
            free_gpu=free_gpu,
            prompt=sam31_prompt,
            report=report,
        )
        if sam_mask is not None:
            return sam_mask, False
        if eff_bg_mode == "sam31":
            raise H3Error(
                "SAM 3.1 could not extract a foreground mask (ensure SAM 3.1 is installed or switch "
                "Background mode to Auto)."
            )

        # Clean solid/studio background fallback (ideal for Text-to-3D concept images & product stills)
        studio_mask = extract_uniform_background_mask(src_path)
        if studio_mask is not None:
            if report is not None:
                report("Isolated foreground silhouette from clean studio background…")
            return studio_mask, False

        # Fall back to RMBG if explicitly requested or already installed locally
        if remove_background or rmbg_weights_ready(models_dir(runtime)):
            return None, True

        raise H3Error(
            "Could not isolate the foreground object automatically (SAM 3.1 is unavailable or found no "
            "object, and the image does not have a transparent or uniform studio background). Install "
            "SAM 3.1, provide a transparent/clean-background image, or switch Background mode to BRIA RMBG-2.0."
        )

    return None, bool(remove_background)


def _consume_sse_or_json(
    mgr,
    endpoint: str,
    req_body: dict[str, Any],
    *,
    timeout: float,
    label: str,
    report: Callable[[str], None] | None,
) -> dict[str, Any]:
    if report is not None:
        with mgr.post_json_stream(endpoint, {**req_body, "stream": True}, timeout=timeout) as resp:
            if int(resp.status_code) >= 400:
                raise H3Error(f"h3-serve {label} failed (HTTP {resp.status_code}): {resp.text[:400]}")
            done_ev: dict[str, Any] | None = None
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                ev = json.loads(data_str)
                ev_type = ev.get("type")
                if ev_type == "progress":
                    stage = str(ev.get("stage") or "working")
                    step = ev.get("step")
                    total = ev.get("total_steps")
                    pct = int(round(float(ev.get("progress") or 0.0) * 100.0))
                    if step is not None and total:
                        report(f"{label} · {stage} {step}/{total} ({pct}%)")
                    else:
                        report(f"{label} · {stage} ({pct}%)")
                elif ev_type == "error":
                    raise H3Error(f"{label} failed: {ev.get('message') or ev.get('error') or ev}")
                elif ev_type == "done":
                    done_ev = ev
            if not done_ev:
                raise H3Error(f"{label} stream ended without a completion payload.")
            return done_ev

    resp = mgr.post_json(endpoint, {**req_body, "stream": False}, timeout=timeout)
    if int(resp.status_code) >= 400:
        raise H3Error(f"h3-serve {label} failed (HTTP {resp.status_code}): {resp.text[:400]}")
    return resp.json()


def generate_mesh(
    *,
    input_path: Path | str,
    output_path: Path | str,
    mask_path: Path | str | None = None,
    mask_bytes: bytes | None = None,
    remove_background: bool = False,
    background_mode: str = "auto",
    sam31_prompt: str = "main foreground object",
    seed: int = 42,
    coarse_steps: int | None = None,
    detail_steps: int | None = None,
    max_faces: int | None = None,
    placement: str = "staged",
    render_preview: bool = False,
    runtime,
    free_gpu=None,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate a watertight 3D triangle mesh (`.glb`) from a single image via unified `h3-serve`."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("kandinsky3d"):
        raise H3Error(CPU_ONLY_MESSAGE)

    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")
    out_file = Path(output_path)

    resolved_mask_bytes, use_rmbg = _resolve_foreground_cutout(
        src_path=src_path,
        mask_path=mask_path,
        mask_bytes=mask_bytes,
        remove_background=remove_background,
        background_mode=background_mode,
        sam31_prompt=sam31_prompt,
        runtime=runtime,
        free_gpu=free_gpu,
        report=report,
    )

    mgr = shared_h3_serve(runtime)
    opts: dict[str, Any] = {"placement": placement}
    if not mgr.settings.endpoint_url:
        geo_dir, dino_dir = ensure_geo_weights(runtime, hf_token=hf_token, report=report)
        opts["dino_path"] = str(dino_dir)
        if use_rmbg:
            rmbg_dir = ensure_rmbg_weights(runtime, hf_token=hf_token, report=report)
            opts["rmbg_path"] = str(rmbg_dir)
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        geo_dir = Path(GEO_MODEL_ID)

    est_mib = (32.0 if placement == "resident" else 18.0) * 1024.0
    mgr.ensure_model_ready(
        model_id=GEO_MODEL_ID,
        kind="kandinsky3d_geo",
        model_path=geo_dir,
        estimated_footprint_mib=est_mib,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        options=opts,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(GEO_MODEL_ID)

    req_body: dict[str, Any] = {
        "model": GEO_MODEL_ID,
        "image": base64.b64encode(src_path.read_bytes()).decode("ascii"),
        "seed": int(seed),
        "remove_background": bool(use_rmbg),
        "render_preview": bool(render_preview),
    }
    if resolved_mask_bytes is not None:
        req_body["mask"] = base64.b64encode(resolved_mask_bytes).decode("ascii")
    if coarse_steps is not None:
        req_body["coarse_steps"] = int(coarse_steps)
    if detail_steps is not None:
        req_body["detail_steps"] = int(detail_steps)
    if max_faces is not None:
        req_body["max_faces"] = int(max_faces)

    try:
        done = _consume_sse_or_json(
            mgr,
            "/v1/vision/mesh3d",
            req_body,
            timeout=max(600.0, float(getattr(runtime, "generation_timeout", 600.0))),
            label="Kandinsky3D Geometry",
            report=report,
        )
        glb_b64 = done.get("glb_base64")
        if not glb_b64:
            raise H3Error("Kandinsky3D Geometry returned no GLB payload.")
        glb_bytes = base64.b64decode(glb_b64)
        _save_bytes_atomic(out_file, glb_bytes)
        persist_caches()
        return {
            "output": str(out_file),
            "bytes": len(glb_bytes),
            "vertices": int(done.get("vertices") or 0),
            "faces": int(done.get("faces") or 0),
            "watertight": bool(done.get("watertight", False)),
            "bounds": done.get("bounds"),
            "elapsed_s": float(done.get("elapsed_s") or 0.0),
            **({"preview_png_base64": done["preview_png_base64"]} if done.get("preview_png_base64") else {}),
        }
    finally:
        if force_offload:
            mgr.sleep_model(GEO_MODEL_ID)


def texture_mesh(
    *,
    input_path: Path | str,
    mesh_path: Path | str,
    output_path: Path | str,
    mask_path: Path | str | None = None,
    mask_bytes: bytes | None = None,
    remove_background: bool = False,
    seed: int = 42,
    num_inference_steps: int | None = None,
    guidance_scale: float | None = None,
    material_guidance_scale: float | None = None,
    offload: str = "model",
    renderer: str = "auto",
    blender_path: Path | str | None = None,
    return_textures: bool = False,
    render_preview: bool = False,
    runtime,
    free_gpu=None,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate and bake PBR albedo + metallic-roughness textures onto an existing 3D mesh via `h3-serve`."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("kandinsky3d"):
        raise H3Error(CPU_ONLY_MESSAGE)

    src_img = Path(input_path).resolve()
    src_mesh = Path(mesh_path).resolve()
    if not src_img.is_file():
        raise H3Error(f"Reference image not found: {src_img}")
    if not src_mesh.is_file():
        raise H3Error(f"Input mesh not found: {src_mesh}")
    out_file = Path(output_path)

    resolved_mask_bytes = mask_bytes
    if resolved_mask_bytes is None and mask_path is not None:
        mp = Path(mask_path).resolve()
        if not mp.is_file():
            raise H3Error(f"Mask image not found: {mp}")
        resolved_mask_bytes = mp.read_bytes()

    mgr = shared_h3_serve(runtime)
    opts: dict[str, Any] = {
        "offload": offload,
        "renderer": renderer,
    }
    if blender_path:
        opts["blender_path"] = str(Path(blender_path).expanduser().resolve())
    if not mgr.settings.endpoint_url:
        tex_dir = ensure_tex_weights(runtime, hf_token=hf_token, report=report)
        if remove_background and resolved_mask_bytes is None and not _image_has_alpha(src_img):
            rmbg_dir = ensure_rmbg_weights(runtime, hf_token=hf_token, report=report)
            opts["rmbg_path"] = str(rmbg_dir)
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        tex_dir = Path(TEX_MODEL_ID)

    est_mib = TEX_SEQUENTIAL_HEADROOM_MIB if offload == "sequential" else TEX_HEADROOM_MIB
    mgr.ensure_model_ready(
        model_id=TEX_MODEL_ID,
        kind="kandinsky3d_tex",
        model_path=tex_dir,
        estimated_footprint_mib=est_mib,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        options=opts,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(TEX_MODEL_ID)

    req_body: dict[str, Any] = {
        "model": TEX_MODEL_ID,
        "image": base64.b64encode(src_img.read_bytes()).decode("ascii"),
        "mesh": base64.b64encode(src_mesh.read_bytes()).decode("ascii"),
        "mesh_format": src_mesh.suffix.lstrip(".").lower() or "glb",
        "seed": int(seed),
        "remove_background": bool(remove_background),
        "renderer": renderer,
        "return_textures": bool(return_textures),
        "render_preview": bool(render_preview),
    }
    if resolved_mask_bytes is not None:
        req_body["mask"] = base64.b64encode(resolved_mask_bytes).decode("ascii")
    if num_inference_steps is not None:
        req_body["num_inference_steps"] = int(num_inference_steps)
    if guidance_scale is not None:
        req_body["guidance_scale"] = float(guidance_scale)
    if material_guidance_scale is not None:
        req_body["material_guidance_scale"] = float(material_guidance_scale)

    try:
        done = _consume_sse_or_json(
            mgr,
            "/v1/vision/texture3d",
            req_body,
            timeout=max(600.0, float(getattr(runtime, "generation_timeout", 600.0))),
            label="Kandinsky3D PBR Texture",
            report=report,
        )
        glb_b64 = done.get("glb_base64")
        if not glb_b64:
            raise H3Error("Kandinsky3D Texture returned no GLB payload.")
        glb_bytes = base64.b64decode(glb_b64)
        _save_bytes_atomic(out_file, glb_bytes)
        persist_caches()
        result: dict[str, Any] = {
            "output": str(out_file),
            "bytes": len(glb_bytes),
            "renderer": str(done.get("renderer") or renderer),
            "vertices": int(done.get("vertices") or 0),
            "faces": int(done.get("faces") or 0),
            "watertight": bool(done.get("watertight", False)),
            "bounds": done.get("bounds"),
            "elapsed_s": float(done.get("elapsed_s") or 0.0),
        }
        for extra_key in ("albedo_png_base64", "metallic_roughness_png_base64", "preview_png_base64"):
            if done.get(extra_key):
                result[extra_key] = done[extra_key]
        return result
    finally:
        if force_offload:
            mgr.sleep_model(TEX_MODEL_ID)


def image_to_3d(
    *,
    input_path: Path | str,
    output_path: Path | str,
    with_texture: bool = True,
    max_faces: int | None = 100_000,
    mask_path: Path | str | None = None,
    remove_background: bool = True,
    background_mode: str = "auto",
    seed: int = 42,
    renderer: str = "auto",
    offload: str = "model",
    render_preview: bool = True,
    runtime,
    free_gpu=None,
    force_offload: bool = False,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """End-to-end Image -> 3D Mesh -> (optional) PBR Textured GLB orchestrated via unified `h3-serve`.

    When ``with_texture=True``, automatically sleeps `kandinsky3d_geo` before waking `kandinsky3d_tex`
    so both pipelines share one GPU safely without OOM.
    """
    from h3_app.serve.client import shared_h3_serve

    out_file = Path(output_path)
    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")

    resolved_mask_bytes, use_rmbg = _resolve_foreground_cutout(
        src_path=src_path,
        mask_path=mask_path,
        mask_bytes=None,
        remove_background=remove_background,
        background_mode=background_mode,
        sam31_prompt="main foreground object",
        runtime=runtime,
        free_gpu=free_gpu,
        report=report,
    )

    geo_target = out_file.with_name(f"{out_file.stem}_geometry.glb") if with_texture else out_file
    geo_res = generate_mesh(
        input_path=src_path,
        output_path=geo_target,
        mask_bytes=resolved_mask_bytes,
        remove_background=use_rmbg,
        background_mode="rmbg" if use_rmbg else ("alpha" if resolved_mask_bytes is None else "auto"),
        seed=seed,
        max_faces=max_faces,
        render_preview=render_preview and not with_texture,
        runtime=runtime,
        free_gpu=free_gpu,
        force_offload=with_texture or force_offload,
        hf_token=hf_token,
        report=report,
    )
    if not with_texture:
        return {**geo_res, "textured": False}

    # Explicitly sleep geometry before waking texture so peak VRAM stays bounded on 24-48 GB cards.
    shared_h3_serve(runtime).sleep_model(GEO_MODEL_ID)
    tex_res = texture_mesh(
        input_path=src_path,
        mesh_path=geo_target,
        output_path=out_file,
        mask_bytes=resolved_mask_bytes,
        remove_background=use_rmbg,
        seed=seed,
        offload=offload,
        renderer=renderer,
        render_preview=render_preview,
        runtime=runtime,
        free_gpu=free_gpu,
        force_offload=force_offload,
        hf_token=hf_token,
        report=report,
    )
    return {
        **tex_res,
        "textured": True,
        "geometry_output": str(geo_target),
        "geometry_elapsed_s": geo_res.get("elapsed_s", 0.0),
    }


def render_turnaround(
    *,
    mesh_path: Path | str,
    angles: Sequence[dict[str, Any]] | None = None,
    resolution: int = 512,
    include_contact_sheet: bool = True,
    runtime,
) -> dict[str, Any]:
    """Render deterministic multi-angle PNG views and a contact sheet from a `.glb` mesh via `h3-serve`."""
    from h3_app.serve.client import shared_h3_serve

    src_mesh = Path(mesh_path).resolve()
    if not src_mesh.is_file():
        raise H3Error(f"Mesh file not found: {src_mesh}")

    mgr = shared_h3_serve(runtime)
    if mgr.running() or mgr.healthy(timeout=1.0):
        body: dict[str, Any] = {
            "mesh": base64.b64encode(src_mesh.read_bytes()).decode("ascii"),
            "mesh_format": src_mesh.suffix.lstrip(".").lower() or "glb",
            "resolution": int(resolution),
            "include_contact_sheet": bool(include_contact_sheet),
        }
        if angles:
            body["angles"] = list(angles)
        resp = mgr.post_json("/v1/vision/mesh3d/render", body, timeout=120.0)
        if int(resp.status_code) < 400:
            return resp.json()

    # Pure-CPU fallback (works on CPU Workshop too without starting h3-serve)
    from h3_app.serve.models.kandinsky3d import render_mesh_http

    parsed_angles = (
        [
            (str(a.get("label") or f"view_{i}"), float(a.get("azimuth_deg", 0.0)), float(a.get("elevation_deg", 12.0)))
            for i, a in enumerate(angles)
        ]
        if angles
        else None
    )
    return render_mesh_http(
        mesh_source=src_mesh,
        mesh_file_type=src_mesh.suffix.lstrip(".").lower() or "glb",
        angles=parsed_angles,
        resolution=int(resolution),
        include_contact_sheet=bool(include_contact_sheet),
    )
