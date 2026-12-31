"""Kandinsky3D weight layout, Hugging Face downloads, and DINOv3 `.pth`-to-HF conversion."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Callable, Sequence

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
            shards = set((json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}).values())
            return bool(shards) and all((folder / s).is_file() for s in shards)
        except (OSError, ValueError, TypeError):
            return False
    return any(folder.glob("*.safetensors"))


def _bundle_weights_ready(root: Path, subdirs: Sequence[str]) -> bool:
    return (root / "model_index.json").is_file() and all(
        (root / sub / "config.json").is_file() and _subdir_has_safetensors(root / sub)
        for sub in subdirs
    )


def geo_weights_ready(models_root: Path | str) -> bool:
    return _bundle_weights_ready(geo_bundle_dir(models_root), GEO_REQUIRED_SUBDIRS)


def tex_weights_ready(models_root: Path | str) -> bool:
    return _bundle_weights_ready(tex_bundle_dir(models_root), TEX_REQUIRED_SUBDIRS)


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


def with_online_hf_env(hf_token: str | None, fn: Callable[[], None]) -> None:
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


def _download_snapshot(
    repo_id: str,
    revision: str,
    target: Path,
    *,
    ignore_patterns: list[str],
    ready_check: Callable[[], bool],
    error_message: str,
    token: str | None = None,
) -> None:
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id,
        revision=revision,
        ignore_patterns=ignore_patterns,
        local_dir=str(target),
        token=token,
    )
    if not ready_check():
        raise RuntimeError(error_message)


def download_geo(models_root: str | Path, *, token: str | None = None) -> None:
    """Download the pinned `ai-forever/Kandinsky3D-geo` geometry snapshot."""
    root = Path(models_root)
    _download_snapshot(
        GEO_MODEL_ID,
        GEO_REVISION,
        geo_bundle_dir(root),
        ignore_patterns=["assets/*", "README.md", "image_encoder/**", "feature_extractor/**"],
        ready_check=lambda: geo_weights_ready(root),
        error_message="Kandinsky3D Geometry download finished without required model files.",
        token=token,
    )


def download_tex(models_root: str | Path, *, token: str | None = None) -> None:
    """Download the pinned `ai-forever/Kandinsky3D-tex` PBR texture snapshot."""
    root = Path(models_root)
    _download_snapshot(
        TEX_MODEL_ID,
        TEX_REVISION,
        tex_bundle_dir(root),
        ignore_patterns=["assets/*", "README.md"],
        ready_check=lambda: tex_weights_ready(root),
        error_message="Kandinsky3D Texture download finished without required model files.",
        token=token,
    )


def download_rmbg(models_root: str | Path, *, token: str | None = None) -> None:
    """Download the optional pinned BRIA RMBG-2.0 foreground matting checkpoint."""
    root = Path(models_root)
    _download_snapshot(
        RMBG_MODEL_ID,
        RMBG_REVISION,
        rmbg_bundle_dir(root),
        ignore_patterns=["README.md"],
        ready_check=lambda: rmbg_weights_ready(root),
        error_message=(
            "RMBG-2.0 download finished without required files. Accept access to "
            f"{RMBG_MODEL_ID} on Hugging Face and configure HF_TOKEN."
        ),
        token=token,
    )


def _is_gated_hf_error(exc: BaseException) -> bool:
    try:
        from huggingface_hub.errors import GatedRepoError

        if isinstance(exc, GatedRepoError):
            return True
    except Exception:
        pass
    if getattr(getattr(exc, "response", None), "status_code", None) in (401, 403):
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
    """Convert an upstream Meta DINOv3 ViT `.pth` state dict to canonical HF `DINOv3ViTModel` keys."""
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
        if "bias_mask" in key or "attn.k_proj.bias" in key or "local_cls_norm" in key or key.startswith("projectors."):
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
    repo_root = Path(__file__).resolve().parents[2]
    explicit_venv = os.getenv("H3_SERVE_VENV", "").strip()
    candidates = ([Path(explicit_venv)] if explicit_venv else []) + [repo_root / ".venvs" / "h3-serve"]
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
            repo_root = str(Path(__file__).resolve().parents[2])
            code = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from h3_app.kandinsky3d import convert_dinov3_pth_to_hf_dir; "
                "convert_dinov3_pth_to_hf_dir(sys.argv[2], sys.argv[3])"
            )
            proc = subprocess.run([str(helper_py), "-c", code, repo_root, str(src), str(dst)], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed converting DINOv3 .pth via {helper_py}: {(proc.stderr or proc.stdout).strip()}") from exc
            return dst
        raise RuntimeError("Converting the fallback DINOv3 .pth checkpoint requires `torch` and `safetensors`.") from exc

    try:
        raw_state = torch.load(str(src), map_location="cpu", weights_only=True)
    except TypeError:
        raw_state = torch.load(str(src), map_location="cpu")
    if not isinstance(raw_state, dict):
        raise RuntimeError(f"Unexpected DINOv3 checkpoint payload type: {type(raw_state).__name__}")

    hf_state = convert_dinov3_pth_to_hf_state_dict(raw_state)
    required = (
        "embeddings.cls_token",
        "embeddings.patch_embeddings.weight",
        "layer.0.attention.q_proj.weight",
        "layer.31.mlp.down_proj.weight",
        "norm.weight",
    )
    missing = [k for k in required if k not in hf_state]
    if missing:
        raise RuntimeError(f"Converted DINOv3 state dict is missing expected keys: {missing}")

    tmp_weights = dst / "model.safetensors.tmp"
    try:
        save_file(hf_state, str(tmp_weights), metadata={"format": "pt"})
        tmp_weights.replace(dst / "model.safetensors")
    finally:
        tmp_weights.unlink(missing_ok=True)

    (dst / "config.json").write_text(json.dumps(_DINOV3_VITH16PLUS_CONFIG, indent=2) + "\n", encoding="utf-8")
    (dst / "preprocessor_config.json").write_text(json.dumps(_DINOV3_PREPROCESSOR_CONFIG, indent=2) + "\n", encoding="utf-8")
    return dst


def download_dino(
    models_root: str | Path,
    *,
    token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> None:
    """Download pinned DINOv3 ViT-H+/16 weights, falling back to `jaychempan/dinov3` if gated."""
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
            report(f"{DINO_MODEL_ID} is gated/unapproved; downloading fallback {DINO_FALLBACK_MODEL_ID}/{DINO_FALLBACK_FILENAME}…")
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


def _ensure_bundle(
    *,
    bundle_dir: Path,
    ready: bool,
    label: str,
    download_fn: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
    persist: bool = True,
) -> tuple[Path, bool]:
    if ready:
        return bundle_dir, False
    if report is not None:
        report(f"Downloading {label}…")
    with_online_hf_env(hf_token, download_fn)
    if persist:
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
    return bundle_dir, True


def ensure_geo_weights(runtime, *, hf_token: str | None = None, report: Callable[[str], None] | None = None) -> tuple[Path, Path]:
    root = models_dir(runtime)
    geo_dir, dl_geo = _ensure_bundle(
        bundle_dir=geo_bundle_dir(root),
        ready=geo_weights_ready(root),
        label="Kandinsky3D Geometry weights",
        download_fn=lambda: download_geo(root, token=hf_token),
        hf_token=hf_token,
        report=report,
        persist=False,
    )
    dino_dir, dl_dino = _ensure_bundle(
        bundle_dir=dino_bundle_dir(root),
        ready=dino_weights_ready(root),
        label="DINOv3 ViT-H+ image encoder for Kandinsky3D",
        download_fn=lambda: download_dino(root, token=hf_token, report=report),
        hf_token=hf_token,
        report=report,
        persist=False,
    )
    if dl_geo or dl_dino:
        from h3_app.gpu_runtime import persist_caches

        persist_caches()
    return geo_dir, dino_dir


def ensure_tex_weights(runtime, *, hf_token: str | None = None, report: Callable[[str], None] | None = None) -> Path:
    root = models_dir(runtime)
    return _ensure_bundle(
        bundle_dir=tex_bundle_dir(root),
        ready=tex_weights_ready(root),
        label="Kandinsky3D PBR Texture weights",
        download_fn=lambda: download_tex(root, token=hf_token),
        hf_token=hf_token,
        report=report,
    )[0]


def ensure_dino_weights(runtime, *, hf_token: str | None = None, report: Callable[[str], None] | None = None) -> Path:
    root = models_dir(runtime)
    return _ensure_bundle(
        bundle_dir=dino_bundle_dir(root),
        ready=dino_weights_ready(root),
        label="DINOv3 ViT-H+ image encoder",
        download_fn=lambda: download_dino(root, token=hf_token, report=report),
        hf_token=hf_token,
        report=report,
    )[0]


def ensure_rmbg_weights(runtime, *, hf_token: str | None = None, report: Callable[[str], None] | None = None) -> Path:
    root = models_dir(runtime)
    return _ensure_bundle(
        bundle_dir=rmbg_bundle_dir(root),
        ready=rmbg_weights_ready(root),
        label="BRIA RMBG-2.0 background remover",
        download_fn=lambda: download_rmbg(root, token=hf_token),
        hf_token=hf_token,
        report=report,
    )[0]
