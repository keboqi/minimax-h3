#!/usr/bin/env python3
"""Quantize Zyphra/ZONOS3-Small BF16 weights into a ~38 GB vLLM-native NVFP4A16 checkpoint.

Quantizes only the 256-expert MoE tensors (`*.mlp.experts.gate_up_proj` and
`*.mlp.experts.down_proj`) to E2M1 NVFP4 + E4M3 group-16 block scales + FP32 global
scales in `compressed-tensors` NVFP4A16 (`nvfp4-pack-quantized`, `input_activations=null`)
format, leaving Gated DeltaNet, attention, embeddings, router, wave_encoder, and codec
heads untouched in full BF16.

Streams one safetensors shard at a time on GPU (~2-3 min on RTX PRO 6000, <10 GiB RAM).

Usage:
  python scripts/quantize_zonos3_nvfp4.py \
    --src /content/minimax-h3/h3/ComfyUI/models/zonos3_serving/Zyphra_ZONOS3-Small \
    --dst /content/minimax-h3/h3/ComfyUI/models/zonos3_serving/ZONOS3-Small-NVFP4 \
    --push-to-hub <your-hf-username>/ZONOS3-Small-NVFP4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import torch
from safetensors.torch import load_file, save_file

GROUP_SIZE = 16
E2M1_MAX = 6.0
E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
SCALE_SEARCH_MULTIPLIERS = (1.0, 0.9375, 0.875, 1.0625, 1.25, 1.5)


def quantize_nvfp4_batch(
    weight: torch.Tensor,
    *,
    search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[E, rows, cols]` BF16/FP32 weight to NVFP4A16.

    Returns:
      - `packed`: `[E, rows, cols // 2]` uint8 (even col in low nibble, odd in high nibble)
      - `block_scale`: `[E, rows, cols // 16]` float8_e4m3fn
      - `global_scale_inv`: `[E]` float32 (`(448 * 6) / amax`, matching vLLM's
        `w13_weight_global_scale` where `scale_2 = 1.0 / global_scale_inv`)
    """
    assert weight.ndim == 3 and weight.shape[-1] % GROUP_SIZE == 0
    dev = weight.device
    w = weight.float()
    e, rows, cols = w.shape
    num_groups = cols // GROUP_SIZE

    amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-12)
    # global_scale = amax / (E4M3_MAX * E2M1_MAX); vLLM stores its inverse: global_scale_inv.
    global_scale = amax / (E4M3_MAX * E2M1_MAX)
    global_scale_inv = (1.0 / global_scale).to(torch.float32)

    w_groups = w.view(e, rows, num_groups, GROUP_SIZE)
    g_amax = w_groups.abs().amax(dim=-1)  # [E, rows, num_groups]
    base_scale = (g_amax / (E2M1_MAX * global_scale[:, None, None])).clamp(min=1e-12, max=E4M3_MAX)

    thresholds = torch.tensor(E2M1_THRESHOLDS, device=dev, dtype=torch.float32)
    magnitudes = torch.tensor(E2M1_MAGNITUDES, device=dev, dtype=torch.float32)

    def _quant_dequant(s_f8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eff = (s_f8.float() * global_scale[:, None, None]).clamp(min=1e-12).unsqueeze(-1)
        scaled = w_groups / eff
        mag = scaled.abs()
        idx = torch.bucketize(mag, thresholds, right=False)
        is_tie = (idx < len(E2M1_THRESHOLDS)) & (mag == thresholds[idx.clamp(max=len(E2M1_THRESHOLDS) - 1)])
        idx = torch.where(is_tie & ((idx % 2) == 1), idx + 1, idx)
        sign = (scaled < 0) & (idx > 0)
        codes = (idx + 8 * sign.to(idx.dtype)).to(torch.uint8)
        deq_mag = magnitudes[(codes & 7).long()]
        deq = torch.where((codes & 8) != 0, -deq_mag, deq_mag) * eff
        err = (w_groups - deq).pow(2).sum(dim=-1)  # [E, rows, num_groups]
        return codes, err

    best_scale_f32 = base_scale.to(torch.float8_e4m3fn).float()
    best_codes, best_err = _quant_dequant(best_scale_f32.to(torch.float8_e4m3fn))
    if search:
        for mult in SCALE_SEARCH_MULTIPLIERS[1:]:
            cand_f8 = (base_scale * mult).clamp(min=1e-12, max=E4M3_MAX).to(torch.float8_e4m3fn)
            codes, err = _quant_dequant(cand_f8)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale_f32 = torch.where(better, cand_f8.float(), best_scale_f32)
            best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)

    best_scale = best_scale_f32.to(torch.float8_e4m3fn)
    flat_codes = best_codes.view(e, rows, cols)
    packed = (flat_codes[..., 0::2] | (flat_codes[..., 1::2] << 4)).contiguous()
    return packed, best_scale.contiguous(), global_scale_inv.contiguous()


def build_quantization_config() -> dict:
    return {
        "config_groups": {
            "group_0": {
                "input_activations": None,
                "output_activations": None,
                "targets": ["RoutedExperts"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": GROUP_SIZE,
                    "num_bits": 4,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "tensor_group",
                    "symmetric": True,
                    "type": "float",
                },
            }
        },
        "format": "nvfp4-pack-quantized",
        "ignore": [
            "lm_head",
            "re:.*embed_tokens.*",
            "re:.*self_attn.*",
            "re:.*linear_attn.*",
            "re:.*fc1_router_proj.*",
            "re:.*fc2_latent_proj.*",
            "re:.*gate\\..*",
            "re:.*wave_encoder.*",
            "re:.*refcomp.*",
            "re:.*codebook.*",
        ],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


def quantize_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    device: str = "cuda",
    chunk_experts: int = 32,
    search: bool = True,
    max_shard_gb: float = 4.5,
) -> Path:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    index_path = src_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path} in {src_dir}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    # Copy all non-shard files (configs, tokenizer, wave_encoder.safetensors, etc.)
    for item in src_dir.iterdir():
        if item.name.startswith(".") or item.name == "model.safetensors.index.json":
            continue
        if item.name.startswith("model-") and item.name.endswith(".safetensors"):
            continue
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)

    # Update config.json with compressed-tensors NVFP4A16 quantization_config
    cfg_path = dst_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["quantization_config"] = build_quantization_config()
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Group source tensors by shard file
    shards_order = list(dict.fromkeys(weight_map.values()))
    max_shard_bytes = int(max_shard_gb * (1024 ** 3))

    out_tensors: dict[str, torch.Tensor] = {}
    out_bytes = 0
    out_shards: list[tuple[str, dict[str, torch.Tensor]]] = []
    new_weight_map: dict[str, str] = {}
    total_out_bytes = 0
    quantized_experts = 0
    t0 = time.monotonic()

    def _flush_shard() -> None:
        nonlocal out_tensors, out_bytes
        if not out_tensors:
            return
        shard_idx = len(out_shards) + 1
        tmp_name = f"__shard_{shard_idx:05d}.safetensors"
        save_file(out_tensors, str(dst_dir / tmp_name))
        out_shards.append((tmp_name, list(out_tensors.keys())))
        out_tensors = {}
        out_bytes = 0

    def _add_tensor(name: str, tensor: torch.Tensor) -> None:
        nonlocal out_bytes, total_out_bytes
        t_cpu = tensor.detach().cpu().contiguous()
        nbytes = t_cpu.numel() * t_cpu.element_size()
        if out_tensors and out_bytes + nbytes > max_shard_bytes:
            _flush_shard()
        out_tensors[name] = t_cpu
        out_bytes += nbytes
        total_out_bytes += nbytes

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[quantize] Source: {src_dir} ({len(shards_order)} shards) -> {dst_dir} on {dev}", flush=True)

    for s_idx, shard_name in enumerate(shards_order, 1):
        shard = load_file(str(src_dir / shard_name), device="cpu")
        for name, tensor in shard.items():
            if name.endswith(".mlp.experts.gate_up_proj") or name.endswith(".mlp.experts.down_proj"):
                is_gate_up = name.endswith(".mlp.experts.gate_up_proj")
                base = name.removesuffix(".gate_up_proj" if is_gate_up else ".down_proj")
                n_exp = tensor.shape[0]
                packed_parts, scale_parts, gscale_parts = [], [], []
                for start in range(0, n_exp, chunk_experts):
                    end = min(n_exp, start + chunk_experts)
                    p, sc, gs = quantize_nvfp4_batch(tensor[start:end].to(dev), search=search)
                    packed_parts.append(p.cpu())
                    scale_parts.append(sc.cpu())
                    gscale_parts.append(gs.cpu())
                packed = torch.cat(packed_parts, dim=0)
                scale = torch.cat(scale_parts, dim=0)
                gscale = torch.cat(gscale_parts, dim=0)
                if is_gate_up:
                    _add_tensor(f"{base}.w13_weight_packed", packed)
                    _add_tensor(f"{base}.w13_weight_scale", scale)
                    _add_tensor(f"{base}.w13_weight_global_scale", torch.stack([gscale, gscale], dim=-1))
                else:
                    _add_tensor(f"{base}.w2_weight_packed", packed)
                    _add_tensor(f"{base}.w2_weight_scale", scale)
                    _add_tensor(f"{base}.w2_weight_global_scale", gscale)
                quantized_experts += 1
            else:
                _add_tensor(name, tensor)
        del shard
        if s_idx % 5 == 0 or s_idx == len(shards_order):
            elapsed = time.monotonic() - t0
            print(
                f"[quantize] Shard {s_idx}/{len(shards_order)} · "
                f"{quantized_experts} expert tensors quantized · "
                f"{total_out_bytes / 1e9:.2f} GB written · {elapsed:.1f}s",
                flush=True,
            )

    _flush_shard()

    # Rename temporary shards to final model-00001-of-000NN.safetensors
    total_shards = len(out_shards)
    for idx, (tmp_name, keys) in enumerate(out_shards, 1):
        final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        (dst_dir / tmp_name).rename(dst_dir / final_name)
        for k in keys:
            new_weight_map[k] = final_name

    new_index = {
        "metadata": {"total_size": total_out_bytes},
        "weight_map": new_weight_map,
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )
    (dst_dir / ".h3-complete").write_text(f"nvfp4-a16-from:{src_dir.name}\n", encoding="utf-8")
    print(
        f"[quantize] Done! {total_shards} shards, {total_out_bytes / 1e9:.2f} GB total "
        f"({time.monotonic() - t0:.1f}s) -> {dst_dir}",
        flush=True,
    )
    return dst_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("/content/minimax-h3/h3/ComfyUI/models/zonos3_serving/Zyphra_ZONOS3-Small"),
        help="Path to local BF16 Zyphra/ZONOS3-Small directory",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("/content/minimax-h3/h3/ComfyUI/models/zonos3_serving/ZONOS3-Small-NVFP4"),
        help="Output directory for quantized NVFP4A16 checkpoint",
    )
    parser.add_argument("--device", default="cuda", help="Quantization device (default: cuda)")
    parser.add_argument("--no-search", action="store_true", help="Disable scale search (faster, slightly higher MSE)")
    parser.add_argument("--push-to-hub", default="", help="Optional HF repo ID to upload (e.g. user/ZONOS3-Small-NVFP4)")
    parser.add_argument("--private", action="store_true", help="Create private HF repo when pushing")
    args = parser.parse_args()

    out = quantize_checkpoint(args.src, args.dst, device=args.device, search=not args.no_search)
    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(args.push_to_hub, exist_ok=True, private=args.private, repo_type="model")
        print(f"[quantize] Uploading {out} -> https://huggingface.co/{args.push_to_hub} ...", flush=True)
        api.upload_folder(
            folder_path=str(out),
            repo_id=args.push_to_hub,
            repo_type="model",
            ignore_patterns=[".h3-complete", ".cache/*", ".hf_cache/*"],
        )
        print(f"[quantize] Upload complete: https://huggingface.co/{args.push_to_hub}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
