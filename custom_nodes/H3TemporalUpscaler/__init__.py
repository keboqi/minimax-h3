"""MiniMax H3 Latent Temporal Upscaler (De-Smear / De-Rope) custom nodes for ComfyUI."""
import gc
from itertools import accumulate
import json
import logging
import math
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import ComfyExtension, io

from . import timeline as _timeline

TEMPORAL_MODELS = "h3_temporal_models"
SPATIAL_MODELS = "latent_upscale_models"
CATEGORY = "MiniMax H3/Temporal Upscaler"

folder_paths.folder_names_and_paths.setdefault(TEMPORAL_MODELS, ([], {".safetensors"}))
folder_paths.add_model_folder_path(TEMPORAL_MODELS, str(Path(folder_paths.models_dir) / TEMPORAL_MODELS))


def _pick_default_temporal_checkpoint(models):
    """Prefer the V3, then V2 4x desmear checkpoint, then V1, then newest desmear checkpoint, then stock v2."""
    if not models:
        return "none"
    for preferred in (
        "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors",
    ):
        if preferred in models:
            return preferred
    desmear = sorted((m for m in models if "desmear" in m.lower()), reverse=True)
    if desmear:
        return desmear[0]
    if "h3_temporal_v2_bf16.safetensors" in models:
        return "h3_temporal_v2_bf16.safetensors"
    return models[0]


def _is_h3_spatial_upscaler(path):
    """Inspect only the safetensors JSON header (<1 ms) to confirm a pure H3 24-ch spatial upscaler."""
    try:
        with open(path, "rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            if header_len <= 0 or header_len > 16 * 1024 * 1024:
                return False
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except Exception:
        return False

    def _strip(key):
        for prefix in ("model.", "upscaler.", "module."):
            if key.startswith(prefix):
                return key[len(prefix):]
        return key

    meta = {_strip(k): v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
    conv_in = meta.get("conv_in.weight")
    conv_out = meta.get("conv_out.weight")
    if not conv_in or not conv_out or "in_blocks.1.dwconv.weight" not in meta:
        return False
    if "t_embed.0.weight" in meta:
        return False
    in_shape = conv_in.get("shape") or ()
    out_shape = conv_out.get("shape") or ()
    return len(in_shape) == 5 and in_shape[1] == 24 and len(out_shape) == 5 and out_shape[0] == 24


def _spatial_checkpoint_options():
    names = folder_paths.get_filename_list(SPATIAL_MODELS) if SPATIAL_MODELS in folder_paths.folder_names_and_paths else []
    models = [name for name in names if name.lower().endswith(".safetensors")]
    return ["auto", *models, "same_as_temporal"]


def _resolve_spatial_checkpoint(selection):
    """Resolve a dedicated H3 spatial upscaler path, or (None, None) to use the temporal checkpoint."""
    choice = (selection or "auto").strip()
    if choice == "same_as_temporal":
        return None, None
    if choice != "auto":
        return folder_paths.get_full_path_or_raise(SPATIAL_MODELS, choice), choice

    def _rank(name):
        low = name.lower()
        score = 4 if ("minimax" in low and "h3" in low) else (2 if ("h3" in low or "minimax" in low) else 0)
        if "upscal" in low or "spatial" in low:
            score += 1
        if "temporal" in low:
            score -= 5
        return (-score, low)

    spatial_names = folder_paths.get_filename_list(SPATIAL_MODELS) if SPATIAL_MODELS in folder_paths.folder_names_and_paths else []
    temporal_names = folder_paths.get_filename_list(TEMPORAL_MODELS) if TEMPORAL_MODELS in folder_paths.folder_names_and_paths else []
    candidates = [(SPATIAL_MODELS, name) for name in sorted(spatial_names, key=_rank) if name.lower().endswith(".safetensors")]
    candidates.extend((TEMPORAL_MODELS, name) for name in sorted(temporal_names, key=_rank) if name.lower().endswith(".safetensors"))
    for folder, name in candidates:
        full_path = folder_paths.get_full_path(folder, name)
        if full_path and _is_h3_spatial_upscaler(full_path):
            return full_path, name
    return None, None


def _video(samples):
    video = samples["samples"]
    if getattr(video, "is_nested", False) and hasattr(video, "unbind"):
        video = video.unbind()[0]
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError("Expected an H3 video latent shaped [batch, 24, time, height, width].")
    if video.shape[2] < 2 or (video.shape[2] - 2) % 5:
        raise ValueError("The H3 source latent must have 5k+2 time tokens (17k+5 pixel frames).")
    return video


def _audio(samples):
    raw = samples["samples"]
    if getattr(raw, "is_nested", False) and hasattr(raw, "unbind"):
        parts = raw.unbind()
        if len(parts) > 1:
            return parts[1]
    return None


def _estimate_pass2_tokens(video, audio):
    vid_tokens = int(video.shape[2]) * ((int(video.shape[3]) + 1) // 2) * ((int(video.shape[4]) + 1) // 2)
    aud_tokens = int(audio.shape[-1]) if audio is not None else 0
    return vid_tokens + aud_tokens


def _latent_norm_preserving_unsharp(video, strength=0.0):
    """Apply a norm-preserving 2D spatial unsharp mask to a 24-ch H3 video latent [B, C, T, H, W].

    Preserves each spatial-temporal token's 24-D L2 norm so latents stay strictly on the H3 VAE manifold.
    """
    amount = float(strength or 0.0)
    if amount <= 1e-6 or video.ndim != 5 or video.shape[3] < 3 or video.shape[4] < 3:
        return video
    b, c, t, h, w = video.shape
    v = video.float().permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    orig_norm = v.norm(dim=1, keepdim=True).clamp_min(1e-6)
    kernel = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=v.device,
    ) / 16.0
    kernel = kernel.view(1, 1, 3, 3).expand(c, 1, 3, 3)
    blur = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="reflect"), kernel, groups=c)
    sharp = v + amount * (v - blur)
    sharp = sharp * (orig_norm / sharp.norm(dim=1, keepdim=True).clamp_min(1e-6))
    return sharp.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).to(dtype=video.dtype)


def _stretch_audio_latent(src_audio, holds, target_len):
    """Map Pass-1 audio latent tokens onto the dilated video clock via the hold map."""
    world_len = len(holds)
    dilated_len = sum(holds)
    src_len = src_audio.shape[-1]
    if src_len == target_len and all(hold == 1 for hold in holds):
        return src_audio.clone()
    holds_t = torch.tensor(holds, dtype=torch.float64)
    cum = torch.zeros(world_len + 1, dtype=torch.float64)
    cum[1:] = torch.cumsum(holds_t, dim=0)
    dil_frames = (torch.arange(target_len, dtype=torch.float64) + 0.5) * (dilated_len / float(target_len))
    idx = torch.searchsorted(cum[1:].contiguous(), dil_frames, right=True).clamp(0, world_len - 1)
    frac = (dil_frames - cum[idx]) / holds_t[idx].clamp_min(1.0)
    src_frames = idx.to(torch.float64) + frac
    src_pos = (src_frames * (src_len / float(world_len)) - 0.5).clamp(0.0, float(src_len - 1))
    lo = torch.floor(src_pos).to(torch.long)
    hi = (lo + 1).clamp(max=src_len - 1)
    weight = (src_pos - lo.to(torch.float64)).to(device=src_audio.device, dtype=src_audio.dtype)
    lo_dev = lo.to(src_audio.device)
    hi_dev = hi.to(src_audio.device)
    return src_audio.index_select(-1, lo_dev).lerp(src_audio.index_select(-1, hi_dev), weight)


def _step_motion_scores(diff_map):
    """Return (sustained, burst, is_cut) motion scores from a spatial L2 latent-delta map."""
    flat = diff_map.flatten()
    q25 = float(torch.quantile(flat, 0.25))
    q50 = float(torch.quantile(flat, 0.50))
    q98 = float(torch.quantile(flat, 0.98))
    q995 = float(torch.quantile(flat, 0.995))
    is_cut = (q25 >= 0.72 and q50 >= 0.85 and q50 >= 0.68 * max(q98, 1e-6))
    floor = min(q50, 0.38)
    sustained = max(0.0, q98 - floor)
    burst = max(sustained, 0.80 * sustained + 0.20 * max(0.0, q995 - floor))
    return sustained, burst, is_cut


def _auto_block_metrics(video):
    """Measure per-block sustained foreground motion, peak burst, and global mean velocity."""
    vid = video.detach().float()
    token_count = vid.shape[2]
    world_len = (token_count - 2) // 5 * 17 + 5
    block_count = (token_count - 2) // 5 + 1
    sustained_lists = [[] for _ in range(block_count)]
    burst_lists = [[] for _ in range(block_count)]
    internal_gmeans = [0.0] * block_count
    seam_gmeans = [[] for _ in range(block_count)]

    for block_idx in range(block_count - 1):
        base = 5 * block_idx
        diff_4f = (vid[:, :, base + 2:base + 5] - vid[:, :, base + 1:base + 4]).pow(2).mean(dim=1).sqrt()
        step_means = []
        for step in range(3):
            sust, burst, is_cut = _step_motion_scores(diff_4f[:, step])
            if is_cut:
                continue
            sustained_lists[block_idx].append(sust)
            burst_lists[block_idx].append(burst)
            step_means.append(float(diff_4f[:, step].mean()))
        internal_gmeans[block_idx] = (sum(step_means) / len(step_means)) if step_means else 0.0

    for block_idx in range(1, block_count):
        base = 5 * block_idx
        diff_seam = (vid[:, :, base + 1:base + 2] - vid[:, :, base - 1:base]).pow(2).mean(dim=1).sqrt() * (4.0 / 5.0)
        seam_sust, seam_burst, seam_is_cut = _step_motion_scores(diff_seam)
        if seam_is_cut:
            continue
        seam_mean = float(diff_seam.mean())
        if block_idx < block_count - 1:
            prev_tail = sustained_lists[block_idx - 1][-1] if sustained_lists[block_idx - 1] else 0.0
            next_head = sustained_lists[block_idx][0] if sustained_lists[block_idx] else 0.0
            denom = max(prev_tail, next_head) + 0.08
            w_prev = min(1.0, (prev_tail + 0.08) / denom)
            w_next = min(1.0, (next_head + 0.08) / denom)
            sustained_lists[block_idx - 1].append(seam_sust * w_prev)
            burst_lists[block_idx - 1].append(seam_burst * w_prev)
            seam_gmeans[block_idx - 1].append(seam_mean * w_prev)
            sustained_lists[block_idx].append(seam_sust * w_next)
            burst_lists[block_idx].append(seam_burst * w_next)
            seam_gmeans[block_idx].append(seam_mean * w_next)
        else:
            sustained_lists[block_idx - 1].append(seam_sust)
            burst_lists[block_idx - 1].append(seam_burst)
            seam_gmeans[block_idx - 1].append(seam_mean)
            sustained_lists[block_idx].append(seam_sust)
            burst_lists[block_idx].append(seam_burst)
            internal_gmeans[block_idx] = seam_mean

    if block_count == 1:
        if token_count >= 2:
            diff_tail = (vid[:, :, 1:2] - vid[:, :, 0:1]).pow(2).mean(dim=1).sqrt() * (4.0 / 2.5)
            tail_sust, tail_burst, tail_is_cut = _step_motion_scores(diff_tail)
            if not tail_is_cut:
                sustained_lists[0].append(tail_sust)
                burst_lists[0].append(tail_burst)
                internal_gmeans[0] = float(diff_tail.mean())
        else:
            return world_len, [0.0], [0.0], [0.0]

    scores, peak_steps, global_means = [], [], []
    for block_idx in range(block_count):
        s_sorted = sorted(sustained_lists[block_idx], reverse=True)
        b_sorted = sorted(burst_lists[block_idx], reverse=True)
        if len(s_sorted) >= 2:
            scores.append(0.60 * s_sorted[0] + 0.40 * s_sorted[1])
        elif s_sorted:
            scores.append(s_sorted[0])
        else:
            scores.append(0.0)
        peak_steps.append(b_sorted[0] if b_sorted else 0.0)
        if seam_gmeans[block_idx]:
            seam_avg = sum(seam_gmeans[block_idx]) / len(seam_gmeans[block_idx])
            global_means.append(0.75 * internal_gmeans[block_idx] + 0.25 * seam_avg)
        else:
            global_means.append(internal_gmeans[block_idx])
    return world_len, scores, peak_steps, global_means


def _auto_motion_windows(video, abs_thresh=0.72, rel_ratio=0.65):
    """Detect high-motion 17-frame H3 blocks directly in latent space without VAE decode."""
    world_len, scores, peak_steps, global_means = _auto_block_metrics(video)
    clip_sust_peak = max(scores) if scores else 0.0
    gate = max(abs_thresh, clip_sust_peak * rel_ratio)
    burst_gate = max(0.84, gate + 0.10)
    windows = []
    last_block = len(scores) - 1
    for block_idx, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        is_short_tail = block_idx == last_block and (world_len - block_idx * 17) <= 5
        score_gate = max(gate, 0.55) if is_short_tail else gate
        peak_gate = max(burst_gate, 0.85) if is_short_tail else burst_gate
        gmean_hit = gmean >= (1.05 if is_short_tail else 0.90)
        if score >= score_gate or peak_step >= peak_gate or gmean_hit:
            start = block_idx * 17
            end = min(world_len, (block_idx + 1) * 17)
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))
    return windows, [round(s, 3) for s in scores], round(gate, 3)


def _auto_adaptive_block_dilations(
    video, low_thresh=0.72, high_thresh=0.87, rel_ratio=0.65, max_dilation=4, mid_thresh=0.82, max_avg_dilation=2.40
):
    """Assign 1x (calm), 2x (moderate), 3x (fast), and optionally 4x (extreme) per 17-frame block."""
    world_len, scores, peak_steps, global_means = _auto_block_metrics(video)
    clip_sust_peak = max(scores) if scores else 0.0
    low_gate = max(low_thresh, clip_sust_peak * rel_ratio)
    if max_dilation >= 4:
        mid_base = 0.82 if mid_thresh is None else mid_thresh
        mid_gate = max(mid_base, low_gate + 0.08)
        high_gate = max(high_thresh, mid_gate + 0.05)
    else:
        mid_gate = None
        high_gate = max(high_thresh, low_gate + 0.10)

    block_dilations = []
    last_block = len(scores) - 1
    for block_idx, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        is_short_tail = block_idx == last_block and (world_len - block_idx * 17) <= 5
        score_low = max(low_gate, 0.55) if is_short_tail else low_gate
        gmean_low = 1.05 if is_short_tail else 0.90
        if max_dilation >= 4:
            peak_mid = max(mid_gate, 0.75) if is_short_tail else mid_gate
            peak_high = max(high_gate, 0.92) if is_short_tail else high_gate
            gmean_mid = 1.18 if is_short_tail else 1.05
            gmean_high = 1.32 if is_short_tail else 1.20
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 4
            elif peak_step >= peak_mid or gmean >= gmean_mid:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        else:
            peak_high = max(high_gate, 0.85) if is_short_tail else high_gate
            gmean_high = 1.25 if is_short_tail else 1.10
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        block_dilations.append(dil)

    if max_avg_dilation is not None and len(block_dilations) >= 4:
        block_weights = [
            min(world_len, (idx + 1) * 17) - idx * 17
            for idx in range(len(block_dilations))
        ]
        max_dilated_frames = max(world_len, int(round(world_len * float(max_avg_dilation))))
        ranked_4x = sorted(
            [idx for idx, d in enumerate(block_dilations) if d >= 4],
            key=lambda idx: (peak_steps[idx], scores[idx]),
            reverse=True,
        )
        protected = set(ranked_4x[:2])
        while sum(d * w for d, w in zip(block_dilations, block_weights)) > max_dilated_frames:
            chosen = None
            weak_2x = [
                idx for idx, d in enumerate(block_dilations)
                if d == 2 and idx not in protected and (mid_gate is None or peak_steps[idx] < mid_gate)
            ]
            if weak_2x:
                chosen = min(weak_2x, key=lambda idx: (peak_steps[idx], scores[idx]))
            else:
                high_cands = [idx for idx, d in enumerate(block_dilations) if d >= 3 and idx not in protected]
                if high_cands:
                    chosen = min(high_cands, key=lambda idx: (peak_steps[idx], scores[idx]))
                else:
                    rem_2x = [idx for idx, d in enumerate(block_dilations) if d == 2 and idx not in protected]
                    if rem_2x:
                        chosen = min(rem_2x, key=lambda idx: (peak_steps[idx], scores[idx]))
                    else:
                        any_dil = [idx for idx, d in enumerate(block_dilations) if d > 1]
                        if any_dil:
                            chosen = min(any_dil, key=lambda idx: (peak_steps[idx], scores[idx]))
            if chosen is None:
                break
            block_dilations[chosen] -= 1

    windows = []
    for block_idx, dil in enumerate(block_dilations):
        if dil > 1:
            start = block_idx * 17
            end = min(world_len, (block_idx + 1) * 17)
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))

    gates = (
        (round(low_gate, 3), round(mid_gate, 3), round(high_gate, 3))
        if mid_gate is not None
        else (round(low_gate, 3), round(high_gate, 3))
    )
    return block_dilations, windows, [round(s, 3) for s in scores], gates


def _parse_manual_ranges(value, length):
    text = (value or "").strip()
    if not text:
        return []
    if text.lower() == "all":
        return [(0, length)]
    try:
        windows = sorted(tuple(int(part) for part in span.split("-")) for span in text.split(","))
    except ValueError as error:
        raise ValueError("manual_ranges must be comma-separated 'start-end' spans such as '17-51', or 'all'.") from error
    for window in windows:
        if len(window) != 2:
            raise ValueError("Each range in manual_ranges must be formatted as 'start-end'.")
        start, end = window
        if not 0 <= start < end <= length:
            raise ValueError(f"Range {start}-{end} is outside the {length}-frame source clip.")
    return windows


def _target_latent_hw(video, spatial_scale):
    scale = float(spatial_scale or 1.0)
    h, w = int(video.shape[-2]), int(video.shape[-1])
    if scale <= 1.0:
        return (h, w)
    # MiniMax H3 patches 2x2 latent cells (32px pixel multiple), so latent H/W must stay even.
    th = max(2, int(round(h * scale / 2.0)) * 2)
    tw = max(2, int(round(w * scale / 2.0)) * 2)
    return (th, tw)


def _block_holds(length, windows, dilation):
    holds = [1] * length
    for start, end in windows:
        first_block = start // 17 * 17
        last_block = min(length, ((end - 1) // 17 + 1) * 17)
        for frame in range(first_block, last_block):
            holds[frame] = dilation
    return holds


def _resolve_four_x_method(four_x_method, loaded_resizer=None, checkpoint_path=None):
    method = (four_x_method or "auto").strip().lower()
    if method in ("native_4x", "cascaded_2x2"):
        return method
    if loaded_resizer is not None and bool(getattr(loaded_resizer[0].model, "native_4x", False)):
        return "native_4x"
    if checkpoint_path and str(checkpoint_path).lower().endswith(".safetensors"):
        try:
            from safetensors import safe_open

            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
            if str(meta.get("native_4x", "")).strip().lower() in ("1", "true", "yes"):
                return "native_4x"
        except Exception:
            pass
    return "cascaded_2x2"


def _block_initialize(source, latent, checkpoint_path, block_dilations, world_len,
                      spatial_scale=1.0, target_hw=None, loaded_resizer=None, four_x_method="auto"):
    from .temporal_checkpoint import expand_video, load_resizer

    count = source.shape[2]
    device = model_management.get_torch_device()
    needed_dilations = sorted({dil for dil in block_dilations if dil > 1})
    needs_base_spatial = spatial_scale > 1.0 and target_hw is not None and any(dil == 1 for dil in block_dilations)
    owns_resizer = loaded_resizer is None and (bool(needed_dilations) or needs_base_spatial)
    if owns_resizer:
        loaded_resizer = load_resizer(checkpoint_path, device)
    eff_four_x = _resolve_four_x_method(four_x_method, loaded_resizer=loaded_resizer, checkpoint_path=checkpoint_path)

    uniform_by_dil = {}
    slice_offset_by_dil = {}
    block_count = len(block_dilations)
    for dil in needed_dilations:
        matching = [idx for idx, d in enumerate(block_dilations) if d == dil]
        s_blk = max(0, matching[0] - 1)
        e_blk = min(block_count - 1, matching[-1] + 1)
        if s_blk == 0 and e_blk == block_count - 1:
            sub_src = source
            sub_world_len = world_len
            tok_offset = 0
        else:
            t0 = 5 * s_blk
            t1 = count if e_blk == block_count - 1 else 5 * (e_blk + 1) + 2
            sub_src = source[:, :, t0:t1]
            sub_world_len = (sub_src.shape[2] - 2) // 5 * 17 + 5
            tok_offset = t0

        _, _, _, uniform_count, _ = _timeline.temporal_insert_map([dil] * sub_world_len)
        if dil == 4 and eff_four_x == "cascaded_2x2":
            _, _, _, half_count, _ = _timeline.temporal_insert_map([2] * sub_world_len)
            half = expand_video(sub_src, half_count, 2, checkpoint_path, device, _timeline, loaded=loaded_resizer)
            uniform_by_dil[dil] = expand_video(
                half, uniform_count, 2, checkpoint_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
            )
        elif dil == 4 and eff_four_x == "native_4x":
            uniform_by_dil[dil] = expand_video(
                sub_src, uniform_count, 4, checkpoint_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
                t_embed_max=3.0,
            )
        else:
            uniform_by_dil[dil] = expand_video(
                sub_src, uniform_count, dil, checkpoint_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
            )
        slice_offset_by_dil[dil] = tok_offset

    if needs_base_spatial:
        base_video = expand_video(
            source, count, 1.0, checkpoint_path, device, _timeline,
            spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
        )
    else:
        base_video = source

    pieces = []
    for block_idx, token in enumerate(range(0, count, 5)):
        dil = block_dilations[block_idx]
        if dil > 1:
            uniform_vid = uniform_by_dil[dil]
            local_tok = token - slice_offset_by_dil[dil]
            first = local_tok * dil
            end = first + 5 * dil if token + 5 < count else uniform_vid.shape[2]
            pieces.append(uniform_vid[:, :, first:end])
        else:
            pieces.append(base_video[:, :, token:token + 5])

    expanded, audio = latent["samples"].unbind()
    video = torch.cat(pieces, dim=2)
    if video.shape[2] != expanded.shape[2]:
        raise RuntimeError("The block timeline and checkpoint token count differ.")
    return NestedTensor((video, audio)), base_video, eff_four_x


def _apply_block_mask(base_video, latent, holds, spatial_scale=1.0):
    """Denoise every token inside dilated blocks; keep untouched 1x blocks frozen at 1.0x spatial."""
    _, audio_mask = latent["noise_mask"].unbind()
    video, audio = latent["samples"].unbind()
    video_mask = torch.zeros_like(video[:, :1])
    if spatial_scale > 1.0:
        video_mask.fill_(1.0)
    else:
        frame_map = [frame for frame, hold in enumerate(holds) for _ in range(hold)]
        for token, (first, last) in enumerate(_timeline._token_frame_spans(video.shape[2])):
            support = frame_map[first:last + 1]
            if any(holds[frame] > 1 for frame in support):
                video_mask[:, :, token] = 1.0
            if first == last and support[0] % 17 == 0:
                native = support[0] // 17 * 5
                video[:, :, token] = base_video[:, :, native]
                if (
                    support[0] == 0
                    or (support[0] > 0 and holds[support[0] - 1] == 1)
                    or holds[support[0]] == 1
                ):
                    video_mask[:, :, token] = 0.0
    latent["samples"] = NestedTensor((video, audio))
    latent["noise_mask"] = NestedTensor((video_mask, audio_mask))


class MiniMaxH3TemporalUpscaler(io.ComfyNode):
    """Adaptive 1x/2x/3x/4x MiniMax H3 latent temporal upscaler (de-smear) with optional spatial upscale."""

    MOTION_MODES = [
        "auto_adaptive_4x (1x/2x/3x/4x)",
        "auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)",
        "auto_adaptive (1x/2x/3x)",
        "auto_2x",
        "auto_3x",
        "auto_4x",
        "full_2x",
        "full_3x",
        "full_4x",
        "off (spatial only)",
        "manual",
    ]

    @classmethod
    def define_schema(cls):
        models = folder_paths.get_filename_list(TEMPORAL_MODELS)
        default_ckpt = _pick_default_temporal_checkpoint(models)
        return io.Schema(
            node_id="MiniMaxH3TemporalUpscaler",
            display_name="MiniMax H3 Temporal Upscaler (De-Smear)",
            category=CATEGORY,
            description=(
                "Detects fast-motion 17-frame MiniMax H3 blocks directly in latent space, applies adaptive "
                "1x/2x/3x/4x native temporal upscaling to eliminate 4x temporal compression smearing and roping, "
                "stretches Pass-1 audio to stay lip-sync locked, and optionally performs spatial upscaling."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Conditioning.Input("conditioning"),
                io.Combo.Input(
                    "checkpoint",
                    options=models or ["none"],
                    default=default_ckpt,
                    tooltip="Temporal latent upscaler in models/h3_temporal_models/ (recommended: minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors).",
                ),
                io.Combo.Input(
                    "motion_mode",
                    options=cls.MOTION_MODES,
                    default="auto_adaptive_4x (1x/2x/3x/4x)",
                    tooltip=(
                        "auto_adaptive_4x: 1x calm (auto-skip) / 2x moderate / 3x fast / 4x extreme bursts. "
                        "auto_adaptive: 1x/2x/3x. auto_2x/3x/4x: uniform on hot blocks. "
                        "full_2x/3x/4x: whole clip (best for fast global camera pans). manual: use manual_ranges."
                    ),
                ),
                io.Float.Input(
                    "spatial_scale",
                    default=1.0,
                    min=1.0,
                    max=4.0,
                    step=0.05,
                    tooltip="1.0 = same-resolution temporal repair; 1.5 = 1.5x; 2.0 = 768p (1344x768 from 672x384); 2.85 = 1080p (1920x1088); up to 4.0 = 4x spatial (supported by TaoMate-RefVSR-upsampler).",
                ),
                io.Combo.Input(
                    "spatial_checkpoint",
                    options=_spatial_checkpoint_options(),
                    default="auto",
                    optional=True,
                    tooltip="Spatial upscaler used when spatial_scale > 1.0 (e.g. TaoMate-RefVSR-upsampler.safetensors or minimax_h3_latent_upscaler_3d_fp16.safetensors in models/latent_upscale_models/). 'auto' picks an installed H3 spatial upscaler and falls back to checkpoint.",
                ),
                io.String.Input(
                    "manual_ranges",
                    default="",
                    optional=True,
                    tooltip="Used when motion_mode='manual' (e.g. '4x:17-51' or '17-51'), or optional threshold override (e.g. '0.45,0.65,0.82' for auto_adaptive_4x).",
                ),
                io.Combo.Input(
                    "four_x_method",
                    options=["auto", "native_4x", "cascaded_2x2"],
                    default="auto",
                    optional=True,
                    tooltip="'auto' uses single-pass native_4x on V1/V2/V3 native-4x checkpoints and cascaded_2x2 on legacy 2x/3x checkpoints.",
                ),
                io.Float.Input(
                    "latent_sharpen",
                    default=0.0,
                    min=0.0,
                    max=0.6,
                    step=0.02,
                    optional=True,
                    tooltip="Norm-preserving 2D latent unsharp mask applied after upscaling (0.0 = off for Pass 2; 0.12-0.16 for 2-step Pass-3 polish; 0.20-0.22 for 1-step Pass-3 polish).",
                ),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip="Optional video VAE used to re-encode full-resolution first_frame / last_frame keyframes directly at Pass-3 target resolution (gives +4 dB I2V/FL2V fidelity vs upscaling Pass-1 384p keyframe latents).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip="Optional full-resolution I2V/FL2V first frame (or Ref2V <Picture 1>) to re-encode directly at Pass-3 HD resolution (requires vae).",
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip="Optional full-resolution FL2V last frame (or Ref2V <Picture 2>) to re-encode directly at Pass-3 HD resolution (requires vae).",
                ),
                io.Latent.Input(
                    "guide_latent",
                    optional=True,
                    tooltip="Optional guide video (or AV) latent to dilate onto the exact same hold_map and spatial_scale as samples so latent guides stay frame-locked.",
                ),
                io.String.Input(
                    "hold_map_override",
                    default="",
                    optional=True,
                    tooltip="Optional hold_map JSON from another MiniMax H3 Temporal Upscaler to force the exact same dilation schedule on a separate latent.",
                ),
                io.Image.Input(
                    "ref_image_3",
                    optional=True,
                    tooltip="Optional full-resolution Ref2V <Picture 3> to re-encode directly at Pass-3 HD resolution (requires vae).",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
                io.Conditioning.Output(display_name="conditioning"),
                io.String.Output(display_name="hold_map"),
                io.Int.Output(display_name="expanded_frames"),
                io.String.Output(display_name="report"),
                io.Latent.Output(display_name="dilated_guide"),
            ],
        )

    @classmethod
    def _dilate_video_tensor(
        cls, vid, sub_holds, checkpoint_path, spatial_path, use_decoupled_spatial,
        spatial_scale, target_hw, device, four_x_method, shared_resizer,
    ):
        """Dilate an auxiliary/guide video latent tensor onto sub_holds and target_hw using the same resizer."""
        from .temporal_checkpoint import expand_video, load_resizer

        t_g = int(vid.shape[2])
        g_needs_temporal = any(int(h) > 1 for h in sub_holds) if sub_holds else False
        g_needs_spatial = target_hw is not None and tuple(vid.shape[3:]) != target_hw
        if not g_needs_temporal and not g_needs_spatial:
            return vid, shared_resizer

        if t_g == 1:
            if not g_needs_spatial:
                return vid, shared_resizer
            ckpt = spatial_path if use_decoupled_spatial else checkpoint_path
            if shared_resizer is None:
                shared_resizer = load_resizer(ckpt, device)
            has_t = bool(getattr(shared_resizer[0].model, "has_temporal", True))
            inp = vid.repeat(1, 1, 5, 1, 1) if has_t else vid
            up = expand_video(
                inp, inp.shape[2], 1.0, ckpt, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
            )
            return (up[:, :, 2:3].contiguous() if has_t else up[:, :, :1].contiguous()), shared_resizer

        if (t_g - 2) % 5 == 0 and sub_holds:
            g_world_len = (t_g - 2) // 5 * 17 + 5
            if len(sub_holds) >= g_world_len:
                g_holds = [int(h) for h in sub_holds[:g_world_len]]
            else:
                g_holds = [int(h) for h in sub_holds] + [int(sub_holds[-1])] * (g_world_len - len(sub_holds))
            g_blocks = (t_g - 2) // 5 + 1
            g_block_dils = [g_holds[min(b * 17, g_world_len - 1)] for b in range(g_blocks)]
            g_out, _, _, _ = _timeline.insert_temporal_latent(
                {"samples": vid}, json.dumps({"world_len": g_world_len, "holds": g_holds})
            )
            cur_vid = vid
            if checkpoint_path is not None and (g_needs_temporal or (g_needs_spatial and not use_decoupled_spatial)):
                if use_decoupled_spatial:
                    g_res, _, _ = _block_initialize(
                        vid, g_out, checkpoint_path, g_block_dils, g_world_len,
                        spatial_scale=1.0, target_hw=None, loaded_resizer=None, four_x_method=four_x_method,
                    )
                else:
                    if shared_resizer is None:
                        shared_resizer = load_resizer(checkpoint_path, device)
                    g_res, _, _ = _block_initialize(
                        vid, g_out, checkpoint_path, g_block_dils, g_world_len,
                        spatial_scale=spatial_scale if g_needs_spatial else 1.0,
                        target_hw=target_hw if g_needs_spatial else None,
                        loaded_resizer=shared_resizer, four_x_method=four_x_method,
                    )
                cur_vid = g_res.unbind()[0] if isinstance(g_res, NestedTensor) else g_res
            elif not g_needs_temporal:
                cur_vid = vid
            else:
                cur_vid = _video(g_out)
            if g_needs_spatial and use_decoupled_spatial:
                if shared_resizer is None:
                    shared_resizer = load_resizer(spatial_path, device)
                cur_vid = expand_video(
                    cur_vid, cur_vid.shape[2], 1.0, spatial_path, device, _timeline,
                    spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
                )
            return cur_vid, shared_resizer

        # Non-grid fallback: trilinearly align temporal length & spatial resolution safely
        tgt_t = t_g
        if g_needs_temporal and sub_holds:
            scale_t = float(sum(sub_holds)) / float(max(1, len(sub_holds)))
            tgt_t = max(2, int(round(t_g * scale_t)))
        tgt_h = target_hw[0] if g_needs_spatial else int(vid.shape[3])
        tgt_w = target_hw[1] if g_needs_spatial else int(vid.shape[4])
        aligned = F.interpolate(vid.float(), size=(tgt_t, tgt_h, tgt_w), mode="trilinear", align_corners=False).to(vid.dtype)
        return aligned, shared_resizer

    @classmethod
    def execute(cls, samples, conditioning, checkpoint, motion_mode="auto_adaptive_4x (1x/2x/3x/4x)",
                spatial_scale=1.0, spatial_checkpoint="auto", manual_ranges="", four_x_method="auto",
                latent_sharpen=0.0, vae=None, first_frame=None, last_frame=None,
                guide_latent=None, hold_map_override="", ref_image_3=None):
        video = _video(samples)
        src_audio = _audio(samples)
        world_len = (video.shape[2] - 2) // 5 * 17 + 5
        block_count = (video.shape[2] - 2) // 5 + 1
        extra = (manual_ranges or "").strip()

        detector_note = None
        block_dilations = None
        windows = []
        dilation = 1
        override_holds = None
        if isinstance(hold_map_override, str) and hold_map_override.strip().startswith("{"):
            try:
                ov_data = json.loads(hold_map_override)
                if isinstance(ov_data, dict) and ov_data.get("holds"):
                    ov_h = [max(1, int(h)) for h in ov_data["holds"]]
                    if len(ov_h) == world_len:
                        override_holds = ov_h
                        detector_note = f"Hold-map override ({len(ov_h)}f -> {sum(ov_h)}f)."
            except (json.JSONDecodeError, TypeError, ValueError):
                override_holds = None

        if override_holds is not None:
            block_dilations = [override_holds[min(b * 17, world_len - 1)] for b in range(block_count)]
            dilation = max(block_dilations) if block_dilations else 1
        elif motion_mode in (
            "auto_adaptive_4x (1x/2x/3x/4x)",
            "auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)",
            "auto_adaptive (1x/2x/3x)",
        ):
            max_dil = 4 if "4x" in motion_mode else 3
            is_bursts = "bursts" in motion_mode
            low_thresh = 0.76 if is_bursts else 0.72
            mid_thresh = (0.85 if is_bursts else 0.82) if max_dil >= 4 else None
            high_thresh = (0.88 if is_bursts else 0.87) if max_dil >= 4 else 0.84
            max_avg_dil = 1.85 if is_bursts else 2.40
            if extra:
                parts = [p.strip() for p in extra.split(",") if p.strip()]
                try:
                    if len(parts) >= 1:
                        low_thresh = float(parts[0])
                    if max_dil >= 4:
                        if len(parts) == 2:
                            high_thresh = float(parts[1])
                            mid_thresh = round(0.5 * (low_thresh + high_thresh), 3)
                        elif len(parts) >= 3:
                            mid_thresh = float(parts[1])
                            high_thresh = float(parts[2])
                    elif len(parts) >= 2:
                        high_thresh = float(parts[1])
                except ValueError as err:
                    raise ValueError("Threshold overrides must be numbers like '0.45,0.65,0.82'.") from err
            block_dilations, windows, block_scores, gates = _auto_adaptive_block_dilations(
                video,
                low_thresh=low_thresh,
                mid_thresh=mid_thresh,
                high_thresh=high_thresh,
                max_dilation=max_dil,
                max_avg_dilation=max_avg_dil,
            )
            dilation = max(block_dilations) if block_dilations else 1
            if max_dil >= 4:
                detector_note = (
                    f"Adaptive detector (2x>={gates[0]}, 3x>={gates[1]}, 4x>={gates[2]}, scores={block_scores}): "
                    f"per-block dilations={block_dilations}."
                )
            else:
                detector_note = (
                    f"Adaptive detector (2x>={gates[0]}, 3x>={gates[1]}, scores={block_scores}): "
                    f"per-block dilations={block_dilations}."
                )
        elif motion_mode in ("auto_2x", "auto_3x", "auto_4x"):
            dilation = int(motion_mode[-2])
            abs_thresh = 0.72
            if extra:
                try:
                    abs_thresh = float(extra)
                except ValueError as err:
                    raise ValueError("auto_2x/3x/4x threshold override must be a float such as '0.45'.") from err
            windows, block_scores, gate = _auto_motion_windows(video, abs_thresh=abs_thresh)
            detector_note = (
                f"Auto detector (gate={gate}, scores={block_scores}): "
                + (f"selected {windows}." if windows else "no high-motion blocks detected (1x passthrough).")
            )
        elif motion_mode in ("full_2x", "full_3x", "full_4x"):
            dilation = int(motion_mode[-2])
            windows = [(0, world_len)]
        elif motion_mode == "off (spatial only)":
            dilation = 1
            windows = []
        else:
            dilation = 4
            if extra.lower().startswith(("4x:", "4×:")):
                dilation = 4
                extra = extra.split(":", 1)[1].strip()
            elif extra.lower().startswith(("3x:", "3×:")):
                dilation = 3
                extra = extra.split(":", 1)[1].strip()
            elif extra.lower().startswith(("2x:", "2×:")):
                dilation = 2
                extra = extra.split(":", 1)[1].strip()
            windows = _parse_manual_ranges(extra or "all", world_len)

        if override_holds is not None:
            holds = override_holds
        elif block_dilations is not None:
            holds = []
            for block_idx, dil in enumerate(block_dilations):
                holds.extend([dil] * min(17, world_len - block_idx * 17))
        else:
            holds = _block_holds(world_len, windows, dilation) if dilation > 1 else [1] * world_len
            block_dilations = [holds[min(block_idx * 17, world_len - 1)] for block_idx in range(block_count)]

        needs_temporal = any(h > 1 for h in holds)
        spatial_scale = float(spatial_scale or 1.0)
        target_hw = _target_latent_hw(video, spatial_scale)
        if target_hw == (int(video.shape[-2]), int(video.shape[-1])):
            target_hw = None
        needs_spatial = spatial_scale > 1.0 and target_hw is not None
        spatial_path, spatial_name = _resolve_spatial_checkpoint(spatial_checkpoint) if needs_spatial else (None, None)

        # Fast-path 1x calm passthrough -> Pass 2 auto-skips in 0 steps
        if not needs_temporal and not needs_spatial:
            zero_v = torch.zeros_like(video[:, :1])
            if src_audio is not None:
                aud_out = src_audio
                zero_a = torch.zeros_like(src_audio)
            else:
                aud_out = torch.zeros(
                    video.shape[0], 32, 2, _timeline._audio_latent_t(world_len),
                    device=video.device, dtype=video.dtype,
                )
                zero_a = torch.zeros_like(aud_out)
            passthrough = dict(samples)
            passthrough["samples"] = NestedTensor((video, aud_out))
            passthrough["noise_mask"] = NestedTensor((zero_v, zero_a))
            est_tokens = _estimate_pass2_tokens(video, aud_out)
            used = json.dumps({"holds": holds, "world_len": world_len, "spatial_scale": 1.0})
            report = (
                (detector_note + "\n" if detector_note else "")
                + f"Calm 1x passthrough ({world_len}f, ~{est_tokens:,} AV tokens): Pass 2 auto-skips in 0 steps."
            )
            logging.info("[MiniMaxH3TemporalUpscaler] %s", report.splitlines()[0])
            return io.NodeOutput(passthrough, conditioning, used, world_len, report, guide_latent)

        if needs_temporal and checkpoint == "none":
            raise ValueError(
                "No temporal upscaler checkpoint found. Place minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors "
                "in ComfyUI/models/h3_temporal_models/ and refresh."
            )
        if needs_spatial and checkpoint == "none" and spatial_path is None:
            raise ValueError(
                "spatial_scale > 1.0 requires a spatial upscaler in ComfyUI/models/latent_upscale_models/ "
                "or a temporal+spatial checkpoint in ComfyUI/models/h3_temporal_models/."
            )

        holds_json = json.dumps({"world_len": world_len, "holds": holds})
        output, _, used, report = _timeline.insert_temporal_latent({"samples": video}, holds_json)
        holds = json.loads(used)["holds"]
        _, expanded, _, _, _ = _timeline.temporal_insert_map(holds)
        video_mask, audio_mask = output["noise_mask"].unbind()

        if src_audio is not None:
            exp_vid, exp_aud = output["samples"].unbind()
            stretched_audio = _stretch_audio_latent(src_audio, holds, exp_aud.shape[-1]).to(exp_aud)
            output["samples"] = NestedTensor((exp_vid, stretched_audio))
            report += "\nPass-1 audio latent time-stretched onto dilated clock (lip-sync locked)."
        output["noise_mask"] = NestedTensor((video_mask, torch.zeros_like(audio_mask)))

        checkpoint_path = folder_paths.get_full_path_or_raise(TEMPORAL_MODELS, checkpoint) if checkpoint != "none" else None
        use_decoupled_spatial = (
            needs_spatial
            and spatial_path is not None
            and (checkpoint_path is None or Path(spatial_path).resolve() != Path(checkpoint_path).resolve())
        )

        from .temporal_checkpoint import expand_video, load_resizer

        base_video = video
        shared_resizer = None
        spatial_note = None
        device = model_management.get_torch_device()

        if checkpoint_path is not None and (needs_temporal or (needs_spatial and not use_decoupled_spatial)):
            if use_decoupled_spatial:
                output["samples"], base_video, eff_4x = _block_initialize(
                    video, output, checkpoint_path, block_dilations, world_len,
                    spatial_scale=1.0, target_hw=None, loaded_resizer=None, four_x_method=four_x_method,
                )
            else:
                shared_resizer = load_resizer(checkpoint_path, device)
                output["samples"], base_video, eff_4x = _block_initialize(
                    video, output, checkpoint_path, block_dilations, world_len,
                    spatial_scale=spatial_scale if needs_spatial else 1.0,
                    target_hw=target_hw if needs_spatial else None,
                    loaded_resizer=shared_resizer, four_x_method=four_x_method,
                )
            if 4 in block_dilations:
                mode_str = "native single-pass 4x" if eff_4x == "native_4x" else "cascaded 2x2"
                report += f"\n4x blocks initialized via {mode_str} ({checkpoint})."
            if needs_spatial and not use_decoupled_spatial:
                spatial_note = f"Joint {spatial_scale:g}x spatial ({target_hw[1]*16}x{target_hw[0]*16}) + temporal via {checkpoint}."
                report += f"\n{spatial_note}"

        if use_decoupled_spatial:
            shared_resizer = load_resizer(spatial_path, device)
            exp_vid, exp_aud = output["samples"].unbind()
            upscaled_vid = expand_video(
                exp_vid, exp_vid.shape[2], 1.0, spatial_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
            )
            output["samples"] = NestedTensor((upscaled_vid, exp_aud))
            base_video = upscaled_vid
            spatial_note = f"Decoupled {spatial_scale:g}x spatial ({target_hw[1]*16}x{target_hw[0]*16}) via {spatial_name}."
            report += f"\n{spatial_note}"

        _apply_block_mask(base_video, output, holds, spatial_scale=spatial_scale if needs_spatial else 1.0)
        video_mask, _ = output["noise_mask"].unbind()
        full_tokens = int((video_mask[0, 0, :, 0, 0] >= 0.999).sum().item())
        report = "\n".join(line for line in report.splitlines() if not line.startswith(("copied verbatim", "inserted (mask")))
        report += f"\nPass-2 repaint mask: {full_tokens} of {video_mask.shape[2]} video tokens active."
        if detector_note:
            report = detector_note + "\n" + report

        # Remap I2V / FL2V / guide keyframes onto the dilated clock and upscale their latents if needed.
        starts = list(accumulate([0, *holds]))
        kf_ckpt_path = spatial_path if use_decoupled_spatial else checkpoint_path
        hi_res_kfs = {}
        hi_res_img_refs = {}
        has_kfs = any(bool(m.get("minimax_keyframes")) for _, m in conditioning)
        first_img_refs = []
        for _, m in conditioning:
            if m.get("minimax_refs"):
                first_img_refs = [
                    b for b in m["minimax_refs"] if isinstance(b, dict) and b.get("kind") == "image"
                ]
                if first_img_refs:
                    break
        has_img_refs = bool(first_img_refs)
        ref_imgs_provided = [img for img in (first_frame, last_frame, ref_image_3) if img is not None]
        if needs_spatial and vae is not None and (
            (has_kfs and (first_frame is not None or last_frame is not None))
            or (not has_kfs and has_img_refs and ref_imgs_provided)
        ):
            import comfy.utils as _comfy_utils
            tgt_px_h, tgt_px_w = int(target_hw[0]) * 16, int(target_hw[1]) * 16
            vae_used = False
            if has_kfs:
                if first_frame is not None:
                    img_f = _comfy_utils.common_upscale(
                        first_frame[:1].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "disabled"
                    ).movedim(1, -1)
                    hi_res_kfs["first"] = vae.encode(img_f).cpu()
                    vae_used = True
                if last_frame is not None:
                    img_l = _comfy_utils.common_upscale(
                        last_frame[:1].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "center"
                    ).movedim(1, -1)
                    hi_res_kfs["last"] = vae.encode(img_l).cpu()
                    vae_used = True
                if hi_res_kfs:
                    report += f"\nFull-res keyframe re-anchor ({tgt_px_w}x{tgt_px_h}): {', '.join(hi_res_kfs.keys())}."
                    logging.info(
                        "[MiniMaxH3TemporalUpscaler] Re-encoded true %dx%d keyframe(s): %s.",
                        tgt_px_w, tgt_px_h, ", ".join(hi_res_kfs.keys()),
                    )
            elif has_img_refs and ref_imgs_provided:
                tgt_area = min(float(tgt_px_w * tgt_px_h), 1344.0 * 768.0)
                encoded_descs = []
                for r_idx, (img, orig_blk) in enumerate(zip(ref_imgs_provided, first_img_refs)):
                    ih, iw = int(img.shape[1]), int(img.shape[2])
                    scale = min(1.0, math.sqrt(tgt_area / max(1, iw * ih)))
                    tw = max(32, round(iw * scale / 32) * 32)
                    th = max(32, round(ih * scale / 32) * 32)
                    orig_cells = int(orig_blk.get("latent_h", 0)) * int(orig_blk.get("latent_w", 0))
                    if (th // 16) * (tw // 16) <= orig_cells:
                        continue
                    img_r = _comfy_utils.common_upscale(
                        img[:1].movedim(-1, 1), tw, th, "lanczos", "disabled"
                    ).movedim(1, -1)
                    hi_res_img_refs[r_idx] = (vae.encode(img_r).cpu(), th // 16, tw // 16)
                    encoded_descs.append(f"ref{r_idx + 1}={tw}x{th}")
                    vae_used = True
                if encoded_descs:
                    report += f"\nFull-res Ref2V re-encode: {', '.join(encoded_descs)}."
                    logging.info(
                        "[MiniMaxH3TemporalUpscaler] Re-encoded %d HD Ref2V reference image(s) for Pass 3: %s.",
                        len(encoded_descs), ", ".join(encoded_descs),
                    )
            if vae_used and getattr(vae, "patcher", None) is not None:
                model_management.unload_model_and_clones(vae.patcher)
                model_management.soft_empty_cache()
        adjusted = []
        upscaled_kf_cache = {}
        for embedding, metadata in conditioning:
            options = metadata.copy()
            kfs = metadata.get("minimax_keyframes")
            if kfs:
                remapped = []
                for keyframe in kfs:
                    if "resolved_frame_index" not in keyframe:
                        remapped.append(dict(keyframe))
                        continue
                    frame = keyframe["resolved_frame_index"]
                    first = math.floor(frame)
                    if not 0 <= first < world_len:
                        raise ValueError(f"H3 guide frame {frame} is outside the {world_len}-frame source clip.")
                    pos = starts[first] + (frame - first) * holds[first]
                    if isinstance(frame, int):
                        pos = int(pos)
                    updated = {**keyframe, "resolved_frame_index": pos}
                    kf_latent = keyframe.get("latent")
                    if needs_spatial and first == 0 and "first" in hi_res_kfs:
                        updated["latent"] = hi_res_kfs["first"]
                    elif needs_spatial and first >= world_len - 1 and "last" in hi_res_kfs:
                        updated["latent"] = hi_res_kfs["last"]
                    elif kf_latent is not None and kf_latent.shape[2] > 1 and (needs_temporal or (needs_spatial and tuple(kf_latent.shape[3:]) != target_hw)):
                        cache_key = (id(kf_latent), first)
                        if cache_key not in upscaled_kf_cache:
                            kf_wlen = (int(kf_latent.shape[2]) - 2) // 5 * 17 + 5 if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first
                            sub_h = holds[first : min(world_len, first + max(1, kf_wlen))]
                            dil_kf, shared_resizer = cls._dilate_video_tensor(
                                kf_latent, sub_h, checkpoint_path, spatial_path, use_decoupled_spatial,
                                spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
                            )
                            upscaled_kf_cache[cache_key] = dil_kf
                        updated["latent"] = upscaled_kf_cache[cache_key]
                        if keyframe.get("audio_latent") is not None and needs_temporal:
                            kf_aud = keyframe["audio_latent"]
                            kf_wlen = (int(kf_latent.shape[2]) - 2) // 5 * 17 + 5 if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first
                            sub_h = holds[first : min(world_len, first + max(1, kf_wlen))]
                            tgt_a = _timeline._audio_latent_t(sum(sub_h))
                            updated["audio_latent"] = _stretch_audio_latent(kf_aud, sub_h, tgt_a).to(kf_aud)
                    elif needs_spatial and kf_latent is not None and tuple(kf_latent.shape[3:]) != target_hw:
                        cache_key = id(kf_latent)
                        if cache_key not in upscaled_kf_cache:
                            if shared_resizer is None:
                                shared_resizer = load_resizer(kf_ckpt_path, device)
                            kf_has_temporal = bool(getattr(shared_resizer[0].model, "has_temporal", True))
                            use_repeat_pad = kf_latent.shape[2] == 1 and kf_has_temporal
                            kf_input = kf_latent.repeat(1, 1, 5, 1, 1) if use_repeat_pad else kf_latent
                            kf_up = expand_video(
                                kf_input, kf_input.shape[2], 1.0, kf_ckpt_path, device, _timeline,
                                spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
                            )
                            upscaled_kf_cache[cache_key] = (
                                kf_up[:, :, 2:3].contiguous() if use_repeat_pad else kf_up[:, :, :kf_latent.shape[2]].contiguous()
                            )
                        updated["latent"] = upscaled_kf_cache[cache_key]
                    remapped.append(updated)
                options["minimax_keyframes"] = sorted(
                    remapped, key=lambda item: item.get("resolved_frame_index", 0)
                )
            refs = metadata.get("minimax_refs")
            if refs and (needs_temporal or needs_spatial):
                new_refs = []
                img_ref_idx = 0
                for blk in refs:
                    if isinstance(blk, dict) and blk.get("kind") == "image":
                        if img_ref_idx in hi_res_img_refs:
                            r_lat, r_lh, r_lw = hi_res_img_refs[img_ref_idx]
                            new_refs.append({**blk, "latent": r_lat, "latent_h": r_lh, "latent_w": r_lw})
                        else:
                            new_refs.append(dict(blk))
                        img_ref_idx += 1
                        continue
                    if isinstance(blk, dict) and blk.get("kind") in ("video", "video_audio") and blk.get("latent") is not None:
                        rlat = blk["latent"]
                        if getattr(rlat, "ndim", 0) == 5 and int(rlat.shape[2]) == int(video.shape[2]):
                            dil_r, shared_resizer = cls._dilate_video_tensor(
                                rlat, holds, checkpoint_path, spatial_path, use_decoupled_spatial,
                                spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
                            )
                            nb = {
                                **blk,
                                "latent": dil_r,
                                "latent_t": int(dil_r.shape[2]),
                                "latent_h": int(dil_r.shape[3]),
                                "latent_w": int(dil_r.shape[4]),
                            }
                            if nb.get("audio_latent") is not None and needs_temporal:
                                tgt_ra = _timeline._audio_latent_t(expanded)
                                nb["audio_latent"] = _stretch_audio_latent(nb["audio_latent"], holds, tgt_ra).to(nb["audio_latent"])
                                nb["ref_audio_t"] = int(nb["audio_latent"].shape[-1])
                            new_refs.append(nb)
                            continue
                    new_refs.append(dict(blk) if isinstance(blk, dict) else blk)
                options["minimax_refs"] = new_refs
            adjusted.append([embedding, options])

        dilated_guide_out = None
        if guide_latent is not None and isinstance(guide_latent, dict) and "samples" in guide_latent:
            g_vid = _video(guide_latent)
            g_aud = _audio(guide_latent)
            dil_g_vid, shared_resizer = cls._dilate_video_tensor(
                g_vid, holds, checkpoint_path, spatial_path, use_decoupled_spatial,
                spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
            )
            dilated_guide_out = dict(guide_latent)
            if g_aud is not None:
                tgt_ga = _timeline._audio_latent_t(expanded)
                dil_g_aud = _stretch_audio_latent(g_aud, holds, tgt_ga).to(g_aud) if needs_temporal else g_aud
                dilated_guide_out["samples"] = NestedTensor((dil_g_vid, dil_g_aud))
            else:
                dilated_guide_out["samples"] = dil_g_vid
            dilated_guide_out.pop("noise_mask", None)
            report += f"\nGuide latent dilated on identical hold_map: {tuple(g_vid.shape)} -> {tuple(dil_g_vid.shape)}."
            logging.info("[MiniMaxH3TemporalUpscaler] Dilated guide_latent %s -> %s on identical hold_map.", tuple(g_vid.shape), tuple(dil_g_vid.shape))

        out_vid, out_aud = output["samples"].unbind()
        if float(latent_sharpen or 0.0) > 1e-6:
            out_vid = _latent_norm_preserving_unsharp(out_vid, strength=float(latent_sharpen))
            output["samples"] = NestedTensor((out_vid, out_aud))
            report += f"\nLatent unsharp: strength={float(latent_sharpen):.2f} (norm-preserving)."
        est_tokens = _estimate_pass2_tokens(out_vid, out_aud)
        report += f"\nEstimated Pass-2 AV tokens: ~{est_tokens:,}."
        if detector_note:
            logging.info(
                "[MiniMaxH3TemporalUpscaler] %s Working: %df (~%s AV tokens) -> Final: %df.",
                detector_note, expanded, f"{est_tokens:,}", world_len,
            )
        if spatial_note:
            logging.info("[MiniMaxH3TemporalUpscaler] %s", spatial_note)

        used = json.dumps({
            **json.loads(used),
            "checkpoint": checkpoint,
            "spatial_scale": spatial_scale,
            **({"spatial_checkpoint": spatial_name if use_decoupled_spatial else checkpoint} if needs_spatial else {}),
        })
        return io.NodeOutput(output, adjusted, used, expanded, report, dilated_guide_out)


class MiniMaxH3UpscaleSchedule(io.ComfyNode):
    """Build the Pass-2 sigma tail, automatically returning 0 steps when the clip is calm (unmasked)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3UpscaleSchedule",
            display_name="MiniMax H3 Pass-2 Schedule (Auto-Skip)",
            category=CATEGORY,
            description=(
                "Builds the Pass-2 denoising schedule (supports 2-step / 3-step distilled presets or classic beta tail) "
                "and automatically returns an empty 0-step schedule when noise_mask is all zero (calm 1x clips)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Latent.Input("samples", optional=True),
                io.Combo.Input(
                    "scheduler",
                    options=[
                        "dmad_6step",
                        "dmad_5step",
                        "dmad_4step",
                        "distilled_2step",
                        "distilled_3step",
                        "distilled_1step_desmear",
                        "distilled_2step_polish",
                        "distilled_1step_polish",
                        "taomate_2step",
                        "openregen_ic_2step",
                        "openregen_ic_up3",
                        "beta",
                        "simple",
                        "normal",
                        "sgm_uniform",
                        "karras",
                        "exponential",
                    ],
                    default="beta",
                    tooltip="Pass 1: beta 12 steps (res_multistep + block_cache=balanced) is the sharpest, lowest-flicker default across anime & live-action; beta 8 (cache=off) is uncached; dmad_6step + DMADReNoise is fastest draft. Pass 2: distilled_2step ([0.80, 0.42, 0.0]). Pass 3: distilled_2step_polish ([0.65, 0.32, 0.0], euler) for HD quality or distilled_1step_polish ([0.65, 0.0]) for fast draft.",
                ),
                io.Int.Input(
                    "total_steps",
                    default=12,
                    min=4,
                    max=100,
                    tooltip="Total steps before slicing the tail (12 @ inject 0.42 = 5 steps from sigma 0.883).",
                ),
                io.Float.Input(
                    "inject",
                    default=0.42,
                    min=0.05,
                    max=1.0,
                    step=0.01,
                    tooltip="Recommended sweet spot: 0.30-0.42 (4-5 steps on beta 12 with res_multistep).",
                ),
                io.Boolean.Input(
                    "skip_if_unmasked",
                    default=True,
                    tooltip="Skip Pass-2 sampling in 0 steps when noise_mask is all zero.",
                ),
            ],
            outputs=[
                io.Sigmas.Output(display_name="sigmas"),
            ],
        )

    @classmethod
    def execute(cls, model, samples=None, scheduler="beta", total_steps=12, inject=0.42, skip_if_unmasked=True):
        import comfy.samplers as comfy_samplers

        if skip_if_unmasked and isinstance(samples, dict) and "noise_mask" in samples:
            mask = samples["noise_mask"]
            if mask is not None:
                if getattr(mask, "is_nested", False):
                    active = any(float(t.max().item()) > 1e-6 for t in mask.unbind() if t.numel() > 0)
                else:
                    active = mask.numel() > 0 and float(mask.max().item()) > 1e-6
                if not active:
                    logging.info("[MiniMaxH3UpscaleSchedule] noise_mask is all zero -> skipping Pass 2 (0 steps).")
                    return io.NodeOutput(torch.empty((0,), dtype=torch.float32))

        if scheduler == "dmad_6step":
            # Anchored 6-step DMAD curve with a 0.425 mid-sigma step to preserve photorealistic
            # 35mm wet-skin speculars and cinematic lighting while staying 25% faster than beta 8.
            tail = torch.tensor([1.0, 0.978, 0.940, 0.875, 0.730, 0.425, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] dmad_6step -> 6 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler in ("dmad_4step", "dmad_5step"):
            steps_n = int(scheduler.split("_")[1][0])
            ms = model.get_model_object("model_sampling")
            shift = float(getattr(ms, "shift", 12.0) or 12.0)
            t_lin = torch.linspace(1.0, 0.0, steps_n + 1, dtype=torch.float32)
            tail = shift * t_lin / (1.0 + (shift - 1.0) * t_lin)
            logging.info(
                "[MiniMaxH3UpscaleSchedule] %s (shift=%.1f) -> %d steps, tail=%s",
                scheduler, shift, steps_n, [round(float(x), 4) for x in tail],
            )
            return io.NodeOutput(tail)
        if scheduler == "distilled_2step":
            tail = torch.tensor([0.80, 0.42, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_2step -> 2 steps, tail=[0.8, 0.42, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_3step":
            tail = torch.tensor([0.835, 0.58, 0.28, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_3step -> 3 steps, tail=[0.835, 0.58, 0.28, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_1step_desmear":
            tail = torch.tensor([0.75, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_1step_desmear -> 1 step, tail=[0.75, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_1step_polish":
            tail = torch.tensor([0.65, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_1step_polish -> 1 step, tail=[0.65, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_2step_polish":
            tail = torch.tensor([0.65, 0.32, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_2step_polish -> 2 steps, tail=[0.65, 0.32, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "taomate_2step":
            tail = torch.tensor([0.50, 0.3243, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] taomate_2step -> 2 steps, tail=[0.5, 0.3243, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "openregen_ic_2step":
            tail = torch.tensor([0.72, 0.36, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] openregen_ic_2step -> 2 steps, tail=[0.72, 0.36, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "openregen_ic_up3":
            tail = torch.tensor([0.834942, 0.696852, 0.468753, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] openregen_ic_up3 -> 3 steps, tail=[0.834942, 0.696852, 0.468753, 0.0]")
            return io.NodeOutput(tail)

        ms = model.get_model_object("model_sampling")
        n_steps = int(total_steps)
        full = comfy_samplers.calculate_sigmas(ms, scheduler, n_steps).cpu()
        run = max(1, int(round(n_steps * float(inject))))
        tail = full[n_steps - run:]
        logging.info(
            "[MiniMaxH3UpscaleSchedule] scheduler=%s total=%d inject=%.2f -> %d steps, start_sigma=%.3f tail=%s",
            scheduler, n_steps, float(inject), run, float(tail[0]), [round(float(x), 3) for x in tail],
        )
        return io.NodeOutput(tail)


def _dmad_blend_renoise(denoised, noise, sigma_next, s_noise=1.0):
    w_den = 1.0 - float(sigma_next)
    w_noi = float(sigma_next) * float(s_noise)
    if isinstance(denoised, NestedTensor):
        return NestedTensor([d * w_den + n * w_noi for d, n in zip(denoised.unbind(), noise.unbind())])
    return denoised * w_den + noise * w_noi


def _dmad_randn_like(x, generator):
    if isinstance(x, NestedTensor):
        return NestedTensor([
            torch.randn(p.shape, dtype=torch.float32, device="cpu", generator=generator).to(device=p.device, dtype=p.dtype)
            for p in x.unbind()
        ])
    return torch.randn(x.shape, dtype=torch.float32, device="cpu", generator=generator).to(device=x.device, dtype=x.dtype)


@torch.no_grad()
def _sample_dmad_renoise(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1.0):
    """Stochastic x0 re-noise sampler matching DMAD / DMD2 distilled MiniMax H3 training."""
    from comfy.utils import model_trange as trange

    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1337) if seed is not None else None
    s_in = x.new_ones([x.shape[0]]) if hasattr(x, "new_ones") else torch.ones((1,), device="cuda")
    total_steps = len(sigmas) - 1
    if total_steps <= 0:
        return x
    for i in trange(total_steps, disable=disable):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
        if float(sigma_next) == 0.0:
            x = denoised
        else:
            eps = _dmad_randn_like(denoised, gen) if gen is not None else _dmad_randn_like(denoised, torch.Generator(device="cpu"))
            x = _dmad_blend_renoise(denoised, eps, float(sigma_next), s_noise=s_noise)
    return x


class MiniMaxH3DMADReNoiseSampler(io.ComfyNode):
    """Few-step stochastic x0 re-noise sampler for DMAD / DMD2 distilled MiniMax H3 models."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3DMADReNoiseSampler",
            display_name="MiniMax H3 DMAD Re-Noise Sampler",
            category=CATEGORY,
            description=(
                "Stochastic x0 re-noise sampler matching DMAD / DMD2 distillation training. "
                "Re-noises predicted x0 with fresh Gaussian noise between steps instead of ODE Euler, "
                "unlocking crisp 5-6 step Pass 1 (~40-50% faster than 8-step beta) and sharper 2-step Pass 2."
            ),
            inputs=[
                io.Float.Input(
                    "s_noise",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Fresh re-noise scale between steps (1.0 matches DMAD/DMD2 training).",
                ),
            ],
            outputs=[
                io.Sampler.Output(display_name="SAMPLER"),
            ],
        )

    @classmethod
    def execute(cls, s_noise=1.0):
        import comfy.samplers as comfy_samplers

        return io.NodeOutput(
            comfy_samplers.KSAMPLER(
                _sample_dmad_renoise,
                extra_options={"s_noise": float(s_noise)},
                inpaint_options={},
            )
        )


def _slice_h3_conditioning_for_crop(conditioning, f0, f1, a0, a1):
    """Rebase minimax_keyframes video/audio guides to [f0, f1) / [a0, a1) without mutating inputs."""
    out_cond = []
    for tensor, meta in conditioning:
        new_meta = dict(meta)
        kfs = meta.get("minimax_keyframes")
        if kfs:
            new_kfs = []
            for kf in kfs:
                if "resolved_frame_index" not in kf and "frame_index" not in kf:
                    new_kfs.append(dict(kf))
                    continue
                f_idx = float(kf.get("resolved_frame_index", kf.get("frame_index", 0)))
                vid_lat = kf.get("latent")
                aud_lat = kf.get("audio_latent")
                if vid_lat is not None:
                    t_guide = int(vid_lat.shape[2])
                    kept_chunks = []
                    for g in range(0, t_guide, 5):
                        c_start = f_idx + _timeline._tok_start_frame(g)
                        c_end = f_idx + _timeline._tok_start_frame(min(g + 5, t_guide))
                        if c_start < f1 and c_end > f0:
                            kept_chunks.append(g)
                    if kept_chunks:
                        g_first = kept_chunks[0]
                        g_last = min(t_guide, kept_chunks[-1] + 5)
                        v_entry = {k: v for k, v in kf.items() if k != "audio_latent"}
                        v_entry["latent"] = vid_lat[:, :, g_first:g_last].clone()
                        v_entry["resolved_frame_index"] = int(round(f_idx + _timeline._tok_start_frame(g_first) - f0))
                        new_kfs.append(v_entry)
                if aud_lat is not None:
                    a_guide = int(aud_lat.shape[-1])
                    s = 5.0 / 3.0
                    q = s * f_idx
                    j0 = max(0, int(math.ceil(a0 - q)))
                    j1 = min(a_guide, int(math.ceil(a1 - q)))
                    if j1 > j0:
                        a_entry = {k: v for k, v in kf.items() if k != "latent"}
                        a_entry["audio_latent"] = aud_lat[..., j0:j1].clone()
                        a_entry["resolved_frame_index"] = (q + j0 - a0) / s
                        new_kfs.append(a_entry)
            if new_kfs:
                new_meta["minimax_keyframes"] = new_kfs
            else:
                new_meta.pop("minimax_keyframes", None)
        out_cond.append([tensor, new_meta])
    return out_cond


class MiniMaxH3CropMotionWindow(io.ComfyNode):
    """Crop localized motion bursts + anchor handles onto a legal 17m+5 window for faster dense Pass 2."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3CropMotionWindow",
            display_name="MiniMax H3 Crop Motion Window",
            category=CATEGORY,
            description=(
                "Crops localized 1.0x temporal bursts plus untouched 17-frame anchor handles onto a legal 17m+5 "
                "window so Pass 2 runs 2x-4x faster and stays dense. Passes full clips through unchanged when the "
                "entire clip is masked (e.g. spatial_scale > 1.0 or full_4x)."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Conditioning.Input("conditioning"),
                io.Int.Input(
                    "handle_blocks",
                    default=1,
                    min=0,
                    max=4,
                    tooltip="Number of untouched 17-frame anchor blocks kept on each side of the active burst.",
                ),
                io.Latent.Input(
                    "guide_latent",
                    optional=True,
                    tooltip="Optional dilated guide_latent from MiniMax H3 Temporal Upscaler to crop onto the exact same motion window.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="cropped_samples"),
                io.Conditioning.Output(display_name="cropped_conditioning"),
                io.String.Output(display_name="stitch_plan"),
                io.Latent.Output(display_name="cropped_guide"),
            ],
        )

    @classmethod
    def execute(cls, samples, conditioning, handle_blocks=1, guide_latent=None):
        raw_samples = samples["samples"]
        raw_mask = samples.get("noise_mask")
        if not isinstance(raw_samples, NestedTensor) or not isinstance(raw_mask, NestedTensor):
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "non_nested"}), guide_latent)

        full_vid, full_aud = raw_samples.unbind()
        full_vid_mask, full_aud_mask = raw_mask.unbind()
        t_full = int(full_vid.shape[2])
        if t_full < 7 or (t_full - 2) % 5 != 0:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "non_grid"}), guide_latent)
        if float(full_aud_mask.abs().max().item()) > 0.0:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "unfrozen_audio"}), guide_latent)

        active_tokens = (full_vid_mask.amax(dim=(0, 1, 3, 4)) > 0).nonzero(as_tuple=False).flatten().tolist()
        if not active_tokens:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "unmasked"}), guide_latent)

        num_complete_blocks = (t_full - 2) // 5
        active_blocks = sorted({tok // 5 for tok in active_tokens})
        merged_runs = []
        for blk in active_blocks:
            if merged_runs and merged_runs[-1][1] == blk:
                merged_runs[-1][1] = blk + 1
            else:
                merged_runs.append([blk, blk + 1])

        t0 = 5 * max(0, merged_runs[0][0] - int(handle_blocks))
        m_end = min(num_complete_blocks, merged_runs[-1][1] + int(handle_blocks))
        t1 = 5 * m_end + 2
        if t0 == 0 and t1 == t_full:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "full_span"}), guide_latent)

        f0 = _timeline._tok_start_frame(t0)
        f1 = _timeline._tok_start_frame(t1)
        f_full = _timeline._tok_start_frame(t_full)
        a_full = int(full_aud.shape[-1])
        a0 = int(round(f0 * a_full / f_full))
        crop_aud_len = _timeline._audio_latent_t(f1 - f0)
        a1 = min(a_full, a0 + crop_aud_len)
        a0 = max(0, a1 - crop_aud_len)
        if a1 <= a0:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "empty_audio_slice"}), guide_latent)

        cropped_samples = dict(samples)
        cropped_samples["samples"] = NestedTensor((full_vid[:, :, t0:t1].clone(), full_aud[..., a0:a1].clone()))
        cropped_samples["noise_mask"] = NestedTensor((full_vid_mask[:, :, t0:t1].clone(), full_aud_mask[..., a0:a1].clone()))
        cropped_cond = _slice_h3_conditioning_for_crop(conditioning, f0, f1, a0, a1)
        cropped_guide = guide_latent
        if guide_latent is not None and isinstance(guide_latent, dict) and "samples" in guide_latent:
            gv = _video(guide_latent)
            ga = _audio(guide_latent)
            if int(gv.shape[2]) == t_full:
                cropped_guide = dict(guide_latent)
                gv_slice = gv[:, :, t0:t1].clone()
                if ga is not None and int(ga.shape[-1]) >= a1:
                    cropped_guide["samples"] = NestedTensor((gv_slice, ga[..., a0:a1].clone()))
                else:
                    cropped_guide["samples"] = gv_slice

        plan = {
            "cropped": True,
            "t0": t0,
            "t1": t1,
            "t_full": t_full,
            "write_runs": merged_runs,
        }
        logging.info(
            "[MiniMaxH3CropMotionWindow] Cropped Pass 2: tokens [%d:%d]/%d (%df -> %df, audio [%d:%d]/%d), runs=%s",
            t0, t1, t_full, f_full, f1 - f0, a0, a1, a_full, merged_runs,
        )
        return io.NodeOutput(cropped_samples, cropped_cond, json.dumps(plan), cropped_guide)


class MiniMaxH3MergeMotionWindow(io.ComfyNode):
    """Merge repaired burst tokens from a cropped Pass-2 sample back into the full latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MergeMotionWindow",
            display_name="MiniMax H3 Merge Motion Window",
            category=CATEGORY,
            description="Merges only the repaired tokens from MiniMaxH3CropMotionWindow + Pass-2 sampler back into the full latent while keeping untouched handles and full Pass-1 audio verbatim.",
            inputs=[
                io.Latent.Input("full_samples"),
                io.Latent.Input("sampled_crop"),
                io.String.Input("stitch_plan", force_input=True),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
            ],
        )

    @classmethod
    def execute(cls, full_samples, sampled_crop, stitch_plan):
        plan = json.loads(stitch_plan) if stitch_plan else {"cropped": False}
        if not plan.get("cropped", False):
            out = dict(sampled_crop)
            out.pop("noise_mask", None)
            return io.NodeOutput(out)

        full_vid, full_aud = full_samples["samples"].unbind()
        full_vid_mask, _ = full_samples["noise_mask"].unbind()
        crop_raw = sampled_crop["samples"]
        crop_vid = crop_raw.unbind()[0] if isinstance(crop_raw, NestedTensor) else crop_raw

        t0 = int(plan["t0"])
        t1 = int(plan["t1"])
        t_full = int(plan["t_full"])
        if int(full_vid.shape[2]) != t_full or int(crop_vid.shape[2]) != (t1 - t0):
            raise RuntimeError(
                f"MiniMaxH3MergeMotionWindow shape mismatch: full={tuple(full_vid.shape)} crop={tuple(crop_vid.shape)} plan=[{t0}:{t1}]/{t_full}"
            )
        if tuple(full_vid.shape[:2]) != tuple(crop_vid.shape[:2]) or tuple(full_vid.shape[3:]) != tuple(crop_vid.shape[3:]):
            raise RuntimeError(
                f"MiniMaxH3MergeMotionWindow spatial/channel mismatch: full={tuple(full_vid.shape)} crop={tuple(crop_vid.shape)}"
            )

        stitched = full_vid.clone()
        for u, v in plan["write_runs"]:
            w0 = 5 * int(u)
            w1 = min(t_full, 5 * int(v))
            dst = stitched[:, :, w0:w1]
            src = crop_vid[:, :, w0 - t0:w1 - t0].to(device=dst.device, dtype=dst.dtype)
            mask = full_vid_mask[:, :, w0:w1].to(device=dst.device)
            stitched[:, :, w0:w1] = torch.where(mask > 0, src, dst)

        out = dict(full_samples)
        out["samples"] = NestedTensor((stitched, full_aud))
        out.pop("noise_mask", None)
        return io.NodeOutput(out)


class MiniMaxH3TemporalVAEDecode(io.ComfyNode):
    """Decode an H3 video latent on the exact hold-map frame clock and trim trailing pad chunks."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TemporalVAEDecode",
            display_name="MiniMax H3 Temporal VAE Decode",
            category=CATEGORY,
            description="Decodes a MiniMax H3 video latent and recovers exact real-time frames on the hold map, skipping trailing snap-pad VAE chunks and freeing video VAE VRAM before audio decode.",
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.String.Input(
                    "hold_map",
                    default="",
                    optional=True,
                    tooltip="hold_map JSON from MiniMax H3 Temporal Upscaler. Leave blank for standard 1x VAE decode.",
                ),
                io.Boolean.Input(
                    "trim_tail_padding",
                    default=True,
                    optional=True,
                    tooltip="Skip trailing VAE temporal chunks that fall strictly after the last kept frame.",
                ),
                io.Boolean.Input(
                    "unload_models_first",
                    default=True,
                    optional=True,
                    tooltip="Unload finished diffusion models before loading the Video VAE so the VAE stays VRAM-resident (2x+ faster on 8-12 GB GPUs).",
                ),
                io.Float.Input(
                    "post_sharpen",
                    default=0.0,
                    min=0.0,
                    max=0.4,
                    step=0.02,
                    optional=True,
                    tooltip="Optional gentle norm-preserving 2D latent unsharp before VAE decode (0.04-0.08 recovers Sol-H3-VAE micro-detail with zero halos).",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
            ],
        )

    @classmethod
    @torch.no_grad()
    def _decode_trimmed_temporal(cls, vae, video, starts):
        fsm = vae.first_stage_model
        vae.throw_exception_if_invalid()
        memory_used = vae.memory_used_decode(video.shape, vae.vae_dtype)
        model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

        with model_management.cuda_device_context(vae.device):
            z = video.to(vae.vae_dtype).to(vae.device)
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z)
            z = z * latents_std + latents_mean

            chunk_dec = fsm.tokens_chunk_size * fsm.vae_ratio_t
            split_count = int(fsm.token_drop > 0) + 1
            full_shape = fsm.decode_output_shape(z.shape)
            num_keep = len(starts)
            keep_len = min(int(starts[-1]) + 1, full_shape[2])
            output_buffer = torch.empty(
                (full_shape[0], full_shape[1], num_keep, full_shape[3], full_shape[4]),
                dtype=torch.float32,
                device=model_management.intermediate_device(),
            )

            pad_tokens, num_chunks = fsm._decode_temporal_chunks(z.shape[2])
            if pad_tokens > 0:
                pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
                z = torch.cat([z, pad_z], dim=2)

            dec_overlap = None
            write_pos = 0
            keep_cursor = 0

            def write_part(part):
                nonlocal write_pos, keep_cursor
                part_frames = part.shape[2]
                if part_frames <= 0 or write_pos >= keep_len or keep_cursor >= num_keep:
                    return
                copy_frames = min(part_frames, keep_len - write_pos)
                chunk_end = write_pos + copy_frames
                start_keep = keep_cursor
                local_idx = []
                while keep_cursor < num_keep and starts[keep_cursor] < chunk_end:
                    local_idx.append(starts[keep_cursor] - write_pos)
                    keep_cursor += 1
                if local_idx:
                    selected = part[:, :, local_idx, :, :]
                    output_buffer[:, :, start_keep:keep_cursor, :, :].copy_(fsm._finalize_pixels(selected))
                write_pos = chunk_end

            for i in range(num_chunks):
                if write_pos >= keep_len or keep_cursor >= num_keep:
                    break
                t_start_idx = i * fsm.tokens_chunk_size
                t_end_idx = t_start_idx + fsm.tokens_chunk_size + fsm.token_overlap
                clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
                clip_dec = fsm._adaptive_decode(clip_z)

                for j in range(split_count):
                    f_start_idx = j * chunk_dec
                    f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                    clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                    clip_dec_chunk = clip_dec_chunk[:, :, fsm.frame_pre_padding:, :, :]
                    if j == 0:
                        if dec_overlap is not None:
                            clip_dec_chunk = fsm.blend(dec_overlap, clip_dec_chunk, fsm.frame_overlap, dim=-3)
                            dec_overlap = None
                        write_part(clip_dec_chunk)
                    else:
                        dec_overlap = clip_dec_chunk.contiguous()

                if i == num_chunks - 1 and dec_overlap is not None and write_pos < keep_len:
                    write_part(dec_overlap)
                    dec_overlap = None

                del clip_dec, clip_z, clip_dec_chunk

        if keep_cursor != num_keep:
            raise RuntimeError(f"MiniMaxH3TemporalVAEDecode recovered {keep_cursor} of {num_keep} frames.")
        images = output_buffer.movedim(1, -1)
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return images

    @classmethod
    @torch.no_grad()
    def _decode_chunked_noncausal(cls, vae, video, starts):
        """Decode Sol-H3-VAE (noncausal=True) in 5-latent block-aligned windows with a 1-block halo.

        Prevents 8 GB VRAM OOM and 10+ GB RAM spikes on long 10s+ 4x-expanded clips while matching
        NonCausalViT3DDecoder's exact local 2-block (block=5, time_shift=2) receptive field.
        """
        fsm = vae.first_stage_model
        vae.throw_exception_if_invalid()
        block_t = int(getattr(fsm.decoder, "block", 5))
        frames_per_block = block_t * int(fsm.vae_ratio_t) - int(fsm.decoder.frames_to_trim)
        total_t = int(video.shape[2])
        num_blocks = (total_t + block_t - 1) // block_t
        # Dynamically size Sol-H3-VAE windows from free VRAM (after UNET unload, 52t-65t at 1344x768
        # uses only ~2.8-3.4 GB peak VRAM and runs ~16% faster with zero chunk seam in a single pass).
        free_gb = 4.0
        if vae.device.type == "cuda" and torch.cuda.is_available():
            free_gb = model_management.get_free_memory(vae.device) / (1024 ** 3)
        px_area = (int(video.shape[3]) * 16) * (int(video.shape[4]) * 16)
        area_scale = max(0.5, px_area / float(1344 * 768))
        # Keep Sol-H3-VAE safely below WDDM spill on 8 GB GPUs at 1080p/2K
        # (~0.38 GB per 5-latent block * area_scale on top of ~1.9 GB VAE weights + display reserve).
        usable_act_gb = max(1.2, free_gb - 2.4)
        if free_gb >= 5.2 * area_scale:
            core_blocks = 13  # up to 65 latent tokens (~220 dilated frames) in one seam-free pass
        elif free_gb >= 3.8 * area_scale:
            core_blocks = 9   # up to 45 latent tokens
        else:
            max_total_blocks = max(3, int(usable_act_gb / (0.38 * area_scale)))
            if num_blocks <= max_total_blocks:
                core_blocks = num_blocks
            else:
                core_blocks = max(1, min(6, max_total_blocks - 2))
        halo_blocks = 0 if num_blocks <= core_blocks else 1

        chunk_max_t = min(total_t, (core_blocks + 2 * halo_blocks) * block_t)
        mem_shape = (video.shape[0], video.shape[1], chunk_max_t, video.shape[3], video.shape[4])
        memory_used = vae.memory_used_decode(mem_shape, vae.vae_dtype)
        model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

        full_shape = fsm.decode_output_shape(video.shape)
        num_keep = len(starts)
        output_buffer = torch.empty(
            (full_shape[0], full_shape[1], num_keep, full_shape[3], full_shape[4]),
            dtype=torch.float32,
            device=model_management.intermediate_device(),
        )
        keep_cursor = 0

        with model_management.cuda_device_context(vae.device):
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)

            for core_b0 in range(0, num_blocks, core_blocks):
                if keep_cursor >= num_keep:
                    break
                core_b1 = min(num_blocks, core_b0 + core_blocks)
                core_f0 = core_b0 * frames_per_block
                core_f1 = min(full_shape[2], core_b1 * frames_per_block)
                if starts[keep_cursor] >= core_f1:
                    continue

                win_b0 = max(0, core_b0 - halo_blocks)
                win_b1 = min(num_blocks, core_b1 + halo_blocks)
                t0 = win_b0 * block_t
                t1 = min(total_t, win_b1 * block_t)
                win_f0 = win_b0 * frames_per_block

                chunk_z = video[:, :, t0:t1].to(device=vae.device, dtype=vae.vae_dtype)
                chunk_z = chunk_z * latents_std + latents_mean
                for b_idx in range(chunk_z.shape[0]):
                    for local_f0, part in fsm.decoder.iter_decode(fsm.post_quant_conv(chunk_z[b_idx:b_idx + 1])):
                        global_f0 = win_f0 + int(local_f0)
                        global_f1 = global_f0 + int(part.shape[2])
                        if global_f1 <= core_f0 or global_f0 >= core_f1:
                            continue
                        local_idx = []
                        start_keep = keep_cursor
                        while keep_cursor < num_keep and starts[keep_cursor] < min(global_f1, core_f1):
                            if starts[keep_cursor] >= max(global_f0, core_f0):
                                local_idx.append(starts[keep_cursor] - global_f0)
                                keep_cursor += 1
                            else:
                                break
                        if local_idx:
                            selected = part[:, :, local_idx, :, :]
                            output_buffer[b_idx:b_idx + 1, :, start_keep:keep_cursor, :, :].copy_(
                                fsm._finalize_pixels(selected)
                            )
                del chunk_z

        if keep_cursor != num_keep:
            raise RuntimeError(f"MiniMaxH3TemporalVAEDecode (Sol-VAE) recovered {keep_cursor} of {num_keep} frames.")
        images = output_buffer.movedim(1, -1)
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return images

    @classmethod
    @torch.no_grad()
    def execute(cls, samples, vae, hold_map="", trim_tail_padding=True, unload_models_first=True, post_sharpen=0.0):
        if unload_models_first:
            model_management.unload_all_models()
        gc.collect()
        model_management.soft_empty_cache()
        video = _video(samples)
        if float(post_sharpen or 0.0) > 1e-6:
            video = _latent_norm_preserving_unsharp(video, strength=float(post_sharpen))
        holds = None
        if isinstance(hold_map, str) and hold_map.strip().startswith("{"):
            try:
                data = json.loads(hold_map)
                if isinstance(data, dict) and data.get("holds"):
                    holds = [int(h) for h in data["holds"]]
            except (json.JSONDecodeError, TypeError, ValueError):
                holds = None

        fsm = getattr(vae, "first_stage_model", None)
        is_noncausal_sol = (
            fsm is not None
            and bool(getattr(fsm, "noncausal", False))
            and hasattr(fsm, "decoder")
            and hasattr(fsm.decoder, "iter_decode")
            and video.shape[2] > 1
        )

        if not holds or all(h == 1 for h in holds):
            if is_noncausal_sol and video.shape[2] > 65:
                total_f = int(fsm.decode_output_shape(video.shape)[2])
                images = cls._decode_chunked_noncausal(vae, video, list(range(total_f)))
            else:
                images = vae.decode(video)
            if images.ndim == 5:
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            result = images.cpu()
            del images
            if getattr(vae, "patcher", None) is not None:
                model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()
            return io.NodeOutput(result)

        starts, cur = [], 0
        for h in holds:
            starts.append(cur)
            cur += h

        if is_noncausal_sol:
            expected_total = int(fsm.decode_output_shape(video.shape)[2])
            if cur != expected_total:
                raise RuntimeError(f"Hold map sums to {cur} frames, expected {expected_total} from latent.")
            images = cls._decode_chunked_noncausal(vae, video, starts)
            result = images.cpu()
            del images
            if getattr(vae, "patcher", None) is not None:
                model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()
            return io.NodeOutput(result)

        can_trim = (
            trim_tail_padding
            and fsm is not None
            and not getattr(fsm, "noncausal", True)
            and hasattr(fsm, "_decode_temporal_chunks")
            and hasattr(fsm, "_adaptive_decode")
            and video.shape[2] > 1
        )
        if can_trim:
            expected_total = fsm.decode_output_shape(video.shape)[2]
            if cur != expected_total:
                raise RuntimeError(f"Hold map sums to {cur} frames, expected {expected_total} from latent.")
            images = cls._decode_trimmed_temporal(vae, video, starts)
            result = images.cpu()
            del images
            if getattr(vae, "patcher", None) is not None:
                model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()
            return io.NodeOutput(result)

        images = vae.decode(video)
        idx_t = torch.tensor(starts, dtype=torch.long)
        if images.ndim == 5:
            if cur != images.shape[1]:
                raise RuntimeError(f"Hold map sums to {cur} frames, decoded {images.shape[1]}.")
            images = images[:, idx_t].reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        else:
            if cur != images.shape[0]:
                raise RuntimeError(f"Hold map sums to {cur} frames, decoded {images.shape[0]}.")
            images = images[idx_t]
        result = images.cpu()
        del images
        if getattr(vae, "patcher", None) is not None:
            model_management.unload_model_and_clones(vae.patcher)
        model_management.soft_empty_cache()
        return io.NodeOutput(result)



class H3TemporalRemapConditioning(io.ComfyNode):
    """Remap full-resolution H3 keyframe timestamps onto an active temporal hold_map for Pass-3 spatial refinement."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3TemporalRemapConditioning",
            display_name="MiniMax H3 Temporal Remap Conditioning",
            category=CATEGORY,
            description=(
                "Remaps minimax_keyframes frame indices onto a temporal upscaler hold_map so full-resolution "
                "FL2VA first/last keyframes stay anchored to the exact dilated frame clock during Pass-3 spatial refinement."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.String.Input("hold_map", default="", force_input=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning"),
            ],
        )

    @classmethod
    def execute(cls, conditioning, hold_map=""):
        holds = None
        if isinstance(hold_map, str) and hold_map.strip().startswith("{"):
            try:
                data = json.loads(hold_map)
                if isinstance(data, dict) and data.get("holds"):
                    holds = [max(1, int(h)) for h in data["holds"]]
            except (json.JSONDecodeError, TypeError, ValueError):
                holds = None
        if not holds or all(h == 1 for h in holds):
            return io.NodeOutput(conditioning)

        world_len = len(holds)
        starts = list(accumulate([0, *holds]))
        remapped_cond = []
        for embedding, metadata in conditioning:
            options = metadata.copy()
            kfs = metadata.get("minimax_keyframes")
            if kfs:
                remapped = []
                for keyframe in kfs:
                    if "resolved_frame_index" not in keyframe:
                        remapped.append(dict(keyframe))
                        continue
                    frame = keyframe["resolved_frame_index"]
                    first = math.floor(frame)
                    if 0 <= first < world_len:
                        pos = starts[first] + (frame - first) * holds[first]
                        if isinstance(frame, int):
                            pos = int(pos)
                        remapped.append({**keyframe, "resolved_frame_index": pos})
                    else:
                        remapped.append(dict(keyframe))
                options["minimax_keyframes"] = sorted(
                    remapped, key=lambda item: item.get("resolved_frame_index", 0)
                )
            remapped_cond.append([embedding, options])
        return io.NodeOutput(remapped_cond)


class MiniMaxH3TemporalUpscalerExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            MiniMaxH3TemporalUpscaler,
            MiniMaxH3CropMotionWindow,
            MiniMaxH3UpscaleSchedule,
            MiniMaxH3DMADReNoiseSampler,
            MiniMaxH3MergeMotionWindow,
            MiniMaxH3TemporalVAEDecode,
            H3TemporalRemapConditioning,
        ]


async def comfy_entrypoint():
    return MiniMaxH3TemporalUpscalerExtension()
