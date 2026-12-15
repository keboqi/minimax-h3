"""Self-contained MiniMax H3 17k+5 temporal grid and latent insertion helpers.

Eliminates any external custom-node dependency by deriving audio token lengths
directly from ComfyUI core's `comfy_extras.nodes_minimax_h3.temporal_shape`.
"""
import bisect
import json

import torch
from comfy.nested_tensor import NestedTensor

LEGAL_STEP = 17  # Legal H3 pixel lengths satisfy 17k + 5 (5k + 2 video tokens).
AUDIO_LATENT_FPS = 40.0


def _tok_start_frame(token_idx):
    group, offset = divmod(token_idx, 5)
    return group * LEGAL_STEP + (0 if offset == 0 else 4 * (offset - 1) + 1)


def _token_frame_spans(t_lat):
    """Inclusive (first, last) pixel-frame span of every H3 latent time token."""
    return [(_tok_start_frame(t), _tok_start_frame(t + 1) - 1) for t in range(t_lat)]


def _token_centers(t_lat):
    """Mean pixel-frame coordinate of every latent token on the (1, 4, 4, 4, 4) grid."""
    return [(first + last) / 2.0 for first, last in _token_frame_spans(t_lat)]


def _legal_ceil(frames):
    k = max(2, -(-(int(frames) - 5) // LEGAL_STEP))
    return LEGAL_STEP * k + 5


def _snap_holds(holds):
    """Snap a per-frame hold list onto the legal 17k+5 grid by padding the final hold."""
    snapped = [int(h) for h in holds]
    snapped[-1] += _legal_ceil(sum(snapped)) - sum(snapped)
    return snapped


def _audio_latent_t(frames):
    try:
        from comfy_extras.nodes_minimax_h3 import temporal_shape

        return int(temporal_shape(frames)[2])
    except Exception:
        return int(round(frames / 24.0 * AUDIO_LATENT_FPS))


def _index_runs(indices):
    if not indices:
        return "none"
    out, start, prev = [], indices[0], indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = idx
    out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(out)


def temporal_insert_map(holds):
    """Compute per-token source-time coordinates and lerp brackets for a dilated hold map."""
    holds = _snap_holds(holds)
    n_base = len(holds)
    if (n_base - 5) % LEGAL_STEP != 0 or n_base < 5:
        raise ValueError(
            f"Base clip has {n_base} frames, which is not on MiniMax H3's legal 17k+5 frame grid."
        )
    dilated = sum(holds)
    frame_map = [frame_idx for frame_idx, hold in enumerate(holds) for _ in range(hold)]
    t_base = (n_base - 5) // LEGAL_STEP * 5 + 2
    t_dil = (dilated - 5) // LEGAL_STEP * 5 + 2
    base_centers = _token_centers(t_base)

    plan = []
    for first, last in _token_frame_spans(t_dil):
        covered = frame_map[first : last + 1]
        target_t = sum(covered) / float(len(covered))
        pos = bisect.bisect_left(base_centers, target_t)
        if pos < len(base_centers) and base_centers[pos] == target_t:
            plan.append((target_t, pos, pos, 0.0, pos))
        elif pos <= 0:
            plan.append((target_t, 0, 0, 0.0, 0))
        elif pos >= len(base_centers):
            last_tok = len(base_centers) - 1
            plan.append((target_t, last_tok, last_tok, 0.0, last_tok))
        else:
            weight = (target_t - base_centers[pos - 1]) / (base_centers[pos] - base_centers[pos - 1])
            plan.append((target_t, pos - 1, pos, weight, -1))
    return holds, dilated, t_base, t_dil, plan


def temporal_insert_fill(video, plan, t_dil):
    """Expand a base video latent onto the dilated token grid using verbatim copies and lerp."""
    out_v = torch.empty(
        video.shape[0],
        video.shape[1],
        t_dil,
        video.shape[3],
        video.shape[4],
        device=video.device,
        dtype=video.dtype,
    )
    copied, inserted = [], []
    for dst_tok, (_t, lo, hi, weight, exact) in enumerate(plan):
        if exact >= 0:
            out_v[:, :, dst_tok] = video[:, :, exact]
            copied.append(dst_tok)
        else:
            inserted.append(dst_tok)
            out_v[:, :, dst_tok] = (
                (1.0 - weight) * video[:, :, lo].float() + weight * video[:, :, hi].float()
            ).to(video.dtype)
    return out_v, copied, inserted


def insert_temporal_latent(samples, hold_map_json):
    """Expand a base H3 latent onto a hold map and build matching video/audio NestedTensors."""
    parsed = json.loads(hold_map_json)
    holds_in = list(parsed["holds"])
    raw = samples["samples"]
    nested = bool(getattr(raw, "is_nested", False) and hasattr(raw, "unbind"))
    parts = list(raw.unbind()) if nested else [raw]
    video = parts[0]
    audio_in = parts[1] if len(parts) > 1 else None
    if "world_len" in parsed and int(parsed["world_len"]) != len(holds_in):
        raise ValueError(
            f"Hold map declares world_len={parsed['world_len']} but carries {len(holds_in)} holds."
        )

    holds, dilated, t_base, t_dil, plan = temporal_insert_map(holds_in)
    if video.shape[2] != t_base:
        raise ValueError(
            f"Latent has {video.shape[2]} video tokens; expected {t_base} for a {len(holds)}-frame clip."
        )

    out_v, copied, inserted = temporal_insert_fill(video, plan, t_dil)
    mask_v = torch.zeros(video.shape[0], 1, t_dil, video.shape[3], video.shape[4], device=video.device, dtype=video.dtype)
    for tok in inserted:
        mask_v[:, :, tok] = 1.0

    if audio_in is None:
        audio = torch.zeros(
            video.shape[0], 32, 2, _audio_latent_t(dilated), device=video.device, dtype=video.dtype
        )
    else:
        audio = audio_in
    mask_a = torch.ones_like(audio)

    out = dict(samples)
    out["samples"] = NestedTensor((out_v, audio))
    nm = NestedTensor((mask_v.contiguous(), mask_a))
    out["noise_mask"] = nm

    starts = [f for f, h in enumerate(holds) if h > 1 and (f == 0 or holds[f - 1] <= 1)]
    off_phase = [f for f in starts if f % LEGAL_STEP]
    report_lines = [
        f"Temporal timeline: world {len(holds)}f -> dilated {dilated}f, t_lat {t_base} -> {t_dil} tokens (+{t_dil - t_base}); latent {video.shape[3]}x{video.shape[4]}.",
        f"copied verbatim (mask 0): {len(copied)} tokens [{_index_runs(copied)}]",
        f"inserted (mask 1): {len(inserted)} tokens [{_index_runs(inserted)}]",
        (
            f"Hold spans start at [{_index_runs(starts)}] (17-frame phase aligned)."
            if not off_phase
            else f"Hold spans start off 17-frame phase at {off_phase}."
        ),
    ]
    used = json.dumps({"holds": holds, "world_len": len(holds)})
    return out, {"samples": nm}, used, "\n".join(report_lines)
