"""Standalone entry point: run only with the isolated lip-sync interpreter.

``serve`` keeps MuseTalk 1.5, LatentSync 1.6, and TBDub V1.1 resident: each
loads on its first request and stays in VRAM until the parent stops the process
or unloads it. All three share diffusers 0.32.2 and upstream model code cloned
beside the venv, so they run outside ComfyUI's interpreter.

Requests arrive one JSON line at a time on stdin; replies go to the original
stdout and library output goes to stderr (the log). Weights download lazily into
``<models>/dubbing/lip_sync`` on first use.

The parent imports this module for its constants and pure helpers, so keep
heavy ML imports inside functions.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from typing import Any, Sequence
import urllib.request

MUSETALK_REPO_ID = "TMElyralab/MuseTalk"
MUSETALK_BISET_REPO_ID = "ManyOtherFunctions/face-parse-bisent"
MUSETALK_RESNET_URL = "https://download.pytorch.org/models/resnet18-5c106cde.pth"
LATENTSYNC_REPO_ID = "ByteDance/LatentSync-1.6"
SD_VAE_REPO_ID = "stabilityai/sd-vae-ft-mse"
WHISPER_TINY_REPO_ID = "openai/whisper-tiny"
LATENTSYNC_FPS = 25

TBDUB_REPO_ID = "TaoLiveAIGC/TBDub"
TBDUB_VAE_REPO_ID = "KlingTeam/X-Dub"
TBDUB_HUBERT_REPO_ID = "facebook/hubert-large-ll60k"
TBDUB_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
)
TBDUB_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
TBDUB_FPS = 25
TBDUB_AUDIO_RATE = 16000
TBDUB_CROP_SIZE = 512
TBDUB_CROP_SCALE = 2.6
TBDUB_MASK_SCALE = 1.35
TBDUB_SAME_FACE_OVERLAP = 0.5
TBDUB_BLUR_MARGIN = 0.12
TBDUB_CLIP_FRAMES = 77
TBDUB_MOTION_FRAMES = 5
TBDUB_MOTION_LATENT_FRAMES = 2


def models_root(models_dir: str | Path) -> Path:
    return Path(models_dir) / "dubbing" / "lip_sync"


# ---------------------------------------------------------------------------
# Pure helpers (also exercised by CPU unit tests)
# ---------------------------------------------------------------------------


def _normalize_box(box: Sequence[float | int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
    if x2 <= x1:
        x2 = x1 + 1
    if y2 <= y1:
        y2 = y1 + 1
    return (x1, y1, x2, y2)


def _box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def _box_area(box: tuple[int, int, int, int]) -> int:
    return max(1, box[2] - box[0]) * max(1, box[3] - box[1])


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = _box_area(a) + _box_area(b) - inter
    return inter / max(1, union)


def _pick_continuous_box(
    candidates: Sequence[tuple[int, int, int, int]],
    prev_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    if not candidates:
        return None
    px, py = _box_center(prev_box)
    scale = max(1.0, float(max(prev_box[2] - prev_box[0], prev_box[3] - prev_box[1])))
    best_box = None
    best_score = float("-inf")
    for box in candidates:
        iou = _box_iou(prev_box, box)
        cx, cy = _box_center(box)
        dist = math.hypot(cx - px, cy - py)
        if iou == 0.0 and dist > 2.5 * scale:
            continue
        score = iou * 2.0 - (dist / scale)
        if score > best_score:
            best_score = score
            best_box = box
    return best_box


def select_target_face(
    detections_per_frame: Sequence[Sequence[Sequence[float | int]]],
    face_target: Sequence[int] | None,
) -> list[tuple[int, int, int, int] | None]:
    """Track one target face across frames using ``face_target = (x, y, frame_index)``."""
    total = len(detections_per_frame)
    if total == 0:
        return []
    frames = [[_normalize_box(b) for b in frame] for frame in detections_per_frame]
    non_empty = [idx for idx, boxes in enumerate(frames) if boxes]
    if not non_empty:
        return [None] * total

    if face_target is not None:
        tx, ty, target_frame = float(face_target[0]), float(face_target[1]), int(face_target[2])
        target_frame = max(0, min(target_frame, total - 1))
        anchor = min(non_empty, key=lambda idx: abs(idx - target_frame))
        anchor_box = min(
            frames[anchor],
            key=lambda b: (
                math.hypot(_box_center(b)[0] - tx, _box_center(b)[1] - ty),
                -_box_area(b),
            ),
        )
    else:
        anchor = max(non_empty, key=lambda idx: max(_box_area(b) for b in frames[idx]))
        anchor_box = max(frames[anchor], key=_box_area)

    selected: list[tuple[int, int, int, int] | None] = [None] * total
    selected[anchor] = anchor_box

    last_box = anchor_box
    for idx in range(anchor + 1, total):
        picked = _pick_continuous_box(frames[idx], last_box)
        selected[idx] = picked
        if picked is not None:
            last_box = picked

    last_box = anchor_box
    for idx in range(anchor - 1, -1, -1):
        picked = _pick_continuous_box(frames[idx], last_box)
        selected[idx] = picked
        if picked is not None:
            last_box = picked

    return selected


def temporal_opacity_weights(
    total_frames: int,
    active_start: int,
    active_end: int,
    ramp_frames: int = 3,
) -> list[float]:
    """Per-frame blend opacity inside ``[active_start, active_end)``, 0.0 on inactive padding."""
    if total_frames <= 0:
        return []
    start = max(0, min(int(active_start), total_frames))
    end = total_frames if int(active_end) < 0 else max(start, min(int(active_end), total_frames))
    if start >= end:
        return [0.0] * total_frames
    eff_ramp = max(1, min(int(ramp_frames), (end - start + 1) // 2)) if ramp_frames > 0 else 0
    weights = [0.0] * total_frames
    for idx in range(start, end):
        if eff_ramp <= 0:
            weights[idx] = 1.0
            continue
        left = (idx - start + 1) if start > 0 else eff_ramp
        right = (end - idx) if end < total_frames else eff_ramp
        weights[idx] = round(min(1.0, min(left, right) / eff_ramp), 6)
    return weights


def resample_frame_indices(src_count: int, dst_count: int) -> list[int]:
    """Deterministic monotonic nearest-frame mapping from ``src_count`` to ``dst_count``."""
    if dst_count <= 0:
        return []
    if src_count <= 0:
        raise ValueError("src_count must be positive when dst_count > 0")
    if dst_count == 1 or src_count == 1:
        return [0] * dst_count
    return [min(src_count - 1, round(idx * (src_count - 1) / (dst_count - 1))) for idx in range(dst_count)]


def _box_overlap_min_area(
    a: Sequence[float | int],
    b: Sequence[float | int],
) -> float:
    """Fraction of the smaller box covered by the other (matches hukikae.lipsync.overlap)."""
    w = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    h = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    if w <= 0.0 or h <= 0.0:
        return 0.0
    area = min(
        max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1])),
        max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1])),
    )
    return (w * h / area) if area > 0.0 else 0.0


def tbdub_other_face_boxes(
    frame_detections: Sequence[Sequence[float | int]],
    target_box: Sequence[float | int] | None,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    """Return expanded boxes for every face other than ``target_box`` in one frame.

    Non-target faces inside the 512x512 TBDub crop are blurred so TBDub never
    locks onto a bystander, and these same boxes are masked out on paste-back.
    """
    out: list[tuple[int, int, int, int]] = []
    for raw in frame_detections:
        box = _normalize_box(raw)
        if target_box is not None and _box_overlap_min_area(box, target_box) >= TBDUB_SAME_FACE_OVERLAP:
            continue
        x1 = max(0, box[0] - 4)
        y1 = max(0, box[1] - 4)
        x2 = min(width, box[2] + 4)
        y2 = min(height, box[3] + 4)
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    return out


def _boxcar_smooth_1d(values: Sequence[float], window: int) -> list[float]:
    n = len(values)
    if n < 3 or window <= 1:
        return [float(v) for v in values]
    half = window // 2
    out: list[float] = []
    for idx in range(n):
        acc = 0.0
        for offset in range(-half, half + 1):
            clamped = max(0, min(n - 1, idx + offset))
            acc += float(values[clamped])
        out.append(acc / (2 * half + 1))
    return out


def tbdub_crop_track(
    boxes: Sequence[tuple[int, int, int, int] | None],
    *,
    crop_scale: float = TBDUB_CROP_SCALE,
    min_size: float = 96.0,
) -> list[tuple[float, float, float]]:
    """Build a smoothed ``(cx, cy, size)`` square crop track for TBDub (from hukikae.lipsync.crop_track)."""
    valid_indices = [idx for idx, box in enumerate(boxes) if box is not None]
    if not valid_indices:
        raise ValueError("tbdub_crop_track requires at least one detected face box.")
    filled = [
        boxes[idx] if boxes[idx] is not None else boxes[min(valid_indices, key=lambda v: abs(v - idx))]
        for idx in range(len(boxes))
    ]
    raw_cx = [(b[0] + b[2]) * 0.5 for b in filled]
    raw_cy = [(b[1] + b[3]) * 0.5 for b in filled]
    raw_side = [max(b[2] - b[0], b[3] - b[1]) * float(crop_scale) for b in filled]
    smooth_cx = _boxcar_smooth_1d(raw_cx, 9)
    smooth_cy = _boxcar_smooth_1d(raw_cy, 9)
    smooth_side = [max(float(min_size), s) for s in _boxcar_smooth_1d(raw_side, 15)]
    return [
        (round(cx, 2), round(cy, 2), round(side, 2))
        for cx, cy, side in zip(smooth_cx, smooth_cy, smooth_side)
    ]


def tbdub_project_box_to_crop(
    box: Sequence[float | int],
    crop: Sequence[float],
    out_size: int = TBDUB_CROP_SIZE,
) -> tuple[int, int, int, int]:
    """Project a full-frame face box into the ``out_size x out_size`` crop coordinates."""
    cx, cy, sz = float(crop[0]), float(crop[1]), max(1.0, float(crop[2]))
    sc = float(out_size) / sz
    ox = out_size * 0.5 - cx * sc
    oy = out_size * 0.5 - cy * sc
    x1 = max(0, min(out_size - 2, int(round(float(box[0]) * sc + ox))))
    y1 = max(0, min(out_size - 2, int(round(float(box[1]) * sc + oy))))
    x2 = max(x1 + 2, min(out_size, int(round(float(box[2]) * sc + ox))))
    y2 = max(y1 + 2, min(out_size, int(round(float(box[3]) * sc + oy))))
    return (x1, y1, x2, y2)


def _tbdub_blurred_area_mask(
    other_boxes_per_frame: Sequence[Sequence[tuple[int, int, int, int]]],
    frame_index: int,
    region: tuple[int, int, int, int],
) -> Any | None:
    """Exclusion mask (1 where another face was blurred) matching hukikae.paste.blurred_area."""
    import cv2
    import numpy as np

    rx0, ry0, rx1, ry1 = region
    total = len(other_boxes_per_frame)
    boxes = [
        b
        for idx in (frame_index - 1, frame_index, frame_index + 1)
        if 0 <= idx < total
        for b in other_boxes_per_frame[idx]
    ]
    if not boxes:
        return None
    hard = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)
    soft = np.zeros_like(hard)
    feather = 0.0
    for x1, y1, x2, y2 in boxes:
        margin = max(6, int(TBDUB_BLUR_MARGIN * (x2 - x1)))
        feather = max(feather, margin * 0.5)
        for arr, grow in ((hard, margin), (soft, 2 * margin)):
            a0 = max(0, x1 - grow - rx0)
            b0 = max(0, y1 - grow - ry0)
            a1 = min(rx1 - rx0, x2 + grow - rx0)
            b1 = min(ry1 - ry0, y2 + grow - ry0)
            if a1 > a0 and b1 > b0:
                arr[b0:b1, a0:a1] = 1.0
    if not soft.any():
        return None
    return np.maximum(hard, cv2.GaussianBlur(soft, (0, 0), feather))


def _tbdub_make_pingpong_indices(n: int, target_length: int) -> list[int]:
    """Repeat a finite source sequence forward and backward (matches upstream video_utils.make_pingpong_indices)."""
    if n < 1:
        raise ValueError("num_frames must be >= 1")
    if target_length <= n:
        return list(range(target_length))
    if n == 1:
        return [0] * target_length
    period = 2 * (n - 1)
    return [rem if rem < n else period - rem for rem in (idx % period for idx in range(target_length))]


def _prepare_tbdub_audio_samples(audio_path: Path, dst_count: int) -> Any:
    """Return 16 kHz mono float32 samples matching ``dst_count`` 25fps frames, peak-normalized when audible."""
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    samples, sr = sf.read(str(audio_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if int(sr) != TBDUB_AUDIO_RATE:
        divisor = math.gcd(int(sr), TBDUB_AUDIO_RATE)
        samples = resample_poly(samples, TBDUB_AUDIO_RATE // divisor, int(sr) // divisor).astype(np.float32)
    target_samples = max(1, int(dst_count)) * (TBDUB_AUDIO_RATE // TBDUB_FPS)
    if len(samples) < target_samples:
        samples = np.pad(samples, (0, target_samples - len(samples)), mode="constant")
    else:
        samples = samples[:target_samples]
    peak = float(np.abs(samples).max(initial=0.0))
    if peak >= 0.01:
        samples = (samples * (0.9 / peak)).astype(np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _prepare_tbdub_audio(audio_path: Path, dst_count: int, output_wav: Path) -> Path:
    """Write 16 kHz mono WAV matching ``dst_count`` 25fps frames, peak-normalized when audible."""
    import soundfile as sf

    samples = _prepare_tbdub_audio_samples(audio_path, dst_count)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), samples, TBDUB_AUDIO_RATE, subtype="PCM_16")
    return output_wav


def _extract_tbdub_hubert_features(pipeline: Any, audio_samples: Any) -> Any | None:
    """Compute HuBERT features in memory (no temp WAV, no ffmpeg subprocess, no ~/.cache disk leak)."""
    processor = getattr(pipeline, "hubert_processor", None)
    if processor is None or not hasattr(processor, "_extract_features"):
        return None
    from diffsynth.thirdparties.utils import pad_with_fadeout_silence

    pad_samples = int(round(processor.num_frames / processor.vid_fps * processor.sample_rate))
    padded = pad_with_fadeout_silence(audio_samples, len(audio_samples) + pad_samples, sr=processor.sample_rate)
    return processor._extract_features(padded)


def _tbdub_as_rgb_array(frames: Any) -> Any:
    """Normalize a ``(T, H, W, 3)`` uint8 array or list of PIL images into a contiguous uint8 RGB array."""
    import numpy as np

    if isinstance(frames, np.ndarray) and frames.ndim == 4 and frames.dtype == np.uint8:
        return frames
    if not frames:
        return np.empty((0, 0, 0, 3), dtype=np.uint8)
    return np.stack([np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in frames], axis=0)


def _tbdub_vae_to_rgb_array(decoded: Any, pipeline: Any) -> Any:
    """Convert Wan2.2 VAE output tensor to ``(T, H, W, 3)`` uint8 RGB in one GPU-to-CPU transfer."""
    import numpy as np
    import torch

    tensor_cls = getattr(torch, "Tensor", None)
    if tensor_cls is not None and isinstance(decoded, tensor_cls):
        if decoded.ndim == 5:
            # (B, C, T, H, W) -> (T, H, W, C)
            frames = decoded.mean(dim=0).permute(1, 2, 3, 0)
        elif decoded.ndim == 4:
            frames = decoded.permute(1, 2, 3, 0)
        else:
            frames = decoded
        rgb = ((frames.float() + 1.0) * 127.5).clamp_(0.0, 255.0).to(torch.uint8)
        return np.ascontiguousarray(rgb.cpu().numpy())
    return _tbdub_as_rgb_array(pipeline.vae_output_to_video(decoded))


def _tbdub_color_correct_lab_np(generated_rgb: Any, reference_rgb: Any, strength: float = 1.0) -> Any:
    """Fast multi-threaded OpenCV CIE Lab per-frame statistics match (~10x+ faster than skimage)."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import numpy as np

    if strength <= 0.0:
        return generated_rgb
    count = min(len(generated_rgb), len(reference_rgb))
    out = np.empty((count, *generated_rgb.shape[1:]), dtype=np.uint8)
    inv255 = np.float32(1.0 / 255.0)

    def _process_range(start: int, stop: int) -> None:
        for idx in range(start, stop):
            gen_f = generated_rgb[idx].astype(np.float32) * inv255
            ref_f = reference_rgb[idx].astype(np.float32) * inv255
            gen_lab = cv2.cvtColor(gen_f, cv2.COLOR_RGB2LAB)
            ref_lab = cv2.cvtColor(ref_f, cv2.COLOR_RGB2LAB)
            for ch in range(3):
                g = gen_lab[:, :, ch]
                r = ref_lab[:, :, ch]
                mean_g, std_g = float(g.mean()), float(g.std())
                mean_r, std_r = float(r.mean()), float(r.std())
                if std_g < 1e-6:
                    gen_lab[:, :, ch] = mean_r
                else:
                    gen_lab[:, :, ch] = (g - mean_g) * (std_r / std_g) + mean_r
            corr_rgb = np.clip(cv2.cvtColor(gen_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
            if strength < 1.0:
                corr_rgb = np.clip((1.0 - strength) * gen_f + strength * corr_rgb, 0.0, 1.0)
            out[idx] = (corr_rgb * 255.0 + 0.5).astype(np.uint8)

    workers = min(8, os.cpu_count() or 1)
    if count >= 16 and workers > 1:
        chunk = (count + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_range, s, min(count, s + chunk)) for s in range(0, count, chunk)]
            for fut in futs:
                fut.result()
    else:
        _process_range(0, count)
    return out


def _tbdub_blurred_border_mask(
    height: int,
    width: int,
    edge_up: int,
    edge_down: int,
    edge_left: int,
    edge_right: int,
    blur_kernel_size: int,
) -> Any:
    """Build a feathered border blend mask matching upstream ``video_utils.build_blurred_border_mask``."""
    import cv2
    import numpy as np

    max_edge = max(1, min(height, width) // 2 - 1)
    k = max(1, min(int(blur_kernel_size), max_edge))
    if k % 2 == 0:
        k = k + 1 if k < max_edge else k - 1
    k = max(1, k)
    mask = np.ones((height, width), dtype=np.float32)
    mask[edge_up:height - edge_down, edge_left:width - edge_right] = 0.0
    mask = cv2.blur(mask, (k, k))
    mask = cv2.blur(mask, (k, k))
    return mask[:, :, np.newaxis]


def _tbdub_blend_and_paste_bgr(
    generated_rgb: Any,
    reference_rgb: Any,
    raw_rgb: Any,
    bboxes: Sequence[Sequence[int]],
    *,
    replace_border_latents_width: int = 1,
) -> list[Any]:
    """Blend inner border, paste into raw 512x512 crop, and return BGR frames with cached masks."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import numpy as np

    count = min(len(generated_rgb), len(reference_rgb), len(raw_rgb), len(bboxes))
    if count <= 0:
        return []
    gh, gw = generated_rgb.shape[1:3]
    pixel_margin = max(0, int(replace_border_latents_width) * 16)
    inner_mask = _tbdub_blurred_border_mask(gh, gw, pixel_margin, pixel_margin, pixel_margin, pixel_margin, 33)
    inv_inner_mask = 1.0 - inner_mask

    # Precompute all distinct edge masks once so worker threads read a read-only cache.
    rh, rw = raw_rgb.shape[1:3]
    edge_mask_cache: dict[tuple[int, int, bool, bool, bool, bool], tuple[Any, Any]] = {}
    parsed_boxes: list[tuple[int, int, int, int, tuple[int, int, bool, bool, bool, bool]]] = []
    for idx in range(count):
        x1, y1, x2, y2 = (int(v) for v in bboxes[idx])
        bw, bh = x2 - x1, y2 - y1
        key = (bw, bh, y1 == 0, y2 >= rh, x1 == 0, x2 >= rw)
        parsed_boxes.append((x1, y1, x2, y2, key))
        if bw > 0 and bh > 0 and key not in edge_mask_cache:
            margin = max(0, min(8, min(bh, bw) // 2 - 1))
            emask = _tbdub_blurred_border_mask(
                bh,
                bw,
                0 if key[2] else margin,
                0 if key[3] else margin,
                0 if key[4] else margin,
                0 if key[5] else margin,
                17,
            )
            edge_mask_cache[key] = (emask, 1.0 - emask)

    out_bgr: list[Any] = [None] * count

    def _process_range(start: int, stop: int) -> None:
        for idx in range(start, stop):
            gen_f = generated_rgb[idx].astype(np.float32)
            ref_f = reference_rgb[idx].astype(np.float32)
            blended_crop = np.clip(gen_f * inv_inner_mask + ref_f * inner_mask, 0.0, 255.0).astype(np.uint8)

            canvas = raw_rgb[idx].copy()
            x1, y1, x2, y2, key = parsed_boxes[idx]
            bw, bh = key[0], key[1]
            if bw > 0 and bh > 0:
                resized = (
                    blended_crop
                    if (bw == gw and bh == gh)
                    else cv2.resize(blended_crop, (bw, bh), interpolation=cv2.INTER_LINEAR)
                )
                emask, inv_emask = edge_mask_cache[key]
                orig_region = canvas[y1:y2, x1:x2].astype(np.float32)
                pasted = np.clip(
                    resized.astype(np.float32) * inv_emask + orig_region * emask, 0.0, 255.0
                ).astype(np.uint8)
                canvas[y1:y2, x1:x2] = pasted
            out_bgr[idx] = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    workers = min(8, os.cpu_count() or 1)
    if count >= 16 and workers > 1:
        chunk = (count + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_range, s, min(count, s + chunk)) for s in range(0, count, chunk)]
            for fut in futs:
                fut.result()
    else:
        _process_range(0, count)
    return out_bgr


# ---------------------------------------------------------------------------
# Runtime & upstream helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _allow_unsafe_torch_load():
    """PyTorch >=2.6 defaults weights_only=True; upstream checkpoints need weights_only=False."""
    import torch

    original = torch.load

    def compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = compat_load
    try:
        yield
    finally:
        torch.load = original


@contextlib.contextmanager
def _cwd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _src_root() -> Path | None:
    configured = os.environ.get("H3_LIP_SYNC_SRC_DIR")
    if configured:
        return Path(configured)
    venv = Path(sys.executable).resolve().parent.parent
    candidate = venv.with_name(venv.name + "-src")
    return candidate if candidate.is_dir() else None


def _ensure_src_on_path() -> Path | None:
    root = _src_root()
    if root is None:
        return None
    for name in ("tbdub", "latentsync", "musetalk"):
        pkg = root / name
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    return root


def _ensure_modelscope_shim() -> None:
    """TBDub's diffsynth loader imports modelscope at module load even for local checkpoints."""
    if "modelscope" in sys.modules:
        return
    stub = types.ModuleType("modelscope")

    def _disabled_snapshot_download(*_args, **_kwargs):
        raise RuntimeError("ModelScope downloads are disabled; TBDub loads local Hugging Face weights.")

    stub.snapshot_download = _disabled_snapshot_download
    sys.modules["modelscope"] = stub


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _download_url_atomic(url: str, destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=destination.name + ".", dir=str(destination.parent))
    os.close(fd)
    try:
        urllib.request.urlretrieve(url, tmp_name)
        os.replace(tmp_name, destination)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return destination


def _read_video_frames(video_path: Path) -> tuple[list[Any], float]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video slice: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Video slice contains no frames: {video_path}")
    return frames, fps


def _write_cfr_mp4(frames_bgr: Sequence[Any], output_path: Path, fps: float) -> Path:
    if not frames_bgr:
        raise RuntimeError("No frames to encode")
    h, w = frames_bgr[0].shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{float(fps):.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        for frame in frames_bgr:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if code != 0 or not output_path.is_file():
        raise RuntimeError(f"ffmpeg failed encoding lip-sync window: {stderr.strip()}")
    return output_path


def _detect_faces_per_frame(
    frames_bgr: Sequence[Any],
    *,
    get_analyzer=None,
    mp_detector=None,
) -> list[list[tuple[int, int, int, int]]]:
    import cv2

    h, w = frames_bgr[0].shape[:2]
    detections: list[list[tuple[int, int, int, int]]] = [[] for _ in frames_bgr]
    try:
        if mp_detector is not None:
            detector = mp_detector
            cm = contextlib.nullcontext(detector)
        else:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                cm = mp.solutions.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=0.35
                )
            else:
                cm = None
        if cm is not None:
            with cm as detector:
                for idx, frame in enumerate(frames_bgr):
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detector.process(rgb)
                    for det in (result.detections or ()):
                        rel = det.location_data.relative_bounding_box
                        x1 = max(0, int(round(rel.xmin * w)))
                        y1 = max(0, int(round(rel.ymin * h)))
                        x2 = min(w, int(round((rel.xmin + rel.width) * w)))
                        y2 = min(h, int(round((rel.ymin + rel.height) * h)))
                        if x2 > x1 + 4 and y2 > y1 + 4:
                            detections[idx].append((x1, y1, x2, y2))
            if all(detections):
                return detections
    except Exception:
        pass

    missing = [idx for idx, boxes in enumerate(detections) if not boxes]
    if not missing:
        return detections

    try:
        if get_analyzer is not None:
            analyzer = get_analyzer()
        else:
            from insightface.app import FaceAnalysis

            analyzer = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection"],
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            analyzer.prepare(ctx_id=0, det_size=(640, 640))
        for idx in missing:
            for face in analyzer.get(frames_bgr[idx]):
                x1, y1, x2, y2 = (int(round(float(v))) for v in face.bbox[:4])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 + 4 and y2 > y1 + 4:
                    detections[idx].append((x1, y1, x2, y2))
    except Exception:
        if not any(detections):
            raise
    return detections


def _smooth_boxes(boxes: Sequence[tuple[int, int, int, int] | None], width: int, height: int) -> list[tuple[int, int, int, int] | None]:
    """Smooth box centers/sizes with a 5-frame boxcar over valid detections."""
    valid_indices = [idx for idx, box in enumerate(boxes) if box is not None]
    if not valid_indices:
        return list(boxes)
    out: list[tuple[int, int, int, int] | None] = [None] * len(boxes)
    for idx in valid_indices:
        neighbors = [boxes[j] for j in range(max(0, idx - 2), min(len(boxes), idx + 3)) if boxes[j] is not None]
        x1 = max(0, min(width - 2, round(sum(b[0] for b in neighbors) / len(neighbors))))
        y1 = max(0, min(height - 2, round(sum(b[1] for b in neighbors) / len(neighbors))))
        x2 = max(x1 + 2, min(width, round(sum(b[2] for b in neighbors) / len(neighbors))))
        y2 = max(y1 + 2, min(height, round(sum(b[3] for b in neighbors) / len(neighbors))))
        out[idx] = (x1, y1, x2, y2)
    return out


def _feathered_lower_face_mask(height: int, width: int, box: tuple[int, int, int, int], feather: int) -> Any:
    import cv2
    import numpy as np

    x1, y1, x2, y2 = box
    bw, bh = max(2, x2 - x1), max(2, y2 - y1)
    mask = np.zeros((height, width), dtype=np.float32)
    cx = int(round(x1 + 0.5 * bw))
    cy = int(round(y1 + 0.72 * bh))
    rx = max(2, int(round(0.46 * bw)))
    ry = max(2, int(round(0.32 * bh)))
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
    k = max(3, (int(feather) * 2 + 1) | 1)
    return cv2.GaussianBlur(mask, (k, k), 0)[..., None]


def _blend_frame(original: Any, rendered: Any, mask: Any, opacity: float) -> Any:
    import numpy as np

    if opacity <= 0.0:
        return original
    alpha = np.clip(mask * float(opacity), 0.0, 1.0)
    blended = rendered.astype(np.float32) * alpha + original.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _call_with_supported_kwargs(fn, **kwargs):
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    filtered = {key: value for key, value in kwargs.items() if key in params}
    return fn(**filtered)


def _latentsync_face_crop(frame, box):
    import numpy as np

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    margin = max(x2 - x1, y2 - y1) // 4
    left, top = max(0, x1 - margin), max(0, y1 - margin)
    right, bottom = min(width, x2 + margin), min(height, y2 + margin)
    if right <= left or bottom <= top:
        return None
    crop = np.ascontiguousarray(frame[top:bottom, left:right])
    return crop, left, top


def _latentsync_mesh_alignment(processor, mesh, frame, tracked_crop):
    """Align a tracked face that LatentSync's detector rejected."""
    import cv2
    import numpy as np
    import torch

    crop, left, top = tracked_crop
    height, width = crop.shape[:2]
    faces = mesh.process(crop).multi_face_landmarks
    if not faces:
        return None
    points = faces[0].landmark
    # LatentSync anchors its affine transform at the eyebrow centers and nose.
    anchors = []
    for ids in ((63, 66, 70, 105, 107), (293, 296, 300, 334, 336), (1, 4, 5)):
        x = sum(points[i].x for i in ids) / len(ids)
        y = sum(points[i].y for i in ids) / len(ids)
        anchors.append((left + x * width, top + y * height))
    landmarks = np.asarray(anchors)
    if not np.isfinite(landmarks).all() or np.linalg.norm(landmarks[0] - landmarks[1]) < 2:
        return None
    face, matrix = processor.restorer.align_warp_face(frame.copy(), landmarks, smooth=True)
    h, w = face.shape[:2]
    aligned = cv2.resize(face, (processor.resolution, processor.resolution), interpolation=cv2.INTER_LANCZOS4)
    return torch.from_numpy(aligned).permute(2, 0, 1), (0, 0, w, h), matrix


def _latentsync_native_alignment(processor, frame, tracked_crop):
    """Restrict upstream detection to the selected face and align in ROI coordinates."""
    crop, left, top = tracked_crop
    detector = processor.face_detector

    def detect(_frame):
        box, landmarks = detector(crop)
        if box is None:
            return None, None
        x1, y1, x2, y2 = box
        return (x1 + left, y1 + top, x2 + left, y2 + top), landmarks + (left, top)

    processor.face_detector = detect
    try:
        return processor.affine_transform(frame)
    finally:
        processor.face_detector = detector


@contextlib.contextmanager
def _latentsync_alignment(pipeline, target_boxes, progress):
    """Give the denoiser a continuous sequence while retaining the missed frame indices."""
    original = pipeline.affine_transform_video
    missed = set()

    def align(video_frames):
        import torch

        fits = {}
        mesh = None
        processor = pipeline.image_processor
        with contextlib.ExitStack() as resources:
            for idx, (frame, box) in enumerate(zip(video_frames, target_boxes)):
                if box is None:
                    continue
                tracked_crop = _latentsync_face_crop(frame, box)
                if tracked_crop is None:
                    continue
                try:
                    fits[idx] = _latentsync_native_alignment(processor, frame, tracked_crop)
                    continue
                except RuntimeError as exc:
                    if str(exc).rstrip(".").lower() != "face not detected":
                        raise
                if mesh is None:
                    from mediapipe import solutions

                    mesh = resources.enter_context(solutions.face_mesh.FaceMesh(
                        static_image_mode=True, max_num_faces=1, min_detection_confidence=0.35,
                    ))
                fallback = _latentsync_mesh_alignment(processor, mesh, frame, tracked_crop)
                if fallback is not None:
                    fits[idx] = fallback
        if not fits:
            raise RuntimeError("No face detected for LatentSync alignment in this window.")
        missed.update(set(range(len(video_frames))) - fits.keys())
        if missed:
            progress(f"LatentSync is keeping {len(missed)} unaligned frame(s) unchanged")
        # Nearest aligned faces supply temporal context only. The final blend omits these frames.
        aligned = [fits[idx] if idx in fits else fits[min(fits, key=lambda valid: abs(valid - idx))]
                   for idx in range(len(video_frames))]
        faces, boxes, matrices = zip(*aligned)
        return torch.stack(faces), list(boxes), list(matrices)

    pipeline.affine_transform_video = align
    try:
        yield missed
    finally:
        pipeline.affine_transform_video = original


# ---------------------------------------------------------------------------
# Lazy weight downloads
# ---------------------------------------------------------------------------


def _ensure_musetalk_weights(root: Path, progress) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download

    base = root / "musetalk_v15"
    models_dir = base / "models"
    unet_dir = models_dir / "musetalkV15"
    if not (unet_dir / "unet.pth").is_file() or not (unet_dir / "musetalk.json").is_file():
        progress("Downloading MuseTalk 1.5 weights")
        hf_hub_download(MUSETALK_REPO_ID, "musetalkV15/musetalk.json", local_dir=str(models_dir))
        hf_hub_download(MUSETALK_REPO_ID, "musetalkV15/unet.pth", local_dir=str(models_dir))

    vae_dir = models_dir / "sd-vae-ft-mse"
    if not (vae_dir / "config.json").is_file():
        progress("Downloading SD-VAE weights for MuseTalk 1.5")
        snapshot_download(
            SD_VAE_REPO_ID,
            local_dir=str(vae_dir),
            allow_patterns=["*.json", "*.safetensors", "*.bin"],
        )

    whisper_dir = models_dir / "whisper"
    if not (whisper_dir / "config.json").is_file():
        progress("Downloading Whisper-tiny weights for MuseTalk 1.5")
        snapshot_download(
            WHISPER_TINY_REPO_ID,
            local_dir=str(whisper_dir),
            allow_patterns=["*.json", "*.safetensors", "*.bin"],
        )

    biset_dir = models_dir / "face-parse-bisent"
    if not (biset_dir / "79999_iter.pth").is_file():
        progress("Downloading BiSeNet face-parsing weights")
        hf_hub_download(MUSETALK_BISET_REPO_ID, "79999_iter.pth", local_dir=str(biset_dir))
    if not (biset_dir / "resnet18-5c106cde.pth").is_file():
        progress("Downloading ResNet-18 backbone weights")
        _download_url_atomic(MUSETALK_RESNET_URL, biset_dir / "resnet18-5c106cde.pth")
    return base


def _ensure_latentsync_weights(root: Path, progress) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download

    base = root / "latentsync_16"
    if not (base / "latentsync_unet.pt").is_file():
        progress("Downloading LatentSync 1.6 U-Net weights")
        hf_hub_download(LATENTSYNC_REPO_ID, "latentsync_unet.pt", local_dir=str(base))
    if not (base / "whisper" / "tiny.pt").is_file():
        progress("Downloading LatentSync Whisper weights")
        hf_hub_download(LATENTSYNC_REPO_ID, "whisper/tiny.pt", local_dir=str(base))
    vae_dir = base / "sd-vae-ft-mse"
    if not (vae_dir / "config.json").is_file():
        progress("Downloading SD-VAE weights for LatentSync 1.6")
        snapshot_download(
            SD_VAE_REPO_ID,
            local_dir=str(vae_dir),
            allow_patterns=["*.json", "*.safetensors", "*.bin"],
        )
    return base


def _ensure_tbdub_weights(root: Path, mode: str, progress) -> Path:
    from huggingface_hub import hf_hub_download

    normalized_mode = "teacher" if str(mode).strip().lower() == "teacher" else "student"
    base = root / "tbdub"
    base.mkdir(parents=True, exist_ok=True)

    for filename in ("config.json", "null_prompt_emb.pt"):
        if not (base / filename).is_file():
            progress("Downloading TBDub configuration and prompt embedding")
            hf_hub_download(TBDUB_REPO_ID, filename, local_dir=str(base))

    dit_name = f"tbdub_{normalized_mode}.safetensors"
    if not (base / dit_name).is_file():
        label = "Teacher (30-step)" if normalized_mode == "teacher" else "Student (2-step)"
        progress(f"Downloading TBDub {label} checkpoint (~12.6 GB)")
        hf_hub_download(TBDUB_REPO_ID, dit_name, local_dir=str(base))

    if not (base / "Wan2.2_VAE.safetensors").is_file():
        progress("Downloading Wan2.2 VAE weights for TBDub")
        hf_hub_download(TBDUB_VAE_REPO_ID, "Wan2.2_VAE.safetensors", local_dir=str(base))

    hubert_dir = base / "hubert-large-ll60k"
    hubert_files = ("config.json", "preprocessor_config.json", "pytorch_model.bin")
    if any(not (hubert_dir / name).is_file() for name in hubert_files):
        progress("Downloading HuBERT Large weights for TBDub")
        for name in hubert_files:
            if not (hubert_dir / name).is_file():
                hf_hub_download(TBDUB_HUBERT_REPO_ID, name, local_dir=str(hubert_dir))

    landmarker = base / "face_landmarker.task"
    if not landmarker.is_file() or landmarker.stat().st_size == 0:
        progress("Downloading MediaPipe Face Landmarker bundle for TBDub")
        _download_url_atomic(TBDUB_LANDMARKER_URL, landmarker)
        if _sha256_file(landmarker) != TBDUB_LANDMARKER_SHA256:
            landmarker.unlink(missing_ok=True)
            raise RuntimeError("Downloaded face_landmarker.task failed SHA-256 verification.")

    return base


def _read_tbdub_rgb(stream, count: int):
    """Read one packed RGB crop at a time from the isolated worker's binary stdin."""
    import numpy as np

    size = TBDUB_CROP_SIZE
    for index in range(count):
        data = stream.read(size * size * 3)
        if len(data) != size * size * 3:
            raise RuntimeError(f"Incomplete TBDub crop {index + 1}/{count}.")
        yield np.frombuffer(data, dtype=np.uint8).reshape(size, size, 3)


def _tbdub_landmark_box(detections, tracked):
    """Prefer a detection overlapping the speaker over a more confident bystander."""
    best = tracked
    best_rank = None
    size = TBDUB_CROP_SIZE
    for detection in detections:
        rel = detection.location_data.relative_bounding_box
        x, y = int(rel.xmin * size), int(rel.ymin * size)
        box = (x, y, x + int(rel.width * size), y + int(rel.height * size))
        overlap = _box_iou(box, tracked) if tracked is not None else 1.0
        rank = (overlap, detection.score[0])
        if overlap > 0 and (best_rank is None or rank > best_rank):
            best, best_rank = box, rank
    return best


def _tbdub_fallback_bboxes_from_boxes(
    fallback_boxes: Sequence[Sequence[int | float] | None],
    size: int = TBDUB_CROP_SIZE,
) -> list[list[float]] | None:
    """Synthesize smoothed 1.45x square crop boxes from tracked boxes when FaceLandmarker misses all frames."""
    valid = [idx for idx, box in enumerate(fallback_boxes) if box is not None]
    if not valid:
        return None
    filled = [
        fallback_boxes[idx]
        if fallback_boxes[idx] is not None
        else fallback_boxes[min(valid, key=lambda v: abs(v - idx))]
        for idx in range(len(fallback_boxes))
    ]
    out: list[list[float]] = []
    for box in filled:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        side = min(float(size), max(16.0, max(x2 - x1, y2 - y1) * 1.45))
        nx1 = cx - side * 0.5
        ny1 = cy - side * 0.5
        nx2 = nx1 + side
        ny2 = ny1 + side
        if nx1 < 0.0:
            nx1, nx2 = 0.0, min(side, float(size))
        if nx2 > float(size):
            nx2, nx1 = float(size), max(0.0, float(size) - side)
        if ny1 < 0.0:
            ny1, ny2 = 0.0, min(side, float(size))
        if ny2 > float(size):
            ny2, ny1 = float(size), max(0.0, float(size) - side)
        out.append([nx1, ny1, nx2, ny2])
    return out


def _tbdub_preprocess_frames(
    stream,
    frame_count: int,
    fallback_boxes: Sequence[Sequence[int | float] | None],
    far,
    near,
    landmarker,
) -> dict[str, Any]:
    """Run single-pass MediaPipe detection + FaceLandmarker on ``frame_count`` packed RGB crops."""
    from types import SimpleNamespace
    import mediapipe as mp
    import numpy as np
    from preprocessing import build_face_bbox_from_landmarks, process_bbox
    from preprocessing_mediapipe import crop_detected_face

    width = height = TBDUB_CROP_SIZE

    def _to_mp_box(rect):
        fx1, fy1, fx2, fy2 = rect
        return SimpleNamespace(
            origin_x=int(fx1),
            origin_y=int(fy1),
            width=max(2, int(fx2 - fx1)),
            height=max(2, int(fy2 - fy1)),
        )

    def _detect_landmarks_for_box(pixels, rect):
        crop, matrix = crop_detected_face(pixels, _to_mp_box(rect))
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        if not res.face_landmarks:
            return None
        local = np.array(
            [(pt.x * 256, pt.y * 256, 1) for pt in res.face_landmarks[0]],
            dtype=np.float32,
        )
        return (local @ matrix.T) / TBDUB_CROP_SIZE

    landmarks: list[Any] = []
    for index, pixels in enumerate(_read_tbdub_rgb(stream, frame_count)):
        tracked = fallback_boxes[index] if index < len(fallback_boxes) else None
        points = None
        # Fast path: use our already-tracked speaker box directly, skipping redundant per-frame FaceDetection.
        if tracked is not None:
            points = _detect_landmarks_for_box(pixels, tracked)
        if points is None:
            result = far.process(pixels)
            detections = result.detections or []
            selected = _tbdub_landmark_box(detections, tracked) if detections else None
            if selected is None or (tracked is not None and selected == tracked and not detections):
                near_res = near.process(pixels)
                near_dets = near_res.detections or []
                selected = _tbdub_landmark_box(near_dets, tracked) if near_dets else tracked
            if selected is not None and selected != tracked:
                points = _detect_landmarks_for_box(pixels, selected)
        landmarks.append(points)

    valid = np.array([pts is not None for pts in landmarks], dtype=bool)
    indices = np.flatnonzero(valid)
    fallback_used = False
    if len(indices):
        stacked = np.stack([landmarks[i] for i in indices])
        interpolated = np.empty((len(landmarks), *stacked.shape[1:]), dtype=np.float32)
        x_grid = np.arange(len(landmarks))
        for pt_idx in range(stacked.shape[1]):
            for coord in range(stacked.shape[2]):
                interpolated[:, pt_idx, coord] = np.interp(x_grid, indices, stacked[:, pt_idx, coord])
        boxes = build_face_bbox_from_landmarks(interpolated, width, height)
    else:
        synth = _tbdub_fallback_bboxes_from_boxes(fallback_boxes, width)
        if synth is None or len(synth) != frame_count:
            return {"success": False, "error": "No face detected by MediaPipe FaceLandmarker in TBDub crop."}
        boxes = synth
        fallback_used = True

    boxes, case_flag = process_bbox(boxes, width, height, force_fix=False)
    return {
        "success": True,
        "frames": frame_count,
        "bboxes": np.asarray(boxes).tolist(),
        "crop_mode": int(case_flag),
        "missing_frames": np.flatnonzero(~valid).tolist(),
        "fallback_used": fallback_used,
    }


def _tbdub_preprocess_crop_in_process(
    frame_count: int,
    model_path: str,
    report_path: str,
    fallback_boxes_path: str | None = None,
) -> None:
    """Isolated CPU MediaPipe landmark pass with near-face + tracked-box fallback.

    Mirrors TaoLiveAIGC/TBDub's preprocessing_mediapipe.py subprocess isolation
    (preventing MediaPipe/CUDA native clashes) while incorporating hukikae's
    short-range near-face fallback (model_selection=0) and a final fallback to
    our tracked face box inside the 512x512 crop.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _ensure_src_on_path()
    fallback_boxes: list[list[int] | None] = []
    if fallback_boxes_path and Path(fallback_boxes_path).is_file():
        fallback_boxes = json.loads(Path(fallback_boxes_path).read_text(encoding="utf-8"))

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(Path(model_path).expanduser().resolve()),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        num_faces=1,
    )
    with (
        mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as far,
        mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as near,
        mp_vision.FaceLandmarker.create_from_options(options) as landmarker,
    ):
        report = _tbdub_preprocess_frames(sys.stdin.buffer, frame_count, fallback_boxes, far, near, landmarker)
    Path(report_path).write_text(json.dumps(report), encoding="utf-8")
    if not report.get("success"):
        raise RuntimeError(report.get("error") or "TBDub MediaPipe preprocessing failed.")


def _tbdub_preprocess_serve(model_path: str) -> None:
    """Persistent CPU-only MediaPipe landmark server: loads TFLite graphs once across windows."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _ensure_src_on_path()
    reply_stream = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(Path(model_path).expanduser().resolve()),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        num_faces=1,
    )
    try:
        with (
            mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as far,
            mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as near,
            mp_vision.FaceLandmarker.create_from_options(options) as landmarker,
        ):
            stdin = sys.stdin.buffer
            while True:
                header_line = stdin.readline()
                if not header_line:
                    break
                header = json.loads(header_line.decode("utf-8"))
                if header.get("op") == "quit":
                    break
                frame_count = int(header["frames"])
                fallback_boxes = header.get("fallback_boxes") or []
                try:
                    report = _tbdub_preprocess_frames(stdin, frame_count, fallback_boxes, far, near, landmarker)
                except Exception as exc:
                    report = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
                reply_stream.write((json.dumps(report) + "\n").encode("utf-8"))
                reply_stream.flush()
    finally:
        reply_stream.close()


class _TbdubPreprocessor:
    """Manages a persistent CPU-only MediaPipe subprocess to avoid per-window cold starts."""

    def __init__(self, landmarker_path: Path, tbdub_dir: Path):
        self.landmarker_path = Path(landmarker_path)
        self.tbdub_dir = Path(tbdub_dir)
        self._proc: subprocess.Popen | None = None

    def _start(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("GLOG_minloglevel", "2")
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        env.setdefault("ABSL_MIN_LOG_LEVEL", "2")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{self.tbdub_dir}{os.pathsep}{existing_pp}" if existing_pp else str(self.tbdub_dir)
        )
        cmd = [
            sys.executable,
            "-X",
            "faulthandler",
            str(Path(__file__).resolve()),
            "tbdub-preprocess-serve",
            "--model",
            str(self.landmarker_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
        )
        return self._proc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"op":"quit"}\n')
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
        finally:
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def run(
        self,
        crops_rgb: Any,
        fallback_boxes: Sequence[tuple[int, int, int, int] | None],
    ) -> dict[str, Any]:
        import threading

        header = json.dumps({
            "frames": len(crops_rgb),
            "fallback_boxes": [list(b) if b is not None else None for b in fallback_boxes],
        }) + "\n"
        payload = memoryview(crops_rgb).cast("B")
        timeout = max(120, len(crops_rgb) * 2)

        for attempt in range(2):
            proc = self._start()
            assert proc.stdin is not None and proc.stdout is not None
            timed_out = threading.Event()

            def _kill_on_timeout(target_proc=proc):
                timed_out.set()
                try:
                    target_proc.kill()
                except OSError:
                    pass

            timer = threading.Timer(timeout, _kill_on_timeout)
            timer.daemon = True
            timer.start()
            try:
                proc.stdin.write(header.encode("utf-8"))
                proc.stdin.write(payload)
                proc.stdin.flush()
                line = proc.stdout.readline()
            except OSError:
                line = b""
            finally:
                timer.cancel()

            if timed_out.is_set():
                self.close()
                raise RuntimeError(f"TBDub landmark alignment timed out after {timeout}s.")
            if line:
                return json.loads(line.decode("utf-8"))
            self.close()
            if attempt == 0:
                continue
        raise RuntimeError("TBDub MediaPipe preprocessor exited unexpectedly.")


def _tbdub_crop_and_resize_np(crops_rgb: Any, boxes: Sequence[Sequence[int]]) -> Any:
    """Crop each 512x512 RGB frame to its smoothed face box and resize back to 512x512."""
    import cv2
    import numpy as np

    count = len(crops_rgb)
    out = np.empty((count, TBDUB_CROP_SIZE, TBDUB_CROP_SIZE, 3), dtype=np.uint8)
    for idx in range(count):
        x1, y1, x2, y2 = (int(v) for v in boxes[idx])
        patch = crops_rgb[idx, y1:y2, x1:x2]
        if patch.shape[0] == TBDUB_CROP_SIZE and patch.shape[1] == TBDUB_CROP_SIZE:
            out[idx] = patch
        else:
            out[idx] = cv2.resize(patch, (TBDUB_CROP_SIZE, TBDUB_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    return out


def _preprocess_tbdub_crop(
    crops_rgb: Any,
    landmarker_path: Path,
    fallback_boxes: Sequence[tuple[int, int, int, int] | None],
    tbdub_dir: Path,
    *,
    preprocessor: _TbdubPreprocessor | None = None,
) -> tuple[Any, Any, list[list[int]], int]:
    """Run MediaPipe preprocessing on the 512x512 crop in an isolated CPU subprocess."""
    if preprocessor is not None:
        report = preprocessor.run(crops_rgb, fallback_boxes)
        if not report.get("success"):
            raise RuntimeError(report.get("error") or "TBDub MediaPipe preprocessing failed.")
    else:
        with tempfile.TemporaryDirectory(prefix="tbdub-mp-") as tmp_dir:
            tmp = Path(tmp_dir)
            report_path = tmp / "report.json"
            fallback_path = tmp / "fallback.json"
            fallback_path.write_text(
                json.dumps([list(b) if b is not None else None for b in fallback_boxes]),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("GLOG_minloglevel", "2")
            env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            env.setdefault("ABSL_MIN_LOG_LEVEL", "2")
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{tbdub_dir}{os.pathsep}{existing_pp}" if existing_pp else str(tbdub_dir)
            )
            cmd = [
                sys.executable,
                "-X",
                "faulthandler",
                str(Path(__file__).resolve()),
                "tbdub-preprocess",
                "--frames",
                str(len(crops_rgb)),
                "--model",
                str(landmarker_path),
                "--report",
                str(report_path),
                "--fallback-boxes",
                str(fallback_path),
            ]
            # Both processes see exactly the same pixels, without a lossy intermediate MP4.
            try:
                completed = subprocess.run(
                    cmd, env=env, input=memoryview(crops_rgb).cast("B"),
                    capture_output=True, check=False, timeout=max(120, len(crops_rgb) * 2),
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"TBDub landmark alignment timed out after {exc.timeout}s.") from exc
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
            if completed.returncode != 0 or not report.get("success"):
                detail = report.get("error") or (completed.stderr or completed.stdout or b"")[-500:].decode(errors="replace").strip()
                raise RuntimeError(detail or "TBDub MediaPipe preprocessing failed.")

    boxes = report["bboxes"]
    if len(crops_rgb) != len(boxes):
        raise RuntimeError("Video frame count changed during TBDub preprocessing.")
    ref_frames = _tbdub_crop_and_resize_np(crops_rgb, boxes)
    return crops_rgb, ref_frames, boxes, int(report.get("crop_mode", 0))


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.root = models_root(self.models_dir)
        self._models: dict[str, Any] = {}
        self._face_analyzer: Any = None
        self._mp_face_detector: Any = None
        self._tbdub_preprocessor: _TbdubPreprocessor | None = None
        self._report = None

    @property
    def loaded(self) -> list[str]:
        return sorted(self._models)

    def progress(self, message: str) -> None:
        if self._report is not None:
            self._report(message)

    def _get_face_analyzer(self) -> Any:
        if self._face_analyzer is None:
            from insightface.app import FaceAnalysis

            analyzer = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection"],
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            analyzer.prepare(ctx_id=0, det_size=(640, 640))
            self._face_analyzer = analyzer
        return self._face_analyzer

    def _get_mp_face_detector(self) -> Any | None:
        if self._mp_face_detector is None:
            try:
                import mediapipe as mp

                if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                    self._mp_face_detector = mp.solutions.face_detection.FaceDetection(
                        model_selection=1, min_detection_confidence=0.35
                    )
            except Exception:
                return None
        return self._mp_face_detector

    def _close_mp_face_detector(self) -> None:
        det = self._mp_face_detector
        self._mp_face_detector = None
        if det is not None:
            try:
                det.close()
            except Exception:
                pass

    def _get_tbdub_preprocessor(self, landmarker_path: Path, tbdub_dir: Path) -> _TbdubPreprocessor:
        if (
            self._tbdub_preprocessor is not None
            and self._tbdub_preprocessor.landmarker_path == landmarker_path
            and self._tbdub_preprocessor.tbdub_dir == tbdub_dir
        ):
            return self._tbdub_preprocessor
        if self._tbdub_preprocessor is not None:
            self._tbdub_preprocessor.close()
        self._tbdub_preprocessor = _TbdubPreprocessor(landmarker_path, tbdub_dir)
        return self._tbdub_preprocessor

    def _close_tbdub_preprocessor(self) -> None:
        if self._tbdub_preprocessor is not None:
            self._tbdub_preprocessor.close()
            self._tbdub_preprocessor = None

    def _unload(self, model: str | None) -> dict:
        if model is None:
            self._models.clear()
            self._face_analyzer = None
            self._close_mp_face_detector()
            self._close_tbdub_preprocessor()
        else:
            self._models.pop(model, None)
            if not any(k.startswith("tbdub_") for k in self._models):
                self._close_tbdub_preprocessor()
            if not self._models:
                self._face_analyzer = None
                self._close_mp_face_detector()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        return {}

    def _load_musetalk(self) -> dict[str, Any]:
        if "musetalk_v15" in self._models:
            return self._models["musetalk_v15"]
        _ensure_src_on_path()
        base = _ensure_musetalk_weights(self.root, self.progress)
        models_dir = base / "models"
        import torch
        from transformers import WhisperModel
        from musetalk.models.unet import PositionalEncoding, UNet
        from musetalk.models.vae import VAE
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.face_parsing import FaceParsing

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.progress("Loading MuseTalk 1.5 models")
        with _cwd(base), _allow_unsafe_torch_load():
            vae = _call_with_supported_kwargs(VAE, model_path=str(models_dir / "sd-vae-ft-mse"), device=str(device))
            unet = _call_with_supported_kwargs(
                UNet,
                unet_config=str(models_dir / "musetalkV15" / "musetalk.json"),
                model_path=str(models_dir / "musetalkV15" / "unet.pth"),
                use_float16=(dtype == torch.float16),
                device=device,
            )
            unet.model = unet.model.to(device=device, dtype=dtype)
            unet.model.eval()
            pe = PositionalEncoding(d_model=384).to(device=device, dtype=dtype)
            whisper = WhisperModel.from_pretrained(str(models_dir / "whisper")).to(device=device, dtype=dtype)
            whisper.eval()
            audio_processor = AudioProcessor(feature_extractor_path=str(models_dir / "whisper"))
            face_parser = _call_with_supported_kwargs(
                FaceParsing,
                resnet_path=str(models_dir / "face-parse-bisent" / "resnet18-5c106cde.pth"),
                model_path=str(models_dir / "face-parse-bisent" / "79999_iter.pth"),
                model_pth=str(models_dir / "face-parse-bisent" / "79999_iter.pth"),
                device=str(device),
            )
        bundle = {
            "base": base,
            "device": device,
            "dtype": dtype,
            "vae": vae,
            "unet": unet,
            "pe": pe,
            "whisper": whisper,
            "audio_processor": audio_processor,
            "face_parser": face_parser,
        }
        self._models["musetalk_v15"] = bundle
        return bundle

    def _load_latentsync(self) -> dict[str, Any]:
        if "latentsync_16" in self._models:
            return self._models["latentsync_16"]
        src_root = _ensure_src_on_path()
        if src_root is None or not (src_root / "latentsync").is_dir():
            raise RuntimeError("LatentSync source checkout was not found beside the lip-sync venv.")
        latentsync_dir = src_root / "latentsync"
        base = _ensure_latentsync_weights(self.root, self.progress)

        import torch
        from diffusers import AutoencoderKL, DDIMScheduler
        from omegaconf import OmegaConf
        from latentsync.models.unet import UNet3DConditionModel
        from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
        from latentsync.whisper.audio2feature import Audio2Feature

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        config = OmegaConf.load(str(latentsync_dir / "configs" / "unet" / "stage2_512.yaml"))

        self.progress("Loading LatentSync 1.6 models")
        with _cwd(latentsync_dir), _allow_unsafe_torch_load():
            scheduler = DDIMScheduler.from_pretrained(str(latentsync_dir / "configs"))
            vae = AutoencoderKL.from_pretrained(str(base / "sd-vae-ft-mse"), torch_dtype=dtype)
            vae.config.scaling_factor = 0.18215
            vae.config.shift_factor = 0
            audio_encoder = _call_with_supported_kwargs(
                Audio2Feature,
                model_path=str(base / "whisper" / "tiny.pt"),
                device=str(device),
                num_frames=int(config.data.num_frames),
                audio_feat_length=list(config.data.audio_feat_length),
            )
            unet, _ = UNet3DConditionModel.from_pretrained(
                OmegaConf.to_container(config.model),
                str(base / "latentsync_unet.pt"),
                device="cpu",
            )
            unet = unet.to(dtype=dtype)
            pipeline = LipsyncPipeline(
                vae=vae,
                audio_encoder=audio_encoder,
                unet=unet,
                scheduler=scheduler,
            ).to(device)
        bundle = {
            "latentsync_dir": latentsync_dir,
            "config": config,
            "dtype": dtype,
            "pipeline": pipeline,
        }
        self._models["latentsync_16"] = bundle
        return bundle

    @staticmethod
    def _optimize_tbdub_pipeline(pipeline: Any) -> None:
        """Apply non-invasive runtime speedups to a loaded TBDubPipeline (TF32, FP32 RoPE, fast video upload)."""
        import numpy as np
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        # Avoid O(T^2) repeated torch.cat inside Wan2.2 VideoVAE38_.decode by appending to a list once.
        try:
            vae_wrapper = getattr(pipeline, "vae", None)
            vae_model = getattr(vae_wrapper, "model", None)
            if vae_model is not None and hasattr(vae_model, "conv2") and hasattr(vae_model, "decoder"):
                from diffsynth.models.wan_video_vae import unpatchify as _vae_unpatchify

                def _fast_vae_decode(z, scale, _m=vae_model):
                    _m.clear_cache()
                    if isinstance(scale[0], torch.Tensor):
                        scale = [s.to(dtype=z.dtype, device=z.device) for s in scale]
                        z = z / scale[1].view(1, _m.z_dim, 1, 1, 1) + scale[0].view(1, _m.z_dim, 1, 1, 1)
                    else:
                        scale = scale.to(dtype=z.dtype, device=z.device)
                        z = z / scale[1] + scale[0]
                    iter_ = z.shape[2]
                    x = _m.conv2(z)
                    chunks = []
                    for i in range(iter_):
                        _m._conv_idx = [0]
                        if i == 0:
                            out_, _m._feat_map, _m._conv_idx = _m.decoder(
                                x[:, :, i : i + 1, :, :],
                                feat_cache=_m._feat_map,
                                feat_idx=_m._conv_idx,
                                first_chunk=True,
                            )
                        else:
                            out_, _m._feat_map, _m._conv_idx = _m.decoder(
                                x[:, :, i : i + 1, :, :],
                                feat_cache=_m._feat_map,
                                feat_idx=_m._conv_idx,
                            )
                        chunks.append(out_)
                    out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
                    del chunks
                    out = _vae_unpatchify(out, patch_size=2)
                    _m.clear_cache()
                    return out

                vae_model.decode = _fast_vae_decode
        except Exception:
            pass

        # Replace FP64 complex128 RoPE with FP32 complex64 (avoids 1/64th FP64 stall on RTX/L40S GPUs).
        try:
            from diffsynth.models import tbdub_dit

            def _fast_rope_apply(x, freqs, num_heads):
                b, s, _ = x.shape
                x_heads = x.reshape(b, s, num_heads, -1)
                x_complex = torch.view_as_complex(x_heads.float().reshape(b, s, num_heads, -1, 2))
                f_c64 = freqs if freqs.dtype == torch.complex64 else freqs.to(torch.complex64)
                x_out = torch.view_as_real(x_complex * f_c64).flatten(2)
                return x_out.to(x.dtype)

            tbdub_dit.rope_apply = _fast_rope_apply
            dit = getattr(pipeline, "dit", None)
            if dit is not None and hasattr(dit, "freqs") and isinstance(dit.freqs, tuple):
                dit.freqs = tuple(t.to(torch.complex64) for t in dit.freqs)
        except Exception:
            pass

        # Vectorize preprocess_video: 1 uint8->GPU transfer instead of 77 per-frame PIL->float32->GPU copies.
        orig_preprocess_video = getattr(pipeline, "preprocess_video", None)
        if callable(orig_preprocess_video):
            def _fast_preprocess_video(
                video,
                torch_dtype=None,
                device=None,
                pattern="B C T H W",
                min_value=-1,
                max_value=1,
            ):
                if pattern != "B C T H W":
                    return orig_preprocess_video(
                        video,
                        torch_dtype=torch_dtype,
                        device=device,
                        pattern=pattern,
                        min_value=min_value,
                        max_value=max_value,
                    )
                if isinstance(video, np.ndarray) and video.ndim == 4:
                    arr = video
                elif isinstance(video, (list, tuple)) and video and isinstance(video[0], np.ndarray):
                    arr = np.stack(video, axis=0)
                else:
                    arr = np.stack([np.asarray(img.convert("RGB"), dtype=np.uint8) for img in video], axis=0)
                t = torch.from_numpy(np.ascontiguousarray(arr)).to(
                    device=device or pipeline.device, non_blocking=True,
                )
                t = t.to(dtype=torch_dtype or pipeline.torch_dtype)
                t = t * ((max_value - min_value) / 255.0) + min_value
                return t.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

            pipeline.preprocess_video = _fast_preprocess_video

    def _load_tbdub(self, mode: str, *, force_cpu_offload: bool | None = None) -> dict[str, Any]:
        normalized_mode = "teacher" if str(mode).strip().lower() == "teacher" else "student"
        model_key = f"tbdub_{normalized_mode}"
        if model_key in self._models:
            existing_bundle = self._models[model_key]
            if force_cpu_offload is None or existing_bundle.get("cpu_offload") == force_cpu_offload:
                return existing_bundle
            self._unload(model_key)
        # Never keep both 12.6 GB TBDub variants loaded simultaneously.
        for existing in list(self._models):
            if existing.startswith("tbdub_") and existing != model_key:
                self._unload(existing)

        src_root = _ensure_src_on_path()
        if src_root is None or not (src_root / "tbdub").is_dir():
            raise RuntimeError("TBDub source checkout was not found beside the lip-sync venv.")
        tbdub_dir = src_root / "tbdub"
        base = _ensure_tbdub_weights(self.root, normalized_mode, self.progress)

        _ensure_modelscope_shim()
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env_offload = os.environ.get("H3_TBDUB_CPU_OFFLOAD", "").strip().lower()
        needed_gib = 26.0 if normalized_mode == "student" else 38.0
        if force_cpu_offload is not None:
            cpu_offload = bool(force_cpu_offload)
        elif env_offload in ("1", "true", "yes"):
            cpu_offload = True
        elif env_offload in ("0", "false", "no"):
            cpu_offload = False
        elif torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
            cpu_offload = (free_bytes / float(1024 ** 3)) < needed_gib
        else:
            cpu_offload = False

        # Release InsightFace ONNX CUDA session before loading TBDub when VRAM is tight.
        if self._face_analyzer is not None and torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(0)
            if (free_bytes / float(1024 ** 3)) < needed_gib:
                self._face_analyzer = None
                gc.collect()
                torch.cuda.empty_cache()

        label = "Teacher (30-step)" if normalized_mode == "teacher" else "Student (2-step)"
        mode_note = " with CPU offload" if cpu_offload else ""
        self.progress(f"Loading TBDub {label} models{mode_note}")

        with _cwd(tbdub_dir):
            import inference as tbdub_inference

            argv = [
                "--video",
                str(base / "config.json"),
                "--audio",
                str(base / "config.json"),
                "--inference-mode",
                normalized_mode,
                "--checkpoint-dir",
                str(base),
                "--device",
                device,
                "--cpu-offload" if cpu_offload else "--no-cpu-offload",
            ]
            args = tbdub_inference.parse_args(argv)
            pipeline, prompt_embedding = tbdub_inference.build_pipeline(args)
            self._optimize_tbdub_pipeline(pipeline)

        bundle = {
            "mode": normalized_mode,
            "base": base,
            "tbdub_dir": tbdub_dir,
            "pipeline": pipeline,
            "prompt_embedding": prompt_embedding,
            "cpu_offload": cpu_offload,
            "args": args,
        }
        self._models[model_key] = bundle
        return bundle

    def _render_musetalk(self, request: dict) -> dict:
        import cv2
        import numpy as np
        import torch
        from musetalk.utils.blending import get_image_blending, get_image_prepare_material

        video_path = Path(request["video_path"])
        audio_path = Path(request["audio_path"])
        output_path = Path(request["output_path"])
        fps = float(request.get("fps", 24))
        active_start = int(request.get("active_start_frame", 0))
        active_end = int(request.get("active_end_frame", -1))
        face_target = request.get("face_target")
        feather = int(request.get("feather", 6))
        bbox_shift = int(request.get("bbox_shift", 0))

        frames_bgr, _ = _read_video_frames(video_path)
        height, width = frames_bgr[0].shape[:2]
        detections = _detect_faces_per_frame(frames_bgr, get_analyzer=self._get_face_analyzer)
        boxes = _smooth_boxes(select_target_face(detections, face_target), width, height)
        if not any(box is not None for box in boxes):
            raise RuntimeError("No detected face in lip-sync window.")

        bundle = self._load_musetalk()
        device, dtype = bundle["device"], bundle["dtype"]
        vae, unet, pe = bundle["vae"], bundle["unet"], bundle["pe"]
        whisper, audio_processor, face_parser = bundle["whisper"], bundle["audio_processor"], bundle["face_parser"]

        self.progress("Extracting Whisper audio features (MuseTalk 1.5)")
        audio_feat, librosa_len = audio_processor.get_audio_feature(str(audio_path))
        with torch.inference_mode():
            whisper_chunks = audio_processor.get_whisper_chunk(
                audio_feat, device, dtype, whisper, librosa_len, fps=fps,
            )
        if whisper_chunks is None or len(whisper_chunks) == 0:
            raise RuntimeError("No audio features extracted for MuseTalk window.")
        if len(whisper_chunks) < len(frames_bgr):
            pad = [whisper_chunks[-1]] * (len(frames_bgr) - len(whisper_chunks))
            whisper_chunks = list(whisper_chunks) + pad

        weights = temporal_opacity_weights(len(frames_bgr), active_start, active_end)
        tracked_frames = [(idx, box) for idx, box in enumerate(boxes) if box is not None and weights[idx]]
        if not tracked_frames:
            raise RuntimeError("No detected face in active lip-sync frames.")

        self.progress(f"Synthesizing {len(tracked_frames)} MuseTalk 1.5 frame(s)")
        batch_size = 8
        timesteps = torch.tensor([0], device=device)
        out_frames = [frame.copy() for frame in frames_bgr]
        with _cwd(bundle["base"]), torch.inference_mode():
            for start in range(0, len(tracked_frames), batch_size):
                latents_list = []
                audio_list = []
                prep_items = []
                for idx, tracked_box in tracked_frames[start:start + batch_size]:
                    x1, y1, x2, y2 = tracked_box
                    sy1 = max(0, min(height - 2, y1 + bbox_shift))
                    sy2 = max(sy1 + 2, min(height, y2 + bbox_shift))
                    face_box = [x1, sy1, x2, sy2]
                    crop = cv2.resize(frames_bgr[idx][sy1:sy2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                    latents_list.append(vae.get_latents_for_unet(crop))
                    audio_list.append(whisper_chunks[idx])
                    try:
                        mask, crop_box = get_image_prepare_material(
                            frames_bgr[idx], face_box, fp=face_parser, mode="jaw",
                        )
                    except Exception:
                        mask, crop_box = None, None
                    prep_items.append((idx, face_box, mask, crop_box))

                latent_batch = torch.cat(latents_list, dim=0).to(device=device, dtype=dtype)
                audio_tensor = torch.stack(
                    [a if torch.is_tensor(a) else torch.as_tensor(a) for a in audio_list]
                ).to(device=device, dtype=dtype)
                if audio_tensor.ndim == 4 and audio_tensor.shape[1] == 1:
                    audio_tensor = audio_tensor.squeeze(1)
                audio_batch = pe(audio_tensor)
                pred_latents = unet.model(latent_batch, timesteps, encoder_hidden_states=audio_batch).sample
                decoded = vae.decode_latents(pred_latents)

                for item, res_face in zip(prep_items, decoded):
                    idx, face_box, mask, crop_box = item
                    fx1, fy1, fx2, fy2 = face_box
                    opacity = weights[idx]
                    face_uint8 = np.clip(res_face, 0, 255).astype(np.uint8)
                    resized_face = cv2.resize(face_uint8, (fx2 - fx1, fy2 - fy1))
                    if mask is not None and crop_box is not None:
                        try:
                            blended = get_image_blending(
                                frames_bgr[idx].copy(), resized_face, face_box, mask, crop_box
                            )
                        except Exception:
                            pass
                        else:
                            if blended is not None:
                                if opacity < 1.0:
                                    blended = cv2.addWeighted(frames_bgr[idx], 1.0 - opacity, blended, opacity, 0.0)
                                out_frames[idx] = blended
                                continue
                    original = frames_bgr[idx][fy1:fy2, fx1:fx2]
                    lower_mask = _feathered_lower_face_mask(height, width, (fx1, fy1, fx2, fy2), feather)
                    out_frames[idx][fy1:fy2, fx1:fx2] = _blend_frame(
                        original, resized_face, lower_mask[fy1:fy2, fx1:fx2], opacity,
                    )

        _write_cfr_mp4(out_frames, output_path, fps)
        return {"output_path": str(output_path), "frames": len(out_frames)}

    def _render_latentsync(self, request: dict) -> dict:
        import cv2
        import torch

        video_path = Path(request["video_path"])
        audio_path = Path(request["audio_path"])
        output_path = Path(request["output_path"])
        src_fps = float(request.get("fps", 24))
        active_start = int(request.get("active_start_frame", 0))
        active_end = int(request.get("active_end_frame", -1))
        face_target = request.get("face_target")
        feather = int(request.get("feather", 6))
        seed = int(request.get("seed", 0))
        inference_steps = int(request.get("inference_steps", 20))
        guidance_scale = float(request.get("guidance_scale", 1.5))

        frames_24, _ = _read_video_frames(video_path)
        src_count = len(frames_24)
        height, width = frames_24[0].shape[:2]

        # LatentSync expects 25 fps (Whisper 50 Hz = 2 audio steps per video frame).
        dst_count = max(1, round(src_count * LATENTSYNC_FPS / src_fps))
        idx_24_to_25 = resample_frame_indices(src_count, dst_count)
        frames_25 = [frames_24[i] for i in idx_24_to_25]
        scaled_target = None
        if face_target is not None:
            tf = max(0, min(dst_count - 1, round(int(face_target[2]) * LATENTSYNC_FPS / src_fps)))
            scaled_target = (int(face_target[0]), int(face_target[1]), tf)

        detections_25 = _detect_faces_per_frame(frames_25, get_analyzer=self._get_face_analyzer)
        boxes_25 = _smooth_boxes(select_target_face(detections_25, scaled_target), width, height)
        valid_boxes = [box for box in boxes_25 if box is not None]
        if not valid_boxes:
            raise RuntimeError("No detected face in lip-sync window.")

        # Build a single generous ROI around the target speaker so LatentSync sees only this face.
        cx = int(round(sum((b[0] + b[2]) * 0.5 for b in valid_boxes) / len(valid_boxes)))
        cy = int(round(sum((b[1] + b[3]) * 0.5 for b in valid_boxes) / len(valid_boxes)))
        max_dim = max(max(b[2] - b[0], b[3] - b[1]) for b in valid_boxes)
        roi_half = max(128, min(max(width, height) // 2, int(round(max_dim * 1.4))))
        rx1 = max(0, cx - roi_half)
        ry1 = max(0, cy - roi_half)
        rx2 = min(width, cx + roi_half)
        ry2 = min(height, cy + roi_half)
        # Ensure even ROI dimensions for libx264 yuv420p.
        if (rx2 - rx1) % 2:
            rx2 = max(rx1 + 2, rx2 - 1)
        if (ry2 - ry1) % 2:
            ry2 = max(ry1 + 2, ry2 - 1)
        roi_boxes = [(box[0] - rx1, box[1] - ry1, box[2] - rx1, box[3] - ry1) if box is not None else None
                     for box in boxes_25]

        bundle = self._load_latentsync()
        pipeline = bundle["pipeline"]
        config = bundle["config"]
        latentsync_dir = bundle["latentsync_dir"]

        with tempfile.TemporaryDirectory(prefix="latentsync-roi-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            roi_in = tmp_path / "roi_in.mp4"
            roi_out = tmp_path / "roi_out.mp4"
            roi_frames = [frame[ry1:ry2, rx1:rx2] for frame in frames_25]
            _write_cfr_mp4(roi_frames, roi_in, LATENTSYNC_FPS)

            self.progress(f"Denoising LatentSync 1.6 ({inference_steps} steps, CFG {guidance_scale:.1f})")
            torch.manual_seed(seed)
            generator = torch.Generator(device=pipeline.device).manual_seed(seed)
            with _cwd(latentsync_dir), torch.inference_mode(), \
                    _latentsync_alignment(pipeline, roi_boxes, self.progress) as missed:
                _call_with_supported_kwargs(
                    pipeline,
                    video_path=str(roi_in),
                    audio_path=str(audio_path),
                    video_out_path=str(roi_out),
                    num_frames=int(config.data.num_frames),
                    num_inference_steps=inference_steps,
                    guidance_scale=guidance_scale,
                    weight_dtype=bundle["dtype"],
                    width=int(config.data.resolution),
                    height=int(config.data.resolution),
                    mask_image_path=str(latentsync_dir / "latentsync" / "utils" / "mask.png"),
                    generator=generator,
                )
            synced_roi, _ = _read_video_frames(roi_out)

        idx_25_to_24 = resample_frame_indices(len(frames_25), src_count)
        weights_24 = temporal_opacity_weights(src_count, active_start, active_end)
        out_frames = []
        rendered = 0
        for orig, idx, weight in zip(frames_24, idx_25_to_24, weights_24):
            box = boxes_25[idx]
            if box is None or idx in missed or idx >= len(synced_roi) or weight <= 0:
                out_frames.append(orig)
                continue
            patch = synced_roi[idx]
            if patch.shape[:2] != (ry2 - ry1, rx2 - rx1):
                patch = cv2.resize(patch, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_LANCZOS4)
            canvas = frames_25[idx].copy()
            canvas[ry1:ry2, rx1:rx2] = patch
            mask = _feathered_lower_face_mask(height, width, box, feather)
            out_frames.append(_blend_frame(orig, canvas, mask, weight))
            rendered += 1

        if not rendered:
            raise RuntimeError("No face detected for LatentSync alignment in active lip-sync frames.")
        _write_cfr_mp4(out_frames, output_path, src_fps)
        return {"output_path": str(output_path), "frames": len(out_frames)}

    def _infer_tbdub(self, bundle, audio_samples, raw_video, reference_video, bboxes, seed, *, audio_wav_path=None):
        """Denoise overlapping clips, causally slice latents, decode once, and composite in NumPy/OpenCV."""
        import numpy as np
        import torch

        tbdub_dir = bundle["tbdub_dir"]
        tbdub_mode = bundle["mode"]
        real_length = len(reference_video)
        pipeline = bundle["pipeline"]
        prompt_embedding = bundle["prompt_embedding"]
        args = bundle["args"]

        _ensure_src_on_path()
        _ensure_modelscope_shim()

        is_student = tbdub_mode == "student"
        stride = TBDUB_CLIP_FRAMES - TBDUB_MOTION_FRAMES
        preroll = TBDUB_MOTION_FRAMES if is_student else 0
        num_clips = max(1, math.ceil((real_length + preroll - TBDUB_MOTION_FRAMES) / stride))
        required_video_length = num_clips * stride + TBDUB_MOTION_FRAMES - preroll
        indices = _tbdub_make_pingpong_indices(len(reference_video), required_video_length)

        ref_is_array = isinstance(reference_video, np.ndarray) and reference_video.ndim == 4
        if ref_is_array:
            ref_seq = reference_video[indices]
            model_ref = (
                np.concatenate([np.repeat(ref_seq[0:1], TBDUB_MOTION_FRAMES, axis=0), ref_seq], axis=0)
                if is_student
                else ref_seq
            )
        else:
            ref_seq = [reference_video[i] for i in indices]
            model_ref = ([ref_seq[0]] * TBDUB_MOTION_FRAMES + ref_seq) if is_student else ref_seq

        num_steps = int(getattr(args, "num_student_steps", 2)) if is_student else int(getattr(args, "num_inference_steps", 30))
        sigma_shift = float(getattr(args, "sigma_shift", 1.0 if is_student else 5.0))
        motion_from_latents = bool(getattr(args, "motion_from_latents", is_student))
        ref_cfg_scale = float(getattr(args, "ref_cfg_scale", 2.0))
        audio_cfg_scale = float(getattr(args, "audio_cfg_scale", 6.0))
        mode_label = "Student" if is_student else "Teacher"
        motion_video = model_ref[:TBDUB_MOTION_FRAMES] if is_student else None
        motion_latents = None
        hubert_features = None
        latent_segments = []
        clip_start = 0

        with _cwd(tbdub_dir), torch.inference_mode(), contextlib.ExitStack() as cleanup:
            if bundle.get("cpu_offload"):
                cleanup.callback(pipeline.load_models_to_device, [])
            if audio_samples is not None:
                hubert_features = _extract_tbdub_hubert_features(pipeline, audio_samples)
            for clip_index in range(num_clips):
                self.progress(
                    f"Denoising TBDub {mode_label} (clip {clip_index + 1}/{num_clips}, {num_steps} steps)"
                )
                audio_start = clip_start - preroll
                clip_seed = seed + clip_index if is_student else seed
                reference_clip = model_ref[clip_start : clip_start + TBDUB_CLIP_FRAMES]
                generated_clip, outputs = pipeline(
                    ref_video=reference_clip,
                    start_idx=audio_start,
                    audio_npy_path=None,
                    audio_wav_path=str(audio_wav_path) if audio_wav_path is not None else None,
                    hubert_feat=hubert_features,
                    per_chunk_audio=False,
                    prompt="",
                    prompt_emb=prompt_embedding,
                    motion_video=motion_video,
                    motion_latents=motion_latents,
                    height=TBDUB_CROP_SIZE,
                    width=TBDUB_CROP_SIZE,
                    num_frames=TBDUB_CLIP_FRAMES,
                    motion_latents_num_frames=TBDUB_MOTION_LATENT_FRAMES,
                    ref_cfg_scale=ref_cfg_scale,
                    audio_cfg_scale=audio_cfg_scale,
                    num_inference_steps=num_steps,
                    sigma_shift=sigma_shift,
                    seed=clip_seed,
                    use_dynamic_cfg=not is_student,
                    cfg_merge=not is_student,
                    replace_border_latents=True,
                    replace_border_latents_width=1,
                    replace_border_each_step=not is_student,
                    decode_output=not motion_from_latents and clip_index + 1 < num_clips,
                )
                if hubert_features is None:
                    hubert_features = outputs.get("hubert_feat")
                output_latents = outputs["latents"]
                if clip_index + 1 < num_clips and motion_from_latents:
                    motion_video = None
                    motion_latents = output_latents[:, :, -TBDUB_MOTION_LATENT_FRAMES:].clone()
                elif clip_index + 1 < num_clips:
                    tail_gen = _tbdub_as_rgb_array(generated_clip[-TBDUB_MOTION_FRAMES:])
                    tail_ref = _tbdub_as_rgb_array(reference_clip[-TBDUB_MOTION_FRAMES:])
                    motion_video = _tbdub_color_correct_lab_np(tail_gen, tail_ref)
                latent_segments.append(
                    output_latents if clip_index == 0 else output_latents[:, :, TBDUB_MOTION_LATENT_FRAMES:]
                )
                clip_start += stride

            self.progress(f"Decoding TBDub {mode_label} video")
            all_latents = latent_segments[0] if num_clips == 1 else torch.cat(latent_segments, dim=2)
            del latent_segments, output_latents, outputs, motion_latents, hubert_features

            # Wan2.2 VAE is strictly causal in time: slice off unused tail padding before decoding.
            needed_output_frames = real_length + preroll
            needed_latent_frames = 1 + math.ceil(max(0, needed_output_frames - 1) / 4)
            if len(all_latents.shape) >= 3 and all_latents.shape[2] > needed_latent_frames:
                all_latents = all_latents[:, :, :needed_latent_frames]

            pipeline.load_models_to_device(["vae"])
            try:
                decoded = pipeline.vae.decode(
                    all_latents,
                    device=pipeline.device,
                    tiled=False,
                    tile_size=(32, 32),
                    tile_stride=(16, 16),
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                gc.collect()
                if hasattr(torch, "cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.progress(f"Retrying TBDub {mode_label} VAE decode with tiling")
                decoded = pipeline.vae.decode(
                    all_latents,
                    device=pipeline.device,
                    tiled=True,
                    tile_size=(32, 32),
                    tile_stride=(16, 16),
                )
            generated_rgb = _tbdub_vae_to_rgb_array(decoded, pipeline)
        del decoded, all_latents
        if is_student:
            generated_rgb = generated_rgb[TBDUB_MOTION_FRAMES:]
        if len(generated_rgb) < real_length:
            raise RuntimeError(f"TBDub decoded {len(generated_rgb)} frames, expected at least {real_length}.")
        generated_rgb = generated_rgb[:real_length]
        ref_rgb = _tbdub_as_rgb_array(reference_video)[:real_length]
        raw_rgb = _tbdub_as_rgb_array(raw_video)[:real_length]
        generated_rgb = _tbdub_color_correct_lab_np(generated_rgb, ref_rgb)
        return _tbdub_blend_and_paste_bgr(
            generated_rgb, ref_rgb, raw_rgb, bboxes, replace_border_latents_width=1,
        )

    def _render_tbdub(self, request: dict) -> dict:
        video_path = Path(request["video_path"])
        audio_path = Path(request["audio_path"])
        output_path = Path(request["output_path"])
        src_fps = float(request.get("fps", 24))
        active_start = int(request.get("active_start_frame", 0))
        active_end = int(request.get("active_end_frame", -1))
        face_target = request.get("face_target")
        feather = max(1, int(request.get("feather", 6)))
        seed = int(request.get("seed", 42))
        tbdub_mode = "teacher" if str(request.get("tbdub_mode") or "student").strip().lower() == "teacher" else "student"

        frames_24, _ = _read_video_frames(video_path)
        src_count = len(frames_24)
        expected = int(request.get("source_frames", src_count))
        if src_count != expected:
            raise RuntimeError(f"TBDub input slice has {src_count} frames, expected {expected}.")
        height, width = frames_24[0].shape[:2]

        # TBDub operates at 25 fps (50 Hz HuBERT = 2 audio steps per video frame).
        dst_count = max(1, round(src_count * TBDUB_FPS / src_fps))
        idx_24_to_25 = resample_frame_indices(src_count, dst_count)
        idx_25_to_24 = resample_frame_indices(dst_count, src_count)
        weights_24 = temporal_opacity_weights(src_count, active_start, active_end)
        self.progress(f"Tracking faces across {src_count} source frames")
        # Track in source time so duplicate frames don't bias detection or shift the anchor.
        detections = _detect_faces_per_frame(
            frames_24,
            get_analyzer=self._get_face_analyzer,
            mp_detector=self._get_mp_face_detector(),
        )
        tracked = select_target_face(detections, face_target)
        detections_25 = [detections[i] for i in idx_24_to_25]
        boxes_25 = _smooth_boxes([tracked[i] for i in idx_24_to_25], width, height)
        if not any(w > 0 and boxes_25[j] is not None for j, w in zip(idx_25_to_24, weights_24)):
            raise RuntimeError("No face detected for TBDub rendering in active lip-sync frames.")

        import cv2
        import numpy as np

        crop_track = tbdub_crop_track(boxes_25)
        other_faces_25 = [
            tbdub_other_face_boxes(dets, box, width, height)
            for dets, box in zip(detections_25, boxes_25)
        ]

        # Build smoothed 512x512 25fps face crops with bystander faces blurred (hukikae strategy).
        crops_rgb = np.empty((dst_count, TBDUB_CROP_SIZE, TBDUB_CROP_SIZE, 3), dtype=np.uint8)
        fallback_boxes: list[tuple[int, int, int, int] | None] = []
        for i, source_index in enumerate(idx_24_to_25):
            frame = frames_24[source_index]
            crop, box, others = crop_track[i], boxes_25[i], other_faces_25[i]
            work = frame.copy() if others else frame
            for ox1, oy1, ox2, oy2 in others:
                work[oy1:oy2, ox1:ox2] = cv2.GaussianBlur(
                    work[oy1:oy2, ox1:ox2], (0, 0), max(4.0, (ox2 - ox1) / 6.0),
                )
            cx, cy, sz = crop
            sc = TBDUB_CROP_SIZE / sz
            matrix = np.array([[sc, 0.0, TBDUB_CROP_SIZE * 0.5 - cx * sc], [0.0, sc, TBDUB_CROP_SIZE * 0.5 - cy * sc]])
            warped = cv2.warpAffine(
                work, matrix, (TBDUB_CROP_SIZE, TBDUB_CROP_SIZE),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
            )
            cv2.cvtColor(warped, cv2.COLOR_BGR2RGB, dst=crops_rgb[i])
            fallback_boxes.append(tbdub_project_box_to_crop(box, crop) if box is not None else None)

        bundle = self._load_tbdub(tbdub_mode)
        audio_samples = _prepare_tbdub_audio_samples(audio_path, dst_count)

        self.progress("Aligning face landmarks for TBDub")
        preprocessor = self._get_tbdub_preprocessor(bundle["base"] / "face_landmarker.task", bundle["tbdub_dir"])
        raw_video, reference_video, bboxes, _case_flag = _preprocess_tbdub_crop(
            crops_rgb,
            bundle["base"] / "face_landmarker.task",
            fallback_boxes,
            bundle["tbdub_dir"],
            preprocessor=preprocessor,
        )
        del crops_rgb

        try:
            synced_crops_25 = self._infer_tbdub(
                bundle, audio_samples, raw_video, reference_video, bboxes, seed,
            )
        except RuntimeError as exc:
            env_offload = os.environ.get("H3_TBDUB_CPU_OFFLOAD", "").strip().lower()
            if "out of memory" in str(exc).lower() and not bundle.get("cpu_offload") and env_offload not in ("0", "false", "no"):
                self.progress("VRAM tight — retrying TBDub with CPU offload")
                bundle = self._load_tbdub(tbdub_mode, force_cpu_offload=True)
                synced_crops_25 = self._infer_tbdub(
                    bundle, audio_samples, raw_video, reference_video, bboxes, seed,
                )
            else:
                raise
        finally:
            del raw_video, reference_video

        if len(synced_crops_25) != dst_count:
            raise RuntimeError(f"TBDub returned {len(synced_crops_25)} frames, expected {dst_count}.")

        self.progress("Blending TBDub results into source frames")
        # Paste synced 512x512 25fps crops back onto 24fps source frames (hukikae.paste strategy).
        from concurrent.futures import ThreadPoolExecutor

        out_frames: list[Any] = [None] * src_count
        rendered_flags = [False] * src_count
        feather_scale = max(0.3, float(feather) / 6.0)

        def _paste_range(start: int, stop: int) -> None:
            for idx in range(start, stop):
                orig = frames_24[idx]
                j = idx_25_to_24[idx]
                weight = weights_24[idx]
                box = boxes_25[j]
                if box is None or weight <= 0.0:
                    out_frames[idx] = orig
                    continue
                x1, y1, x2, y2 = box
                bw = max(2.0, float(x2 - x1))
                bh = max(2.0, float(y2 - y1))
                fcx = (x1 + x2) * 0.5
                fcy = (y1 + y2) * 0.5 + 0.05 * bh
                ax = max(2.0, bw * 0.5 * TBDUB_MASK_SCALE)
                ay = max(2.0, bh * 0.5 * TBDUB_MASK_SCALE)
                sigma = max(2.0, 0.12 * bw * feather_scale)
                rx0 = max(0, int(fcx - ax - 3.0 * sigma))
                ry0 = max(0, int(fcy - ay - 3.0 * sigma))
                rx1 = min(width, int(fcx + ax + 3.0 * sigma) + 1)
                ry1 = min(height, int(fcy + ay + 3.0 * sigma) + 1)
                if rx1 <= rx0 or ry1 <= ry0:
                    out_frames[idx] = orig
                    continue

                cx, cy, sz = crop_track[j]
                s = sz / float(TBDUB_CROP_SIZE)
                m_inv = np.array([[s, 0.0, cx - sz * 0.5 - rx0], [0.0, s, cy - sz * 0.5 - ry0]])
                back = cv2.warpAffine(
                    synced_crops_25[j], m_inv, (rx1 - rx0, ry1 - ry0),
                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
                ).astype(np.float32)

                mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)
                cv2.ellipse(
                    mask,
                    (int(round(fcx - rx0)), int(round(fcy - ry0))),
                    (int(round(ax)), int(round(ay))),
                    0, 0, 360, 1.0, -1,
                )
                mask = cv2.GaussianBlur(mask, (0, 0), sigma)
                away = _tbdub_blurred_area_mask(other_faces_25, j, (rx0, ry0, rx1, ry1))
                if away is not None:
                    mask *= 1.0 - away
                alpha = np.clip(mask * float(weight), 0.0, 1.0)[..., None]

                frame_out = orig
                roi = frame_out[ry0:ry1, rx0:rx1].astype(np.float32)
                frame_out[ry0:ry1, rx0:rx1] = np.clip(
                    back * alpha + roi * (1.0 - alpha) + 0.5, 0, 255
                ).astype(np.uint8)
                out_frames[idx] = frame_out
                rendered_flags[idx] = True

        paste_workers = min(8, os.cpu_count() or 1)
        if src_count >= 16 and paste_workers > 1:
            chunk = (src_count + paste_workers - 1) // paste_workers
            with ThreadPoolExecutor(max_workers=paste_workers) as pool:
                futs = [pool.submit(_paste_range, s, min(src_count, s + chunk)) for s in range(0, src_count, chunk)]
                for fut in futs:
                    fut.result()
        else:
            _paste_range(0, src_count)

        if not any(rendered_flags):
            raise RuntimeError("No face detected for TBDub rendering in active lip-sync frames.")
        _write_cfr_mp4(out_frames, output_path, src_fps)
        return {"output_path": str(output_path), "frames": len(out_frames)}

    def handle(self, request: dict, *, emit=None) -> dict:
        self._report = emit
        op = request.get("op")
        if op == "unload":
            return self._unload(request.get("model"))
        if op == "render_musetalk":
            return self._render_musetalk(request)
        if op == "render_latentsync":
            return self._render_latentsync(request)
        if op == "render_tbdub":
            return self._render_tbdub(request)
        raise ValueError(f"Unknown lip-sync worker operation: {op}")


def serve(models_dir: str, requests=None, replies=None) -> None:
    from h3_app.workers.protocol import serve_worker

    if replies is None:
        tempfile.tempdir = str(models_root(models_dir) / "tmp")
        Path(tempfile.tempdir).mkdir(parents=True, exist_ok=True)
    serve_worker(Worker, models_dir, requests, replies)


if __name__ == "__main__":
    # The isolated interpreter launches this file by path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if sys.argv[1] == "serve":
        serve(sys.argv[2])
    elif sys.argv[1] == "tbdub-preprocess":
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--frames", required=True, type=int)
        parser.add_argument("--model", required=True)
        parser.add_argument("--report", required=True)
        parser.add_argument("--fallback-boxes", default=None)
        opts = parser.parse_args(sys.argv[2:])
        _tbdub_preprocess_crop_in_process(opts.frames, opts.model, opts.report, opts.fallback_boxes)
    elif sys.argv[1] == "tbdub-preprocess-serve":
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--model", required=True)
        opts = parser.parse_args(sys.argv[2:])
        _tbdub_preprocess_serve(opts.model)
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
