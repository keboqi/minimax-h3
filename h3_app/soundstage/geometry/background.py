"""Optional LaMa color plates for the hidden side of depth discontinuities."""
from __future__ import annotations

import hashlib
from functools import cache
import os
from pathlib import Path
import re
from urllib.parse import quote
from uuid import uuid4

from PIL import Image

from h3_app.errors import H3Error
from .depth import DEPTH_FOLDER

REPO = "Carve/LaMa-ONNX"
REVISION = "c3c0c9e468934d62e79c329e35d82dd09ff8c444"
SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
PLATE_PATTERN = r"([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{16}\.lama1\.png"


class UnsuitableBackground(H3Error):
    """This still has too little depth separation or visible context to fill."""


def plate_name(depth_file: str) -> str:
    return depth_file.removesuffix(".depth.png") + ".lama1.png"


def plate_url(project: str, filename: str) -> str:
    return f"/soundstage/api/video/effect-background?name={quote(project)}&file={quote(filename)}"


def _session():
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise H3Error("AI backgrounds require onnxruntime and huggingface-hub in Studio.") from exc
    path = os.getenv("H3_LAMA_ONNX") or hf_hub_download(REPO, "lama_fp32.onnx", revision=REVISION)
    with open(path, "rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != SHA256:
            raise H3Error("LaMa checkpoint checksum mismatch. Check H3_LAMA_ONNX or the model cache.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def reconstruct(still: Image.Image, depth: Image.Image, *, session_factory=None) -> Image.Image:
    """Remove the near depth cluster. Alpha gates usage, never encodes geometry."""
    import numpy as np
    from scipy import ndimage

    scale = 512 / max(still.size)
    w, h = (max(1, round(d * scale)) for d in still.size)
    if min(w, h) < 16:
        raise UnsuitableBackground("The still is too narrow for AI reconstruction.")
    packed = np.asarray(depth.convert("RGB"), dtype=np.float32)
    inverse = (packed[..., 0] * 256 + packed[..., 1]) / 65535
    d = np.asarray(Image.fromarray(inverse).resize((w, h), Image.Resampling.BILINEAR))
    # Otsu split in normalized inverse depth. Exclude tiny islands and avoid
    # hallucinating most of a shot when there is no distinct foreground.
    hist = np.bincount(np.rint(d * 255).astype(int).ravel(), minlength=256)
    mass = hist.cumsum() / d.size
    moment = (hist * np.arange(256)).cumsum() / d.size
    score = (moment[-1] * mass - moment) ** 2 / np.maximum(mass * (1 - mass), 1e-9)
    near = d > (int(score.argmax()) + 0.5) / 255
    if not 0.005 <= near.mean() <= 0.70 or d[near].mean() - d[~near].mean() < 0.08:
        raise UnsuitableBackground("No distinct foreground to reconstruct. Use the standard 3D Look fill.")
    labels, _ = ndimage.label(near)
    near &= np.bincount(labels.ravel())[labels] >= 16
    holes = ndimage.maximum_filter(near, size=11)
    if not holes.any() or holes.mean() > 0.80:
        raise UnsuitableBackground("Insufficient visible background for LaMa. Use the standard 3D Look fill.")

    # Keep aspect ratio and mirror-pad to the fixed ONNX input. Dilate beyond
    # the subject fringe so that the model never sees the original outline.
    rgb = np.asarray(still.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
    x, y = (512 - w) // 2, (512 - h) // 2
    pad = ((y, 512 - y - h), (x, 512 - x - w))
    image = np.pad(rgb, (*pad, (0, 0)), mode="reflect").transpose(2, 0, 1)[None] / 255
    mask = np.pad(holes, pad, mode="reflect").astype(np.float32)[None, None]
    session = (session_factory or _session)()
    output = session.run(["output"], {"image": image, "mask": mask})[0]
    if output.shape != (1, 3, 512, 512) or not np.isfinite(output).all():
        raise H3Error("LaMa returned an invalid background.")
    fill = output[0, :, y:y+h, x:x+w].transpose(1, 2, 0)
    plate = Image.fromarray(np.clip(fill, 0, 255).round().astype(np.uint8))
    # Fade into the GPU fill on the outside of the erased halo.
    alpha = ndimage.gaussian_filter(ndimage.maximum_filter(near, size=7).astype(np.float32), 1.0)
    plate.putalpha(Image.fromarray((alpha * 255).round().astype(np.uint8)))
    return plate


def set_enabled(folder: Path, image: str, depth_file: str, enabled: bool, stopped, *, session_factory=None) -> None:
    filename = plate_name(depth_file)
    match = re.fullmatch(PLATE_PATTERN, filename)
    if not match or match[1] != image or not depth_file.endswith(".depth.png"):
        raise H3Error("Invalid depth map for this still.")
    dest = folder / DEPTH_FOLDER / filename
    inactive = dest.with_suffix(".off.png")
    if stopped():
        return
    if not enabled:
        if dest.is_file():
            dest.replace(inactive)
        return
    if dest.is_file():
        return
    if inactive.is_file():
        inactive.replace(dest)
        return
    with Image.open(folder / image) as still, Image.open(dest.parent / depth_file) as depth:
        plate = reconstruct(still, depth, session_factory=session_factory)
    temp = dest.with_suffix(f".{uuid4().hex}.tmp")
    try:
        plate.save(temp, format="PNG")
        if not stopped():
            temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def generate_missing(folder: Path, items: list[dict], run) -> None:
    """Share one lazy model session for the job and respect explicit standard-fill choices."""
    targets = {}
    for item in items:
        depth = item.get("depth_file")
        if not depth or depth in targets or item.get("mode") == "motion":
            continue
        plate = folder / DEPTH_FOLDER / plate_name(depth)
        if not plate.is_file() and not plate.with_suffix(".off.png").is_file():
            targets[depth] = item["image"]

    session_factory = cache(_session)
    ready = skipped = 0
    for i, (depth, image) in enumerate(targets.items(), 1):
        if run.stop_requested:
            break
        run.status = f"Reconstructing AI background {i} of {len(targets)}…"
        try:
            set_enabled(folder, image, depth, True, lambda: run.stop_requested, session_factory=session_factory)
        except UnsuitableBackground:
            skipped += 1
            continue
        if not run.stop_requested:
            ready += 1
    run.status = f"Generated {ready} AI background{'s' if ready != 1 else ''}."
    if skipped:
        run.status += f" Kept standard fill on {skipped} still{'s' if skipped != 1 else ''} with insufficient depth or context."
    if run.stop_requested:
        run.status = "Interrupted. " + run.status
