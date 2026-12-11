"""ComfyUI workflow builder for SenseNova-Realita V1.0 (MiniMax-H3 streaming avatar)."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from h3_app.catalog import (
    AUTO_SOL_TOKEN_THRESHOLD,
    CHUNK_FEED_FORWARD_NODE,
    H3_NVENC_SAVE_NODE,
    H3_SEPARATE_AV_LATENT_NODE,
    H3_SIGMA_SHIFT_NODE,
    H3_SOURCE_AUDIO_LATENT_NODE,
)
from h3_app.errors import H3Error
from h3_app.graph import Graph

REALITA_MODEL_KEY = "sensenova_realita_int8"
REALITA_MODEL_FILENAME = "minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors"

REALITA_ATTRIBUTION_TEXT = "Powered by SenseNova-Realita V1.0 · MiniMax-H3"
REALITA_LICENSE_SUMMARY = (
    "SenseNova-Realita V1.0 · Built on MiniMax-H3 "
    "(MiniMax-H3 Community License Agreement · Code Apache-2.0)"
)

FPS = 24
CHUNK_FRAMES = 17
MIN_FRAMES = 5
MAX_FRAMES = 3592  # Largest 17k + 5 <= 3600 (~149.7 s at 24 fps)
MIN_DURATION_S = 1.0
MAX_DURATION_S = 149.0
DEFAULT_DURATION_S = 10.0

REALITA_DEFAULT_STEPS = 4
REALITA_SHIFT_VIDEO = 5.0
REALITA_SHIFT_AUDIO = 3.0
REALITA_MAX_MOTION_PROMPTS = 20

MODE_REFA2V = "refa2v"
MODE_REFA2VA = "refa2va"
MODE_REF2VA = "ref2va"
DEFAULT_MODE = MODE_REFA2V

REALITA_MODE_PRESETS: tuple[tuple[str, str], ...] = (
    (MODE_REFA2V, "Driving Audio · Lip-Sync (RefA2V)"),
    (MODE_REFA2VA, "Reference Voice + Text (RefA2VA)"),
    (MODE_REF2VA, "Text-Only Speech + Video (Ref2VA)"),
)

DEFAULT_RESOLUTION = "544"
REALITA_RESOLUTION_PRESETS: tuple[tuple[str, str], ...] = (
    ("544", "544p Streaming (Fast)"),
    ("768", "768p Streaming (HD)"),
)

_MAX_LONG_EDGE = {
    "544": 960,
    "768": 1344,
}


def normalize_realita_mode(raw: str | None) -> str:
    val = str(raw or DEFAULT_MODE).strip().lower()
    if val in {MODE_REFA2V, MODE_REFA2VA, MODE_REF2VA}:
        return val
    return DEFAULT_MODE


def normalize_realita_resolution(raw: str | None) -> str:
    val = str(raw or DEFAULT_RESOLUTION).strip().lower().rstrip("p")
    if val in _MAX_LONG_EDGE:
        return val
    return DEFAULT_RESOLUTION


def snap_realita_frames(duration_seconds: float) -> int:
    """Snap duration (seconds at 24 fps) up to H3's 17k + 5 frame grid."""
    dur = max(MIN_DURATION_S, min(MAX_DURATION_S, float(duration_seconds or DEFAULT_DURATION_S)))
    raw = max(MIN_FRAMES, int(round(dur * FPS)))
    chunks = max(0, math.ceil((raw - MIN_FRAMES) / CHUNK_FRAMES))
    return min(MAX_FRAMES, MIN_FRAMES + chunks * CHUNK_FRAMES)


def compute_realita_canvas(
    resolution: str,
    portrait_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Return 32-aligned (width, height) matching the portrait aspect ratio at 544p or 768p."""
    res = normalize_realita_resolution(resolution)
    short_target = int(res)
    long_cap = _MAX_LONG_EDGE[res]
    if not portrait_size or portrait_size[0] <= 0 or portrait_size[1] <= 0:
        return short_target, short_target

    src_w, src_h = portrait_size
    if src_w >= src_h:
        aspect = src_w / src_h
        h = short_target
        w = min(long_cap, int(round(h * aspect)))
    else:
        aspect = src_h / src_w
        w = short_target
        h = min(long_cap, int(round(w * aspect)))

    w = max(320, int(round(w / 32.0)) * 32)
    h = max(320, int(round(h / 32.0)) * 32)
    return w, h


def format_realita_global_prompt(prompt: str, *, mode: str) -> str:
    """Ensure the global prompt references <Picture 1> (and <Audio 1> in RefA2VA mode)."""
    cleaned = str(prompt or "").strip()
    if not cleaned:
        if mode == MODE_REFA2VA:
            return (
                "<Picture 1> speaks naturally to the camera using the voice from <Audio 1>, "
                "with lifelike expressions and steady cinematic lighting."
            )
        return (
            "<Picture 1> performs naturally to the camera with expressive facial movement, "
            "clear articulation, and steady cinematic lighting."
        )
    if "<picture" not in cleaned.lower():
        cleaned = f"<Picture 1> {cleaned}"
    if mode == MODE_REFA2VA and "<audio" not in cleaned.lower():
        cleaned = f"{cleaned} Voice matches <Audio 1>."
    return cleaned


def build_motion_prompt_rows(
    prompt_timeline: Iterable[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Convert Avatar Studio beat timeline items into 17-frame-aligned motion prompt rows."""
    rows: list[dict[str, Any]] = []
    for item in prompt_timeline or ():
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("prompt") or "").strip()
        if not text:
            continue
        tr = item.get("time_range") or (0.0, 4.0)
        try:
            start = float(tr[0])
            end = float(tr[1])
            dur = max(0.5, end - start)
        except (TypeError, ValueError, IndexError):
            dur = 4.0
        chunks = max(1, int(round((dur * FPS) / CHUNK_FRAMES)))
        frames = max(CHUNK_FRAMES, min(3600, chunks * CHUNK_FRAMES))
        rows.append({"prompt": text, "frames": frames})
        if len(rows) >= REALITA_MAX_MOTION_PROMPTS:
            break
    return rows


def required_realita_nodes(
    *,
    mode: str,
    has_motion_prompts: bool = False,
    use_nvenc: bool = True,
) -> set[str]:
    """Return the ComfyUI nodes required for a SenseNova-Realita streaming run."""
    resolved_mode = normalize_realita_mode(mode)
    nodes = {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "LoadImage",
        "MiniMaxH3ReferenceToVideo",
        H3_SIGMA_SHIFT_NODE,
        "SamplerMiniMaxH3Streaming",
        "RandomNoise",
        "BasicGuider",
        "BasicScheduler",
        "SamplerCustomAdvanced",
        H3_SEPARATE_AV_LATENT_NODE,
        "VAEDecode",
        "CreateVideo",
        H3_NVENC_SAVE_NODE if use_nvenc else "SaveVideo",
    }
    if has_motion_prompts:
        nodes.add("MiniMaxH3MotionPrompts")
    if resolved_mode == MODE_REFA2V:
        nodes |= {"LoadAudio", H3_SOURCE_AUDIO_LATENT_NODE}
    elif resolved_mode == MODE_REFA2VA:
        nodes |= {"LoadAudio", "VAEDecodeAudio"}
    else:
        nodes.add("VAEDecodeAudio")
    return nodes


def build_realita_graph(
    *,
    portrait_image: str,
    global_prompt: str,
    motion_prompts: list[dict[str, Any]] | None = None,
    mode: str = DEFAULT_MODE,
    driving_audio: str | None = None,
    mux_audio: str | None = None,
    reference_audio: str | None = None,
    width: int = 544,
    height: int = 544,
    frames: int = 243,
    seed: int = 42,
    steps: int = REALITA_DEFAULT_STEPS,
    ref_image_size: str = "match",
    model_name: str = REALITA_MODEL_FILENAME,
    text_encoder_name: str,
    video_vae_name: str,
    audio_vae_name: str,
    output_prefix: str = "h3/realita_avatar",
    available_nodes: set[str] | None = None,
) -> dict[str, Any]:
    """Build a ComfyUI API graph for SenseNova-Realita V1.0 streaming avatar generation."""
    resolved_mode = normalize_realita_mode(mode)
    if resolved_mode == MODE_REFA2V and not driving_audio:
        raise H3Error("SenseNova-Realita RefA2V mode requires a driving audio track.")
    if resolved_mode == MODE_REFA2VA and not reference_audio:
        raise H3Error("SenseNova-Realita RefA2VA mode requires a reference voice audio clip.")

    avail = available_nodes or set()
    use_nvenc = H3_NVENC_SAVE_NODE in avail if avail else True

    graph = Graph()
    unet = graph.add("UNETLoader", unet_name=model_name, weight_dtype="default")
    model_ref = Graph.out(unet)

    if "convrot" in model_name.lower() and CHUNK_FEED_FORWARD_NODE in avail:
        chunked = graph.add(
            CHUNK_FEED_FORWARD_NODE,
            model=model_ref,
            enabled=True,
            chunks=2,
            min_tokens=AUTO_SOL_TOKEN_THRESHOLD,
        )
        model_ref = Graph.out(chunked)

    shifted = graph.add(
        H3_SIGMA_SHIFT_NODE,
        model=model_ref,
        shift_video=REALITA_SHIFT_VIDEO,
        shift_audio=REALITA_SHIFT_AUDIO,
    )
    model_ref = Graph.out(shifted)

    clip = Graph.out(graph.add("CLIPLoader", clip_name=text_encoder_name, type="minimax", device="default"))
    video_vae = Graph.out(graph.add("VAELoader", vae_name=video_vae_name))
    audio_vae = Graph.out(graph.add("VAELoader", vae_name=audio_vae_name))

    portrait_node = graph.add("LoadImage", image=portrait_image)
    ref_inputs: dict[str, Any] = {
        "clip": clip,
        "vae": video_vae,
        "audio_vae": audio_vae,
        "prompt": format_realita_global_prompt(global_prompt, mode=resolved_mode),
        "width": int(width),
        "height": int(height),
        "length": int(frames),
        "ref_image_size": str(ref_image_size or "match"),
        "ref_images.ref_image_0": Graph.out(portrait_node),
    }

    if resolved_mode == MODE_REFA2VA and reference_audio:
        ref_audio_node = graph.add("LoadAudio", audio=reference_audio)
        ref_inputs["ref_audios.ref_audio_0"] = Graph.out(ref_audio_node)

    cond_node = graph.add("MiniMaxH3ReferenceToVideo", **ref_inputs)
    positive_ref = Graph.out(cond_node, 0)
    latent_ref = Graph.out(cond_node, 1)

    rows = [r for r in (motion_prompts or []) if str(r.get("prompt") or "").strip()][:REALITA_MAX_MOTION_PROMPTS]
    if rows:
        motion_inputs: dict[str, Any] = {
            "positive": positive_ref,
            "clip": clip,
        }
        for idx, row in enumerate(rows):
            motion_inputs[f"motion_prompts.{idx}.prompt"] = str(row["prompt"]).strip()
            motion_inputs[f"motion_prompts.{idx}.frames"] = int(row.get("frames") or 85)
        motion_node = graph.add("MiniMaxH3MotionPrompts", **motion_inputs)
        positive_ref = Graph.out(motion_node, 0)

    driving_audio_node = None
    if resolved_mode == MODE_REFA2V and driving_audio:
        driving_audio_node = graph.add("LoadAudio", audio=driving_audio)
        held = graph.add(
            H3_SOURCE_AUDIO_LATENT_NODE,
            latent=latent_ref,
            audio=Graph.out(driving_audio_node),
            audio_vae=audio_vae,
        )
        latent_ref = Graph.out(held, 0)

    noise = graph.add("RandomNoise", noise_seed=int(seed))
    guider = graph.add("BasicGuider", model=model_ref, conditioning=positive_ref)
    sampler = graph.add("SamplerMiniMaxH3Streaming")
    sigmas = graph.add(
        "BasicScheduler",
        model=model_ref,
        scheduler="simple",
        steps=max(1, int(steps)),
        denoise=1.0,
    )
    sampled = graph.add(
        "SamplerCustomAdvanced",
        noise=Graph.out(noise),
        guider=Graph.out(guider),
        sampler=Graph.out(sampler),
        sigmas=Graph.out(sigmas),
        latent_image=latent_ref,
    )

    separated = graph.add(H3_SEPARATE_AV_LATENT_NODE, latent=Graph.out(sampled))
    images = graph.add("VAEDecode", samples=Graph.out(separated, 0), vae=video_vae)

    if resolved_mode == MODE_REFA2V:
        if mux_audio and mux_audio != driving_audio:
            mux_node = graph.add("LoadAudio", audio=mux_audio)
            audio_out = Graph.out(mux_node)
        else:
            audio_out = Graph.out(driving_audio_node)
    else:
        decoded_audio = graph.add("VAEDecodeAudio", samples=Graph.out(separated, 1), vae=audio_vae)
        audio_out = Graph.out(decoded_audio)

    video = graph.add(
        "CreateVideo",
        images=Graph.out(images),
        audio=audio_out,
        fps=float(FPS),
        bit_depth=8,
    )
    if use_nvenc:
        graph.add(
            H3_NVENC_SAVE_NODE,
            video=Graph.out(video),
            filename_prefix=output_prefix,
            preset="p4",
            constant_quality=23,
        )
    else:
        graph.add(
            "SaveVideo",
            video=Graph.out(video),
            filename_prefix=output_prefix,
            format="auto",
            codec="auto",
        )
    return graph.nodes
