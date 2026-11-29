"""FFmpeg post-processing and media probing."""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

from h3_app.catalog import COMFY_UPSCALE_OPTIONS
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.media_types import VideoMetadata
from h3_app.processes import run_media_process

from .jobs import check_cancelled
from .provenance import copy_snapshot

BT709_VUI_ARGS: tuple[str, ...] = (
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
)
BT709_SETPARAMS = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
_BT601_SPACES = frozenset({"bt470bg", "bt470m", "smpte170m", "smpte240m", "fcc"})
_BT2020_SPACES = frozenset({"bt2020nc", "bt2020c", "bt2020_ncl", "bt2020_cl"})


def infer_video_color_matrix_and_range(
    *,
    width: int,
    height: int,
    color_space: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> tuple[str | None, str]:
    """Infer ``swscale`` input color matrix and range matching HTML5/ITU playback rules."""
    cs = (color_space or "").strip().lower()
    cr = (color_range or "").strip().lower()
    pf = (pix_fmt or "").strip().lower()
    is_rgb = any(tag in pf for tag in ("rgb", "bgr", "gbr", "pal8"))
    in_range = "pc" if (is_rgb or cr in ("pc", "jpeg", "full") or pf.startswith("yuvj")) else "tv"
    if is_rgb:
        return None, "pc"
    if cs == "bt709":
        return "bt709", in_range
    if cs in _BT601_SPACES:
        return "bt601", in_range
    if cs in _BT2020_SPACES:
        return "bt2020", in_range
    # Untagged YUV: browsers and players decode >=720p / >1024px wide as Rec.709, smaller as Rec.601.
    return ("bt709" if (int(height) >= 720 or int(width) > 1024) else "bt601"), in_range


def bt709_scale_options(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> str:
    """``scale`` filter options that convert any SDR input to Rec.709 TV range cleanly."""
    if width <= 0 and height <= 0 and not color_space and not color_range and not pix_fmt:
        return ":flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv"
    in_matrix, in_range = infer_video_color_matrix_and_range(
        width=width, height=height, color_space=color_space, color_range=color_range, pix_fmt=pix_fmt,
    )
    matrix_part = f":in_color_matrix={in_matrix}" if in_matrix else ""
    return (
        f":flags=lanczos+accurate_rnd+full_chroma_int"
        f"{matrix_part}:in_range={in_range}:out_color_matrix=bt709:out_range=tv"
    )


def bt709_normalize_filter(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_range: str = "",
    pix_fmt: str = "",
    target_size: str = "iw:ih",
    extra: str = "",
) -> str:
    """Scale/normalize filter producing Rec.709 limited-range ``yuv420p`` frames."""
    extra_part = f":{extra.lstrip(':')}" if extra else ""
    opts = bt709_scale_options(
        width=width, height=height, color_space=color_space, color_range=color_range, pix_fmt=pix_fmt,
    )
    return f"scale={target_size}{extra_part}{opts},format=yuv420p,{BT709_SETPARAMS}"


def rgb_input_scale_options(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> str:
    """``scale`` options so FFmpeg decodes YUV stills using the same matrix as video players."""
    if width <= 0 and height <= 0 and not color_space and not color_range and not pix_fmt:
        return ":flags=lanczos+accurate_rnd+full_chroma_int"
    in_matrix, in_range = infer_video_color_matrix_and_range(
        width=width, height=height, color_space=color_space, color_range=color_range, pix_fmt=pix_fmt,
    )
    matrix_part = f":in_color_matrix={in_matrix}" if in_matrix else ""
    return f":flags=lanczos+accurate_rnd+full_chroma_int{matrix_part}:in_range={in_range}:out_range=pc"


def probe_video_color(source: str | Path) -> dict[str, Any]:
    """Best-effort probe of video dimensions and color tags; returns empty defaults if unavailable."""
    path = Path(source)
    if not path.is_file():
        return {}
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,pix_fmt,color_space,color_range",
        "-of", "json", str(path),
    ]
    try:
        proc = run_media_process(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {}
        streams = json.loads(proc.stdout or "{}").get("streams") or []
        if not streams:
            return {}
        stream = streams[0]
        return {
            "width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "color_space": str(stream.get("color_space") or ""),
            "color_range": str(stream.get("color_range") or ""),
            "pix_fmt": str(stream.get("pix_fmt") or ""),
        }
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return {}


def has_encoder(name: str) -> bool:
    # A listed NVENC codec can still fail to open on GPUs without encoder
    # hardware (such as H200), or when the container lacks driver access.
    try:
        proc = run_media_process(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                "-i", "color=c=black:s=64x64:r=1", "-frames:v", "1",
                "-c:v", name, "-f", "null", "-",
            ],
            capture_output=True, text=True, timeout=15,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return proc.returncode == 0


def postprocess_video(source: Path, option: str, *, runtime: RuntimeConfig) -> Path:
    if option == "None":
        return source
    if option in COMFY_UPSCALE_OPTIONS:
        raise H3Error(f"{option} must run through the ComfyUI workflow.")
    if option != "48 fps interpolation":
        raise H3Error(f"Unsupported post-processing method: {option}")
    runtime.outputs_dir.mkdir(parents=True, exist_ok=True)
    target = runtime.outputs_dir / f"{source.stem}_{uuid.uuid4().hex[:8]}.mp4"
    pending = target.with_suffix(target.suffix + ".partial")
    filters = ["minterpolate=fps=48:mi_mode=mci:mc_mode=aobmc:me_mode=bidir"]
    encoder = "h264_nvenc" if has_encoder("h264_nvenc") else "libx264"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source)]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    if encoder == "h264_nvenc":
        cmd += ["-c:v", encoder, "-preset", "p5", "-cq", "19"]
    else:
        cmd += ["-c:v", encoder, "-preset", "medium", "-crf", "18"]
    cmd += [*BT709_VUI_ARGS, "-c:a", "aac", "-b:a", "192k", "-f", "mp4", str(pending)]
    try:
        try:
            proc = run_media_process(
                cmd,
                capture_output=True,
                text=True,
                timeout=runtime.generation_timeout,
                partial_outputs=(pending,),
            )
        except FileNotFoundError as exc:
            raise H3Error("FFmpeg isn't installed in this environment.") from exc
        if proc.returncode != 0 or not pending.is_file():
            raise H3Error(f"Post-processing failed: {proc.stderr.strip()}")
        check_cancelled()
        pending.replace(target)
        copy_snapshot(source, target)
        return target
    finally:
        pending.unlink(missing_ok=True)


def probe_audio_seconds(source: Path) -> float | None:
    """Playback length of a generated audio file, or None when it cannot be read."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)]
    try:
        proc = run_media_process(cmd, capture_output=True, text=True, timeout=30)
        seconds = float(json.loads(proc.stdout)["format"]["duration"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return None
    return seconds if proc.returncode == 0 and seconds > 0 else None


def probe_video_metadata(source: Path) -> VideoMetadata:
    """Return dimensions and frame rate needed by AI upscale workflows."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,pix_fmt,color_space,color_range:format=duration",
        "-of",
        "json",
        str(source),
    ]
    try:
        proc = run_media_process(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError as exc:
        raise H3Error(
            "FFprobe isn't installed in this environment. Install ffmpeg to inspect or remake videos."
        ) from exc
    if proc.returncode != 0:
        raise H3Error(f"Could not inspect selected video: {proc.stderr.strip()}")
    try:
        payload = json.loads(proc.stdout)
        streams = payload["streams"]
        stream = next(
            item for item in streams if item.get("codec_type", "video") == "video"
        )
        rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
        numerator, denominator = str(rate).split("/", 1)
        fps = float(numerator) / float(denominator)
        if fps <= 0:
            raise ValueError("non-positive frame rate")
        width = int(stream["width"])
        height = int(stream["height"])
        if width <= 0 or height <= 0:
            raise ValueError("non-positive dimensions")
        raw_duration = payload.get("format", {}).get("duration") or stream.get(
            "duration"
        )
        duration = float(raw_duration)
        if duration <= 0:
            raise ValueError("non-positive duration")
        raw_frames = stream.get("nb_frames")
        frame_count = (
            int(raw_frames) if str(raw_frames).isdigit() else round(duration * fps)
        )
        if frame_count <= 0:
            raise ValueError("non-positive frame count")
        return VideoMetadata(
            fps=fps,
            width=width,
            height=height,
            duration=duration,
            frame_count=frame_count,
            has_audio=any(item.get("codec_type") == "audio" for item in streams),
            color_space=str(stream.get("color_space") or ""),
            color_range=str(stream.get("color_range") or ""),
            pix_fmt=str(stream.get("pix_fmt") or ""),
        )
    except (
        KeyError,
        IndexError,
        StopIteration,
        TypeError,
        ValueError,
        ZeroDivisionError,
    ) as exc:
        raise H3Error("Could not determine the selected video's metadata.") from exc
