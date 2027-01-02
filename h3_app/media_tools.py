"""FFmpeg post-processing and media probing."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

from h3_gpu import NO_NVENC_PROFILES, gpu_profile

from h3_app.catalog import COMFY_UPSCALE_OPTIONS
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.media_types import VideoMetadata
from h3_app.processes import run_media_process
from h3_app.smear import run_probe, run_stream_copy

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
_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})
_WIDE_GAMUT_PRIMARIES = frozenset({"bt2020", "smpte428", "smpte431", "smpte432"})
_ZSCALE_PRIMARIES = frozenset({
    "bt709", "bt2020", "smpte170m", "smpte240m", "bt470bg", "bt470m",
    "smpte428", "smpte431", "smpte432",
})
_ZSCALE_SDR_TRANSFERS = {
    "bt709": "bt709",
    "smpte170m": "smpte170m",
    "smpte240m": "smpte240m",
    "bt2020-10": "bt2020-10",
    "bt2020_10bit": "bt2020-10",
    "bt2020-12": "bt2020-12",
    "bt2020_12bit": "bt2020-12",
    "iec61966-2-1": "iec61966-2-1",
    "iec61966-2-4": "iec61966-2-4",
    "linear": "linear",
}


def infer_video_color_matrix_and_range(
    *,
    width: int,
    height: int,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> tuple[str | None, str]:
    """Infer ``swscale`` input color matrix and range matching HTML5/ITU playback rules."""
    cs = (color_space or "").strip().lower()
    ct = (color_transfer or "").strip().lower()
    cp = (color_primaries or "").strip().lower()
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
    if cp == "bt2020" or ct in _HDR_TRANSFERS:
        return "bt2020", in_range
    # Untagged YUV: browsers and players decode >=720p / >1024px wide as Rec.709, smaller as Rec.601.
    return ("bt709" if (int(height) >= 720 or int(width) > 1024) else "bt601"), in_range


def hdr_to_bt709_filter(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> str:
    """Return a ``zscale``/``tonemap`` prefix converting HDR or wide-gamut inputs to Rec.709 TV, or ``""`` for SDR."""
    ct = (color_transfer or "").strip().lower()
    cp = (color_primaries or "").strip().lower()
    is_hdr = ct in _HDR_TRANSFERS
    is_wide_gamut = cp in _WIDE_GAMUT_PRIMARIES
    if not is_hdr and not is_wide_gamut:
        return ""
    cs = (color_space or "").strip().lower()
    in_matrix, in_range = infer_video_color_matrix_and_range(
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt,
    )
    if in_matrix is None:
        z_matrix = "gbr"
    elif cs in ("bt2020c", "bt2020_cl"):
        z_matrix = "bt2020c"
    elif in_matrix == "bt2020":
        z_matrix = "bt2020nc"
    elif cs == "smpte240m":
        z_matrix = "smpte240m"
    elif in_matrix == "bt601":
        z_matrix = "smpte170m"
    else:
        z_matrix = "bt709"
    if cp in _ZSCALE_PRIMARIES:
        z_primaries = cp
    elif is_hdr or z_matrix in ("bt2020nc", "bt2020c"):
        z_primaries = "bt2020"
    else:
        z_primaries = "bt709"
    z_range = "full" if in_range == "pc" else "limited"
    if is_hdr:
        return (
            f"zscale=min={z_matrix}:pin={z_primaries}:tin={ct}:rin={z_range}:t=linear:npl=100,"
            "format=gbrpf32le,"
            "zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=limited,"
            "format=yuv444p16le"
        )
    z_transfer = _ZSCALE_SDR_TRANSFERS.get(ct, "bt709")
    return (
        f"zscale=min={z_matrix}:pin={z_primaries}:tin={z_transfer}:rin={z_range}"
        ":m=bt709:p=bt709:t=bt709:r=limited,"
        "format=yuv444p16le"
    )


def bt709_scale_options(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> str:
    """``scale`` filter options that convert any SDR input to Rec.709 TV range cleanly."""
    if (
        width <= 0 and height <= 0 and not color_space and not color_transfer
        and not color_primaries and not color_range and not pix_fmt
    ):
        return ":flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv"
    in_matrix, in_range = infer_video_color_matrix_and_range(
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt,
    )
    matrix_part = f":in_color_matrix={in_matrix}" if in_matrix else ""
    return (
        f":flags=lanczos+accurate_rnd+full_chroma_int"
        f"{matrix_part}:in_range={in_range}:out_color_matrix=bt709:out_range=tv"
    )


def _prepend_hdr_prefix(
    scale_expr: str,
    *,
    options_fn,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
    **extra_opts,
) -> str:
    prefix = hdr_to_bt709_filter(
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt,
    )
    if prefix:
        opts = options_fn(
            width=width, height=height, color_space="bt709", color_range="tv",
            pix_fmt="yuv444p16le", **extra_opts,
        )
        return f"{prefix},{scale_expr}{opts}"
    opts = options_fn(
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt, **extra_opts,
    )
    return f"{scale_expr}{opts}"


def video_color_kwargs(meta: VideoMetadata) -> dict[str, Any]:
    """Extract color-probing keyword arguments from a ``VideoMetadata`` record."""
    return {
        "width": meta.width,
        "height": meta.height,
        "color_space": meta.color_space,
        "color_transfer": meta.color_transfer,
        "color_primaries": meta.color_primaries,
        "color_range": meta.color_range,
        "pix_fmt": meta.pix_fmt,
    }


def bt709_scale_filter(
    target_size: str = "iw:ih",
    *,
    extra: str = "",
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> str:
    """Scale filter (with any HDR/wide-gamut conversion prefix) targeting Rec.709 TV."""
    extra_part = f":{extra.lstrip(':')}" if extra else ""
    return _prepend_hdr_prefix(
        f"scale={target_size}{extra_part}",
        options_fn=bt709_scale_options,
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt,
    )


def bt709_normalize_filter(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
    target_size: str = "iw:ih",
    extra: str = "",
) -> str:
    """Scale/normalize filter producing Rec.709 limited-range ``yuv420p`` frames."""
    extra_part = f":{extra.lstrip(':')}" if extra else ""
    if target_size == "iw:ih" and not extra_part:
        prefix = hdr_to_bt709_filter(
            width=width, height=height, color_space=color_space,
            color_transfer=color_transfer, color_primaries=color_primaries,
            color_range=color_range, pix_fmt=pix_fmt,
        )
        if prefix:
            return f"{prefix},format=yuv420p,{BT709_SETPARAMS}"
    scaled = bt709_scale_filter(
        target_size, extra=extra,
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt,
    )
    return f"{scaled},format=yuv420p,{BT709_SETPARAMS}"


def rgb_input_scale_options(
    *,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
    jpeg: bool = False,
) -> str:
    """``scale`` options so FFmpeg decodes YUV stills using the same matrix as video players."""
    out_matrix = ":out_color_matrix=bt601" if jpeg else ""
    if (
        width <= 0 and height <= 0 and not color_space and not color_transfer
        and not color_primaries and not color_range and not pix_fmt
    ):
        return f":flags=lanczos+accurate_rnd+full_chroma_int{out_matrix}"
    in_matrix, in_range = infer_video_color_matrix_and_range(
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt,
    )
    matrix_part = f":in_color_matrix={in_matrix}" if in_matrix else ""
    return f":flags=lanczos+accurate_rnd+full_chroma_int{matrix_part}:in_range={in_range}{out_matrix}:out_range=pc"


def still_scale_filter(
    target_size: str = "iw:ih",
    *,
    jpeg: bool = False,
    width: int = 0,
    height: int = 0,
    color_space: str = "",
    color_transfer: str = "",
    color_primaries: str = "",
    color_range: str = "",
    pix_fmt: str = "",
) -> str:
    """Scale filter (with any HDR/wide-gamut conversion prefix) for PNG/JPEG frame extraction."""
    return _prepend_hdr_prefix(
        f"scale={target_size}",
        options_fn=rgb_input_scale_options,
        width=width, height=height, color_space=color_space,
        color_transfer=color_transfer, color_primaries=color_primaries,
        color_range=color_range, pix_fmt=pix_fmt, jpeg=jpeg,
    )


def video_color_fields(stream: dict[str, Any]) -> dict[str, Any]:
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "color_space": str(stream.get("color_space") or ""),
        "color_transfer": str(stream.get("color_transfer") or ""),
        "color_primaries": str(stream.get("color_primaries") or ""),
        "color_range": str(stream.get("color_range") or ""),
        "pix_fmt": str(stream.get("pix_fmt") or ""),
    }


def probe_video_color(source: str | Path) -> dict[str, Any]:
    """Best-effort probe of video dimensions and color tags; returns empty defaults if unavailable."""
    path = Path(source)
    if not path.is_file():
        return {}
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,pix_fmt,color_space,color_transfer,color_primaries,color_range",
        "-of", "json", str(path),
    ]
    try:
        proc = run_probe(run_media_process, cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {}
        streams = json.loads(proc.stdout or "{}").get("streams") or []
        if not streams:
            return {}
        stream = streams[0]
        return video_color_fields(stream)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return {}


_ENCODER_CACHE: dict[tuple[str, str], bool] = {}


def clear_encoder_cache() -> None:
    """Clear cached FFmpeg encoder probes (primarily for tests)."""
    _ENCODER_CACHE.clear()


def libx264_preset(default: str = "fast") -> str:
    """Resolve the CPU libx264 preset, matching H3SaveVideoNVENC's H3_LIBX264_PRESET."""
    return os.environ.get("H3_LIBX264_PRESET", default).strip() or default


def has_encoder(name: str) -> bool:
    # A listed NVENC codec can still fail to open on GPUs without encoder
    # hardware (such as A100/H100/H200/B200/B300), or when the container lacks driver access.
    # L4 and L40S include Ada NVENC hardware and are probed normally.
    profile = gpu_profile()
    if name.lower().endswith("_nvenc") and profile in NO_NVENC_PROFILES:
        return False
    cache_key = (name, profile)
    if cache_key in _ENCODER_CACHE:
        return _ENCODER_CACHE[cache_key]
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
    available = proc.returncode == 0
    _ENCODER_CACHE[cache_key] = available
    return available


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
    filters = [
        bt709_normalize_filter(**probe_video_color(source)),
        "minterpolate=fps=48:mi_mode=mci:mc_mode=aobmc:me_mode=bidir",
    ]
    encoder = "h264_nvenc" if has_encoder("h264_nvenc") else "libx264"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source)]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    if encoder == "h264_nvenc":
        cmd += ["-c:v", encoder, "-preset", "p5", "-cq", "19"]
    else:
        cmd += ["-c:v", encoder, "-preset", libx264_preset(), "-crf", "18"]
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


def extract_lossless_audio(source: str | Path, target: Path) -> Path:
    """Copy the entire first audio stream to M4A without decoding or resampling."""
    if target.suffix.lower() != ".m4a" or Path(source).resolve() == target.resolve():
        raise H3Error("Choose a separate M4A file for the original audio.")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.{uuid.uuid4().hex}.partial.m4a")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
           "-map", "0:a:0", "-vn", "-c:a", "copy", str(partial)]
    try:
        proc = run_stream_copy(run_media_process, cmd, timeout=600, partial_outputs=(partial,))
        if proc.returncode or not partial.is_file() or not partial.stat().st_size:
            raise H3Error("Could not copy the original audio to M4A. " + proc.stderr.strip()[-300:])
        partial.replace(target)
        return target
    except FileNotFoundError as exc:
        raise H3Error("Audio stream copying requires Smear or FFmpeg.") from exc
    finally:
        partial.unlink(missing_ok=True)


def probe_audio_seconds(source: Path) -> float | None:
    """Playback length of a generated audio file, or None when it cannot be read."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)]
    try:
        proc = run_probe(run_media_process, cmd, capture_output=True, text=True, timeout=30)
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
        "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,pix_fmt,color_space,color_transfer,color_primaries,color_range:stream_side_data=rotation:format=duration",
        "-of",
        "json",
        str(source),
    ]
    try:
        proc = run_probe(run_media_process, cmd, capture_output=True, text=True, timeout=60)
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
            color_transfer=str(stream.get("color_transfer") or ""),
            color_primaries=str(stream.get("color_primaries") or ""),
            color_range=str(stream.get("color_range") or ""),
            pix_fmt=str(stream.get("pix_fmt") or ""),
            rotation=next((float(item["rotation"]) for item in stream.get("side_data_list", ())
                           if "rotation" in item), 0.0),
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
