"""A video from Media as a storyboard scene: probing it, fitting it to the canvas, cutting its tail.

All of it is ffmpeg on the CPU. The tail clip is what the next scene's own graph encodes into
the AV latent it continues from, so nothing here needs the GPU or a model.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from h3_app.errors import H3Error
from h3_app.media_tools import (
    BT709_SETPARAMS,
    BT709_VUI_ARGS,
    bt709_normalize_filter,
    bt709_scale_filter,
    probe_video_color,
    still_scale_filter,
    video_color_fields,
)
from h3_app.processes import run_media_process

from .model import CROP, FPS, RESIZE, TAIL_FRAMES

AUDIO_RATE = 48000


def _run_media(cmd: list[str], *, timeout: int, partial_outputs: tuple[Path, ...] = ()):
    try:
        return run_media_process(
            cmd,
            timeout=timeout,
            partial_outputs=partial_outputs,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise H3Error("FFmpeg/FFprobe isn't installed in this environment.") from exc


def _optional_float(value: Any) -> float | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _stream_end(stream: dict[str, Any] | None, format_start: float, *, clamp_start: bool = True) -> float | None:
    if not isinstance(stream, dict):
        return None
    duration = _optional_float(stream.get("duration"))
    if duration is None or duration <= 0:
        return None
    stream_start = _optional_float(stream.get("start_time")) or 0.0
    offset = stream_start - format_start
    if clamp_start:
        return max(0.0, offset) + duration
    return max(0.0, offset + duration)


def _probe_stream_ends(path: str | Path) -> tuple[float | None, float | None]:
    """Return ``(video_end, audio_end)`` relative to the container's non-negative start time."""
    process = _run_media(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,start_time,duration:format=start_time,duration", "-of", "json", str(path)],
        timeout=60,
    )
    if process.returncode != 0:
        return None, None
    try:
        data = json.loads(process.stdout or "{}")
    except ValueError:
        return None, None
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    format_start = max(0.0, _optional_float(fmt.get("start_time")) or 0.0)
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return (
        _stream_end(video, format_start, clamp_start=False),
        _stream_end(audio, format_start, clamp_start=False),
    )


def probe(path: str | Path) -> dict[str, Any]:
    """Width, height, length in seconds and whether the file has a soundtrack."""
    process = _run_media(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,start_time,duration:stream_side_data=rotation:format=start_time,duration",
         "-of", "json", str(path)],
        timeout=60,
    )
    try:
        data = json.loads(process.stdout or "{}")
        streams = data.get("streams") or []
        fmt = data.get("format") or {}
        video = next(stream for stream in streams if stream.get("codec_type") == "video")
        width, height = int(video["width"]), int(video["height"])
        rotation = next((int(side.get("rotation", 0)) for side in video.get("side_data_list") or []
                         if "rotation" in side), 0)
        if abs(rotation) % 180 == 90:
            width, height = height, width
        format_start = max(0.0, _optional_float(fmt.get("start_time")) or 0.0)
        seconds = _stream_end(video, format_start) or 0.0
        if seconds <= 0:
            seconds = float(fmt["duration"])
    except (StopIteration, KeyError, TypeError, ValueError) as exc:
        raise H3Error(f"{Path(path).name} isn't a video ffmpeg can read.") from exc
    if process.returncode != 0 or width <= 0 or height <= 0 or seconds <= 0:
        raise H3Error(f"{Path(path).name} isn't a video ffmpeg can read.")
    return {"width": width, "height": height, "seconds": round(seconds, 3),
            "audio": any(stream.get("codec_type") == "audio" for stream in streams)}


def fit_filter(
    fit: str,
    width: int,
    height: int,
    *,
    scale_options: str = ":flags=lanczos",
    color: dict[str, Any] | None = None,
) -> str:
    """Resize stretches the whole frame onto the canvas; Crop covers it and cuts the overflow, centred."""
    if fit == RESIZE:
        scaled = (
            bt709_scale_filter(f"{width}:{height}", **color)
            if color is not None else f"scale={width}:{height}{scale_options}"
        )
        return f"{scaled},setsar=1"
    if fit == CROP:
        extra = "force_original_aspect_ratio=increase:force_divisible_by=2"
        scaled = (
            bt709_scale_filter(f"{width}:{height}", extra=extra, **color)
            if color is not None else f"scale={width}:{height}:{extra}{scale_options}"
        )
        return f"{scaled},crop={width}:{height},setsar=1"
    raise H3Error(f"Unknown fit {fit!r}.")


def frame_count(start: float, end: float) -> int:
    return int(round((float(end) - float(start)) * FPS))


def _ffmpeg(arguments: list[str], output: Path, failure: str, *, timeout: int) -> Path:
    """Run ffmpeg into a partial file beside ``output``; only a non-empty result replaces it."""
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    process = _run_media(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments, str(partial)],
        timeout=timeout, partial_outputs=(partial,),
    )
    if process.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
        partial.unlink(missing_ok=True)
        raise H3Error(f"{failure}: " + ((process.stderr or "").strip()[-300:] or "ffmpeg failed"))
    partial.replace(output)
    return output


def _parse_fps(value: str | None) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None
    if "/" in value:
        num, den = value.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else None
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def _can_stream_copy(source: str | Path, *, start: float, end: float, width: int, height: int, has_audio: bool) -> bool:
    """True when ``source`` already matches the 24 fps H.264/AAC canvas with no trim or color conversion needed."""
    if not has_audio or float(start) > 0.01:
        return False
    process = _run_media(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,channels,color_transfer,color_primaries,color_space,color_range,start_time,duration"
         ":stream_side_data=rotation:format=start_time,duration",
         "-of", "json", str(source)],
        timeout=30,
    )
    if process.returncode != 0:
        return False
    try:
        data = json.loads(process.stdout or "{}")
        streams = data.get("streams") or []
        fmt = data.get("format") or {}
        video = next(s for s in streams if s.get("codec_type") == "video")
        audio = next(s for s in streams if s.get("codec_type") == "audio")
    except (ValueError, StopIteration, TypeError):
        return False
    rotation = next((int(side.get("rotation", 0)) for side in video.get("side_data_list") or []
                     if "rotation" in side), 0)
    if abs(rotation) % 180 != 0:
        return False
    if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p":
        return False
    if int(video.get("width") or 0) != int(width) or int(video.get("height") or 0) != int(height):
        return False
    # Require explicit BT.709 TV range so untagged or HDR clips still go through BT.709 normalization.
    if (video.get("color_space") != "bt709" or video.get("color_range") != "tv"
            or video.get("color_transfer") in ("smpte2084", "arib-std-b67")):
        return False
    fps = _parse_fps(video.get("avg_frame_rate")) or _parse_fps(video.get("r_frame_rate"))
    if fps is None or not (23.95 <= fps <= 24.05):
        return False
    if audio.get("codec_name") != "aac" or int(audio.get("channels") or 0) != 2:
        return False
    format_start = max(0.0, _optional_float(fmt.get("start_time")) or 0.0)
    duration = _stream_end(video, format_start) or _optional_float(fmt.get("duration")) or 0.0
    if duration <= 0 or abs(float(end) - duration) > 0.05:
        return False
    return True


def conform(source: str | Path, output: Path, *, start: float, end: float, fit: str, width: int, height: int,
            has_audio: bool) -> Path:
    """The In–Out range at 24 fps on the storyboard's canvas, always with a stereo soundtrack.

    Joining takes maps every clip's video and audio, so a silent source gets a silent track.
    """
    if _can_stream_copy(source, start=start, end=end, width=width, height=height, has_audio=has_audio):
        return _ffmpeg(
            ["-i", str(source), "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-movflags", "+faststart"],
            output, "Couldn't prepare the clip", timeout=600,
        )
    frames = frame_count(start, end)
    # Non-24-fps rounding or a slightly shorter AAC stream (<= 100 ms) would make ``apad``
    # append digital silence at the end of the clip and its continuation tail; floor to the
    # last complete frame covered by both streams without dropping a qualifying clip below TAIL_FRAMES.
    min_frames = TAIL_FRAMES if frames >= TAIL_FRAMES else 1
    video_end, audio_end = _probe_stream_ends(source)
    for stream_end, max_overhang in (
        (audio_end if has_audio else None, 0.10),
        (video_end, 0.05),
    ):
        if stream_end is None:
            continue
        avail = stream_end - float(start)
        overhang = (frames / FPS) - avail
        if 0.0 < overhang <= max_overhang:
            clamped = int(math.floor(avail * FPS + 0.02))
            if clamped >= min_frames:
                frames = min(frames, clamped)
    inputs = ["-ss", f"{float(start):.3f}", "-t", f"{float(end) - float(start) + 1:.3f}", "-i", str(source)]
    if has_audio:
        audio = ["-map", "0:a:0", "-af", f"aresample={AUDIO_RATE},apad", "-ac", "2"]
    else:
        inputs += ["-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo"]
        audio = ["-map", "1:a:0"]
    return _ffmpeg(
        [*inputs, "-map", "0:v:0",
         "-vf", f"fps={FPS},{fit_filter(fit, width, height, color=probe_video_color(source))},format=yuv420p,{BT709_SETPARAMS}",
         *audio, "-frames:v", str(frames), "-t", f"{frames / FPS:.6f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
         *BT709_VUI_ARGS, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"],
        output, "Couldn't prepare the clip", timeout=3600,
    )


def cut_tail(conformed: str | Path, output: Path, *, frames: int) -> Path:
    """The conformed clip's last ``TAIL_FRAMES`` frames and their sound, losslessly, for the next scene."""
    if frames < TAIL_FRAMES:
        raise H3Error(f"The clip needs at least {TAIL_FRAMES} frames for a scene to continue it.")
    first = frames - TAIL_FRAMES
    norm = bt709_normalize_filter(**probe_video_color(conformed))
    # Fresh timestamps at 24 fps: keeping the trimmed ones leaves the last frame without a duration.
    return _ffmpeg(
        ["-i", str(conformed),
         "-vf", f"trim=start_frame={first}:end_frame={frames},setpts=N/({FPS}*TB),{norm}", "-r", str(FPS),
         "-af", f"atrim=start={first / FPS:.6f}:end={frames / FPS:.6f},asetpts=PTS-STARTPTS",
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", *BT709_VUI_ARGS, "-c:a", "pcm_s16le"],
        output, "Couldn't cut the clip's ending", timeout=600,
    )


@lru_cache(maxsize=512)
def _probe_take(path: Path, signature: tuple[int, ...]) -> tuple[int, dict[str, Any]]:
    """Count packets and read color in one pass. The file signature invalidates replaced takes."""
    process = _run_media(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets,width,height,pix_fmt,color_space,color_transfer,color_primaries,color_range",
         "-of", "json", str(path)],
        timeout=120,
    )
    try:
        stream = json.loads(process.stdout)["streams"][0]
        frames = int(stream["nb_read_packets"])
        if process.returncode or frames <= 0:
            raise ValueError
        return frames, video_color_fields(stream)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise H3Error(f"Couldn't count the frames of {path.name}.") from exc


def take_metadata(path: str | Path) -> tuple[int, dict[str, Any]]:
    source = Path(path).absolute()
    try:
        stat = source.stat()
    except OSError as exc:
        raise H3Error(f"Couldn't read {source.name}.") from exc
    frames, color = _probe_take(source, (stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns))
    return frames, color.copy()


def video_frame_total(path: str | Path) -> int:
    """The exact number of video frames in a file (packets, so no decoding)."""
    return take_metadata(path)[0]


def still(source: str | Path, seconds: float | None, output: Path, *, width: int = 640) -> Path:
    """One frame as a small JPEG. Pass None to extract the final decoded video frame."""
    color = probe_video_color(source)
    target = f"'min({width},iw)':-2"
    scaled = still_scale_filter(target, jpeg=True, **color) if color else f"scale={target}"
    seek = [] if seconds is None else ["-ss", f"{max(0.0, float(seconds)):.3f}"]
    # Overwrite the same JPEG for each frame so the result follows the video end,
    # even when the audio runs longer or the frame rate varies.
    frames = ["-fps_mode", "passthrough", "-update", "1"] if seconds is None else ["-frames:v", "1"]
    failure = (
        "Couldn't read the final frame of the clip" if seconds is None
        else f"No frame at {seconds:.2f} seconds of the clip"
    )
    return _ffmpeg(
        [*seek, "-i", str(source), "-map", "0:v:0", *frames, "-vf", scaled, "-q:v", "3"],
        output, failure, timeout=60,
    )
