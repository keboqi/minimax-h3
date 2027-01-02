"""Optional Smear acceleration for JSON probes and whole-stream copies only."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path


def _tool(name: str) -> str | None:
    if os.environ.get("H3_SMEAR", "").lower() in {"0", "false", "off"}:
        return None
    return shutil.which(name)


def _positive(value) -> bool:
    number = float(value)
    return math.isfinite(number) and number > 0


def _valid_probe(payload, entries: str) -> bool:
    """Reject partial successes before they reach the application's parsers."""
    if not isinstance(payload, dict):
        return False
    if "format=" in entries:
        if not _positive(payload["format"]["duration"]):
            return False
    if not entries.startswith("stream="):
        return True
    streams = payload["streams"]
    if (
        not isinstance(streams, list)
        or not streams
        or not all(isinstance(s, dict) for s in streams)
    ):
        return False
    fields = entries.split(":")[0].removeprefix("stream=").split(",")
    if "codec_type" in fields:
        if not all(s.get("codec_type") for s in streams):
            return False
        video = next(s for s in streams if s["codec_type"] == "video")
    else:
        video = streams[0]
    if int(video["width"]) <= 0 or int(video["height"]) <= 0:
        return False
    if "pix_fmt" in fields and not video.get("pix_fmt"):
        return False
    if "avg_frame_rate" in fields:
        rate = video.get("avg_frame_rate") or video["r_frame_rate"]
        numerator, denominator = rate.split("/")
        if not _positive(numerator) or not _positive(denominator):
            return False
    if "codec_name" in fields and not all(s.get("codec_name") for s in streams):
        return False
    if "channels" in fields and any(
        int(s["channels"]) <= 0 for s in streams if s["codec_type"] == "audio"
    ):
        return False
    if "nb_frames" in fields and video.get("nb_frames") == "0":
        return False
    for side in video.get("side_data_list", []):
        if not math.isfinite(float(side.get("rotation", 0))):
            return False
    return True


def run_probe(run, cmd, *, timeout, **kwargs):
    """Run an explicitly selected JSON metadata query, retaining ffprobe as authority."""
    tool = _tool("smear-probe")
    if tool:
        try:
            proc = run([tool, *cmd[1:]], timeout=timeout, **kwargs)
            if proc.returncode == 0 and _valid_probe(
                json.loads(proc.stdout), cmd[cmd.index("-show_entries") + 1]
            ):
                return proc
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            StopIteration,
        ):
            pass
    return run(cmd, timeout=timeout, **kwargs)


def _valid_container(path: Path, *, faststart: bool) -> bool:
    """Walk MP4 top-level box headers without reading the media payload."""
    size = path.stat().st_size
    offset = 0
    movie = media = False
    with path.open("rb") as stream:
        while offset < size:
            stream.seek(offset)
            header = stream.read(8)
            if len(header) != 8:
                return False
            length = int.from_bytes(header[:4], "big")
            kind = header[4:]
            if length == 1:
                length = int.from_bytes(stream.read(8), "big")
            elif length == 0:
                length = size - offset
            if length < stream.tell() - offset or offset + length > size:
                return False
            if kind == b"moov":
                movie = length > 16
            elif kind == b"mdat":
                if faststart and not movie:
                    return False
                media = length > stream.tell() - offset
            offset += length
    return movie and media


def run_stream_copy(run, cmd, *, timeout, partial_outputs, **kwargs):
    """Only called with an unfiltered whole-track copy to a disposable partial."""
    (partial,) = partial_outputs
    tool = _tool("smear")
    if tool and partial.suffix.lower() in {".mp4", ".m4a"}:
        partial.unlink(missing_ok=True)
        try:
            proc = run(
                [tool, *cmd[1:]],
                timeout=timeout,
                partial_outputs=partial_outputs,
                **kwargs,
            )
            if proc.returncode == 0 and _valid_container(
                partial, faststart="+faststart" in cmd
            ):
                return proc
        except (OSError, subprocess.SubprocessError):
            pass
        partial.unlink(missing_ok=True)
    return run(cmd, timeout=timeout, partial_outputs=partial_outputs, **kwargs)
