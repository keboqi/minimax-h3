"""Managed Media library paths, inventory, thumbnails and resolution text."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import EllipsisType
from urllib.parse import quote

from h3_app.catalog import (
    AUDIO_EXTENSIONS,
    KANDINSKY3D_3D,
    LAYER_DECOMPOSITION,
    LAYER_STAGING,
    MEDIA_IMAGE_EXTENSIONS,
    MODEL_3D_EXTENSIONS,
    UNLIMITED_SVG,
    VIDEO_EXTENSIONS,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.processes import run_media_process
from h3_app.smear import run_probe
from h3_app.provenance import read_snapshot

_GALLERY_RESOLUTION_CACHE = {}
_GALLERY_RESOLUTION_CACHE_LOCK = Lock()


@dataclass(frozen=True)
class AssetInventory:
    """Ordered catalog records, or paths supplied by an explicit scan."""

    kind: str
    paths: tuple[Path, ...]
    records: tuple[dict, ...] = ()
    total: int | None = None


@dataclass(frozen=True)
class AssetPage:
    """A bounded gallery scan; presentation text never controls pagination.

    The cursor counts scanned files, including unavailable thumbnails. This
    prevents missing previews from trapping the UI on the same page.
    """

    items: tuple[tuple[str, str], ...]
    paths: tuple[str, ...]
    total: int
    next_cursor: int | None
    kind: str
    unavailable: int = 0
    preparing: int = 0

    def __post_init__(self):
        if len(self.items) != len(self.paths):
            raise ValueError("Gallery previews and selectable paths must align.")
        if self.total < len(self.paths) or self.total < 0:
            raise ValueError("Invalid gallery total.")
        if self.next_cursor is not None and not 0 <= self.next_cursor < self.total:
            raise ValueError("Invalid gallery cursor.")

    @property
    def status(self) -> str:
        detail = f"Showing {len(self.items)} of {self.total} generated {self.kind}"
        if self.unavailable:
            plural = "s" if self.unavailable != 1 else ""
            detail += f" · {self.unavailable} thumbnail{plural} unavailable"
        if self.preparing:
            detail += f" · Preparing {self.preparing} previews…"
        return detail

    def as_ui_values(self) -> tuple[list[tuple[str, str]], list[str], str]:
        return list(self.items), list(self.paths), self.status

    @classmethod
    def from_scan(cls, items, paths, total, limit, kind, unavailable=0, preparing=0):
        scanned = min(max(0, int(limit)), total)
        return cls(
            tuple(items),
            tuple(paths),
            total,
            scanned if scanned < total else None,
            kind,
            unavailable,
            preparing,
        )


def video_download_path(video: str | Path, *, runtime: RuntimeConfig) -> str:
    """Return a safe, public route for a generated video on this server."""
    resolved = managed_video_path(video, require_file=False, runtime=runtime)
    for bucket, root in (
        ("comfy", runtime.output_dir.resolve()),
        ("gradio", runtime.outputs_dir.resolve()),
    ):
        if resolved.is_relative_to(root):
            relative = resolved.relative_to(root).as_posix()
            return f"/downloads/{bucket}/{quote(relative, safe='/')}"
    raise H3Error("Generated video is outside the configured output directories.")


def managed_video_path(
    video: str | Path, *, require_file: bool = True, runtime: RuntimeConfig
) -> Path:
    """Resolve a video only when it belongs to a managed output directory."""
    resolved = Path(video).resolve()
    roots = (runtime.output_dir.resolve(), runtime.outputs_dir.resolve())
    if (
        resolved.suffix.lower() not in VIDEO_EXTENSIONS
        or ".processing" in resolved.parts
        or not any(resolved.is_relative_to(root) for root in roots)
        or (require_file and not resolved.is_file())
    ):
        raise H3Error("Video is not a managed generated output.")
    return resolved


def image_download_path(image: str | Path, *, runtime: RuntimeConfig) -> str:
    """Return a safe, public route for a generated image on this server."""
    resolved = managed_image_path(image, require_file=False, runtime=runtime)
    for bucket, root in (
        ("comfy", runtime.output_dir.resolve()),
        ("gradio", runtime.outputs_dir.resolve()),
    ):
        if resolved.is_relative_to(root):
            relative = resolved.relative_to(root).as_posix()
            return f"/downloads/{bucket}/{quote(relative, safe='/')}"
    raise H3Error("Generated image is outside the configured output directories.")


def managed_image_path(
    image: str | Path, *, require_file: bool = True, runtime: RuntimeConfig
) -> Path:
    """Resolve an image only when it belongs to a managed output directory."""
    resolved = Path(image).resolve()
    roots = (runtime.output_dir.resolve(), runtime.outputs_dir.resolve())
    thumbnail_root = runtime.gallery_thumbnails_dir.resolve()
    if (
        resolved.suffix.lower() not in MEDIA_IMAGE_EXTENSIONS
        or ".processing" in resolved.parts
        or ".virtual-hosts" in resolved.parts
        or resolved.parent.name == LAYER_STAGING
        or resolved.is_relative_to(thumbnail_root)
        or not any(resolved.is_relative_to(root) for root in roots)
        or (require_file and not resolved.is_file())
    ):
        raise H3Error("Image is not a managed generated output.")
    return resolved


def audio_download_path(audio: str | Path, *, runtime: RuntimeConfig) -> str:
    """Return a safe, public route for a generated audio file on this server."""
    resolved = managed_audio_path(audio, require_file=False, runtime=runtime)
    for bucket, root in (
        ("comfy", runtime.output_dir.resolve()),
        ("gradio", runtime.outputs_dir.resolve()),
    ):
        if resolved.is_relative_to(root):
            relative = resolved.relative_to(root).as_posix()
            return f"/downloads/{bucket}/{quote(relative, safe='/')}"
    raise H3Error("Generated audio is outside the configured output directories.")


def managed_audio_path(
    audio: str | Path, *, require_file: bool = True, runtime: RuntimeConfig
) -> Path:
    """Resolve audio only when it belongs to a managed output directory."""
    resolved = Path(audio).resolve()
    roots = (runtime.output_dir.resolve(), runtime.outputs_dir.resolve())
    if (
        resolved.suffix.lower() not in AUDIO_EXTENSIONS
        or ".processing" in resolved.parts
        or not any(resolved.is_relative_to(root) for root in roots)
        or (require_file and not resolved.is_file())
    ):
        raise H3Error("Audio is not a managed generated output.")
    return resolved


def _gallery_paths(extensions, *, limit, runtime, exclude_thumbnails=False, strict=False):
    """Walk once without statting sidecars or descending into preview/work dirs."""
    media = {}
    thumbnail_root = runtime.gallery_thumbnails_dir.resolve()
    scanned_roots = set()
    for root in (runtime.output_dir, runtime.outputs_dir):
        try:
            is_directory = stat.S_ISDIR(root.stat().st_mode)
        except FileNotFoundError:
            continue
        except OSError:
            if strict:
                raise
            continue
        if not is_directory or ".processing" in root.parts:
            continue
        resolved_root = root.resolve()
        if resolved_root in scanned_roots:
            continue
        scanned_roots.add(resolved_root)
        directories = [resolved_root]
        while directories:
            directory = directories.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        candidate = directory / entry.name
                        if entry.is_dir(follow_symlinks=False):
                            # Work, preview and staging folders; .dub-player holds a dub's player tracks.
                            if entry.name not in {".processing", ".virtual-hosts", ".remake", ".gallery_thumbnails", ".gallery-thumbnails", ".h3-workspace", ".dub-player", ".storyboard", ".soundstage", LAYER_STAGING} and not candidate.is_relative_to(thumbnail_root):
                                directories.append(candidate)
                            continue
                        if candidate.suffix.lower() not in extensions:
                            continue
                        try:
                            info = entry.stat()
                            # scandir paths are already rooted at the canonical
                            # directory. Only a file symlink needs another resolve.
                            resolved = candidate.resolve() if entry.is_symlink() else candidate
                            if stat.S_ISREG(info.st_mode) and resolved.is_relative_to(resolved_root) and not (exclude_thumbnails and resolved.is_relative_to(thumbnail_root)):
                                media[resolved] = (resolved, info.st_mtime)
                        except OSError as exc:
                            if strict and not isinstance(exc, FileNotFoundError):
                                raise
                            continue
            except OSError as exc:
                if strict and not isinstance(exc, FileNotFoundError):
                    raise
                continue
    ordered = [
        path
        for path, _ in sorted(media.values(), key=lambda item: item[1], reverse=True)
    ]
    return ordered if limit is None else ordered[: max(0, int(limit))]


def gallery_video_paths(
    *, limit: int | None | EllipsisType = ..., runtime: RuntimeConfig, strict=False
) -> list[Path]:
    """Return generated videos, optionally limited to the newest entries."""
    return _gallery_paths(
        VIDEO_EXTENSIONS,
        limit=runtime.gallery_limit if limit is Ellipsis else limit,
        runtime=runtime,
        strict=strict,
    )


def gallery_image_paths(
    *, limit: int | None | EllipsisType = ..., runtime: RuntimeConfig, strict=False
) -> list[Path]:
    """Return generated images, optionally limited to the newest entries."""
    return _gallery_paths(
        MEDIA_IMAGE_EXTENSIONS,
        limit=runtime.gallery_limit if limit is Ellipsis else limit,
        runtime=runtime,
        exclude_thumbnails=True,
        strict=strict,
    )


def gallery_audio_paths(
    *, limit: int | None | EllipsisType = ..., runtime: RuntimeConfig, strict=False
) -> list[Path]:
    """Return generated audio files, optionally limited to the newest entries."""
    return _gallery_paths(
        AUDIO_EXTENSIONS,
        limit=runtime.gallery_limit if limit is Ellipsis else limit,
        runtime=runtime,
        strict=strict,
    )


def gallery_audio_thumbnail(audio: Path, *, runtime: RuntimeConfig) -> Path | None:
    """Create a cached visual card so audio entries fit the shared gallery grid."""
    try:
        from PIL import Image, ImageDraw

        source_mtime = audio.stat().st_mtime
        thumbnail = gallery_audio_thumbnail_path(audio, runtime=runtime)
        if thumbnail.is_file() and thumbnail.stat().st_mtime >= source_mtime:
            return thumbnail
        runtime.gallery_thumbnails_dir.mkdir(parents=True, exist_ok=True)
        canvas = Image.new("RGB", (480, 270), (18, 24, 38))
        draw = ImageDraw.Draw(canvas)
        digest = hashlib.sha256(str(audio.resolve()).encode("utf-8")).digest()
        center_y = 132
        for index in range(48):
            height = 18 + digest[index % len(digest)] % 78
            x = 28 + index * 9
            color = (78, 170 + digest[index % len(digest)] % 60, 220)
            draw.rounded_rectangle(
                (x, center_y - height // 2, x + 5, center_y + height // 2),
                radius=2,
                fill=color,
            )
        draw.text((28, 28), "AUDIO", fill=(225, 235, 248))
        display_name = audio.name if len(audio.name) <= 52 else f"{audio.name[:49]}..."
        draw.text((28, 230), display_name, fill=(172, 188, 210))
        temporary = thumbnail.with_name(f"{thumbnail.stem}.{uuid.uuid4().hex}.tmp.png")
        canvas.save(temporary, format="PNG")
        temporary.replace(thumbnail)
        return thumbnail
    except (OSError, TypeError, ValueError):
        return None


def gallery_audio_thumbnail_path(audio: str | Path, *, runtime: RuntimeConfig) -> Path:
    cache_key = hashlib.sha256(str(Path(audio).resolve()).encode("utf-8")).hexdigest()[
        :24
    ]
    return runtime.gallery_thumbnails_dir / f"audio-{cache_key}.png"


def gallery_image_thumbnail(image: Path, *, runtime: RuntimeConfig) -> Path | None:
    """Create a cached, bounded preview without serving the source image."""
    temporary: Path | None = None
    try:
        source_mtime = image.stat().st_mtime
        thumbnail = gallery_image_thumbnail_path(image, runtime=runtime)
        if thumbnail.is_file() and thumbnail.stat().st_mtime >= source_mtime:
            return thumbnail
        runtime.gallery_thumbnails_dir.mkdir(parents=True, exist_ok=True)
        if image.suffix.lower() == ".svg":
            temporary = thumbnail.with_name(f"{thumbnail.stem}.{uuid.uuid4().hex}.tmp.svg")
            shutil.copyfile(image, temporary)
            temporary.replace(thumbnail)
            return thumbnail
        if image.suffix.lower() in MODEL_3D_EXTENSIONS:
            from PIL import Image, ImageDraw, ImageOps

            temporary = thumbnail.with_name(f"{thumbnail.stem}.{uuid.uuid4().hex}.tmp.jpg")
            preview_sidecar = image.with_name(f"{image.name}.preview")
            if preview_sidecar.is_file():
                with Image.open(preview_sidecar) as opened:
                    preview = ImageOps.exif_transpose(opened)
                    preview.thumbnail((480, 480), Image.Resampling.LANCZOS)
                    if preview.mode != "RGB":
                        canvas = Image.new("RGB", preview.size, (16, 22, 34))
                        if "A" in preview.getbands():
                            canvas.paste(preview, mask=preview.getchannel("A"))
                        else:
                            canvas.paste(preview)
                        preview = canvas
                    preview.save(temporary, format="JPEG", quality=85)
                temporary.replace(thumbnail)
                return thumbnail
            canvas = Image.new("RGB", (480, 320), (16, 22, 34))
            draw = ImageDraw.Draw(canvas)
            # Clean isometric cube emblem for imported GLBs without a rendered preview sidecar.
            cx, cy, r = 240, 148, 66
            top = [(cx, cy - r), (cx + int(r * 0.87), cy - r // 2), (cx, cy), (cx - int(r * 0.87), cy - r // 2)]
            left = [(cx - int(r * 0.87), cy - r // 2), (cx, cy), (cx, cy + r), (cx - int(r * 0.87), cy + r // 2)]
            right = [(cx + int(r * 0.87), cy - r // 2), (cx + int(r * 0.87), cy + r // 2), (cx, cy + r), (cx, cy)]
            draw.polygon(top, fill=(72, 168, 224), outline=(148, 214, 248))
            draw.polygon(left, fill=(38, 102, 152), outline=(112, 184, 226))
            draw.polygon(right, fill=(52, 134, 192), outline=(128, 200, 238))
            draw.text((24, 24), "3D GLB", fill=(224, 238, 252))
            display_name = image.name if len(image.name) <= 48 else f"{image.name[:45]}..."
            draw.text((24, 282), display_name, fill=(164, 184, 208))
            canvas.save(temporary, format="JPEG", quality=85)
            temporary.replace(thumbnail)
            return thumbnail
        from PIL import Image, ImageOps

        temporary = thumbnail.with_name(f"{thumbnail.stem}.{uuid.uuid4().hex}.tmp.jpg")
        with Image.open(image) as opened:
            opened.draft("RGB", (480, 480))
            preview = ImageOps.exif_transpose(opened)
            preview.thumbnail((480, 480), Image.Resampling.LANCZOS)
            if preview.mode != "RGB":
                canvas = Image.new("RGB", preview.size, (18, 24, 38))
                if "A" in preview.getbands():
                    canvas.paste(preview, mask=preview.getchannel("A"))
                else:
                    canvas.paste(preview)
                preview = canvas
            preview.save(temporary, format="JPEG", quality=82)
        temporary.replace(thumbnail)
        return thumbnail
    except (OSError, TypeError, ValueError):
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        return None


def gallery_image_thumbnail_path(image: str | Path, *, runtime: RuntimeConfig) -> Path:
    resolved = Path(image).resolve()
    cache_key = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
    suffix = ".svg" if resolved.suffix.lower() == ".svg" else ".jpg"
    return runtime.gallery_thumbnails_dir / f"image-{cache_key}{suffix}"


def gallery_placeholder_path(media: str | Path, *, kind: str, runtime: RuntimeConfig) -> Path:
    cache_key = hashlib.sha256(str(Path(media).resolve()).encode("utf-8")).hexdigest()[:24]
    return runtime.gallery_thumbnails_dir / f"{kind.lower()}-{cache_key}-unavailable.png"


def gallery_placeholder(
    media: Path, *, kind: str, runtime: RuntimeConfig
) -> Path | None:
    """Keep an unreadable item selectable without exposing its full media file."""
    try:
        from PIL import Image, ImageDraw

        thumbnail = gallery_placeholder_path(media, kind=kind, runtime=runtime)
        if thumbnail.is_file():
            return thumbnail
        runtime.gallery_thumbnails_dir.mkdir(parents=True, exist_ok=True)
        canvas = Image.new("RGB", (480, 270), (18, 24, 38))
        draw = ImageDraw.Draw(canvas)
        draw.text((28, 28), kind.upper(), fill=(225, 235, 248))
        draw.text((28, 230), "Preview unavailable", fill=(172, 188, 210))
        temporary = thumbnail.with_name(f"{thumbnail.stem}.{uuid.uuid4().hex}.tmp.png")
        canvas.save(temporary, format="PNG")
        temporary.replace(thumbnail)
        return thumbnail
    except (OSError, TypeError, ValueError):
        return None


def gallery_thumbnail(video: Path, *, runtime: RuntimeConfig) -> Path | None:
    """Create a small cached poster image for a video."""
    temporary: Path | None = None
    try:
        video_mtime = video.stat().st_mtime
        thumbnail = gallery_thumbnail_path(video, runtime=runtime)
        cache_key = thumbnail.stem
        if thumbnail.is_file() and thumbnail.stat().st_mtime >= video_mtime:
            return thumbnail

        if shutil.which("ffmpeg") is None:
            return None
        runtime.gallery_thumbnails_dir.mkdir(parents=True, exist_ok=True)
        temporary = (
            runtime.gallery_thumbnails_dir / f"{cache_key}.{uuid.uuid4().hex}.tmp.jpg"
        )
        temporary.unlink(missing_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-ss",
            "0.1",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            "scale=480:-2:force_original_aspect_ratio=decrease",
            "-threads",
            "1",
            str(temporary),
        ]
        proc = run_media_process(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            partial_outputs=(temporary,),
        )
        if proc.returncode != 0 or not temporary.is_file():
            temporary.unlink(missing_ok=True)
            return None
        temporary.replace(thumbnail)
        return thumbnail
    except (OSError, subprocess.TimeoutExpired):
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        return None


def gallery_thumbnail_path(video: str | Path, *, runtime: RuntimeConfig) -> Path:
    cache_key = hashlib.sha256(str(Path(video).resolve()).encode("utf-8")).hexdigest()[
        :24
    ]
    return runtime.gallery_thumbnails_dir / f"{cache_key}.jpg"


def gallery_video_resolution(
    video: Path, *, runtime: RuntimeConfig
) -> tuple[int, int] | None:
    """Return cached source dimensions without decoding the full video."""
    try:
        resolved = video.resolve()
        stat = resolved.stat()
    except OSError:
        return None
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    with _GALLERY_RESOLUTION_CACHE_LOCK:
        if cache_key in _GALLERY_RESOLUTION_CACHE:
            return _GALLERY_RESOLUTION_CACHE[cache_key]

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        str(resolved),
    ]
    resolution: tuple[int, int] | None = None
    try:
        proc = run_probe(run_media_process, cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            stream = json.loads(proc.stdout)["streams"][0]
            width, height = int(stream["width"]), int(stream["height"])
            if width > 0 and height > 0:
                resolution = (width, height)
    except (
        IndexError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
        subprocess.TimeoutExpired,
    ):
        pass

    with _GALLERY_RESOLUTION_CACHE_LOCK:
        if len(_GALLERY_RESOLUTION_CACHE) >= runtime.gallery_metadata_cache_limit:
            _GALLERY_RESOLUTION_CACHE.clear()
        _GALLERY_RESOLUTION_CACHE[cache_key] = resolution
    return resolution


def gallery_resolution_text(video: Path, *, runtime: RuntimeConfig) -> str:
    resolution = gallery_video_resolution(video, runtime=runtime)
    return (
        f"{resolution[0]}×{resolution[1]}" if resolution else "resolution unavailable"
    )


def _svg_dimensions(svg_path: Path) -> tuple[int, int] | None:
    import re
    from xml.etree import ElementTree

    try:
        root = ElementTree.fromstring(svg_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ElementTree.ParseError):
        return None

    def _px(raw: str | None) -> int | None:
        if not raw:
            return None
        match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*$", str(raw))
        if not match:
            return None
        val = round(float(match.group(1)))
        return val if val > 0 else None

    w, h = _px(root.attrib.get("width")), _px(root.attrib.get("height"))
    if w and h:
        return w, h
    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if view_box:
        parts = re.split(r"[\s,]+", view_box.strip())
        if len(parts) == 4:
            try:
                vw, vh = round(float(parts[2])), round(float(parts[3]))
                if vw > 0 and vh > 0:
                    return vw, vh
            except ValueError:
                pass
    return None


def gallery_image_resolution(image: Path) -> tuple[int, int] | None:
    """Read an image's display dimensions, honoring EXIF orientation."""
    if image.suffix.lower() in MODEL_3D_EXTENSIONS:
        return None
    if image.suffix.lower() == ".svg":
        return _svg_dimensions(image)
    try:
        from PIL import Image

        with Image.open(image) as opened:
            width, height = opened.size
            if opened.getexif().get(274) in {5, 6, 7, 8}:
                width, height = height, width
        if width > 0 and height > 0:
            return int(width), int(height)
    except (OSError, TypeError, ValueError):
        pass
    return None


def gallery_image_resolution_text(image: Path) -> str:
    if image.suffix.lower() in MODEL_3D_EXTENSIONS:
        snapshot = read_snapshot(image) or {}
        settings = snapshot.get("settings") if isinstance(snapshot.get("settings"), dict) else {}
        faces = settings.get("faces")
        if isinstance(faces, (int, float)) and faces > 0:
            return f"{int(faces):,} tris · 3D GLB"
        return "3D GLB"
    resolution = gallery_image_resolution(image)
    return (
        f"{resolution[0]}×{resolution[1]}" if resolution else "resolution unavailable"
    )


def generated_image_family(image: str | Path, *, runtime: RuntimeConfig) -> str:
    """Identify common generated-image sources from their managed output path."""
    resolved = Path(image).resolve()
    output_root = runtime.output_dir.resolve()
    outputs_root = runtime.outputs_dir.resolve()
    if resolved.is_relative_to(output_root):
        relative = resolved.relative_to(output_root)
        lowered = "/".join(relative.parts).lower()
        if "qwen_image21" in resolved.name.lower():
            return "Qwen Image 2.1"
        if resolved.name.lower().startswith("flux3_"):
            return "FLUX 3 Image Klein"
        if resolved.name.lower().startswith("moss_image_"):
            return "MOSS-Image"
        if resolved.name.lower().startswith("fibo2_"):
            return "Fibo 2.0"
        if resolved.name.lower().startswith("ming_image_"):
            return "Ming-Image 0.2 Design"
        if resolved.name.lower().startswith("ming_layers_"):
            return LAYER_DECOMPOSITION
        if resolved.name.lower().startswith("unlimited_svg_"):
            return UNLIMITED_SVG
        if resolved.name.lower().startswith("kandinsky3d_") or resolved.suffix.lower() in MODEL_3D_EXTENSIONS:
            snapshot = read_snapshot(resolved) or {}
            if snapshot.get("family"):
                return str(snapshot["family"])
            return "Kandinsky3D"
        if resolved.name.lower().startswith("nemotron_image_"):
            return "Nemotron-Labs-Image 30B"
        if resolved.name.lower().startswith("ideogram46_"):
            return "Ideogram 4.6 Dev"
        if resolved.name.lower().startswith("gpt_image_"):
            return "GPT Image"
        if resolved.name.lower().startswith("nano_banana_"):
            return "Nano Banana"
        if resolved.name.lower().startswith("mai_image_"):
            return "MAI-Image"
        if "/input_upscale/" in f"/{lowered}/":
            # CQ and SeedVR2 share this directory. Prefer provenance so older
            # CQ outputs also receive their actual processing family.
            snapshot = read_snapshot(resolved) or {}
            if (
                snapshot.get("family") == "CQ image enhancement"
                or resolved.name.lower().startswith("cq_image_")
            ):
                return "CQ image enhancement"
            return "SeedVR2"
        if relative.parts and relative.parts[0].lower() == "h3":
            return "MiniMax H3"
    if resolved.is_relative_to(outputs_root):
        relative = resolved.relative_to(outputs_root)
        if relative.parts and relative.parts[0].lower() == "imports":
            return "Imported"
    return "Generated image"


def generated_audio_family(audio: str | Path, *, runtime: RuntimeConfig) -> str:
    """Identify generated audio families from their managed filename and path."""
    resolved = Path(audio).resolve()
    name = resolved.name.lower()
    if "h3_fl2va" in name or "h3_ref2va" in name:
        return "MiniMax H3"
    if "minimax_music3" in name:
        return "MiniMax Music 3"
    if "yue2" in name:
        return "YuE2"
    if "ace_music_flash" in name:
        return "ACE Music V1 Flash"
    if "drama3" in name:
        return "Drama 3"
    outputs_root = runtime.outputs_dir.resolve()
    if resolved.is_relative_to(outputs_root):
        relative = resolved.relative_to(outputs_root)
        if relative.parts and relative.parts[0].lower() == "imports":
            return "Imported"
    return "Generated audio"


def generated_video_family(video: str | Path, *, runtime: RuntimeConfig) -> str:
    """Identify direct ComfyUI outputs while keeping all managed videos eligible."""
    resolved = Path(video).resolve()
    output_root = runtime.output_dir.resolve()
    if resolved.is_relative_to(output_root):
        relative = resolved.relative_to(output_root)
        top_level = relative.parts[0].lower() if relative.parts else ""
        if top_level == "h3":
            return "MiniMax H3"
        if top_level == "ltx25":
            return "LTX-2.5"
    return "Post-processed"


def forget_gallery_metadata(video: str | Path | None = None) -> None:
    with _GALLERY_RESOLUTION_CACHE_LOCK:
        if video is None:
            _GALLERY_RESOLUTION_CACHE.clear()
            return
        resolved = str(Path(video).resolve())
        for key in [key for key in _GALLERY_RESOLUTION_CACHE if key[0] == resolved]:
            _GALLERY_RESOLUTION_CACHE.pop(key, None)
