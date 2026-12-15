"""Capture the shared Soundstage stage on the export's frame clock."""

from base64 import b64decode
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from h3_app.soundstage.visuals import FPS
from h3_app.soundstage.hyperframes import resolve_hyperframe_html, video_slot_is_ready
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled, check_cancelled
from .effect_depth import DEPTH_FOLDER
from .effect_normal import NORMAL_FOLDER
from .effect_regions import MASK_FOLDER

_VIDEO_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}

PAGE = Path(__file__).with_name("page").resolve()
ORIGIN = "https://soundstage-export.invalid"
BATCH_FRAMES = 240


@lru_cache(maxsize=1)
def _renderer_revision():
    digest = sha256()
    # Use the renderer's served asset tree so new modules and textures are included automatically.
    for path in sorted(PAGE.rglob("*")):
        if path.is_file() and path.resolve().is_relative_to(PAGE):
            digest.update(path.relative_to(PAGE).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class EffectScene:
    stills_revision: str
    shots: list[dict]
    sounds: list[dict]

    @property
    def revision(self):
        shots = [
            {
                key: value
                for key, value in shot.items()
                if key not in ("url", "depth_url", "normal_url", "regions", "hyperframe_url", "video_url")
            }
            for shot in self.shots
        ]
        data = [shots, self.sounds, _renderer_revision()]
        return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


_WEBGPU_HW_ARGS = [
    "--enable-unsafe-webgpu",
]
_WEBGPU_ARGS = [
    "--enable-unsafe-webgpu",
    "--use-webgpu-adapter=swiftshader",
    "--enable-unsafe-swiftshader",
]


def _launch(chromium):
    from playwright.sync_api import Error

    primary_error = None
    attempts = (
        {"args": _WEBGPU_HW_ARGS},
        {"args": _WEBGPU_ARGS},
        {},
        {"channel": "chrome", "args": _WEBGPU_HW_ARGS},
        {"channel": "chrome", "args": _WEBGPU_ARGS},
        {"channel": "chrome"},
        {"channel": "msedge", "args": _WEBGPU_HW_ARGS},
        {"channel": "msedge", "args": _WEBGPU_ARGS},
        {"channel": "msedge"},
    )
    for options in attempts:
        try:
            return chromium.launch(**options)
        except Error as exc:
            if not options or primary_error is None:
                primary_error = exc
            continue
    raise H3Error("Install Chromium on the server for visual effects export with "
                  "`python -m playwright install chromium`. "
                  f"{str(primary_error).splitlines()[0]}") from primary_error


def _static_shot_index(timeline: list[dict], time_s: float) -> int:
    """Return the active shot index when a frame is completely static (no effects, layers, focus cues, dissolve, HyperFrame, or active ready video)."""
    if not timeline:
        return -1
    index = max(0, bisect_right(timeline, time_s, key=lambda item: float(item["start"])) - 1)
    shot = timeline[index]
    fade = float(shot.get("fade") or 0.0)
    if index > 0 and fade > 0.0 and time_s + 1e-6 < float(shot["start"]) + fade:
        return -1
    if shot.get("effects") or shot.get("effect_layers") or shot.get("focus_cues"):
        return -1
    if shot.get("mode") in ("motion", "hybrid"):
        return -1
    if video_slot_is_ready(shot.get("video")) and shot.get("video_url"):
        return -1
    return index


def _fulfill_video_with_range(route, clip_path: Path) -> None:
    """Serve a local video clip to Playwright with HTTP Range support so Chromium <video> seeking works."""
    size = clip_path.stat().st_size
    content_type = _VIDEO_MIME.get(clip_path.suffix.lower(), "video/mp4")
    range_header = route.request.headers.get("range") or route.request.headers.get("Range")
    if range_header and range_header.startswith("bytes="):
        spec = range_header[6:].split(",", 1)[0].strip()
        start_s, _, end_s = spec.partition("-")
        try:
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else size - 1
        except ValueError:
            start, end = 0, size - 1
        start = max(0, min(start, max(0, size - 1)))
        end = max(start, min(end, max(0, size - 1)))
        length = end - start + 1
        with clip_path.open("rb") as fh:
            fh.seek(start)
            chunk = fh.read(length)
        route.fulfill(
            status=206,
            body=chunk,
            content_type=content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(len(chunk)),
            },
        )
        return
    route.fulfill(
        status=200,
        path=clip_path,
        content_type=content_type,
        headers={"Accept-Ranges": "bytes"},
    )


def capture_frames(folder, shots, sounds, images, size, total_frames, progress=None, *, stopped=None,
                   stills_folder: Path | None = None, output_dir: Path | None = None):
    """Yield bounded JPEG streams at 24 fps, including held shots, dissolves, HyperFrames, and ready optional videos."""
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise H3Error("Install Playwright and Chromium on the server to export visual effects.") from exc

    non_null_images = [img for img in images if img is not None]
    urls = {image: f"/stills/{i}" for i, image in enumerate(dict.fromkeys(non_null_images))}
    images_by_url = {url: image for image, url in urls.items()}
    masks_by_url = {}
    depths_by_url = {}
    normals_by_url = {}
    hyperframes_by_url: dict[str, str] = {}
    clips_by_url: dict[str, Path] = {}
    inferred_stills = stills_folder or (Path(non_null_images[0]).parent if non_null_images else None)
    timeline = []
    for idx, (shot, image) in enumerate(zip(shots, images, strict=True)):
        entry = {**shot, "url": urls[image] if image is not None else None}
        image_parent = Path(image).parent if image is not None else inferred_stills
        mask_dir = (image_parent / MASK_FOLDER) if image_parent is not None else None

        def register_mask(mask_name: str, *, require_exists: bool = False) -> str | None:
            if mask_dir is None:
                return None
            mask_path = mask_dir / mask_name
            if require_exists and not mask_path.is_file():
                return None
            url_path = f"/masks/{mask_name}"
            masks_by_url[url_path] = mask_path
            return url_path

        if image_parent is not None and (depth_file := shot.get("depth_file")):
            depth_url = f"/depth/{depth_file}"
            depths_by_url[depth_url] = image_parent / DEPTH_FOLDER / depth_file
            entry["depth_url"] = depth_url
        else:
            entry.pop("depth_url", None)
        if image_parent is not None and (normal_file := shot.get("normal_file")):
            normal_url = f"/normal/{normal_file}"
            normals_by_url[normal_url] = image_parent / NORMAL_FOLDER / normal_file
            entry["normal_url"] = normal_url
        else:
            entry.pop("normal_url", None)
        if "effect_layers" in shot:
            entry["effect_layers"] = []
            for layer in shot["effect_layers"]:
                if files := layer.get("mask_files"):
                    layer = {**layer, "mask_urls": [register_mask(mask) for mask in files]}
                elif mask := layer.get("mask_file"):
                    layer = {**layer, "mask_url": register_mask(mask)}
                entry["effect_layers"].append(layer)
        if "regions" in shot and isinstance(shot["regions"], list):
            entry_regions = []
            for region in shot["regions"]:
                if not isinstance(region, dict):
                    continue
                mask_name = region.get("mask")
                if not mask_name and isinstance(region.get("url"), str):
                    mask_name = (parse_qs(urlsplit(region["url"]).query).get("file") or [None])[0]
                if mask_name and (url_path := register_mask(mask_name, require_exists=True)):
                    entry_regions.append({**region, "url": url_path})
            if entry_regions:
                entry["regions"] = entry_regions

        # Graceful-hide rule: only mount a shot video during export when it is truly ready and exists on disk.
        clip_url = ""
        v_slot = shot.get("video")
        if video_slot_is_ready(v_slot) and inferred_stills is not None:
            from .hyperframe_routes import resolve_shot_video_path

            clip_path = resolve_shot_video_path(
                v_slot["media_file"],
                v_slot.get("origin") or "project",
                stills_folder=inferred_stills,
                output_dir=output_dir or inferred_stills.parent,
            )
            if clip_path is not None:
                clip_url = f"/clips/{idx}{clip_path.suffix.lower()}"
                clips_by_url[clip_url] = clip_path
        if clip_url:
            entry["video_url"] = clip_url
        else:
            entry.pop("video_url", None)
            if isinstance(entry.get("video"), dict):
                entry["video"] = {**entry["video"], "state": "planned"}

        if shot.get("mode") in ("motion", "hybrid"):
            shot_id = str(shot.get("shot_id") or f"shot_{idx + 1}")
            shot_dur = max(0.2, float(shot["end"]) - float(shot["start"]))
            hf_html, _ = resolve_hyperframe_html(
                shot_id,
                shot.get("hyperframe"),
                stills_folder=inferred_stills,
                duration=shot_dur,
                video=entry.get("video"),
                video_url=clip_url,
                authoring=False,  # Export ALWAYS runs with authoring=False so unfilled video slots stay hidden.
            )
            hf_path = f"/hyperframes/{idx}.html"
            hyperframes_by_url[hf_path] = hf_html
            entry["hyperframe_url"] = hf_path
        else:
            entry.pop("hyperframe_url", None)

        timeline.append(entry)

    def serve(route):
        url = route.request.url
        if not url.startswith(f"{ORIGIN}/"):
            route.abort()
            return
        path = urlsplit(url).path
        if image := images_by_url.get(path):
            route.fulfill(path=image, content_type="image/png" if image.suffix == ".png" else "image/jpeg")
        elif hf_doc := hyperframes_by_url.get(path):
            route.fulfill(status=200, body=hf_doc, content_type="text/html; charset=utf-8")
        elif clip_path := clips_by_url.get(path):
            if clip_path.is_file():
                _fulfill_video_with_range(route, clip_path)
            else:
                route.abort()
        elif mask := masks_by_url.get(path):
            if mask.is_file():
                route.fulfill(path=mask, content_type="image/png")
            else:
                route.abort()
        elif depth := depths_by_url.get(path):
            if depth.is_file():
                route.fulfill(path=depth, content_type="image/png")
            else:
                route.abort()
        elif normal := normals_by_url.get(path):
            if normal.is_file():
                route.fulfill(path=normal, content_type="image/png")
            else:
                route.abort()
        else:
            asset = (PAGE / path.lstrip("/")).resolve()
            if asset.is_relative_to(PAGE) and asset.is_file():
                route.fulfill(path=asset, content_type="application/javascript" if asset.suffix == ".js" else None)
            else:
                route.abort()

    try:
        with sync_playwright() as playwright:
            browser = _launch(playwright.chromium)
            try:
                width, height = size
                page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="no-preference")
                page.route("**/*", serve)
                page.goto(f"{ORIGIN}/export_stage.html")
                page.evaluate("scene => window.prepareStage(scene)", {"shots": timeline, "sounds": sounds})
                stream = folder / "stage-frames.mjpeg"
                cached_static_idx = -1
                cached_static_jpeg: bytes | None = None
                for start in range(0, total_frames, BATCH_FRAMES):
                    check_cancelled()
                    if stopped is not None and stopped():
                        raise JobCancelled("Video export interrupted.")
                    end = min(total_frames, start + BATCH_FRAMES)
                    if progress:
                        progress(start, total_frames)
                    with stream.open("wb") as frames:
                        for frame in range(start, end):
                            if stopped is not None and stopped():
                                raise JobCancelled("Video export interrupted.")
                            frame_time = frame / FPS
                            static_idx = _static_shot_index(timeline, frame_time)
                            if static_idx >= 0 and static_idx == cached_static_idx and cached_static_jpeg is not None:
                                frames.write(cached_static_jpeg)
                                continue
                            encoded = page.evaluate("time => window.paintFrame(time)", frame_time)
                            if encoded is None:
                                jpeg = page.screenshot(type="jpeg", quality=95)
                            else:
                                jpeg = b64decode(encoded, validate=True)
                            frames.write(jpeg)
                            if static_idx >= 0:
                                cached_static_idx = static_idx
                                cached_static_jpeg = jpeg
                            else:
                                cached_static_idx = -1
                                cached_static_jpeg = None
                    yield stream, end - start
            finally:
                browser.close()
    except Error as exc:
        raise H3Error(f"Visual effects rendering failed: {str(exc).splitlines()[0]}") from exc
