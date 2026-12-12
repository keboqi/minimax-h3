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
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled, check_cancelled
from .effect_depth import DEPTH_FOLDER
from .effect_normal import NORMAL_FOLDER
from .effect_regions import MASK_FOLDER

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
        shots = [{key: value for key, value in shot.items() if key not in ("url", "depth_url", "normal_url", "regions")} for shot in self.shots]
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
    """Return the active shot index when a frame is completely static (no effects, layers, focus cues, or dissolve)."""
    if not timeline:
        return -1
    index = max(0, bisect_right(timeline, time_s, key=lambda item: float(item["start"])) - 1)
    shot = timeline[index]
    fade = float(shot.get("fade") or 0.0)
    if index > 0 and fade > 0.0 and time_s + 1e-6 < float(shot["start"]) + fade:
        return -1
    if shot.get("effects") or shot.get("effect_layers") or shot.get("focus_cues"):
        return -1
    return index


def capture_frames(folder, shots, sounds, images, size, total_frames, progress=None, *, stopped=None):
    """Yield bounded JPEG streams at 24 fps, including held shots and dissolves."""
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise H3Error("Install Playwright and Chromium on the server to export visual effects.") from exc

    urls = {image: f"/stills/{i}" for i, image in enumerate(dict.fromkeys(images))}
    images_by_url = {url: image for image, url in urls.items()}
    masks_by_url = {}
    depths_by_url = {}
    normals_by_url = {}
    timeline = []
    for shot, image in zip(shots, images, strict=True):
        entry = {**shot, "url": urls[image]}
        image_parent = Path(image).parent
        mask_dir = image_parent / MASK_FOLDER

        def register_mask(mask_name: str, *, require_exists: bool = False) -> str | None:
            mask_path = mask_dir / mask_name
            if require_exists and not mask_path.is_file():
                return None
            url_path = f"/masks/{mask_name}"
            masks_by_url[url_path] = mask_path
            return url_path

        if depth_file := shot.get("depth_file"):
            depth_url = f"/depth/{depth_file}"
            depths_by_url[depth_url] = image_parent / DEPTH_FOLDER / depth_file
            entry["depth_url"] = depth_url
        else:
            entry.pop("depth_url", None)
        if normal_file := shot.get("normal_file"):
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
        timeline.append(entry)

    def serve(route):
        url = route.request.url
        if not url.startswith(f"{ORIGIN}/"):
            route.abort()
            return
        path = urlsplit(url).path
        if image := images_by_url.get(path):
            route.fulfill(path=image, content_type="image/png" if image.suffix == ".png" else "image/jpeg")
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
