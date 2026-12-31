"""Capture or directly encode the shared Soundstage stage on the export's frame clock."""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Lock, Thread
import time
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from h3_app.soundstage.visuals import FPS
from h3_app.soundstage.geometry.layers import is_valid_layer_file
from h3_app.soundstage.hyperframes import model3d_slot_is_ready, resolve_hyperframe_html, video_slot_is_ready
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
_ASSET_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}

PAGE = Path(__file__).with_name("page").resolve()
PAGE_STATIC_DIR = Path(__file__).resolve().parent.parent / "page_static"
VIRTUAL_HOSTS_DIR = Path(__file__).resolve().parent.parent / "virtual_hosts"
ORIGIN = "https://soundstage-export.invalid"
BATCH_FRAMES = 240
STREAM_BATCH_FRAMES = 48

_LAUNCH_CACHE: dict[bool, dict] = {}
_WEBCODECS_UNAVAILABLE = False
_INSTALL_LOCK = Lock()
_AUTO_INSTALL_ATTEMPTED: dict[str, bool] = {"browser": False, "deps": False}
_AUTO_INSTALL_SUCCEEDED: dict[str, bool] = {"browser": False, "deps": False}
_AUTO_INSTALL_ERROR: dict[str, str] = {"browser": "", "deps": ""}
_INSTALL_TIMEOUT_S = 300.0


@lru_cache(maxsize=1)
def _renderer_revision():
    digest = sha256()
    # Use the renderer's served asset tree so new modules and textures are included automatically.
    for path in sorted(PAGE.rglob("*")):
        if path.is_file() and path.resolve().is_relative_to(PAGE):
            digest.update(path.relative_to(PAGE).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    rich_js = PAGE_STATIC_DIR / "rich_subtitles.js"
    if rich_js.is_file():
        digest.update(b"page_static/rich_subtitles.js\0")
        digest.update(sha256(rich_js.read_bytes()).digest())
    return digest.hexdigest()


def _region_mask_name(region):
    if region.get("mask"):
        return region["mask"]
    if isinstance(region.get("url"), str):
        return (parse_qs(urlsplit(region["url"]).query).get("file") or [None])[0]
    return None


@dataclass(frozen=True)
class EffectScene:
    stills_revision: str
    shots: list[dict]
    sounds: list[dict]
    dialogue: dict | None = None

    @property
    def revision(self):
        shots = [
            {
                key: value
                for key, value in shot.items()
                if key not in ("url", "depth_url", "normal_url",
                               "depth_layers", "regions", "hyperframe_url", "video_url")
            }
            for shot in self.shots
        ]
        # Depth shots composite the whole scene map, including occluders.
        # Keep the mask identity independent of the project's serving URL.
        for shot, signature in zip(self.shots, shots):
            if dl := shot.get("depth_layers"):
                if isinstance(dl, dict) and dl.get("depth_file") and isinstance(dl.get("layers"), list):
                    signature["depth_layers_sig"] = (
                        dl.get("depth_file"),
                        tuple(
                            (e.get("file"), e.get("d_min"), e.get("d_max"))
                            for e in dl["layers"]
                            if isinstance(e, dict)
                        ),
                    )
            if shot.get("depth_file"):
                masks = [
                    (mask, region.get("role") or region.get("label"), region.get("is_person"),
                     region.get("depth_m"), region.get("depth_band"), region.get("box"))
                    for region in shot.get("regions") or ()
                    if isinstance(region, dict) and (mask := _region_mask_name(region))
                ]
                if masks:
                    signature["scene_masks"] = masks
        data = [shots, self.sounds, _renderer_revision()]
        if self.dialogue:
            # Strip large runtime-only tracks payload while preserving all style/avatar/text identity.
            dialogue_sig = {
                key: value
                for key, value in self.dialogue.items()
                if key != "avatar_tracks"
            }
            data.append(dialogue_sig)
        return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


_WEBGPU_HW_ARGS = [
    "--enable-unsafe-webgpu",
]
_WEBGPU_ARGS = [
    "--enable-unsafe-webgpu",
    "--use-webgpu-adapter=swiftshader",
    "--enable-unsafe-swiftshader",
]
_PLAYWRIGHT_EXE_GLOBS = (
    # Prefer lightweight headless shell builds, then full Chromium builds.
    (0, "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
    (0, "chromium_headless_shell-*/chrome-linux/headless_shell"),
    (0, "chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"),
    (0, "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe"),
    (1, "chromium-*/chrome-linux64/chrome"),
    (1, "chromium-*/chrome-linux/chrome"),
    (1, "chromium-*/chrome-mac-*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
    (1, "chromium-*/chrome-win64/chrome.exe"),
)


def _is_executable_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    return True if os.name == "nt" else os.access(path, os.X_OK)


def _playwright_cache_roots() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if env_path and env_path != "0":
        candidates.append(Path(env_path))
    if sys.platform.startswith("linux"):
        candidates.append(Path("/opt/playwright"))
        if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
            candidates.append(Path(xdg) / "ms-playwright")
        candidates.append(Path.home() / ".cache" / "ms-playwright")
        candidates.append(Path("/root/.cache/ms-playwright"))
    elif sys.platform == "darwin":
        candidates.append(Path.home() / "Library" / "Caches" / "ms-playwright")
    elif sys.platform == "win32":
        if local := os.environ.get("LOCALAPPDATA", "").strip():
            candidates.append(Path(local) / "ms-playwright")
        candidates.append(Path.home() / "AppData" / "Local" / "ms-playwright")
    roots: list[Path] = []
    seen: set[str] = set()
    for root in candidates:
        try:
            key = str(root.resolve()) if root.exists() else str(root)
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        try:
            if root.is_dir():
                roots.append(root)
        except OSError:
            continue
    return roots


def _playwright_cached_executables() -> list[str]:
    found: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for root in _playwright_cache_roots():
        for kind_rank, pattern in _PLAYWRIGHT_EXE_GLOBS:
            for candidate in root.glob(pattern):
                if not _is_executable_file(candidate):
                    continue
                try:
                    resolved = str(candidate.resolve())
                except OSError:
                    resolved = str(candidate)
                if resolved in seen:
                    continue
                seen.add(resolved)
                rev_match = re.search(r"-(\d+)(?:[/\\]|$)", str(candidate.relative_to(root)))
                revision = int(rev_match.group(1)) if rev_match else 0
                found.append((kind_rank, -revision, str(candidate)))
    found.sort()
    return [path for _, _, path in found]


def _system_browser_executables() -> list[str]:
    candidates: list[Path] = []
    if sys.platform.startswith("linux"):
        for name in (
            "google-chrome-stable",
            "google-chrome",
            "chromium",
            "chromium-browser",
            "microsoft-edge-stable",
            "microsoft-edge",
        ):
            if hit := shutil.which(name):
                candidates.append(Path(hit))
        candidates.extend((
            Path("/usr/bin/google-chrome-stable"),
            Path("/usr/bin/google-chrome"),
            Path("/usr/bin/chromium"),
            Path("/usr/bin/chromium-browser"),
            Path("/snap/bin/chromium"),
        ))
    elif sys.platform == "darwin":
        candidates.extend((
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        ))
    elif sys.platform == "win32":
        for name in ("chrome", "chromium", "msedge"):
            if hit := shutil.which(name):
                candidates.append(Path(hit))

    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not _is_executable_file(candidate):
            continue
        try:
            key = str(candidate.resolve())
        except OSError:
            key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        result.append(str(candidate))
    return result


def _dedupe_attempts(attempts: list[dict]) -> list[dict]:
    deduped: list[dict] = []
    seen: set[tuple] = set()
    for opt in attempts:
        key = (
            opt.get("channel"),
            opt.get("executable_path"),
            tuple(opt.get("args") or ()),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(opt)
    return deduped


def _channel_available(channel: str) -> bool:
    if not sys.platform.startswith("linux"):
        return True
    if channel == "chrome":
        return _is_executable_file(Path("/opt/google/chrome/chrome"))
    if channel == "msedge":
        return _is_executable_file(Path("/opt/microsoft/msedge/msedge"))
    return True


def _build_launch_attempts(*, prefer_codecs: bool) -> list[dict]:
    attempts: list[dict] = []
    env_exe = os.environ.get("H3_BROWSER_EXECUTABLE", "").strip()
    if env_exe and _is_executable_file(Path(env_exe)):
        attempts.extend((
            {"executable_path": env_exe, "args": _WEBGPU_HW_ARGS},
            {"executable_path": env_exe, "args": _WEBGPU_ARGS},
            {"executable_path": env_exe},
        ))

    cached_exes = _playwright_cached_executables()
    system_exes = _system_browser_executables()
    channels = [ch for ch in ("chrome", "msedge") if _channel_available(ch)]

    if prefer_codecs:
        # System Chrome/Edge ships with proprietary H.264 WebCodecs + native GPU WebGPU.
        for ch in channels:
            attempts.append({"channel": ch, "args": _WEBGPU_HW_ARGS})
        for exe in system_exes:
            attempts.append({"executable_path": exe, "args": _WEBGPU_HW_ARGS})
        attempts.extend((
            {"args": _WEBGPU_HW_ARGS},
            {"args": _WEBGPU_ARGS},
            {},
        ))
        for exe in cached_exes:
            attempts.extend((
                {"executable_path": exe, "args": _WEBGPU_HW_ARGS},
                {"executable_path": exe, "args": _WEBGPU_ARGS},
                {"executable_path": exe},
            ))
        for ch in channels:
            attempts.extend((
                {"channel": ch, "args": _WEBGPU_ARGS},
                {"channel": ch},
            ))
        for exe in system_exes:
            attempts.extend((
                {"executable_path": exe, "args": _WEBGPU_ARGS},
                {"executable_path": exe},
            ))
    else:
        attempts.extend((
            {"args": _WEBGPU_HW_ARGS},
            {"args": _WEBGPU_ARGS},
            {},
        ))
        for exe in cached_exes:
            attempts.extend((
                {"executable_path": exe, "args": _WEBGPU_HW_ARGS},
                {"executable_path": exe, "args": _WEBGPU_ARGS},
                {"executable_path": exe},
            ))
        for ch in channels:
            attempts.extend((
                {"channel": ch, "args": _WEBGPU_HW_ARGS},
                {"channel": ch, "args": _WEBGPU_ARGS},
                {"channel": ch},
            ))
        for exe in system_exes:
            attempts.extend((
                {"executable_path": exe, "args": _WEBGPU_HW_ARGS},
                {"executable_path": exe, "args": _WEBGPU_ARGS},
                {"executable_path": exe},
            ))
    return _dedupe_attempts(attempts)


def _is_missing_browser_error(exc: Exception | None) -> bool:
    if exc is None:
        return False
    msg = str(exc).lower()
    return "executable doesn't exist" in msg or "download new browsers" in msg


def _is_missing_deps_error(exc: Exception | None) -> bool:
    if exc is None:
        return False
    msg = str(exc).lower()
    return "missing dependencies" in msg or "error while loading shared libraries" in msg


def _is_linux_root_with_apt() -> bool:
    return (
        sys.platform.startswith("linux")
        and hasattr(os, "geteuid")
        and os.geteuid() == 0
        and bool(shutil.which("apt-get"))
    )


def _run_install_command(cmd: list[str], *, is_cancelled=None, timeout: float = _INSTALL_TIMEOUT_S) -> tuple[bool, str]:
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        return False, str(exc)

    tail_lines: deque[str] = deque(maxlen=20)

    def _drain_output():
        stream = getattr(proc, "stdout", None)
        if stream is None:
            return
        try:
            while True:
                raw = stream.readline()
                if not isinstance(raw, (bytes, bytearray)) or not raw:
                    break
                text = raw.decode("utf-8", errors="replace").rstrip()
                if text:
                    tail_lines.append(text)
                    print(f"[soundstage] {text}", flush=True)
        except OSError:
            pass

    reader = Thread(target=_drain_output, name="soundstage-playwright-install", daemon=True)
    reader.start()

    try:
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if is_cancelled is not None and is_cancelled():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                raise JobCancelled("Video export interrupted.")
            if time.monotonic() >= deadline:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                return False, f"Timed out after {int(timeout)}s running {' '.join(cmd)}"
            time.sleep(0.25)
    finally:
        reader.join(timeout=2)
        stream = getattr(proc, "stdout", None)
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    if proc.returncode == 0:
        return True, ""

    detail = tail_lines[-1] if tail_lines else f"exit code {proc.returncode}"
    return False, detail


def _auto_install_enabled() -> bool:
    return os.environ.get("H3_AUTO_INSTALL_PLAYWRIGHT", "1").strip().lower() not in ("0", "false", "no", "off")


def _install_playwright_chromium(*, deps_only: bool = False, is_cancelled=None, status=None) -> tuple[bool, str]:
    if not _auto_install_enabled():
        return False, ""

    is_linux_root = _is_linux_root_with_apt()
    if deps_only:
        if not is_linux_root:
            return False, ""
        commands = [[sys.executable, "-m", "playwright", "install-deps", "chromium"]]
    elif is_linux_root:
        commands = [
            [sys.executable, "-m", "playwright", "install", "--with-deps", "--only-shell", "chromium"],
            [sys.executable, "-m", "playwright", "install", "--only-shell", "chromium"],
        ]
    else:
        commands = [[sys.executable, "-m", "playwright", "install", "--only-shell", "chromium"]]

    if status is not None:
        status(
            "Installing Chromium system libraries on the server…"
            if deps_only
            else "Installing headless Chromium on the server (first-time setup)…"
        )

    last_detail = ""
    for cmd in commands:
        print(f"[soundstage] Installing headless Chromium for visual effects export: {' '.join(cmd)}", flush=True)
        ok, detail = _run_install_command(cmd, is_cancelled=is_cancelled)
        if ok:
            print("[soundstage] Headless Chromium ready for visual effects export", flush=True)
            if status is not None:
                status("Rendering the video for Media…")
            return True, ""
        last_detail = detail
        print(f"[soundstage] Chromium install attempt failed ({detail})", flush=True)
    return False, last_detail


def _try_launch_attempts(chromium, attempts: list[dict]):
    from playwright.sync_api import Error

    primary_error = None
    saw_missing_browser = False
    saw_missing_deps = False
    missing_default_browser = False
    for options in attempts:
        is_default = not options.get("channel") and not options.get("executable_path")
        if is_default and missing_default_browser:
            continue
        try:
            return chromium.launch(**options), options, None, False, False
        except Error as exc:
            is_missing = _is_missing_browser_error(exc)
            if is_missing:
                saw_missing_browser = True
                if is_default:
                    missing_default_browser = True
            if _is_missing_deps_error(exc):
                saw_missing_deps = True
            if not options or (is_default and is_missing) or primary_error is None:
                primary_error = exc
    return None, None, primary_error, saw_missing_browser, saw_missing_deps


def _launch(chromium, *, prefer_codecs: bool = False, is_cancelled=None, status=None):
    from playwright.sync_api import Error

    cached = _LAUNCH_CACHE.get(prefer_codecs)
    if cached is not None:
        try:
            return chromium.launch(**cached)
        except Error:
            _LAUNCH_CACHE.pop(prefer_codecs, None)

    browser, chosen, primary_error, saw_missing_browser, saw_missing_deps = _try_launch_attempts(
        chromium, _build_launch_attempts(prefer_codecs=prefer_codecs)
    )
    if browser is not None:
        _LAUNCH_CACHE[prefer_codecs] = chosen
        return browser

    install_detail = ""
    if (saw_missing_browser or saw_missing_deps) and _auto_install_enabled():
        kind = "browser" if saw_missing_browser else "deps"
        with _INSTALL_LOCK:
            if not _AUTO_INSTALL_ATTEMPTED[kind]:
                installed, err_detail = _install_playwright_chromium(
                    deps_only=(kind == "deps"), is_cancelled=is_cancelled, status=status
                )
                _AUTO_INSTALL_ATTEMPTED[kind] = True
                _AUTO_INSTALL_SUCCEEDED[kind] = installed
                _AUTO_INSTALL_ERROR[kind] = err_detail
            install_detail = _AUTO_INSTALL_ERROR[kind]
            if _AUTO_INSTALL_SUCCEEDED[kind]:
                post_attempts = _dedupe_attempts([
                    {"args": _WEBGPU_HW_ARGS},
                    {"args": _WEBGPU_ARGS},
                    {},
                    *(
                        opt
                        for exe in _playwright_cached_executables()
                        for opt in (
                            {"executable_path": exe, "args": _WEBGPU_HW_ARGS},
                            {"executable_path": exe, "args": _WEBGPU_ARGS},
                            {"executable_path": exe},
                        )
                    ),
                ])
                browser, chosen, post_error, _, post_missing_deps = _try_launch_attempts(chromium, post_attempts)
                if browser is not None:
                    _LAUNCH_CACHE[prefer_codecs] = chosen
                    return browser
                if post_error is not None:
                    primary_error = post_error
                    saw_missing_deps = saw_missing_deps or post_missing_deps

    detail = str(primary_error).splitlines()[0] if primary_error is not None else "No compatible browser found."
    if install_detail:
        detail = f"{detail} (Auto-install failed: {install_detail})"
    if saw_missing_deps and sys.platform.startswith("linux"):
        raise H3Error(
            "Install Chromium and its system libraries on the server for visual effects export with "
            "`python -m playwright install --with-deps --only-shell chromium`. "
            f"{detail}"
        ) from primary_error
    raise H3Error(
        "Install Chromium on the server for visual effects export with "
        "`python -m playwright install chromium`. "
        f"{detail}"
    ) from primary_error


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
    if model3d_slot_is_ready(shot.get("model3d")) and shot.get("model3d_url"):
        return -1
    return index


def _build_scene_assets(shots, images, *, stills_folder: Path | None = None,
                        output_dir: Path | None = None, dialogue: dict | None = None):
    non_null_images = [img for img in images if img is not None]
    urls = {image: f"/stills/{i}" for i, image in enumerate(dict.fromkeys(non_null_images))}
    images_by_url = {url: Path(image) for image, url in urls.items()}
    masks_by_url: dict[str, Path] = {}
    depths_by_url: dict[str, Path] = {}
    normals_by_url: dict[str, Path] = {}
    hyperframes_by_url: dict[str, bytes] = {}
    clips_by_url: dict[str, Path] = {}
    models3d_by_url: dict[str, Path] = {}
    inferred_stills = stills_folder or (Path(non_null_images[0]).parent if non_null_images else None)
    timeline: list[dict] = []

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
            if isinstance(dl := shot.get("depth_layers"), dict) and image is not None:
                img_name = Path(image).name
                pack_d = str(dl.get("depth_file") or "")
                raw_layers = dl.get("layers") if isinstance(dl.get("layers"), list) else []
                pack_path = image_parent / DEPTH_FOLDER / pack_d if pack_d else None
                ok = (
                    pack_path is not None
                    and is_valid_layer_file(img_name, pack_d)
                    and Path(pack_d).name == pack_d
                    and pack_path.is_file()
                    and len(raw_layers) >= 2
                )
                mapped_layers = []
                if ok:
                    for layer_entry in raw_layers:
                        lf = str((layer_entry or {}).get("file") or "")
                        lp = image_parent / DEPTH_FOLDER / lf if lf else None
                        if not lp or not is_valid_layer_file(img_name, lf) or Path(lf).name != lf or not lp.is_file():
                            ok = False
                            break
                        l_url = f"/depth/{lf}"
                        depths_by_url[l_url] = lp
                        mapped_layers.append({**layer_entry, "url": l_url})
                if ok:
                    pd_url = f"/depth/{pack_d}"
                    depths_by_url[pd_url] = pack_path
                    entry["depth_layers"] = {**dl, "depth_url": pd_url, "layers": mapped_layers}
                else:
                    entry.pop("depth_layers", None)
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
                mask_name = _region_mask_name(region)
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

        # Graceful-hide rule for optional 3D object slots (identical to video slots).
        m3d_url = ""
        m3d_slot = shot.get("model3d")
        if model3d_slot_is_ready(m3d_slot) and inferred_stills is not None:
            from .hyperframe_routes import resolve_shot_model3d_path

            m3d_path = resolve_shot_model3d_path(
                m3d_slot["media_file"],
                m3d_slot.get("origin") or "project",
                stills_folder=inferred_stills,
                output_dir=output_dir or inferred_stills.parent,
            )
            if m3d_path is not None:
                m3d_url = f"/models3d/{idx}.glb"
                models3d_by_url[m3d_url] = m3d_path
        if m3d_url:
            entry["model3d_url"] = m3d_url
        else:
            entry.pop("model3d_url", None)
            if isinstance(entry.get("model3d"), dict):
                entry["model3d"] = {**entry["model3d"], "state": "planned"}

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
                model3d=entry.get("model3d"),
                model3d_url=m3d_url,
                authoring=False,  # Export ALWAYS runs with authoring=False so unfilled slots stay hidden.
            )
            hf_path = f"/hyperframes/{idx}.html"
            hyperframes_by_url[hf_path] = hf_html.encode("utf-8")
            entry["hyperframe_url"] = hf_path
        else:
            entry.pop("hyperframe_url", None)

        timeline.append(entry)

    dialogue_active = bool(isinstance(dialogue, dict) and dialogue.get("subtitles"))
    uses_avatars = dialogue_active and any(
        (sp.get("avatar") or {}).get("avatar_id") and (sp.get("avatar") or {}).get("enabled", True)
        for sp in dialogue.get("speakers", [])
    )
    avatar_store = None
    if uses_avatars:
        from types import SimpleNamespace
        from h3_app.virtual_hosts.store import VirtualHostStore

        base_root = output_dir or (inferred_stills.parent if inferred_stills is not None else None)
        avatar_store = VirtualHostStore.for_runtime(SimpleNamespace(outputs_dir=base_root))
    avatar_tracks_body = (
        json.dumps(dialogue.get("avatar_tracks") or {}, separators=(",", ":")).encode("utf-8")
        if uses_avatars
        else b"{}"
    )

    return {
        "timeline": timeline,
        "dialogue_active": dialogue_active,
        "images_by_url": images_by_url,
        "masks_by_url": masks_by_url,
        "depths_by_url": depths_by_url,
        "normals_by_url": normals_by_url,
        "hyperframes_by_url": hyperframes_by_url,
        "clips_by_url": clips_by_url,
        "models3d_by_url": models3d_by_url,
        "avatar_store": avatar_store,
        "avatar_tracks_body": avatar_tracks_body,
    }


class _ExportHTTPServer:
    """In-process loopback HTTP/1.1 server serving stage assets and receiving binary frames/MP4 chunks."""

    def __init__(self, assets: dict, *, mp4_path: Path | None = None,
                 on_frame=None, on_progress=None, is_cancelled=None):
        self.assets = assets
        self.token = uuid4().hex
        self.mp4_path = mp4_path
        self._mp4_lock = Lock()
        self._mp4_fh = None
        if mp4_path is not None:
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            self._mp4_fh = mp4_path.open("w+b")
        self._on_frame = on_frame
        self._on_progress = on_progress
        self._is_cancelled = is_cancelled
        self._server: ThreadingHTTPServer | None = None
        self._thread: Thread | None = None
        self.origin = ""

    def __enter__(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send_bytes(self, status: int, body: bytes, content_type: str, extra_headers: dict | None = None):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_file(self, path: Path, content_type: str):
                if not path.is_file():
                    self._send_bytes(404, b"", "text/plain")
                    return
                data = path.read_bytes()
                self._send_bytes(200, data, content_type)

            def _send_video(self, clip_path: Path):
                if not clip_path.is_file():
                    self._send_bytes(404, b"", "text/plain")
                    return
                size = clip_path.stat().st_size
                content_type = _VIDEO_MIME.get(clip_path.suffix.lower(), "video/mp4")
                range_header = self.headers.get("Range")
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
                    self._send_bytes(
                        206,
                        chunk,
                        content_type,
                        {
                            "Accept-Ranges": "bytes",
                            "Content-Range": f"bytes {start}-{end}/{size}",
                        },
                    )
                    return
                data = clip_path.read_bytes()
                self._send_bytes(200, data, content_type, {"Accept-Ranges": "bytes"})

            def do_GET(self):
                parsed = urlsplit(self.path)
                path = parsed.path
                a = parent.assets
                if image := a["images_by_url"].get(path):
                    self._send_file(image, "image/png" if image.suffix.lower() == ".png" else "image/jpeg")
                elif (hf_doc := a["hyperframes_by_url"].get(path)) is not None:
                    self._send_bytes(200, hf_doc, "text/html; charset=utf-8")
                elif clip_path := a["clips_by_url"].get(path):
                    self._send_video(clip_path)
                elif m3d_path := a["models3d_by_url"].get(path):
                    self._send_file(m3d_path, "model/gltf-binary")
                elif mask := a["masks_by_url"].get(path):
                    self._send_file(mask, "image/png")
                elif depth := a["depths_by_url"].get(path):
                    self._send_file(depth, _ASSET_MIME.get(depth.suffix.lower(), "image/png"))
                elif normal := a["normals_by_url"].get(path):
                    self._send_file(normal, "image/png")
                elif path == "/avatar.js":
                    av_js = (VIRTUAL_HOSTS_DIR / "avatar.js").resolve()
                    self._send_file(av_js, "application/javascript; charset=utf-8")
                elif path == "/rich_subtitles.js":
                    rs_js = (PAGE_STATIC_DIR / "rich_subtitles.js").resolve()
                    self._send_file(rs_js, "application/javascript; charset=utf-8")
                elif path in ("/glb_viewer.js", "/page-common/glb_viewer.js"):
                    gv_js = (PAGE_STATIC_DIR / "glb_viewer.js").resolve()
                    self._send_file(gv_js, "application/javascript; charset=utf-8")
                elif path == "/api/avatar-tracks":
                    self._send_bytes(200, a["avatar_tracks_body"], "application/json; charset=utf-8")
                elif path.startswith("/api/avatars/") and a["avatar_store"] is not None:
                    parts = path.removeprefix("/api/avatars/").split("/", 2)
                    avatar_id = unquote(parts[0]) if parts else ""
                    sub = parts[1] if len(parts) > 1 else ""
                    try:
                        if sub == "model.json":
                            model = a["avatar_store"].read_model_json(avatar_id)
                            body = json.dumps(model, separators=(",", ":")).encode("utf-8")
                            self._send_bytes(200, body, "application/json; charset=utf-8")
                        elif sub == "tex" and len(parts) > 2:
                            qs = parse_qs(parsed.query)
                            small = (qs.get("size") or ["full"])[0] == "small"
                            tex_bytes, mime = a["avatar_store"].read_texture_bytes(avatar_id, unquote(parts[2]), small=small)
                            self._send_bytes(200, tex_bytes, mime)
                        else:
                            self._send_bytes(404, b"", "text/plain")
                    except Exception:
                        self._send_bytes(404, b"", "text/plain")
                else:
                    asset = (PAGE / path.lstrip("/")).resolve()
                    if asset.is_relative_to(PAGE) and asset.is_file():
                        mime = _ASSET_MIME.get(asset.suffix.lower(), "application/octet-stream")
                        self._send_file(asset, mime)
                    else:
                        self._send_bytes(404, b"", "text/plain")

            def do_POST(self):
                parsed = urlsplit(self.path)
                qs = parse_qs(parsed.query)
                if (qs.get("token") or [""])[0] != parent.token:
                    self._send_bytes(403, b"", "text/plain")
                    return
                content_length = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(content_length) if content_length > 0 else b""
                if parent._is_cancelled is not None and parent._is_cancelled():
                    self._send_bytes(499, b"cancelled", "text/plain")
                    return
                if parsed.path == "/_upload/mp4" and parent._mp4_fh is not None:
                    pos = int((qs.get("pos") or ["0"])[0])
                    with parent._mp4_lock:
                        parent._mp4_fh.seek(pos)
                        parent._mp4_fh.write(body)
                    self._send_bytes(200, b"", "text/plain")
                elif parsed.path == "/_upload/frame" and parent._on_frame is not None:
                    reuse = (qs.get("reuse") or ["0"])[0] == "1"
                    frame_idx = int((qs.get("frame") or ["0"])[0])
                    parent._on_frame(frame_idx, None if reuse else body)
                    self._send_bytes(200, b"", "text/plain")
                elif parsed.path == "/_progress":
                    if parent._on_progress is not None:
                        frame_idx = int((qs.get("frame") or ["0"])[0])
                        parent._on_progress(frame_idx)
                    self._send_bytes(200, b"", "text/plain")
                else:
                    self._send_bytes(404, b"", "text/plain")

        class _Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.origin = f"http://127.0.0.1:{port}"
        self._thread = Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05},
                              name="soundstage-export-http", daemon=True)
        self._thread.start()
        return self

    def flush_mp4(self):
        if self._mp4_fh is not None:
            with self._mp4_lock:
                self._mp4_fh.flush()

    def __exit__(self, exc_type, exc, tb):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._mp4_fh is not None:
            try:
                self._mp4_fh.close()
            except OSError:
                pass


def render_stage_video(folder, shots, sounds, images, size, total_frames, progress=None, *, stopped=None,
                       stills_folder: Path | None = None, output_dir: Path | None = None,
                       dialogue: dict | None = None, status=None) -> Path | None:
    """Directly render the Soundstage stage to a video-only H.264 MP4 via WebGPU + WebCodecs.

    Returns the written ``stage.mp4`` path when supported, or ``None`` if WebGPU or H.264
    WebCodecs is unavailable in the server browser (caller falls back cleanly to frame capture).
    """
    global _WEBCODECS_UNAVAILABLE
    if _WEBCODECS_UNAVAILABLE:
        return None
    width, height = int(size[0]), int(size[1])
    if (width & 1) or (height & 1) or width < 64 or height < 64:
        return None
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise H3Error("Install Playwright and Chromium on the server to export visual effects.") from exc

    check_cancelled()
    if stopped is not None and stopped():
        raise JobCancelled("Video export interrupted.")

    assets = _build_scene_assets(shots, images, stills_folder=stills_folder, output_dir=output_dir, dialogue=dialogue)
    mp4_path = Path(folder) / "stage.mp4"

    def is_cancelled_flag() -> bool:
        if stopped is not None and stopped():
            return True
        try:
            check_cancelled()
        except JobCancelled:
            return True
        return False

    def on_progress(frame_idx: int):
        if progress is not None:
            progress(frame_idx, total_frames)

    try:
        with _ExportHTTPServer(assets, mp4_path=mp4_path, on_progress=on_progress, is_cancelled=is_cancelled_flag) as srv:
            with sync_playwright() as playwright:
                browser = _launch(playwright.chromium, prefer_codecs=True, is_cancelled=is_cancelled_flag, status=status)
                try:
                    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="no-preference")
                    external_re = re.compile(rf"^(?!{re.escape(srv.origin)}/)")
                    page.route(external_re, lambda r: r.abort())
                    page.goto(f"{srv.origin}/export_stage.html")
                    payload = {
                        "shots": assets["timeline"],
                        "sounds": sounds,
                        "dialogue": ({**dialogue, "fps": FPS} if assets["dialogue_active"] and isinstance(dialogue, dict) else None),
                        "totalFrames": total_frames,
                        "fps": FPS,
                        "uploadUrl": f"{srv.origin}/_upload/mp4?token={srv.token}",
                        "progressUrl": f"{srv.origin}/_progress?token={srv.token}",
                    }
                    result = page.evaluate("opts => window.renderWebCodecsMP4(opts)", payload)
                    if isinstance(result, dict) and result.get("timings"):
                        print(f"[soundstage] Save to Media video render (ms) {result['timings']}", flush=True)
                finally:
                    browser.close()
            srv.flush_mp4()
    except Error as exc:
        msg = str(exc)
        if "CANCELLED" in msg or is_cancelled_flag():
            raise JobCancelled("Video export interrupted.") from exc
        # Any WebCodecs/WebGPU runtime issue falls back gracefully to frame capture.
        mp4_path.unlink(missing_ok=True)
        return None

    if not isinstance(result, dict) or not result.get("supported"):
        reason = result.get("reason") if isinstance(result, dict) else ""
        if reason in ("no-webcodecs", "no-h264", "no-webgpu") and width >= 320 and height >= 240:
            _WEBCODECS_UNAVAILABLE = True
        mp4_path.unlink(missing_ok=True)
        return None

    if is_cancelled_flag():
        mp4_path.unlink(missing_ok=True)
        raise JobCancelled("Video export interrupted.")
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        mp4_path.unlink(missing_ok=True)
        return None
    return mp4_path


def capture_frames(folder, shots, sounds, images, size, total_frames, progress=None, *, stopped=None,
                   stills_folder: Path | None = None, output_dir: Path | None = None,
                   dialogue: dict | None = None, stream_bytes: bool = False, frame_format: str = "mjpeg",
                   status=None):
    """Yield bounded frame streams (file path or raw bytes when ``stream_bytes=True``) at 24 fps,
    including held shots, dissolves, HyperFrames, optional videos, and Virtual Host dialogue overlays."""
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise H3Error("Install Playwright and Chromium on the server to export visual effects.") from exc

    assets = _build_scene_assets(shots, images, stills_folder=stills_folder, output_dir=output_dir, dialogue=dialogue)
    timeline = assets["timeline"]
    dialogue_active = assets["dialogue_active"]
    use_rgba = frame_format == "rgba"
    width, height = int(size[0]), int(size[1])
    batch_size = min(BATCH_FRAMES, STREAM_BATCH_FRAMES) if stream_bytes else BATCH_FRAMES

    def is_cancelled_flag() -> bool:
        if stopped is not None and stopped():
            return True
        try:
            check_cancelled()
        except JobCancelled:
            return True
        return False

    batch_buf: bytearray | None = None
    batch_file = None
    last_frame_bytes: bytes | None = None

    def append_frame(data: bytes):
        nonlocal last_frame_bytes
        last_frame_bytes = data
        if batch_buf is not None:
            batch_buf.extend(data)
        elif batch_file is not None:
            batch_file.write(data)

    def on_uploaded_frame(_frame_idx: int, payload: bytes | None):
        if payload is None:
            if last_frame_bytes is None:
                raise RuntimeError("Missing cached frame for reuse.")
            append_frame(last_frame_bytes)
        else:
            append_frame(payload)

    def screenshot_frame(page) -> bytes:
        if use_rgba:
            from io import BytesIO
            from PIL import Image

            png = page.screenshot(type="png")
            with Image.open(BytesIO(png)) as img:
                return img.convert("RGBA").tobytes()
        return page.screenshot(type="jpeg", quality=95)

    try:
        with _ExportHTTPServer(assets, on_frame=on_uploaded_frame, is_cancelled=is_cancelled_flag) as srv:
            with sync_playwright() as playwright:
                browser = _launch(playwright.chromium, is_cancelled=is_cancelled_flag, status=status)
                try:
                    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="no-preference")
                    external_re = re.compile(rf"^(?!{re.escape(srv.origin)}/)")
                    page.route(external_re, lambda r: r.abort())
                    page.goto(f"{srv.origin}/export_stage.html")
                    scene_payload = {"shots": timeline, "sounds": sounds}
                    if dialogue_active and isinstance(dialogue, dict):
                        scene_payload["dialogue"] = {**dialogue, "fps": FPS}
                    page.evaluate("scene => window.prepareStage(scene)", scene_payload)
                    stream = Path(folder) / ("stage-frames.rgba" if use_rgba else "stage-frames.mjpeg")
                    upload_url = f"{srv.origin}/_upload/frame?token={srv.token}"

                    for start in range(0, total_frames, batch_size):
                        check_cancelled()
                        if stopped is not None and stopped():
                            raise JobCancelled("Video export interrupted.")
                        end = min(total_frames, start + batch_size)
                        if progress:
                            progress(start, total_frames)
                        batch_buf = bytearray() if stream_bytes else None
                        batch_file = stream.open("wb") if not stream_bytes else None
                        try:
                            cursor = start
                            while cursor < end:
                                if is_cancelled_flag():
                                    raise JobCancelled("Video export interrupted.")
                                res = page.evaluate(
                                    "opts => window.renderFrameBatch(opts)",
                                    {
                                        "startFrame": cursor,
                                        "endFrame": end,
                                        "fps": FPS,
                                        "format": "rgba" if use_rgba else "mjpeg",
                                        "uploadUrl": upload_url,
                                    },
                                )
                                stopped_at = int(res["stoppedAt"])
                                if res.get("needScreenshot"):
                                    append_frame(screenshot_frame(page))
                                    cursor = stopped_at + 1
                                else:
                                    cursor = stopped_at
                        finally:
                            if batch_file is not None:
                                batch_file.close()
                                batch_file = None
                        if batch_buf is not None:
                            yield bytes(batch_buf), end - start
                            batch_buf = None
                        else:
                            yield stream, end - start
                finally:
                    browser.close()
    except Error as exc:
        msg = str(exc)
        if "CANCELLED" in msg or is_cancelled_flag():
            raise JobCancelled("Video export interrupted.") from exc
        raise H3Error(f"Visual effects rendering failed: {msg.splitlines()[0]}") from exc
