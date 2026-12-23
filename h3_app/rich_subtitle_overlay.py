"""Transparent PNG-stream rich subtitle overlay renderer for FFmpeg video compositing.

Renders ONLY the transparent subtitle canvas (using the single-authority
`/page-common/rich_subtitles.js` renderer in headless Chromium) and pipes
back-to-back PNG frames into FFmpeg (`-f image2pipe -vcodec png -r FPS -i pipe:0`)
so Storyboard and Dubbing can burn any of the 9 rich styles (+ optional virtual host
avatars) onto real MP4 video in a single FFmpeg pass with full BT.709 color fidelity
and sparse `REUSE`/`EMPTY` frame caching.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
from threading import Thread
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.rich_subtitles import RichSubtitleOptions

_UI_DIR = Path(__file__).resolve().parent.parent / "h3_ui"
_PAGE_STATIC = _UI_DIR / "page_static"
_VIRTUAL_HOSTS_DIR = _UI_DIR / "virtual_hosts"

_ASSET_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _serve_overlay_assets(avatar_store=None):
    """Serve `overlay_export.html`, `rich_subtitles.js`, `avatar.js`, and optional `.bcpuppet` assets."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            if path in ("/", "/index.html", "/overlay_export.html"):
                target = _PAGE_STATIC / "overlay_export.html"
                return self._send(200, target.read_bytes(), _ASSET_MIME[".html"])
            if path == "/rich_subtitles.js":
                target = _PAGE_STATIC / "rich_subtitles.js"
                return self._send(200, target.read_bytes(), _ASSET_MIME[".js"])
            if path == "/avatar.js":
                target = _VIRTUAL_HOSTS_DIR / "avatar.js"
                return self._send(200, target.read_bytes(), _ASSET_MIME[".js"])
            if avatar_store is not None and path.startswith("/api/avatars/"):
                parts = path.removeprefix("/api/avatars/").split("/", 2)
                try:
                    if len(parts) == 2 and parts[1] == "model.json":
                        data = avatar_store.read_model_json(parts[0])
                        return self._send(200, json.dumps(data).encode("utf-8"), _ASSET_MIME[".json"])
                    if len(parts) == 3 and parts[1] == "tex":
                        small = parse_qs(parsed.query).get("size") == ["small"]
                        data, mime = avatar_store.read_texture_bytes(parts[0], parts[2], small=small)
                        return self._send(200, data, mime)
                except Exception:
                    pass
            return self._send(404, b"Not found", "text/plain; charset=utf-8")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@contextmanager
def _overlay_page(
    *,
    width: int,
    height: int,
    avatar_store=None,
    status: Callable[[str], None] | None = None,
):
    """Open headless Chromium on the local overlay export page using Soundstage's shared launcher."""
    from playwright.sync_api import sync_playwright
    from h3_ui.soundstage.effects_export import _launch

    server = _serve_overlay_assets(avatar_store=avatar_store)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    try:
        with sync_playwright() as pw:
            browser = _launch(pw.chromium, prefer_codecs=False, is_cancelled=None, status=status)
            try:
                context = browser.new_context(
                    viewport={"width": int(width), "height": int(height)},
                    device_scale_factor=1,
                )
                page = context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                yield page
                context.close()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()


def run_ffmpeg_with_rich_overlay(
    cmd: list[str],
    *,
    lines: list[dict[str, Any]],
    options: RichSubtitleOptions,
    width: int,
    height: int,
    fps: float,
    duration: float,
    speakers: list[dict[str, Any]] | None = None,
    sounds: list[dict[str, Any]] | None = None,
    linger: float = 0.0,
    timeout: float = 3600,
    cwd: str | None = None,
    avatar_store=None,
    runtime=None,
    status: Callable[[str], None] | None = None,
) -> subprocess.CompletedProcess:
    """Execute an FFmpeg command whose stdin receives a transparent PNG overlay stream.

    The caller's `cmd` must include `-f image2pipe -vcodec png -r <fps> -i pipe:0`
    and overlay that input stream onto the video in `-filter_complex`.
    """
    fps_val = max(1.0, float(fps or 24.0))
    total_frames = max(1, int(round(max(0.05, float(duration or 0.05)) * fps_val)))

    if avatar_store is None and options.has_active_avatar:
        from h3_app.virtual_hosts.store import VirtualHostStore

        avatar_store = VirtualHostStore.for_runtime(runtime)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        cwd=cwd,
    )
    stderr_chunks: list[bytes] = []

    def _drain_stderr():
        if proc.stderr is not None:
            stderr_chunks.append(proc.stderr.read())

    err_thread = Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    try:
        with _overlay_page(width=width, height=height, avatar_store=avatar_store, status=status) as page:
            payload = {
                "lines": lines,
                "speakers": speakers or [],
                "sounds": sounds or [],
                "options": {**options.to_dict(), "linger": linger},
                "width": int(width),
                "height": int(height),
                "fps": fps_val,
            }
            blank_b64 = page.evaluate("async (arg) => await window.prepareOverlay(arg)", payload)
            blank_png = base64.b64decode(blank_b64)
            last_png = blank_png

            assert proc.stdin is not None
            batch_size = 24
            broken = False
            for start_idx in range(0, total_frames, batch_size):
                check_cancelled()
                end_idx = min(total_frames, start_idx + batch_size)
                times = [idx / fps_val for idx in range(start_idx, end_idx)]
                results = page.evaluate("(times) => window.renderOverlayBatch(times)", times)
                for result in results:
                    if result == "EMPTY":
                        frame_bytes = blank_png
                        last_png = blank_png
                    elif result == "REUSE":
                        frame_bytes = last_png
                    else:
                        frame_bytes = base64.b64decode(result)
                        last_png = frame_bytes
                    try:
                        proc.stdin.write(frame_bytes)
                    except BrokenPipeError:
                        broken = True
                        break
                if broken:
                    break
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait(timeout=timeout)
    except Exception as exc:
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        proc.kill()
        proc.wait()
        err_thread.join(timeout=2)
        if isinstance(exc, H3Error):
            raise
        raise H3Error(f"Rich subtitle overlay export failed: {exc}") from exc

    err_thread.join(timeout=5)
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout="", stderr=stderr_text)
