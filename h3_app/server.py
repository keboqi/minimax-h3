"""FastAPI routes and transparent ComfyUI HTTP/WebSocket proxy."""

from __future__ import annotations
import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import quote
import aiohttp
import httpx
import gradio as gr
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import (
    FileResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)

from starlette.middleware.gzip import GZipMiddleware
from h3_gpu import comfy_enabled, unavailable_backend_message
from .gradio_frontend import install_gradio_frontend_patch
from .queue_transport import QueueTransportHeadMiddleware, install_queue_transport

COMFY_PROXY_PATH = "/comfyui"


class ReverseProxySchemeMiddleware:
    """Ensure HTTPS/WSS scheme and forwarded headers are preserved when accessed via public tunnels/proxies."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            headers_dict = dict(scope.get("headers", []))
            host = (
                (
                    headers_dict.get(b"x-forwarded-host")
                    or headers_dict.get(b"host", b"")
                )
                .decode("latin1", errors="replace")
                .lower()
            )
            proto = (
                headers_dict.get(b"x-forwarded-proto", b"")
                .decode("latin1", errors="replace")
                .lower()
            )
            if (
                proto == "https"
                or host.endswith(".gradio.live")
                or host.endswith(".trycloudflare.com")
                or host.endswith(".modal.run")
                or host.endswith(".hf.space")
            ):
                scope["scheme"] = "https" if scope["type"] == "http" else "wss"
                headers_dict[b"x-forwarded-proto"] = b"https"
                scope["headers"] = list(headers_dict.items())
        await self.app(scope, receive, send)


@dataclass(frozen=True)
class ServerConfig:
    comfy_url: str
    output_dir: Path
    outputs_dir: Path
    workflows: dict
    workflow_dir: Path
    video_extensions: frozenset[str]
    image_extensions: frozenset[str]
    audio_extensions: frozenset[str]
    css: str
    thumbnail_dir: Path | None = None
    initial_head: str = ""


_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_COMFY_REWRITE_TYPES = (
    "text/html",
    "text/css",
)


def _proxy_headers(headers: Any) -> dict[str, str]:
    connection = next(
        (value for key, value in headers.items() if key.lower() == "connection"),
        "",
    )
    connection_tokens = {
        token.strip().lower() for token in connection.split(",") if token.strip()
    }
    blocked = _HOP_BY_HOP_HEADERS | connection_tokens | {"host", "content-length"}
    return {key: value for key, value in headers.items() if key.lower() not in blocked}


def _rewrite_comfy_text(content: str, content_type: str) -> str:
    """Keep ComfyUI's static browser assets inside the proxy prefix."""
    prefix = COMFY_PROXY_PATH
    if content_type.startswith("text/html"):
        content = re.sub(
            r"(?i)(\b(?:href|src|action)\s*=\s*[\"']?)/(?!/)",
            rf"\1{prefix}/",
            content,
        )
        if not re.search(r"(?i)<base(?:\s|>)", content):
            content = re.sub(
                r"(?i)(<head(?:\s[^>]*)?>)",
                rf'\1<base href="{prefix}/">',
                content,
                count=1,
            )
    elif content_type.startswith("text/css"):
        content = re.sub(
            r"(?i)(url\(\s*[\"']?)/(?!/)",
            rf"\1{prefix}/",
            content,
        )
    return content


def _comfy_upstream_path(path: str, raw_path: bytes | None) -> str:
    """Preserve encoded userdata separators consumed by ASGI route matching."""
    prefix = f"{COMFY_PROXY_PATH}/".encode("ascii")
    if isinstance(raw_path, bytes) and raw_path.startswith(prefix):
        try:
            return raw_path[len(prefix) :].decode("ascii")
        except UnicodeDecodeError:
            pass
    return quote(path, safe="/:@")


async def _close_websocket(socket: WebSocket, code: int = 1000) -> None:
    try:
        await socket.close(code=code)
    except (RuntimeError, WebSocketDisconnect):
        # The browser may already have completed its side of the close handshake.
        pass


async def _relay_comfy_websocket(
    socket: WebSocket,
    upstream: aiohttp.ClientWebSocketResponse,
) -> None:
    async def browser_to_comfy() -> None:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            payload = message.get("text")
            if payload is not None:
                await upstream.send_str(payload)
            else:
                await upstream.send_bytes(message.get("bytes", b""))

    async def comfy_to_browser() -> None:
        async for message in upstream:
            if message.type == aiohttp.WSMsgType.TEXT:
                await socket.send_text(message.data)
            elif message.type == aiohttp.WSMsgType.BINARY:
                await socket.send_bytes(message.data)
            elif message.type == aiohttp.WSMsgType.ERROR:
                raise RuntimeError(f"ComfyUI websocket failed: {upstream.exception()}")
            elif message.type in {
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
            }:
                return

    tasks = {
        asyncio.create_task(browser_to_comfy()),
        asyncio.create_task(comfy_to_browser()),
    }
    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException) and not isinstance(
            result,
            asyncio.CancelledError,
        ):
            raise result


def _append_set_cookies(response: Response, headers: httpx.Headers) -> Response:
    for cookie in headers.get_list("set-cookie"):
        response.headers.append("set-cookie", cookie)
    return response


def build_server(
    demo: gr.Blocks, allowed_paths: list[str], config: ServerConfig
) -> FastAPI:
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=30),
        follow_redirects=False,
        trust_env=False,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(lifespan=lifespan)
    from .jobs import JOBS
    from .workspace_store import install_owner_cookie

    if JOBS.store is not None:
        install_owner_cookie(app, JOBS.store)
    app.add_middleware(QueueTransportHeadMiddleware, initial_head=config.initial_head)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(ReverseProxySchemeMiddleware)
    install_queue_transport(app)
    install_gradio_frontend_patch(app)
    routes = getattr(demo, "h3_routes", ())
    for install in routes if isinstance(routes, tuple) else ():
        install(app)

    from .http_cache import cached_file_response, file_version

    @app.get("/media-previews/{filename}", include_in_schema=False)
    def media_preview(filename: str, request: Request):
        root = config.thumbnail_dir
        if root is None or not re.fullmatch(r"[a-zA-Z0-9_-]+\.(jpg|png|svg)", filename):
            raise HTTPException(status_code=404, detail="Preview not found")
        root = root.resolve()
        candidate = (root / filename).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Preview not found")
        # Gallery thumbnails are keyed by source path hash; versioned requests can cache long-term
        # and conditional ETag/304 avoids re-sending bytes on revalidation.
        ver = file_version(candidate)
        return cached_file_response(
            candidate,
            request=request,
            version=ver,
            cache="private, max-age=3600",
            unversioned_cache="private, max-age=3600",
        )

    @app.get("/video-posters", include_in_schema=False)
    def video_poster(path: str, request: Request):
        """An output video's first frame, so a player shows a picture before loading the video."""
        from types import SimpleNamespace

        from .gallery_store import gallery_thumbnail

        video = Path(path).resolve()
        roots = (config.output_dir.resolve(), config.outputs_dir.resolve())
        poster = None
        if (
            config.thumbnail_dir is not None
            and video.suffix.lower() in config.video_extensions
            and any(video.is_relative_to(root) for root in roots)
            and video.is_file()
        ):
            poster = gallery_thumbnail(video, runtime=SimpleNamespace(gallery_thumbnails_dir=config.thumbnail_dir))
        if poster is None:
            raise HTTPException(status_code=404, detail="Poster not found")
        return cached_file_response(
            poster,
            request=request,
            version=file_version(poster),
            accepted_versions=(file_version(video),),
            cache="private, max-age=86400",
            unversioned_cache="private, max-age=86400",
        )

    @app.get(
        "/ltx25-workflows/{workflow_id}.json",
        name="download_ltx25_workflow",
        include_in_schema=False,
    )
    async def download_ltx25_workflow(workflow_id: str) -> FileResponse:
        entry = next(
            (
                candidate
                for candidate in config.workflows.values()
                if candidate["id"] == workflow_id
            ),
            None,
        )
        if entry is None:
            raise HTTPException(status_code=404, detail="Workflow not found")
        root = config.workflow_dir.resolve()
        candidate = (root / entry["filename"]).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise HTTPException(
                status_code=404,
                detail="Workflow template is not installed; re-run setup_h3.py",
            )
        return FileResponse(
            candidate,
            filename=entry["filename"],
            media_type="application/json",
        )

    @app.get(COMFY_PROXY_PATH, include_in_schema=False)
    async def comfy_slash_redirect() -> RedirectResponse:
        return RedirectResponse(f"{COMFY_PROXY_PATH}/", status_code=307)

    @app.get(
        "/downloads/{bucket}/{file_path:path}",
        name="download_generated_video",
        include_in_schema=False,
    )
    def download_generated_video(
        bucket: str,
        file_path: str,
        download: bool = False,
    ) -> FileResponse:
        roots = {
            "comfy": config.output_dir.resolve(),
            "gradio": config.outputs_dir.resolve(),
        }
        root = roots.get(bucket)
        if root is None:
            raise HTTPException(status_code=404, detail="Video not found")
        candidate = (root / file_path).resolve()
        if (
            not candidate.is_relative_to(root)
            or candidate.suffix.lower()
            not in (
                config.video_extensions
                | config.image_extensions
                | config.audio_extensions
            )
            or not candidate.is_file()
        ):
            raise HTTPException(status_code=404, detail="Media not found")
        headers = {"Cache-Control": "private, max-age=60"} if not download else {}
        if candidate.suffix.lower() == ".svg" and not download:
            headers["Content-Security-Policy"] = "sandbox"
        return FileResponse(
            candidate,
            filename=candidate.name if download else None,
            headers=headers or None,
        )

    @app.api_route(
        f"{COMFY_PROXY_PATH}/{{path:path}}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    async def comfy_http_proxy(path: str, request: Request) -> Response:
        if not comfy_enabled():
            return PlainTextResponse(unavailable_backend_message(), status_code=503)
        upstream_path = _comfy_upstream_path(
            path,
            request.scope.get("raw_path"),
        )
        target = f"{config.comfy_url}/{upstream_path}"
        if request.url.query:
            target += f"?{request.url.query}"
        upstream_request = client.build_request(
            request.method,
            target,
            headers=_proxy_headers(request.headers),
            content=request.stream(),
        )
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.RequestError as exc:
            print(f"[h3-ui] ComfyUI HTTP proxy error: {exc}", flush=True)
            return PlainTextResponse(
                "ComfyUI backend is unavailable",
                status_code=502,
            )
        headers = _proxy_headers(upstream.headers)
        headers.pop("set-cookie", None)
        location = headers.get("location")
        if location and location.startswith("/") and not location.startswith("//"):
            headers["location"] = f"{COMFY_PROXY_PATH}{location}"

        content_type = upstream.headers.get("content-type", "")
        if any(content_type.startswith(kind) for kind in _COMFY_REWRITE_TYPES):
            body = await upstream.aread()
            await upstream.aclose()
            encoding = upstream.encoding or "utf-8"
            rewritten = _rewrite_comfy_text(
                body.decode(encoding, errors="replace"),
                content_type,
            )
            for name in ("content-encoding", "content-length", "etag"):
                headers.pop(name, None)
            response = Response(
                content=rewritten.encode(encoding),
                status_code=upstream.status_code,
                headers=headers,
                media_type=None,
            )
            return _append_set_cookies(response, upstream.headers)

        async def stream_response() -> Any:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()

        response = StreamingResponse(
            stream_response(),
            status_code=upstream.status_code,
            headers=headers,
            media_type=None,
        )
        return _append_set_cookies(response, upstream.headers)

    @app.websocket(f"{COMFY_PROXY_PATH}/{{path:path}}")
    async def comfy_websocket_proxy(socket: WebSocket, path: str) -> None:
        if not comfy_enabled():
            await _close_websocket(socket, code=1011)
            return
        query = f"?{socket.url.query}" if socket.url.query else ""
        upstream_url = re.sub(r"^http", "ws", config.comfy_url, count=1)
        upstream_path = _comfy_upstream_path(
            path,
            socket.scope.get("raw_path"),
        )
        upstream_url += f"/{upstream_path}{query}"
        protocols = [
            value.strip()
            for value in socket.headers.get("sec-websocket-protocol", "").split(",")
            if value.strip()
        ]
        try:
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
            async with aiohttp.ClientSession(
                timeout=timeout,
                trust_env=False,
            ) as session:
                async with session.ws_connect(
                    upstream_url,
                    protocols=protocols,
                    max_msg_size=0,
                    autoping=True,
                ) as upstream:
                    await socket.accept(subprotocol=upstream.protocol or None)
                    await _relay_comfy_websocket(socket, upstream)
                    await _close_websocket(socket, upstream.close_code or 1000)
        except WebSocketDisconnect:
            # The browser or an outer deployment proxy completed the close.
            return
        except Exception as exc:
            print(
                f"[h3-ui] ComfyUI websocket proxy error: {type(exc).__name__}: {exc!r}",
                flush=True,
            )
            await _close_websocket(socket, code=1011)

    return gr.mount_gradio_app(
        app,
        demo,
        path="/",
        allowed_paths=allowed_paths,
        blocked_paths=[str(config.outputs_dir / ".h3-workspace")],
        show_error=True,
        css=config.css,
        theme=gr.themes.Default(primary_hue="teal", secondary_hue="slate"),
        footer_links=[],
    )
