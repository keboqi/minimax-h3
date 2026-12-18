"""Publish the server-built player archive via Cloudflare Pages Direct Upload."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import PurePosixPath
import re
import time
from zipfile import ZipFile

import requests

from h3_app.errors import H3Error


def credentials():
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{32}", account) or not token:
        raise H3Error("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN on the Soundstage server.")
    return account, token


_ASSET_MIMES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".bin": "application/octet-stream",
}


class _AccessDeniedError(H3Error):
    pass


def _request(session, path, token, *, allow_missing=False, **kwargs):
    # Never forward provider response bodies, credentials or request exceptions to the UI.
    try:
        response = session.request(
            "POST" if kwargs else "GET", "https://api.cloudflare.com/client/v4" + path,
            headers={"Authorization": "Bearer " + token}, allow_redirects=False, timeout=(10, 90), **kwargs,
        )
        if allow_missing and response.status_code == 404:
            return None
        if response.status_code in (401, 403):
            raise _AccessDeniedError("Cloudflare denied access. Check the account ID and Pages Edit permission.")
        if response.status_code == 429:
            raise H3Error("Cloudflare rate limit reached. Try publishing again later.")
        body = response.json()
        if response.ok and isinstance(body, dict) and body.get("success"):
            return body.get("result")
    except (requests.RequestException, ValueError):
        raise H3Error("Could not reach Cloudflare or read its response. Try publishing again.") from None
    raise H3Error(f"Cloudflare Pages rejected the request (HTTP {response.status_code}).")


def _upload(session, archive, fetch_jwt):
    try:
        from blake3 import blake3
    except ImportError:
        raise H3Error("Install blake3 on the Soundstage server to publish to Cloudflare.") from None

    jwt = fetch_jwt()

    def asset_request(path, **kwargs):
        nonlocal jwt
        try:
            return _request(session, path, jwt, **kwargs)
        except _AccessDeniedError:
            # Cloudflare upload JWTs are short-lived; refresh once on large multi-batch uploads.
            jwt = fetch_jwt()
            return _request(session, path, jwt, **kwargs)

    manifest = {}
    files = {}
    entries = [entry for entry in archive.infolist() if entry.filename != ".nojekyll"]
    yield {"stage": "Checking files", "done": 0, "total": len(entries)}
    for index, entry in enumerate(entries, 1):
        if entry.file_size > 25 * 1024 * 1024:
            raise H3Error(f"{entry.filename} exceeds the Cloudflare Pages 25 MiB file limit.")
        # Match Wrangler's content key, including the extension to distinguish MIME types.
        digest = blake3(base64.b64encode(archive.read(entry)))
        digest.update(PurePosixPath(entry.filename).suffix[1:].encode())
        key = digest.hexdigest(length=16)
        manifest["/" + entry.filename] = key
        files[key] = entry
        if index % 10 == 0 or index == len(entries):
            yield {"stage": "Checking files", "done": index, "total": len(entries)}

    yield {"stage": "Checking Cloudflare cache"}
    hashes = {"hashes": list(files)}
    missing = asset_request("/pages/assets/check-missing", json=hashes)
    if not isinstance(missing, list):
        raise H3Error("Cloudflare did not return an asset list.")
    uploaded = sent = 0
    total_bytes = sum(files[key].file_size for key in missing)

    def progress():
        return {"stage": "Uploading", "done": uploaded, "total": len(missing),
                "bytes": sent, "totalBytes": total_bytes, "cached": len(files) - len(missing)}

    yield progress()
    batch = []
    size = 0
    for key in missing:
        entry = files[key]
        if batch and (size + entry.file_size > 12 * 1024 * 1024 or len(batch) >= 100):
            asset_request("/pages/assets/upload", json=batch)
            uploaded += len(batch)
            sent += size
            yield progress()
            batch.clear()
            size = 0
        suffix = PurePosixPath(entry.filename).suffix.lower()
        mime = _ASSET_MIMES.get(suffix) or mimetypes.guess_type(entry.filename)[0] or "application/octet-stream"
        batch.append({"key": key, "value": base64.b64encode(archive.read(entry)).decode("ascii"),
                      "metadata": {"contentType": mime}, "base64": True})
        size += entry.file_size
    if batch:
        asset_request("/pages/assets/upload", json=batch)
        uploaded += len(batch)
        sent += size
        yield progress()
    yield {"stage": "Finalizing assets", "cached": len(files) - len(missing)}
    asset_request("/pages/assets/upsert-hashes", json=hashes)
    return manifest


def publish_events(stream, site, account, token):
    if not re.fullmatch(r"soundstage-[a-f0-9]{16}", site):
        raise H3Error("Invalid Soundstage site identifier.")
    projects = f"/accounts/{account}/pages/projects"
    path = f"{projects}/{site}"
    with requests.Session() as session, ZipFile(stream) as archive:
        yield {"stage": "Connecting to Cloudflare"}
        project = _request(session, path, token, allow_missing=True)
        if project is None:
            project = _request(session, projects, token, json={"name": site, "production_branch": "main"})
        domain = project["subdomain"]
        if not re.fullmatch(r"[a-z0-9-]+\.pages\.dev", domain):
            raise H3Error("Cloudflare did not return a Pages domain.")
        manifest = yield from _upload(session, archive, lambda: _request(session, path + "/upload-token", token)["jwt"])
        yield {"stage": "Creating deployment"}
        deployment = _request(session, path + "/deployments", token, files={
            "manifest": (None, json.dumps(manifest)), "branch": (None, project["production_branch"]),
        })
        deadline = time.monotonic() + 60
        while True:
            stage = deployment.get("latest_stage") or {}
            if stage.get("status") in ("failure", "canceled"):
                raise H3Error("Deployment failed. Check the deployment log in Cloudflare Pages.")
            if stage.get("name") == "deploy" and stage.get("status") == "success":
                yield {"url": "https://" + domain, "ready": True}
                return
            if time.monotonic() >= deadline:
                yield {"url": "https://" + domain, "ready": False}
                return
            yield {"stage": "Waiting for Cloudflare deployment"}
            time.sleep(2)
            deployment = _request(session, path + "/deployments/" + deployment["id"], token)
