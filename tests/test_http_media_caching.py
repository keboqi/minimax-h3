"""Tests for shared HTTP media caching, 304 revalidation, and Soundstage/project cacheability."""

from __future__ import annotations

from pathlib import Path
import re
import struct
import unittest
import wave

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from h3_app.http_cache import (
    IMMUTABLE_MEDIA_CACHE,
    REVALIDATE_MEDIA_CACHE,
    cached_file_response,
    conditional_response,
    file_version,
)
from h3_ui.page_routes import install_media_routes, install_static_page, media_file_url


def _write_wav(path: Path, seconds: float = 0.2, rate: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack("<" + "h" * frames, *([0] * frames)))
    return path


class HttpCacheHelperTests(unittest.TestCase):
    def test_cached_file_response_supports_immutable_version_304_and_range(self):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="h3-http-cache-") as tmp:
            sample = Path(tmp) / "clip.wav"
            _write_wav(sample)
            ver = file_version(sample)
            self.assertTrue(ver)

            app = FastAPI()

            @app.get("/media")
            def read_media(request: Request, download: bool = False):
                return cached_file_response(
                    sample,
                    request=request,
                    version=file_version(sample),
                    unversioned_cache="private, max-age=3600",
                    filename=sample.name if download else None,
                )

            client = TestClient(app)

            # Matching ?v= gets immutable + ETag + Last-Modified.
            r1 = client.get("/media", params={"v": ver})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.headers["cache-control"], IMMUTABLE_MEDIA_CACHE)
            etag = r1.headers["etag"]
            last_mod = r1.headers["last-modified"]
            self.assertTrue(etag)
            self.assertTrue(last_mod)

            # Conditional If-None-Match returns 304 with empty body.
            r_304 = client.get("/media", params={"v": ver}, headers={"If-None-Match": etag})
            self.assertEqual(r_304.status_code, 304)
            self.assertEqual(r_304.content, b"")

            # Conditional If-Modified-Since returns 304.
            r_ims = client.get("/media", params={"v": ver}, headers={"If-Modified-Since": last_mod})
            self.assertEqual(r_ims.status_code, 304)

            # Range request bypasses 304 and serves 206 partial bytes.
            r_range = client.get(
                "/media",
                params={"v": ver},
                headers={"If-None-Match": etag, "Range": "bytes=0-15"},
            )
            self.assertEqual(r_range.status_code, 206)
            self.assertEqual(len(r_range.content), 16)

            # Stale ?v= falls back to revalidate.
            r_stale = client.get("/media", params={"v": "stale-token"})
            self.assertEqual(r_stale.status_code, 200)
            self.assertEqual(r_stale.headers["cache-control"], REVALIDATE_MEDIA_CACHE)

            # Unversioned request gets unversioned_cache.
            r_plain = client.get("/media")
            self.assertEqual(r_plain.status_code, 200)
            self.assertEqual(r_plain.headers["cache-control"], "private, max-age=3600")

            # Download does not get immutable.
            r_dl = client.get("/media", params={"v": ver, "download": "true"})
            self.assertEqual(r_dl.status_code, 200)
            self.assertNotIn("immutable", r_dl.headers["cache-control"])

    def test_conditional_response_auto_etag_and_304(self):
        app = FastAPI()

        @app.get("/vtt")
        def read_vtt(request: Request, v: str = ""):
            cache = IMMUTABLE_MEDIA_CACHE if v == "r1" else REVALIDATE_MEDIA_CACHE
            return conditional_response(
                request,
                "WEBVTT\n\n00:00.000 --> 00:01.000\nHello\n",
                media_type="text/vtt",
                cache_control=cache,
            )

        client = TestClient(app)
        r1 = client.get("/vtt", params={"v": "r1"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.headers["cache-control"], IMMUTABLE_MEDIA_CACHE)
        etag = r1.headers["etag"]

        r2 = client.get("/vtt", params={"v": "r1"}, headers={"If-None-Match": etag})
        self.assertEqual(r2.status_code, 304)
        self.assertEqual(r2.content, b"")

    def test_static_page_and_media_routes_support_304_and_immutable_versions(self):
        import tempfile
        from types import SimpleNamespace
        from h3_app.jobs import JOBS
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie

        with tempfile.TemporaryDirectory(prefix="h3-page-routes-") as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            store = JOBS.store = WorkspaceStore(root / "state")
            try:
                static_dir = root / "static"
                static_dir.mkdir()
                (static_dir / "index.html").write_text("<h1>Test</h1>", encoding="utf-8")
                (static_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
                media_file = _write_wav(root / "song.wav")

                app = FastAPI()
                install_owner_cookie(app, store)
                install_static_page(app, "/demo", static_dir, {"app.js": "application/javascript"})
                pages = SimpleNamespace(
                    may_read=lambda _owner, p: Path(p).resolve() == media_file.resolve(),
                    services=SimpleNamespace(library=lambda: None),
                )
                install_media_routes(app, "/demo/api", pages)

                client = TestClient(app)

                # Static asset 304 revalidation (also establishes owner cookie).
                js1 = client.get("/demo/app.js")
                self.assertEqual(js1.status_code, 200)
                self.assertEqual(js1.headers["cache-control"], "no-cache")
                js2 = client.get("/demo/app.js", headers={"If-None-Match": js1.headers["etag"]})
                self.assertEqual(js2.status_code, 304)

                # Versioned media_file_url hits immutable + 304.
                url = media_file_url("/demo/api", media_file)
                self.assertIn("&v=", url)
                m1 = client.get(url)
                self.assertEqual(m1.status_code, 200)
                self.assertEqual(m1.headers["cache-control"], IMMUTABLE_MEDIA_CACHE)
                m2 = client.get(url, headers={"If-None-Match": m1.headers["etag"]})
                self.assertEqual(m2.status_code, 304)
            finally:
                JOBS.store = prev_store


class SoundstageMediaCachingTests(unittest.TestCase):
    def test_still_thumbnail_is_disk_cached_and_revalidates_with_304(self):
        import tempfile
        from types import SimpleNamespace
        import uuid
        from PIL import Image
        from h3_app.jobs import JOBS
        from h3_app.provenance import write_snapshot
        from h3_app.soundstage import visuals
        from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
        from h3_app.soundstage.visuals import Shot
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
        from h3_ui.soundstage.bindings import SoundstageActions
        from h3_ui.soundstage.handlers import SoundstageHandlers, SoundstageServices
        from h3_ui.soundstage.page import install_soundstage_page
        from h3_ui.soundstage.visuals import VideoExport

        with tempfile.TemporaryDirectory(prefix="h3-ss-thumb-") as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            store = JOBS.store = WorkspaceStore(root / "state")
            try:
                drama3 = root / "outputs" / "h3" / "drama3"
                drama3.mkdir(parents=True)
                runtime = SimpleNamespace(
                    outputs_dir=root / "outputs",
                    output_dir=root / "outputs" / "h3",
                    input_dir=root / "input",
                    prompt_systems={},
                )
                mix = drama3 / f"demo_20261108-120000_{uuid.uuid4().hex}.mp3"
                mix.write_bytes(b"ID3")
                write_snapshot(mix, {"family": SOUNDSTAGE_FAMILY, "settings": {
                    "duration": 4.0,
                    "chunks": [{"name": "Mia", "text": "Hello", "take": "a" * 32, "start": 0, "end": 4,
                                "lines": [{"text": "Hello", "start": 0, "end": 4}]}],
                    "sounds": [],
                }})
                still_src = root / "still.png"
                Image.new("RGB", (640, 360), (40, 90, 160)).save(still_src)
                shots = [Shot(0, 96, False, "Mia waves.", "Opening")]
                record = visuals.keep_stills(mix, runtime.output_dir, shots, [still_src], {"model": "qwen"})

                deps = SimpleNamespace(resolve_result=lambda name: drama3 / Path(name).name, runtime_config=lambda: runtime)
                controller = SimpleNamespace(fields={})
                export = VideoExport(controller, deps, lambda *args: iter(()), [("Qwen Image", "qwen")])
                handlers = SoundstageHandlers(SoundstageServices(
                    runtime_config=lambda: runtime,
                    stage_file=lambda *args: "",
                    generation_services=lambda: None,
                    free_gpu=lambda: None,
                ))
                app = FastAPI()
                install_owner_cookie(app, store)
                install_soundstage_page(
                    app,
                    SoundstageActions.of(handlers, interrupt=lambda *args, **kwargs: ""),
                    store=store,
                    output_dir=root / "outputs",
                    takes_dir=lambda: root / "takes",
                    runtime_config=lambda: runtime,
                    video_export=export,
                )
                client = TestClient(app)
                client.get("/soundstage/api/boot")
                store.save_soundstage_project("Demo", {"text": "Mia: Hello", "shown_slots": 1})
                store.mark_soundstage_generated("Demo", str(mix))

                proj = client.get("/soundstage/api/project", params={"name": "Demo"}).json()
                still_url = proj["video"]["stills"]["shots"][0]["url"]
                from urllib.parse import parse_qs, urlparse
                still_file = parse_qs(urlparse(still_url).query)["file"][0]

                r1 = client.get(still_url + "&thumb=true")
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.headers["content-type"], "image/jpeg")
                self.assertIn("immutable", r1.headers["cache-control"])

                thumb_file = record.parent / ".thumbs" / f"{still_file}.thumb.jpg"
                self.assertTrue(thumb_file.is_file())
                first_mtime = thumb_file.stat().st_mtime_ns

                # Second request reuses disk-cached thumbnail and honors If-None-Match -> 304.
                r2 = client.get(
                    still_url + "&thumb=true",
                    headers={"If-None-Match": r1.headers["etag"]},
                )
                self.assertEqual(r2.status_code, 304)
                self.assertEqual(thumb_file.stat().st_mtime_ns, first_mtime)

                # Take URL decoupled from mix version: v=take_key returns immutable + 304.
                take_key = "a" * 32
                take_file = root / "takes" / f"{take_key}.wav"
                _write_wav(take_file)
                t1 = client.get("/soundstage/api/take", params={"name": "Demo", "key": take_key, "v": take_key})
                self.assertEqual(t1.status_code, 200)
                self.assertEqual(t1.headers["cache-control"], IMMUTABLE_MEDIA_CACHE)
                t2 = client.get(
                    "/soundstage/api/take",
                    params={"name": "Demo", "key": take_key, "v": take_key},
                    headers={"If-None-Match": t1.headers["etag"]},
                )
                self.assertEqual(t2.status_code, 304)
            finally:
                JOBS.store = prev_store

    def test_frontend_js_has_no_dynamic_date_now_media_cache_busters(self):
        ui_root = Path(__file__).resolve().parents[1] / "h3_ui"
        url_buster = re.compile(r"""[?&](?:t|v|cb|ts)=\$\{\s*Date\.now\(\)""")
        dynamic_counters = re.compile(r"""\b(?:clipVersion|musicLibVersion)\b""")
        offenders: list[str] = []
        for js_file in ui_root.rglob("*.js"):
            text = js_file.read_text(encoding="utf-8", errors="ignore")
            if url_buster.search(text):
                offenders.append(f"{js_file.relative_to(ui_root)}: Date.now() URL buster")
            if dynamic_counters.search(text):
                offenders.append(f"{js_file.relative_to(ui_root)}: dynamic clip/music version counter")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
